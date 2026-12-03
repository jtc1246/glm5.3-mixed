# 精度验证: 与在线 API 的输出概率对比

2026-12-03。把同一上下文喂给本引擎和两家在线 GLM 5.3 API (OpenRouter 上的 Alibaba 与 Cohere nvfp4), 在 264 / 1518 / 9992 token 三个 prompt 深度逐位置对比 top-20 概率分布。原始记录在 [resources/records/](../resources/records/) (文件清单见文末)。

结论:

- **头部**: 本地贪心全部 36/36 步与 API 输出完全相同; 选中 token (概率均 99.89%~99.998%) 的 logprob 与两家 API 的差 ≤0.002, 三个深度一致 (唯一例外是 </think> 位置 vs Cohere 差 0.077, 本地 P=90.5% vs 97.7%)
- **尾部** (去 top-1 重归一的条件分布, TV 距离): Cohere 自身重跑的噪声地板 0.194; 本地↔Alibaba 0.208~0.249, 本地↔Cohere 0.232~0.298, 两家互相 0.271~0.315 — **本地与任一家的距离不超过两家互相的距离, 为噪声地板的 1.1~1.5 倍**, 在这个精度尺度上三方互相不可分
- **深度**: 264→9992, 本地与 API 的距离不升反降 (vs Alibaba 0.249→0.208, vs Cohere 0.298→0.232), prefill 链路无误差积累; 两家互相的距离反而略升 (0.271→0.315), 9992 时本地同时比两家更接近它们各自 (居中)
- **规律性观察**: ① Alibaba 完全确定 (同 prompt 三次运行 top-20 逐 bit 一致, 前缀缓存命中与否不影响), 但尾部整条曲线比 Cohere/本地系统性偏高 ~1.5-2 nats (尾部总质量 ~7 倍, top-1 相应略低); ② Cohere 请求间不确定, 同 prompt 复跑 9/10 位置 top-20 集合都变、共有 token |Δlogprob| 最大 3.0, 单次的尾部数值不可信; ③ 分布形状是"悬崖+平台": top-1 之后直接掉 8~12 nats, rank 2→20 每档仅降 ~0.21-0.25 nats, 相邻档位间距小于跨系统噪声 σ (0.55~0.79), 所以尾部排序一致性 τ≈0.6 (地板也只有 0.70) 是形状决定的必然, 不反映实现质量; ④ 本地的尾部普遍与 Cohere 更接近, 整体落在两家之间; ⑤ 本地前缀缓存同样零影响 (冷 prefill 与命中逐 bit 一致)

## 1. 在线 API 情况

OpenRouter 上 `z-ai/glm-5.3` 的 ~25 家 provider 全部实测, 真正返回 logprobs 的只有两家 (其余十几家声称支持但实际返回 null); 官方 Z.AI、SiliconFlow、NVIDIA NIM 的直连 API 文档均无 logprobs 参数:

| | 量化 | logprobs 覆盖 | 确定性 (同 prompt 复跑) |
|---|---|---|---|
| Alibaba | 未知 | 只有正文 token, 思考无 | 三次 (缓存命中 0/256/0) top-20 逐 bit 一致 |
| Cohere | nvfp4 | 思考+正文, 缺开头 1~4 个 | 每次都变, 尾部 \|Δlogprob\| 最大 3.0 |

其它要点: top_logprobs 上限 20; `/v1/completions` 原始补全不可用, 无法自己喂 token 前缀; 思考无法关闭 (Cohere 可透传 `chat_template_kwargs: {enable_thinking: false}`, Alibaba 任何方式都关不掉); 两家都没有注入系统提示 (相同 messages 下 prompt_tokens 完全一致); 隐式前缀缓存请求级关不掉, 想要 cached_tokens=0 只能用全新 prompt 或等 TTL (Alibaba ~25 分钟内过期, Cohere LRU 驱逐等不到)。

## 2. 对比样本构造

难点: 思考强制开启, 且 temperature=0 下两家的思考贪心路径几乎立刻分叉, 上下文就不同了。可行的构造 ("锁定配方"): **6 轮 few-shot (assistant 带 reasoning_content="ok" + 直答) + 与 few-shot 完全同构的最终问题 (一行 5 个个位加法)** — 两家当前轮思考都精确等于 "ok", 正文全等 (9 token), 此时上下文逐 token 一致 (prompt_tokens 两家均 264)。要点:

- 历史 assistant 的 reasoning_content 会被两家按模板拼进上下文 (prompt_tokens 可验证), 历史因此完全可控; 但 few-shot 减到 3 轮、或最终问题换成数数/复读等稍长任务, Alibaba 就会重新思考, 配方失效
- 每个 case 用全新随机数字, 天然 cached_tokens=0 (请求带 `"usage": {"include": true}` 验证); 命中率 4 发 3 中
- 同配方可直接放大: 39 轮 (1518 token) 和 262 轮 (9992 token) 在本地和两家 API 上同样全部锁定 (先本地贪心验证通过, 再打 API 一次通过)
- 所有请求通过 python ssl socket 直连 openrouter.ai 发送, 在 SSL 层逐字节录制解密后的 HTTP 双向原始流 (即 records 里的 *_send.bin / *_recv.bin)

## 3. 本地复现

通过本服务的自定义采样 (见 [custom_sampler.md](custom_sampler.md)) 做 teacher-forcing, 不需要改引擎: `sampler_data` 传入 API 实际输出的 token 序列 (ok, </think>, 正文 9 token, <|user|>), 采样器逐步强制返回, 每步往输出通道写: 强制 token 的 logit、argmax、全词表精确 logsumexp (fp64 累加) 和 top-32 (id + fp32 logit)。请求的 messages 与 API 完全相同 (历史思考用 reasoning_content 字段), 本地 prompt_tokens 同为 264, 模板逐 token 对上。

## 4. 结果

case `1+1= 9+7= 2+2= 9+5= 9+1=` (records 里 s001/s002): 本地贪心 12/12 位置与 API 输出一致 (含 ok、</think>、<|user|>); 选中 token 的 logprob 与 Alibaba 差 ≤0.0015, 与 Cohere 差 ≤0.0002 (</think> 位置 0.077, 唯一头部可见差异的位置)。

分布对比指标 (top-20 截断的处理: 取双方 top-20 交集 + "rest" 桶, 构成词表的精确划分; "尾部" = 去掉 top-1 后重归一的条件分布; Cohere 自身 = 同 prompt 三次运行互相比, 作为噪声地板)。位置数 = 参与统计的对比点总数, 一个位置 = 某个生成步上双方各自的下一 token top-20 分布: Alibaba vs Cohere 为 case#1 的 9 个正文位置 (Alibaba 只报正文); Cohere 自身为固定 case 的 10 个位置 × 3 个运行两两组合; 本地 vs Alibaba 为 case#1 的 9 个正文位置, 本地 vs Cohere 为该 case 的 </think> + 9 正文 + <|user|> 共 11 个位置; 指标为各位置的均值:

| 配对 | 位置数 | 全分布 TV | 尾部 TV | 尾部 JSD | 尾部 Kendall τ | 回归残差 σ |
|---|---|---|---|---|---|---|
| Cohere 自身 (噪声地板) | 30 | 8.0e-4 | 0.194 | 0.032 | 0.70 | 0.55 |
| Alibaba vs Cohere | 9 | 4.4e-4 | 0.271 | 0.059 | 0.58 | 0.64 |
| 本地 vs Alibaba | 9 | 3.9e-4 | 0.249 | 0.059 | 0.57 | 0.70 |
| 本地 vs Cohere | 11 | 6.8e-3 | 0.298 | 0.070 | 0.61 | 0.79 |

解读:

- 含 top-1 的全分布指标全部 ~1e-4, 没有区分度 (top-1 都在 99.9%+), 信息全在去 top-1 的尾部指标里
- 跨系统的尾部差异只有单家自身噪声的 ~1.3 倍, 本地与 API 的距离混在 API 互相的距离里
- 分布形状是"悬崖+平台": top-1 之后直接掉 8~12 nats, rank 2→20 每档只降 ~0.21-0.25 nats。相邻档位间距小于跨系统噪声 σ, 尾部排序被打乱 (τ≈0.6) 是形状决定的必然, 不反映实现质量
- 系统性差异: Alibaba 的尾部整条曲线比 Cohere/本地高 ~1.5-2 nats (尾部总质量 ~7 倍), 本地曲线介于两家之间、偏 Cohere; top-20 之外的剩余质量仅 1e-6~1e-4
- 本地独有 (API 都不报的位置): 首个思考 token "ok" 是唯一真正软的分布 (P=74.7%), </think> P=90.5%, <|user|> P=99.91%

### 长上下文 (1518 / 9992 token)

放大的两个 case 本地贪心同样 12/12 一致, 选中 token Δlogprob ≤0.0018; 尾部 TV (去 top-1, 各 9 个正文位置):

| prompt 深度 | Alibaba↔Cohere | 本地↔Alibaba | 本地↔Cohere |
|---|---|---|---|
| 264 | 0.271 | 0.249 | 0.298 |
| 1518 | 0.278 | 0.219 | 0.277 |
| 9992 | 0.315 | 0.208 | 0.232 |

深度增大, 本地与 API 的距离不升反降 — prefill 链路 (chunk 流水 / DSA / Q8_0 KV) 在深上下文没有可见的误差积累; 9992 时本地同时比两家 API 更接近它们各自 (居中), 而两家互相的距离反而略微变大。

### 本地缓存影响排除

本地三组对比全部用冷 prefill 复跑: 用 glm.cache_plan 算出 prompt 全部缓存点的 key、删除缓存目录里对应的点 (264/1518/9992 各 15/81/527 个) 后重跑, usage 确认 cached_tokens=0。结果与缓存命中时**逐 bit 一致** (含每步 top-32 全部值) — 磁盘前缀缓存对数值零影响的实证。records 里的本地输出即 cached=0 版本。

## 5. 原始记录 (resources/records/)

所有 *_send.bin 里的 OpenRouter API key 已替换为等长的 `*`; TLS keylog 未入库。

| 文件 | 内容 |
|---|---|
| s001_alibaba_{send,recv}.bin, s002_cohere_{send,recv}.bin | case#1 (cached=0) 两家请求的解密原始 HTTP 字节流: send 是完整请求 (messages 在 body 里), recv 是原始 chunked 响应 (含逐位置 top-20 logprobs); 另两个达标 case 未入库 |
| locked_case.json | 另一个锁定 case (最终问题 `4+5= 1+7= 2+4= 6+9= 3+5=`) 首次运行 (cached=0) 的完整请求 messages 与两家原始响应 (未经 TCP 录制); 确定性/噪声结论的三次运行以它为基准 |
| alibaba_nocache_recv.bin | 上述 case 约 25 分钟后重放的 Alibaba 原始响应 (cached=0), top-20 与首次逐 bit 一致 (确定性证据); 缓存命中的重放录制未入库 |
| long_{1500tok,10k}_{ali,coh}_{send,recv}.bin | 1518 / 9992 token case (cached=0) 两家请求的原始字节流 |
| local_results.json | 本地冷 prefill (cached_tokens=0) 的 teacher-forcing 输出, 3 个 case (264/1518/9992): 每步 forced/argmax token、forced logprob、max、logsumexp、top-32 (id, logprob), 含 usage |
