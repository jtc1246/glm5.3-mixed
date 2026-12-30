# OpenAI 兼容服务 (server.py)

python 侧三个文件 (都在仓库根): `glm_tok.py` (自实现 tokenizer) + `glm.py` (libglm.so 的 ctypes 包装) + `server.py` (HTTP 服务)。整体结构与 [qwen3.8_27b_reference](https://github.com/jtc1246/qwen3.8_27b_reference) 的 server 相同, 本文只写 GLM 的差异和要点。

## 1. 启动与参数

```bash
source $CANN_HOME/set_env.sh && python -u server.py [参数]   # 仓库根的 start.sh 是本人本地启动脚本 (参数写死为本机配置), 按需修改后再用
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model-dir` | `$GLM_MODELS` (默认 /mnt/tmp/models/glm53_local) | 引擎权重目录 (完整路径) |
| `--tokenizer` | `$GLM_POLLARD/tokenizer.json` (默认 /root/local_llm/repos/outside/glm53_pollard_gptq/) | tokenizer.json |
| `--host` / `--port` | 0.0.0.0 / 8000 | port 0 表示自动分配, 实际端口见启动完成日志 |
| `--gpu` | 0 | CUDA GPU 编号 |
| `--ctx` | 引擎默认 (1048576) | 最大上下文 (prompt + 输出), 即 GLM_CTX |
| `--model-name` | glm-5.3 | 对外模型名; 请求里的 model 不校验 |
| `--cache-dir` | 不启用 | 缓存目录: 输出 token 缓存 (sqlite) + 磁盘前缀缓存 (见第 4 节) + 自定义采样的编译缓存 (`wasm/`) |
| `--sampler-rootfs` | 不启用 | 自定义采样的编译镜像 `sampler_rootfs.tar`, 需同时有 `--cache-dir`, 见 [custom_sampler.md](custom_sampler.md) |
| `--wasm-tmp-dir` | /dev/shm | 自定义采样编译用的临时目录 (每次约 360MB, 用完删除) |

推理引擎是单序列全局状态, 请求用全局锁串行, 并发请求在 python 排队 (流式请求先回响应头, 排队不会超时)。生成是 qwen cuda 引擎那样的队列结构 (单序列版): `glm_generate` 启动 C++ 后台线程 (prefill + decode + 采样), token 写进队列, python 只用 `glm_next` 阻塞批量取 (**每 token 没有 python 调用**); 客户端断开时 `glm_cancel` 取消, prefill 的 chunk 之间和 decode 的每个 token 处都检查。

接口: `POST /v1/chat/completions` (或 /chat/completions), `GET /v1/models`, `GET /health`。

## 2. 请求字段

支持: `messages` (role: system / developer / user / assistant / tool, content 字符串或 text 分段列表), `tools` (函数调用, 见下), `temperature` (只能覆盖这一个采样参数), `seed`, `stream`, `stream_options.include_usage`, `enable_thinking`, `reasoning_effort` (也接受放在 `chat_template_kwargs` 里), `sampler_cpp` / `sampler_data` (自定义采样, 见 [custom_sampler.md](custom_sampler.md), 需要启动时带 `--sampler-rootfs`), `log_experts` (见下)。其余字段忽略。本模型没有多模态输入, content 里的非 text 分段报 400。

### log_experts (记录选中的专家)

请求带 `"log_experts": true` 时, 返回本次每个算过前向的 token 在 75 个 MoE 层各选中的 8 个专家 (统计频率、分析分配和布局用)。二进制按 `[token][75 层][8 个 uint8 专家 id]` 排列 (每 token 600 字节) 转 base64:

- 范围: 从前缀缓存命中位置 (`start`, 命中的没算过没有) 到最后一个输出 token 之前 (最后一个没做前向, 没有它的记录)
- 非流式: 响应顶层 `"experts": {"start": N, "data": "<base64>"}` (输入 + 输出连续, 按 `usage.prompt_tokens` 自行切分)
- 流式: 两个 `choices` 为空的 chunk —— 输入部分在第一个 token chunk 之前, 输出部分在结束时 usage 之前, 字段同上 (`start` 分别是命中位置和 prompt 长度)
- 不开时对性能零影响 (专家 id 本来就在 host 路由时产生, 记录只是逐层拷 8 字节); 开了也只是内存拷贝, 不碰 GPU 路径

采样默认值是 GLM 官方 generation_config: temperature 1.0, top_p 0.95 (top_k / min_p / presence_penalty 关闭)。采样在 C++ 里 (`glm_sample`), 过滤语义与顺序按 HF transformers: presence_penalty → temperature → top_k → top_p → min_p; 可采样集合 = 普通文本 [0, 154820) + 结束 token (思考中换成 `</think>`, 思考中不能直接结束); 其余控制 token 不参与采样。结束 token 三个: `<|endoftext|>` `<|user|>` `<|observation|>`。

采样实现 (GLM 没有官方 top_k, 默认对全词表做 top_p, 不能像 qwen 那样靠 top_k=20 把排序截小): 快路径 ~0.1ms/token — GPU 在 decode graph 里顺带算好文本段 max 和 `sum(exp((l-max)/T))` (k_lstat1/2/wb, 随尾字一起落在 pinned 尾区, 零额外同步), host 扫一遍 logits 维护 top-64 候选 (阈值过滤+延迟压缩, 不算 exp), 候选质量 ≥ top_p×总量 时 (真实 logits 实测恒成立, 650/650) top_p 边界必在候选内, 在候选上截断后前缀和+二分抽样, 结果与全量路径逐 seed 一致 (tests/test_sample_fast.py, 8 种参数形态 ×3000 seed)。presence_penalty≠0 / top_k>64 / top_p≥1 / 候选不够 / 非引擎 logits 时走全量路径 (全排序, ~15ms, 语义基准)。

### thinking / reasoning_effort

- `reasoning_effort`: `low` / `high` / `max` (默认 max, 与模板一致: 模板只认 low/high, 其它值都当 max); `none` / `minimal` 表示关闭思考; 其余值 400
- effort 渲染成**序列最开头**的系统信息 `[gMASK]<sop><|system|>Reasoning Effort: Low/High/Max` — 改 effort 整个前缀都变 (磁盘前缀缓存整体失效, 多轮对话保持 effort 不变才有缓存收益)
- `enable_thinking: false` (或 effort none/minimal): 生成提示从 `<|assistant|><think>` 变成 `<|assistant|><think></think>`, 与模板历史里非思考轮次的表示一致 (官方模板没有这个开关, 这是本服务的扩展)。⚠️ 对 GLM-5.3 这是分布外用法 (官方模板永远思考), temp>0 时偶发把思考内容漏进正文并陷入重复循环不收尾 (实测同一请求 temp 1.0 一次正常结束 272 token, 一次循环到 37984 token 仍不停, 只能靠断开止损), 谨慎使用
- 开 thinking 时回复里 `</think>` 之前的内容在 `reasoning_content`, 之后在 `content`; 多轮时客户端把两个字段原样回传即可精确还原
- **续写**: 最后一条消息是 assistant 时一定按续写处理, 该轮不闭合 (不加新生成提示), 模型从提交的内容往后继续生成。有 `content` (含空串) 从正文继续 (`reasoning_content` 没提交按空串, token 上与非思考轮次相同; is_thinking=false, 回复只有 `content`); 没有 `content` 只有 `reasoning_content` (含空串) 在思考内继续 (is_thinking=true, 流程与正常生成相同); 两个 key 都没有报 400。此时 `enable_thinking` / none / minimal 被忽略 (全貌由提交内容确定), effort 照常进开头的系统信息 (与原请求一致才能命中缓存)。被续的字段合并成一个续写段, 在开头单独切开分词 (与生成时的边界一致), 照常查输出 token 缓存 (查到就用生成时的 token); 结束后把 已提交部分+生成部分 拼接成整体存回输出 token 缓存。续写 prompt 没有结束位置、不产生新缓存点, 前缀最多命中到上一条消息末尾; 但生成结束时写的输出缓存点覆盖 续写段+生成 整块, 将来回传完整内容可整体命中 (tests/test_continue.py, 并经 usage 实测验证)

### 函数调用 (tools)

- **开关**: `tools` 的存在与否是函数调用的唯一开关 (带了必须是非空的对象列表, 空列表 400; `tool_choice` 等其它控制字段一律忽略)。不带 tools 时生成采样不到 `<tool_call>`, 但历史消息里的函数调用照常渲染
- **渲染**: tools 定义渲染成紧跟 effort 的独立 `<|system|>` 块 (与官方模板逐字一致, 独立缓存段, 多轮保持 tools 逐字节不变才有缓存); 格式指令里的结构 token 按 id 插入, 工具 JSON 不查输出 token 缓存
- **采样状态机** (C++, gen_run): 思考结束后才能出 `<tool_call>`; 结构 token 严格按状态约束 — 函数名内只能 文本/`<arg_key>`/`</tool_call>`, `</arg_key>` 后只能 `<arg_value>`, `</arg_value>` 后只能 `<arg_key>`/`</tool_call>` 二选一, `</tool_call>` 后只能 `<tool_call>`/`<|observation|>` 二选一 (带调用的轮次只会以 `<|observation|>` 结束)。格式合法性是硬保证, 解析端不需要容错; 自定义采样 (wasm) 的返回值按同一集合校验, 违反整个请求报错 (`sampler_init` 新增 `is_tool_call_mode` 参数, 状态机自己维护, 见 prelude 的 `GsToolState`)
- **返回**: 生成顺序 思考(可选) → 正文(可选, 一定在调用之前) → 调用(可连续多个) → `<|observation|>`; `tool_calls` 按 OpenAI 格式 (`id`/`type`/`function.name`/`function.arguments`, arguments 是 JSON 字符串), `finish_reason` 为 `"tool_calls"`。参数值类型按 tools 的 schema 解析: 声明 string / 未声明的原样字符串, 其它类型 json.loads 失败保持字符串; 重复参数名后者覆盖; 函数名/参数名/值都是原文不 strip, 不校验函数是否存在 (客户端的事, 不是 API 错误)。每个调用带 4 个自定义 key: `raw_output` ([函数名, 参数名, 参数值, ...] 原文列表, 奇数长度) + 它的协议标识 `template_level_protocol` (`jtc.one_name_then_paired_key_value_key_first.v1_0`), `raw_token_ids` (每段的 token, int24 小端 base64) + 它的分词标识 `tokenizer_match_version` (`jtc.glm_dsa.v1_0`); 流式时函数调用段每个 token 发一个空串 content 保活, 攒完整后一次性发一个带 `tool_calls` 的 delta
- **回传**: 带 tool_calls 的 assistant 后面**必须**紧跟数量相等、顺序一致的 tool 结果 (双方都有 id 时按位置比对, 否则 400); 重建按层回退, 每层先验版本标识, 不匹配就看下一层: `raw_token_ids` (tokenizer_match_version 匹配, 逐 token 精确) > `raw_output` (template_level_protocol 匹配, 原文重新分词) > `name`/`arguments` (按模板规则, string 原样其它 tojson)。函数调用相关的文本 (调用段、tool 结果) 一律不查也不写输出 token 缓存 (思考和正文照常)
- **缓存**: 调用的结构 token 不是消息边界 — 思考+正文+调用整轮直到 `<|observation|>` 是一个缓存段, 一次调用的多个结果共用一个 `<|observation|>` 也是一个段; 结合 raw_token_ids 回传, 多步工具链可逐轮整块命中 (实测精确)
- 结尾是带 tool_calls 的 assistant 报 400 (函数调用不支持续写); 续写部分思考/正文后模型可以正常发起调用, 但调用本身不支持预填充

## 3. 分词与 token 拼接 (必须绝对准确)

- `glm_tok.py` 只用标准库, 与 HF tokenizers 逐 token 一致, 验证: tests/test_tok.py (真实文本 1390 万 token + 2 万段随机 + 全码位扫描 + decode 对照, 全部逐 token 相同; 真实文本中本人的聊天导出未入库, 别处运行时只用仓库自身文件, token 数会少)
- 与 qwen 的差异: 无 normalizer (qwen 是 NFC); 预分词正则不同 (`\p{N}{1,3}` 数字最多 3 位一组, 字母分支不含 `\p{M}`); BPE 有 `ignore_merges` (整词在词表中直接用)
- **Unicode 版本差异表** `glm_tok_uni.py`: python unicodedata (15.1) 与 HF 正则引擎 (更新的 Unicode) 分类不同的码位 (28 个区间, 全是新版 Unicode 新增字符), 由 tests/gen_unicode_diff.py 用 HF 同一正则引擎逐码位探测生成, 以引擎为准。tokenizers 升级后需要重新生成并跑 test_tok.py
- build_tokens 按 chat_template.jinja 的结构直接拼 token: 控制 token 只按 id 插入, 正文只按文本分词 (**任何文本都不可能产生控制 token**, 防注入; 模板级对拍: tests/test_template.py 与官方 jinja 渲染 + HF 整段编码逐 token 一致)
- 与官方模板的有意偏差 (与 qwen 相同): assistant 历史正文**不做 strip**, 按 "生成提示 + 模型原样生成的内容" 还原; tool 消息块不做模板里按 tool_call id 的排序 (按消息顺序渲染, 顺序由请求校验保证); 不支持模板的 tool_reference / defer_loading 响应机制 (defer_loading 的工具只是不进 <tools> 列表)

## 4. 缓存目录: 输出 token 缓存 + 磁盘前缀缓存

- 缓存目录规则与 qwen 相同: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock 的目录, flock 独占, 被占用时打印占用者 (/proc/locks) 并退出; tmp/ 启动时清空
- 输出 token 缓存 `output_tokens.sqlite3`: 每行 (文本 utf-8 的 sha256 → 生成时的 token 序列, 每个 3 字节小端), 生成结束 (含客户端断开) 时思考和正文各存一行
- build_tokens 时每段正文先查这个缓存, 命中就直接用生成时的 token 序列 (之前的结构文本单独分词): 解决 BPE 重新分词与生成序列不同的问题, 多轮的 prompt token 与上一轮实际算过的 KV 逐 token 一致, 是磁盘前缀缓存命中输出点的前提

### 磁盘前缀缓存 (KV 落盘, src/cache.h)

整体与 qwen 相同 ([qwen 的 docs/cuda_impl.md](https://github.com/jtc1246/qwen3.8_27b_reference/blob/main/docs/cuda_impl.md) 4.2 节), 但本引擎没有 DeltaNet 槽状态, 只有 KV, 所以没有 state 文件/量化线程/2048/512 写入规则 — **每个消息边界都是缓存点, 无论多短**:

- **缓存点**: 每个角色 token (`<|system|>` `<|user|>` `<|assistant|>` `<|observation|>`) 之前 (glm.cache_plan); 末尾生成提示的 `<|assistant|>` 也是一个点。输出缓存点 = prompt + 输出 (不含结束 token, 它没算进 KV): 下一轮的角色 token 正好接在这个位置, 所以**任何结束方式 (正常/长度上限/客户端断开) 都会写输出点**, 配合输出 token 缓存精确还原, 下一轮可整体命中 (qwen 必须以 im_end 结束才写, 因为它的点要含 im_end 本身)
- **key 链**: 段 hash = sha256(段 token 的 int32 小端), 点 key = sha256(hash[0]‖…‖hash[i]); 输出点的 key 由 C++ 接上输出 token 算
- **目录/文件**: 每点一个目录 `<dir>/ab/cd/<64 hex key>`: `metadata.txt` (文本, 最后写, 末行 END 才有效; 含模型标识, 不一致视为无效) + `kvcache.bin` (本段 KV, direct IO, 若干子段各补 4096: 大输入段按 8192 token 切, 输出按 1024 token 增量追加)。每 token 50424B (78 层 Q8_0 两平面 + 21 个 indexer fp8); 输出点先写 `tmp/out_N/` 结束时整目录改名
- **时序**: 查找/加载在生成线程 (prefill 之前, 命中的连续前缀从盘 h2d, G_pos 直接跳过); prefill 每过一个 chunk 对把已算完的点 d2h 拷出交给写盘线程 (后台写, 磁盘慢只压队列不阻塞计算, 队列有 4GB 上限); **第一个 token 之前等输入点全部写完, 结束 (关闭连接) 前等输出点写完**。写盘线程只做文件 IO, 所有 GPU 拷贝在生成线程
- **一致性**: KV 盘上按量化字节原样往返, 命中后与不缓存的输出逐 token 一致 (tests/test_prefix_cache.py)。例外: 多轮命中输出点时用的是生成时的逐 token KV, 与"不开缓存把上轮输出重新批量 prefill"有量化噪声级差异 (KL ~3e-3, 批量 vs 逐 token 的已知结论), 贪心可能分叉 — 缓存路径更忠实, 非 bug
- **usage**: `prompt_tokens_details` = {cached_tokens (命中), uncached_tokens, cache_written_tokens (输入新写入)}, `completion_tokens_details` = {cache_written_tokens (输出点写入)}
- 暂未实现: 清理线程 (只增不减); reasoning_effort 在序列最开头, 改 effort 整个缓存失效 (多轮保持不变才有收益)

## 5. 测试

tests/ 下 (都可直接运行, 权重目录用 GLM_MODELS, tokenizer 目录用 GLM_POLLARD): `test_tok.py` (tokenizer 全量对比), `test_template.py` (build_tokens vs 官方模板渲染), `test_tokdb.py` (输出 token 缓存单元测试, 不需要引擎), `test_asis.py` (原样文本往返), `test_sample_fast.py` (采样快路径 vs 全量路径逐 seed 一致), `test_prefix_cache.py` (磁盘前缀缓存端到端, 直接加载引擎), `test_server.py --base http://127.0.0.1:8000/v1` (端到端: 思考/非思考、流式、seed、多轮还原、400、并发排队), `test_continue.py` (续写), `test_tools.py` (函数调用), `test_log_experts.py` (log_experts), `test_wasm_sampler.py` / `test_wasm_output.py` / `test_user_action.py` / `test_backward.py` (自定义采样 + 用户交互 + 回退, 见 custom_sampler.md), `gen_unicode_diff.py` (重新生成 Unicode 差异表), `bench_api.py` (README 的性能测试客户端)。
