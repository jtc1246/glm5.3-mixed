# OpenAI 兼容服务 (server.py)

python 侧三个文件 (都在仓库根): `glm_tok.py` (自实现 tokenizer) + `glm.py` (libglm.so 的 ctypes 包装) + `server.py` (HTTP 服务)。整体结构与 [qwen3.8_27b_reference](https://github.com/jtc1246/qwen3.8_27b_reference) 的 server 相同, 本文只写 GLM 的差异和要点。

## 1. 启动与参数

```bash
./start.sh [server.py 的参数]   # 自动 source ~/.bashrc + conda activate local_llm + CANN set_env.sh
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model-dir` | `$GLM_MODELS/glm53_local` | 引擎权重目录 |
| `--tokenizer` | `$GLM_MODELS/glm53_pollard_gptq/tokenizer.json` | tokenizer.json |
| `--host` / `--port` | 0.0.0.0 / 8000 | port 0 表示自动分配, 实际端口见启动完成日志 |
| `--gpu` | 0 | CUDA GPU 编号 |
| `--ctx` | 引擎默认 (1048576) | 最大上下文 (prompt + 输出), 即 GLM_CTX |
| `--model-name` | glm-5.3 | 对外模型名; 请求里的 model 不校验 |
| `--cache-dir` | 不启用 | 缓存目录: 输出 token 缓存 (sqlite); 以后的磁盘前缀缓存也放这里 |

推理引擎是单序列全局状态, 请求用全局锁串行, 并发请求在 python 排队 (流式请求先回响应头, 排队不会超时)。生成是 qwen cuda 引擎那样的队列结构 (单序列版): `glm_generate` 启动 C++ 后台线程 (prefill + decode + 采样), token 写进队列, python 只用 `glm_next` 阻塞批量取 (**每 token 没有 python 调用**); 客户端断开时 `glm_cancel` 取消, prefill 的 chunk 之间和 decode 的每个 token 处都检查。

接口: `POST /v1/chat/completions` (或 /chat/completions), `GET /v1/models`, `GET /health`。

## 2. 请求字段

支持: `messages` (role: system / developer / user / assistant / tool, content 字符串或 text 分段列表), `temperature` (只能覆盖这一个采样参数), `seed`, `stream`, `stream_options.include_usage`, `enable_thinking`, `reasoning_effort` (也接受放在 `chat_template_kwargs` 里)。其余字段忽略。本模型没有多模态输入, content 里的非 text 分段报 400。`sampler_cpp` (自定义采样) 暂未支持, 报 400。

采样默认值是 GLM 官方 generation_config: temperature 1.0, top_p 0.95 (top_k / min_p / presence_penalty 关闭)。采样在 C++ 里 (`glm_sample`), 过滤语义与顺序按 HF transformers: presence_penalty → temperature → top_k → top_p → min_p; 可采样集合 = 普通文本 [0, 154820) + 结束 token (思考中换成 `</think>`, 思考中不能直接结束); 其余控制 token 不参与采样。结束 token 三个: `<|endoftext|>` `<|user|>` `<|observation|>`。

采样实现 (GLM 没有官方 top_k, 默认对全词表做 top_p, 不能像 qwen 那样靠 top_k=20 把排序截小): 快路径 ~0.1ms/token — GPU 在 decode graph 里顺带算好文本段 max 和 `sum(exp((l-max)/T))` (k_lstat1/2/wb, 随尾字一起落在 pinned 尾区, 零额外同步), host 扫一遍 logits 维护 top-64 候选 (阈值过滤+延迟压缩, 不算 exp), 候选质量 ≥ top_p×总量 时 (真实 logits 实测恒成立, 650/650) top_p 边界必在候选内, 在候选上截断后前缀和+二分抽样, 结果与全量路径逐 seed 一致 (tests/test_sample_fast.py, 8 种参数形态 ×3000 seed)。presence_penalty≠0 / top_k>64 / top_p≥1 / 候选不够 / 非引擎 logits 时走全量路径 (全排序, ~15ms, 语义基准)。

### thinking / reasoning_effort

- `reasoning_effort`: `low` / `high` / `max` (默认 max, 与模板一致: 模板只认 low/high, 其它值都当 max); `none` / `minimal` 表示关闭思考; 其余值 400
- effort 渲染成**序列最开头**的系统信息 `[gMASK]<sop><|system|>Reasoning Effort: Low/High/Max` — 改 effort 整个前缀都变 (将来的磁盘前缀缓存会整体失效, 多轮对话保持 effort 不变才有缓存收益)
- `enable_thinking: false` (或 effort none/minimal): 生成提示从 `<|assistant|><think>` 变成 `<|assistant|><think></think>`, 与模板历史里非思考轮次的表示一致 (官方模板没有这个开关, 这是本服务的扩展)。⚠️ 对 GLM-5.3 这是分布外用法 (官方模板永远思考), temp>0 时偶发把思考内容漏进正文并陷入重复循环不收尾 (实测同一请求 temp 1.0 一次正常结束 272 token, 一次循环到 37984 token 仍不停, 只能靠断开止损), 谨慎使用
- 开 thinking 时回复里 `</think>` 之前的内容在 `reasoning_content`, 之后在 `content`; 多轮时客户端把两个字段原样回传即可精确还原

## 3. 分词与 token 拼接 (必须绝对准确)

- `glm_tok.py` 只用标准库, 与 HF tokenizers 逐 token 一致, 验证: tests/test_tok.py (真实文本 1390 万 token + 2 万段随机 + 全码位扫描 + decode 对照, 全部逐 token 相同)
- 与 qwen 的差异: 无 normalizer (qwen 是 NFC); 预分词正则不同 (`\p{N}{1,3}` 数字最多 3 位一组, 字母分支不含 `\p{M}`); BPE 有 `ignore_merges` (整词在词表中直接用)
- **Unicode 版本差异表** `glm_tok_uni.py`: python unicodedata (15.1) 与 HF 正则引擎 (更新的 Unicode) 分类不同的码位 (28 个区间, 全是新版 Unicode 新增字符), 由 tests/gen_unicode_diff.py 用 HF 同一正则引擎逐码位探测生成, 以引擎为准。tokenizers 升级后需要重新生成并跑 test_tok.py
- build_tokens 按 chat_template.jinja 的结构直接拼 token: 控制 token 只按 id 插入, 正文只按文本分词 (**任何文本都不可能产生控制 token**, 防注入; 模板级对拍: tests/test_template.py 与官方 jinja 渲染 + HF 整段编码逐 token 一致)
- 与官方模板的有意偏差 (与 qwen 相同): assistant 历史正文**不做 strip**, 按 "生成提示 + 模型原样生成的内容" 还原; tool 消息块不做模板里按 tool_call id 的排序 (按消息顺序渲染); 不支持 tools 定义与 assistant 历史里的 tool_calls 字段 (忽略)

## 4. 缓存目录与输出 token 缓存

- 缓存目录规则与 qwen 相同: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock 的目录, flock 独占, 被占用时打印占用者 (/proc/locks) 并退出; tmp/ 启动时清空
- 输出 token 缓存 `output_tokens.sqlite3`: 每行 (文本 utf-8 的 sha256 → 生成时的 token 序列, 每个 3 字节小端), 生成结束 (含客户端断开) 时思考和正文各存一行
- build_tokens 时每段正文先查这个缓存, 命中就直接用生成时的 token 序列 (之前的结构文本单独分词): 解决 BPE 重新分词与生成序列不同的问题, 多轮的 prompt token 与上一轮实际算过的 KV 逐 token 一致, 是将来磁盘前缀缓存命中输出点的前提
- 磁盘前缀缓存 (KV 落盘) 还没做, usage 里的 cached_tokens 恒为 0

## 5. 测试

tests/ 下 (都可直接运行, 权重根目录用 GLM_MODELS): `test_tok.py` (tokenizer 全量对比), `test_template.py` (build_tokens vs 官方模板渲染), `test_tokdb.py` (输出 token 缓存单元测试, 不需要引擎), `test_server.py --base http://127.0.0.1:8000/v1` (端到端: 思考/非思考、流式、seed、多轮还原、400、并发排队), `gen_unicode_diff.py` (重新生成 Unicode 差异表)。
