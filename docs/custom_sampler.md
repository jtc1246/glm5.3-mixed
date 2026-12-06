# 自定义采样

请求里带一段 C++ 代码, 服务端编译成 wasm 后代替内置采样: 每生成一个 token 调用一次, 拿到本步的全部 logits, 自己决定输出哪个 token、何时结束思考、何时结束生成。整体与 qwen3.8_27b_reference 的自定义采样相同 (编译镜像通用), 差异: token 集合是 GLM 的、三个结束 token、超时是墙钟 (初始化 5s, 每次 sample 0.5s, qwen 是约 2s 的指令数上限)。

第一部分是使用方式, 第二部分是内部实现。

## 一、使用

### 1. 启用

需要两样资源: 编译 so 时的 WAMR 源码 (`WAMR_DIR`, 仓库内 [resources/WAMR-2.4.5.tar.gz](../resources/WAMR-2.4.5.tar.gz), 上游 [bytecodealliance/wasm-micro-runtime WAMR-2.4.5](https://github.com/bytecodealliance/wasm-micro-runtime/releases/tag/WAMR-2.4.5)), 运行服务时的编译镜像 `sampler_rootfs.tar` ([sampler_rootfs.tar.7z 下载](https://github.com/jtc1246/glm5.3-mixed/releases/download/wasm/sampler_rootfs.tar.7z), 用 `7z x` 解压; 与 qwen 的镜像逐字节相同)。步骤见 README 的"环境与构建"。启动参数:

| 参数 | 说明 |
| --- | --- |
| `--sampler-rootfs <tar>` | 编译镜像, 不传则自定义采样不可用 |
| `--cache-dir <目录>` | 必须同时有; 编译结果缓存在 `<cache-dir>/wasm/` |
| `--wasm-tmp-dir <目录>` | 编译用的临时目录, 默认 `/dev/shm`, 每次编译约占 360MB, 用完删除 |

没有配置、镜像不存在、或 so 编译时没有 WAMR 时, 服务照常启动, 只有带 `sampler_cpp` 的请求报错。运行服务的机器需要 `tar`、`chroot`、`unshare` 命令和使用它们的权限。

### 2. API

在普通的 `POST /v1/chat/completions` 请求里加两个字段, 其余用法不变 (messages、`enable_thinking` / `reasoning_effort`、`stream` 等):

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sampler_cpp` | string | C++ 源码, 最多 1MB (utf-8) |
| `sampler_data` | string, 可选 | base64, 解码后最多 1MB, 原样交给 `sampler_init` (`custom_data`); 只能和 `sampler_cpp` 一起用 |

- 有 `sampler_cpp` 时内置采样不起作用: `temperature`、`seed` 等都被忽略, 随机数需要自己生成 (种子可以放在 `sampler_data` 里)
- **自定义输出** (采样代码写进 `out` 的二进制, 见下一节) 以 base64 原样返回, 没写就是空字符串; 没有 `sampler_cpp` 的请求完全没有这些字段:
  - 非流式: 响应顶层 `sampler_init_output` (string, `sampler_init` 的输出) 和 `sampler_outputs` (string 数组, 每个 token 一条, 条数等于 `usage.completion_tokens`)
  - 流式: 每个 token 的 chunk 顶层带 `sampler_output`; `sampler_init` 的输出作为 `sampler_init_output` 挂在**第一个 token 的 chunk** 上 (不单独造消息, 依赖消息数统计 token 数的客户端不受影响); 开头的 role 预告 chunk 和收尾 chunk 没有这些字段
- 返回格式与普通请求相同: 开 thinking 时 (默认开) 思考结束 token 之前的内容在 `reasoning_content`, 之后在 `content`; 以结束 token 结束时 `finish_reason` 是 `stop`, 上下文用完是 `length`; `usage` (含前缀缓存统计) 照常
- 出错时 (编译失败、函数缺失或签名不对、运行时越界 / 超时 / trap、返回值不合法): 非流式返回 400 `{"error": {"message": "..."}}`; 流式在已经发出的 token 之后发一个 `data: {"error": {...}}` 事件。错误信息里有编译器输出或出错原因, 以及出错前已生成的 token 数
- 相同源码 (字符串完全相同) 只编译一次, 之后直接用缓存; 第一次编译约 0.3~2s

### 3. 代码怎么写

实现两个函数:

```cpp
void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len);
int sample(void* data, void* out, int& out_len);
```

- `sampler_init`: 每个请求开始时调用一次。`is_thinking_mode` 是本次是否开了 thinking (开了的话生成从思考中开始); `is_tool_call_mode` 是本次是否允许函数调用 (请求带 tools, 思考结束后可返回工具结构 token, 集合按状态机, 见 prelude 的 `GsToolState`, 状态需要自己维护); `custom_data` / `custom_data_len` 是 `sampler_data` 解码后的二进制, 整个请求内有效, 不传时是 nullptr / 0
- `out` / `out_len`: 自定义输出通道 (返回给客户端, 见上面的响应字段)。`out` 是固定的 4MB 缓冲 (加载时就在, 调用之间不清零), 往里写任意二进制 (可以含 `\0`) 并把字节数写进 `out_len` 即可; `out_len` 每次调用前被清零, 不写就是没有输出。**额度**: `sampler_init` 1MB, 之后每个 token `2 * (GS_VOCAB + 1000)` 字节 (正好够全词表 fp16 概率 + 2000 字节调试信息), 没用完的累积不作废。`sample` 单次写入超过剩余额度 (但没超 4MB 缓冲) 时: 本 token 照常返回, 其输出**截断到剩余额度**, 紧接着本请求以出错结束 (流式在该 token 的 chunk 之后发 error 事件); `sampler_init` 超额度则直接报错 (没有承载它输出的消息)。`out_len` 超过 4MB 缓冲或为负数是**输出本身不合法** (内容无从读取), 该次调用直接失败、token 不返回; 真往缓冲外写则是越界 trap
- `sample`: 每生成一个 token 调用一次 (包括第一个), `data` 是本步的 `GS_VOCAB` (154880) 个 logits, 每个是 float32 (引擎的原始输出, 小端); 返回本步的 token id
- 每个请求一个全新的实例: 全局变量从初值开始, 在请求内一直保持, 不跨请求。已经输出了哪些 token、是否还在思考、随机数状态、计数器等都由代码自己用全局变量维护 (服务端不再传入历史)
- 何时结束完全由代码决定: 返回三个结束 token 之一 (`GS_END_OF_TEXT` / `GS_USER` / `GS_OBSERVATION`) 结束生成; thinking 模式下返回思考结束 token (`GS_THINK_END`) 结束思考、开始正文, 思考中不能直接结束 (要先结束思考)。没有其他结束信号, 也没有长度限制, 一直不返回结束 token 就生成到上下文用完
- 以下内容已自动包含 ([wasm_sampler/prelude.h](../wasm_sampler/prelude.h)), 不需要也不应该自己声明:
  - 常量 `GS_VOCAB` (154880)、`GS_N_TEXT` (154820)、`GS_END_OF_TEXT` (154820)、`GS_USER` (154827)、`GS_OBSERVATION` (154829)、`GS_THINK_END` (154842)
  - `bool gs_allowed(int id, bool in_thinking)`: 返回值是否合法 (见下面的 token 范围)
  - `float gs_half_to_float(uint16_t h)`: fp16 转 float (工具, 比如解析自己以 fp16 压缩的输出)
- 编译: wasm32 (wasi-sdk, clang, C++23, `-O2`, 无异常、无 RTTI)。可以 include 标准 C / C++ 头文件, 用 STL 容器和算法、`new` / `malloc`; 不能调用需要系统接口的函数 (printf、文件、time、clock 等), 用了会编译失败 ("编译结果有导入")
- `sample` 和 `sampler_init` 必须是普通的 C++ 函数, 签名完全一致; 不能写成 `extern "C"`, 参数或返回值类型不对会编译失败并提示要求的签名
- 运行限制: 内存最多 1GB; 超时是墙钟: 初始化 (全局构造函数 + `sampler_init`) 合计 5s, 每次 `sample` 0.5s; 超时、越界访问、`__builtin_trap` 都会让本请求出错

### 4. token 范围

| id | 内容 |
| --- | --- |
| `[0, 154820)` | 普通文本 token (BPE 词表), 可以返回 |
| 154820 | `<\|endoftext\|>`, 不在思考中时可以返回: 结束本次生成 |
| 154827 | `<\|user\|>`, 不在思考中时可以返回: 结束本次生成 (正常对话回复的结束方式) |
| 154829 | `<\|observation\|>`, 不在思考中时可以返回: 结束本次生成 |
| 154842 | `</think>` 思考结束, 只有 thinking 模式下、思考还没结束时可以返回 |
| 154820 ~ 154855 中的其余 | 控制 token (`<\|assistant\|>`、`<think>`、工具调用等), 不能返回 |
| `[154856, 154880)` | 输出层的填充位, 没有对应的 token, 不能返回 |

`data` 里 154880 个位置都有值 (填充位的 logits 没有意义)。返回其他值, 在思考中返回结束 token, 或在非 thinking 模式 / 思考已经结束后返回思考结束 token, 本请求报错 (与内置采样的可采样集合相同, 开 thinking 的回复总是 思考 → 思考结束 → 正文 → 结束 token)。`gs_allowed(id, in_thinking)` 就是这条规则, `in_thinking` 需要自己维护 (初值是 `is_thinking_mode`, 返回思考结束 token 后变成 false)。

普通文本 token 是 byte-level BPE: 一个 token 是若干字节, 一个汉字 (3 字节) 可能被拆在两个 token 里。要按内容挑选 token (比如禁用某种文字) 时, 在客户端用仓库的 `glm_tok` 查每个 id 的字节: `glm_tok.load("tokenizer.json")` 之后 `glm_tok.token_bytes(id)`; 文本转 id 用 `glm_tok.encode(text)` (只产生普通文本 token)。

### 5. 样例

下面的 python 例子都用这个函数发请求 (只用标准库; `model` 会被忽略):

```python
import json, base64, struct, urllib.request, urllib.error

def chat(question, sampler_cpp, sampler_data=b"", thinking=False, base="http://127.0.0.1:8001/v1"):
    body = {"messages": [{"role": "user", "content": question}], "enable_thinking": thinking, "sampler_cpp": sampler_cpp}
    if sampler_data:
        body["sampler_data"] = base64.b64encode(sampler_data).decode()
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        return json.load(e) # 400: {"error": {"message": ...}}
```

#### 5.1 贪心

每步取 logit 最大的合法 token:

```cpp
// 样例: 贪心
bool G_think = false; // 还在思考中

void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) { G_think = is_thinking_mode; }

int sample(void* data, void* out, int& out_len) {
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < GS_VOCAB; i++) {
        if (!gs_allowed(i, G_think)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (best == GS_THINK_END) G_think = false;
    return best;
}
```

```python
r = chat("用一句话介绍一下北京。", GREEDY)
print(r["choices"][0]["message"]["content"])
```

#### 5.2 top-k + 温度 + 随机种子

完整代码见 [wasm_sampler/examples/top_k.cpp](../wasm_sampler/examples/top_k.cpp): top-k 20、温度 0.7、对已输出 token 的 presence penalty 1.5, 自己实现 splitmix64 随机数, 种子是 `sampler_data` 的前 8 字节。同一个种子输出相同:

```python
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/top_k.cpp").read(), struct.pack("<Q", 12345))
```

#### 5.3 限制思考长度

思考超过给定的 token 数就强制结束思考 (`sampler_data` 是 int32 小端的上限), 其余同贪心:

```cpp
// 样例: 限制思考长度
#include <cstring>

bool G_think = false;
int G_budget = 0, G_n = 0; // 思考 token 上限, 已生成的思考 token 数

void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_think = is_thinking_mode;
    if (custom_data_len >= 4) memcpy(&G_budget, custom_data, 4);
}

int sample(void* data, void* out, int& out_len) {
    if (G_think && G_n >= G_budget) {
        G_think = false;
        return GS_THINK_END;
    }
    const float* h = (const float*)data;
    int best = -1;
    float bv = 0;
    for (int i = 0; i < GS_VOCAB; i++) {
        if (!gs_allowed(i, G_think)) continue;
        float v = h[i];
        if (best < 0 || v > bv) best = i, bv = v;
    }
    if (G_think) G_n++;
    if (best == GS_THINK_END) G_think = false;
    return best;
}
```

```python
r = chat("一个三位数, 各位数字之和是 16, 百位比个位大 3, 十位是 5, 求这个数。", BUDGET, struct.pack("<i", 64), thinking=True)
print(r["usage"]["completion_tokens"], r["choices"][0]["message"]["content"]) # 思考在第 64 个 token 处截断, 正文照常
```

#### 5.4 输出指定内容

按 `sampler_data` 里的 token 序列 (int32 小端) 逐个返回, 用完返回结束 token (开 thinking 时序列里要有思考结束 token, 否则用完时还在思考中, 直接结束会报错)。输出的文本与给定文本逐字节相同 (可以用来构造固定回复、测试客户端):

```cpp
// 样例: 输出指定内容
const int* G_tok = nullptr;
uint64_t G_n = 0, G_i = 0;

void sampler_init(bool is_thinking_mode, bool is_tool_call_mode, void* custom_data, uint64_t custom_data_len, void* out, int& out_len) {
    G_tok = (const int*)custom_data;
    G_n = custom_data_len / 4;
}

int sample(void* data, void* out, int& out_len) { return G_i < G_n ? G_tok[G_i++] : GS_USER; }
```

```python
import glm_tok
glm_tok.load("/path/to/tokenizer.json")
ids = glm_tok.encode("你好，世界！")
r = chat("随便说点什么", REPLAY, b"".join(struct.pack("<i", t) for t in ids))
print(r["choices"][0]["message"]["content"]) # 你好，世界！
```

开 thinking 时在序列中间放一个思考结束 token (154842), 之前的进 `reasoning_content`, 之后的进 `content`。

#### 5.5 输出全词表概率和调试信息

完整代码见 [wasm_sampler/examples/dump_probs.cpp](../wasm_sampler/examples/dump_probs.cpp): 贪心采样, 每步把全词表 softmax 概率 (fp16, `GS_VOCAB*2` 字节) 加一行调试文本写进 `out`, `sampler_init` 输出初始化信息; `sampler_data` 前 4 字节 (int32 小端) 是步数上限。客户端从 `sampler_outputs` (或流式的 `sampler_output`) base64 解码后按 fp16 解析:

```python
import numpy as np
r = chat("用一句话介绍一下北京。", open("wasm_sampler/examples/dump_probs.cpp").read(), struct.pack("<i", 8))
print(base64.b64decode(r["sampler_init_output"]).decode()) # init: thinking=0 data_len=4
for o in r["sampler_outputs"]:
    raw = base64.b64decode(o)
    probs = np.frombuffer(raw[:154880 * 2], dtype=np.float16) # 全词表概率, 和 ≈ 1
    print(raw[154880 * 2:].decode(), "sum=", probs.sum()) # |step=0 tok=... p=... 
```

#### 5.6 常见错误

| 写法 | 结果 |
| --- | --- |
| 没写 `sample`, 或写成 `int sample(float*)` | 编译失败: "缺少 int sample(void* data, void* out, int& out_len) 的定义" |
| `float sample(void*)` | 编译失败: "返回值类型不对" |
| 调用 printf / time | 编译失败: "编译结果有导入" |
| `sample` 死循环 | "sample 超时 (超过 0.5s)" |
| `sampler_init` / 全局构造死循环 | "初始化超时 (全局构造 + sampler_init 合计超过 5s)" |
| 访问越界 / `__builtin_trap()` | "out of bounds memory access" / "unreachable" |
| 返回 `<\|assistant\|>` (154828) 等控制 token | "sample 返回了不允许的 token 154828" |
| 非 thinking 模式返回思考结束 token | "sample 返回了思考结束 token 154842, 但本次不是 thinking 模式" |
| 思考中直接返回结束 token | "sample 在思考中返回了不允许的 token 154827 (…不能直接结束)" |

### 6. 用户交互 (sample_options.enable_user_action)

让 `sample` 把信息发给客户端、等客户端回复后再继续, 比如每一步能自己判断就自己选, 判断不了就把候选交给用户选。OpenAI 接口本身完全不变 (请求、响应、流式格式都一样), 外部看来只是一个 sample 很慢的采样器。

**开启**: 在带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_user_action": true}` (必须是 bool, 没有 `sampler_cpp` 时 400)。只有开启时 prelude 才声明下面三个函数, 否则用到它们编译失败; 也只有开启时 `sample` 没有任何超时 (墙钟 0.5s 取消; `sampler_init` 的限制不变)。

```cpp
int get_user_action(void* data, uint64_t data_len, void* result, uint64_t result_buf_size, uint64_t& result_size);
uint64_t gs_time_us();         // 单调时钟 (微秒), 任何时候可用
void gs_sleep_us(uint64_t us); // 睡眠, 只能在 sample 里调用
```

- `get_user_action`: 把 `data` 发给客户端, 阻塞到从接收队列取到客户端的一条消息, 写进 `result`。只能在 `sample` 里调用 (在 `sampler_init` 里调用请求报错), 一轮里调用次数不限, 每次调用都先发出一条请求
  - 返回 `0`: 成功, `result_size` = 消息字节数
  - 返回 `-1`: 消息比 `result_buf_size` 大, **这条消息被丢弃** (已从队列拿掉), `result_size` = 它的字节数; 本次的 `data` 已经发出
  - 返回 `-2`: 客户端还没连上 websocket, 什么都没发 (轮询到连上后第一次调用才发出一条)
- 客户端的消息按到达顺序进接收队列, 不按 id 匹配: 默认是一问一答, 但客户端可以提前发 (包括连上之后、wasm 还没调用 `get_user_action` 时), 之后的调用直接按顺序拿到; 服务端的请求消息照常发出, 发出后立刻从队列取, 有就立即返回
- 没有超时。任何一个连接断开 (客户端主动关闭、连接出错、服务端发送时出错) 或客户端消息不合法, 都是**整个请求取消**, 服务端立即关闭另一个连接 (openai 连接直接断开, 不再发 error 事件 / 正文; websocket 发关闭帧 1001, 原因是取消原因); 没有收到断开 / 出错通知的连接一律视为正常 (不加 keepalive 等额外检测)。正在阻塞的 `get_user_action` / `gs_sleep_us` 不再返回, 正在执行的 wasm (包括纯计算的死循环) 也被直接终止
- **`-2` 必须自己处理**: 请求刚开始时客户端可能真的还没连上 (prompt 短、算得快时很常见), 需要自己轮询, 用 `gs_time_us` / `gs_sleep_us` 控制等待, 等太久就返回一个不存在的 token 让请求报错:

```cpp
int ask(const void* d, uint64_t n, void* r, uint64_t cap, uint64_t& sz) { // 最多等客户端连上 30 秒
    uint64_t t0 = gs_time_us();
    while (true) {
        int rc = get_user_action((void*)d, n, r, cap, sz);
        if (rc != -2 || gs_time_us() - t0 > 30000000) return rc;
        gs_sleep_us(10000);
    }
}
// sample 里: if (ask(...) != 0) return -12345; // 不合法的 token, 请求报错结束
```

**websocket**:

- 响应头 `sampler-ws-url: ws://<请求的 Host>/sampler_ws/<32 位十六进制随机 id>`, 一开始就返回 (流式和非流式都是, 排队期间就已经有)
- 只能连接一次: 第二次连接、请求结束之后、不存在的 id 都是 404; 没有认证, id 对就行
- 都是文本帧 (JSON, 二进制数据用 base64): 服务端发 `{"type": "request_user_action", "data_base64": "..."}`, 客户端发 `{"type": "user_response", "data_base64": "..."}`; 其它内容视为不合法 (请求取消)
- 请求正常结束时服务端关闭 websocket (1000), 请求取消时 1001

**注意**:

- 非流式请求的响应头也是一开始就发出 (状态码 200, 没有 Content-Length, 连接关闭表示正文结束), 所以之后的出错 (wasm 出错、返回值不合法等) 只能是 **200 + `{"error": {...}}` 正文**, 不是 400 (取消则是直接断开连接); 发响应头之前的错误 (参数、编译失败) 仍是 400
- 阻塞期间引擎停在这一步, 与普通 sample 走完全相同的路径: 本引擎单序列, 一个请求阻塞时其它请求排队等待

```python
# 客户端示意 (websocket 用任意库, 这里假设 ws 有 send / recv 文本): 每收到一个请求就回一条消息
resp = requests.post(base + "/chat/completions", json={..., "sampler_cpp": src, "sample_options": {"enable_user_action": True}, "stream": True}, stream=True)
ws = websocket.create_connection(resp.headers["sampler-ws-url"])
# 另一个线程: for m in ws: req = base64.b64decode(json.loads(m)["data_base64"]); ws.send(json.dumps({"type": "user_response", "data_base64": base64.b64encode(answer(req)).decode()}))
for line in resp.iter_lines(): ...  # 与普通流式请求相同
```

### 7. 回退 (sample_options.enable_backward)

让 `sample` 撤回最近已经输出的若干个 token 再重新选。OpenAI 接口的内容和格式完全不变, 只是**只发出已经确认、不会再被回退的 token**, 所以发送进度会比生成慢。prelude (采样代码能用的接口) 不变。

**开启**: 带 `sampler_cpp` 的请求里加 `"sample_options": {"enable_backward": true, "backward_max_steps": 20}` (可与 `enable_user_action` 同时开):

| 字段 | 说明 |
| --- | --- |
| `enable_backward` | `true` 开启回退 |
| `backward_max_steps` | 最多回退的 token 数, 整数 1 ~ 100, 开启回退时**必须给** (建议 20); 也是确认的滞后量, 越大发送越慢、占用越多 |

没给 `backward_max_steps`、不是整数、超出 1 ~ 100, 或没开回退却给了它, 都是 400。

**回退**: `sample` 返回负数 `-n` 表示撤回最近 n 个 token (`sample` 的返回值是有符号 `int`, 负数本来不合法, 没有其它含义)。服务端撤回之后, **立即用回退后那个位置的 logits 再调用一次 `sample`** (与当初在这个位置拿到的逐位相同)。采样代码要自己维护状态 (比如自己记录的已输出 token 数要减 n)。

以下情况整个请求报错结束 (非流式 200 + error 正文, 流式 error 事件):

- 没开 `enable_backward` 却返回了负数
- n 超过 `backward_max_steps`
- n 超过当前可回退的数量: 可回退的只有还没确认的 token (见下), 所以也**不能越过使状态变化的 token** (思考结束 token、工具调用的结构 token `<tool_call>` / `<arg_key>` / `</arg_key>` / `<arg_value>` / `</arg_value>` / `</tool_call>`)

**确认**: 一个 token 在以下任一情况确认, 确认后才发到 openai 接口 (流式逐个发出, 非流式本来就是最后一起返回), 也才写进前缀缓存:

- 它之后已经又生成了超过 `backward_max_steps` 个 token
- 它本身或它之后有使状态变化的 token
- 生成结束 (结束 token、上下文用完、出错、取消), 剩下的全部确认

**自定义输出**: 回退模式下 `out` 的内容**不进 openai 响应** (没有 `sampler_init_output` / `sampler_outputs` / `sampler_output` 字段), 而是每次 `sampler_init` / `sample` 返回后立即经 websocket 发出 `{"type": "sampler_output", "output_base64": "..."}`, 不等确认, 回退的那次调用也有。纯发送, 客户端不回复; 没连上时一直排队, 连上后一次发完。服务端不会主动把最新的 (未确认的) token 发到 websocket, 需要的话由采样代码自己写进输出。websocket 与用户交互共用同一个 (开了任意一种就有 `sampler-ws-url`), 按 `type` 区分; 消息顺序与调用顺序一致 (一次调用里先是它的 `request_user_action`, 返回后是它的 `sampler_output`); 断开规则相同: 任何一个连接断开都取消整个请求。

没有开用户交互时 `sample` 的超时照旧 (墙钟 0.5s)。

```cpp
// 样例 (backward_max_steps 20): 贪心, 生成到第 10 个 token 时撤回 4 个 (重新生成的结果与不回退时相同, 只是演示接口)
int G_k = 0; // 已输出的 token 数 (自己维护)
bool G_done = false;
void sampler_init(bool, bool, void*, uint64_t, void*, int&) {}
int sample(void* data, void* out, int& out_len) {
    if (G_k == 10 && !G_done) {
        G_done = true;
        G_k -= 4;
        return -4; // 回退 4 个, 之后立即用输出了 6 个 token 时的 logits 再调用一次
    }
    if (G_k >= 30) return GS_USER;
    const float* h = (const float*)data;
    int b = 0;
    for (int i = 1; i < GS_N_TEXT; i++) if (h[i] > h[b]) b = i;
    G_k++;
    return b;
}
```

## 二、内部实现

涉及的文件: `server.py` (请求字段)、[wasm_sampler.py](../wasm_sampler.py) (编译和缓存)、[wasm_sampler/prelude.h](../wasm_sampler/prelude.h) (强制包含的头文件)、[src/wasm_sampler.h](../src/wasm_sampler.h) (运行时)、`src/glm.cpp` (接入 gen_loop)、[tests/test_wasm_sampler.py](../tests/test_wasm_sampler.py)。编译和缓存部分与 qwen3.8_27b_reference 完全相同 (镜像通用), 这里只写差异, 完整说明见那边的 [docs/custom_sampler.md](https://github.com/jtc1246/qwen3.8_27b_reference/blob/main/docs/custom_sampler.md)。

### 1. 请求处理 (server.py)

`build_prompt` 里 (锁外): `sampler_data` 严格 base64 解码 (非法 400), 检查不超过 1MB; `wasm_sampler.compile(sampler_cpp)` 得到 wasm 字节 (编译错误转 400)。之后 wasm 和 `sampler_data` 作为 `glm.generate(wasm=, wasm_data=)` 传给 C++ (glm_generate 里拷贝, python 缓冲只需调用期间有效)。生成器正常耗尽后用 `glm.gen_error()` 查是否出错, 出错时抛 `BadRequest`: 非流式返回 400, 流式在已发出的 token 后发 error 事件。

### 2. 编译 (wasm_sampler.py)

与 qwen 相同: chroot (`sampler_rootfs.tar` 解压到 `--wasm-tmp-dir` 的独立子目录, `unshare --net`, `env -i`) + wasi-sdk clang++ (`-std=c++23 -O2 -fno-exceptions -fno-rtti`, reactor, 栈 1MB, 线性内存最大 1GB), 缓存 `<cache-dir>/wasm/<源码 sha256>.wasm` 永不删除, 编译后检查无导入。临时目录前缀是 `glm_wasm_`。

### 3. prelude.h

与 qwen 相同的结构 (替换 libc++ 的 `__libcpp_verbose_abort` 和 `operator new` / `delete` 消除 WASI 导入), 常量和导出改为 GLM 的: `GS_*` 常量、`gs_allowed` / `gs_half_to_float`、导出 `gs_logits_ptr` / `gs_output_ptr` / `gs_output_len_ptr` / `gs_alloc` / `gs_init` / `gs_sample`, logits 缓冲 `float gs_logits[154880]`, 输出缓冲 `uint8_t gs_output[4MB]` + `int gs_output_len` (wrapper 每次调用前清零)。

### 4. 运行时 (src/wasm_sampler.h)

- WAMR 2.4.5 静态编译进 `libglm.so` (环境变量 `WAMR_DIR` 指向源码, 不设置则 so 不支持自定义采样): fast interpreter + **thread-mgr** (下述超时需要), 关掉 WASI / libc-builtin / wasm 线程 / SIMD / AOT / JIT / 指令计数 / 硬件边界检查 (不装信号处理)。不注册任何 native 函数, 有导入的模块直接拒绝
- 与 qwen 的最大差异: 本 so 是 glibc 编译且引擎单序列, WAMR 的全部调用直接在常驻生成线程 (gen_loop) 里执行, 没有 qwen 的 musl worker / futex 那套 (qwen 是因为 so 是 musl 而调用方是 python 的 glibc 线程)
- **超时是真实墙钟** (qwen 是 20 亿条指令 ≈ 2s 的指令计数; 指令计数上限是 int, 放不下 5s, 所以换了机制): 一个看门狗线程, 每次 wasm 调用前 arm (初始化整体 5s, 每次 sample 0.5s), 到点 `wasm_runtime_terminate`, fast 解释器在下一个分支 / 调用检查点以 "terminated by user" 停下 (需要 thread-mgr 的 suspend flags)。直线型代码不经过检查点, 但函数体大小被 1MB 源码上限约束, 长时间执行必然有循环。已超时的调用即使恰好赶在边界返回也按超时算, 实例随请求失败一起卸载 (suspend flag 不会泄漏到下一个请求)
- 内存: WAMR 内部分配来自初始化时 mmap 的 1GB 内存池 (`Alloc_With_Pool`), 线性内存由 WAMR 自己 mmap; 第一次加载模块时才初始化 WAMR 和看门狗线程, 不用自定义采样就不占任何资源
- 加载 (每个请求一次, gen_run 开头): 卸载上一个实例 → 复制 wasm 字节 (WAMR 要求模块存续期间 buffer 有效) → load → 检查没有导入 → 实例化 (wasm 栈 1MB) → `_initialize` → 取 `gs_logits_ptr` 并检查缓冲在线性内存内 → 有 custom_data 时 `gs_alloc` 后复制进去 → `gs_init`。任何一步失败, 本请求不做 prefill, 没有任何 token。下一个请求不用自定义采样时卸载旧实例
- 采样: fp32 logits 原样 memcpy 进线性内存 (引擎原始输出不降精度; 每次重新换算地址, 用户代码可能 memory.grow), 调 `gs_sample`
- 自定义输出: 每次 `gs_init` / `gs_sample` 返回后读 `gs_output_len`, 做额度检查 (init 1MB, 每次 sample 前 += `2*(VOCAB+1000)`, 超过剩余额度或 4MB 报错), 从线性内存拷进输出 store (mmap 预留 virtual, 上限按 max_new 的总额度与 48GB 取小, 追加写永不搬移, 原子计数发布); python 在拿到 token 后用 `glm_wasm_out(idx, buf)` 随机读 (0 是 init, i+1 是第 i 个 token), 与生成线程无锁并发安全
- 返回值检查 (`glm.cpp` 的 `wasm_check`): 只接受普通文本 `[0, 154820)`、思考中的 `</think>` 154842、不在思考中时的三个结束 token (与内置采样的可采样集合相同); 思考状态由服务端按实际输出维护。不合法或 wasm 出错时生成就地结束 (已输出的 token 保留, 缓存照常收尾), 原因写进 `G_gen_err`, `glm_gen_error` 返回给 python
- 结束: 三个结束 token 遇到即结束 (与内置采样相同, 会写输出缓存点); 生成上限是上下文

### 5. 测试

`tests/test_wasm_sampler.py --base http://127.0.0.1:8001/v1` (需要服务带 `--sampler-rootfs` / `--cache-dir`), 覆盖: 编译错误和各种签名错误的提示、include 宿主机文件 (chroot 里不存在)、调用 WASI 函数、源码 / sampler_data 超过 1MB、`sample` 死循环 (0.5s 超时) / `sampler_init` / 全局构造死循环 (5s 超时)、越界、各种不合法返回值、第 6 次 sample 时 trap (非流式和流式)、按给定 token 序列输出 (开 / 关 thinking, 逐字节相同)、f32 贪心与内置 temperature=0 输出相同、top_k 示例同一种子输出相同、与内置采样混合并发排队; 输出通道的测试在 `tests/test_wasm_output.py` (全词表概率+调试信息、流式/非流式一致、空输出、额度累积、init 超额、超 4MB 缓冲); `--long` 另测一直不返回结束 token 时生成到上下文用完。

### 6. 用户交互的实现

涉及 [user_action.py](../user_action.py) (会话 / websocket / 服务线程, 两个仓库同一份)、`server.py`、[wasm_sampler.py](../wasm_sampler.py)、prelude、[src/wasm_sampler.h](../src/wasm_sampler.h) 的 `UserAction` 与 native 函数、`src/glm.cpp` 的 `glm_ua_*`、[tests/test_user_action.py](../tests/test_user_action.py)。

- **编译**: `compile(src, user_action)` 开启时在 prelude 前加 `#define GS_USER_ACTION 1` (缓存 key 含 prelude, 两种模式各自缓存), 编译后完整解析导入表, 只放行 `env.get_user_action / env.gs_time_us / env.gs_sleep_us`; 运行时加载再按同样的白名单检查一次 (加载时通道已绑定才算用户交互模式)
- **native 函数**: WAMR 初始化时 `wasm_runtime_register_natives("env", ...)` 注册, 只有用户交互模式的模块能导入; 实例的 custom data 是槽号; 地址自己检查范围, 出错 `wasm_runtime_set_exception` 终止 wasm
- **通道** (每槽一个, 只有原子变量 + futex): `get_user_action` 写好 native 地址后置状态 1 并唤醒 python 的服务线程; 服务线程 1→2 (读走 data) →3 (发给客户端) → 等接收队列 →2 (写进 result 或判断 -1) →4 完成; native 等到 4 返回。取消时 native 把 1 / 3 改成 5 (放弃) 后抛异常, 2 时等 python 做完 (python 只在 2 时读写线性内存, 阻塞期间 wasm 不运行, 线性内存不会变)
- **绑定**: python 在生成开始前 `bind` (已取消也照常绑定并带上取消标志, 加载 wasm 时直接失败, 不做 prefill) (GLM 在锁内, 绑定期间引擎只服务这一个请求), 生成完全结束后 `unbind`; 未绑定或已取消时 native 一律抛异常, 不会卡住
- **取消** (`glm_ua_close`): 置取消标志并唤醒全部等待方, 停止生成 (`G_gen_cancel`), 并在 wasm 正在执行时 `wasm_runtime_terminate` 打断 (看门狗同一个机制, 纯计算死循环也能停); `glm_cancel` 在通道已绑定时也走这里 (否则排空队列时会一直等阻塞的 native)
- **超时**: 用户交互模式的 `sample` 看门狗只登记实例不计时 (`wd_arm(-1)`), 供取消时打断
- **openai 连接**: 阻塞期间不写数据, 靠写失败发现不了断开, 所以每个会话一个线程 `poll(POLLRDHUP)` 监视请求的 socket (POLLHUP / POLLERR 也算), 对端关闭即取消; 写失败也取消; 不加 keepalive 等额外检测, 只认正式的断开 / 出错通知
- **取消即关闭两个连接**: `cancel` 发 websocket 关闭帧并 shutdown, 同时 shutdown openai 连接 (请求线程之后的写入失败, 按断开处理), 不等生成收尾 (qwen 的 prefill 中途不能打断, 不能等它)

### 7. 回退的实现

涉及 `server.py` (参数检查)、[user_action.py](../user_action.py) (绑定时把模式和 `backward_max_steps` 交给引擎, 输出转发)、[src/wasm_sampler.h](../src/wasm_sampler.h) (输出发布后唤醒)、`src/glm.cpp` 的 `gen_run`、[tests/test_backward.py](../tests/test_backward.py)。prelude 和编译不变。

- **模式**: python 绑定通道时带 `F_UA` / `F_BACK` 和 `backward_max_steps` (开了任意一种才绑定、才有 websocket); 回退模式的输出 store 调用次数上限放到 2^26 (回退会让调用次数多于 token 数, virtual 预留)
- **回退**: `sample` 返回负数时 检查后退回位置 (KV 和 indexer key 都按位置存, 之后的 step 直接覆盖), 从 logits 环 (最近 backward_max_steps + 1 个位置, 主机内存, 最多约 62MB, 每步 memcpy 一次) 取回该位置的 logits, 立即再调用 sample; 本引擎没有递归状态, 回退几乎没有代价
- **确认**: 引擎记两个数, 已生成 (含可能被回退的) 与已确认; 每个新 token 后: 非回退模式或状态 (思考 / 工具调用状态机) 变化 → 全部确认, 否则确认到 "已生成 - backward_max_steps"; 结束时全部确认。可回退数 = 已生成 - 已确认。生成线程只把已确认的 token 放进给 python 的队列, python 侧和 openai 接口的代码不用改。输出 KV 的定期写盘只写到已确认的位置, 结束时的输出缓存点照常 (此时全部已确认)
- **输出转发**: 每次调用的输出发布后 bump 通道的 `oc` (futex), python 转发线程醒来读新输出 (`<lib>_ua_out`), 转成 `sampler_output` 发出或排队; 发 `request_user_action` 前先把已发布的输出转发完 (同一把锁), 保证顺序。通道另有 `ld` 标志: 绑定时清零, wasm 加载并重置输出 store 后才置 1, 之前转发线程读不到 (否则会读到同一槽上一个请求留下的输出)
