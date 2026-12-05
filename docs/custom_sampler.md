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
