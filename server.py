#!/usr/bin/env python3
# OpenAI 兼容 chat completions 服务: 支持 system / 多轮 / tool 消息、函数调用 (tools, 它的存在与否是唯一开关)、temperature、seed、reasoning_effort / enable_thinking, 其余参数忽略
# 推理引擎是单序列全局状态 (NPU+CUDA 混合), 请求用全局锁串行处理, 并发请求在 python 排队等待而不报错
# 分词全部用自己的 glm_tok: 控制 token 只按 id 插入, 正文只按文本分词 (不可能产生控制 token)
# --cache-dir: 缓存目录 (输出 token 缓存 sqlite + 磁盘前缀缓存), 不指定则不启用
import os, sys, json, time, uuid, base64, codecs, ctypes, fcntl, shlex, random, shutil, sqlite3, hashlib, argparse, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import glm
import glm_tok
import wasm_sampler
import user_action

EFFORTS = ("low", "high", "max") # GLM 模板支持的 reasoning_effort (系统信息 "Reasoning Effort: Low/High/Max", 在序列最开头)
TOK_VER = "jtc.glm_dsa.v1_0" # 函数调用 raw_token_ids 的 tokenizer 版本标识 (版本一致才能直接用回传的 token 重建)
TPL_VER = "jtc.one_name_then_paired_key_value_key_first.v1_0" # raw_output 的模板层协议标识 ([函数名, 参数名, 参数值, ...], 协议一致才能用)
BW_MAX_LIMIT = 100 # backward_max_steps 的上限 (暂定)
SAMPLING = dict(temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0) # GLM 官方 generation_config, 客户端只能覆盖 temperature

G_args = None
G_lock = threading.Lock() # 整个推理串行
G_queue_lock = threading.Lock()
G_waiting = 0
G_cache_dir = None # 缓存目录 (--cache-dir), None 表示不启用
G_cache_lock = None # 缓存目录锁文件的 fd, 进程生命周期内一直持有
G_tokdb = None # 输出 token 缓存 (sqlite3, 在缓存目录里): 文本的 sha256 -> 生成时的 token 序列; 进程内只打开一次, 所有线程共用
G_tokdb_lock = threading.Lock()


class BadRequest(Exception):
    pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def open_tokdb(d): # 输出 token 缓存: 表里每行是 (文本 utf-8 的 sha256, token 序列每个 3 字节小端), 不存类型 (思考和正文各存一行)
    global G_tokdb
    G_tokdb = sqlite3.connect(os.path.join(d, "output_tokens.sqlite3"), check_same_thread=False, isolation_level=None) # autocommit, 各线程用 G_tokdb_lock 串行
    G_tokdb.execute("CREATE TABLE IF NOT EXISTS output_tokens (key BLOB PRIMARY KEY, tokens BLOB NOT NULL) WITHOUT ROWID")


def tokdb_get(text): # 查到返回 token 列表, 否则 None; 没启用缓存时总是 None
    if G_tokdb is None:
        return None
    with G_tokdb_lock:
        r = G_tokdb.execute("SELECT tokens FROM output_tokens WHERE key = ?", (hashlib.sha256(text.encode("utf-8")).digest(),)).fetchone()
    return None if r is None else [int.from_bytes(r[0][i:i + 3], "little") for i in range(0, len(r[0]), 3)]


def tokdb_put(text, ids): # 已有同样的文本就覆盖
    with G_tokdb_lock:
        G_tokdb.execute("INSERT OR REPLACE INTO output_tokens (key, tokens) VALUES (?, ?)", (hashlib.sha256(text.encode("utf-8")).digest(), b"".join(t.to_bytes(3, "little") for t in ids)))


def save_output(dec, p): # 生成结束 (含客户端断开) 时把这次的输出存进输出 token 缓存: 开 thinking 时思考和正文各一行, 否则只有正文
    # 续写时被续的字段存 已提交部分 + 生成部分 拼接的整体 (key 是拼接后的文本, token 是 prompt 里续写段用的 + 生成的), 将来回传完整内容可以逐 token 还原
    if G_tokdb is None:
        return
    r_text, r_ids = dec.reasoning, dec.ids["reasoning_content"]
    c_text, c_ids = dec.content, dec.ids["content"]
    if p["cont"] == "reasoning":
        r_text, r_ids = p["cont_text"] + r_text, p["cont_ids"] + r_ids
    elif p["cont"] == "content":
        c_text, c_ids = p["cont_text"] + c_text, p["cont_ids"] + c_ids
    if dec.thinking:
        tokdb_put(r_text, r_ids)
    tokdb_put(c_text, c_ids)


def render_content(content): # 返回片段列表, ("u", 字符串) 是正文; 只支持文本 (本引擎没有多模态输入)
    if isinstance(content, str):
        return [("u", content)]
    if content is None:
        return []
    if isinstance(content, list):
        parts = []
        for it in content:
            if it.get("type") != "text" or not isinstance(it.get("text"), str):
                raise BadRequest(f"不支持的 content 类型: {it.get('type')} (本模型只有文本输入)")
            parts.append(("u", it["text"]))
        return parts
    raise BadRequest("Unexpected content type.")


def tool_fn(tool): # OpenAI 的 {"type": "function", "function": {...}} 或直接函数对象 -> 函数对象 (与官方模板的解包一致)
    return tool["function"] if isinstance(tool.get("function"), dict) else tool


def tools_block(tools): # 序列开头的 tools 系统块 (与官方模板渲染逐字一致), 返回 seq 片段; 指令里的结构 token 按 id 插入 (官方整段编码也会得到控制 token)
    # 工具 JSON: 按插入顺序、跳过 defer_loading / strict 两个 key, 值用 json.dumps(ensure_ascii=False) (transformers 的 tojson); 这些是结构文本, 不查输出 token 缓存
    C = glm_tok.CTL
    lines = []
    for t in tools:
        f = tool_fn(t)
        if f.get("defer_loading"): # 模板: defer_loading 的工具不进 <tools>
            continue
        lines.append("{" + ", ".join(f'"{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in f.items() if k not in ("defer_loading", "strict")) + "}\n")
    return [C["<|system|>"], "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + "".join(lines) + "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n",
            C["<tool_call>"], "{function-name}", C["<arg_key>"], "{arg-key-1}", C["</arg_key>"], C["<arg_value>"], "{arg-value-1}", C["</arg_value>"],
            C["<arg_key>"], "{arg-key-2}", C["</arg_key>"], C["<arg_value>"], "{arg-value-2}", C["</arg_value>"], "...", C["</tool_call>"]]


def tool_props(tools): # {函数名: {参数名: schema 类型}}, 生成侧参数值按它解析类型 (string / 未声明 -> 原样字符串, 其它 -> json.loads 失败则原样)
    out = {}
    for t in tools or []:
        f = tool_fn(t)
        params = f.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(f.get("name"), str):
            out[f["name"]] = {k: v.get("type") if isinstance(v, dict) else None for k, v in (props if isinstance(props, dict) else {}).items()}
    return out


def ids_b64(ids): # token 序列 -> int24 小端 base64 (与输出 token 缓存同一编码)
    return base64.b64encode(b"".join(t.to_bytes(3, "little") for t in ids)).decode()


def b64_ids(s): # int24 小端 base64 -> token 列表, 不合法时 BadRequest
    try:
        b = base64.b64decode(s, validate=True)
    except (ValueError, TypeError) as e:
        raise BadRequest(f"raw_token_ids 的 base64 不合法: {e}")
    if len(b) % 3:
        raise BadRequest(f"raw_token_ids 解码后 {len(b)} 字节, 不是 3 的倍数 (int24 小端)")
    return [int.from_bytes(b[i:i + 3], "little") for i in range(0, len(b), 3)]


def tool_call_seq(tc): # 历史 assistant 的一个 tool_call -> seq 片段: raw_token_ids (tokenizer_match_version 匹配) > raw_output (template_level_protocol 匹配) > name/arguments; 文本都不查输出 token 缓存
    C = glm_tok.CTL
    if isinstance(tc.get("raw_token_ids"), list) and tc.get("tokenizer_match_version") == TOK_VER:
        segs = tc["raw_token_ids"]
        if not segs or len(segs) % 2 == 0 or any(not isinstance(s, str) for s in segs):
            raise BadRequest("raw_token_ids 必须是奇数个 (≥1) int24 base64 字符串的列表 [函数名, 参数名, 参数值, ...]")
        segs = [("t", b64_ids(s)) for s in segs]
    elif isinstance(tc.get("raw_output"), list) and tc.get("template_level_protocol") == TPL_VER:
        segs = tc["raw_output"]
        if not segs or len(segs) % 2 == 0 or any(not isinstance(s, str) for s in segs):
            raise BadRequest("raw_output 必须是奇数个 (≥1) 字符串的列表 [函数名, 参数名, 参数值, ...]")
    else:
        f = tool_fn(tc)
        name = f.get("name")
        if not isinstance(name, str):
            raise BadRequest("tool_calls 的 function 必须有字符串 name (或提供 raw_output / raw_token_ids)")
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError as e:
                raise BadRequest(f"tool_calls 的 arguments 不是合法 JSON: {e}")
        if not isinstance(args, (dict, type(None))):
            raise BadRequest("tool_calls 的 arguments 必须是 JSON 对象 (或其字符串)")
        segs = [name]
        for k, v in (args or {}).items():
            segs += [k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)] # 模板规则: string 原样, 其它 tojson
    seq = [C["<tool_call>"], segs[0]]
    for j in range(1, len(segs), 2):
        seq += [C["<arg_key>"], segs[j], C["</arg_key>"], C["<arg_value>"], segs[j + 1], C["</arg_value>"]]
    return seq + [C["</tool_call>"]]


def check_tool_flow(msgs): # 带 tool_calls 的 assistant 后面必须紧跟数量相等、顺序一致的 tool 结果 (双方都有 id 时按位置比对); 不跟在 tool_calls 后面的游离 tool 消息块维持原有的宽松渲染
    for i, m in enumerate(msgs):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        if not isinstance(m["tool_calls"], list):
            raise BadRequest("tool_calls 必须是列表")
        if i == len(msgs) - 1:
            raise BadRequest("最后一条消息是带 tool_calls 的 assistant: 函数调用不支持续写, 必须先回传全部调用结果")
        j = i + 1
        while j < len(msgs) and msgs[j]["role"] == "tool":
            j += 1
        n, want = j - (i + 1), m["tool_calls"]
        if n != len(want):
            raise BadRequest(f"第 {i + 1} 条消息 (assistant) 有 {len(want)} 个函数调用, 后面必须紧跟同样数量的 tool 结果 (收到 {n} 条)")
        for k in range(n):
            a, b = want[k].get("id"), msgs[i + 1 + k].get("tool_call_id")
            if isinstance(a, str) and isinstance(b, str) and a != b:
                raise BadRequest(f"第 {i + 2 + k} 条消息 (tool) 的 tool_call_id ({b}) 与调用顺序不符 (这个位置应是 {a})")


def build_tokens(msgs, enable_thinking, effort, cont=None, cont_out=None, tools=None): # 按 chat_template.jinja 的结构直接拼 token, 但 assistant 历史不做模板的 strip, 按生成提示 + 模型原样生成的内容还原
    # 正文只用 glm_tok.encode 按文本分词 (不可能产生控制 token), 控制 token 由这里按 id 插入; 每段正文先查输出 token 缓存, 查到就直接用生成时的 token 序列
    # cont: 续写 ("content" / "reasoning", build_prompt 算好): 结尾的 assistant 轮不闭合、不加生成提示, 模型从提交的内容往后继续
    # cont_out: 续写时传入 dict, 返回被续字段的文本 (text) 和它在 prompt 里的 token (ids), 结束后与生成部分拼接存回输出 token 缓存
    if cont_out is None:
        cont_out = {}
    C = glm_tok.CTL
    seq = [C["[gMASK]"], C["<sop>"], C["<|system|>"], f"Reasoning Effort: {effort.capitalize()}"] # 序列最开头的系统信息, 改 effort 整个前缀都变
    if tools:
        seq += tools_block(tools) # 紧跟 effort 的独立 <|system|> 块 (独立缓存段), 多轮保持 tools 逐字节不变才有缓存
    for i, m in enumerate(msgs):
        c = render_content(m["content"])
        if m["role"] == "system":
            seq += [C["<|system|>"]] + c
        elif m["role"] == "user":
            seq += [C["<|user|>"]] + c
        elif m["role"] == "assistant": # 还原成当时的生成提示 + 模型原样生成的内容 (本服务返回的 reasoning_content / content 都是原样的)
            rc = m.get("reasoning_content")
            if cont is not None and i == len(msgs) - 1: # 续写: 本轮不闭合, 从提交的内容往后继续生成; rc 没提交按空串 (token 上与非思考轮次的 <think></think> 相同); 被续的字段合并成一个续写段 ("c")
                if cont == "content":
                    cont_out["text"] = "".join(x[1] for x in c) # render_content 已保证全是文本
                    seq += [C["<|assistant|>"], C["<think>"], ("u", rc if isinstance(rc, str) else ""), C["</think>"], ("c", cont_out["text"])]
                else:
                    cont_out["text"] = rc
                    seq += [C["<|assistant|>"], C["<think>"], ("c", rc)]
            else:
                if isinstance(rc, str): # 有 reasoning_content (不管是否为空) 就是开 thinking 的轮次
                    seq += [C["<|assistant|>"], C["<think>"], ("u", rc), C["</think>"]] + c
                else: # 没有 reasoning_content 字段: 不开 thinking 的轮次, 生成提示是 <think></think>
                    seq += [C["<|assistant|>"], C["<think>"], C["</think>"]] + c
                for tc in m.get("tool_calls") or []: # 函数调用紧跟正文 (无分隔), 按 tool_call_seq 的优先级重建
                    seq += tool_call_seq(tc)
        elif m["role"] == "tool":
            if not i or msgs[i - 1]["role"] != "tool": # 连续 tool 消息共用一个 <|observation|> (整块是一个缓存段)
                seq += [C["<|observation|>"]]
            seq += [C["<tool_response>"]] + [x[1] for x in c] + [C["</tool_response>"]] # 结果文本不查输出 token 缓存 (纯结构文本分词)
        else:
            raise BadRequest("Unexpected message role.")
    if cont is None:
        seq += [C["<|assistant|>"], C["<think>"]] + ([] if enable_thinking else [C["</think>"]]) # 生成提示; 不开 thinking 时直接闭合 (同模板历史里的非思考轮次)
    ids, buf = [], []
    for x in seq + [None]:
        if isinstance(x, str):
            buf.append(x)
            continue
        if isinstance(x, tuple): # 正文: 输出 token 缓存里有就用存下的 token 序列 (之前的文本先单独分词); 没有就和两边的结构文本一起整段分词
            if x[0] == "t": # 函数调用的 raw_token_ids 段: 原样拼接, 不查输出 token 缓存
                ids += glm_tok.encode("".join(buf)) + x[1]
                buf = []
                continue
            hit = tokdb_get(x[1])
            if x[0] == "c": # 续写段: 一定在开头切开单独分词 (与生成时的边界一致, 缓存里有就用生成时的 token), 记进 cont_out
                cont_out["ids"] = hit if hit is not None else glm_tok.encode(x[1])
                ids += glm_tok.encode("".join(buf)) + cont_out["ids"]
                buf = []
                continue
            if hit is None:
                buf.append(x[1])
                continue
            ids += glm_tok.encode("".join(buf)) + hit
            buf = []
            continue
        ids += glm_tok.encode("".join(buf)) # 两个控制 token 之间的文本整段分词 (与官方在 added token 处切开后各段分词相同)
        buf = []
        if x is None:
            break
        ids.append(x)
    return ids


def convert_messages(messages): # OpenAI 格式 -> 模板格式
    out = []
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role")
        msg = {"role": role, "content": m.get("content")}
        if isinstance(m.get("reasoning_content"), str):
            msg["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"): # 空列表等同没有
            msg["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    return out


def lock_holder(path): # 从 /proc/locks 按 inode 找持有 flock 的进程, 返回 "pid N, 命令 ..." 或找不到的说明
    st = os.stat(path)
    dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    pids = [l.split()[4] for l in open("/proc/locks") if " FLOCK " in l and l.split()[5] == dev] # 格式: 序号: FLOCK ADVISORY WRITE pid 主:次:inode 起 止
    if not pids:
        return "在 /proc/locks 里找不到持有者"
    out = []
    for pid in pids:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            out.append(f"pid {pid}, 命令 {shlex.join(x.decode(errors='replace') for x in cmd if x)}")
        except OSError:
            out.append(f"pid {pid} (找不到该进程, 可能在其他 pid 命名空间)")
    return "; ".join(out)


def open_cache_dir(d): # 缓存目录: 必须是 (不存在且上级存在) / 空目录 / 有 cache.lock (空文件, 只用来 flock) 的目录之一, 否则退出; 加文件锁, 已被占用时打印占用者并退出
    global G_cache_lock
    d = os.path.abspath(d)
    lock = os.path.join(d, "cache.lock")
    if not os.path.exists(d):
        if not os.path.isdir(os.path.dirname(d)):
            log(f"❌ 缓存目录 {d} 的上级目录不存在")
            os._exit(1)
        os.mkdir(d)
    elif not os.path.isdir(d) or (os.listdir(d) and not os.path.isfile(lock)):
        log(f"❌ 缓存目录 {d} 不是空目录, 也没有 cache.lock, 不是本程序的缓存目录, 拒绝使用")
        os._exit(1)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"❌ 缓存目录 {d} 已被其他进程占用: {lock_holder(lock)}")
        os._exit(1)
    G_cache_lock = fd
    shutil.rmtree(os.path.join(d, "tmp"), ignore_errors=True) # 上次进程没写完的临时文件
    os.mkdir(os.path.join(d, "tmp"))
    return d


def thinking_options(body): # 返回 (enable_thinking, reasoning_effort); effort 进序列最开头的系统信息, 与是否 thinking 无关
    ctk = body.get("chat_template_kwargs") or {}
    enable = body.get("enable_thinking", ctk.get("enable_thinking", True))
    effort = body.get("reasoning_effort", ctk.get("reasoning_effort"))
    if effort in ("none", "minimal"): # OpenAI 的关思考取值 -> 不开 thinking, effort 用默认
        enable, effort = False, None
    if effort is not None and effort not in EFFORTS:
        raise BadRequest(f"不支持的 reasoning_effort: {effort}, 支持 {list(EFFORTS)} (以及 none / minimal 表示关闭思考)")
    if not isinstance(enable, bool):
        raise BadRequest("enable_thinking 必须是 true / false")
    return enable, (effort if effort is not None else "max") # 模板默认 max


def build_prompt(body): # 锁外执行: 解析消息、拼 token (build_tokens)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages 不能为空")
    msgs = convert_messages(messages)
    tools = body.get("tools") # tools 的存在与否是函数调用的唯一开关 (tool_choice 等一律忽略); 带了就必须是非空列表
    if tools is not None and (not isinstance(tools, list) or not tools or any(not isinstance(t, dict) for t in tools)):
        raise BadRequest("tools 必须是非空的对象列表 (不需要函数调用就不要带这个 key)")
    check_tool_flow(msgs)
    enable_thinking, effort = thinking_options(body)
    cont = None # 续写: 最后一条是 assistant 就一定是续写, 有 content (含空串) 从正文继续, 否则有 reasoning_content (含空串) 在思考内继续; 此时 enable_thinking 被忽略 (全貌由提交内容确定), effort 照常进开头的系统信息
    if msgs[-1]["role"] == "assistant":
        if msgs[-1]["content"] is not None:
            cont = "content"
        elif "reasoning_content" in msgs[-1]:
            cont = "reasoning"
        else:
            raise BadRequest("最后一条 assistant 消息没有 content 也没有 reasoning_content, 无法续写")
        enable_thinking = cont == "reasoning" # is_thinking: 正文续写已过思考, 思考内续写从思考中继续
    cont_out = {}
    ids = build_tokens(msgs, enable_thinking, effort, cont, cont_out, tools)
    temp = body.get("temperature")
    sp = dict(SAMPLING)
    if temp is not None:
        if not isinstance(temp, (int, float)) or temp < 0:
            raise BadRequest("temperature 必须是非负数")
        sp["temperature"] = float(temp)
    seed = body.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise BadRequest("seed 必须是整数")
    wasm, wasm_data = None, None
    sopt = body.get("sample_options") # 自定义采样的选项; enable_user_action: 允许 sample 里调用 get_user_action (经 websocket 让客户端参与, 见 user_action.py)
    if sopt is not None and not isinstance(sopt, dict):
        raise BadRequest("sample_options 必须是对象")
    ua, back = (sopt or {}).get("enable_user_action", False), (sopt or {}).get("enable_backward", False) # enable_backward: sample 返回 -n 表示回退 n 个 (openai 只发已确认的 token, 自定义输出改经 websocket 发)
    for k, v in (("enable_user_action", ua), ("enable_backward", back)):
        if not isinstance(v, bool):
            raise BadRequest(f"sample_options.{k} 必须是 true / false")
        if v and body.get("sampler_cpp") is None:
            raise BadRequest(f"sample_options.{k} 只能和 sampler_cpp 一起用")
    bw_max = (sopt or {}).get("backward_max_steps") # 回退模式必填: 最多回退的 token 数 [1, BW_MAX_LIMIT], 也是确认的滞后量
    if back and (bw_max is None or isinstance(bw_max, bool) or not isinstance(bw_max, int) or not 1 <= bw_max <= BW_MAX_LIMIT):
        raise BadRequest(f"开了 sample_options.enable_backward 时必须给 sample_options.backward_max_steps (整数, 1 ~ {BW_MAX_LIMIT}), 当前 {bw_max!r}")
    if not back and bw_max is not None:
        raise BadRequest("sample_options.backward_max_steps 只能和 enable_backward 一起用")
    if body.get("sampler_cpp") is not None: # 自定义采样: C++ 源码 (接口见 wasm_sampler/prelude.h), 服务端编译成 wasm (有缓存), 代替内置采样; sampler_data: 交给 sampler_init 的二进制 (base64)
        sd = body.get("sampler_data")
        if sd is not None:
            if not isinstance(sd, str):
                raise BadRequest("sampler_data 必须是 base64 字符串")
            try:
                wasm_data = base64.b64decode(sd, validate=True)
            except ValueError as e:
                raise BadRequest(f"sampler_data 的 base64 不合法: {e}")
            if len(wasm_data) > wasm_sampler.MAX_DATA:
                raise BadRequest(f"sampler_data 解码后 {len(wasm_data)} 字节, 超过上限 {wasm_sampler.MAX_DATA}")
        t0 = time.time()
        try:
            wasm = wasm_sampler.compile(body["sampler_cpp"], ua)
        except wasm_sampler.CompileError as e:
            raise BadRequest(f"自定义采样编译失败: {e}")
        log(f"ℹ️ 自定义采样模块 {len(wasm)} 字节, 编译 (或读缓存) {time.time() - t0:.2f}s, sampler_data {len(wasm_data) if wasm_data else 0} 字节")
    elif body.get("sampler_data") is not None:
        raise BadRequest("sampler_data 只能和 sampler_cpp 一起用")
    so = body.get("stream_options")
    cache = glm.cache_plan(ids) if G_cache_dir is not None else None # 磁盘前缀缓存的缓存点 (消息边界)
    return {"ids": ids, "thinking": enable_thinking, "cont": cont, "cont_text": cont_out.get("text", ""), "cont_ids": cont_out.get("ids", []),
            "tools": tools is not None, "tool_props": tool_props(tools),
            "effort": effort, "sampling": sp, "seed": seed, "cache": cache, "wasm": wasm, "wasm_data": wasm_data, "user_action": ua, "backward": back, "bw_max": bw_max or 0, "wout": wasm is not None and not back,
            "log_experts": bool(body.get("log_experts")), "include_usage": bool(isinstance(so, dict) and so.get("include_usage"))}


def make_usage(p, n_out): # OpenAI 格式的 usage (生成结束后调用); cached_tokens 用 OpenAI 的名字, 其余是前缀缓存统计
    hit, w_in, w_out = glm.cache_stats() if p["cache"] is not None else (0, 0, 0)
    n_in = len(p["ids"])
    return {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out,
            "prompt_tokens_details": {"cached_tokens": hit, "uncached_tokens": n_in - hit, "cache_written_tokens": w_in},
            "completion_tokens_details": {"cache_written_tokens": w_out}}


def generate_tokens(p): # 生成器, 逐个返回 (token id, 自定义采样输出 bytes 或 None); 锁内执行; 生成在 C++ 后台线程, 客户端断开时经 generator close 取消
    if len(p["ids"]) >= glm.ctx():
        raise BadRequest(f"prompt 长度 {len(p['ids'])} 超出上下文 {glm.ctx()}")
    n = 0
    wbuf = ctypes.create_string_buffer(4 << 20) if p["wout"] else None # 自定义输出的取数缓冲 (单次 ≤ 4MB)
    ua = p.get("ua")
    if ua is not None: # 用户交互: 生成期间绑定引擎的通道 (锁内, 生成完全结束后才解绑)
        ua.bind(0)
    g = glm.generate(p["ids"], glm.ctx() - len(p["ids"]), thinking=p["thinking"], seed=(p["seed"] if p["seed"] is not None else random.getrandbits(63)), cache=p["cache"],
                     tools=p["tools"], wasm=p["wasm"], wasm_data=p["wasm_data"], log_experts=p["log_experts"], **p["sampling"])
    try:
        for tok in g:
            n += 1
            if p["wout"] and n == 1:
                p["wasm_init_out"] = glm.wasm_out(0, wbuf) # sampler_init 的输出 (第一个 token 已出, 一定可用)
            yield tok, glm.wasm_out(n, wbuf) if p["wout"] else None # 第 i 个 token 是第 i+1 次调用
    finally:
        g.close() # 取消并排空, 返回时生成已完全结束
        if ua is not None:
            ua.unbind()
    if ua is not None and ua.reason: # websocket / openai 连接关闭导致的取消
        raise BadRequest(f"{ua.reason} (已生成 {n} 个 token)")
    err = glm.gen_error() # 自定义采样出错时生成提前结束: 非流式 400, 流式在已发出的 token 后发 error 事件
    if err is not None:
        raise BadRequest(f"自定义采样出错 (已生成 {n} 个 token): {err}")


class Decoder: # 增量解码 (按字节, 标准库 utf-8 增量解码器), 遇到 </think> 切换到正文; 文本原样, 不去掉任何字符
    def __init__(self, thinking):
        self.thinking = thinking
        self.in_reasoning = thinking
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace") # 多字节字符不完整时暂缓, 非法字节换成 U+FFFD (与 HF 解码相同)
        self.reasoning = ""
        self.content = ""
        self.ids = {"reasoning_content": [], "content": []} # 每个字段生成的 token (不含划分两段的 </think> 和停止 token), 存进输出 token 缓存
        self.tool_toks = [] # 函数调用段的全部 token (从第一个 <tool_call> 起, 不含最后的停止 token); 不进上面的文本和 ids (不进输出 token 缓存)

    def add(self, field, new):
        if field == "reasoning_content":
            self.reasoning += new
        else:
            self.content += new
        return field, new

    def push(self, tok): # 返回 (字段名, 新增文本): 每个 token 都返回一次, 没有新增文本 (</think>、停止 token、字符还不完整) 时是空串; 函数调用段的 token 一律返回空串 (流式借此保活)
        if not self.tool_toks and tok == glm_tok.CTL["<tool_call>"]: # 进入函数调用段 (状态机保证此时思考已结束): 正文还不完整的字节先吐出来
            self.tool_toks.append(tok)
            new = self.dec.decode(b"", final=True)
            self.dec.reset()
            return self.add("content", new)
        if self.tool_toks:
            if tok not in glm.EOS_IDS:
                self.tool_toks.append(tok)
            return "content", ""
        field = "reasoning_content" if self.in_reasoning else "content"
        if tok in glm.EOS_IDS or (self.in_reasoning and tok == glm.THINK_END): # 停止 token / </think> 本身不进文本, 之前还不完整的字节吐出来 (U+FFFD), 不丢
            new = self.dec.decode(b"", final=True)
            self.dec.reset()
            self.in_reasoning = self.in_reasoning and tok != glm.THINK_END
            return self.add(field, new)
        self.ids[field].append(tok)
        return self.add(field, self.dec.decode(glm_tok.token_bytes(tok)))

    def finish(self): # 输出没有以停止 token 结束 (长度上限) 时, 剩下不完整的字节; 返回 (字段名, 文本)
        return self.add("reasoning_content" if self.in_reasoning else "content", self.dec.decode(b"", final=True))


def parse_tool_calls(toks, props): # 生成的函数调用段 -> OpenAI tool_calls (结构由采样状态机保证); 函数名/参数名/参数值都是原文, 不 strip
    # 参数值类型按 props (tool_props): 声明了非 string 类型才 json.loads (失败保持字符串), string / 未声明一律原样字符串; 重复参数名后者覆盖前者 (JSON 对象装不下重复)
    # 每个调用带 4 个自定义 key: raw_output ([函数名, 参数名, 参数值, ...] 原文) + template_level_protocol, raw_token_ids (每段 int24 小端 base64) + tokenizer_match_version; 回传时按它们精确重建
    C = glm_tok.CTL
    calls, segs = [], None # segs: 当前调用的各文本段 token
    for t in toks:
        if t == C["<tool_call>"]:
            segs = [[]]
        elif t in (C["<arg_key>"], C["<arg_value>"]):
            segs.append([])
        elif t == C["</tool_call>"]: # 一个调用完整结束 (长度上限截断的未完成调用直接丢弃)
            texts = [b"".join(glm_tok.token_bytes(x) for x in s).decode("utf-8", "replace") for s in segs]
            pr = props.get(texts[0]) or {}
            args = {}
            for j in range(1, len(texts), 2):
                k, v = texts[j], texts[j + 1]
                if pr.get(k) not in (None, "string"):
                    try:
                        v = json.loads(v)
                    except ValueError:
                        pass
                args[k] = v
            calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": texts[0], "arguments": json.dumps(args, ensure_ascii=False)},
                          "raw_output": texts, "template_level_protocol": TPL_VER, "raw_token_ids": [ids_b64(s) for s in segs], "tokenizer_match_version": TOK_VER})
            segs = None
        elif t not in (C["</arg_key>"], C["</arg_value>"]) and segs is not None:
            segs[-1].append(t)
    return calls


class Handler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True # 流式每 token 一个小包; 本机回环实测开关无差别, 只是预防远程访问时 Nagle 与延迟 ACK 互锁
    hdr_sent = False # 非流式的用户交互请求一开始就回了响应头 (要带 sampler-ws-url), 之后 send_json 只写正文

    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        if not self.hdr_sent: # 已经回过响应头时 (状态码已是 200) 只写正文
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, code, msg):
        self.send_json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}})

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self.send_json(200, {"object": "list", "data": [{"id": G_args.model_name, "object": "model", "created": int(time.time()), "owned_by": "local"}]})
            return
        if self.path.rstrip("/") == "/health":
            self.send_json(200, {"status": "ok"})
            return
        if self.path.startswith("/sampler_ws/") and user_action.ws_handle(self, self.path[len("/sampler_ws/"):]): # 用户交互的 websocket, 连接期间一直在这里
            return
        self.send_error_json(404, f"未知路径 {self.path}")

    def do_POST(self):
        global G_waiting
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self.send_error_json(404, f"未知路径 {self.path}")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            p = build_prompt(body)
        except (BadRequest, json.JSONDecodeError) as e:
            self.send_error_json(400, str(e))
            return
        except Exception as e:
            log(f"❌ 预处理失败: {e!r}")
            self.send_error_json(400, f"请求处理失败: {e}")
            return
        stream = bool(body.get("stream"))
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        p["rid"] = rid[-8:]
        with G_queue_lock:
            G_waiting += 1
            ahead = G_waiting - 1
        if ahead > 0:
            log(f"⏳ {rid[-8:]} 排队等待, 前面 {ahead} 个请求")
        ua = None
        if p["user_action"] or p["backward"]: # 用户交互 / 回退: 响应头一开始就带 websocket 地址 (非流式也提前回头, 之后出错也只能是 200 + error 正文)
            ua = p["ua"] = user_action.Session(self.headers.get("Host") or "%s:%d" % self.connection.getsockname()[:2], p["user_action"], p["backward"], p["bw_max"])
        if stream or ua: # 先回响应头, 客户端排队期间也不会超时报错
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8" if stream else "application/json; charset=utf-8")
            if stream:
                self.send_header("Cache-Control", "no-cache")
            if ua:
                self.send_header("sampler-ws-url", ua.url)
            self.end_headers()
            self.hdr_sent = not stream
            if ua:
                ua.watch(self.connection)
        try:
            with G_lock:
                log(f"ℹ️ {rid[-8:]} 开始: prompt {len(p['ids'])} tokens, thinking={p['thinking']}{', 续写 ' + p['cont'] if p['cont'] else ''}{f', tools {len(p['tool_props'])}' if p['tools'] else ''}, effort={p['effort']}, {'自定义采样 (wasm)' if p['wasm'] else p['sampling']}, seed={p['seed']}")
                if stream:
                    self.handle_stream(p, rid)
                else:
                    self.handle_normal(p, rid)
        except BadRequest as e:
            if ua and ua.reason: # 用户交互已取消: 两个连接都已被关闭, 不再写回
                log(f"⚠️ {rid[-8:]} {e}")
            elif stream:
                self.write_sse({"error": {"message": str(e), "type": "invalid_request_error"}})
            else:
                self.send_error_json(400, str(e))
        except (BrokenPipeError, ConnectionResetError):
            log(f"⚠️ {rid[-8:]} 客户端断开, 停止生成")
            if ua: # 用户交互: openai 连接发送失败也是取消, 关闭 websocket
                ua.cancel("openai 连接发送失败, 请求取消")
        except Exception as e:
            log(f"❌ {rid[-8:]} 推理失败: {e!r}")
            if not stream and not (ua and ua.reason): # 用户交互已取消时连接已被关闭, 不再写回
                self.send_error_json(500, f"推理失败: {e}")
        finally:
            if ua:
                ua.end()
            with G_queue_lock:
                G_waiting -= 1

    def write_sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def handle_normal(self, p, rid):
        dec = Decoder(p["thinking"])
        n_out, last, souts = 0, None, []
        for tok, sout in generate_tokens(p):
            n_out += 1
            last = tok
            dec.push(tok)
            if p["wout"]:
                souts.append(base64.b64encode(sout or b"").decode())
        dec.finish()
        save_output(dec, p)
        calls = parse_tool_calls(dec.tool_toks, p["tool_props"]) if dec.tool_toks else []
        msg = {"role": "assistant", "content": dec.content}
        if calls:
            msg["tool_calls"] = calls
        if p["thinking"]:
            msg["reasoning_content"] = dec.reasoning
        out = {
            "id": rid, "object": "chat.completion", "created": int(time.time()), "model": G_args.model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else ("stop" if last in glm.EOS_IDS else "length")}],
            "usage": make_usage(p, n_out),
        }
        if p["log_experts"]: # [token][75 层][8 个 uint8 专家 id], 从 start 位置起 (命中的没有); 最后一个输出 token 没做前向, 不在其中
            out["experts"] = {"start": glm.experts_start(), "data": base64.b64encode(glm.experts_data(0, glm.experts_n())).decode()}
        if p["wout"]: # 自定义采样的输出: init 一条 + 每 token 一条 (base64, 没写就是空串)
            out["sampler_init_output"] = base64.b64encode(p.get("wasm_init_out") or b"").decode()
            out["sampler_outputs"] = souts
        self.send_json(200, out)

    def handle_stream(self, p, rid):
        base = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": G_args.model_name}
        self.write_sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        dec = Decoder(p["thinking"])
        last, n_out = None, 0
        gen = generate_tokens(p)
        try:
            for tok, sout in gen: # 每个输出 token (含停止 token) 发一次, 没有新增文本时发空串
                if p["log_experts"] and last is None: # 第一个 token 已出 = prefill 完成, 输入部分的专家记录在第一个 token chunk 之前单独发 (choices 为空)
                    s = glm.experts_start()
                    self.write_sse({**base, "choices": [], "experts": {"start": s, "data": base64.b64encode(glm.experts_data(0, len(p["ids"]) - s)).decode()}})
                last = tok
                n_out += 1
                field, new = dec.push(tok)
                chunk = {**base, "choices": [{"index": 0, "delta": {field: new}, "finish_reason": None}]}
                if p["wout"]: # 自定义采样的输出 (base64, 没写就是空串); init 的输出挂在第一个 token 上 (不人造多余的消息)
                    chunk["sampler_output"] = base64.b64encode(sout or b"").decode()
                    if n_out == 1:
                        chunk["sampler_init_output"] = base64.b64encode(p.get("wasm_init_out") or b"").decode()
                self.write_sse(chunk)
        finally:
            gen.close() # 客户端断开时也会走到这里, 结束生成并释放锁
            field, rest = dec.finish()
            save_output(dec, p) # 客户端断开时也存 (客户端可能保留了已收到的部分)
        if p["log_experts"] and last is not None: # 输出部分的专家记录 (最后一个输出 token 没做前向, 不在其中)
            off = len(p["ids"]) - glm.experts_start()
            self.write_sse({**base, "choices": [], "experts": {"start": len(p["ids"]), "data": base64.b64encode(glm.experts_data(off, max(glm.experts_n() - off, 0))).decode()}})
        calls = parse_tool_calls(dec.tool_toks, p["tool_props"]) if dec.tool_toks else []
        if calls: # 函数调用不逐 token 流式 (段内每个 token 已发过空串保活), 攒完整后一次性发
            self.write_sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": k, **c} for k, c in enumerate(calls)]}, "finish_reason": None}]})
        fin = {**base, "choices": [{"index": 0, "delta": {field: rest}, "finish_reason": "tool_calls" if calls else ("stop" if last in glm.EOS_IDS else "length")}]} # rest: 截断时剩下的不完整字节 (U+FFFD), 一般为空串
        if p["include_usage"]: # OpenAI: stream_options.include_usage 时在 [DONE] 前单独发一个 choices 为空、带 usage 的 chunk
            self.write_sse(fin)
            self.write_sse({**base, "choices": [], "usage": make_usage(p, n_out)})
        else: # 没要求时附在最后一个 chunk 上 (不会让只读 choices[0] 的客户端出错)
            self.write_sse({**fin, "usage": make_usage(p, n_out)})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    global G_args, G_cache_dir
    models = os.environ.get("GLM_MODELS", "/root/local_llm/models") # 权重根目录 (环境变量可覆盖)
    p = argparse.ArgumentParser(description="GLM-5.3 OpenAI 兼容服务 (NPU+CUDA 混合推理引擎)")
    p.add_argument("--model-dir", default=f"{models}/glm53_local", help="引擎权重目录 (glm53_local)")
    p.add_argument("--tokenizer", default=f"{models}/glm53_pollard_gptq/tokenizer.json", help="tokenizer.json 路径")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000, help="0 表示由系统自动分配, 实际端口见启动完成的日志")
    p.add_argument("--gpu", type=int, default=0, help="CUDA GPU 编号")
    p.add_argument("--ctx", type=int, default=None, help="最大上下文 (prompt + 输出), 默认用引擎默认值 (GLM_CTX 环境变量, 1048576)")
    p.add_argument("--model-name", default="glm-5.3", help="对外返回的模型名; 请求里的 model 不校验")
    p.add_argument("--cache-dir", default=None, help="缓存目录, 不指定则不启用: 输出 token 缓存 (sqlite) + 磁盘前缀缓存")
    p.add_argument("--sampler-rootfs", default=None, help="自定义采样的编译镜像 (tar, 由 wasm_sampler.py build-rootfs 生成, 与 qwen 的通用), 与 --cache-dir 一起指定后才能用请求的 sampler_cpp; 编译结果缓存在 <cache-dir>/wasm")
    p.add_argument("--wasm-tmp-dir", default="/dev/shm", help="自定义采样编译用的临时目录, 每次编译在这里解压一份编译镜像 (约 360MB), 用完删除")
    G_args = p.parse_args()
    if G_args.ctx is not None:
        os.environ["GLM_CTX"] = str(G_args.ctx)
    t0 = time.time()
    if G_args.cache_dir is not None:
        G_cache_dir = open_cache_dir(G_args.cache_dir)
        open_tokdb(G_cache_dir)
        log(f"ℹ️ 缓存目录 {G_cache_dir} (输出 token 缓存 + 磁盘前缀缓存)")
    wasm_sampler.init(G_args.sampler_rootfs, os.path.join(G_cache_dir, "wasm") if G_cache_dir else None, G_args.wasm_tmp_dir) # 编译缓存放在缓存目录里 (前缀缓存只认两位十六进制的子目录, 不受影响)
    if G_args.sampler_rootfs:
        log(f"ℹ️ 自定义采样: 编译镜像 {wasm_sampler.G_image}, 编译缓存 {wasm_sampler.G_dir}, 临时目录 {wasm_sampler.G_tmp}")
    glm_tok.load(G_args.tokenizer)
    glm.load(G_args.model_dir, G_args.gpu, cache_dir=G_cache_dir)
    user_action.setup(glm.G_lib, "glm")
    server = ThreadingHTTPServer((G_args.host, G_args.port), Handler)
    server.daemon_threads = True
    log(f"✅ 全部加载完成 ({time.time() - t0:.1f}s), 模型 {G_args.model_name}, 上下文 {glm.ctx()}, 服务已启动 http://{G_args.host}:{server.server_address[1]}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("⚠️ 收到中断, 退出")
        os._exit(0)


if __name__ == "__main__":
    main()
