#!/usr/bin/env python3
# libglm.so 的 ctypes 包装: 生成在 C++ 后台线程 (glm_generate: prefill + decode + 采样, token 写进队列),
# python 只用 glm_next 批量取, 每 token 没有 python 调用; 提前 close (客户端断开) 时 glm_cancel 取消
import os, sys, time, ctypes, hashlib
from array import array
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VOCAB = 154880
EOS_IDS = (154820, 154827, 154829) # <|endoftext|> <|user|> <|observation|>
ROLE_IDS = (154826, 154827, 154828, 154829) # <|system|> <|user|> <|assistant|> <|observation|> (消息边界 = 缓存点)
THINK_END = 154842 # </think>
G_lib = None


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def load(model_dir, gpu=0, cache_dir=None):
    # cache_dir: 磁盘前缀缓存目录 (调用方已检查并加锁), None 不启用
    global G_lib
    G_lib = ctypes.CDLL(os.path.join(ROOT, "src/cmake_build/libglm.so"))
    G_lib.glm_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    G_lib.glm_generate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int]
    G_lib.glm_next.restype = ctypes.c_int
    G_lib.glm_next.argtypes = [ctypes.c_void_p, ctypes.c_int]
    G_lib.glm_gen_error.restype = ctypes.c_char_p
    G_lib.glm_wasm_out.argtypes = [ctypes.c_int, ctypes.c_void_p]
    G_lib.glm_wasm_out.restype = ctypes.c_int64
    G_lib.glm_experts_bytes.restype = ctypes.c_longlong
    G_lib.glm_experts_ptr.restype = ctypes.c_void_p
    G_lib.glm_experts_start.restype = ctypes.c_int
    G_lib.glm_ctx.restype = ctypes.c_int
    G_lib.glm_cache_init.argtypes = [ctypes.c_char_p]
    G_lib.glm_init(model_dir.encode(), gpu)
    if cache_dir is not None:
        G_lib.glm_cache_init(cache_dir.encode())


def cache_plan(ids):
    # 前缀缓存的缓存点: 每个角色 token 之前 (消息边界); 第 i 段 = token [pos[i-1], pos[i]), hash[i] = sha256(段 token 的 int32 小端序列化),
    # key[i] = sha256(hash[0] || ... || hash[i]); 输出缓存点 (不含结束 token) 的 key 由 C++ 接上输出 token 算
    pos = [j for j in range(1, len(ids)) if ids[j] in ROLE_IDS]
    hs, ks, acc, s = [], [], hashlib.sha256(), 0
    for e in pos:
        h = hashlib.sha256(array("i", ids[s:e]).tobytes()).digest()
        acc.update(h)
        hs.append(h)
        ks.append(acc.copy().digest())
        s = e
    return (pos, b"".join(hs), b"".join(ks))


def wasm_out(idx, buf): # 自定义采样第 idx 次调用 (0 是 sampler_init, i+1 是第 i 个 token) 的输出 (bytes); buf: 至少 4MB 的 ctypes 缓冲; 该次调用的 token 已经从生成器拿到时一定可用
    n = G_lib.glm_wasm_out(idx, buf)
    return bytes(buf[:n]) if n >= 0 else None


def gen_error(): # 生成结束之后: 自定义采样出错时返回原因字符串, 正常返回 None
    e = G_lib.glm_gen_error()
    return e.decode() if e else None


EXPERTS_TOK = 600 # 专家记录每 token 字节数: 75 个 moe 层 * 8 个 uint8 专家 id


def experts_start(): # 专家记录的起始位置 (= 前缀缓存命中数, 命中的没算过没有记录); prefill 完成后可读
    return G_lib.glm_experts_start()


def experts_n(): # 生成结束之后: 已记录的 token 数 (最后一个输出 token 没做前向, 不在其中)
    return G_lib.glm_experts_bytes() // EXPERTS_TOK


def experts_data(tok_off, n_tok): # 读专家记录: 从第 tok_off 条起 n_tok 条, 每条 EXPERTS_TOK 字节 ([75 层][8 id]); 缓冲到下一次 generate 前有效
    return ctypes.string_at(G_lib.glm_experts_ptr() + tok_off * EXPERTS_TOK, n_tok * EXPERTS_TOK)


def cache_stats(): # 生成结束之后: (命中 token, 输入写入 token, 输出写入 token); 未启用时全 0
    out = (ctypes.c_int * 3)()
    G_lib.glm_cache_stats(out)
    return tuple(out)


def ctx():
    return G_lib.glm_ctx()


def generate(prompt_tokens, max_new_tokens, *, thinking, seed, cache=None, tools=False, temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0, wasm=None, wasm_data=None, log_experts=False):
    # 生成器: 逐个返回新 token id; 每次调用都是全新对话 (C++ 内部重置, 命中的缓存前缀从盘加载)
    # 采样默认值是 GLM 官方 generation_config (temperature 1.0, top_p 0.95), 其余中性关闭
    # thinking: 生成是否从思考中开始; tools: 允许函数调用 (思考结束后可采样 <tool_call>, 之后按状态机约束结构 token); 结束 token / 思考 / 工具规则和采样都在 C++ 里
    # cache: cache_plan 的返回值 (启用磁盘前缀缓存时), None 不用缓存
    # wasm: 自定义采样模块 (wasm_sampler.compile 的结果), None 表示用内置采样 (有 wasm 时采样参数和 seed 都不起作用); wasm_data: 交给 sampler_init 的 custom_data (bytes)
    # 自定义采样出错时生成提前结束, 生成器正常耗尽后用 gen_error() 查原因
    t0 = time.time()
    ids = np.asarray(prompt_tokens, dtype=np.int32)
    pos, hs, ks = cache if cache is not None and cache[0] else ([], b"", b"")
    cpos = np.asarray(pos, dtype=np.int32) if pos else None
    G_lib.glm_generate(ids.ctypes.data, len(ids), temperature, top_k, top_p, min_p, presence_penalty, seed, int(thinking), int(tools), max_new_tokens,
                       len(pos), cpos.ctypes.data if cpos is not None else None, hs, ks, wasm, len(wasm) if wasm else 0, wasm_data, len(wasm_data) if wasm_data else 0, int(log_experts))
    buf = (ctypes.c_int * 256)()
    n, t1 = 0, None
    try:
        while True:
            k = G_lib.glm_next(buf, 256)
            if not k:
                break
            if t1 is None:
                t1 = time.time()
                log(f"ℹ️ prefill {len(ids)} tokens + 第一个 token, {t1 - t0:.2f}s")
            n += k
            yield from buf[:k]
    finally:
        G_lib.glm_cancel() # 正常结束时无效果 (标志在下一次 glm_generate 重置)
        while G_lib.glm_next(buf, 256): # 排空队列, 之后才能开始下一次生成
            pass
        if t1 is not None:
            log(f"ℹ️ decode {n} tokens, {time.time() - t1:.2f}s, {n / max(time.time() - t1, 1e-9):.2f} tok/s")
