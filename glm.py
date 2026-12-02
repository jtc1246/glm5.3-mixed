#!/usr/bin/env python3
# libglm.so 的 ctypes 包装: 生成在 C++ 后台线程 (glm_generate: prefill + decode + 采样, token 写进队列),
# python 只用 glm_next 批量取, 每 token 没有 python 调用; 提前 close (客户端断开) 时 glm_cancel 取消
import os, sys, time, ctypes
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VOCAB = 154880
EOS_IDS = (154820, 154827, 154829) # <|endoftext|> <|user|> <|observation|>
THINK_END = 154842 # </think>
G_lib = None


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def load(model_dir, gpu=0):
    global G_lib
    G_lib = ctypes.CDLL(os.path.join(ROOT, "src/cmake_build/libglm.so"))
    G_lib.glm_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    G_lib.glm_generate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    G_lib.glm_next.restype = ctypes.c_int
    G_lib.glm_next.argtypes = [ctypes.c_void_p, ctypes.c_int]
    G_lib.glm_ctx.restype = ctypes.c_int
    G_lib.glm_init(model_dir.encode(), gpu)


def ctx():
    return G_lib.glm_ctx()


def generate(prompt_tokens, max_new_tokens, *, thinking, seed, temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0):
    # 生成器: 逐个返回新 token id; 每次调用都是全新对话 (C++ 内部重置)
    # 采样默认值是 GLM 官方 generation_config (temperature 1.0, top_p 0.95), 其余中性关闭
    # thinking: 生成是否从思考中开始; 结束 token / 思考规则和采样都在 C++ 里 (glm_sample)
    t0 = time.time()
    ids = np.asarray(prompt_tokens, dtype=np.int32)
    G_lib.glm_generate(ids.ctypes.data, len(ids), temperature, top_k, top_p, min_p, presence_penalty, seed, int(thinking), max_new_tokens)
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
