#!/usr/bin/env python3
# libglm.so 的 ctypes 包装: 加载 / prefill / 逐 token 生成, 采样在 C++ 里 (glm_sample), python 不碰 logits
import os, sys, time, ctypes
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VOCAB = 154880
EOS_IDS = (154820, 154827, 154829) # <|endoftext|> <|user|> <|observation|>
THINK_END = 154842 # </think>
G_lib = None
G_logits = None # 最后一步的 logits (fp32, 由 glm_prefill / glm_step 写入, glm_sample 读)


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def load(model_dir, gpu=0):
    global G_lib, G_logits
    G_lib = ctypes.CDLL(os.path.join(ROOT, "src/cmake_build/libglm.so"))
    G_lib.glm_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    G_lib.glm_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    G_lib.glm_step.argtypes = [ctypes.c_int, ctypes.c_void_p]
    G_lib.glm_sample.restype = ctypes.c_int
    G_lib.glm_sample.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    G_lib.glm_seed.argtypes = [ctypes.c_uint64]
    G_lib.glm_ctx.restype = ctypes.c_int
    G_lib.glm_pos.restype = ctypes.c_int
    G_logits = np.zeros(VOCAB, dtype=np.float32)
    G_lib.glm_init(model_dir.encode(), gpu)


def ctx():
    return G_lib.glm_ctx()


def reset():
    G_lib.glm_reset()


def seed(s):
    G_lib.glm_seed(s)


def sample(temperature=1.0, top_k=0, top_p=0.95, min_p=0.0, presence_penalty=0.0, hist=None, *, think_ok):
    # 默认值是 GLM 官方 generation_config (temperature 1.0, top_p 0.95), 其余中性关闭
    # 只在普通文本 token、结束 token 里采样; think_ok (还在思考中) 时结束 token 换成 </think>
    hist = hist or []
    arr = (ctypes.c_int * max(1, len(hist)))(*hist)
    return G_lib.glm_sample(G_logits.ctypes.data, temperature, top_k, top_p, min_p, presence_penalty, arr, len(hist), int(think_ok))


def generate(prompt_tokens, max_new_tokens, stop_ids=EOS_IDS, *, thinking, **sample_kwargs):
    # 生成器: 逐个返回新 token id; 调用方负责在新对话前 reset()
    # thinking: 生成是否从思考中开始 (生成提示以 <think> 结尾): 采样到 </think> 之前允许采样它, 之后不允许
    t0 = time.time()
    ids = np.asarray(prompt_tokens, dtype=np.int32)
    G_lib.glm_prefill(ids.ctypes.data, len(ids), G_logits.ctypes.data)
    t1 = time.time()
    log(f"ℹ️ prefill {len(ids)} tokens, {t1 - t0:.2f}s, {len(ids) / (t1 - t0):.2f} tok/s")
    out, ended, in_think = [], False, thinking
    for _ in range(max_new_tokens):
        tok = sample(hist=out, think_ok=in_think, **sample_kwargs)
        in_think = in_think and tok != THINK_END
        out.append(tok)
        ended = tok in stop_ids
        yield tok
        if ended:
            break
        G_lib.glm_step(tok, G_logits.ctypes.data)
    t2 = time.time()
    log(f"ℹ️ decode {len(out)} tokens, {t2 - t1:.2f}s, {len(out) / max(t2 - t1, 1e-9):.2f} tok/s")
