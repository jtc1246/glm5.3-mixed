#!/usr/bin/env python3
# 实测: temp 1.0 下每步累计概率到 top_p=0.95 需要多少个候选 (决定采样算法选型)
# 用法: source CANN env 后 python -u tests/probe_topp_k.py
import os, sys, ctypes, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glm_tok
import server

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
glm_tok.load(f"{MODEL}/tokenizer.json")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(f"{ROOT}/src/cmake_build/libglm.so")
lib.glm_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.glm_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.glm_step.argtypes = [ctypes.c_int, ctypes.c_void_p]
lib.glm_sample.restype = ctypes.c_int
lib.glm_sample.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.glm_seed.argtypes = [ctypes.c_uint64]
lib.glm_init(LOCAL.encode(), 0)
VOCAB, THINK_END = 154880, 154842
EOS = {154820, 154827, 154829}
logits = np.zeros(VOCAB, dtype=np.float32)
allowed_think = np.zeros(VOCAB, bool); allowed_think[:154820] = True; allowed_think[THINK_END] = True # (VOCAB,)
allowed_ans = np.zeros(VOCAB, bool); allowed_ans[:154820] = True; allowed_ans[[154820, 154827, 154829]] = True


def k_to(p_sorted_desc, target): # 累计到 target 的候选个数
    return int(np.searchsorted(np.cumsum(p_sorted_desc), target) + 1)


def run(tag, prompt, steps, seed):
    lib.glm_reset()
    lib.glm_seed(seed)
    ids = server.build_tokens([{"role": "user", "content": prompt}], True, "max")
    arr = np.array(ids, dtype=np.int32)
    lib.glm_prefill(arr.ctypes.data, len(arr), logits.ctypes.data)
    ks, in_think, out = [], True, []
    for _ in range(steps):
        l = logits / 1.0 # temp 1.0
        mask = allowed_think if in_think else allowed_ans
        e = np.exp((l - l[mask].max()) * mask - 1e30 * ~mask) # (VOCAB,) 不允许的变 0
        p = np.sort(e / e.sum())[::-1] # (VOCAB,) 降序
        ks.append((k_to(p, 0.95), k_to(p, 0.9999), float(p[0])))
        hist = np.array(out, dtype=np.int32) if out else np.zeros(1, np.int32)
        t = lib.glm_sample(logits.ctypes.data, 1.0, 0, 0.95, 0.0, 0.0, hist.ctypes.data, len(out), int(in_think))
        in_think = in_think and t != THINK_END
        out.append(t)
        if t in EOS:
            break
        lib.glm_step(t, logits.ctypes.data)
    k95 = np.array([k[0] for k in ks]); k9999 = np.array([k[1] for k in ks]); top1 = np.array([k[2] for k in ks])
    print(f"ℹ️ {tag}: {len(ks)} 步, K(0.95) 中位 {int(np.median(k95))} / 均值 {k95.mean():.1f} / p90 {int(np.percentile(k95, 90))} / p99 {int(np.percentile(k95, 99))} / 最大 {k95.max()}", flush=True)
    print(f"   K(0.9999) 中位 {int(np.median(k9999))} / p99 {int(np.percentile(k9999, 99))} / 最大 {k9999.max()}; top1 概率 中位 {np.median(top1):.3f} / 最小 {top1.min():.3f}", flush=True)
    print(f"   输出预览: {glm_tok.decode(out[:60])!r}", flush=True)


run("数学思考", "一个正整数 n, n^2+n+41 恰好不是素数的最小 n 是多少? 需要推理。", 250, 1)
run("发散写作", "随便写一段 200 字的散文, 主题自选。", 250, 2)
run("列举类", "随便列举 20 个不相关的中文词语。", 150, 3)
