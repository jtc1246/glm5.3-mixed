#!/usr/bin/env python3
# 实测 top-K 维护 + fallback 方案的命中率: 对每步真实 logits 统计
# ① 精确检查 (需要全量 exp 的 S): S_topK >= 0.95*S 的比例 (命中则只用 top-K, 否则 fallback)
# ② 免全量 exp 的上界检查: S_topK >= 0.95*(S_topK + 剩余个数*e_rankK) 的比例 (上界松, 命中率只会更低)
import os, sys, ctypes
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
allowed_think = np.zeros(VOCAB, bool); allowed_think[:154820] = True; allowed_think[THINK_END] = True
allowed_ans = np.zeros(VOCAB, bool); allowed_ans[:154820] = True; allowed_ans[[154820, 154827, 154829]] = True
KS = [10, 16, 32, 64, 128]
rows = [] # 每步: (S, {K: (S_topK, e_rankK)}, m)


def run(prompt, steps, seed):
    lib.glm_reset()
    lib.glm_seed(seed)
    ids = np.array(server.build_tokens([{"role": "user", "content": prompt}], True, "max"), dtype=np.int32)
    lib.glm_prefill(ids.ctypes.data, len(ids), logits.ctypes.data)
    in_think, out = True, []
    for _ in range(steps):
        mask = allowed_think if in_think else allowed_ans
        e = np.exp((logits - logits[mask].max()).astype(np.float64)) * mask # (VOCAB,)
        srt = np.sort(e)[::-1] # (VOCAB,) 降序
        cum = np.cumsum(srt)
        rows.append((float(e.sum()), {K: (float(cum[K - 1]), float(srt[K - 1])) for K in KS}, int(mask.sum())))
        hist = np.array(out, dtype=np.int32) if out else np.zeros(1, np.int32)
        t = lib.glm_sample(logits.ctypes.data, 1.0, 0, 0.95, 0.0, 0.0, hist.ctypes.data, len(out), int(in_think))
        in_think = in_think and t != THINK_END
        out.append(t)
        if t in EOS:
            break
        lib.glm_step(t, logits.ctypes.data)


run("一个正整数 n, n^2+n+41 恰好不是素数的最小 n 是多少? 需要推理。", 250, 1)
run("随便写一段 200 字的散文, 主题自选。", 250, 2)
run("随便列举 20 个不相关的中文词语。", 150, 3)
n = len(rows)
print(f"ℹ️ 共 {n} 步 (temp 1.0)", flush=True)
for K in KS:
    exact = sum(sk >= 0.95 * S for S, d, m in rows for sk, _ in [d[K]])
    bound = sum(sk >= 0.95 * (sk + (m - K) * ek) for S, d, m in rows for sk, ek in [d[K]])
    print(f"top-{K:3d}: 精确检查命中 {exact}/{n} ({exact / n * 100:.1f}%), 免全量exp上界检查命中 {bound}/{n} ({bound / n * 100:.1f}%)", flush=True)
r10 = sorted(d[10][1] for _, d, _ in rows)
print(f"e_rank10 (相对 max=1): 中位 {r10[n // 2]:.2e}, p90 {r10[int(n * 0.9)]:.2e}, 最大 {r10[-1]:.2e}", flush=True)
