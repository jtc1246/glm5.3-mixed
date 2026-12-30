#!/usr/bin/env python3
# 采样快路径 (GPU 统计 + top-64) vs 全量路径的一致性与速度: 需要引擎 (source CANN env)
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
VOCAB = 154880
logits = np.zeros(VOCAB, dtype=np.float32) # 引擎写出的缓冲 (指针匹配 -> 快路径)
fails = 0


def sample(buf, seed, temp, think, tk=0, tp=0.95, mp=0.0):
    lib.glm_seed(seed)
    return lib.glm_sample(buf.ctypes.data, temp, tk, tp, mp, 0.0, None, 0, think)


def cmp_case(tag, temp, think, n=3000, tk=0, tp=0.95, mp=0.0):
    global fails
    cp = logits.copy() # 指针不匹配 -> 全量路径
    bad = sum(sample(logits, s, temp, think, tk, tp, mp) != sample(cp, s, temp, think, tk, tp, mp) for s in range(n))
    ok = bad <= n // 1000 # 浮点边界 (GPU float 求和 vs host double) 允许极少数
    fails += not ok
    print(f"{'✅' if ok else '❌'} {tag}: 快 vs 全量 {n} 个 seed 不同 {bad}", flush=True)


ids = np.array(server.build_tokens([{"role": "user", "content": "写一首关于秋天的诗。"}], True, "max"), dtype=np.int32)
lib.glm_prefill(ids.ctypes.data, len(ids), logits.ctypes.data)
cmp_case("prefill 后 思考中 temp1.0", 1.0, 1)
lib.glm_seed(7)
for i in range(5): # 往前走几步到更典型的位置
    t = lib.glm_sample(logits.ctypes.data, 1.0, 0, 0.95, 0.0, 0.0, None, 0, 1)
    lib.glm_step(t, logits.ctypes.data)
cmp_case("decode 后 思考中 temp1.0", 1.0, 1)
cmp_case("decode 后 非思考 temp1.0", 1.0, 0)
cmp_case("top_k=20", 1.0, 1, tk=20)
cmp_case("top_k=64", 1.0, 1, tk=64)
cmp_case("min_p=0.05", 1.0, 1, mp=0.05)
g_fast = sample(logits, 1, 0.0, 1)
g_full = sample(logits.copy(), 1, 0.0, 1)
fails += g_fast != g_full
print(f"{'✅' if g_fast == g_full else '❌'} 贪心 快 {g_fast} vs 全量 {g_full}", flush=True)
# temp!=1 时 itemp 乘法与除法有 ulp 级差异, 只要求 99.9% 一致
cmp_case("temp=0.8", 0.8, 1)
cmp_case("temp=1.3", 1.3, 1)
for tag, temp, tk, tp in [("快路径 temp1", 1.0, 0, 0.95), ("快路径 temp1.3", 1.3, 0, 0.95), ("全量 top_p=1 (退化)", 1.0, 0, 1.0)]:
    t0 = time.time()
    for s in range(200):
        sample(logits, s, temp, 1, tk, tp)
    print(f"ℹ️ {tag}: {(time.time() - t0) / 200 * 1000:.3f} ms/次", flush=True)
cp = logits.copy()
t0 = time.time()
for s in range(50):
    sample(cp, s, 1.0, 1)
print(f"ℹ️ 全量路径 (指针不匹配): {(time.time() - t0) / 50 * 1000:.3f} ms/次", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
