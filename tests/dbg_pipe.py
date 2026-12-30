# 流水对拍: 固定合成 prompt, 指定 n/chunk/pipe 跑一次 prefill, 存最终 logits; 两次运行间 cmp 应逐位相等
import ctypes
import os
import sys
import numpy as np

n, chunk, pipe, out = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
if out == 'cmp':  # 用法: dbg_pipe.py 0 a.npy b.npy cmp
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    d = np.abs(a - b)
    print(f"{'✅ 逐位一致' if np.array_equal(a, b) else '❌ 不一致'} maxdiff {d.max():.4e} diff元素 {int((d > 0).sum())}")
    sys.exit(0 if np.array_equal(a, b) else 1)
if out == 'cmpkv':  # 用法: dbg_pipe.py 0 a_kv.npy b_kv.npy cmpkv — 定位首个分歧 (pos, layer)
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])  # [npos][78][612] u8, 伴随 pos 表
    pa, pb = np.load(sys.argv[2].replace('.npy', '_pos.npy')), None
    diff = (a != b).any(axis=2)  # [npos][78]
    if not diff.any():
        print('✅ KV 全部一致')
        sys.exit(0)
    for i in range(diff.shape[0]):
        if diff[i].any():
            ls = np.nonzero(diff[i])[0]
            print(f"❌ 首个分歧 pos={int(pa[i])}: 分歧层 {ls.tolist()}")
            break
    tot = int(diff.sum())
    print(f"合计分歧 (pos,layer) 对 {tot}/{diff.size}")
    sys.exit(1)
os.environ['GLM_PF_CHUNK'] = chunk
os.environ['GLM_PF_PIPE'] = pipe
LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
toks = [(1000 + i * 37 % 50000) for i in range(n)]
ta = (ctypes.c_int * n)(*toks)
logits = np.zeros(154880, dtype=np.float32)
lib.glm_prefill(ta, n, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
np.save(out, logits)
poss = np.arange(0, n, 32, dtype=np.int64)  # 采样位置 dump 全层 KV 行, 定位分歧
kv = np.zeros((len(poss), 78, 612), dtype=np.uint8)
for i, p in enumerate(poss):
    for L in range(78):
        lib.glm_dbg_kvrow(L, int(p), kv[i, L].ctypes.data_as(ctypes.c_void_p))
np.save(out.replace('.npy', '_kv.npy'), kv)
np.save(out.replace('.npy', '_kv_pos.npy'), poss)
print(f'✅ n={n} chunk={chunk} pipe={pipe} -> {out}')
