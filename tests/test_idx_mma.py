# indexer 打分 mma kernel 单元测试: 随机 fp8 k / f16 q / f32 w, 与 numpy f32 参考逐元素对比
import ctypes
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import fp8_ref

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
os.environ['GLM_NPU'] = '0'  # 轻量 init, 不加载 NPU
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
rng = np.random.default_rng(3)
for n, nq in ((2080, 1), (50000, 5), (131072, 16)):  # 奇数 nq 覆盖尾组, 2080 覆盖刚过阈值
    kc = rng.integers(0, 256, (n, 128), dtype=np.uint8)
    kc[(kc & 0x7F) == 0x7F] &= 0xFE  # 去掉 e4m3 NaN 编码 (真实 cache 由 satfinite 编码产生, 不含 NaN)
    q = (rng.standard_normal((nq, 32, 128)) * 0.5).astype(np.float16)
    w = rng.standard_normal((nq, 32)).astype(np.float32)
    out = np.zeros((nq, n), dtype=np.float32)
    lib.glm_idx_dbg(n, nq, kc.ctypes.data_as(ctypes.c_void_p), q.ctypes.data_as(ctypes.c_void_p),
                    w.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p))
    K = fp8_ref.decode(kc.reshape(-1)).astype(np.float32).reshape(n, 128)  # (n, 128)
    S = K @ q.reshape(nq * 32, 128).astype(np.float32).T  # (n, nq*32)
    R = np.maximum(S * (128 ** -0.5), 0.0).reshape(n, nq, 32)  # (n, nq, 32)
    ref = (R * w[None]).sum(-1).T  # (nq, n)
    d = np.abs(out - ref)
    rel = float(d.max() / np.abs(ref).max())
    ok = rel < 1e-4
    print(f"{'✅' if ok else '❌'} n={n} nq={nq}: maxdiff {d.max():.3e} (相对 {rel:.2e}), ref绝对最大 {np.abs(ref).max():.3f}")
    if not ok:
        bad = np.unravel_index(np.argmax(d), d.shape)
        print(f"  最差点 q={bad[0]} t={bad[1]}: got {out[bad]:.6f} ref {ref[bad]:.6f}", file=sys.stderr)
        sys.exit(1)
print('完成')
