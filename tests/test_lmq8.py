# 验证加载时 lm_head Q8_0 量化: 引擎 GPU 产出 (标准 Q8_0 量化 + k_repack_q8 行内重排) vs numpy 复刻 ggml 语义+同一置换, gguf-py 官方解码器交叉验证
import os
import ctypes, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
sys.path.insert(0, f'{ROOT}/vendor')
from gguf import quants as gq
from gguf import GGMLQuantizationType

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
VOCAB, D = 154880, 6144
RB = D // 32 * 34
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_dbg_lmq8.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint8)]
w = np.memmap(f'{LOCAL}/cuda/lm_head.fp16.bin', dtype=np.float16, mode='r', shape=(VOCAB, D))
pp = np.arange(RB)
gg, rr_ = pp // 272, pp % 272
PERM = np.where(rr_ < 256, (gg * 8 + (rr_ % 128) // 16) * 34 + 2 + (rr_ // 128) * 16 + rr_ % 16, (gg * 8 + (rr_ - 256) // 2) * 34 + rr_ % 2)  # k_repack_q8 置换
rng = np.random.default_rng(11)
rows = [0, 1, VOCAB - 1] + list(rng.integers(2, VOCAB - 1, 29))
bad = 0
for r in rows:
    buf = (ctypes.c_uint8 * RB)()
    lib.glm_dbg_lmq8(ctypes.c_uint64(r * RB), ctypes.c_uint64(RB), buf)
    eng = np.frombuffer(bytes(buf), dtype=np.uint8)
    v = w[r].astype(np.float32).reshape(D // 32, 32)
    amax = np.abs(v).max(axis=1)  # (192,)
    d = amax / 127.0
    idv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    t = v * idv[:, None]
    q = np.trunc(t + np.copysign(0.5, t)).astype(np.int8)  # roundf 半值远离零, 区别于 np.round 的 RNE
    ref = np.zeros(RB, dtype=np.uint8)
    rr = ref.reshape(D // 32, 34)
    rr[:, :2] = d.astype(np.float16)[:, None].view(np.uint8)
    rr[:, 2:] = q.view(np.uint8)
    if not np.array_equal(eng, ref[PERM]):
        ndiff = int((eng != ref[PERM]).sum())
        print(f'❌ 行 {r}: {ndiff} 字节不一致')
        bad += 1
        continue
    dec = gq.dequantize(eng.reshape(1, RB), GGMLQuantizationType.Q8_0).reshape(D)  # 官方解码器交叉验证
    rel = np.abs(dec - w[r].astype(np.float32)).max() / (np.abs(w[r]).max() + 1e-20)
    if rel > 0.006: print(f'⚠️ 行 {r}: 官方解码 vs 原 fp16 最大相对误差 {rel:.3e} 偏大')
print(f'{"✅" if bad == 0 else "❌"} Q8_0 逐字节对照 {len(rows)} 行, 失败 {bad}')
assert bad == 0
