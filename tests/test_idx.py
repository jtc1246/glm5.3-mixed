# DSA indexer 单元对照: fp8 codec / k 行 (wk gemv + LayerNorm + rope + e4m3 入缓存) / q (wq_b gemv + rope)
# 引擎 vs numpy (权重同源 indexer.bin), 只跑 layer 0 (slot 0), token 从 embedding 直接可算
import os
import ctypes, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
sys.path.insert(0, f'{ROOT}/vendor')
sys.path.insert(0, f'{ROOT}/tests')
import fp8_ref as fp8
from gguf import quants as gq
from gguf import GGMLQuantizationType

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
D, QL, NH_I, HD_I = 6144, 2048, 32, 128
B_WK, B_WKS, B_WQ, B_WQS, B_WP, B_LN = 128 * 6144, 192, 4096 * 2048, 2048, 32 * 6144 * 4, 512
LAYER_B = B_WK + B_WKS + B_WQ + B_WQS + B_WP + 2 * B_LN

def load_idx(slot):  # 返回 wk16 [128,6144] f32, wq16 [4096,2048] f32, wp [32,6144] f32, lnw, lnb
    f = open(f'{LOCAL}/cuda/indexer.bin', 'rb')
    f.seek(LAYER_B * slot)
    raw = f.read(LAYER_B)
    o = 0
    wk = fp8.decode(np.frombuffer(raw, dtype=np.uint8, count=B_WK, offset=o)).reshape(128, 6144); o += B_WK
    wks = np.frombuffer(raw, dtype=np.float32, count=48, offset=o); o += B_WKS
    wk16 = (wk * np.repeat(wks, 128)[None, :]).astype(np.float16).astype(np.float32)
    wq = fp8.decode(np.frombuffer(raw, dtype=np.uint8, count=B_WQ, offset=o)).reshape(4096, 2048); o += B_WQ
    wqs = np.frombuffer(raw, dtype=np.float32, count=512, offset=o).reshape(32, 16); o += B_WQS
    wq16 = (wq * np.repeat(np.repeat(wqs, 128, axis=0), 128, axis=1)).astype(np.float16).astype(np.float32)
    wp = np.frombuffer(raw, dtype=np.float32, count=32 * 6144, offset=o).reshape(32, 6144).copy(); o += B_WP
    lnw = np.frombuffer(raw, dtype=np.float32, count=128, offset=o); o += B_LN
    lnb = np.frombuffer(raw, dtype=np.float32, count=128, offset=o)
    return wk16, wq16, wp, lnw, lnb

def rms(x, w, eps):
    return ((x * (1.0 / np.sqrt((x.astype(np.float64) * x).mean().astype(np.float32) + eps))) * w).astype(np.float16)

def rope_rot(r, pos):  # [..,64] interleave 读入去交织写出 (与引擎一致)
    inv = (8e6) ** (-2.0 * np.arange(32, dtype=np.float32) / 64)
    c, s = np.cos(pos * inv), np.sin(pos * inv)
    ev, od = r[..., 0::2], r[..., 1::2]
    return np.concatenate([ev * c - od * s, od * c + ev * s], axis=-1)

def rb(k): return k // 256 * 144
ATTN_L = 2048 * rb(D) + 16384 * rb(QL) + 576 * rb(D) + 28672 * rb(512) + D * rb(16384)
def dq_attn(L, off, n, k):
    f = open(f'{LOCAL}/cuda/attn_q4k.bin', 'rb')
    f.seek(ATTN_L * L + off)
    raw = np.frombuffer(f.read(n * rb(k)), dtype=np.uint8).reshape(n, rb(k))
    return gq.dequantize(raw, GGMLQuantizationType.Q4_K).reshape(n, k)

lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
# 1. fp8 codec: GPU 转换 vs numpy 模拟, 必须逐字节一致
rng = np.random.default_rng(7)
tv = np.concatenate([rng.normal(0, 1, 50000), rng.normal(0, 50, 1000), [0, -0.0, 448, -448, 500, 1e-9, 2 ** -10, 1.5 * 2 ** -10, 2 ** -9]]).astype(np.float32)
gpu8 = np.zeros(len(tv), dtype=np.uint8)
lib.glm_dbg_fp8(tv.ctypes.data_as(ctypes.c_void_p), gpu8.ctypes.data_as(ctypes.c_void_p), len(tv))
np8 = fp8.encode(tv)
bad = int((gpu8 != np8).sum())
print(f'fp8 codec: {len(tv)} 值, GPU/numpy 不一致 {bad} 个 {"✅" if bad == 0 else "❌"}')
if bad:
    i = np.where(gpu8 != np8)[0][:10]
    print('  样例:', tv[i], gpu8[i], np8[i])
# 2. indexer k 行 + q (layer 0, slot 0)
wk16, wq16, wp, lnw, lnb = load_idx(0)
norms = np.fromfile(f'{LOCAL}/cuda/norms.f32.bin', dtype=np.float32)[:78 * 14848].reshape(78, 14848)
emb = np.memmap(f'{LOCAL}/cuda/embed.fp16.bin', dtype=np.float16, mode='r', shape=(154880, D))
qa_w = dq_attn(0, 0, 2048, D)
lib.glm_reset()
xe = np.zeros(D, dtype=np.float32)
tokens = [109377, 11]
for pos, t in enumerate(tokens):
    lib.glm_dbg_step(t, 1, xe.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    xh = rms(emb[t].astype(np.float32), norms[0][:D], 1e-5)
    kraw = wk16 @ xh.astype(np.float32)
    mean, var = kraw.mean(), ((kraw - kraw.mean()) ** 2).mean()
    kn = (kraw - mean) / np.sqrt(var + 1e-6) * lnw + lnb
    kref = np.concatenate([rope_rot(kn[:64], pos), kn[64:]])
    krow = np.zeros(128, dtype=np.uint8)
    lib.glm_dbg_idxcache(0, pos, 1, krow.ctypes.data_as(ctypes.c_void_p))
    kerr = np.abs(fp8.decode(krow) - fp8.roundtrip(kref)).max() / max(np.abs(kref).max(), 1e-9)
    qa = qa_w @ xh.astype(np.float32)
    qah = rms(qa, norms[0][2 * D:2 * D + QL], 1e-6)
    qraw = (wq16 @ qah.astype(np.float32)).reshape(32, 128)
    qref = np.concatenate([rope_rot(qraw[:, :64], pos), qraw[:, 64:]], axis=1).astype(np.float16)
    qh = np.zeros(4096, dtype=np.uint16)
    lib.glm_dbg_dsa(qh.ctypes.data_as(ctypes.c_void_p), None, None, 0, None, None)
    qeng = qh.view(np.float16).astype(np.float32).reshape(32, 128)
    qerr = np.abs(qeng - qref.astype(np.float32)).max() / np.abs(qref).max()
    print(f'pos {pos}: k 行相对误差 {kerr:.3e} {"✅" if kerr < 2e-2 else "❌"}, q 相对误差 {qerr:.3e} {"✅" if qerr < 5e-3 else "❌"}')
print('完成')
