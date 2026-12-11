# prefill fp16 FFN kernel vs numpy 参考 (单芯 glm_npu_pf_dbg): 权重按 repack 语义精确反量化到 fp16, x fp16, gemm f32 累加
# 覆盖 mc 边界 (1 / 17 / 64 / 65 跨 chunk), 并做两次运行逐位确定性检查
import ctypes
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')
LOCAL = f'{MODELS}/glm53_local'
T, D, FFE, NSLOT = 128, 6144, 2048, 244
MOE, CHIP = 0, 0
EXP_P, EXP_S = 6291456, 196608
SEC, SSEC = 256 * EXP_P, 256 * EXP_S

def h_clamped(bf):  # bf16 scale -> f32 -> fp16(RNE, 次正规钳 0) -> f32, 与 repack f2h 语义一致
    f = (bf.astype(np.uint32) << 16).view(np.float32)
    h = f.astype(np.float16)
    h[(h.view(np.uint16) & 0x7C00) == 0] = 0
    return h.astype(np.float32)

def dequant_rows(mm, proj, rows, cols, kfull):  # 返回 [len(rows)][len(cols)] 的 fp16 精确权重 (f32 表示), E 为当前专家号 (模块全局)
    base = proj * SEC + E * EXP_P
    raw = np.frombuffer(mm, dtype=np.uint32, offset=base, count=2048 * (kfull // 8) if proj < 2 else 6144 * (kfull // 8)).reshape(-1, kfull // 8)
    sb = 3 * SEC + proj * SSEC + E * EXP_S
    sc = np.frombuffer(mm, dtype=np.uint16, offset=sb, count=(raw.shape[0]) * (kfull // 128)).reshape(-1, kfull // 128)
    raw = raw[rows][:, cols[0] // 8:(cols[-1] + 1) // 8 + (0 if (cols[-1] + 1) % 8 == 0 else 1)]
    nib = np.stack([(raw >> (4 * e)) & 0xF for e in range(8)], axis=-1).reshape(len(rows), -1).astype(np.int32)  # [r][k 片]
    k0 = cols[0] // 8 * 8
    nib = nib[:, cols[0] - k0:cols[-1] + 1 - k0]
    s = h_clamped(sc[rows][:, cols[0] // 128:cols[-1] // 128 + 1])  # [r][组]
    q = (nib - 8).astype(np.float32)
    w = (q * np.repeat(s, 128, axis=1)).astype(np.float16).astype(np.float32)  # 片上 Mul half 的一次 RNE 舍入
    return w

lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
rng = np.random.default_rng(3)
x = (rng.standard_normal((T, D)) * 0.5).astype(np.float16)
# 构造路由: 专家计数覆盖 1 / 17 / 64 / 65 / 0, 其余 token 摊给一个大专家; 每 token 分配数不超 8
counts = [1, 17, 64, 65]
slots = [5, 40, 100, 200]
etab = np.zeros((NSLOT, 2), dtype=np.int32)
tix = np.zeros(T * 8 + 8, dtype=np.int32)
wrt = np.zeros(T * 8 + 8, dtype=np.float32)
off = 0
for s_, c_ in zip(slots, counts):
    etab[s_, 0], etab[s_, 1] = c_, off
    tix[off:off + c_] = (np.arange(c_) * 7 + s_) % T  # 打散的 token 序
    wrt[off:off + c_] = rng.uniform(0.2, 1.5, c_).astype(np.float32)
    off += c_
y = np.zeros((T, D), dtype=np.float32)
y2 = np.zeros((T, D), dtype=np.float32)
args = lambda yy: (CHIP, MOE, T, x.ctypes.data_as(ctypes.c_void_p), etab.ctypes.data_as(ctypes.c_void_p),
                   tix.ctypes.data_as(ctypes.c_void_p), wrt.ctypes.data_as(ctypes.c_void_p), yy.ctypes.data_as(ctypes.c_void_p))
lib.glm_npu_pf_dbg(*args(y))
lib.glm_npu_pf_dbg(*args(y2))
det = int((y.view(np.uint32) != y2.view(np.uint32)).sum())
print(f"{'✅' if det == 0 else '❌'} 两次运行逐位一致 (diff {det})")
# numpy 参考 (芯 CHIP 的 partial): gate/up 行片 [CHIP*256,+256), down 列片 [CHIP*256,+256)
mm = np.memmap(f'{LOCAL}/npu_experts/layer_{MOE + 3:02d}.bin', dtype=np.uint8, mode='r')
yref = np.zeros((T, D), dtype=np.float64)
rows_gu = list(range(CHIP * 256, CHIP * 256 + 256))
cols_dn = list(range(CHIP * 256, CHIP * 256 + 256))
for s_, c_ in zip(slots, counts):
    E = s_ + 12  # NPU slot -> 源文件专家号 (前 12 个在 GPU)
    wg = dequant_rows(mm, 0, rows_gu, list(range(D)), D)
    wu = dequant_rows(mm, 1, rows_gu, list(range(D)), D)
    wd = dequant_rows(mm, 2, list(range(D)), cols_dn, FFE)
    toff = etab[s_, 1]
    tk = tix[toff:toff + c_]
    xv = x[tk].astype(np.float32)
    g = xv @ wg.T
    u = xv @ wu.T
    sil = g / (1.0 + np.exp(-g)) * u
    h = np.clip(sil * wrt[toff:toff + c_, None], -65504, 65504).astype(np.float16).astype(np.float32)
    part = h @ wd.T  # [c_][6144]
    np.add.at(yref, tk, part.astype(np.float64))
print(f'ℹ️ y 量级: kernel {np.abs(y).max():.3f}, ref {np.abs(yref).max():.3f}')
mask = np.abs(yref) > 1e-3
rel = np.abs(y.astype(np.float64) - yref)[mask] / np.abs(yref)[mask]
num = y[mask.any(axis=1)].astype(np.float64)
ref = yref[mask.any(axis=1)]
cos = (num * ref).sum() / (np.linalg.norm(num) * np.linalg.norm(ref) + 1e-30)
rms = np.sqrt(((y - yref) ** 2).mean()) / (np.sqrt((yref ** 2).mean()) + 1e-30)
print(f'ℹ️ 相对 RMS {rms:.3e}, cos {cos:.8f}, rel 中位 {np.median(rel):.2e} / p99 {np.quantile(rel, 0.99):.2e} / max {rel.max():.2e}')
ok = det == 0 and rms < 3e-3 and cos > 0.999995
print('✅ 通过' if ok else '❌ 未达标')
os._exit(0 if ok else 1)  # NPU 常驻线程卡正常退出
