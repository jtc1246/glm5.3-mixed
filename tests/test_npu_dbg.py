# 单芯 NPU 专家链分段对照: gate/up 输出 (yall), h_all, partial y vs numpy (w4a8 语义)
import os
import ctypes, sys
import numpy as np

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
D, FFE = 6144, 2048
EXP_P, EXP_S = 6291456, 196608

def quant8(v):  # per-128, 与 k_qx8 一致
    v = v.astype(np.float32).reshape(-1, 128)
    amax = np.maximum(np.abs(v).max(axis=1, keepdims=True), 1e-30)
    return np.rint(v * (127.0 / amax)).astype(np.int32).reshape(-1), (amax[:, 0] / 127.0)
def fp16c(sc):
    h = sc.astype(np.float16)
    h[np.abs(h) < 6.103515625e-05] = 0
    return h.astype(np.float32)
def load_expert(m, e):  # (packed[3], scale[3]) 原始
    f = open(f'{LOCAL}/npu_experts/layer_{m+3:02d}.bin', 'rb')
    pks, scs = [], []
    for p, (n, k) in enumerate([(2048, D), (2048, D), (D, 2048)]):
        f.seek(p * 256 * EXP_P + e * EXP_P)
        pks.append(np.frombuffer(f.read(n * k // 2), dtype=np.uint32).reshape(n, k // 8))
        f.seek(3 * 256 * EXP_P + p * 256 * EXP_S + e * EXP_S)
        scs.append((np.frombuffer(f.read(n * k // 64), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, k // 128))
    return pks, scs
def w4a8_rows(pk, sc, qx, sx, rows):  # 指定行的 w4a8 输出
    n, k8 = pk[rows].shape
    k = k8 * 8
    nib = ((pk[rows][:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.int32) - 8
    qw = nib.reshape(n, k)
    dots = np.einsum('ngk,gk->ng', qw.reshape(n, k // 128, 128), qx.reshape(k // 128, 128))
    return (dots.astype(np.float32) * fp16c(sc[rows]) * sx).sum(axis=1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
rng = np.random.default_rng(5)
x16 = (rng.standard_normal(D) * 0.03).astype(np.float16)
x32 = x16.astype(np.float32)
m, chip = 0, 0  # moe 层 0 (model 层 3), 芯 0
slots = np.array([5, 100, 243, 0, 7, 55, 200, 31], dtype=np.int32)  # NPU 槽位 (专家号 = slot+12)
wv = np.array([0.3, 0.5, 0.2, 0.0, 1.1, 0.7, 0.4, 0.9], dtype=np.float32)  # 含一个 w=0 空转槽
y = np.zeros(D, dtype=np.float32)
yall = np.zeros(8 * 512, dtype=np.float32)
hall = np.zeros(2048, dtype=np.float32)
lib.glm_npu_dbg(chip, m, slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), wv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                yall.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hall.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
# numpy 参考
qx, sx = quant8(x32)
h_ref = np.zeros(2048, dtype=np.float32)
yall_ref = np.zeros((8, 512), dtype=np.float32)
y_ref = np.zeros(D, dtype=np.float32)
for i in range(8):
    e = int(slots[i]) + 12
    pks, scs = load_expert(m, e)
    rows = np.arange(chip * 256, chip * 256 + 256)
    g = w4a8_rows(pks[0], scs[0], qx, sx, rows)
    u = w4a8_rows(pks[1], scs[1], qx, sx, rows)
    yall_ref[i, :256] = g
    yall_ref[i, 256:] = u
    h16 = (g / (1 + np.exp(-g)) * u).astype(np.float16).astype(np.float32)
    h_ref[i * 256:(i + 1) * 256] = h16 * wv[i]
qh, sh = quant8(h_ref)
for i in range(8):
    e = int(slots[i]) + 12
    pks, scs = load_expert(m, e)
    # down 本芯列切: u32 列 [chip*32, +32), scale 列 [chip*2, +2); 与 h 槽位 i 的 2 组对齐
    pk_sl = pks[2][:, chip * 32:chip * 32 + 32]
    sc_sl = scs[2][:, chip * 2:chip * 2 + 2]
    nib = ((pk_sl[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.int32) - 8
    qw = nib.reshape(D, 256)
    dots = np.einsum('ngk,gk->ng', qw.reshape(D, 2, 128), qh[i * 256:(i + 1) * 256].reshape(2, 128))
    y_ref += (dots.astype(np.float32) * fp16c(sc_sl) * sh[i * 2:i * 2 + 2]).sum(axis=1)
for name, a, b in [('yall(gate/up)', yall.reshape(8, 512), yall_ref), ('h_all', hall, h_ref), ('partial y', y, y_ref)]:
    rel = np.abs(a - b).max() / (np.abs(b).max() + 1e-20)
    print(f'{name}: 最大相对误差 {rel:.3e} {"✅" if rel < 2e-3 else "❌"} | npu 范围 [{np.nanmin(a):.4g},{np.nanmax(a):.4g}] ref [{b.min():.4g},{b.max():.4g}] | npu nan {int(np.isnan(a).sum())}')
