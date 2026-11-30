# k_pf_moe 分阶段定位: slot 0 (core 0), m=3, 核对 xp 打包 / yg (gu 输出) / hp 打包 / y8 散射
import ctypes, sys
import numpy as np

LOCAL = '/root/local_llm/models/glm53_local'
D, EXP_P, EXP_S = 6144, 6291456, 196608
PFN = 256 * 8 + 8
PF_XP = 48 * 16 * 2048 * 2
PF_HP = 2 * 16 * 2048 * 2

def dq_expert_f16(m, e):
    f = open(f'{LOCAL}/npu_experts/layer_{m+3:02d}.bin', 'rb')
    out = []
    for p, (n, k) in enumerate([(2048, D), (2048, D), (D, 2048)]):
        f.seek(p * 256 * EXP_P + e * EXP_P)
        pk = np.frombuffer(f.read(n * k // 2), dtype=np.uint32).reshape(n, k // 8)
        nib = ((pk[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.int32) - 8
        q = nib.reshape(n, k).astype(np.float32)
        f.seek(3 * 256 * EXP_P + p * 256 * EXP_S + e * EXP_S)
        sc = (np.frombuffer(f.read(n * k // 64), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, k // 128)
        sch = sc.astype(np.float16)
        sch[np.abs(sch) < 6.103515625e-05] = 0
        w = (q * np.repeat(sch.astype(np.float32), 128, axis=1)).astype(np.float16).astype(np.float32)
        out.append(w)
    return out

lib = ctypes.CDLL('/root/local_llm/glm5.3-mixed/engine/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_npu_pf_scr.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
rng = np.random.default_rng(3)
T, m, slot, moe = 4, 3, 0, 0
toks = [0, 2, 3]
x16 = (rng.normal(0, 0.5, (T, D))).astype(np.float16)
etab = np.zeros((244, 2), dtype=np.int32)
etab[slot] = (m, 0)
tix = np.zeros(PFN, dtype=np.int32)
tix[:m] = toks
wrt = np.zeros(PFN, dtype=np.float32)
wrt[:m] = [0.5, 1.0, 2.0]
y = np.zeros((T, D), dtype=np.float32)
lib.glm_npu_pf_dbg(0, moe, T, x16.ctypes.data_as(ctypes.c_void_p), etab.ctypes.data_as(ctypes.c_void_p), tix.ctypes.data_as(ctypes.c_void_p), wrt.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p))
# 1. xp 打包核对 (core 0 scratch 起始): 期望 xp[kc][mi=0][ki][r][j] = x行r (tok) 的 [kc*128+ki*16+j], r>=3 为 0
xp = np.zeros(PF_XP, dtype=np.uint8)
lib.glm_npu_pf_scr(0, ctypes.c_uint64(0), ctypes.c_uint64(PF_XP), xp.ctypes.data_as(ctypes.c_void_p))
xp = xp.view(np.float16)[:48 * 2048].reshape(48, 8, 16, 16)  # M1=1: [kc][8ki][16m][16k] 紧凑
xref = np.zeros((48, 8, 16, 16), dtype=np.float16)
for r, t in enumerate(toks):
    for kc in range(48):
        for ki in range(8):
            xref[kc, ki, r] = x16[t, kc * 128 + ki * 16:kc * 128 + ki * 16 + 16]
print('xp 打包:', '✅ 一致' if np.array_equal(xp, xref) else f'❌ 不一致 ({int((xp != xref).sum())}/{xref.size})')
# 2. yg (gu 输出 [m][512] f32, 位于 scratch + PF_XP + PF_HP)
yg = np.zeros(256 * 512, dtype=np.float32)
lib.glm_npu_pf_scr(0, ctypes.c_uint64(PF_XP + PF_HP), ctypes.c_uint64(256 * 512 * 4), yg.ctypes.data_as(ctypes.c_void_p))
yg = yg.reshape(256, 512)
g_w, u_w, d_w = dq_expert_f16(moe, slot + 12)
xf = x16.astype(np.float32)
gref = np.stack([g_w[0:256] @ xf[t] for t in toks])
uref = np.stack([u_w[0:256] @ xf[t] for t in toks])
ygref = np.concatenate([gref, uref], axis=1)  # [3][512]
rel = np.abs(yg[:3] - ygref).max() / (np.abs(ygref).max() + 1e-9)
print(f'yg (gu): 最大相对误差 {rel:.3e} {"✅" if rel < 2e-2 else "❌"}')
# 3. hp 打包 ([2 kc][M1=1][2048]): 期望 = pack(f16(silu(g)*u*w))
h = (gref / (1 + np.exp(-gref)) * uref * np.array(wrt[:m])[:, None]).astype(np.float16)
hp = np.zeros(PF_HP, dtype=np.uint8)
lib.glm_npu_pf_scr(0, ctypes.c_uint64(PF_XP), ctypes.c_uint64(PF_HP), hp.ctypes.data_as(ctypes.c_void_p))
hp = hp.view(np.float16)[:2 * 2048].reshape(2, 8, 16, 16)  # M1=1 紧凑
hpref = np.zeros((2, 8, 16, 16), dtype=np.float16)
for r in range(m):
    for kc in range(2):
        for ki in range(8):
            hpref[kc, ki, r] = h[r, kc * 128 + ki * 16:kc * 128 + ki * 16 + 16]
hrel = np.abs(hp[:, :, :m].astype(np.float32) - hpref[:, :, :m].astype(np.float32)).max() / (np.abs(hpref).max() + 1e-9)
print(f'hp (silu+打包, 仅真实行): 最大相对误差 {hrel:.3e} {"✅" if hrel < 2e-2 else "❌"}')
for r in range(m):
    e = np.abs(hp[:, :, r].astype(np.float32) - hpref[:, :, r].astype(np.float32)).max()
    print(f'  行{r}: 绝对差 {e:.4f} (量级 {np.abs(hpref[:, :, r]).max():.3f})')
heng = np.zeros((16, 256), dtype=np.float32)  # 反打包引擎 h
for r in range(16):
    for kc in range(2):
        for ki in range(8):
            heng[r, kc * 128 + ki * 16:kc * 128 + ki * 16 + 16] = hp[kc, ki, r].astype(np.float32)
print('引擎 h 行1 前6:', heng[1][:6])
print('参考 h 行1 前6:', h[1][:6].astype(np.float32))
print('参考(w=0.5) 行1:', (h[1][:6].astype(np.float32) / wrt[1] * 0.5))
sil = (gref / (1 + np.exp(-gref)) * uref).astype(np.float32)
print('silu*u 无权重 行1:', sil[1][:6])
print('g 行1 前6:', gref[1][:6], ' u:', uref[1][:6])
np.savez('/root/local_llm/glm5.3-mixed/logs/pf_dbg.npz', heng=heng, g=gref, u=uref, w=wrt[:m], yg=yg[:16])
# 4. y8 core0 / 最终 y
y8 = np.zeros((T, D), dtype=np.float32)
lib.glm_npu_pf_y8(0, 0, T, y8.ctypes.data_as(ctypes.c_void_p))
yref = np.zeros((T, D), dtype=np.float32)
for r, t in enumerate(toks):
    yref[t] = d_w[:, 0:256] @ h[r].astype(np.float32)
r8 = np.abs(y8 - yref).max() / (np.abs(yref).max() + 1e-9)
ry = np.abs(y - yref).max() / (np.abs(yref).max() + 1e-9)
print(f'y8[core0]: 相对误差 {r8:.3e} {"✅" if r8 < 2e-2 else "❌"}; 归约后 y: {ry:.3e} {"✅" if ry < 2e-2 else "❌"}')
print('完成')
