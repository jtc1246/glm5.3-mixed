# 全量 case 分核对账: y8[core] vs 该核专家子集的 numpy 参考, 定位并发/大 m 问题
import ctypes, sys
import numpy as np

LOCAL = '/root/local_llm/models/glm53_local'
D, EXP_P, EXP_S = 6144, 6291456, 196608
PFN = 256 * 8 + 8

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
rng = np.random.default_rng(3)
T, moe = 256, 2
x16 = (rng.normal(0, 0.5, (T, D)) * (1 + rng.random((T, 1)))).astype(np.float16)
assign = {}
rng2 = np.random.default_rng(3)
_ = rng2.normal(0, 0.5, (T, D)); _ = rng2.random((T, 1))  # 不复用 - 直接重建与 test_npu_pf 不同亦可
for t in range(T):
    for s in rng.choice(244, 8, replace=False):
        assign.setdefault(int(s), []).append(t)
etab = np.zeros((244, 2), dtype=np.int32)
tix = np.zeros(PFN, dtype=np.int32)
wrt = np.zeros(PFN, dtype=np.float32)
off = 0
asg = {}
for slot in sorted(assign):
    toks = assign[slot]
    etab[slot] = (len(toks), off)
    asg[slot] = []
    for t in toks:
        w = float(rng.random() * 2 + 0.1)
        tix[off] = t
        wrt[off] = w
        asg[slot].append((t, w))
        off += 1
mx = max(len(v) for v in assign.values())
print(f'Σm={off}, 最大单专家 m={mx}')
y = np.zeros((T, D), dtype=np.float32)
lib.glm_npu_pf_dbg(0, moe, T, x16.ctypes.data_as(ctypes.c_void_p), etab.ctypes.data_as(ctypes.c_void_p), tix.ctypes.data_as(ctypes.c_void_p), wrt.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p))
xf = x16.astype(np.float32)
for core in range(8):
    y8 = np.zeros((T, D), dtype=np.float32)
    lib.glm_npu_pf_y8(0, core, T, y8.ctypes.data_as(ctypes.c_void_p))
    yref = np.zeros((T, D), dtype=np.float32)
    bad_exp = []
    for slot in sorted(asg):
        if slot % 8 != core: continue
        g_w, u_w, d_w = dq_expert_f16(moe, slot + 12)
        ye = np.zeros((T, D), dtype=np.float32)
        for tok, w in asg[slot]:
            g = g_w[0:256] @ xf[tok]
            u = u_w[0:256] @ xf[tok]
            h = (g / (1 + np.exp(-g)) * u * w).astype(np.float16).astype(np.float32)
            ye[tok] += d_w[:, 0:256] @ h
        yref += ye
    rel = np.abs(y8 - yref).max() / (np.abs(yref).max() + 1e-9)
    ms = sorted(len(asg[s]) for s in asg if s % 8 == core)
    print(f'core {core}: 相对误差 {rel:.3e} {"✅" if rel < 1e-3 else "❌"} (专家 m 分布 min={ms[0]} max={ms[-1]})')
print('完成')
