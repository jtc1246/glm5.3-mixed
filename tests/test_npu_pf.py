# NPU prefill chunk FFN (k_pf_moe/k_pf_red) 数值对照: 单芯 partial vs numpy (fp16 反量化语义)
# 芯 0 切片: gate/up 取行 [0,256), down 取 k 列 [0,256); 专家槽 slot = 专家号-12
import os
import ctypes, sys
import numpy as np

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
D, FFE = 6144, 2048
EXP_P, EXP_S = 6291456, 196608
PFN = 256 * 8 + 8

def dq_expert_f16(m, e):  # 返回 (gate, up, down) 的 f16 语义权重 f32 数组: w = f16(q * f16(bf16_scale))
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
        sch[np.abs(sch) < 6.103515625e-05] = 0  # pack 存 fp16 scale, 次正规钳 0 (repack f2h 语义)
        w = (q * np.repeat(sch.astype(np.float32), 128, axis=1)).astype(np.float16).astype(np.float32)
        out.append(w)
    return out

def ref_chip0(moe, assign, x16):  # assign: {slot: [(tok, w), ...]}; 返回 y [T][6144] f32
    T = x16.shape[0]
    y = np.zeros((T, D), dtype=np.float32)
    xf = x16.astype(np.float32)
    for slot, lst in assign.items():
        g_w, u_w, d_w = dq_expert_f16(moe, slot + 12)
        for tok, w in lst:
            g = g_w[0:256] @ xf[tok]  # 芯 0: gate/up 行 [0,256)
            u = u_w[0:256] @ xf[tok]
            h = (g / (1 + np.exp(-g)) * u * w).astype(np.float16).astype(np.float32)
            y[tok] += d_w[:, 0:256] @ h  # down k 列 [0,256)
    return y

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
rng = np.random.default_rng(3)

def run_case(name, moe, T, assign):  # assign: {slot: [tok,...]}
    x16 = (rng.normal(0, 0.5, (T, D)) * (1 + rng.random((T, 1)))).astype(np.float16)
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
    y = np.zeros((T, D), dtype=np.float32)
    lib.glm_npu_pf_dbg(0, moe, T,
        x16.ctypes.data_as(ctypes.c_void_p), etab.ctypes.data_as(ctypes.c_void_p),
        tix.ctypes.data_as(ctypes.c_void_p), wrt.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p))
    yr = ref_chip0(moe, asg, x16)
    denom = np.abs(yr).max() + 1e-9
    rel = np.abs(y - yr).max() / denom
    cos = float((y.ravel() @ yr.ravel()) / (np.linalg.norm(y) * np.linalg.norm(yr) + 1e-12))
    print(f'{name}: 最大相对误差 {rel:.3e}, cos {cos:.8f} {"✅" if rel < 3e-2 and cos > 0.9999 else "❌"}')

run_case('单专家 m=3 (尾块填充)', 0, 4, {7: [0, 2, 3]})
run_case('单专家 m=40 (M1=3)', 0, 40, {5: list(range(40))})
run_case('多专家小批', 1, 16, {s: [t for t in range(16) if (t * 7 + s) % 5 == 0] for s in range(0, 60, 3) if any((t * 7 + s) % 5 == 0 for t in range(16))})
assign_full = {}
for t in range(256):
    for s in rng.choice(244, 8, replace=False):
        assign_full.setdefault(int(s), []).append(t)
run_case('全量 T=256 x8 专家', 2, 256, assign_full)
print('完成')
