# 独立验证 repack_npu 输出: 按 W4A8 布局公式解包, 与 layer bin 直接解码对照 (nibble 精确, scale fp16 RNE, W2 公式)
import os
import numpy as np

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
SRC = f'{MODELS}/glm53_local/npu_experts/layer_03.bin'
OUT = f'{MODELS}/glm53_local/npu_packed'
D, FFE, GPU_N = 6144, 2048, 12
EXP_P, EXP_S = 6291456, 196608
SEC, SSEC = 256 * EXP_P, 256 * EXP_S
GU_CORE, DN_CORE = 24 * 4 * 2240, 3 * 16 * 2240
GU_BYTES, DN_BYTES = GU_CORE * 8, DN_CORE * 8
EXP_BYTES = GU_BYTES + DN_BYTES

src = open(SRC, 'rb')
def src_nib_scale(proj, e, row, kk, kfull):  # 返回 (nibble q+8, scale f32)
    src.seek(proj * SEC + e * EXP_P + (row * (kfull // 8) + kk // 8) * 4)
    v = int.from_bytes(src.read(4), 'little')
    nib = (v >> (4 * (kk % 8))) & 0xF
    src.seek(3 * SEC + proj * SSEC + e * EXP_S + (row * (kfull // 128) + kk // 128) * 2)
    sc = np.frombuffer(src.read(2), dtype=np.uint16).astype(np.uint32) << 16
    return nib, float(sc.view(np.float32)[0])

def f2h_f(s):  # f32 -> fp16 RNE -> f32, 次正规钳 0 (与 repack 一致)
    h = np.float32(s).astype(np.float16)
    if np.abs(h) < 6.104e-05 and h != 0: return 0.0  # 次正规
    return float(np.float32(h))

rng = np.random.default_rng(42)
chips = {c: open(f'{OUT}/chip{c}.bin', 'rb') for c in range(8)}
bad = 0
for trial in range(300):
    e = int(rng.integers(GPU_N, 256))
    c = int(rng.integers(0, 8))
    slot = e - GPU_N
    kind = int(rng.integers(0, 3))  # 0 gate, 1 up, 2 down
    f = chips[c]
    base = slot * EXP_BYTES
    if kind < 2:  # gate/up: 堆叠行 gr = kind*256? 注意: 堆叠 512 行 = [gate 256][up 256]
        lr = int(rng.integers(0, 256))  # 专家内行 (本芯切片内 0..255)
        gr = kind * 256 + lr
        kk = int(rng.integers(0, D))
        core, ni, n0 = gr // 64, (gr % 64) // 16, gr % 16
        NI, sp, gi, k128 = 4, (kk // 128) // 2, (kk // 128) % 2, kk % 128
        t, p, rr = k128 // 32, (k128 % 32) // 16, k128 % 16
        spb = NI * (4 * 512 + 192)
        off = base + core * GU_CORE + sp * spb + ((t * NI + ni) * 512 + 32 * rr + 2 * n0 + p)
        f.seek(off)
        byte = f.read(1)[0]
        nib_pk = (byte >> (4 * gi)) & 0xF
        f.seek(base + core * GU_CORE + sp * spb + NI * 2048 + (gi * NI * 16 + ni * 16 + n0) * 2)
        s_pk = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
        nib_s, s_s = src_nib_scale(kind, e, c * 256 + lr, kk, D)
    else:  # down: 行 0..6143, k 列 = c*256 + kk256
        row = int(rng.integers(0, D))
        kk256 = int(rng.integers(0, 256))
        core, b, ni, n0 = row // 768, (row % 768) // 256, (row % 256) // 16, row % 16
        NI, sp, gi, k128 = 16, (kk256 // 128) // 2, (kk256 // 128) % 2, kk256 % 128
        t, p, rr = k128 // 32, (k128 % 32) // 16, k128 % 16
        spb = NI * (4 * 512 + 192)
        off = base + GU_BYTES + core * DN_CORE + b * 16 * 2240 + sp * spb + ((t * NI + ni) * 512 + 32 * rr + 2 * n0 + p)
        f.seek(off)
        nib_pk = (f.read(1)[0] >> (4 * gi)) & 0xF
        f.seek(base + GU_BYTES + core * DN_CORE + b * 16 * 2240 + sp * spb + NI * 2048 + (gi * NI * 16 + ni * 16 + n0) * 2)
        s_pk = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
        nib_s, s_s = src_nib_scale(2, e, row, c * 256 + kk256, FFE)
    ok = nib_pk == nib_s and abs(s_pk - f2h_f(s_s)) < 1e-12
    if not ok:
        bad += 1
        print(f'❌ trial{trial} kind{kind} e{e} c{c}: nib {nib_pk} vs {nib_s}, s {s_pk} vs {f2h_f(s_s)}')
print(f'nibble/scale 抽查 300 次, 失败 {bad}')
# W2 抽查: W2 = h2f(存储 s') * Sum(该组 128 个 nib)
f = chips[3]
e, slot, lr, g = 20, 8, 7, 5  # gate 行, 组 5
core, ni, n0 = (0 * 256 + lr) // 64, ((0 * 256 + lr) % 64) // 16, lr % 16
NI, sp, gi = 4, g // 2, g % 2
spb = NI * (4 * 512 + 192)
base = slot * EXP_BYTES + core * GU_CORE + sp * spb
f.seek(base + NI * 2048 + (gi * NI * 16 + ni * 16 + n0) * 2)
s_pk = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
f.seek(base + NI * 2048 + NI * 64 + (gi * NI * 16 + ni * 16 + n0) * 4)
w2 = float(np.frombuffer(f.read(4), dtype=np.float32)[0])
ssum = sum(src_nib_scale(0, e, 3 * 256 + lr, g * 128 + i, D)[0] for i in range(128))
print(f'W2 抽查: {w2} vs {np.float32(s_pk) * ssum} {"✅" if abs(w2 - np.float32(np.float32(s_pk) * ssum)) < 1e-6 * max(1, abs(w2)) else "❌"}')
assert bad == 0
print('✅ repack 验证通过')
