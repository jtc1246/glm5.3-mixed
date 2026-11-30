# 逐层数值对照: 引擎 glm_dbg_step vs numpy 全精度镜像 (fp16 转换点一致), 覆盖 dense/MoE/注意力/两个位置
import os
import ctypes, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
sys.path.insert(0, f'{ROOT}/vendor')
sys.path.insert(0, f'{ROOT}/tests')
from gguf import quants as gq
from gguf import GGMLQuantizationType

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
D, VOCAB, NL, ND = 6144, 154880, 78, 3
QL, KVL, RP, KVD, NH, QKH = 2048, 512, 64, 576, 64, 256
FFD, FFE, NE, TOPK = 12288, 2048, 256, 8
def rb(k): return k // 256 * 144
ATTN_L = 2048 * rb(D) + 16384 * rb(QL) + 576 * rb(D) + 28672 * rb(KVL) + D * rb(16384)
OFF = {'q_a': (0, 2048, D), 'q_b': (2048 * rb(D), 16384, QL), 'kv_a': (2048 * rb(D) + 16384 * rb(QL), 576, D),
       'kv_b': (2048 * rb(D) + 16384 * rb(QL) + 576 * rb(D), 28672, KVL),
       'o': (2048 * rb(D) + 16384 * rb(QL) + 576 * rb(D) + 28672 * rb(KVL), D, 16384)}
SHARED_L, DENSE_L = 2048 * rb(D) * 2 + D * rb(FFE), FFD * rb(D) * 2 + D * rb(FFD)
EXP_P, EXP_S = 6291456, 196608

attn_f = open(f'{LOCAL}/cuda/attn_q4k.bin', 'rb')
def dq_attn(L, name):
    off, n, k = OFF[name]
    attn_f.seek(ATTN_L * L + off)
    raw = np.frombuffer(attn_f.read(n * rb(k)), dtype=np.uint8).reshape(n, rb(k))
    return gq.dequantize(raw, GGMLQuantizationType.Q4_K).reshape(n, k)
def dq_file(path, off, n, k):
    f = open(path, 'rb')
    f.seek(off)
    raw = np.frombuffer(f.read(n * rb(k)), dtype=np.uint8).reshape(n, rb(k))
    return gq.dequantize(raw, GGMLQuantizationType.Q4_K).reshape(n, k)
norms = np.fromfile(f'{LOCAL}/cuda/norms.f32.bin', dtype=np.float32).reshape(-1)[:NL * 14848].reshape(NL, 14848)
gate_w = np.memmap(f'{LOCAL}/cuda/gate.f32.bin', dtype=np.float32, mode='r', shape=(NL - ND, NE, D))
gate_b = np.fromfile(f'{LOCAL}/cuda/gate_bias.f32.bin', dtype=np.float32).reshape(NL - ND, NE)
emb = np.memmap(f'{LOCAL}/cuda/embed.fp16.bin', dtype=np.float16, mode='r', shape=(VOCAB, D))

def rms(x, w, eps):  # 引擎: f32 归一 x w, 输出 f16
    return ((x * (1.0 / np.sqrt((x.astype(np.float64) * x).mean().astype(np.float32) + eps))) * w).astype(np.float16)

def q8_enc(x):  # ggml Q8_0 语义: 每 32 块 d=amax/127, q=roundf(x/d) (id 由 f32 d 求倒, d 存 fp16)
    v = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(v).max(axis=1, keepdims=True)
    d = amax / 127.0
    idv = np.where(d > 0, 1.0 / np.maximum(d, 1e-45), 0.0)
    y = v * idv
    q = np.copysign(np.floor(np.abs(y) + 0.5), y).astype(np.int8)  # roundf
    return q.reshape(-1), d[:, 0].astype(np.float16)

def q8_rt(x):  # 往返: 量化再反量化 (计算语义 w = f16(d)*q)
    q, d = q8_enc(x)
    return (np.repeat(d.astype(np.float32), 32) * q).reshape(x.shape)

def rope_rot(r, pos):  # [.., 64] -> 去交织旋转
    inv = (8e6) ** (-2.0 * np.arange(32, dtype=np.float32) / 64)
    c, s = np.cos(pos * inv), np.sin(pos * inv)
    ev, od = r[..., 0::2], r[..., 1::2]
    return np.concatenate([ev * c - od * s, od * c + ev * s], axis=-1)

def dq_expert(m, e):  # (gate, up, down) f32
    f = open(f'{LOCAL}/npu_experts/layer_{m+3:02d}.bin', 'rb')
    out = []
    for p, (n, k) in enumerate([(2048, D), (2048, D), (D, 2048)]):
        f.seek(p * 256 * EXP_P + e * EXP_P)
        pk = np.frombuffer(f.read(n * k // 2), dtype=np.uint32).reshape(n, k // 8)
        nib = ((pk[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.int8) - 8
        w = nib.reshape(n, k).astype(np.float32)
        f.seek(3 * 256 * EXP_P + p * 256 * EXP_S + e * EXP_S)
        sc = np.frombuffer(f.read(n * k // 64), dtype=np.uint16).astype(np.uint32) << 16
        sc = sc.view(np.float32).reshape(n, k // 128)
        out.append(w * np.repeat(sc, 128, axis=1))
    return out

G_cache = {}  # (层) -> list of [576] f16 行
def ref_forward(tokens, n_layers):  # 返回最后一个 token 在 n_layers 深度的残差 (pending 已加)
    for L in range(n_layers):
        G_cache[L] = []
    x = None
    for pos, tok in enumerate(tokens):
        x = emb[tok].astype(np.float32).copy()
        for L in range(n_layers):
            nr = norms[L]
            xh = rms(x, nr[:D], 1e-5)
            qa = dq_attn(L, 'q_a') @ xh.astype(np.float32)
            qah = rms(qa, nr[2 * D:2 * D + QL], 1e-6)
            q = (dq_attn(L, 'q_b') @ qah.astype(np.float32)).reshape(NH, QKH)
            kva = dq_attn(L, 'kv_a') @ xh.astype(np.float32)
            q[:, 192:] = rope_rot(q[:, 192:], pos)
            kr = rope_rot(kva[512:], pos)
            ckv = kva[:512] * (1.0 / np.sqrt((kva[:512].astype(np.float64) * kva[:512]).mean().astype(np.float32) + 1e-6)) * nr[2 * D + QL:]
            row = q8_rt(np.concatenate([ckv, kr]).astype(np.float32))  # 引擎 KV 为 f32 Q8_0 量化
            if ROWCMP:  # 诊断: 与引擎真实行比对量化字节, 并改用引擎行继续
                eng = np.zeros(612, dtype=np.uint8)
                lib.glm_dbg_kvrow(L, pos, eng.ctypes.data_as(ctypes.c_void_p))
                eq, ed = eng[:576].view(np.int8), eng[576:].view(np.float16)
                rq, rd = q8_enc(np.concatenate([ckv, kr]).astype(np.float32))
                nbad = int((eq != rq).sum() + (ed != rd).sum())
                if nbad: print(f'  L{L} pos{pos}: 行字节差 {nbad}/594')
                row = (np.repeat(ed.astype(np.float32), 32) * eq).astype(np.float32)
            if len(G_cache[L]) == pos: G_cache[L].append(row)
            else: G_cache[L][pos] = row
            kvb = dq_attn(L, 'kv_b').astype(np.float16).reshape(NH, 448, KVL)  # 引擎常驻 f16
            qlat = np.einsum('hik,hi->hk', kvb[:, :192].astype(np.float32), q[:, :192])  # [64,512]
            qc = np.concatenate([qlat, q[:, 192:]], axis=1)  # [64,576]
            cache = np.stack(G_cache[L][:pos + 1]).astype(np.float32)  # [t,576]
            sc = (qc @ cache.T) / 16.0  # [64,t]
            sc -= sc.max(axis=1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=1, keepdims=True)
            olat = p @ cache[:, :512]  # [64,512]
            att = np.einsum('hrk,hk->hr', kvb[:, 192:].astype(np.float32), olat).astype(np.float16)  # [64,256]
            aout = dq_attn(L, 'o') @ att.reshape(-1).astype(np.float32)
            x += aout
            xh2 = rms(x, nr[D:2 * D], 1e-5)
            if L < ND:
                b = DENSE_L * L
                g = dq_file(f'{LOCAL}/cuda/dense_q4k.bin', b, FFD, D) @ xh2.astype(np.float32)
                u = dq_file(f'{LOCAL}/cuda/dense_q4k.bin', b + FFD * rb(D), FFD, D) @ xh2.astype(np.float32)
                h = (g / (1 + np.exp(-g)) * u).astype(np.float16)
                f_out = dq_file(f'{LOCAL}/cuda/dense_q4k.bin', b + 2 * FFD * rb(D), D, FFD) @ h.astype(np.float32)
            else:
                m = L - ND
                s = 1 / (1 + np.exp(-(gate_w[m].astype(np.float32) @ xh2.astype(np.float32))))
                sel = np.argsort(-(s + gate_b[m]), kind='stable')[:TOPK]
                wts = s[sel] / (s[sel].sum() + 1e-20) * 2.5
                b = SHARED_L * m
                g = dq_file(f'{LOCAL}/cuda/shared_q4k.bin', b, FFE, D) @ xh2.astype(np.float32)
                u = dq_file(f'{LOCAL}/cuda/shared_q4k.bin', b + FFE * rb(D), FFE, D) @ xh2.astype(np.float32)
                h = (g / (1 + np.exp(-g)) * u).astype(np.float16)
                f_out = dq_file(f'{LOCAL}/cuda/shared_q4k.bin', b + 2 * FFE * rb(D), D, FFE) @ h.astype(np.float32)
                def quant8(v16):  # 与 k_quant8 一致: per-128 amax 钳 1e-30, q = rint(x*(127/amax))
                    v = v16.astype(np.float32).reshape(-1, 128)
                    amax = np.maximum(np.abs(v).max(axis=1, keepdims=True), 1e-30)
                    return np.rint(v * (127.0 / amax)).astype(np.int32).reshape(-1), (amax[:, 0] / 127.0)
                def fp16c(sc):  # bf16->f32->fp16(次正规钳0)->f32
                    h = sc.astype(np.float16)
                    h[np.abs(h) < 6.103515625e-05] = 0
                    return h.astype(np.float32)
                def w4a8(m_, e_, proj, qx, sx):  # 返回 f32 [n]
                    f = open(f'{LOCAL}/npu_experts/layer_{m_+3:02d}.bin', 'rb')
                    n, k = [(2048, D), (2048, D), (D, 2048)][proj]
                    f.seek(proj * 256 * EXP_P + e_ * EXP_P)
                    pk = np.frombuffer(f.read(n * k // 2), dtype=np.uint32).reshape(n, k // 8)
                    nib = ((pk[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.int32) - 8
                    qw = nib.reshape(n, k)
                    f.seek(3 * 256 * EXP_P + proj * 256 * EXP_S + e_ * EXP_S)
                    sc = (np.frombuffer(f.read(n * k // 64), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, k // 128)
                    dots = np.einsum('ngk,gk->ng', qw.reshape(n, k // 128, 128), qx.reshape(k // 128, 128))  # i32 组点积
                    return (dots.astype(np.float32) * fp16c(sc) * sx).sum(axis=1)
                qx, sx = quant8(xh2)
                for e, w in zip(sel, wts):
                    g = w4a8(m, int(e), 0, qx, sx)
                    u = w4a8(m, int(e), 1, qx, sx)
                    h = (g / (1 + np.exp(-g)) * u).astype(np.float16)
                    qh, sh = quant8(h)
                    f_out += w * w4a8(m, int(e), 2, qh, sh)
            x += f_out
    return x

import os
ROWCMP = os.environ.get('GLM_TEST_ROWCMP') == '1'
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
tokens = [109377, 11]  # "你好" ","
for n_layers in [1, 4]:
    for upto in [1, 2]:
        lib.glm_reset()
        xe = np.zeros(D, dtype=np.float32)
        for t in tokens[:upto]:
            lib.glm_dbg_step(t, n_layers, xe.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        xr = ref_forward(tokens[:upto], n_layers)
        rel = np.abs(xe - xr).max() / np.abs(xr).max()
        cos = float(xe @ xr / np.linalg.norm(xe) / np.linalg.norm(xr))
        print(f'层数 {n_layers} tokens {upto}: 最大相对误差 {rel:.3e}, cos {cos:.8f} {"✅" if rel < 1e-2 else "❌"}')  # 阈 1e-2: fp8 KV 行在舍入边界对输入 ULP 敏感 (每行 1-3 字节翻档, GLM_TEST_ROWCMP=1 可验证), 换用引擎行后 <=1e-3
print('完成')
