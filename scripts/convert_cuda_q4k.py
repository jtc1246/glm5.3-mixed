# CUDA 侧权重转换: 官方 fp8 非专家张量 -> q4_K (ggml 官方编码器), 其余透传, 输出单个 safetensors
import ctypes, json, struct, sys, os, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根
sys.path.insert(0, f'{ROOT}/vendor')
from gguf import quants as gq
from gguf import GGMLQuantizationType

NONEXPERT = os.environ.get('GLM_NONEXPERT', '/root/local_llm/tmp_models/glm53_official_nonexpert')  # 官方非专家原值目录
CUDA_PART = os.environ.get('GLM_CUDA_PART', '/root/local_llm/tmp_models/glm53_cuda_part')  # cuda 中间产物目录  # 权重根目录 (环境变量可覆盖)
SRC = f'{NONEXPERT}/nonexpert.safetensors'
OUT_DIR = CUDA_PART
OUT = os.path.join(OUT_DIR, 'cuda_weights.safetensors')
Q4_K, ROW_BYTES_PER_256 = 12, 144
CONVERT_SUFFIX = ('self_attn.q_a_proj.weight', 'self_attn.q_b_proj.weight', 'self_attn.kv_a_proj_with_mqa.weight', 'self_attn.kv_b_proj.weight', 'self_attn.o_proj.weight', 'shared_experts.gate_proj.weight', 'shared_experts.up_proj.weight', 'shared_experts.down_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight')  # mlp.xx_proj 只有 dense 层 0-2 存在 (专家不在本文件)

g = ctypes.CDLL(f'{ROOT}/hf_mirror/libggml-base.so') # 入库的 llama.cpp b80ec40d 编译产物 (与当初量化用的逐字节相同)
g.ggml_quantize_chunk.restype = ctypes.c_size_t
g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
E4M3_LUT = np.zeros(256, dtype=np.float32)  # fp8 e4m3fn 查表
for i in range(256):
    s, e, m = (i >> 7), (i >> 3) & 0xF, i & 7
    if e == 0: v = (m / 8.0) * 2.0 ** -6
    elif e == 15 and m == 7: v = float('nan')
    else: v = (1 + m / 8.0) * 2.0 ** (e - 7)
    E4M3_LUT[i] = -v if s else v

def log(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)

f = open(SRC, 'rb')
hn = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(hn))
data_base = 8 + hn
def load_raw(name):
    s, e = hdr[name]['data_offsets']
    f.seek(data_base + s)
    return np.frombuffer(f.read(e - s), dtype=np.uint8)

def quantize_q4k(w):  # w: f32 [n, k], 返回 u8 [n, k/256*144]
    n, k = w.shape
    out = np.empty((n, k // 256 * ROW_BYTES_PER_256), dtype=np.uint8)
    def part(r0, r1):
        src = np.ascontiguousarray(w[r0:r1])
        nb = g.ggml_quantize_chunk(Q4_K, src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out[r0:r1].ctypes.data_as(ctypes.c_void_p), 0, r1 - r0, k, None)
        assert nb == out[r0:r1].nbytes, f'❌ 字节数不符 {nb}'
    step = max(1, (n + 15) // 16)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda r: part(r, min(r + step, n)), range(0, n, step)))
    return out

names = [k for k in hdr if k != '__metadata__']
out_tensors = {}  # name -> (np数组, 元信息dtype, shape)
quant_meta = {}
errs = []
for name in sorted(names):
    info = hdr[name]
    if name.endswith('weight_scale_inv'): continue  # 跟随主张量处理
    if info['dtype'] == 'F8_E4M3' and name.endswith(CONVERT_SUFFIX):
        raw = load_raw(name)
        n, k = info['shape']
        sc = load_raw(name + '_scale_inv').view(np.float32).reshape(-1, (k + 127) // 128)
        w = E4M3_LUT[raw].reshape(n, k)  # [n,k] f32
        w *= np.repeat(np.repeat(sc, 128, 0)[:n], 128, 1)[:, :k]  # 128x128 块 scale
        q = quantize_q4k(w)
        ri = np.random.default_rng(0).integers(0, n)  # 抽一行验证往返误差
        d = gq.quants.dequantize(q[ri:ri+1], GGMLQuantizationType.Q4_K) if hasattr(gq, 'quants') else gq.dequantize(q[ri:ri+1], GGMLQuantizationType.Q4_K)
        rel = float(np.abs(d.reshape(-1) - w[ri]).mean() / (np.abs(w[ri]).mean() + 1e-20))
        errs.append(rel)
        out_tensors[name] = (q, 'U8', [n, q.shape[1]])
        quant_meta[name] = {'quant': 'q4_K', 'orig_shape': [n, k]}
        log(f'✅ {name} [{n},{k}] -> q4_K {q.nbytes/2**20:.1f}MiB 抽检相对误差 {rel:.4f}')
        continue
    raw = load_raw(name)  # 透传 (bf16/f32/fp8 indexer 及其 scale)
    out_tensors[name] = (raw, info['dtype'], info['shape'])
    quant_meta[name] = {'quant': 'passthrough', 'orig_dtype': info['dtype']}
    if name.endswith('weight') and info['dtype'] == 'F8_E4M3':  # indexer 的 scale 也要带上
        sn = name + '_scale_inv'
        if sn in hdr:
            out_tensors[sn] = (load_raw(sn), 'F32', hdr[sn]['shape'])
            quant_meta[sn] = {'quant': 'passthrough', 'orig_dtype': 'F32'}
# 写输出 safetensors
os.makedirs(OUT_DIR, exist_ok=True)
oh = {'__metadata__': {'source': 'zai-org/GLM-5.3 nonexpert', 'quant_map': json.dumps(quant_meta, ensure_ascii=False)}}
pos = 0
order = list(out_tensors)
for name in order:
    arr, dt, shape = out_tensors[name]
    oh[name] = {'dtype': dt, 'shape': shape, 'data_offsets': [pos, pos + arr.nbytes]}
    pos += arr.nbytes
hb = json.dumps(oh, separators=(',', ':')).encode()
with open(OUT, 'wb') as fo:
    fo.write(len(hb).to_bytes(8, 'little'))
    fo.write(hb)
    for name in order: fo.write(out_tensors[name][0].tobytes())
log(f'✅ 完成: {OUT} 共 {len(order)} 张量 {(8+len(hb)+pos)/2**30:.2f} GiB, q4_K 张量 {len(errs)} 个, 抽检误差 均值 {np.mean(errs):.4f} 最大 {np.max(errs):.4f}')
