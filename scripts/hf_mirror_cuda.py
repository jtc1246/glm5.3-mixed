#!/usr/bin/env python3
# 小盘机器 (vast.ai) 上逐 bit 复现 cuda/ 9 个文件并上传 HF: 从官方 zai-org/GLM-5.3 (固定 commit) 范围下载源张量,
# 复现 convert_cuda_q4k.py (fp8 LUT -> 块 scale -> ggml q4_K) + export_cuda_bin.py (布局/bf16 转换) 的确定性链路,
# 与 glm53_local_manifest.json 比对 sha256 后上传。q4_K 用与本机完全相同的 libggml-base.so 二进制 (纯标量无 FMA, 跨机逐位一致)。
# 与 hf_mirror_npu_experts.py 共用同一个日志; 无状态: 远端已有且哈希一致则跳过, 本地不留任何文件, 换 --repo 可直接重跑
# 用法: HF_TOKEN=... python3 hf_mirror_cuda.py --repo user/repo [--files norms.f32.bin,...] [--no-upload] [--finalize]
import argparse, ctypes, hashlib, io, json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SRC_REPO = 'zai-org/GLM-5.3'
SRC_COMMIT = 'ba32f8c19c8738e2c57c71798c601d477a7bf844'  # 2026-10-14 HEAD, 本地 cuda 权重即源自该版本
SRC_BASE = f'https://huggingface.co/{SRC_REPO}/resolve/{SRC_COMMIT}/'
IDX_LAYERS = [0, 1, 2] + list(range(6, 75, 4))  # 21 个 indexer 层
Q4_K, MAX_RETRY = 12, 20
ALL_FILES = ['norms.f32.bin', 'gate_bias.f32.bin', 'gate.f32.bin', 'indexer.bin', 'dense_q4k.bin', 'shared_q4k.bin', 'attn_q4k.bin', 'embed.fp16.bin', 'lm_head.fp16.bin']

ap = argparse.ArgumentParser()
ap.add_argument('--repo', help='目标 HF 仓库, --no-upload 时可省')
ap.add_argument('--files', default=','.join(ALL_FILES), help='要处理的 cuda 文件列表 (逗号分隔)')
ap.add_argument('--workdir', default='glm53_mirror_work')
ap.add_argument('--threads', type=int, default=24)
ap.add_argument('--no-upload', action='store_true')
ap.add_argument('--private', action='store_true')
ap.add_argument('--ggml', default='/root/libggml-base.so', help='与本机相同的 libggml-base.so 路径')
ap.add_argument('--finalize', action='store_true', help='最后上传 README.md 与清单')
args = ap.parse_args()
if not args.no_upload and not args.repo: sys.exit('❌ 需要 --repo (或用 --no-upload)')
todo = args.files.split(',')
assert all(f in ALL_FILES for f in todo), f'❌ 文件名需属于 {ALL_FILES}'

HERE = os.path.dirname(os.path.abspath(__file__))
manifest = json.load(open(f'{HERE}/glm53_local_manifest.json'))['files']
os.makedirs(args.workdir, exist_ok=True)
log_f = open(os.path.join(args.workdir, 'mirror.log'), 'a')
log_lock = threading.Lock()
def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with log_lock:
        log_f.write(line + '\n')
        log_f.flush()
        print(line, file=sys.stderr, flush=True)

def fetch_range(path, start, end):
    for attempt in range(MAX_RETRY):
        try:
            hdrs = {'Range': f'bytes={start}-{end-1}'}
            if os.environ.get('HF_TOKEN'): hdrs['Authorization'] = f"Bearer {os.environ['HF_TOKEN']}"
            req = urllib.request.Request(SRC_BASE + path, headers=hdrs)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start: raise RuntimeError(f'长度不符 {len(data)} != {end-start}')
            return data
        except Exception as e:
            log(f'⚠️ range {path} {start}-{end} 第{attempt+1}次失败: {e}')
            time.sleep(min(30, 2 * attempt + 1))
    log(f'❌ range {path} {start}-{end} 重试耗尽, 中止')
    os._exit(1)

g = ctypes.CDLL(args.ggml)
g.ggml_quantize_chunk.restype = ctypes.c_size_t
g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
E4M3_LUT = np.zeros(256, dtype=np.float32)  # fp8 e4m3fn 查表 (与 convert_cuda_q4k.py 完全一致)
for i in range(256):
    s, e, m = (i >> 7), (i >> 3) & 0xF, i & 7
    if e == 0: v = (m / 8.0) * 2.0 ** -6
    elif e == 15 and m == 7: v = float('nan')
    else: v = (1 + m / 8.0) * 2.0 ** (e - 7)
    E4M3_LUT[i] = -v if s else v

log(f'===== cuda 复现开始: 源 {SRC_REPO}@{SRC_COMMIT}, 目标 {args.repo}, 文件 {todo}, no_upload={args.no_upload}')
log(f'ℹ️ 清单 sha256 {hashlib.sha256(open(f"{HERE}/glm53_local_manifest.json","rb").read()).hexdigest()}; libggml sha256 {hashlib.sha256(open(args.ggml,"rb").read()).hexdigest()}')

api = None
if not args.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
def remote_sha(rpath):
    info = api.get_paths_info(args.repo, [rpath])
    if not info or info[0].lfs is None: return None
    return info[0].lfs.sha256

req = urllib.request.Request(SRC_BASE + 'model.safetensors.index.json', headers={'Authorization': f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get('HF_TOKEN') else {})
with urllib.request.urlopen(req, timeout=120) as r: idx_raw = r.read()
log(f'ℹ️ 输入 model.safetensors.index.json {len(idx_raw)}B sha256 {hashlib.sha256(idx_raw).hexdigest()}')
weight_map = json.loads(idx_raw)['weight_map']
hdr_cache = {}
hdr_lock = threading.Lock()
def shard_header(shard):
    with hdr_lock:
        if shard in hdr_cache: return hdr_cache[shard]
    r1 = fetch_range(shard, 0, 8)
    n = int.from_bytes(r1, 'little')
    r2 = fetch_range(shard, 8, 8 + n)
    log(f'ℹ️ 输入 {shard} 头部 {8+n}B sha256 {hashlib.sha256(r1+r2).hexdigest()}')
    with hdr_lock:
        hdr_cache[shard] = (json.loads(r2), 8 + n)
    return hdr_cache[shard]

def raw(name, dtype, shape):  # 下载源张量原字节 (校验 dtype/shape, 记录输入哈希)
    shard = weight_map[name]
    hdr, base = shard_header(shard)
    info = hdr[name]
    assert info['dtype'] == dtype and info['shape'] == shape, f'❌ {name} 期望 {dtype}{shape} 实际 {info}'
    s, e = info['data_offsets']
    n_th = max(1, min(args.threads, (e - s) // (16 << 20)))  # 大张量分段并行
    parts = [None] * n_th
    def dl(t):
        a = s + (e - s) * t // n_th
        b = s + (e - s) * (t + 1) // n_th
        parts[t] = fetch_range(shard, base + a, base + b)
    with ThreadPoolExecutor(n_th) as ex:
        list(ex.map(dl, range(n_th)))
    data = b''.join(parts)
    log(f'ℹ️ 输入 {shard}[{base+s}:{base+e}] {name} sha256 {hashlib.sha256(data).hexdigest()}')
    return data

def quantize_q4k_src(prefix):  # 源 fp8+scale -> f32 -> q4_K 字节 (逐步与 convert_cuda_q4k.py 一致)
    shard = weight_map[prefix + '.weight']
    hdr, _ = shard_header(shard)
    n, k = hdr[prefix + '.weight']['shape']
    rawb = raw(prefix + '.weight', 'F8_E4M3', [n, k])
    sc = np.frombuffer(raw(prefix + '.weight_scale_inv', 'F32', [(n + 127) // 128, (k + 127) // 128]), dtype=np.float32).reshape(-1, (k + 127) // 128)
    w = E4M3_LUT[np.frombuffer(rawb, dtype=np.uint8)].reshape(n, k)
    w *= np.repeat(np.repeat(sc, 128, 0)[:n], 128, 1)[:, :k]
    out = np.empty((n, k // 256 * 144), dtype=np.uint8)
    def part(r0):
        r1 = min(r0 + step, n)
        src = np.ascontiguousarray(w[r0:r1])
        nb = g.ggml_quantize_chunk(Q4_K, src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out[r0:r1].ctypes.data_as(ctypes.c_void_p), 0, r1 - r0, k, None)
        assert nb == out[r0:r1].nbytes, f'❌ {prefix} 量化字节数不符 {nb}'
    step = max(1, (n + 15) // 16)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(part, range(0, n, step)))
    return out.tobytes()

def bf16_to_f32(buf):
    return ((np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).tobytes()

def bf16_to_fp16(name, buf):  # 与 export_cuda_bin.py 一致: 仅允许次正规微值舍入
    v32 = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    v16 = v32.astype(np.float16)
    diff = np.abs(v16.astype(np.float32) - v32)
    if diff.max() > 1e-7:
        log(f'❌ {name} fp16 最大绝对误差 {float(diff.max()):.3e} 超限, 中止')
        os._exit(1)
    bad = int((diff > 0).sum())
    if bad: log(f'ℹ️ {name}: {bad} 个次正规微值舍入, 最大绝对误差 {float(diff.max()):.2e}')
    return v16.tobytes()

def build(fname):  # 生成一个 cuda bin 的完整字节 (顺序与 export_cuda_bin.py 完全一致)
    bio = io.BytesIO()
    if fname == 'attn_q4k.bin':
        for L in range(78):
            p = f'model.layers.{L}.self_attn.'
            for t in ('q_a_proj', 'q_b_proj', 'kv_a_proj_with_mqa', 'kv_b_proj', 'o_proj'): bio.write(quantize_q4k_src(p + t))
    elif fname == 'shared_q4k.bin':
        for L in range(3, 78):
            for t in ('gate_proj', 'up_proj', 'down_proj'): bio.write(quantize_q4k_src(f'model.layers.{L}.mlp.shared_experts.{t}'))
    elif fname == 'dense_q4k.bin':
        for L in range(3):
            for t in ('gate_proj', 'up_proj', 'down_proj'): bio.write(quantize_q4k_src(f'model.layers.{L}.mlp.{t}'))
    elif fname == 'norms.f32.bin':
        for L in range(78):
            p = f'model.layers.{L}.'
            bio.write(bf16_to_f32(raw(p + 'input_layernorm.weight', 'BF16', [6144])))
            bio.write(bf16_to_f32(raw(p + 'post_attention_layernorm.weight', 'BF16', [6144])))
            bio.write(bf16_to_f32(raw(p + 'self_attn.q_a_layernorm.weight', 'BF16', [2048])))
            bio.write(bf16_to_f32(raw(p + 'self_attn.kv_a_layernorm.weight', 'BF16', [512])))
        bio.write(bf16_to_f32(raw('model.norm.weight', 'BF16', [6144])))
    elif fname == 'gate.f32.bin':
        for L in range(3, 78): bio.write(bf16_to_f32(raw(f'model.layers.{L}.mlp.gate.weight', 'BF16', [256, 6144])))
    elif fname == 'gate_bias.f32.bin':
        for L in range(3, 78): bio.write(raw(f'model.layers.{L}.mlp.gate.e_score_correction_bias', 'F32', [256]))
    elif fname == 'indexer.bin':
        for L in IDX_LAYERS:
            p = f'model.layers.{L}.self_attn.indexer.'
            bio.write(raw(p + 'wk.weight', 'F8_E4M3', [128, 6144]))
            bio.write(raw(p + 'wk.weight_scale_inv', 'F32', [1, 48]))
            bio.write(raw(p + 'wq_b.weight', 'F8_E4M3', [4096, 2048]))
            bio.write(raw(p + 'wq_b.weight_scale_inv', 'F32', [32, 16]))
            bio.write(bf16_to_f32(raw(p + 'weights_proj.weight', 'BF16', [32, 6144])))
            bio.write(bf16_to_f32(raw(p + 'k_norm.weight', 'BF16', [128])))
            bio.write(bf16_to_f32(raw(p + 'k_norm.bias', 'BF16', [128])))
    elif fname == 'embed.fp16.bin':
        bio.write(bf16_to_fp16('embed', raw('model.embed_tokens.weight', 'BF16', [154880, 6144])))
    elif fname == 'lm_head.fp16.bin':
        bio.write(bf16_to_fp16('lm_head', raw('lm_head.weight', 'BF16', [154880, 6144])))
    return bio.getvalue()

for fname in todo:
    rpath = f'cuda/{fname}'
    want = manifest[rpath]['sha256']
    if not args.no_upload and remote_sha(rpath) == want:
        log(f'✅ {rpath} 远端已存在且 sha256 一致, 跳过')
        continue
    t0 = time.time()
    data = build(fname)
    got = hashlib.sha256(data).hexdigest()
    if len(data) != manifest[rpath]['size'] or got != want:
        log(f'❌ {rpath} 复现结果 {len(data)}B sha256 {got} != 清单 {manifest[rpath]["size"]}B {want}, 中止')
        os._exit(1)
    log(f'✅ 输出 {rpath} {len(data)}B sha256 {got} 与清单一致 ({time.time()-t0:.0f}s)')
    if args.no_upload: continue
    for attempt in range(5):
        try:
            api.upload_file(path_or_fileobj=data, path_in_repo=rpath, repo_id=args.repo, commit_message=f'add {rpath}')
            r = remote_sha(rpath)
            if r != want:
                log(f'❌ {rpath} 上传后远端 sha256 {r} != {want}, 中止')
                os._exit(1)
            log(f'✅ 上传完成 {rpath} 远端 sha256 一致')
            break
        except Exception as e:
            log(f'⚠️ 上传 {rpath} 第{attempt+1}次失败: {e}')
            time.sleep(min(60, 5 * (attempt + 1)))
    else:
        log(f'❌ 上传 {rpath} 重试耗尽, 中止')
        os._exit(1)
if args.finalize and not args.no_upload:
    for src, rp in ((f'{HERE}/hf_repo_readme.md', 'README.md'), (f'{HERE}/glm53_local_manifest.json', 'glm53_local_manifest.json')):
        api.upload_file(path_or_fileobj=src, path_in_repo=rp, repo_id=args.repo, commit_message=f'add {rp}')
        log(f'✅ 上传说明 {rp}')
log(f'===== cuda 复现结束: {len(todo)} 个文件完成')
