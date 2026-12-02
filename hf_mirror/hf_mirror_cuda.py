#!/usr/bin/env python3
# 小盘机器 (vast.ai) 上逐 bit 复现 cuda/ 9 个文件并上传 HF: 从官方 zai-org/GLM-5.3 (固定 commit) 范围下载源张量,
# 复现 convert_cuda_q4k.py (fp8 LUT -> 块 scale -> ggml q4_K) + export_cuda_bin.py (布局/bf16 转换) 的确定性链路,
# 与 glm53_local_manifest.json 比对 sha256 后上传。q4_K 用与本机完全相同的 libggml-base.so 二进制 (纯标量无 FMA, 跨机逐位一致)。
# 流水设计 (快 + 内存有界): 预取线程按消费顺序把张量切成 ≤128MB 行对齐单元提交并行下载 (总在飞字节数有预算上限),
# 主线程按序消费: 变换 -> 增量哈希 -> 追加写盘; 内存只有在飞单元与单个变换的中间数组, 输出文件在磁盘, 上传后即删。
# 与 hf_mirror_npu_experts.py 共用同一个日志; 无状态: 远端已有且哈希一致则跳过, 换 --repo 可直接重跑
# 用法: HF_TOKEN=... python3 hf_mirror_cuda.py --repo user/repo [--files norms.f32.bin,...] [--no-upload] [--finalize]
import argparse, ctypes, hashlib, json, os, queue, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SRC_REPO = 'zai-org/GLM-5.3'
SRC_COMMIT = 'ba32f8c19c8738e2c57c71798c601d477a7bf844'  # 2026-10-14 HEAD, 本地 cuda 权重即源自该版本
SRC_BASE = f'https://huggingface.co/{SRC_REPO}/resolve/{SRC_COMMIT}/'
IDX_LAYERS = [0, 1, 2] + list(range(6, 75, 4))  # 21 个 indexer 层
Q4_K, MAX_RETRY = 12, 20
PART_BYTES = 128 << 20  # 单元上限 (行对齐切分)
BUDGET_BYTES = 512 << 20  # 在飞下载总字节预算
UNIT_POOL, SUB_CONN = 6, 6  # 并行单元数 x 每单元子连接数
ALL_FILES = ['norms.f32.bin', 'gate_bias.f32.bin', 'gate.f32.bin', 'indexer.bin', 'dense_q4k.bin', 'shared_q4k.bin', 'attn_q4k.bin', 'embed.fp16.bin', 'lm_head.fp16.bin']

ap = argparse.ArgumentParser()
ap.add_argument('--repo', help='目标 HF 仓库, --no-upload 时可省')
ap.add_argument('--files', default=','.join(ALL_FILES), help='要处理的 cuda 文件列表 (逗号分隔)')
ap.add_argument('--workdir', default='glm53_mirror_work')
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

def quantize_rows(w):  # w: f32 [rows, k] -> q4_K 字节 (逐行独立, 切块方式不影响结果)
    n, k = w.shape
    out = np.empty((n, k // 256 * 144), dtype=np.uint8)
    step = max(1, (n + 15) // 16)
    def part(r0):
        r1 = min(r0 + step, n)
        src = np.ascontiguousarray(w[r0:r1])
        nb = g.ggml_quantize_chunk(Q4_K, src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out[r0:r1].ctypes.data_as(ctypes.c_void_p), 0, r1 - r0, k, None)
        assert nb == out[r0:r1].nbytes, f'❌ 量化字节数不符 {nb}'
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(part, range(0, n, step)))
    return out.tobytes()

def bf16_to_f32(buf):
    return ((np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).tobytes()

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

def prefetch_headers(fnames):  # 并行抓全部涉及分片的头部, 串行一个个抓要几分钟
    need = set()
    for fname in fnames:
        for kind, name, dtype, shape in tensor_specs(fname):
            if kind == 'q4k':
                need.add(weight_map[name + '.weight'])
                need.add(weight_map[name + '.weight_scale_inv'])
            else: need.add(weight_map[name])
    with ThreadPoolExecutor(12) as ex0:
        list(ex0.map(shard_header, sorted(need)))

def locate(name, dtype, shape):  # 返回 (shard, 绝对起, 绝对止), 校验元数据
    shard = weight_map[name]
    hdr, base = shard_header(shard)
    info = hdr[name]
    assert info['dtype'] == dtype and info['shape'] == shape, f'❌ {name} 期望 {dtype}{shape} 实际 {info}'
    s, e = info['data_offsets']
    return shard, base + s, base + e

# ---- 张量序列定义 (与 export_cuda_bin.py 顺序逐一对应); kind: q4k(prefix)/copy/b2f/b2h ----
def tensor_specs(fname):
    if fname == 'attn_q4k.bin':
        for L in range(78):
            p = f'model.layers.{L}.self_attn.'
            for t in ('q_a_proj', 'q_b_proj', 'kv_a_proj_with_mqa', 'kv_b_proj', 'o_proj'): yield ('q4k', p + t, None, None)
    elif fname == 'shared_q4k.bin':
        for L in range(3, 78):
            for t in ('gate_proj', 'up_proj', 'down_proj'): yield ('q4k', f'model.layers.{L}.mlp.shared_experts.{t}', None, None)
    elif fname == 'dense_q4k.bin':
        for L in range(3):
            for t in ('gate_proj', 'up_proj', 'down_proj'): yield ('q4k', f'model.layers.{L}.mlp.{t}', None, None)
    elif fname == 'norms.f32.bin':
        for L in range(78):
            p = f'model.layers.{L}.'
            yield ('b2f', p + 'input_layernorm.weight', 'BF16', [6144])
            yield ('b2f', p + 'post_attention_layernorm.weight', 'BF16', [6144])
            yield ('b2f', p + 'self_attn.q_a_layernorm.weight', 'BF16', [2048])
            yield ('b2f', p + 'self_attn.kv_a_layernorm.weight', 'BF16', [512])
        yield ('b2f', 'model.norm.weight', 'BF16', [6144])
    elif fname == 'gate.f32.bin':
        for L in range(3, 78): yield ('b2f', f'model.layers.{L}.mlp.gate.weight', 'BF16', [256, 6144])
    elif fname == 'gate_bias.f32.bin':
        for L in range(3, 78): yield ('copy', f'model.layers.{L}.mlp.gate.e_score_correction_bias', 'F32', [256])
    elif fname == 'indexer.bin':
        for L in IDX_LAYERS:
            p = f'model.layers.{L}.self_attn.indexer.'
            yield ('copy', p + 'wk.weight', 'F8_E4M3', [128, 6144])
            yield ('copy', p + 'wk.weight_scale_inv', 'F32', [1, 48])
            yield ('copy', p + 'wq_b.weight', 'F8_E4M3', [4096, 2048])
            yield ('copy', p + 'wq_b.weight_scale_inv', 'F32', [32, 16])
            yield ('b2f', p + 'weights_proj.weight', 'BF16', [32, 6144])
            yield ('b2f', p + 'k_norm.weight', 'BF16', [128])
            yield ('b2f', p + 'k_norm.bias', 'BF16', [128])
    elif fname == 'embed.fp16.bin':
        yield ('b2h', 'model.embed_tokens.weight', 'BF16', [154880, 6144])
    elif fname == 'lm_head.fp16.bin':
        yield ('b2h', 'lm_head.weight', 'BF16', [154880, 6144])

# ---- 单元规划: 每张量切成 ≤PART_BYTES 的行对齐单元 (q4k 为 128 行对齐供块 scale; bf16 为整行) ----
def plan_units(fname):  # 产出消费顺序的单元列表: dict(name, shard, a, b, kind, extra, first, last)
    units = []
    for kind, name, dtype, shape in tensor_specs(fname):
        if kind == 'q4k':
            shard = weight_map[name + '.weight']
            hdr, _ = shard_header(shard)
            n, k = hdr[name + '.weight']['shape']
            sshape = [(n + 127) // 128, (k + 127) // 128]
            sh, sa, sb = locate(name + '.weight_scale_inv', 'F32', sshape)
            units.append({'name': name + '.weight_scale_inv', 'shard': sh, 'a': sa, 'b': sb, 'kind': 'q4k_scale', 'extra': (name, n, k), 'first': True, 'last': True})
            sh, wa, wb = locate(name + '.weight', 'F8_E4M3', [n, k])
            rows_per = max(128, PART_BYTES // k // 128 * 128)  # 128 行对齐
            for r0 in range(0, n, rows_per):
                r1 = min(r0 + rows_per, n)
                units.append({'name': name + '.weight', 'shard': sh, 'a': wa + r0 * k, 'b': wa + r1 * k, 'kind': 'q4k', 'extra': (name, n, k, r0, r1), 'first': r0 == 0, 'last': r1 == n})
            continue
        shard, a, b = locate(name, dtype, shape)
        rowb = (b - a) // shape[0] if len(shape) > 1 else b - a  # 行字节 (一维张量整个算一行)
        rows_per = max(1, PART_BYTES // rowb)
        nrows = shape[0] if len(shape) > 1 else 1
        for r0 in range(0, nrows, rows_per):
            r1 = min(r0 + rows_per, nrows)
            units.append({'name': name, 'shard': shard, 'a': a + r0 * rowb, 'b': a + r1 * rowb, 'kind': kind, 'extra': None, 'first': r0 == 0, 'last': r1 == nrows})
    return units

def fetch_unit(u):  # 一个单元: ≤SUB_CONN 子连接并行
    n = u['b'] - u['a']
    kth = max(1, min(SUB_CONN, n // (8 << 20)))
    parts = [None] * kth
    def dl(i):
        parts[i] = fetch_range(u['shard'], u['a'] + n * i // kth, u['a'] + n * (i + 1) // kth)
    if kth == 1: dl(0)
    else:
        with ThreadPoolExecutor(kth) as ex: list(ex.map(dl, range(kth)))
    return b''.join(parts)

class Budget:  # 在飞下载字节预算
    def __init__(self, cap):
        self.cap, self.used = cap, 0
        self.cv = threading.Condition()
    def acq(self, n):
        with self.cv:
            while self.used + n > self.cap and self.used > 0: self.cv.wait()
            self.used += n
    def rel(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()

def build_file(fname, out_path):  # 预取流水构建一个 bin, 返回 (sha256, 字节数)
    units = plan_units(fname)
    budget = Budget(BUDGET_BYTES)
    uq = queue.Queue(maxsize=UNIT_POOL * 2)
    ex = ThreadPoolExecutor(UNIT_POOL)
    def prefetch():
        for u in units:
            budget.acq(u['b'] - u['a'])
            uq.put((u, ex.submit(fetch_unit, u)))
        uq.put(None)
    threading.Thread(target=prefetch, daemon=True).start()
    out_h = hashlib.sha256()
    nbytes = 0
    fo = open(out_path, 'wb')
    scales = {}  # q4k prefix -> scale ndarray (消费到对应权重最后一个单元后删除)
    in_h, in_n = None, 0  # 当前张量输入哈希累计
    fp16_bad, fp16_maxd = 0, 0.0
    while True:
        item = uq.get()
        if item is None: break
        u, fut = item
        data = fut.result()
        if u['first']: in_h, in_n = hashlib.sha256(), 0
        in_h.update(data)
        in_n += len(data)
        if u['last']: log(f"ℹ️ 输入 {u['shard']}[{u['b']-in_n}:{u['b']}] {u['name']} sha256 {in_h.hexdigest()}")
        if u['kind'] == 'q4k_scale':
            name, n, k = u['extra']
            scales[name] = np.frombuffer(data, dtype=np.float32).reshape(-1, (k + 127) // 128)
            budget.rel(len(data))
            continue
        if u['kind'] == 'q4k':
            name, n, k, r0, r1 = u['extra']
            w = E4M3_LUT[np.frombuffer(data, dtype=np.uint8)].reshape(r1 - r0, k)
            sc = scales[name]  # 本行块对应的 scale 行: 128 行对齐切分保证整块
            w *= np.repeat(np.repeat(sc[r0 // 128:(r1 + 127) // 128], 128, 0)[:r1 - r0], 128, 1)[:, :k]
            out = quantize_rows(w)
            if u['last']: del scales[name]
        elif u['kind'] == 'b2f': out = bf16_to_f32(data)
        elif u['kind'] == 'copy': out = data
        else:  # b2h: bf16->fp16, 仅允许次正规微值舍入 (分块累计校验, 与整体一致)
            v32 = (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            v16 = v32.astype(np.float16)
            diff = np.abs(v16.astype(np.float32) - v32)
            if float(diff.max()) > 1e-7:
                log(f"❌ {u['name']} fp16 最大绝对误差 {float(diff.max()):.3e} 超限, 中止")
                os._exit(1)
            fp16_bad += int((diff > 0).sum())
            fp16_maxd = max(fp16_maxd, float(diff.max()))
            out = v16.tobytes()
            if u['last'] and fp16_bad:
                log(f"ℹ️ {u['name']}: {fp16_bad} 个次正规微值舍入, 最大绝对误差 {fp16_maxd:.2e}")
                fp16_bad, fp16_maxd = 0, 0.0
        budget.rel(len(data))
        out_h.update(out)
        fo.write(out)
        nbytes += len(out)
    fo.close()
    ex.shutdown()
    return out_h.hexdigest(), nbytes

# ---- 主流程: 构建 -> 清单比对 -> 上传线程 (与下一个文件构建重叠) -> 远端校验 -> 删除本地 ----
up_q = queue.Queue(maxsize=1)
fatal = threading.Event()
def uploader():
    while True:
        item = up_q.get()
        if item is None: return
        path, rpath, want = item
        for attempt in range(5):
            try:
                api.upload_file(path_or_fileobj=path, path_in_repo=rpath, repo_id=args.repo, commit_message=f'add {rpath}')
                got = remote_sha(rpath)
                if got != want:
                    log(f'❌ {rpath} 上传后远端 sha256 {got} != {want}, 中止')
                    fatal.set()
                    return
                log(f'✅ 上传完成 {rpath} 远端 sha256 一致')
                os.remove(path)
                break
            except Exception as e:
                log(f'⚠️ 上传 {rpath} 第{attempt+1}次失败: {e}')
                time.sleep(min(60, 5 * (attempt + 1)))
        else:
            log(f'❌ 上传 {rpath} 重试耗尽, 中止')
            fatal.set()
            return
up_t = threading.Thread(target=uploader, daemon=True)
up_t.start()
prefetch_headers(todo)
for fname in todo:
    if fatal.is_set(): break
    rpath = f'cuda/{fname}'
    want = manifest[rpath]['sha256']
    if not args.no_upload and remote_sha(rpath) == want:
        log(f'✅ {rpath} 远端已存在且 sha256 一致, 跳过')
        continue
    t0 = time.time()
    out_path = os.path.join(args.workdir, fname)
    got, nbytes = build_file(fname, out_path)
    if nbytes != manifest[rpath]['size'] or got != want:
        log(f'❌ {rpath} 复现结果 {nbytes}B sha256 {got} != 清单 {manifest[rpath]["size"]}B {want}, 中止')
        os._exit(1)
    log(f'✅ 输出 {rpath} {nbytes}B sha256 {got} 与清单一致 ({time.time()-t0:.0f}s)')
    if args.no_upload:
        os.remove(out_path)
        continue
    up_q.put((out_path, rpath, want))
up_q.put(None)
up_t.join()
if fatal.is_set(): sys.exit('❌ 存在失败, 见日志')
if args.finalize and not args.no_upload:
    for src, rp in ((f'{HERE}/hf_repo_readme.md', 'README.md'), (f'{HERE}/glm53_local_manifest.json', 'glm53_local_manifest.json')):
        api.upload_file(path_or_fileobj=src, path_in_repo=rp, repo_id=args.repo, commit_message=f'add {rp}')
        log(f'✅ 上传说明 {rp}')
log(f'===== cuda 复现结束: {len(todo)} 个文件完成')
