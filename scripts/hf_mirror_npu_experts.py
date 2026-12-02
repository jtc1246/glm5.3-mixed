#!/usr/bin/env python3
# 小盘机器 (vast.ai) 上的流式镜像: 从 Pollard 仓库 (固定 commit) 范围下载拼装 npu_experts/layer_XX.bin
# -> 与 glm53_local_manifest.json 比对 sha256 -> 上传目标 HF 仓库 -> 校验远端 LFS sha256 -> 删除本地文件
# 全部关键步骤与输入/输出哈希追加写入单一日志; 幂等: 远端已存在且哈希一致则跳过; 输出是输入的确定性函数, 二次运行逐字节相同
# 用法: python3 hf_mirror_npu_experts.py --repo user/repo [--layers 3-77] [--no-upload] [--private]
#   上传需要环境变量 HF_TOKEN (写权限) 和 pip 包 huggingface_hub; --no-upload 模式只用标准库 (拼装+校验测试)
import argparse, hashlib, json, os, sys, threading, time, queue, urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC_REPO = 'bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ'
SRC_COMMIT = '293ac4ef12822ec510c2bf8eadf8a875fa5d9c52'  # 2026-09-08 HEAD, 本地权重即来自该版本
SRC_BASE = f'https://huggingface.co/{SRC_REPO}/resolve/{SRC_COMMIT}/'
SHAPES = {'gate': ([2048, 768], [2048, 48]), 'up': ([2048, 768], [2048, 48]), 'down': ([6144, 256], [6144, 16])}
LAYER_BYTES = 3 * 256 * (2048 * 768 * 4) + 3 * 256 * (2048 * 48 * 2)
MAX_RETRY = 20

ap = argparse.ArgumentParser()
ap.add_argument('--repo', help='目标 HF 仓库 (user/name), --no-upload 时可省')
ap.add_argument('--layers', default='3-77', help='如 3 / 3-5 / 3,10,77 (模型层号, 对应 layer_XX.bin)')
ap.add_argument('--workdir', default='glm53_mirror_work')
ap.add_argument('--threads', type=int, default=24)
ap.add_argument('--no-upload', action='store_true', help='只拼装+校验, 不上传 (测试用, 不需要 token/huggingface_hub)')
ap.add_argument('--private', action='store_true', help='创建私有仓库')
args = ap.parse_args()
if not args.no_upload and not args.repo: sys.exit('❌ 需要 --repo (或用 --no-upload)')
layers = []
for part in args.layers.split(','):
    a, _, b = part.partition('-')
    layers += list(range(int(a), int(b) + 1)) if b else [int(a)]
assert all(3 <= L <= 77 for L in layers), '❌ 层号范围 3-77'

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

def fetch_range(path, start, end):  # 含 start 不含 end
    for attempt in range(MAX_RETRY):
        try:
            hdrs = {'Range': f'bytes={start}-{end-1}'}
            if os.environ.get('HF_TOKEN'): hdrs['Authorization'] = f"Bearer {os.environ['HF_TOKEN']}" # 认证请求限速更宽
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

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while d := f.read(32 << 20): h.update(d)
    return h.hexdigest()

log(f'===== 运行开始: 源 {SRC_REPO}@{SRC_COMMIT}, 目标 {args.repo}, 层 {args.layers}, no_upload={args.no_upload}')
log(f'ℹ️ 清单 glm53_local_manifest.json sha256 {sha256_file(f"{HERE}/glm53_local_manifest.json")}')

# ---- 上传线程 (与下一层的下载拼装重叠; 磁盘上最多 2 个层文件) ----
api = None
if not args.no_upload:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    log(f'ℹ️ 目标仓库就绪: {args.repo} (private={args.private})')
up_q = queue.Queue(maxsize=1)
fatal = threading.Event()
def remote_sha(rpath):  # 远端 LFS sha256, 不存在返回 None
    info = api.get_paths_info(args.repo, [rpath])
    if not info or info[0].lfs is None: return None
    return info[0].lfs.sha256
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
                    log(f'❌ {rpath} 上传后远端 sha256 {got} != 期望 {want}, 中止')
                    fatal.set()
                    return
                log(f'✅ 上传完成 {rpath} 远端 sha256 一致 {want}')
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

# ---- 输入元数据: index.json + 各分片 safetensors 头部 (全部记录哈希) ----
req = urllib.request.Request(SRC_BASE + 'model.safetensors.index.json')
with urllib.request.urlopen(req, timeout=120) as r: idx_raw = r.read()
log(f'ℹ️ 输入 model.safetensors.index.json {len(idx_raw)}B sha256 {hashlib.sha256(idx_raw).hexdigest()}')
weight_map = json.loads(idx_raw)['weight_map']
hdr_cache = {}  # shard -> (header dict, data_base)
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

DTYPES = {0: 'I32', 1: 'BF16'}
for L in layers:
    if fatal.is_set(): break
    rpath = f'npu_experts/layer_{L:02d}.bin'
    want = manifest[rpath]['sha256']
    assert manifest[rpath]['size'] == LAYER_BYTES
    if not args.no_upload and remote_sha(rpath) == want:
        log(f'✅ {rpath} 远端已存在且 sha256 一致, 跳过')
        continue
    t0 = time.time()
    tasks = []  # (序号, name, shard, abs_s, abs_e, dest_off) 按输出顺序
    off = 0
    for part, di in (('weight_packed', 0), ('weight_scale', 1)):
        for proj in ('gate', 'up', 'down'):
            for e in range(256):
                name = f'model.layers.{L}.mlp.experts.{e}.{proj}_proj.{part}'
                shard = weight_map[name]
                hdr, base = shard_header(shard)
                info = hdr[name]
                assert info['dtype'] == DTYPES[di] and info['shape'] == SHAPES[proj][di], f'❌ {name} 元数据不符: {info}'
                s, en = info['data_offsets']
                tasks.append((len(tasks), name, shard, base + s, base + en, off))
                off += en - s
    assert off == LAYER_BYTES, f'❌ 层 {L} 总大小 {off} != {LAYER_BYTES}'
    tmp = os.path.join(args.workdir, f'layer_{L:02d}.bin.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.ftruncate(fd, LAYER_BYTES)
    in_hashes = [None] * len(tasks)
    jobs = []  # 按分片合并相邻区间 (降请求数防 429): (shard, 区间起, 区间止, [子任务])
    for t in sorted(tasks, key=lambda t: (t[2], t[3])):
        i, name, shard, a, b, dest = t
        if jobs and jobs[-1][0] == shard and a - jobs[-1][2] <= (8 << 20) and b - jobs[-1][1] <= (64 << 20):
            jobs[-1][2] = b
            jobs[-1][3].append(t)
        else: jobs.append([shard, a, b, [t]])
    def dl(job):
        shard, a, b, subs = job
        data = fetch_range(shard, a, b)
        for i, name, _, s, e, dest in subs:  # 只写/只哈希实际用到的张量字节, 合并进来的缝隙丢弃
            os.pwrite(fd, data[s - a:e - a], dest)
            in_hashes[i] = f'ℹ️ 输入 {shard}[{s}:{e}] {name} sha256 {hashlib.sha256(data[s - a:e - a]).hexdigest()}'
    with ThreadPoolExecutor(args.threads) as ex:
        list(ex.map(dl, jobs))
    os.close(fd)
    for line in in_hashes: # 固定顺序批量写日志 (多线程期间不写, 保证日志顺序确定)
        with log_lock: log_f.write(line + '\n')
    log_f.flush()
    got = sha256_file(tmp)
    if got != want:
        log(f'❌ {rpath} 拼装结果 sha256 {got} != 清单 {want}, 中止')
        os._exit(1)
    final = os.path.join(args.workdir, f'layer_{L:02d}.bin')
    os.replace(tmp, final)
    log(f'✅ 输出 {rpath} {LAYER_BYTES}B sha256 {got} 与清单一致 ({time.time()-t0:.0f}s, {LAYER_BYTES/1e6/(time.time()-t0):.0f}MB/s)')
    if args.no_upload:
        os.remove(final)  # 测试模式不留盘
        continue
    up_q.put((final, rpath, want))
up_q.put(None)
up_t.join()
if fatal.is_set(): sys.exit('❌ 存在失败, 见日志')
log(f'===== 运行结束: {len(layers)} 层全部完成')
