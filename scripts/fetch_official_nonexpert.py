# 从官方 zai-org/GLM-5.3 (FP8) 范围下载全部非专家张量 (排除 mlp.experts 和 MTP 层78), 拼成单个本地 safetensors
import json, os, sys, time, queue, threading, urllib.request

HDR_DIR = sys.argv[1] if len(sys.argv) > 1 else sys.exit('用法: fetch_official_nonexpert.py <headers目录 (调研期抓的 safetensors 头部, 不在仓库)>')
OUT_BASE = os.environ.get('GLM_NONEXPERT', '/root/local_llm/tmp_models/glm53_official_nonexpert')  # 官方非专家原值目录  # 权重根目录 (环境变量可覆盖)
OUT_DIR = OUT_BASE
OUT_PATH = os.path.join(OUT_DIR, 'nonexpert.safetensors')
PROG_PATH = OUT_PATH + '.progress'
BASE = 'https://huggingface.co/zai-org/GLM-5.3/resolve/main/'
THREADS, MERGE_GAP, CHUNK, MAX_RETRY = 48, 4 << 20, 32 << 20, 20

def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

def fetch_range(url, start, end):  # 含 start 不含 end
    for attempt in range(MAX_RETRY):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end-1}'})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != end - start: raise RuntimeError(f'长度不符 {len(data)} != {end-start}')
            return data
        except Exception as e:
            log(f'⚠️ range {start}-{end} 第{attempt+1}次失败: {e}')
            time.sleep(min(30, 2 * attempt + 1))
    raise RuntimeError('重试耗尽')

# 1. 汇总 wanted 张量
shards = {}  # shard -> [(name, start, end)]
header_meta = {}  # name -> {dtype, shape}
for f in sorted(os.listdir(HDR_DIR)):
    shard = f[:-5]
    d = json.load(open(os.path.join(HDR_DIR, f)))
    for name, info in d.items():
        if name == '__metadata__': continue
        if '.mlp.experts.' in name or name.startswith('model.layers.78.'): continue
        shards.setdefault(shard, []).append((name, info['data_offsets'][0], info['data_offsets'][1]))
        header_meta[name] = {'dtype': info['dtype'], 'shape': info['shape']}
total = sum(e - s for ts in shards.values() for _, s, e in ts)
log(f'ℹ️ 非专家张量 {len(header_meta)} 个, 共 {total/2**30:.2f} GiB, 分布在 {len(shards)} 个分片')
# 2. 规划输出布局 (按分片、按偏移排序, 新偏移连续)
out_header = {'__metadata__': {'source': 'zai-org/GLM-5.3', 'subset': 'nonexpert_no_mtp'}}
pos = 0
dest = {}  # name -> 输出文件内数据区偏移
for shard in sorted(shards):
    shards[shard].sort(key=lambda x: x[1])
    for name, s, e in shards[shard]:
        out_header[name] = {'dtype': header_meta[name]['dtype'], 'shape': header_meta[name]['shape'], 'data_offsets': [pos, pos + e - s]}
        dest[name] = pos
        pos += e - s
hdr_bytes = json.dumps(out_header, separators=(',', ':')).encode()
data_base = 8 + len(hdr_bytes)
os.makedirs(OUT_DIR, exist_ok=True)
done = set()
if os.path.exists(PROG_PATH) and os.path.exists(OUT_PATH):
    done = {l.strip() for l in open(PROG_PATH) if l.strip()}
    log(f'ℹ️ 续传: 已完成 {len(done)} 个区间')
else:
    with open(OUT_PATH, 'wb') as f:  # 预分配 + 写头
        f.write(len(hdr_bytes).to_bytes(8, 'little'))
        f.write(hdr_bytes)
        f.truncate(data_base + pos)
    open(PROG_PATH, 'w').close()
out_fd = os.open(OUT_PATH, os.O_RDWR)
prog_fp = open(PROG_PATH, 'a')
# 3. 每分片: 合并相邻区间生成任务
tasks = queue.Queue()
n_bytes_todo = 0
for shard in sorted(shards):
    ts = shards[shard]
    groups = []
    for name, s, e in ts:  # 已按 s 排序
        if groups and s - groups[-1][-1][2] <= MERGE_GAP: groups[-1].append((name, s, e))
        else: groups.append([(name, s, e)])
    for g in groups:  # 组内再切 32MB 块, 提高并行度
        lo, hi = g[0][1], g[-1][2]
        for a in range(lo, hi, CHUNK):
            b = min(a + CHUNK, hi)
            key = f'{shard}:{a}:{b}'
            if key in done: continue
            parts = []  # (目标偏移, 源区间) 只取与块重叠的张量片段
            for name, s, e in g:
                os_, oe = max(s, a), min(e, b)
                if os_ < oe: parts.append((dest[name] + os_ - s, os_, oe))
            tasks.put((shard, key, a, b, parts))
            n_bytes_todo += b - a
log(f'ℹ️ 待下载 {tasks.qsize()} 个合并区间, {n_bytes_todo/2**30:.2f} GiB, 线程 {THREADS}')
lock = threading.Lock()
state = {'bytes': 0, 'hdrlen': {}, 'fail': 0}
def get_hdrlen(shard):  # 分片数据区起点 = 8 + header_len
    with lock:
        if shard in state['hdrlen']: return state['hdrlen'][shard]
    n = int.from_bytes(fetch_range(BASE + shard, 0, 8), 'little')
    with lock: state['hdrlen'][shard] = n
    return n
def worker():
    while True:
        try: shard, key, a, b, parts = tasks.get_nowait()
        except queue.Empty: return
        try:
            base = 8 + get_hdrlen(shard)
            buf = fetch_range(BASE + shard, base + a, base + b)
            for doff, os_, oe in parts: os.pwrite(out_fd, buf[os_ - a:oe - a], data_base + doff)
            with lock:
                state['bytes'] += b - a
                prog_fp.write(key + '\n'); prog_fp.flush()
        except Exception as ex:
            with lock: state['fail'] += 1
            log(f'❌ {key} 失败: {ex}')
        tasks.task_done()
def reporter():
    last, lt = 0, time.time()
    while True:
        time.sleep(10)
        with lock: cur = state['bytes']
        now = time.time()
        log(f'ℹ️ 进度 {cur/2**30:.2f}/{n_bytes_todo/2**30:.2f} GiB, 速度 {(cur-last)/(now-lt)/2**20:.1f} MB/s')
        last, lt = cur, now
threading.Thread(target=reporter, daemon=True).start()
ths = [threading.Thread(target=worker) for _ in range(THREADS)]
for t in ths: t.start()
for t in ths: t.join()
print(('❌ 有 %d 个区间失败, 重跑可续传' % state['fail']) if state['fail'] else '✅ 全部完成', file=sys.stderr, flush=True)
os._exit(1 if state['fail'] else 0)
