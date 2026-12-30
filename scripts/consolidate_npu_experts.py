# NPU 专家纯二进制整合: Pollard 分片 -> models/glm53_local/npu_experts/layer_XX.bin
# 每层布局: gate_packed[256个][2048,768]i32 | up_packed 同 | down_packed[256个][6144,256]i32
#         | gate_scale[256个][2048,48]bf16 | up_scale 同 | down_scale[256个][6144,16]bf16
import json, struct, sys, os, time

SRC_DIR = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # pollard 原始分片目录
LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录  # 权重根目录 (环境变量可覆盖)
SRC = SRC_DIR
OUT = f'{LOCAL}/npu_experts'
SHAPES = {'gate': ([2048, 768], [2048, 48]), 'up': ([2048, 768], [2048, 48]), 'down': ([6144, 256], [6144, 16])}
LAYER_BYTES = 3 * 256 * (2048 * 768 * 4) + 3 * 256 * (2048 * 48 * 2)

def log(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', file=sys.stderr, flush=True)

idx = json.load(open(os.path.join(SRC, 'model.safetensors.index.json')))['weight_map']
shard_cache = {}  # shard -> (fd, header, data_base)
def shard_info(shard):
    if shard not in shard_cache:
        f = open(os.path.join(SRC, shard), 'rb')
        n = struct.unpack('<Q', f.read(8))[0]
        shard_cache[shard] = (f, json.loads(f.read(n)), 8 + n)
        if len(shard_cache) > 64:  # 控制 fd 数量, 关最早的
            old = next(iter(shard_cache))
            if old != shard: shard_cache.pop(old)[0].close()
    return shard_cache[shard]

def read_tensor(name, dtype, shape):
    f, hdr, base = shard_info(idx[name])
    info = hdr[name]
    assert info['dtype'] == dtype and info['shape'] == shape, f'❌ {name} 期望 {dtype}{shape} 实际 {info["dtype"]}{info["shape"]}'
    s, e = info['data_offsets']
    f.seek(base + s)
    return f.read(e - s)

os.makedirs(OUT, exist_ok=True)
for L in range(3, 78):
    out_path = os.path.join(OUT, f'layer_{L:02d}.bin')
    if os.path.exists(out_path) and os.path.getsize(out_path) == LAYER_BYTES:
        log(f'✅ layer_{L:02d}.bin 已存在, 跳过')
        continue
    t0 = time.time()
    fo = open(out_path + '.tmp', 'wb')
    for part, di in (('weight_packed', 0), ('weight_scale', 1)):
        for proj in ('gate', 'up', 'down'):
            dtype = 'I32' if di == 0 else 'BF16'
            shape = SHAPES[proj][di]
            for e in range(256):
                fo.write(read_tensor(f'model.layers.{L}.mlp.experts.{e}.{proj}_proj.{part}', dtype, shape))
    fo.close()
    assert os.path.getsize(out_path + '.tmp') == LAYER_BYTES, f'❌ layer {L} 大小不符'
    os.replace(out_path + '.tmp', out_path)
    log(f'✅ layer_{L:02d}.bin {LAYER_BYTES/2**30:.2f} GiB ({time.time()-t0:.0f}s)')
log('✅ 全部 75 层完成')
