# 范围请求抓 unsloth GGUF 各分片 header, 解析张量名/类型/形状, 统计非专家部分的实际位宽
import struct, sys, urllib.request, json

BASE = 'https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-UD-Q4_K_XL-%05d-of-00011.gguf'
GGML_TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 29: 'IQ1_M', 30: 'BF16'}
BPW = {'F32': 32, 'F16': 16, 'BF16': 16, 'Q8_0': 8.5, 'Q6_K': 6.5625, 'Q5_K': 5.5, 'Q4_K': 4.5, 'Q4_1': 5, 'Q4_0': 4.5, 'Q3_K': 3.4375, 'Q2_K': 2.625, 'IQ4_XS': 4.25, 'IQ4_NL': 4.5}

def fetch(url, n):  # 抓前 n 字节
    req = urllib.request.Request(url, headers={'Range': f'bytes=0-{n-1}'})
    return urllib.request.urlopen(req, timeout=60).read()

def read_str(buf, off):
    n = struct.unpack_from('<Q', buf, off)[0]
    return buf[off+8:off+8+n].decode(), off + 8 + n

def skip_val(buf, off, t):  # 跳过 metadata value
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8: return read_str(buf, off)[1]
    if t == 9:
        et = struct.unpack_from('<I', buf, off)[0]
        n = struct.unpack_from('<Q', buf, off+4)[0]
        off += 12
        for i in range(n): off = skip_val(buf, off, et)
        return off
    return off + sizes[t]

def parse_shard(i):
    buf = fetch(BASE % i, 16 << 20)
    assert buf[:4] == b'GGUF', f'❌ 分片 {i} 不是 GGUF'
    n_tensors, n_kv = struct.unpack_from('<QQ', buf, 8)
    off = 24
    for _ in range(n_kv):
        k, off = read_str(buf, off)
        vt = struct.unpack_from('<I', buf, off)[0]
        off = skip_val(buf, off + 4, vt)
    out = []
    for _ in range(n_tensors):
        name, off = read_str(buf, off)
        nd = struct.unpack_from('<I', buf, off)[0]
        dims = struct.unpack_from(f'<{nd}Q', buf, off+4)
        t = struct.unpack_from('<I', buf, off + 4 + 8*nd)[0]
        off += 4 + 8*nd + 4 + 8
        out.append((name, GGML_TYPES.get(t, f'T{t}'), list(dims)))
    return out

all_t = []
for i in range(1, 12):
    ts = parse_shard(i)
    all_t += ts
    print(f'ℹ️ 分片 {i}: {len(ts)} 张量', file=sys.stderr)
stats = {}  # (类别, 类型) -> (个数, 参数量)
for name, ty, dims in all_t:
    n = 1
    for d in dims: n *= d
    if '_exps.' in name or 'exps' in name: cat = 'experts'
    elif 'attn' in name: cat = 'attention'
    elif 'shexp' in name: cat = 'shared'
    elif 'ffn' in name: cat = 'dense/ffn'
    elif 'output' in name or 'token_embd' in name: cat = 'embed/head'
    else: cat = 'other'
    k = (cat, ty)
    c, p = stats.get(k, (0, 0))
    stats[k] = (c + 1, p + n)
print('类别            类型      个数   参数量B    GB(按bpw)')
for (cat, ty), (c, p) in sorted(stats.items()):
    gb = p * BPW.get(ty, 0) / 8 / 1e9
    print(f'{cat:15s} {ty:8s} {c:5d} {p/1e9:9.3f} {gb:8.2f}')
json.dump([(n, t, d) for n, t, d in all_t], open('gguf_tensors.json', 'w'))
print('✅ 完整张量表已存 gguf_tensors.json')
