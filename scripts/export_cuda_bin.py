# CUDA 侧纯二进制导出: cuda_weights.safetensors -> models/glm53_local/cuda/*.bin (固定布局, 无任何头部)
# 布局见 docs/local_format.md; bf16 透传张量转 fp16 (逐值验证精确可表示, 不可表示则报错退出)
import json, struct, sys, os
import numpy as np

CUDA_PART = os.environ.get('GLM_CUDA_PART', '/root/local_llm/tmp_models/glm53_cuda_part')  # cuda 中间产物目录
LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录  # 权重根目录 (环境变量可覆盖)
SRC = f'{CUDA_PART}/cuda_weights.safetensors'
OUT = f'{LOCAL}/cuda'
IDX_LAYERS = [0, 1, 2] + list(range(6, 75, 4))  # 21 个 indexer 层
f = open(SRC, 'rb')
hn = struct.unpack('<Q', f.read(8))[0]
hdr = json.loads(f.read(hn))
base = 8 + hn

def raw(name, dtype, shape):  # 读取并校验 dtype/shape
    info = hdr[name]
    assert info['dtype'] == dtype and info['shape'] == shape, f'❌ {name} 期望 {dtype}{shape} 实际 {info["dtype"]}{info["shape"]}'
    s, e = info['data_offsets']
    f.seek(base + s)
    return f.read(e - s)

def bf16_to_fp16(name, buf):  # 仅 embed/lm_head 用: 允许次正规区舍入, 验证绝对误差上限
    v32 = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    v16 = v32.astype(np.float16)
    diff = np.abs(v16.astype(np.float32) - v32)
    bad = int((diff > 0).sum())
    if diff.max() > 1e-7:  # 次正规舍入上限 2^-25≈3e-8, 超过说明有正常范围的值损失了精度
        print(f'❌ {name} fp16 最大绝对误差 {diff.max():.3e} 超限, 中止', file=sys.stderr)
        os._exit(1)
    if bad: print(f'ℹ️ {name}: {bad} 个次正规微值舍入, 最大绝对误差 {diff.max():.2e}', file=sys.stderr)
    return v16.tobytes()

def bf16_to_f32(buf):  # 小张量 (norm/gate/indexer) 用: bf16->f32 无损
    return ((np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).tobytes()

def q4k_rows(k): return k // 256 * 144

os.makedirs(OUT, exist_ok=True)
written = {}
def out_file(fname):
    fo = open(os.path.join(OUT, fname), 'wb')
    written[fname] = fo
    return fo
# 1. attn_q4k.bin: 层 0..77, 每层 q_a/q_b/kv_a/kv_b/o 的 q4_K 行数据
fo = out_file('attn_q4k.bin')
for L in range(78):
    p = f'model.layers.{L}.self_attn.'
    fo.write(raw(p + 'q_a_proj.weight', 'U8', [2048, q4k_rows(6144)]))
    fo.write(raw(p + 'q_b_proj.weight', 'U8', [16384, q4k_rows(2048)]))
    fo.write(raw(p + 'kv_a_proj_with_mqa.weight', 'U8', [576, q4k_rows(6144)]))
    fo.write(raw(p + 'kv_b_proj.weight', 'U8', [28672, q4k_rows(512)]))
    fo.write(raw(p + 'o_proj.weight', 'U8', [6144, q4k_rows(16384)]))
# 2. shared_q4k.bin: 层 3..77 共享专家 gate/up/down
fo = out_file('shared_q4k.bin')
for L in range(3, 78):
    p = f'model.layers.{L}.mlp.shared_experts.'
    fo.write(raw(p + 'gate_proj.weight', 'U8', [2048, q4k_rows(6144)]))
    fo.write(raw(p + 'up_proj.weight', 'U8', [2048, q4k_rows(6144)]))
    fo.write(raw(p + 'down_proj.weight', 'U8', [6144, q4k_rows(2048)]))
# 3. dense_q4k.bin: 层 0..2
fo = out_file('dense_q4k.bin')
for L in range(3):
    p = f'model.layers.{L}.mlp.'
    fo.write(raw(p + 'gate_proj.weight', 'U8', [12288, q4k_rows(6144)]))
    fo.write(raw(p + 'up_proj.weight', 'U8', [12288, q4k_rows(6144)]))
    fo.write(raw(p + 'down_proj.weight', 'U8', [6144, q4k_rows(12288)]))
# 4. norms.fp16.bin: 每层 input/post_attn/q_a/kv_a 四个 norm, 最后 model.norm
fo = out_file('norms.f32.bin')
for L in range(78):
    p = f'model.layers.{L}.'
    fo.write(bf16_to_f32(raw(p + 'input_layernorm.weight', 'BF16', [6144])))
    fo.write(bf16_to_f32(raw(p + 'post_attention_layernorm.weight', 'BF16', [6144])))
    fo.write(bf16_to_f32(raw(p + 'self_attn.q_a_layernorm.weight', 'BF16', [2048])))
    fo.write(bf16_to_f32(raw(p + 'self_attn.kv_a_layernorm.weight', 'BF16', [512])))
fo.write(bf16_to_f32(raw('model.norm.weight', 'BF16', [6144])))
# 5. gate.fp16.bin + gate_bias.f32.bin: MoE 层 3..77 router
fo = out_file('gate.f32.bin')
fb = out_file('gate_bias.f32.bin')
for L in range(3, 78):
    p = f'model.layers.{L}.mlp.gate.'
    fo.write(bf16_to_f32(raw(p + 'weight', 'BF16', [256, 6144])))
    fb.write(raw(p + 'e_score_correction_bias', 'F32', [256]))
# 6. indexer.bin: 21 层, wk(fp8)+scale(f32)+wq_b(fp8)+scale(f32)+weights_proj/k_norm/k_norm.bias(fp16)
fo = out_file('indexer.bin')
for L in IDX_LAYERS:
    p = f'model.layers.{L}.self_attn.indexer.'
    fo.write(raw(p + 'wk.weight', 'F8_E4M3', [128, 6144]))
    fo.write(raw(p + 'wk.weight_scale_inv', 'F32', [1, 48]))
    fo.write(raw(p + 'wq_b.weight', 'F8_E4M3', [4096, 2048]))
    fo.write(raw(p + 'wq_b.weight_scale_inv', 'F32', [32, 16]))
    fo.write(bf16_to_f32(raw(p + 'weights_proj.weight', 'BF16', [32, 6144])))
    fo.write(bf16_to_f32(raw(p + 'k_norm.weight', 'BF16', [128])))
    fo.write(bf16_to_f32(raw(p + 'k_norm.bias', 'BF16', [128])))
# 7. embed / lm_head
out_file('embed.fp16.bin').write(bf16_to_fp16('embed', raw('model.embed_tokens.weight', 'BF16', [154880, 6144])))
out_file('lm_head.fp16.bin').write(bf16_to_fp16('lm_head', raw('lm_head.weight', 'BF16', [154880, 6144])))
for fname, fo in written.items(): fo.close()
for fname in written: print(f'✅ {fname}: {os.path.getsize(os.path.join(OUT, fname))/2**20:.1f} MiB', file=sys.stderr)
