# GLM-5.3 显存分配与量化方案计算器: 读取 tensors.json (safetensors 头部统计), 按量化方案算出各设备预算与 decode 读数
import json, re, sys

TENSORS_JSON = sys.argv[1] if len(sys.argv) > 1 else sys.exit('用法: alloc_calc.py <tensors.json (调研期 safetensors 头部统计)>')
GB = 1e9

def classify(name):  # 返回类别名
    if name.startswith('model.layers.78.'): return 'mtp_unused'  # MTP 层不做、不加载
    if name == 'model.embed_tokens.weight': return 'embed'
    if name == 'lm_head.weight': return 'lm_head'
    if '.mlp.experts.' in name: return 'routed_experts'
    if '.mlp.shared_experts.' in name: return 'shared_experts'
    if re.match(r'model\.layers\.[012]\.mlp\.(gate|up|down)_proj', name): return 'dense_mlp'
    if '.mlp.gate.' in name: return 'gate'
    if '.indexer.' in name: return 'indexer'
    if '.self_attn.' in name: return 'mla'
    return 'other'  # norm/eh_proj 等零头

t = json.load(open(TENSORS_JSON))
params = {}  # 类别 -> 参数量 (scale_inv 是 fp8 块 scale 元数据, 不计入参数)
for name, (dtype, shape) in t.items():
    if name.endswith('weight_scale_inv'): continue
    n = 1
    for s in shape: n *= s
    params[classify(name)] = params.get(classify(name), 0) + n

# ============ 量化方案 (字节/参数) ============
# W4 = int4 g128 sym, 0.531 B/w (310P w4a8 布局含 meta, GPU 侧同格式 4bit+scale ~0.508, 统一按 0.531 保守算)
W4, W8, FP8, BF16 = 0.531, 1.008, 1.0078, 2.0  # W8/FP8 含 per-128 scale 零头
plan = {  # 类别 -> (字节/参数, 放哪)
    'routed_experts': (W4, 'NPU 为主+GPU 吃满剩余'),
    'mtp_unused': (0, '不加载'),
    'shared_experts': (W4, 'GPU'),
    'dense_mlp': (W4, 'GPU'),
    'mla': (W4, 'GPU'),  # 敏感项可回退 FP8, 见文档
    'indexer': (FP8, 'GPU'),
    'gate': (BF16, 'GPU'),
    'embed': (BF16, 'GPU'),
    'lm_head': (W8, 'GPU'),
    'other': (4.0, 'GPU'),  # norm 等按 f32
}
print('=== 参数量与量化后字节 ===')
total_b = 0
for c in sorted(params, key=lambda x: -params[x]):
    bpw, place = plan[c]
    gb = params[c] * bpw / GB
    total_b += gb
    print(f'{c:16s} {params[c]/1e9:8.3f}B 参数  x{bpw:5.3f} = {gb:8.2f} GB  -> {place}')
print(f'{"总计":18s} {sum(params.values())/1e9:8.3f}B 参数        = {total_b:8.2f} GB')

# ============ 容量预算 ============
MIB = 2**20 / 1e9  # npu-smi 的 'MB' 实为 MiB
NPU_CHIP0, NPU_CHIP1, N_CARDS = 47253 * MIB, 46765 * MIB, 4  # GB 十进制, npu-smi 实测 (关 ECC)
NPU_BASE, NPU_WORK = 1.7, 1.1  # GB 十进制 (原 1.6/1.0 GiB)  # 每芯: 设备侧常驻实测 ~1.2-1.7GB + 激活/中转 workspace
npu_pool = N_CARDS * ((NPU_CHIP0 - NPU_BASE - NPU_WORK) + (NPU_CHIP1 - NPU_BASE - NPU_WORK))
GPU_TOTAL, GPU_OVERHEAD, CTX, N_LAYERS = 85651 * MIB, 3.0, 1048576, 78
kv_tot = CTX * N_LAYERS * 576 / GB  # KV q8 (1B/维 + per-token scale 零头), 576B/层/token, 目标 1M 全量
idxk_gb = CTX * 21 * 128 / GB  # indexer k cache 128B/token x21 层, 每 token 全量扫描, 必须常驻 GPU
gpu_fixed = 13072 * MIB  # 实际产物 glm53_local/cuda 共 13072 MiB (q4_K+fp16+f32)
gpu_act = 2.0  # 激活/workspace/cuda graph
re_gb = params['routed_experts'] * W4 / GB
npu_experts = min(npu_pool, re_gb)
gpu_experts = re_gb - npu_experts
gpu_kv = GPU_TOTAL - GPU_OVERHEAD - gpu_fixed - gpu_act - idxk_gb - gpu_experts
host_kv = max(0.0, kv_tot - gpu_kv)
print('\n=== 容量预算 (目标 ctx 1M) ===')
print(f'NPU 池: {N_CARDS}卡x2芯, 每芯可用 {NPU_CHIP0-NPU_BASE-NPU_WORK:.1f}/{NPU_CHIP1-NPU_BASE-NPU_WORK:.1f} GB -> 共 {npu_pool:.1f} GB, 全放路由专家 (每芯 {npu_experts/8:.1f} GB)')
print(f'专家 {re_gb:.1f} GB: NPU 放 {npu_experts:.1f}, GPU 接 {gpu_experts:.1f}')
print(f'GPU: 总 {GPU_TOTAL:.1f} - 运行时 {GPU_OVERHEAD} - 固定权重 {gpu_fixed:.1f} - 激活 {gpu_act} - indexer缓存 {idxk_gb:.1f} - 专家 {gpu_experts:.1f} = KV 预算 {gpu_kv:.1f} GB')
print(f'KV q8 @1M 全量 {kv_tot:.1f} GB: GPU 放 {gpu_kv:.1f} ({gpu_kv*GB/(N_LAYERS*576)/1e3:.0f}k token, sink+最近窗口), host pinned 接 {host_kv:.1f}')
print(f'全 GPU 零溢出的 ctx 上限: {gpu_kv*GB/(N_LAYERS*576)/1e3:.0f}k token')

# ============ decode 每 token 读数与时间 ============
NPU_BW, GPU_BW = 0.185, 1.25  # GB/ms, w4a8 gemv 实测 / GPU 留 7% 余量
act_routed = 8 * 75 * 37.75e6 * W4 / GB  # 激活的路由专家读数 (主干 75 层 x8 个)
npu_frac = npu_experts / re_gb
# GPU 专家份额按容量定; 若想按带宽均衡, GPU 需 1338/(1338+8x185)=47%, 容量不允许
gpu_share = act_routed * (1 - npu_frac)
npu_share_per_chip = act_routed * npu_frac / 8
attn_read = (params['mla'] * W4 + params['indexer'] * FP8 + params['gate'] * BF16) / GB
gpu_misc = (params['shared_experts'] + params['dense_mlp']) * W4 / GB + params['lm_head'] * W8 / GB  # dense 3 层全读
t_attn = attn_read / GPU_BW
t_ffn = max(npu_share_per_chip / NPU_BW, (gpu_share + gpu_misc) / GPU_BW)
t_sync = 75 * 2 * 0.030  # 每层 2 个汇合点 x ~30µs (v9 doorbell 标定, 8 芯扇出待实测)
t_cpu = 2.0
t_idx_scan = idxk_gb / GPU_BW + 0.17 * CTX / 1048576 * 21 / 12  # 扫描读数 + 打分 FLOP (ctx x 8192/层, GPU ~140T 有效打 7 折)
t_gather = (21 * 0.05 + host_kv / kv_tot * N_LAYERS * 2048 * 576 / GB / 0.0235) if host_kv > 0 else 0.0  # host 层 gather (zero-copy 实测 23.5GB/s), 全驻 GPU 时为 0
total_short = t_attn + t_ffn + t_sync + t_cpu
total_1m = total_short + t_idx_scan + t_gather
print('\n=== decode 单流估算 ===')
print(f'GPU attention 段: 读 {attn_read:.2f} GB -> {t_attn:.1f} ms')
print(f'FFN 段: NPU 每芯 {npu_share_per_chip:.2f} GB -> {npu_share_per_chip/NPU_BW:.1f} ms | GPU (专家分担 {gpu_share:.2f} + 共享/lm_head {gpu_misc:.2f}) -> {(gpu_share+gpu_misc)/GPU_BW:.1f} ms (并行取 max)')
print(f'同步 {t_sync:.1f} ms + CPU/采样 {t_cpu:.1f} ms')
print(f'短 ctx 合计 ~{total_short:.1f} ms/token -> ~{1000/total_short:.0f} tok/s')
print(f'1M ctx 另加: indexer 扫描+打分 {t_idx_scan:.1f} ms + host KV gather {t_gather:.1f} ms -> ~{total_1m:.1f} ms -> ~{1000/total_1m:.0f} tok/s')
