# 本地权重格式规范 (纯二进制, 无文件头)

2026-11-29。所有文件都是裸数据, 偏移由本文件的固定布局决定, 多维张量一律 C 行主序, 小端。生成脚本: scripts/export_cuda_bin.py / scripts/consolidate_npu_experts.py。tokenizer 用 models/glm53_pollard_gptq/tokenizer.json (官方原版)。全部文件的 HF 镜像与逐文件 sha256 清单见 README 权重章节, 由 hf_mirror/ 从源仓库流式复现生成 (无需本地权重)。

常量: q4_K 行字节 = k/256*144 (ggml 标准 BlockQ4K, 256 元/块/144B); fp8 = e4m3 1B/元 + f32 块 scale (128x128, 行主序); bf16/fp16/f32/i32 为通常含义。

## models/glm53_local/cuda/ (GPU 侧, 共 ~13.0GB)

| 文件 | 布局 (顺序拼接) | 大小 |
|---|---|---|
| attn_q4k.bin | 层 0..77, 每层: q_a[2048,3456] q_b[16384,1152] kv_a[576,3456] kv_b[28672,288] o[6144,9216] (全 q4_K 行数据) | 6904.8 MiB |
| shared_q4k.bin | 层 3..77, 每层: gate[2048,3456] up[2048,3456] down[6144,1152] | 1518.8 MiB |
| dense_q4k.bin | 层 0..2, 每层: gate[12288,3456] up[12288,3456] down[6144,6912] | 364.5 MiB |
| norms.f32.bin | 层 0..77, 每层: input_ln[6144] post_attn_ln[6144] q_a_ln[2048] kv_a_ln[512]; 最后 model.norm[6144] (f32, bf16 无损升格) | 4.4 MiB |
| gate.f32.bin | 层 3..77, 每层 router 权重 [256,6144] f32 (config 规定 router 用 f32 算) | 450.0 MiB |
| gate_bias.f32.bin | 层 3..77, 每层 e_score_correction_bias [256] f32 (原生 f32) | 0.1 MiB |
| indexer.bin | 21 个 indexer 层按序 (0,1,2,6,10,14,...,74), 每层: wk fp8[128,6144] + wk_scale f32[1,48] + wq_b fp8[4096,2048] + wq_b_scale f32[32,16] + weights_proj f32[32,6144] + k_norm f32[128] + k_norm_bias f32[128] | 199.6 MiB |
| embed.fp16.bin / lm_head.fp16.bin | [154880,6144] fp16 | 各 1815.0 MiB |

精度说明: q4_K 由官方 fp8 原值经 ggml 官方编码器一次量化 (抽检误差均值 0.0756); norm/gate/indexer 小张量 bf16→f32 无损; embed/lm_head bf16→fp16 中 ~65/21 万个 ~1e-6 量级微值落入 fp16 次正规区被舍入, 最大绝对误差 2.98e-8 (vs 权重典型量级 1e-2, 可忽略; fp16 计算下本就不可表示)。

## models/glm53_local/npu_experts/ (路由专家, 75 个文件共 ~348 GiB)

layer_03.bin .. layer_77.bin, 每文件 4,982,833,152 B (4.64 GiB), 布局:

```
gate_packed [256个专家][2048][768]  i32   # 768 = 6144(k)/8, 每 i32 存 8 个 int4 (小端, 第 i 个 nibble 在位 4i)
up_packed   [256][2048][768]        i32
down_packed [256][6144][256]        i32   # 256 = 2048(k)/8
gate_scale  [256][2048][48]         bf16  # 48 = 6144/128 (g128)
up_scale    [256][2048][48]         bf16
down_scale  [256][6144][16]         bf16
```

来源 bot-lab-21 Pollard-GPTQ (int4 对称 g128), 字节原样搬运未动。**nibble 语义已确认** (2026-11-29, 官方 compressed-tensors pack_to_int32 源码, vendor/ct_pack_helpers.py): 存储 nibble = 有符号 q + 8 (offset=1<<(num_bits-1)), 小端 nibble 序 (第 i 个元素在 int32 的位 4i, 即每字节低 nibble 在前); 反量化 w = (nibble - 8) x scale。与 310P w4a8 布局的 nib=q+8 完全一致, repack 无需改偏移只需重排位置。

## 保留的源 (不参与推理, 勿删)

- models/glm53_pollard_gptq/ — Pollard 原始分片 (sha256 已验), tokenizer/config 在此
- models/glm53_official_nonexpert/ — 官方 fp8 非专家原值 (kv_b 回退 / 重转源)
- models/glm53_cuda_part/cuda_weights.safetensors — cuda 二进制的直接上游 (含 quant_map)
