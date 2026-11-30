# GLM-5.3 混合推理 (RTX 6000D + 4x Atlas 300I Duo) 分配与量化方案

2026-11-29。基于: 官方权重逐张量统计 (/root/local_llm/glm53_research/tensors.json), 买卡前可行性调研 (qwen3.8_27b_reference/notes/bigmoe_research.md), 本机当日实测。数字由 scripts/alloc_calc.py 计算, 改方案改脚本即可重算。

## 1. 硬件现状 (2026-11-29 全部实测验证)

- 4x Atlas 300I Duo = 8x 310P3 (davinci0-7), ECC 全关, 每芯显存 47253/46765 MB, 扣除设备侧常驻 ~1.6GB 和 workspace 预留 1GB 后**每芯可用 ~43GB, NPU 池共 346.5GB**; w4a8 gemv 实测 ~185GB/s/芯
- RTX 6000D 84GB (85651MiB), 纯读 1338GB/s, PCIe 5.0 x16 (pinned d2h 57GB/s)
- **PCIe 拓扑 (实测修正了调研期假设)**: 4 卡全部挂在同一 PCIe switch 级联下, **共享一条 Gen4 x16 上行**; 单卡独跑 d2h 26.3 / h2d 28.8 GB/s, 多卡同跑合计恒 ~28.8 GB/s, 按卡层级均分、work-conserving (慢流全额保证)、加入退出即时重分配、d2h/h2d 全双工互不抢占。GPU 走独立 PCIe5 x16, 与 NPU 传输完全不互相影响
- **单进程同时使用 CUDA + ACL 已验证** (tests/cuda_npu_mix): 交替调用、双线程并发传输均正常且各自满速
- host: EPYC 9115 16C/32T, 内存带宽天花板 ~138GB/s, 设备 DMA 大流量期间 CPU 可用带宽按 ~45GB/s 设计

## 2. 模型结构 (zai-org/GLM-5.3, FP8 E4M3 原生 + 128x128 块 scale, 文件 703.7GiB)

753.33B 总 / ~40.3B 激活。78 层 = 层0-2 dense + 层3-77 MoE(75层); checkpoint 里还有一个层 78 (MTP), **不做、不加载** (连同其专家/注意力共 9.95B, 下表已剔除)。hidden 6144, `max_position_embeddings = 1048576` (原生 1M)。

| 类别 | 参数量 | 形状要点 |
|---|---|---|
| 路由专家 | 724.78B | 75层x256个x37.75M; gate/up [2048,6144], down [6144,2048]; 每 token 选 8 |
| MLA 注意力 | 12.87B (78层) | q_a [2048,6144], q_b [16384,2048], kv_a [576,6144], kv_b [28672,512], o [6144,16384]; 缓存 latent = kv_lora 512 + rope 64 = 576 维/层/token |
| 共享专家 | 2.83B | 每 MoE 层 1 个, 形状同路由专家, 每 token 必读 |
| dense MLP | 0.68B | 3 层, inter 12288 |
| DSA indexer | 0.20B | 仅 21 层有 (0,1,2,6,10,...,74), top-2048, 其余层复用相邻索引; indexer key 128 维/token/层需缓存 |
| gate + embed + lm_head | 0.12 + 0.95 + 0.95B | gate bf16 [256,6144]/层; embed/lm_head [154880,6144] bf16 |

## 3. 量化方案

总原则: NPU 侧沿用已在 Qwen3.8-27B 上端到端验证的 **W4A8** (int4 g128 对称 x int8 激活, u8xu8 mmad, 0.531 B/w 含 meta, kernel 误差 1.5e-6, A8 增量 KL 2e-3 过线); GPU 侧同一 int4 g128 格式自写 dequant kernel, 避免两套量化。

| 类别 | 格式 | 理由 |
|---|---|---|
| 路由专家 | **W4A8 g128 sym** | 96.2% 参数, 唯一能装下的选择; MoE 专家是文献公认的低敏感部分 |
| MLA (q_a/q_b/o) | W4 (GPU) | 占 MLA 大头 (q_b+o = 134M/165M 每层), decode 读数从 13GB 降到 6.9GB 是速度关键 |
| MLA (kv_a/kv_b) | 先 W4, 误差超限则回退 FP8 | kv_b 直接作用于 KV 重建, 最敏感; 回退代价 +1.4GB (从 KV 预算扣) + 0.5ms |
| 共享专家/dense | W4 (GPU) | 同专家格式 |
| indexer | FP8 原生 | 仅 0.20GB, 不值得动; 索引选择是离散输出, 保原生最稳 |
| gate / norm | bf16 / f32 原样 | 路由敏感, 绝对不动 (K3.1 调研结论同) |
| embed | bf16 | lookup 只读 1 行, 无带宽压力 |
| lm_head | **Q8_0 (ggml 标准块, 加载时从 fp16 转)** | 读数 1.90→1.01GB; 实测 int8 分组敏感度低 (g128/g32/g16 logits 误差 0.65%/0.54%/0.47%), 取 Q8_0 对齐 llama.cpp 系; CUDA 侧原则: 除专家 w4a8 (与 NPU 一致) 外都用 llama.cpp 系格式 |
| KV cache | **Q8_0 (ggml 块语义: 每 32 元素 fp16 d + int8), 612B/层/token (量化值/scale 两平面存, 行 16B 对齐)** | ⚠️ 官方 quantization_config **只量化了权重**, KV 存储精度是运行时自选项; bf16 (1152B) 在 1M 下 94GB 放不下, q8 是 1M 的前提; 与 CUDA 侧 "llama.cpp 系格式" 原则一致 (2026-11-30 用户定, 替换曾短暂使用的 fp8 e4m3) |
| indexer key cache | fp8 (128B/层/token) | indexer 打分对 key 只做 ReLU 点积, 本身就是粗筛 |
| 激活 | NPU 入口 A8 (per-token g128 int8), 芯间/host 中转 bf16 partial | qwen v4 已验证 |

量化后权重总大小 **396.9GB** (fp8 原生 753GB 的 53%)。

### 模型来源 (2026-11-29 HF 调研; 原始材料 research/ 目录已清理, 结论全部在本节, 需要时从 git 历史找回)

**首选: bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ (396GB, 240 分片)** — 唯一一个"注意力也压到 int4"且有实测的版本, 同时满足零本地重量化 + GPTQ 校准 + 单流带宽目标:
- 从 BF16 母版全 Hessian GPTQ (786K token 真实 agent/代码/长文档语料, 每个路由专家用自己接到的 token 算 Hessian); **路由专家 + 注意力 (q_a/q_b/kv_a/kv_b/o 全 78 层) + 共享专家 + dense + lm_head 全部 int4 sym g128 bf16 scale**, compressed-tensors pack-quantized (stock vLLM ≥0.28 可加载, repack 管线同 RedHat Qwen); layer0/gate/indexer/norm/embed 保 bf16
- 实测 gate: ppl 4.82 (优于注意力 int8 的 RTN 版 4.838), HumanEval+/MBPP+ 持平, 900K 大海捞针 672K clean; 他们的动机与本项目相同 (GB10 带宽受限, 注意力 int8→int4 单流 34.5→40 tok/s)
- 即方案 B (注意力 int4, ~51 tok/s, GPU ctx 566k) 零重量化白拿; 短板: 下载量仅 56、自家评测 battery, **下载后必须过我们自己的 POC 抽查 (kv_b 单独评)**
- 注意力为何业界普遍保 8bit: 发布者都是 batch 场景, 注意力仅占参数 1.7%, 压缩收益≈0 而风险集中 (dense 路径误差 78 层累积、kv_a/b 误差写进 KV 永久保留、无 MoE 稀疏稀释) — 是"没动机"而非"不可行", Pollard 的实测 (+0.05 ppl) 证明 GPTQ 下 int4 可行

**备选/对照: gpustack/GLM-5.3-W4A8 (372.3 GiB, ModelScope 镜像 skyai/GLM-5.3-W4A8)**, 若 Pollard 抽查不过线则回退 (注意力 fp8 按下表 A/C 方案处理):
- 路由专家 = **int4 sym g128** (RTN + 逐组 MSE clip 搜索, 从官方 FP8 转), compressed-tensors pack-quantized — 与 RedHatAI Qwen3.8-27B-INT4 完全同格式 (weight_packed I32 + scale, 无 zero_point), **已有 repack 管线直接套用**; 其 config 里的 fp8 动态激活是运行时行为, NPU 侧照用我们自己的 int8 qx8
- 非专家 (MLA/indexer/shared/dense) = **官方 FP8 逐字节一致** — GPU 侧自己转 int4 g128 (fp16 计算) 或原样保 FP8 (kv_b 回退零损失)
- 评测扎实: GPQA-Diamond 90.28 vs 官方 FP8 89.65 (采样噪声内), teacher-forced NLL +0.001 nats; vLLM/SGLang 可直接跑 (以后有对照)

落选记录: **PhalaCloud/GLM-5.3-W4AFP8** (唯一 AWQ 校准版, int4 g128, SWE 代码语料从 BF16 母版, GPQA 91.9 但通用 dNLL +0.28 nats 偏大、AA-LCR -3.3; SGLang w4afp8 专有 packing 需逆向; AWQ scale 折叠禁止与其它来源 norm/attention 混用) — 留作 RTN 专家精度不过线时的**整套**升级备选; Tech2wild/GLM-5.3-Int4-Int8Mix (纯 RTN 无 clip 无评测, 注意力转 int8 丢了官方 fp8 原值); cyankiwi/GLM-5.3-AWQ-INT4 (g32 非对称 MSE, 与 g128 kernel 不对齐); **unsloth/GLM-5.3-GGUF UD-Q4_K_XL** (435GiB; 2026-11-29 范围请求实扫 11 个分片 header, 见 gguf_scan_out.txt/gguf_tensors.json: **注意力/共享/dense/lm_head 全是 Q8_0 而非 q4_K**, 专家 Q4_K/Q5_K/Q6_K 混位 k-quant 32 子块对 NPU g128 kernel 不可用 — "现成 q4_K 注意力"不存在, 该仓库对本项目无可取部分); NVFP4 系 (fp4, 310P 用不了)。

### GPU (CUDA) 侧最终决策 (2026-11-29 用户定): llama.cpp 系格式 + fp16 计算, 从官方量化、不做二次量化

- 注意力 12.87B 目标 **q4_K**; 全网无现成 q4_K 注意力 (unsloth UD-Q4_K_XL 实扫是 Q8_0), 故**从官方 zai-org/GLM-5.3 的 FP8 原值直接量化** (dequant fp8 精确还原原始权重 → q4_K 首次量化, 不算二次; unsloth GGUF 弃用不下载)
- 已范围下载官方全部非专家张量 (scripts/fetch_official_nonexpert.py, 复用调研期抓的 safetensors 头部+data_offsets, 合并区间再切 32MB 块 48 线程): 1860 个张量 19.21GiB → models/glm53_official_nonexpert/nonexpert.safetensors (单文件, 标准 safetensors 可直接读)
- **✅ 转换已完成 (scripts/convert_cuda_q4k.py)**: 编码器 = vendor 的 llama.cpp 编译出 libggml-base.so + ctypes 调官方 ggml_quantize_chunk (gguf-py 只有解码无编码); 注意力 5 投影 x78 层 + 共享专家 x75 + dense x3 = **624 个张量全转 q4_K**, 抽检往返误差均值 0.0756 / 最大 0.1119; embed/lm_head/gate/norm bf16 透传, indexer fp8+scale 透传; 产物 models/glm53_cuda_part/cuda_weights.safetensors **12.54 GiB** (1236 张量, quant_map 在 __metadata__), GPU 固定权重落地 13.5GB, 每 token 读数 = 注意力 7.24 + 共享/dense 1.97 + lm_head bf16 1.9GB
- NPU 专家仍用 Pollard-GPTQ int4 g128 (正在下载, hf_download/download.py 128 线程, mtp-draft 已排除)

### (历史记录) 回退 gpustack 时的非专家三方案

| 方案 | 注意力读数 | attention 段 | GPU 固定权重 | KV 预算→GPU ctx | 短 ctx decode |
|---|---|---|---|---|---|
| A. fp8 原样 (零重量化) | 12.97GB | ~10.7ms | ~20.1GB | 17.3GB → 385k | ~41 tok/s |
| B. 全转 int4 g128 (重量化 13B) | 6.83GB | ~5.8ms | 12.0GB | 25.4GB → 566k | ~51 tok/s |
| **C. 折中: 只转 q_b+o_proj** (10.5B, 注意力的 81%, 最钝的两个; q_a/kv_a/kv_b/indexer 保 fp8 原值) | ~8.0GB | ~6.7ms | ~15.1GB | 22.3GB → ~497k | **~49 tok/s** |

重量化的实际工作量很小 (fp8 dequant → g128 RTN, 一个脚本分钟级, 不碰 724B 专家), 敏感项 kv_b 在 C 方案天然保原值。待用户定夺 A 或 C。

### GPU 侧非专家的 FP8 -> INT4 转换

从 gpustack 携带的官方原值 fp8 出发: dequant (fp8 x 128x128 块 scale -> f32) -> 按 k 维 g128 对称 RTN -> GPU 布局, 仅 ~17B 参数, GPU 上分钟级一次性成本。验收: 逐层输出误差 (第 7 节 POC); kv_b 超限则原样保 FP8。专家精度若要升级: 换 PhalaCloud 整套, 或自做 AWQ-lite (推理跑通后采激活尺度折进相邻 norm, 离线重打包, 不需要 Hessian)。

## 4. 显存分配 (池子算法: 固定项放 GPU, 专家 NPU 吃满、GPU 接剩余, KV 吃 GPU 余量)

⚠️ 2026-11-29 修正了 GiB/GB 单位混用 bug (npu-smi 的 "MB" 实为 MiB): NPU 池实为 371.9 GB (十进制) 而非 346.5, GPU 实为 89.8 GB 而非 83.6。**连锁结论: GPU 专家分担从 38.4 降到 12.9GB, 1M KV 全驻 GPU, host 层不再必需**。

### GPU (89.8GB, 十进制)

| 项 | GB |
|---|---|
| CUDA 运行时/上下文 | 3.0 |
| 固定权重 (glm53_local/cuda 实际产物) | 13.7 |
| indexer key cache @1M (每 token 全量扫描, 必须常驻 GPU) | 2.8 |
| 激活/workspace | 2.0 |
| 路由专家分担: **整专家制, 每层 9 个 x75 层 = 675 个** (最少 646, 取整到每层 9 个; 路由近均匀任选, 分配表 repack 时定死) | 13.5 |
| **KV cache 预算 (剩余全部给 KV)** | **54.8** |

kv_b 若需回退 FP8 (+1.4GB), 从 KV 余量里扣 (仍宽裕)。

### KV cache @1M: 全驻 GPU, host 层降级为后备

全量 Q8_0 KV = 1M x 78 层 x 612B = 50.0GB < 预算 ~54.8GB → **全驻 GPU, 零额外开销, ctx 零溢出上限 ~1140k** (v12 实测 1M 分配成功)。host zero-copy gather 机制 (已实测 23.5GB/s, 50µs/层) 保留为 >1M 或 workspace 膨胀时的后备, 1M 内不触发。以下两级设计仅在后备场景生效:

- GPU 段 = sink 段 (开头几 k token, DSA 常选) + 最近窗口的全部层
- **host pinned 21.7GB 接溢出** (中段较老 token)。DSA 每层只注意 top-2048 个 token, 所以 host 侧只需按索引取行。**每 token 上传量**: 每层 = 落在 host 段的选中行 x576B, 最坏 (2048 全落 host) 1.18MB/层 x78 = ~92MB/token, 按 host 份额 46% 均匀期望 ~42MB, 实际更低 (选择偏最近段/sink 段, 都在 GPU)。注意 21 组共享索引省不了这些字节 (每层 KV 数据不同), 只省打分和列表构建。反方向可忽略: 滚动淘汰仅 45KB/token d2h。(对照: 若无 DSA, host 段全量参与是 20GB 级/token, 1M 方案根本不成立)
- **取行机制首选 GPU DMA 直拉 (zero-copy), 不用 CPU 整理**: host KV 区 cudaHostAlloc/cudaHostRegister 映射后, GPU gather kernel 拿着 topk 的**设备端**索引直接从 host 内存读选中行进显存 staging — indexer→topk→gather→attention 全程 GPU stream 内部, **索引零往返、零 host 同步点、不占 CPU** (本机 CUDA 映射内存已验证, doorbell 测试 1.11µs); 576B/行连续 + 2048 行并行度足够隐藏 PCIe 读延迟。**已实测可行 (2026-11-29, tests/host_pin)**: cudaHostAlloc 22GB mapped 一次成功仅 3.2s (ulimit -l 8MB 不约束 CUDA 锁页, 走 NVIDIA 驱动通道); zero-copy 顺序读 53.7 GB/s (≈pinned 满速), **乱序 576B gather 实测 23.5 GB/s / 50µs/层**, 最坏 92MB 共 3.9ms、期望 42MB ~1.8ms, 且 50µs/层 < 每层计算 ~170µs 可流水隐藏。CPU gather 方案 (topk d2h + CPU 捡行 + h2d, ~3ms 且多同步点) 彻底降级为备胎。310P 的 HostRegister 207000 限制是 NPU 侧的, 不影响 CUDA 这条路
- host RAM 占用: KV 21.7GB pinned + staging, 124GB 内无压力; prefill 期 KV 写出走 d2h 流式, 与广播 (h2d) 全双工不互抢 (11-29 实测)

**变体评估: split-KV 注意力 TP 到 NPU (KV 按 token 段均分 4 卡+GPU, 索引分发、各设备算 partial、softmax 合并)**。架构成立, 且 MLA absorbed 形式下设备侧不需要任何权重 (每层广播 q_latent 74KB, 回传 partial o 66KB+统计量)。但单流下被否: ① 容量守恒 — 设备总显存 410.3GB 减权重 384.9 恒余 25.4GB 给 KV, 与分布无关 (NPU 放 KV ⇄ 专家挤到 GPU 1:1 置换), 1M 的 47.1GB 下 host 21.7GB 层免不了; ② 速度净亏 — 每层新增对 4 卡的广播+合并汇合点 78x2x~30µs ≈ +4.7ms, 收益只有专家挪 GPU 后 FFN −0.5ms (GPU 对 2048 行的注意力本身 ~0.3ms 不是瓶颈), 净 +4ms, 比它要替代的 host gather (最坏 +3.2ms, 可流水) 更差。**翻盘条件**: batch 场景 (hop 成本摊到 B 个 token, 注意力读数 xB) 或将来 ctx>1M/多会话 KV 超出设备池, 到时再启用。

**为什么溢出层放 host 不放 NPU**: ① 容量守恒 — NPU 池已被专家吃满 (每芯仅余 ~0.2GB), 在 NPU 放 1GB KV 就要挤 1GB 专家到 GPU, GPU 的 KV 预算同步少 1GB, 总 KV 容量一个字节不多, 纯零和置换; host RAM 是净增的闲置资源。② 取数单价 — host 侧 CPU gather 无需任何设备同步 (~60µs memcpy + 20µs h2d 走 GPU 独立 PCIe5); NPU 侧要 doorbell 敲 gather kernel (12-30µs) + d2h 走 8 芯共享的 x16 (~45µs), 更贵、更挤、更复杂。③ 注意力段在 GPU 是结构性决定 (indexer 1M 扫描 2.8GB/token 只有 GPU 单设备吃得下、GPU 独吞中段使每层汇合点 4→2、NPU 已是 FFN 瓶颈), KV 跟着注意力走。唯一后手: GPU 将来真挤时, 可把 **indexer key cache** (2.8GB, 非 KV) TP 到 8 芯扫描+局部 topk (NPU 合计 1632 GB/s > GPU 1338, 每芯仅 344MB), 代价 21 组各多一次广播+合并 ≈ +1.3ms, 不到万不得已不做。

### NPU (8 芯 x ~46.5GB 专家 = 371.9GB)

- **混合制 (2026-11-29 定)**: GPU 放整专家 (每层 9 个, 共 675 个, 零跳数 — gate 在 GPU 本地, 命中即本地算完整输出); 其余每层 247 个专家在 8 芯间 **纯 TP 行切** (单流 TP 必赢): gate/up 每芯 256 行 (2048/8 整除), down 每芯 256 列 — 整数切片, repack/kernel 干净
- chip0/chip1 可用量略有差 (46.75/46.24GB), 每层 247 个 x20.04MB/8 = 46.40GB 略超 chip1 → gate/up 行按芯微调 (如 chip0 262 行 x4 + chip1 250 行 x4 = 2048), 或改每层 10 个 GPU 专家 (750 个, 每芯 46.22 贴线); 倾向前者
- 每芯另留 ~2.8GB: 设备侧常驻 ~1.7 + 激活/doorbell 标志页/qx8 缓存 ~1.1

## 4.5 里程碑 2 设计: 专家上 NPU (2026-11-29 定稿)

**容量修正**: W4A8 包布局实际 0.547 B/w (每 16 行每 sp 2240B / 4096 权重, 非早前记的 0.531) → 每芯每层每专家 2.58MB; 实测每芯可分配 ~48.2GB (npu-smi free) → **GPU 每层驻留 12 个专家 (0..11, 共 900 个 17.5GB raw), NPU 每层 244 个, 每芯 47.22GB (余 ~1GB)**; GPU KV 预算降至 ~50.7GB 仍 ≥ 47.1 (1M 保住, 余 3.6GB)。

**切分 (硬耦合约束: 每芯 gate/up 行数 = down 的 k 切片 = 必须 256 的倍数 → 8 芯强制均分)**:
- gate+up 堆叠 [512 行, k=6144]/专家/芯 (芯 c 取行 c*256..+256), down [6144 行, k=256] (列切 c*256..+256)
- 布局: 复用 qwen repack.h pack_w8_16rows 原封不动 (Pollard nibble 本就是 q+8); 磁盘 npu_packed 格式固化为 gu 每核 64 行 NI=4 SP=24, down 每核 768 行 3 块 NI=16 SP=1 (**权重文件除改量化位数外绝对不再重写**)
- **2026-11-30 kernel 侧 gu 改 NI=16** (k_gemm_w8gu2 每核独吞一个专家, 2 块 x256 行): NI=4 的小块 And/drain/mmad 发射开销把 gemm 压到 ~107GB/s, NI=16 实测 180GB/s (贴顺序理想 182)。磁盘不动, load_blob 加载时做 ni4→ni16 纯字节置换 (gu 段 2KB/128B/256B 粒度 memcpy, down 原样), 置换藏进读盘, init 仅 +1s; 以后 kernel 布局再变也只改置换函数
- **离线 repack** (src/repack_npu.cpp, 32 线程 12s/层): npu_packed/chip{0..7}.bin, 每芯每层 244 专家 x [gu 1720320B][down 860160B]; 独立 python 解码器 300 点抽查 + W2 公式全过 (test_repack.py)

**芯上 dataflow (每层每芯)**: 收 qx8 量化的 x (k=6144, host/GPU 量化一次广播, GPU 与 NPU 喂同一份保证一致) → 8 个激活专家各一次 gu gemv (k_gemm_w8d n=512) → silu_mul + 乘路由权重 w_e 写入 h_all[e*256..] → **k_qx8(h_all, k=2048)** (解决单专家 h=256 不满足 %512 的问题) → **down 组合 gemv**: 每个 sp 恰好 = 一个专家的完整 down 切片 (k=256→SP=1), kernel 加 per-sp 指针表 (k_gemm_w8d 手术改: sp 基址查表), 一次 launch 算完 8 个专家的 partial y[6144] 之和 → 回传 host 归约。gate/up 同理可加 per-row-block 指针表合并 8 专家为一次 launch (选中专家动态)。
**GPU 侧 12 驻留专家**: 同一 qx8 输入 (设备上量化后既喂 GPU kernel 又 d2h 广播), CUDA kernel 用 int8 点积 + 每 g128 组 i32 累加 x s_x s_w, 与 NPU 数值语义一致 (dp4a, 无性能损失); 命中 GPU 专家时本层 NPU 只算其余专家。

## 4.6 实现进度与实测 (2026-11-29)

- **里程碑1** (GPU 单设备+盘流式): 端到端跑通, 1.5-2s/token, 逐层 numpy 对照 ~1e-5
- **里程碑2 v1** (专家上 8 芯 NPU, 同步调度): 100ms/token; **v2** (worker 预下发流水 + q4k kernel 优化 + NPU 链 5 kernel): **39ms/token ≈ 26 tok/s**
- **v3 (2026-11-30, NPU 链优化)**: gu NI=16 每核独吞一专家 (见 §4.5) + k_silu_qx8 融合 (silu+h 量化一个 kernel, h 不走 GM 往返, 10.1→5.6µs) → 单芯每层链 213.5→**158µs** (微基准 tests/npu_gemm_var, 合成数据与真权重一致), e2e **34ms/token ≈ 29 tok/s**, 等npu 16.7→12.8ms。否决项: 流尾 aclrtMemcpyAsync d2h / 独立流异步上传 — 310P async 拷贝走慢路径每批 +240µs; 单次上传铃嵌尾字 — 单 DMA 内写序无保证, 省 6µs 不值得冒静默撕裂风险。w8sp 44µs 已贴顺序理想 (43.7) 不动
- **v4 (2026-11-30, CUDA 侧)**: **32ms/token ≈ 31 tok/s**。① GPU↔CPU 全面改 DMA+自旋 (消灭热路径所有 cuMemcpy/stream sync): k_route_top 融合 sigmoid+bias+top8+x f32 转换直写映射 pinned+尾字 (层奇偶双缓冲), k_add 零拷贝直读 G_red, logits 走 k_copyf+k_flag; 实测教训: **route 3.1ms 里大部分其实是同步点在"顺便"消化 GPU attention 积压的执行时间, 删显式传输本身只省 ~0.5ms** (route→2.2); ② kv_b 读数减半: uv 段 q4k 原位解码 (warp-per-row, 2.1→1.1ms), q_latent 段 k=192 列访问不适合原位解码 (直接解 6.6ms、行扫描 4.1ms 都更慢), 最终加载时解码+转置成 f16 [h][512][192] 行主序 (1.9→1.5ms, 常驻 2.35→0.98GB); ③ lm_head 加载时转 **ggml Q8_0** (磁盘 fp16 不动; GPU 量化 kernel 与 quantize_row_q8_0_ref 逐字节一致, test_lmq8.py 用 gguf-py 官方解码器交叉验证; 读数 1.9→1.01GB, −0.6ms)。净释放显存 ~2.3GB 给 KV 预算
- **v5 (2026-11-30, gemv 换 qwen 系)**: **31ms/token ≈ 32 tok/s**。移植 qwen_cuda 的 decode gemv (k_gemv2_q4k/q8: 每 lane 一个 32 元素子块每轮 4 超块、uint4 大载入、无分支 scale 解包、**fp16 内积** (量化整数 half 精确, scale/min 提出子块 d1·Σqx−m1·Σx), block 64 + launch_bounds(64,18) 全驻留); lm_head Q8_0 加载后 k_repack_q8 行内重排成 272B 组 (16B 对齐 uint4 读, test_lmq8 含置换逐字节验证); q_a+kv_a 同输入合并一次 launch; q_latent 半 warp 一行。fp16 内积符合 §3 "llama.cpp 系格式 + fp16 计算" 的既定语义, test_layer 误差 4e-4→1e-3 级 (阈 5e-3)
- **带宽达成率结论 (2026-11-30, GLM_PROF=3 逐 kernel 实测, 30ms/token)**: gemv 本身已贴墙 — qa+kva ~1000, qb ~1140, o_proj (split-k 后) ~1135 GB/s (峰 1338, 达成率 75-85% 与 NPU 同级); 早前"三连 660GB/s"是把 add_norm/norm (单 block 串行 ~7µs/层) 和发射间隙算进分母的测量错误。split-k (k_gemv2_q4k_sk: 每行 4 warp 按 k 切段 smem 定序合并) 对 o_proj 有效 (4.2→3.9ms), 对 qa+kva 无效 (本就饱和, 保留无害)
- 当前分解 (短 ctx 30ms): attn ~12.5 (gemv 合计 ~9.3 已饱和 + 每层 3 个单 block norm ~7µs + core 2.0/rope 0.7 纯发射 + uv 1.1 解码 ALU 瓶颈) + route 2.2 + 等NPU 13.5 + 归约 0.6 + misc ~1.7
- **v6 (2026-11-30, CPU/GPU 分工修正 + NPU 融合实验)**: **30ms/token (33 tok/s), prefill 27ms**。① route top8 (256 元素一维操作) 从 GPU 撤回 CPU: gate gemv 直写映射 pinned + k_flag 尾字, CPU partial_sort (~3µs), 删掉 k_route_top (route 2.2→2.0, attn 相位同步点减少 → 10.9); ② k_add 取消: NPU 归约由下一层 add_norm 零拷贝折入 (launch -75 次/token); ③ x f32 由 add_norm 镜像直写 pinned (写 f16 舍入后的 f32 值, 语义不变); ④ **NPU 整层融合实验被否**: k_moe_layer (qx8+gu+silu+down 单 kernel, GM 槽位屏障 x3) 链 175µs vs 分链 158µs — 310P 预入队+FAST_LAUNCH 的 kernel 边界仅 ~5-7µs (含管线初始化), 比 GM 屏障便宜, 代码已删 (git 历史 537a0f2 之后这轮有记录)
- **v7 (2026-11-30, x 量化搬 CPU, 照搬 qwen host_norm_push 思路)**: **29ms/token (34 tok/s), 等npu 13.7→13.1ms**。qwen 的 qx8_cpu/qx8_avx512 原样照搬 (AVX512 版仅 1.1µs, cvtps_epi32 RINT = lrintf, 与片上 k_qx8 逐字节一致, test_npu_dbg 三段误差与片上版完全同值); main 在 publish 前量化 G_xmir, 上传改为 [xrep 24KB|xaux 4.6KB], NPU 链砍掉 qx8g 变 3 kernel (门铃挪到 w8gu2)。原则: 一维小计算该放 CPU 的放 CPU, 片上不跑任何 x 侧向量 kernel
- NPU 现状 ≈ 架构地板: 等npu 13.1ms = 75 x (链 ~150µs [gemm 118 已贴形状墙 + silu 6 + 边界 ~10] + upload 15 + poll/y ~14 + publish/8芯抖动 ~20); 同步 API 单价 ~6µs x4 次/层是硬成本; 达成率与 qwen 的差异本质是每层切片小 (20MB vs qwen ~155MB/芯/层), 固定单价占比天然高
- **v8 (2026-11-30, 照搬 qwen_cuda 的融合)**: k_gemv2_glu (gate+up+silu 一次 launch, 共享专家/dense 各省 2 次) + k_rope_kv (rope+kv norm 融合, 省 1 次); 每层 launch ~17→13, e2e 29-30ms
- **v9 (2026-11-30, 整 token CUDA Graph, 照搬 qwen_cuda)**: 已实现并默认开启 (GLM_GRAPH=0 关闭): 动态量 [token|pos|旗基准] 设备常驻 (每 token 一次 12B h2d), k_attn smem 固定 MAX_CTX、n_tok 设备读, 驻留专家改 k_res_gu/siluq/down 三个固定查表 kernel (映射 pinned 表 [cnt|off x8|w x8], CPU 路由后填表, 零命中早退), NPU/路由汇合点 = k_spin_ge GPU doorbell (自旋映射 pinned 旗 >= base+m); 整 token 两个 graph (有/无 logits) init 时捕获, host 配套循环只做 路由/qx8/NPU发布/归约/置旗。graph 与非 graph 输出 150 token 逐字一致。**实测性能持平 (29ms)**: GLM 的 CPU 发射 (~30µs/层) 本就藏在 GPU+NPU 串行链 (~330µs/层) 后面, 不在关键路径; core/rope 的 ~2.5ms 是小 kernel 执行+管线排空, graph 消不掉 — 早前把它归为"发射开销"是误判, 真正的解法是更深的 kernel 融合。qwen_cuda 受益大是因为它无 host 汇合点、GPU 连续执行
- 剩余路线: ① 小 kernel 执行类 (core 的 k_attn 单 launch 64 block 欠占用、q_latent/uv 形状损耗) → 融合或重切; k_attn 随 ctx 增长弱, ctx 大时照搬 qwen k_attn_dec 的 ATT_SPLIT+merge; ② 结构性: 错峰 micro-batch (B≥2, 吞吐翻倍但单流延迟不变); ③ prefill 批量化 (§6, 当前逐 token 27ms)
- **v10 (2026-11-30, DSA top-2048 + fp8 KV + 1M ctx)**: 全部实现并验证。① KV/indexer 缓存改 **fp8 e4m3** (f32 直转单次舍入, `__nv_cvt_*` 硬件指令; numpy 模拟 fp8_ref.py 与 GPU 逐字节一致), 端到端 64 步贪心与 fp16 基线逐字一致 (KL 7e-3) — §7.5 的 KV q8 POC 过线; ② **DSA**: indexer 权重加载时 fp8→f16 (indexer.bin), 每 token k 行 = LayerNorm+interleaved rope 入缓存 (与 numpy 0 误差), 打分 = fp16 内积 (q smem +1 步距消 bank 冲突 + shfl 广播 k + 4 累加器, 曾因 bank 冲突 47ms→17ms@1M), top-2048 = 3 轮 11/11/10bit 精确 radix select + 有序压缩 (tie 取小 t, 与 torch 语义一致; test_dsa.py 与 numpy 逐元素一致), 21 个 indexer 层其余复用 G_sel; ③ 注意力重写 k_attn_sel (8头/block x16 段 split, 修掉 o_latent 576 步距非合并回读) + k_attn_mrg; ④ graph 4 变体 (logits x dsa 段), pos>=2048 选 dsa 变体; GLM_CTX 运行时配 (默认 1M: fp8 KV 47.1GB + indexer 2.8GB 全驻 GPU 实测装下)。**decode 实测 (graph, glm_bench_pos)**: 4k 30.1ms / 32k 30.6 / 128k 32.2 / 256k 34.3 (29.1 tok/s) / 512k 38.7 (25.9) / 1M 46.5ms (21.5 tok/s)。1M 的 ctx 增量 ~17ms 里 score kernel 占 17ms → 下一步 mma 化可到 ~4ms (1M 预计 ~33ms)。大海捞针 2.6k/20k ctx 全过, graph/非 graph 逐字一致; test_layer 阈值放宽到 1e-2 (fp8 行舍入边界对输入 ULP 敏感, 每行 1-3 字节翻档, GLM_TEST_ROWCMP=1 可验证)
- **v11 (2026-11-30, prefill 批量化)**: glm_prefill(chunk T<=256) 实现并验证, **实测 ~143-162 tok/s** (vs 逐 token 35, 4.4x), 20k 捞针全链路过, 短 prompt 批量 prefill 后 24 步贪心与逐 token 路径逐字一致 (logits KL 1e-3)。构成: ① GPU = tensor core q4_K/f16 gemm (移植 qwen gemm_body + dq8h) 做 5 个注意力投影/shared/dense/indexer 投影 + 批量小 kernel (`*_pf`, grid.y/z=token) + k_attn_pf (每 query 单 block 组在线 softmax) + 打分/topk 16-query 子批 (grid.z); ② NPU = k_pf_moe (8 核 expert-parallel, W4 五平面反量化 fp16 + mmad fp16 fp32 累加, 移植 qwen k_gemm_w8p/k_pack_x; 每核链 = 行聚集→zZ 打包→gu→silu x 路由权→打包→down→原子散射到本核 y, k_pf_red 归并 8 核) — 数值全过 (cos 1.0, test_npu_pf.py); ③ host = CPU 路由 top8 分组 + 8 芯 pf_worker (上传 xh2 f16 + meta, 轮询, 收 y) + AVX 归约。**瓶颈 = NPU V 管线反量化 ~14ms/层/芯 (每专家 ~480µs, 与 m 基本无关)**, T=1024 可摊到 ~1.3ms/token (预计 250-300 tok/s), 需 kernel 内 m>256 分块 + 缓冲扩容; prefill 深 ctx 时打分是第二增量 (标量版 ~0.2ms/query/层@256k), mma 打分一并解决。注意: prefill FFN 用 fp16 激活 (vs decode A8), 两路径数值在量化噪声包络内 (层 0 KV 逐位一致, 深层残差漂移 ~14% RMS 但 logits KL 1e-3)
- **v12 (2026-11-30, 需求矫正: KV Q8_0 + prefill 回归 W4A8)**: v10 的 e4m3 KV 与 v11 的 prefill fp16 激活均属擅自偏离需求, 全部改正。① KV cache 改 **Q8_0** (ggml 语义: 每 32 元素块 f32 amax/127 存 fp16 d, q=roundf; 量化值/scale 两平面, 612B/层/token, 读取 w=f16(d)·q fp16 乘与 lm_head Q8_0 同语义): test_layer 1e-3 级 (优于 e4m3 的边界敏感), 端到端与 fp16 基线 top1 100% KL 2.5e-3; 1M = 50.0GB 实测仍全驻 GPU, decode 1M 48.1ms (21 tok/s, 较 e4m3 +1.6ms 为 scale 读取) / 256k 35.8ms / 短 ctx 30ms。② prefill 专家改 **W4A8** (与 decode 逐位同量化语义): GPU qx8 后 u8 池 (q+128) + per-(token,组) aux {sx, -8Σq·sx, -128sx} 下发, 片上 And 平面直喂 u8 mmad, 逐组 C(int32) 做 decode 同款修正 epilogue (m>1 批量版, 热门专家按 64 token 分片); h 片上 silu×路由权 + qx8 (CAST_RINT) 再走 down; 数值对照 1e-5~1e-3 全过 (含 m=1 gemv 模式/跨片/满载), 短 prompt 批量与逐 token 24 步贪心逐字一致 (KL 3.5e-4, 优于 fp16 激活版), 20k 捞针过, prefill ~133-160 tok/s 不变
- **v13 (2026-11-30, prefill chunk 扩到 1024 + NPU 两阶段 kernel)**: PF_T 256→**1024**, NPU FFN 重构为两阶段 (同流串行交接): `k_pf_gu` (expert-parallel, 每核处理 slot%8==core: 行聚集→zZ 打包→gu W4A8 mmad→silu×路由权→qx8→hp8+aux 写 GM 交接池 8MB, 池内各 slot 按 host 预算 hoff[244] 偏移, 64-token 分片 = [hp8 2*M1*2048][sx|tt|nc 各 512B]) + `k_pf_down` (row-parallel, 每核清零并负责 y 的 768 列条带 × 全部 244 slot, 单缓冲列不相交故逐位确定); 拆分动机 = 单 kernel 版 T=1024 时 y8 缓冲 NPU OOM (odd 芯 "free" 虚高 ~400MB 不可分配, 实际余量 ~100-230MB)。**修掉两个真 bug**: ① kernel 内 `DataCopy(hofl, ghof, 244)` 976B 非 32B 整倍数 → slot 240-243 读到 UB 残留垃圾 hoff, gu 把 chunk 写到任意偏移踩坏整个 hp 池 (弥散且非确定性错误, 只在 244 slot 全有 token 时触发; meta 的 hoff 段补到 248 个 i32 凑整修复); ② 引擎 P_meta_h malloc 漏了 hoff 段, prefill_chunk 写 hoff 堆越界 976B (改 calloc(PF_META_B))。数值: dev 对照 1e-5~1e-3 全过 (m=1/3/40/70 跨片/全量 244 slot), test_prefill 批量 vs 逐 token top1 一致 + 短 prompt 24/24 贪心一致 (KL 3.3e-3, 较 v12 的 3.5e-4 变化来自 down 行切后专家贡献按 slot 序原子加的求和顺序, 与 Q8_0 噪声同量级; chunk=256/1024 批量输出逐位一致, GLM_PF_CHUNK 环境变量可对照), 20k 捞针过。**实测 167-198 tok/s** (20k 稳态 167, vs T=256 的 ~150, +12%); PF_T=2048 实测仅 +1% (169) 且 NPU/GPU 缓冲翻倍, 不采用; 1M ctx 下全部缓冲实测装下。剩余优化储备: gu 跨专家权重 MTE2 流水、y 回传 bf16、半 chunk 错层 GPU/NPU 流水、打分 mma 化 (decode@1M 17ms 与深 ctx prefill 共用)
- **v14 (2026-11-30, prefill NPU 专家改 i8xi8 消修正项 + epilogue tile 批量化 + prefill 相位 prof)**: 动机 = GLM_PROF 实测 T=1024 每 MoE 层 79.9ms 中 NPU 占 47.6ms, 而其中 cube 仅 ~0.3ms——大头是 W4A8 修正 epilogue 逐 (token,组) 行跑在 V/标量管线 (u8 零点偏移带来的 2 个修正项 + 逐行 3 标量读 + MulAddDst)。改造 (数学与原公式恒等, 仅浮点求和顺序变化, 同 v13 类):
  ① **i8xi8 mmad** (微测 tests/npu_w4a8: (s32,i8,i8)/(s32,u8,i8) 全形状含 m=2 gemv 精确; tb=1 失败是测试朴素布局问题非硬件): x 直接 i8 原值上传 (删 +128), 权重 nibble 片上转有符号——m200 **无 vxor/vshl**, 用 `x^c=(x|c)-(x&c)` (Or/And/Sub, Sub 仅支持 i16 用位模式等价) 和 `左移4=Muls x16` (u16 wrap 字节内不串位) 组合, b^0x8888 后两平面均为 q*16 的 i8, scale 统一 s/16; C=16Σqw, **全部修正项/aux(tt,nc)/W2 读取消失**, aux 只剩 sx [T][48] (下发量 1/3, GPU 的 k_xaux_pf kernel 删除, hp 池分片尾 aux 3 段变 1 段 512B); 数值对照升到 2e-7 级 (消掉大数相消后优于修正版的 1e-5~1e-3; 带路由权重 case 2e-4 为 h 的 RINT 边界翻转, 量化固有)
  ② **epilogue tile 批量化**: acc 改 fractal 布局 [mi][ni][16t][16n] (⚠️清零必须 M1*NI*256 而非 mc*256, mc 行散布于所有 fractal 段——踩过), per (g,mi) = 整块 Cast (co 原地 i32→f32) + vgather 转置 sx (per 调用一次 [t][KS]→[KS][64], 字节偏移表 CreateVecIndex 生成) + Brcb+2 Adds 行广播 + 16 Mul + 16 MulAddDst 全满 256B rep (src1 固定 256B 复用 s/16 x4 复制); 写出时 MTE3 strided DataCopy 转回行布局 (不占 V)。⚠️ MulAddDst 拆 64B 小 rep 会劣化 4 倍 (rep 数 x4 且它是最慢指令)——第一版 tile 踩过
  ③ 顺带修 bug: pf_upload 的 aux 拷贝仍按 [T][3][48] 读/写越界 (被 meta 后写掩盖); P_meta_h 用 calloc(PF_META_B)
  ④ **prefill 相位 prof** (GLM_PROF=1/2): 每 MoE 层 gpu前段/d2h/路由/等npu/归约 + lv2 前段细分; pf_worker 分段 (上传/发射/等kernel/y回读); GLM_PF_TIME=1 走 dbg 单芯分段计时 gu/down
  **实测**: 20k prefill 167→**175 tok/s**; NPU kernel 单芯 gu 16.4+down 12.1=28.5ms (epilogue 占 13: 指令发射开销为主; 底座 15.6: 权重流 ~2.4/核+And 链+pack+事件), 生产"等npu"41.4 = 并发 kernel 32.2 + 上传 2.2 + y 回读 5.3 (f32 25MB/芯)。**瓶颈已转移**: GPU 前段 28-30ms (attention 核 25ms 非 mma) 与 NPU 41ms 串行——下一步按收益排序: 半 chunk 错层流水 (GPU attention 与 NPU FFN 重叠, token 维切半无依赖冲突, 预计 ~300 tok/s) > attention/打分 mma 化 (25→6-8ms, 兼降 1M decode 48→~33ms) > host 上传/回读流水化 (~4ms) > NPU 底座事件精简
- 运行: `source CANN set_env.sh && python -u glm_chat.py "问题"` (prefill 自动走批量; GLM_NPU=0 回退盘流式, GLM_PROF=1/2/4 相位分解, GLM_CTX 改容量)

## 5. decode 单流时间预算 (v9 doorbell 单价标定)

每层两段串行 (单流下 GPU/NPU 读数不可重叠, 时间是加法):

| 段 | 内容 | 读数 | 时间 |
|---|---|---|---|
| attention 段 (GPU) | MLA q4_K + indexer + gate | 7.27 GB | 5.8 ms |
| FFN 段 (并行取 max) | NPU 每芯 1.45GB @185GB/s = 7.9ms; GPU (专家分担 0.40 + 共享/dense/lm_head 2.82GB) = 2.6ms | — | 7.9 ms |
| 同步 | 75 层 x2 汇合点 (实测裸单价 11-22µs, 按 30µs 保守) | — | 2.5-4.5 ms |
| CPU | 归约/残差/norm/量化/topk/采样 | — | ~2.0 ms |
| **短 ctx 合计** | | | **~18-20 ms -> ~50-55 tok/s** |
| 1M ctx 另加 | indexer 全历史扫描+打分 ~2.6ms (KV 全驻 GPU, gather=0) | — | **~21-23 ms -> ~44-48 tok/s** |

注: 本节为设计期预算; DSA 落地后的实测见 §4.6 v10 (1M 实际 46.5ms, 差距主要是打分 kernel 未 mma 化)。GPU 在 FFN 段只用了 3.2/7.3ms, 有闲置 — 把更多专家挪到 GPU 收益很小 (NPU 每芯只降零点几 ms), 而 KV 预算每少 1GB ctx 上限就少 ~22k token, 所以 GPU 余量优先给 KV; attention 段若 kv_b 回退 FP8 多 ~0.5ms。

**变体评估: 注意力权重 (12.87B) TP 并行 (用户提议)**。整段头并行被 MLA 结构堵死: KV 是全 64 头共享的一份 576 维 latent, 切头不切 KV, 每设备都要完整选中行 → KV 复制 9 份 (容量爆炸) 或每层广播 2048 行 x8 芯 (735MB/token, 25ms, 死)。能切的只有不碰 KV 的两端, 各加 2 个汇合点/层 (78x2x30µs=4.7ms): o_proj 行切省 1.8ms (3.3→1.5) 净亏 2.9; q_a/q_b 头切省 0.8 净亏 3.9; 注意力整体并行上限也就省 ~3ms, 付不起最少 4.7ms 的同步费 (FFN TP 赢是因为它并行的是 12GB 读数)。**但 o_proj TP 的 break-even hop 单价 ≈ 11.5µs, 与 v9 doorbell 实测 12.2µs 几乎重合** — 若 POC (铃嵌尾字/并发扇出) 把 8 芯汇合点压到 10µs 以下, o_proj TP 转为小赚 (~1ms), hop 单价实测后重评。单流下吃掉 attention 段的既定路线是 ≥2 错峰 micro-batch (attention 藏进另一批的 FFN, 零新增汇合点)。

decode PCIe 流量 ~13MB/token (ctx 无关), 共享 x16 上行完全无压力; 真正的不确定项是**汇合点单价**: 4B gate 扇出 x8 芯 + done 轮询 x8 芯, 若多线程并发小 memcpy 被驱动串行化, 30µs 会涨 (见第 7 节 POC)。

## 6. prefill

- 广播路径实测修正: 8 芯共享一条 x16 (28.8GB/s 合计, 无组播要发 8 份), 比调研期假设的 "每 4 芯 x8" 稍好 (28.8 vs 2x16=32 同级); h2d 与 d2h 全双工, 广播和回收可重叠
- GPU 做归并卸载 (芯上回传头输出而不是 partial, 流量省 19 倍), prefill 预计 1000-3000 tok/s 区间, 细化留到骨架跑通后
- **实现与实测见 §4.6 v11 (2026-11-30)**: chunk<=256 批量已落地, 实测 ~150-160 tok/s; 距上面预估区间的差距主要在 NPU V 管线反量化 (14ms/层/芯, 与 token 数无关) 未被 256 的 chunk 摊薄, T=1024 + 打分 mma 化后预计 250-300+ tok/s

## 7. 风险与 POC 顺序

注: 本文引用的 tests/ 下 POC 微基准目录 (host_pin / npu_fanout / npu_gemm_var) 与开发期对照脚本已从仓库清理, 实测结论都已记录在本文, 需要复跑时从 git 历史找回。

1. ✅ 已验证: 单进程 CUDA+ACL 共存、并发传输互不干扰; 4 卡带宽/仲裁模式 (层级均分, work-conserving)
2. ✅ 已验证 (tests/npu_fanout): **多线程并发小 memcpy 不串行化** — 8 线程各对自己芯 4B 同步拷贝单次 5.9→7.9µs (+34%), 合计近线性; 真实周期: 扇出 8 芯 h2d 全完成 10.9µs / 收齐 d2h 11.1µs / 完整往返 21.5µs。汇合点单价从 30µs/hop 预算下修到 ~11-22µs+数据传输, 同步项 4.5ms 预算宽裕 (实际预计 2.5-3.5ms); o_proj TP break-even 恰压线, 维持骨架后再评
3. ✅ 已验证 (tests/npu_fanout/probe): **拥塞下 4B 延迟有界无病态**。基线 p50 5.7-5.8µs / p99 ~7; 3 卡 d2h 打满上行时: 空闲卡 h2d 23.9 / d2h 16.7, 负载卡自己 h2d 23.9 / **d2h 42.5** (排自己大包后面, 最差); h2d 负载 (prefill 广播方向) 更温和: 空闲卡 h2d 16.7 / d2h 9.5; 全场 p99<47µs max<70µs。规律: 小拷贝的 数据或完成确认 要过打满的那个方向就排队 (+10-37µs)。含义: decode (PCIe 几乎空闲) doorbell 维持 5.8µs; prefill 期汇合点 ~10-24µs 可接受; 设计注意避免在正做同向大传输的卡上同步轮询 (或接受 ~40µs)
4. **W4 专家误差抽查** (GPU 做, 逐层): gpustack 版已带 MSE clip + GPQA/NLL 评测, 压力不大, 但仍抽几层对我们的 repack+kernel 做端到端逐位/输出误差验证; kv_b 单独评
5. ✅ 已验证 (2026-11-30, v10 用 fp8 e4m3 过线 KL 7e-3; v12 按用户要求定为 **Q8_0**, 精度更好: 端到端贪心与 fp16 基线逐字一致, KL 均值 2.5e-3, test_layer 1e-3 级)
6. ✅ 已验证 (tests/host_pin): 22GB pinned+mapped 分配 3.2s 成功 (不受 ulimit -l 限制); GPU zero-copy 乱序 576B gather 23.5 GB/s, 每层 50µs, 最坏 3.9ms/期望 1.8ms 且可流水 — GPU 直拉定为正式方案, CPU gather 为备胎
7. decode 骨架: 2 芯 x 真实切片尺寸跑真 kernel + doorbell + 层循环 + GPU 真维度 attention 段, 验收 ≤22ms/token 折算
8. 磁盘: gpustack 下载 372.3GiB + repack 产物 ~397GB, 需 ~800GB 空闲盘 (免掉了 703.7GiB 原版)
