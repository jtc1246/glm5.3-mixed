# GLM-5.3 混合推理 (RTX 6000D + 4x Atlas 300I Duo) 分配与量化方案

2026-11-29 定稿, 2026-12-02 拆分重排 (实现细节见 docs/impl.md, 版本历史/调优记录/设计期预算见 notes/opt_history.md)。基于: 官方权重逐张量统计 (调研产物, 未入库), 买卡前可行性调研 ([qwen3.8_27b_reference/notes/bigmoe_research.md](https://github.com/jtc1246/qwen3.8_27b_reference/blob/main/notes/bigmoe_research.md)), 本机实测。数字由 scripts/alloc_calc.py 计算, 改方案改脚本即可重算。

## 1. 硬件现状 (2026-11-29 全部实测验证)

- 4x Atlas 300I Duo = 8x 310P3 (davinci0-7), ECC 全关, 每芯显存 47253/46765 MB, 扣除设备侧常驻 ~1.6GB 和 workspace 预留 1GB 后**每芯可用 ~43GB, NPU 池共 346.5GB** (⚠️ 此数有 GiB/GB 单位混用, 修正后为 371.9GB 十进制, 见第 4 节); w4a8 gemv 实测 ~185GB/s/芯
- RTX 6000D 84GB (85651MiB, 即 89.8GB 十进制, 见第 4 节), 纯读 1338GB/s, PCIe 5.0 x16 (pinned d2h 57GB/s)
- **PCIe 拓扑 (实测修正了调研期假设)**: 4 卡全部挂在同一 PCIe switch 级联下, **共享一条 Gen4 x16 上行**; 单卡独跑 d2h 26.3 / h2d 28.8 GB/s, 多卡同跑合计恒 ~28.8 GB/s, 按卡层级均分、work-conserving (慢流全额保证)、加入退出即时重分配、d2h/h2d 全双工互不抢占。GPU 走独立 PCIe5 x16, 与 NPU 传输完全不互相影响
- **单进程同时使用 CUDA + ACL 已验证** (POC 代码未入库): 交替调用、双线程并发传输均正常且各自满速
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

总原则: NPU 侧沿用已在 Qwen3.8-27B 上端到端验证的 **W4A8** (int4 g128 对称 x int8 激活, i8xi8 mmad, kernel 误差 2e-7 级, A8 增量 KL 2e-3 过线); GPU 侧同一 int4 g128 格式自写 dequant kernel, 避免两套量化; GPU 其余权重走 **llama.cpp 系格式 + fp16 计算** (2026-11-29 用户定)。例外 (2026-12-11 用户定): **prefill 的专家计算改 fp16 激活** (W4 权重不变, 片上反量化 fp16 mmad; decode 仍 W4A8) — 消 310P 上 per-128 组 epilogue 的 V 速率墙, 详见 impl.md §4.3 与 notes/opt_history.md v21。

| 类别 | 格式 | 理由 |
|---|---|---|
| 路由专家 | **W4A8 g128 sym** | 96.2% 参数, 唯一能装下的选择; MoE 专家是文献公认的低敏感部分 |
| MLA (q_a/q_b/o/kv_a/kv_b) | q4_K (GPU) | 占 MLA 大头 (q_b+o = 134M/165M 每层), decode 读数从 13GB 降到 ~7GB 是速度关键 |
| 共享专家/dense | q4_K (GPU) | 同一 llama.cpp 系格式 |
| indexer | FP8 原生存储, 加载时转 f16 | 仅 0.20GB; 索引选择是离散输出, 保原生最稳 |
| gate / norm | bf16 / f32 原样 | 路由敏感, 绝对不动 (K3.1 调研结论同) |
| embed | bf16 | lookup 只读 1 行, 无带宽压力 |
| lm_head | **Q8_0 (ggml 标准块, 加载时从 fp16 转)** | 读数 1.90→1.01GB; 实测 int8 分组敏感度低 (g128/g32/g16 logits 误差 0.65%/0.54%/0.47%), 取 Q8_0 对齐 llama.cpp 系 |
| KV cache | **Q8_0 (ggml 块语义: 每 32 元素 fp16 d + int8), 612B/层/token (量化值/scale 两平面存, 行 16B 对齐)** | ⚠️ 官方 quantization_config **只量化了权重**, KV 存储精度是运行时自选项; bf16 (1152B) 在 1M 下 94GB 放不下, q8 是 1M 的前提 (2026-11-30 用户定, 替换曾短暂使用的 fp8 e4m3) |
| indexer key cache | fp8 (128B/层/token) | indexer 打分对 key 只做 ReLU 点积, 本身就是粗筛 |
| 激活 | NPU 入口 A8 (per-token g128 int8, i8 原值池), prefill 的 NPU partial y 回传 f16, decode 回传 f32 | A8 qwen v4 验证; y f16 为传输格式 (clamp ±65504), 计算仍 f32 |

量化后权重总大小 **396.9GB** (fp8 原生 753GB 的 53%)。

### 模型来源 (2026-11-29 HF 调研; 原始材料 research/ 目录已清理, 结论全部在本节, 需要时从 git 历史找回)

**已采用: bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ (396GB, 240 分片) 的路由专家** — 唯一一个"注意力也压到 int4"且有实测的版本:
- 从 BF16 母版全 Hessian GPTQ (786K token 真实 agent/代码/长文档语料, 每个路由专家用自己接到的 token 算 Hessian); 全部 int4 sym g128 bf16 scale, compressed-tensors pack-quantized (repack 管线同 RedHat Qwen)
- 实测 gate: ppl 4.82 (优于注意力 int8 的 RTN 版 4.838), HumanEval+/MBPP+ 持平, 900K 大海捞针 672K clean; 他们的动机与本项目相同 (GB10 带宽受限)
- 注意力为何业界普遍保 8bit: 发布者都是 batch 场景, 注意力仅占参数 1.7%, 压缩收益≈0 而风险集中 (dense 路径误差 78 层累积、kv_a/b 误差写进 KV 永久保留、无 MoE 稀疏稀释) — 是"没动机"而非"不可行", Pollard 的实测 (+0.05 ppl) 证明 GPTQ 下 int4 可行

**GPU 侧非专家: 从官方 zai-org/GLM-5.3 的 FP8 原值直接量化 q4_K** (dequant fp8 精确还原 → q4_K 首次量化, 不算二次量化):
- 官方非专家张量已范围下载 (scripts/fetch_official_nonexpert.py): 1860 个张量 19.21GiB → models/glm53_official_nonexpert/nonexpert.safetensors (仓库外)
- ✅ 转换完成 (scripts/convert_cuda_q4k.py): 编码器 = llama.cpp `b80ec40d` 编译出的 libggml-base.so (已入库 hf_mirror/libggml-base.so) + ctypes 调官方 ggml_quantize_chunk; 注意力 5 投影 x78 层 + 共享专家 x75 + dense x3 = 624 个张量全转 q4_K, 抽检往返误差均值 0.0756 / 最大 0.1119; embed/lm_head/gate/norm bf16 透传, indexer fp8+scale 透传; 产物 models/glm53_cuda_part/cuda_weights.safetensors (权重根目录下, 仓库外) 12.54 GiB, GPU 固定权重落地 13.5GB

**备选/对照: gpustack/GLM-5.3-W4A8 (372.3 GiB)**, 若 Pollard 专家精度不过线则回退: 路由专家 int4 sym g128 (RTN + 逐组 MSE clip), 与 RedHatAI Qwen INT4 完全同格式, repack 管线直接套用; 评测扎实 (GPQA 90.28 vs 官方 89.65, NLL +0.001 nats)。回退时非专家的三方案比较见 notes/opt_history.md。

落选记录: **PhalaCloud/GLM-5.3-W4AFP8** (唯一 AWQ 校准版, GPQA 91.9 但通用 dNLL +0.28 偏大; AWQ scale 折叠禁止与其它来源混用) — 留作专家精度不过线时的**整套**升级备选; Tech2wild (纯 RTN 无评测, 注意力 int8 丢了官方 fp8 原值); cyankiwi (g32 非对称, 与 g128 kernel 不对齐); **unsloth GGUF UD-Q4_K_XL** (435GiB, 实扫 11 个分片: 注意力/共享/dense/lm_head 全是 Q8_0 而非 q4_K, 专家混位 k-quant 32 子块对 NPU g128 kernel 不可用 — 对本项目无可取部分); NVFP4 系 (310P 用不了)。

## 4. 显存分配 (池子算法: 固定项放 GPU, 专家 NPU 吃满、GPU 接剩余, KV 吃 GPU 余量)

⚠️ 2026-11-29 修正了 GiB/GB 单位混用 bug (npu-smi 的 "MB" 实为 MiB): NPU 池实为 371.9 GB (十进制) 而非 346.5, GPU 实为 89.8 GB 而非 83.6。**连锁结论: GPU 专家分担从 38.4 降到 12.9GB, 1M KV 全驻 GPU, host 层不再必需**。

### GPU (89.8GB, 十进制)

| 项 | GB |
|---|---|
| CUDA 运行时/上下文 | 3.0 |
| 固定权重 (glm53_local/cuda 实际产物) | 13.7 |
| indexer key cache @1M (每 token 全量扫描, 必须常驻 GPU) | 2.8 |
| 激活/workspace (含 prefill 双 chunk 缓冲 ~0.6GB) | 2.6 |
| 路由专家分担: **整专家制, 每层 12 个 x75 层 = 900 个 (17.5GB raw)** | 17.5 |
| **KV cache 预算 (剩余全部给 KV)** | **~50.7** |

### KV cache @1M: 全驻 GPU, host 层降级为后备

全量 Q8_0 KV = 1M x 78 层 x 612B = 50.0GB ≤ 预算 → **全驻 GPU, 零额外开销** (实测 1M 分配成功, GLM_CTX 运行时可配)。host zero-copy gather 机制 (已实测 23.5GB/s, 50µs/层) 保留为 >1M 或 workspace 膨胀时的后备, 1M 内不触发。后备场景的两级设计:

- GPU 段 = sink 段 (开头几 k token, DSA 常选) + 最近窗口的全部层
- **host pinned 21.7GB 接溢出** (中段较老 token)。DSA 每层只注意 top-2048 个 token, host 侧只需按索引取行。**每 token 上传量**: 最坏 (2048 全落 host) 1.18MB/层 x78 = ~92MB/token, 按 host 份额 46% 均匀期望 ~42MB, 实际更低 (选择偏最近段/sink 段)。(对照: 若无 DSA, host 段全量参与是 20GB 级/token, 1M 方案根本不成立)
- **取行机制首选 GPU DMA 直拉 (zero-copy)**: host KV 区 cudaHostAlloc 映射后, GPU gather kernel 拿着 topk 的设备端索引直接读进显存 staging — 全程 GPU stream 内部, 索引零往返、零 host 同步点。已实测 (POC tests/host_pin, 已从仓库清理, git 历史可找回): 22GB pinned+mapped 3.2s 分配成功 (ulimit -l 不约束 CUDA 锁页); 乱序 576B gather 23.5 GB/s / 50µs/层 < 每层计算, 可流水隐藏; CPU gather 方案 (~3ms 且多同步点) 为备胎
- host RAM 占用: KV 21.7GB pinned + staging, 124GB 内无压力

**变体评估: split-KV 注意力 TP 到 NPU** (KV 按 token 段均分 4 卡+GPU)。架构成立 (MLA absorbed 形式设备侧不需要权重), 但单流下被否: ① 容量守恒 — 设备总显存减权重恒余 25.4GB 给 KV, 与分布无关 (NPU 放 KV ⇄ 专家挤到 GPU 1:1 置换), 纯零和; ② 速度净亏 — 每层新增 4 卡广播+合并汇合点 ≈ +4.7ms, 收益 <1ms。**翻盘条件**: batch 场景或 ctx>1M/多会话 KV 超出设备池。

**为什么溢出层放 host 不放 NPU**: ① NPU 池已被专家吃满, 放 KV 就挤专家到 GPU, 总 KV 容量零和; host RAM 是净增闲置资源。② host 取数无需设备同步, NPU 侧要 doorbell + 走 8 芯共享 x16, 更贵更挤。③ 注意力段在 GPU 是结构性决定 (indexer 1M 扫描只有 GPU 吃得下)。唯一后手: GPU 真挤时可把 indexer key cache (2.8GB, 非 KV) TP 到 8 芯扫描+局部 topk, 代价 +1.3ms, 不到万不得已不做。

### NPU (8 芯 x ~47.2GB 专家 = 377.9GB)

- **混合制 (2026-11-29 定)**: GPU 放整专家 (每层 12 个, 槽位 0..11, 共 900 个 — gate 在 GPU 本地, 命中即本地算完整输出); 其余**每层 244 个专家在 8 芯间纯 TP 切分** (单流 TP 必赢)
- **切分 (硬耦合约束: 每芯 gate/up 行数 = down 的 k 切片 = 256 的倍数 → 8 芯强制均分)**: gate+up 堆叠 [512 行, k=6144]/专家/芯 (芯 c 取行 c*256..+256), down [6144 行, k=256] (列切 c*256..+256)
- **容量**: W4A8 包布局实际 0.547 B/w (每 16 行每 sp 2240B / 4096 权重) → 每芯每层每专家 2.58MB, 每芯 47.22GB (npu-smi free ~48.2GB, 余 ~1GB); 每芯另留设备侧常驻 ~1.7GB + 激活/doorbell/prefill 缓冲 (含奇偶双份上传缓冲与 f16 回传缓冲, 合计 <0.2GB)
- **磁盘固化格式 (权重文件除改量化位数外绝对不再重写)**: 只有 npu_experts/layer_{03..77}.bin (Pollard 原始 packing 按层整合); 各芯 kernel 布局 (每芯每层 244 专家 x [gu 1720320B NI=16][down 860160B 每核 3 块 NI=16]) 在加载期由 npu.h pack_expert_chip 直接生成 (见 docs/impl.md), 无离线 packed 文件 (旧 npu_packed/chip{0..7}.bin 与离线工具 src/repack_npu.cpp 已移除, 见 git 历史)
