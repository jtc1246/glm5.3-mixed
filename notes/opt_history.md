# 实现与调优历史 (版本记录 / 性能演进 / 否决方案)

2026-12-02 整理。当前实现见 docs/impl.md; 本文是时间线记录, 含被替换的旧实现、被证伪的方向和设计期预算, 供回溯用。全部发生在 2026-11-29 ~ 12-01 的四天内。

## 1. 性能演进总表

### decode (ms/token)

| 版本 | 短 ctx | 256k | 1M | 关键变化 |
|---|---|---|---|---|
| v1 里程碑1 | 1500-2000 | — | — | GPU 单设备 + 专家盘上流式 |
| v2 | 39 | — | — | 专家上 8 芯 + worker 预下发流水 |
| v3-v5 | 31 | — | — | NPU 链/CUDA gemv 优化 |
| v6-v9 | 29-30 | — | — | CPU/GPU 分工修正 + CUDA Graph |
| v10 (fp8 KV) | 30.1 | 34.3 | 46.5 | DSA top-2048 + 1M |
| v12 (Q8_0 KV) | 30.0 | 35.8 | 48.1 | 需求矫正 (KV 格式) |
| **v17 (打分 mma)** | 30.6 | 32.0 | **34.1** | 1k→1M 曲线拉平 (+4ms) |

### prefill (tok/s, 20k 整段)

| 版本 | tok/s | 关键变化 |
|---|---|---|
| 逐 token | ~35 | — |
| v11 (chunk 256) | 150 | 批量化首版 (fp16 激活) |
| v12 (W4A8 回归) | 133-160 | 需求矫正 |
| v13 (chunk 1024 两阶段) | 167 | k_pf_gu/k_pf_down 拆分 |
| v14 (i8xi8 无修正) | 175 | 消 u8 零点修正项 |
| v15 (NPU epilogue 批量化) | 197 | t4-major + pack 批量 |
| v16 (q_latent/uv 批量 mma) | 236 | 标量 gemv → tensor core |
| v17 (indexer 打分 mma) | 243 | 兼拉平 decode 深 ctx |
| v18 (跨 chunk 流水) | 383 | GPU front 藏进 NPU 窗口 |
| v19 (y f16 回传 + 上传重叠) | 435 | NPU 批 33→~25ms |
| **v20 (attn FA2 mma)** | **504** | attn 核 12.3→5.9ms |
| (12-07 NPU kernel 第一轮) | 548 | epilogue 批量化/写出行连续 |
| **v21 (prefill 全 fp16)** | **596** | 消 per-128 组 epilogue V 墙 |

深 ctx prefill (一对 2048, bench_pf_ctx): v17 串行单 chunk 浅 ~290 / 1M 169 → v18 流水 370 / 236 → v20 478 / 280 → v21 496 / 291 tok/s。

## 2. 版本时间线

- **v1 里程碑1** (11-29): GPU 单设备 + 专家盘上流式, 正确性优先, 逐层 numpy 对照 ~1e-5
- **v2** (11-29): 专家上 8 芯 NPU (W4A8 TP), worker 预下发流水 + q4k kernel 优化, 100→39ms
- **v3** (11-30): gu kernel NI=4→16 (每核独吞一专家, 107→180GB/s, 磁盘不动、加载期 ni4→ni16 字节置换) + k_silu_qx8 融合; 单芯链 213→158µs
- **v4** (11-30): GPU↔CPU 全面 DMA+自旋 (消灭热路径 cuMemcpy/sync); kv_b 读数减半 (uv 原位解码 + q_latent 加载期转置 f16); lm_head 转 Q8_0。教训: route 3.1ms 里大部分是同步点在"顺便"消化 GPU 积压, 删传输本身只省 0.5ms
- **v5** (11-30): decode gemv 换 qwen 系 (fp16 内积, uint4 大载入, split-k o_proj); 带宽达成率结论: gemv 已贴墙 (qa+kva ~1000, qb ~1140 GB/s, 峰 1338), 早前 "660GB/s" 是把单 block norm 和发射间隙算进分母的测量错误
- **v6** (11-30): route top8 从 GPU 撤回 CPU (256 元素一维操作, GPU 核删除); k_add 取消 (归约折入下一层 add_norm 零拷贝)。原则: 一维小计算放 CPU
- **v7** (11-30): x 量化搬 CPU (qx8_avx512, 1.1µs, 与片上逐字节一致), NPU 链砍到 3 kernel
- **v8** (11-30): k_gemv2_glu / k_rope_kv 融合, 每层 launch 17→13
- **v9** (11-30): 整 token CUDA Graph (4 变体) + GPU doorbell (k_spin_ge)。实测与非 graph 持平 (29ms): GLM 的 CPU 发射本就藏在 GPU+NPU 串行链后面, 不在关键路径 (qwen_cuda 受益大是因为无 host 汇合点); graph 保留 (结构更干净)
- **v10** (11-30): DSA top-2048 + 1M ctx + KV fp8 e4m3; indexer 打分核曾因 smem bank 冲突 47ms→17ms@1M; radix select 3 轮精确版; graph 4 变体
- **v11** (11-30): prefill 批量化 (chunk≤256): GPU tensor core gemm (移植 qwen gemm_body) + 批量小 kernel + NPU k_pf_moe (fp16 激活) + 16-query 子批 topk; 150 tok/s
- **v12** (11-30): **需求矫正** — v10 的 e4m3 KV 与 v11 的 prefill fp16 激活均属擅自偏离, 全部改正: KV → Q8_0 (ggml 块语义), prefill 专家 → W4A8 (u8 池 + 修正项 epilogue, 与 decode 量化语义逐位一致)
- **v13** (11-30): chunk 1024 + NPU 两阶段 (k_pf_gu expert-parallel + k_pf_down row-parallel, 8MB hp 交接池); 拆分动机 = 单 kernel y8 缓冲 OOM (odd 芯 free 虚高, 实际余量 100-230MB)。修掉 hoff DataCopy 976B 非 32B 整倍数读垃圾 (弥散非确定性错误, 补到 248 个 i32) 和 P_meta_h 漏分配段两个真 bug; PF_T=2048 实测仅 +1%, 否决
- **v14** (11-30): prefill 专家 i8xi8 mmad 消全部零点修正项 (x 直传 i8, 权重 nibble 片上转符号; m200 无 vxor/vshl 用 Or/And/Sub + Muls x16 组合); epilogue tile 化; 数值升到 2e-7 级; GLM_PROF prefill 相位
- **v15** (12-01): NPU epilogue/pack 指令批量化: t4-major Mul 形状 (**MulAddDst 的 src1RepStride 非零 = aicore exception**, 拆成 Mul+Mul+大 rep Add, 多一次 f32 舍入 ULP 级), sxb 广播每 g 一次, /16 并入 sx (2 的幂逐位不变), pack16u8 rep 跨 16 行; 单芯 kernel 30.8→23.1ms
- **v16** (12-01): q_latent/uv 从标量 gemv (~2.5 TFLOPS) 换批量 per-head tensor core gemm (5.43→0.20 / 6.37→0.15ms); gemm_body 加 y 行距 + half 输出; k_attn_pf 输出 half [h][T][512]
- **v17** (12-01): indexer 打分 mma (fp8→f16 smem + m16n8k16 f32 累加 + relu·w 归约): decode@1M 48→34ms, prefill indexer+topk 3.0→1.2ms/层; 新核与 numpy f32 参考 3e-7 (旧 f16 hfma2 累加核 ~1e-2); 单元测试 test_idx_mma.py + glm_idx_dbg 导出
- **v18** (12-01): **跨 chunk 错层流水** (用户方案, 替代原切半设想): NPU 保持整 chunk 批, 两 chunk 错一层交错, front 藏进 NPU 窗口; 流水 vs 串行逐位一致; 243→383
- **v19** (12-01): y 回传 f16 (回读 25→12.5MB, 原子加必须 f32 故末尾转换 pass) + 上传/排队与在飞 kernel 重叠 (per-gen 参数槽 + 设备缓冲奇偶双份); 383→435
- **v20** (12-01): prefill attn 核 FA2 风格 mma (k_attn_pf_mma): K 反量化一次供 QK/PV (旧核重复 16 次), S 按 k 维 4 warp 分摊, P f16 过 smem; 12.3→5.9ms; 435→504
- **v22** (12-11): **decode silu 融合 + BAR MMIO 敲铃**。① k_silu_qx8 融进 k_gemm_w8gu2 尾部 (每核独吞一专家、量化组不跨核 → 无跨核屏障, 指令序照抄原 kernel, 整链 y/yall/hall 与基线逐位一致), 链 2 kernel: 单芯 155.5/150.2 → 146.7/138.6µs; ② src/bar.h (自 qwen bar.h 改多卡): 4 窗口全映射, **标志页 = 权重 blob 内的 BAR 可见页** — blob 多分配一个专家槽, k_tagfill 片上打标签 (~0.5s, 零额外分配不碰内存池), 由粗到细扫窗口 (~0s) 找到可见页后把所在专家槽空出当 "洞", 专家寻址按洞号重映射 (decode 走 host tbl 天然支持, pf kernel 加 hole 参数, load_all h2d 跨洞拆段); 敲铃 = MMIO 直写 0.14µs (替代 4B memcpy ~6µs); ③ worker 敲铃后先纯时钟自旋 ~100µs 再轮询 (链时长可预测, 省下的轮询 d2h 不挤同卡传输)。e2e: decode 浅 ctx −0.3~0.5ms (1k 30.6→30.1, 20k needle 31.9→31.5), 深 ctx 持平; prefill 不变; 全部逐位验证过 (decode vs 基线 / 流水 vs 串行 / test_pf_f16)
- **v21** (12-11, 用户决定 prefill 破例退出 W4A8): **prefill 专家计算全 fp16** (NPU + CUDA 驻留, decode 仍 W4A8 不动)。动机 = V 速率墙的主项 (per-128 组 epilogue, KS×M×N×4 遍 V) 只在 "i8 激活 × 分组 scale × 大 M" 组合下存在, fp16 把 scale 折进权重、全 k 在 L0C 累加, 该项整体消失。NPU `pf_gemm16` 照搬 qwen k_gemm_w8p 反量化 (同一 pack_w8 布局: u16 lane And 拆 4 平面 + Cast i16→half + 幂次 Muls, 精确到 q*s' 一次 RNE); x 池 = GPU P_xh2 原样 f16 (qx8/aux 全删), hp 交接池 f16 (8→16MB), 上传 12.5MB 改共享 ACL pinned (芯 0 worker 单份 memcpy + 8 芯直接 h2d; 实测 ACL pinned 跨设备全速, tests/npu_pin_xdev)。CUDA 驻留专家 prefill 重构 expert-major 四连 (旧 token-major 每命中重读整份专家权重 ≈7.3GB/层, NPU 窗口缩短后暴露 ~5ms; 新版权重每专家一遍 ≈227MB, down 出 per-命中 partial 按 token 固定序合并保确定性; w4f16_row_dot 用 0x6400 位拼接 + half2 FMA)。单芯 kernel 244 专家 21.3→18.3ms (固定地板 20.8→12.4); 20k needle 548→**596**, 深 ctx 全线 +4-7%。数值: tests/test_pf_f16 numpy 参考相对 RMS 2.4e-5 + 逐位确定; 流水 vs 串行、chunk 256 vs 1024 仍逐位一致; 批量 vs 逐 token 短 KL 4.3e-4 / 长 1.7e-2 (与 i8 版同量级), test_layer 回归过 (decode 零改动)

## 3. 否决与证伪记录 (省得再走一遍)

- **doorbell 轮询走 BAR MMIO 直读** (2026-12-11, 实现后证伪回滚, 敲铃侧保留): 单芯隔离 bench 更快 (chain −5~10µs), 但 8 芯并发 decode 实测 等npu 13.7→16.3ms (+2.6), 读退避限频只救回 0.6, 敲铃后 100µs 纯时钟自旋再轮询也无效; 对照拆分 (临时 GLM_NPU_BARPOLL 开关): 洞布局+memcpy 轮询 = 13.7 (布局无罪), BAR 敲铃+memcpy 轮询 = **13.3 (最优, 已定稿)**, BAR 轮询 = +2.2ms 的净罪魁。机理 = MMIO 读的上行 completion 与 y d2h/邻芯 h2d 同向争链路 (fanout 实测"小拷贝过打满方向排队"的反向版); qwen v10 (2 芯 1 卡, 更小传输) 的 BAR 轮询收益**不可迁移**到 8 芯 4 卡 + 每层 50KB 传输的 glm。轮询的正确姿势 = 512B memcpy + 预测延迟少轮询。

- **prefill NPU 跨 shard 流水** (2026-12-07, 实现后回滚): 把 pf_gemm8 的旗语生命周期上提到 kernel 级 (arm/fini 一次)、shard 间不再 PIPE_ALL 排空, 让尾部 MTE3 写出与下一 shard 重叠。两个证伪点: ① 实测收益仅 down −0.4ms (−2%), 远低预期 — 块内 PIPE_ALL 与原子 RMW 地板才是主体; ② 打开后出现 per-(core,shard) 粒度的弥散错误 (~88 万元素), 且随编译产物时序时隐时现 (同逻辑换个二进制 20/20 通过) — 根因定位为 **Brcb/Gather 独立引擎与 V 队列不保序**: 调用开头 V 队列积压上一 shard 工作时, 本调用 epilogue 的 Brcb 可能在 Gather 写 xaT 之前抢跑读到旧值 (310P 笔记"源与 Brcb 相隔远时窗口极小可长期潜伏"的实例)。安全做法需要重构 sx 通路 (gu 预转置/预除 sx 表、down 废 Gather、Brcb 源全改 MTE2 落地数据) 换 ≤1ms, 不值得。调试工具沉淀: probe_pf_scaling 的 PF_ABL (kernel 相位 ablation 掩码, layer 高位) + PF_REF (逐次 dump 逐位压测) + 多掩码单进程扫描。

- **down 紧凑写 + 芯内归并** (12-01, 实现并实测后回滚): 把 tixl.GetValue+原子加散射换成紧凑池顺序写, gemm 侧只省 ~0.2ms, 而归并必须把 partial 再读一遍 (25MB + y RMW ≈ +2.7ms 带宽硬成本), 净 −2.5ms 负优化。**结论: down 的固定成本在输出 DMA 描述符数量 (行数x列块) 和 epilogue 指令上, 散射形式无关紧要; 任何 pool+归并方案数学上注定劣于原子散射**。废弃 patch 为本地未入库存档 (tests/down_compact_experiment.patch); 旧 kernel 的参考基线可用 git 历史 8d73d1e 的构建 + tests/probe_pf_scaling.py 的 PF_DUMP 模式重建; 当前 kernel 的 probe 参考 dump 为 tests/pf_down_ref.f32 (本地未入库, 同样可随时用 PF_DUMP 再生)
- **半 chunk 错层流水** (设计期否决): token 切半后 NPU 每专家权重搬运固定成本不随 token 减半 (~7ms), 半批 kernel ~15ms 而非 12, 上限 ~310-330; 跨 chunk 方案 (v18) 保持整批效率上限 ~380, 且设备缓冲零增加
- **NPU 整层融合** (11-30): k_moe_layer 单 kernel + GM 槽位屏障 x3 实测 175µs vs 分链 158µs — 310P 预入队+FAST_LAUNCH 的 kernel 边界仅 ~5-7µs, 比核间 GM 屏障便宜, 链式小 kernel 不值得融合
- **aclrtMemcpyAsync** (11-30): 流尾 d2h / 独立流 h2d 每批 +240µs (runtime 慢路径), doorbell 体系必须全同步拷贝
- **单次上传铃嵌尾字** (11-30): 单 DMA 内写序无保证, 省 6µs 不值得静默撕裂风险
- **PF_T=2048** (11-30): 仅 +1% 且 NPU/GPU 缓冲翻倍
- **route top8 放 GPU (k_route_top)** (v4→v6): 256 元素一维操作, GPU 做纯亏, 撤回 CPU
- **KV fp8 e4m3 / prefill fp16 激活** (v10/v11→v12): 擅自偏离既定量化方案, 用户指正后全改 (KV 必须 Q8_0 llama.cpp 系, 专家计算必须 W4A8)
- **注意力权重 TP 到 NPU** (设计期): MLA 的 KV 是 64 头共享 latent, 切头不切 KV → 每层广播 2048 行 x8 芯 25ms, 死; 只切两端 (o_proj/q_a q_b) 省 ~3ms 付 4.7ms 汇合费, 净亏。o_proj TP 的 break-even hop ≈11.5µs 与 doorbell 实测 12.2 几乎重合, 若未来汇合点压到 10µs 以下可重评
- **split-KV 到 NPU / 溢出 KV 放 NPU**: 见 allocation_and_quant.md §4 (容量零和 + 汇合点净亏)
- **unsloth GGUF 做注意力来源**: 实扫发现注意力全是 Q8_0 非 q4_K, 无可取部分 (allocation_and_quant.md §3)

## 4. 流水化踩坑记录 (v18-v20)

- **P_sel 是跨层携带的 per-chunk 状态** (只有 21 个 indexer 层写, 其余层沿用): 单份时 front(B,L) 的 topk 覆盖 A 后续层要用的 sel → DSA 活跃的流水对确定性错误, 而 chunk=1024 的常规测试恰好测不到 (长 prompt 只有一对且 B 不跨 2048)。定位: dbg_pipe.py 逐位对拍 (1500 无 DSA 过 / 2850 挂) + glm_dbg_kvrow 全层 x 采样位 KV 二分 (首分歧 pos=2048 层 4 → 层 3 attn 用错 sel)。教训: 流水化前先枚举所有"写一次、跨层读"的缓冲
- host pinned 缓冲 (meta/xu8/xaux/ynpu/restab) 的竞态根源是**读发生在执行时** (worker memcpy / async h2d / 零拷贝 kernel), 发布下一批时 CPU 就会改写 — 全部按 chunk 双份
- 归约/回读与新批的重叠依赖时间裕量 (worker y 回读在 kernel ~20ms 之后, 归约 ~2.8ms): y16 设备缓冲做了奇偶双份结构性消除一处; pfy_pin 复用仍靠裕量, kernel 若未来 <5ms 需重审
- attn mma 的 fragment 映射验证技巧: **pos-0 链逐位对比** (单 key 时 P=1、O=V, 任何布局错must炸), 比端到端 KL 定位快得多

## 5. 设计期预算 (2026-11-29, 保留作对照)

decode 单流预算 (v9 doorbell 单价标定): attention 段 7.27GB/5.8ms + FFN 段 max(NPU 7.9, GPU 2.6) + 同步 2.5-4.5ms + CPU ~2ms = **短 ctx ~18-20ms (50-55 tok/s) / 1M ~21-23ms**。实际落点 30.6/34.3ms — 差距在小 kernel 执行与管线排空 (非发射开销, graph 消不掉, v9 已证)、NPU 同步 API 单价 (~6µs x4/层) 与每层切片小 (20MB vs qwen 155MB) 的固定单价占比; gemv 本身已贴墙 (达成率 75-85%)。进一步路线: 错峰 micro-batch (B≥2 吞吐翻倍, 单流延迟不变)。

prefill 设计期预估 1000-3000 tok/s (广播 28.8GB/s 合计, GPU 归并卸载省 19x 流量); 当前 504 (20k) 的差距在 NPU kernel 固定成本 (epilogue 残余/pack/权重 MTE2 未流水) 与深 ctx 的 radix 扫描/attn gather DRAM。

POC 验证记录 (全部通过, 微基准目录已清理, 结论在此): 单进程 CUDA+ACL 共存; 多线程并发小 memcpy 不串行化 (8 线程 4B 同步拷贝近线性, 扇出往返 21.5µs); 拥塞下 4B 延迟有界 (p99<47µs, 小拷贝过打满方向 +10-37µs, decode 期 PCIe 空闲维持 5.8µs); 22GB pinned+mapped 3.2s 分配、zero-copy 乱序 gather 23.5GB/s; KV Q8_0 过线 (贪心与 fp16 基线逐字一致, KL 2.5e-3)。

## 6. (历史) gpustack 回退时的非专家三方案

若 Pollard 专家抽查不过线回退 gpustack (非专家为官方 FP8 原值) 时的处理选项, 当时倾向 C, 后因 Pollard + 官方 fp8 自转 q4_K 路线落地而未用:

| 方案 | 注意力读数 | GPU 固定权重 | KV 预算→GPU ctx | 短 ctx decode 预估 |
|---|---|---|---|---|
| A. fp8 原样 (零重量化) | 12.97GB | ~20.1GB | 17.3GB → 385k | ~41 tok/s |
| B. 全转 int4 g128 (重量化 13B) | 6.83GB | 12.0GB | 25.4GB → 566k | ~51 tok/s |
| C. 折中: 只转 q_b+o_proj (81%, 最钝; kv_a/kv_b 保 fp8) | ~8.0GB | ~15.1GB | 22.3GB → ~497k | ~49 tok/s |
