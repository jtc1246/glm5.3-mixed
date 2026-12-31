# 引擎实现 (当前版)

2026-12-02, 性能数字 2026-12-11 更新。本文只描述推理引擎 (前向) 的当前实现; 历史版本、被否决的方案与调优过程见 notes/opt_history.md, 分配与量化方案见 allocation_and_quant.md, 磁盘权重布局见 local_format.md。服务侧 (C++ 生成线程与 token 队列、采样快路径、磁盘前缀缓存 src/cache.h、函数调用状态机) 见 server.md, 自定义采样 (wasm) 见 custom_sampler.md。

## 1. 总览

- 单一 `libglm.so` (src/compile.sh 一键编译): glm.cpp (host 主体) 静态链接 Ascend C kernel 库, CUDA kernel 以 fatbin 嵌入由 driver API 加载; python 侧 ctypes 直调, 无任何推理框架依赖
- 设备分工: GPU = 注意力全链 (MLA + DSA) + KV/indexer 缓存 + 共享专家/dense + 每层 12 个驻留路由专家 + lm_head; 8x NPU = 其余 244 个路由专家纯 TP (每芯 gate/up 256 行 + down 256 列切片); 专家计算 decode 为 W4A8, prefill 为 fp16 激活 (2026-12-11 起, W4 权重片上反量化 fp16 mmad, 消 per-128 组 epilogue 的 V 墙)
- 线程模型: main (调度/路由/归约) + 每芯 2 个常驻自旋 worker (`worker_main` 服务 decode, `pf_worker` 服务 prefill), 发布/完成全部走原子计数, 热路径零锁
- host↔NPU 同步原语: doorbell — 发布 = 写旗 (**敲铃走 BAR MMIO 直写 ~0.14µs**, src/bar.h: 标志页 = 权重 blob 内 BAR 可见页, blob 多分配一个专家槽当 "洞", 专家寻址按洞号重映射, 探测 ~0s 零分配; GLM_NPU_NOBAR=1 或未命中退回 4B h2d), 完成 = kernel 末尾标量写 GM 槽 (dcci 回写, 每 block 一个 64B 隔离 cacheline), host 512B d2h 轮询 (**轮询不走 BAR 直读**: 8 worker 的 MMIO 读流与 y d2h/邻芯传输同向冲突, 实测 decode +2.2ms, 已证伪; worker 敲铃后先纯时钟自旋 ~100µs 再轮询); 数据全程同步 aclrtMemcpy (310P 的 async 拷贝走慢路径, 禁用)

## 2. 权重加载 (格式转换全部在加载期, 磁盘文件只读)

- NPU: 逐层读 npu_experts/layer_XX.bin (Pollard 原始 packing, 4.98GB/层), 32 线程直接 pack 成 kernel 布局 (gu NI=16 每核独吞一专家, down 每核 3 块 NI=16) 写入 8 芯 pinned staging 再 h2d; 读盘预取/pack/h2d 三段流水 (奇偶双缓冲), pack 约 4.3 CPU 秒/层, 藏进读盘时间; 无离线 packed 文件, 以后 kernel 布局或 GPU/NPU 专家分配再变只改 pack_expert_chip/load_all
- GPU: attn/shared/dense q4_K 原样常驻; kv_b 的 k 段 (q_latent 用) 加载时解码+转置成 f16 [头][512][192] 行主序 (k=192 列访问不适合原位解码); lm_head fp16 → GPU kernel 转 ggml Q8_0 (与 quantize_row_q8_0_ref 逐字节一致) + 行内重排 272B 组 (16B 对齐 uint4 读); indexer fp8 → f16; embed/gate/norm 原样
- KV cache: Q8_0 两平面 (量化值 [ctx][576B] + 块 scale [ctx][18 个 fp16]), 每层连续, GLM_CTX 决定容量 (默认 1M, 50.0GB); indexer key cache fp8 [21 槽][ctx][128B]
- **KV host 分层 (GLM_KV_CPU=1 + GLM_KV_CPU_CTX, 可选)**: KV 两平面按行拆成 GPU 段 (GLM_CTX, 允许 0) + host pinned 段, 注意力前把选中行 gather 进显存 staging, attn 核零改动; 不开启时无任何新 kernel 发射, 路径与之前逐位相同。实现/验证/性能详见 [kv_cpu.md](kv_cpu.md)

## 3. decode 路径 (逐 token)

- **整 token CUDA Graph** (默认开, GLM_GRAPH=0 关): 4 个变体 (有/无 logits x 有/无 DSA 段), init 时捕获, 按 G_pos>=2048 选; 动态量 [token|pos|旗基准] 设备常驻, 每 token 一次 12B h2d
- GPU 链: embed → 每层 [add_norm → qa+kva 合并 gemv (q4_K fp16 内积, split-k 版用于 o_proj) → q_b → rope+kv norm 融合入 KV 缓存 → (indexer 层) k 入缓存 + 打分 mma + radix top-2048 → q_latent (f32 标量) → k_attn_sel 8头/block x16 段 split + merge → uv 原位解码 → o_proj → gate gemv 直写映射 pinned + 尾字] → lm_head Q8_0 gemv
- **DSA**: 打分 = `k_idx_score` (mma 版, 详见 §5), top-2048 = 3 轮 11/11/10bit 精确 radix select + 有序压缩 (tie 取小 t, 与 torch 语义一致), 单 query 版 9 个 kernel 全在 graph 内; 21 个 indexer 层算, 其余层复用 G_sel; n_tok<=2048 整链早退走因果全注意力
- CPU (藏在 GPU/NPU 执行后面): sigmoid+bias top8 路由 (partial_sort, ~3µs) → 驻留专家查表 (映射 pinned [cnt|off x8|w x8], 零命中早退) → x 量化 qx8_avx512 (与片上 kernel 逐字节一致; CPU 无 AVX512 时用逐字节一致的 qx8_avx2) → 发布 NPU → 收 8 芯 partial 归约 (零拷贝折入下一层 add_norm)
- NPU 每层链 (worker 整 token 预下发, 门铃挂在首 kernel): `k_gemm_w8gu2` (NI=16, 每核独吞一专家, 8 专家查表一次 launch; **尾部融合 silu+qx8**, 每核 1 专家 = 2 组不跨核, 指令序与原独立 k_silu_qx8 逐位一致) → `k_gemm_w8sp` (down 组合 gemv, per-sp 指针表一次算 8 专家 partial 和); 单芯链 ~139-147µs (融合前 3 kernel ~150-155), u8 mmad W4A8
- GPU↔CPU 热路径零 cuMemcpy/零 stream sync: gate/logits 走设备直写映射 pinned + k_flag 尾字, NPU 归约汇合 = k_spin_ge GPU doorbell 自旋

## 4. prefill 路径 (chunk 批量 + 跨 chunk 错层流水)

### 4.1 调度 (glm.cpp: PfCtx + prefill_pair)

chunk = 1024 token (GLM_PF_CHUNK 可缩)。相邻两个 chunk (A, B) 组成一对, 按事件序 (A,0)(B,0)(A,1)(B,1)... 走流水:

- 规则: ① front(c,L) 前必须收完 c 自己上一层的 NPU 批 (残差就绪) ② front(A,L) 先于 front(B,L) (B 的注意力/DSA 依赖 A 在该层的 KV/kc) ③ NPU 单批在飞, 新批先 dispatch 再 join 旧批, 旧批归约藏进新批窗口
- 稳态: NPU 吃 (chunk,层) 批 ~25ms, 另一 chunk 的 GPU front (~11ms) 完全藏进该窗口; 每层每 chunk ≈ NPU 批时间
- 单 chunk (尾块/GLM_PF_PIPE=0/GLM_PROF>=2) 自动退化为串行, 同一套代码; 流水与串行输出**逐位一致** (tests/dbg_pipe.py 可验)
- **按 chunk (bi=0/1) 双份的状态**: P_x 残差、P_pos、**P_sel** (跨层携带: 只有 indexer 层写, 其余层沿用, 单份会被另一 chunk 的 topk 覆盖)、host pinned meta/xu8/xaux/ynpu/restab (零拷贝与 async h2d 都在执行时才读, 单份会被下一批路由改写)

### 4.2 GPU front (每层)

- 投影: `gemm_body` (mma16816 tensor core, q4_K 片上解码/f16 权重两版, y 行距参数化) 做 qa/kva/qb/o_proj/shared/dense/indexer 投影; 实测大 gemm ~157 TFLOPS
- **批量 per-head 小 gemm** (`k_gemm_f16w_bh`/`k_gemm_q4k_bh`, blockIdx.z=头, W/x 按头跨步, y 按头偏移直写交错布局): q_latent = k_qpack_pf 重排 q nope 成 [h][T][192] f16 (rope 段透传) + 64 头批量 f16 mma 直写 QC (0.2ms); uv = 64 头批量 q4_K mma 直写 ATT half (0.15ms)
- **注意力核 `k_attn_pf_mma`** (FA2 风格, GLM_ATTN_MMA=0 回退标量旧版): 每 block 1 query x 16 头, 16-key tile; K 的 Q8_0 行反量化成 f16 smem **一次**同时供 QK 和 PV; S = q(f16) x K^T 按 k 维 4 warp 分摊 + smem 归约; 每头在线 softmax (运行 max/sum, warp0); P f16 过 smem 作 PV 的 A 操作数, V 用 ldmatrix.trans 从同一 K tile 取, O 重标融进 PV 循环; smem 42KB (静态 48KB 约束下 HG=16/KB=16); 5.9ms/层 @T=1024
- **indexer 打分 `k_idx_score_pf`** (与 decode 共用 mma body): K fp8→f16 smem (64 key/迭代 grid-stride) + m16n8k16 f32 累加, epilogue relu(x128^-0.5)·w 32 头归约 (quad shfl); prefill 每 block 2 个 query 共享 K 反量化 (64 列), 16-query 子批; radix topk 批量版 (blockIdx.z=query, 分数/直方图/状态按 query 分段)
- gate gemv → 同步 d2h (gate + P_xh2 原样 f16 下发 NPU, 无量化) → CPU 多线程路由 top8 + meta 构建 (etab [244][2]{m,tok_off} + tix/wrt 按专家分组 + hoff hp 池偏移表, 补齐 248 个 i32 凑 32B; 另建驻留专家 expert-major 分组 rmeta/rtix/rwt) → GPU 共享专家 + 驻留专家四连 (expert-major: gu/down 每 block 4 行 x 一专家循环其全部命中 token, 权重每专家只过一遍 DRAM; silu 折路由权出 h f16; down 出 per-命中 partial, 最后按 token 固定序合并进 fout, 无原子保确定性) + fout 先行加回残差

### 4.3 NPU 批 (每层, 8 芯各自全量 slot 的 TP 切片)

两阶段 kernel 同流串行 (交接即同步), fp16 激活 (2026-12-11 起): W4 权重片上反量化成 q*s' 的 fp16 (照搬 qwen k_gemm_w8p: 包字节按 u16 lane And 拆 4 平面 0x000F/0x0F00/0x00F0/0x7000+0x8000 → Cast i16→half → 幂次 Muls 还原 nat → -8 → 每 fractal 乘 s', 全程精确到一次 RNE 舍入), mmad fp16 全 k 在 L0C 累加 — **per-128 组的 drain+缩放 epilogue (原 V 速率墙主项) 整体消失**:

- `k_pf_gu` (expert-parallel, slot%8==core): 行聚集 (f16 池, k 两半) → zZ 打包 (And rep 跨 12 kc, [kc][M1][8ki][16m][16k]) → gu fp16 mmad (全 k L0C 累加, 块尾一次 drain) → silu x 路由权 (f32) → clamp ±65504 → Cast f16 → 打包写 16MB GM 交接池 (host 预算 hoff 偏移, 64-token 分片, 每分片 M1*8192B)
- `k_pf_down` (row-parallel, 每核 768 列条带 x 全部 slot): hp f16 直入 mmad → drain 后本核列条带原子加进 y (f32, 列不相交故逐位确定) → 末尾条带 f32→f16 (clamp ±65504) 写 d_pfy16 回传缓冲
- 共用 `pf_gemm16`; 单芯 244 专家 gu ~9.1 + down ~9.2ms (i8 版 12.3 + 10.7; 8 专家固定地板 20.8 → 12.4)
- **发布/收取** (npu.h): per-gen 参数槽 (gen&1) + 单调累计完成计数; `pf_publish` 不等, worker 收到立即上传→排队 kernel (x 12.5MB 只由芯 0 worker memcpy 进共享 ACL pinned `G_pfx_pin[gen&1]` 一次, 其余芯裸自旋等标志后直接 h2d — ACL pinned 对全部设备有效, 实测跨设备 h2d 全速; d_pfx/meta/y16 按批奇偶双份, 上传与在飞 kernel 重叠), 空闲时轮询收最老批 y (f16 12.5MB/芯); `pf_join_upto(k)` 等前 k 批
- host 归约: 8 芯 f16 partial 用 F16C 展宽 AVX 求和 → h2d → add 回残差; 与新批 NPU kernel 并行 (worker 的 y 回读在 kernel 之后, 归约远在其前)

## 5. 数值与一致性保障

- 逐位级: 流水 vs 串行 (tests/dbg_pipe.py, logits + 全层采样位 KV 行); chunk 256 vs 1024; graph vs 非 graph (decode); attn mma 的 pos-0 链 (单 key 时 P=1、O=V, fragment 映射错必炸); qx8 CPU vs 片上; lm_head Q8_0 vs gguf-py 官方解码
- 参考级: test_layer 逐层 vs numpy (阈 1e-2, Q8_0 行舍入对 ULP 敏感); indexer 打分 vs numpy f32 (3e-7, tests/test_idx_mma.py); DSA topk vs numpy 逐元素; NPU prefill fp16 kernel vs numpy 参考 (tests/test_pf_f16.py, 权重按 repack 语义精确反量化, 相对 RMS 2.4e-5 + 两次运行逐位一致; probe_pf_scaling.py PF_DUMP/PF_REF 做竞态压测)
- 端到端: test_prefill (批量 vs 逐 token: top1/KL/24 步贪心/KV 行对比), test_needle (大海捞针 + 速度), cmp_run (改动前后逐步 logits)

## 6. 环境变量

| 变量 | 作用 |
|---|---|
| GLM_MODELS | 引擎权重目录完整路径 (默认 /mnt/tmp/models/glm53_local) |
| GLM_POLLARD | tokenizer/模板目录完整路径 (默认 /root/local_llm/repos/outside/glm53_pollard_gptq) |
| GLM_CTX | KV 容量 (默认 1048576); 开 GLM_KV_CPU 时变为 GPU 段行数 (允许 0, 该模式下请显式设置) |
| GLM_KV_CPU=1 | 开启 KV host 分层 (见 §2), 不设置为全 GPU 老路径 |
| GLM_KV_CPU_CTX | host 段 token 数 (开启时必填, ≥1); 总容量 = GLM_CTX + 此值, 超过 1048576 报错 |
| GLM_NPU=0 | 回退纯 GPU + 专家盘上流式 (轻量 init, 单元测试用) |
| GLM_NPU_CARDS | 逗号分隔的 4 个 NPU 卡号 (npu-smi info -m 的 NPU ID), 整卡选取, 数量/存在性/重复都会校验; 不传默认从卡号 58000 起升序选、到头回绕到更小的 |
| GLM_GRAPH=0 | 关 decode CUDA Graph |
| GLM_PROF=1/2/3 | 相位分解 (decode 与 prefill; >=2 时 prefill 强制串行以便逐相位同步计时) |
| GLM_PF_CHUNK | 缩小 prefill chunk 做对照 |
| GLM_PF_PIPE=0 | 关跨 chunk 流水 (串行对拍) |
| GLM_ATTN_MMA=0 | prefill 注意力回退标量旧核 (对拍) |
| GLM_NPU_NOBAR=1 | 关 BAR 探测/敲铃 (doorbell 全走 memcpy) |
| GLM_PF_TIME=1 | 单芯 dbg 路径分段计时 gu/down |
| GLM_TEST_ROWCMP=1 | test_layer 输出逐行字节对比 |

## 7. 当前性能 (2026-12-11 实测, prefill fp16 + silu 融合 + BAR 敲铃后)

decode (glm_bench_pos, ms/token): 1k 30.1 / 4k 31.4 / 32k 31.6 / 131k 31.9 / 262k 32.3 / 524k 33.1 / **1M 34.5 (29.0 tok/s)**; ctx 曲线 1k→1M 仅 +4ms (打分 mma 后); silu 融合 + BAR 敲铃浅 ctx −0.3~0.5ms, 深 ctx 持平 (噪声内)。

prefill: **20k 整段 ~596 tok/s** (needle 实测, i8 版 548); 按深度 (bench_pf_ctx, 一对 2048): 浅 496 / 131k 459 / 262k 428 / 524k 372 / **1M 291 tok/s** (i8 版 478/428/403/353/280)。⚠️ bench_pf_ctx 是**孤立测一对** (无跨 chunk 错层流水), 比持续大请求低 ~15-20%; API 实测的持续吞吐 (浅 ~605 / 960k ~330, 流水全开) 见 README 性能测试与 prefill 曲线, 两者不矛盾, 口径不同。

每 MoE 层分解 (20k, 流水态): NPU 批 ~19.4ms (kernel 18.3 + 上传/回读已重叠) 为瓶颈, GPU front ~12ms (投影 1.6 + indexer 0.9 + attn 5.5 + o 1.4 + gate + 驻留四连 ~1.3) 藏于其下, 可见等待 ~7ms + 归约 ~1.8ms。深 ctx 增量 = indexer 打分线性项 (GPU) + radix 扫描 + attn gather 的 DRAM 命中变差。

## 8. 调试导出 (ctypes)

glm_dbg_kvrow (KV 一行) / glm_dbg_idxcache / glm_dbg_dsa (indexer 中间量) / glm_dbg_step (只跑前 n 层回读残差) / glm_dbg_get_x / glm_dbg_fp8 / glm_dbg_lmq8 / glm_idx_dbg (打分 kernel 单元测试, GLM_NPU=0 下 1.9s init 可用) / glm_npu_pf_dbg (prefill 单芯同步跑, PF_DUMP 出参考) / glm_npu_pf_scr (回读 prefill scratch) / glm_npu_bench / glm_bench_pos (伪造 ctx 压测)。
