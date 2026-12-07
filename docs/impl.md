# 引擎实现 (当前版)

2026-12-02。本文只描述推理引擎 (前向) 的当前实现; 历史版本、被否决的方案与调优过程见 notes/opt_history.md, 分配与量化方案见 allocation_and_quant.md, 磁盘权重布局见 local_format.md。服务侧 (C++ 生成线程与 token 队列、采样快路径、磁盘前缀缓存 src/cache.h、函数调用状态机) 见 server.md, 自定义采样 (wasm) 见 custom_sampler.md。

## 1. 总览

- 单一 `libglm.so` (src/compile.sh 一键编译): glm.cpp (host 主体) 静态链接 Ascend C kernel 库, CUDA kernel 以 fatbin 嵌入由 driver API 加载; python 侧 ctypes 直调, 无任何推理框架依赖
- 设备分工: GPU = 注意力全链 (MLA + DSA) + KV/indexer 缓存 + 共享专家/dense + 每层 12 个驻留路由专家 + lm_head; 8x NPU = 其余 244 个路由专家 W4A8 纯 TP (每芯 gate/up 256 行 + down 256 列切片)
- 线程模型: main (调度/路由/归约) + 每芯 2 个常驻自旋 worker (`worker_main` 服务 decode, `pf_worker` 服务 prefill), 发布/完成全部走原子计数, 热路径零锁
- host↔NPU 同步原语: doorbell — 发布 = 4B h2d 写旗, 完成 = kernel 末尾标量写 GM 槽 (dcci 回写, 每 block 一个 64B 隔离 cacheline), host 512B d2h 轮询; 全程同步 aclrtMemcpy (310P 的 async 拷贝走慢路径, 禁用)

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
- NPU 每层链 (worker 整 token 预下发, 门铃挂在首 kernel): `k_gemm_w8gu2` (NI=16, 每核独吞一专家, 8 专家查表一次 launch) → `k_silu_qx8` (silu+h 量化融合) → `k_gemm_w8sp` (down 组合 gemv, per-sp 指针表一次算 8 专家 partial 和); 单芯链 ~158µs, u8 mmad W4A8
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
- gate gemv + qx8 量化 (GPU/NPU 喂同一份 i8 池) → 同步 d2h (gate/xu8/xaux) → CPU 多线程路由 top8 + meta 构建 (etab [244][2]{m,tok_off} + tix/wrt 按专家分组 + hoff hp 池偏移表, 补齐 248 个 i32 凑 32B) → GPU 共享/驻留专家入队 + fout 先行加回残差

### 4.3 NPU 批 (每层, 8 芯各自全量 slot 的 TP 切片)

两阶段 kernel 同流串行 (交接即同步), i8xi8 W4A8 无修正项 (x 直传 i8 原值, 权重 nibble 片上 b^0x8888 转有符号, 两平面均 q*16, scale 统一 s/16, C=16Σqw; m200 无 vxor/vshl, 用 Or/And/Sub 与 Muls x16 组合):

- `k_pf_gu` (expert-parallel, slot%8==core): 行聚集 (u8 池+aux) → zZ 打包 (And rep 跨 16 行) → gu mmad → silu x 路由权 → qx8 → hp8+aux 写 8MB GM 交接池 (host 预算 hoff 偏移, 64-token 分片)
- `k_pf_down` (row-parallel, 每核 768 列条带 x 全部 slot): down mmad → 本核列条带原子加进 y (f32, 列不相交故逐位确定) → 末尾条带 f32→f16 (clamp ±65504) 写 d_pfy16 回传缓冲
- 共用 `pf_gemm8` 的 epilogue 为 t4-major 形状 (MulAddDst 的 src1RepStride 非零会 aicore exception, Mul 可以): 每 fractal tile 4 Mul(x sx) + 4 Mul(x s) + 1 大 rep Add, sxb 行广播每 g 一次建全 M1, /16 并入 sx (2 的幂, 逐位不变); 单芯 244 专家 gu ~12.3 + down ~10.7ms
- **发布/收取** (npu.h): per-gen 参数槽 (gen&1) + 单调累计完成计数; `pf_publish` 不等, worker 收到立即 memcpy→h2d→排队 kernel (d_pfx/xa/meta/y16 按批奇偶双份, stream 串行化 kernel 执行, 上传与在飞 kernel 重叠), 空闲时轮询收最老批 y (f16 12.5MB/芯); `pf_join_upto(k)` 等前 k 批
- host 归约: 8 芯 f16 partial 用 F16C 展宽 AVX 求和 → h2d → add 回残差; 与新批 NPU kernel 并行 (worker 的 y 回读在 kernel ~20ms 之后, 2.8ms 归约远在其前)

## 5. 数值与一致性保障

- 逐位级: 流水 vs 串行 (tests/dbg_pipe.py, logits + 全层采样位 KV 行); chunk 256 vs 1024; graph vs 非 graph (decode); attn mma 的 pos-0 链 (单 key 时 P=1、O=V, fragment 映射错必炸); qx8 CPU vs 片上; lm_head Q8_0 vs gguf-py 官方解码
- 参考级: test_layer 逐层 vs numpy (阈 1e-2, Q8_0 行舍入对 ULP 敏感); indexer 打分 vs numpy f32 (3e-7, tests/test_idx_mma.py); DSA topk vs numpy 逐元素; NPU prefill kernel vs 参考 dump (tests/probe_pf_scaling.py PF_DUMP)
- 端到端: test_prefill (批量 vs 逐 token: top1/KL/24 步贪心/KV 行对比), test_needle (大海捞针 + 速度), cmp_run (改动前后逐步 logits)

## 6. 环境变量

| 变量 | 作用 |
|---|---|
| GLM_MODELS | 权重根目录 (默认 /root/local_llm/models) |
| GLM_CTX | KV 容量 (默认 1048576); 开 GLM_KV_CPU 时变为 GPU 段行数 (允许 0, 该模式下请显式设置) |
| GLM_KV_CPU=1 | 开启 KV host 分层 (见 §2), 不设置为全 GPU 老路径 |
| GLM_KV_CPU_CTX | host 段 token 数 (开启时必填, ≥1); 总容量 = GLM_CTX + 此值, 超过 1048576 报错 |
| GLM_NPU=0 | 回退纯 GPU + 专家盘上流式 (轻量 init, 单元测试用) |
| GLM_GRAPH=0 | 关 decode CUDA Graph |
| GLM_PROF=1/2/3 | 相位分解 (decode 与 prefill; >=2 时 prefill 强制串行以便逐相位同步计时) |
| GLM_PF_CHUNK | 缩小 prefill chunk 做对照 |
| GLM_PF_PIPE=0 | 关跨 chunk 流水 (串行对拍) |
| GLM_ATTN_MMA=0 | prefill 注意力回退标量旧核 (对拍) |
| GLM_PF_TIME=1 | 单芯 dbg 路径分段计时 gu/down |
| GLM_TEST_ROWCMP=1 | test_layer 输出逐行字节对比 |

## 7. 当前性能 (2026-12-02 实测)

decode (glm_bench_pos, ms/token): 1k 30.6 / 4k 31.5 / 32k 31.8 / 131k 32.2 / 262k 32.3 / 524k 33.1 / **1M 34.3 (29.1 tok/s)**; ctx 曲线 1k→1M 仅 +4ms (打分 mma 后)。

prefill: **20k 整段 504 tok/s** (needle 实测); 按深度 (bench_pf_ctx, 一对 2048): 浅 478 / 131k 428 / 262k 403 / 524k 353 / **1M 280 tok/s** (整段 1M 约 49 分钟)。

每 MoE 层分解 (20k, 流水态): NPU 批 ~25ms (kernel 21-25 + 上传/回读已重叠) 为瓶颈, GPU front ~11ms (投影 1.6 + indexer+topk 1.2 + attn 5.9 + o 1.3 + gate/quant) 藏于其下, 可见等待 ~4ms + 归约 ~2ms。深 ctx 增量 = indexer 打分线性项 (GPU) + radix 扫描 + attn gather 的 DRAM 命中变差。

## 8. 调试导出 (ctypes)

glm_dbg_kvrow (KV 一行) / glm_dbg_idxcache / glm_dbg_dsa (indexer 中间量) / glm_dbg_step (只跑前 n 层回读残差) / glm_dbg_get_x / glm_dbg_fp8 / glm_dbg_lmq8 / glm_idx_dbg (打分 kernel 单元测试, GLM_NPU=0 下 1.9s init 可用) / glm_npu_pf_dbg (prefill 单芯同步跑, PF_DUMP 出参考) / glm_npu_pf_scr (回读 prefill scratch) / glm_npu_bench / glm_bench_pos (伪造 ctx 压测)。
