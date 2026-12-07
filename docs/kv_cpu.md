# KV cache host 分层 (GLM_KV_CPU)

2026-12-07。把 KV cache 的一部分 (或全部) 行放到 host 内存, 腾出显存 (1M 全量 Q8_0 KV 约 50GB), 用于小显存卡或给其它用途让位。不开启时与原实现逐位相同、零性能影响。

## 1. 用法

```bash
GLM_KV_CPU=1 GLM_KV_CPU_CTX=917504 GLM_CTX=131072 python -u server.py ...
```

| 变量 | 含义 |
|---|---|
| GLM_KV_CPU=1 | 开启开关; 不设置 = 全 GPU 老路径 (不发射任何新 kernel) |
| GLM_KV_CPU_CTX | host 段 token 数, 必填且 ≥1 |
| GLM_CTX | 开启后变为 GPU 段 token 数, **允许 0** (全部 KV 在内存); 该模式下请显式设置 (默认值 1048576 会直接撞上限) |

总容量 = 两者之和, 超过 1048576 或不足 4096 直接报错; 只设 GLM_KV_CPU_CTX 不开开关也报错。所有资源 (host pinned 平面、staging、工作区) 全部在 glm_init 一次分配并初始化 (pinned 即物理占用), 运行时零分配, 不够当场报错。

## 2. 分布与移动规则

- **按行号静态分界**: 位置 [0, GLM_CTX) 的行固定在 GPU 两平面, [GLM_CTX, 总容量) 固定在 host pinned 两平面 (布局与 GPU 平面相同, 每层连续, host 段行号从分界起重新计 0)。归属只由位置决定, 一次写入后**永不搬迁**: 没有驱逐、没有滑动窗口、没有冷热迁移、没有 sink 特判。回退 (backward) 重写某位置时就地覆盖, 规则不变。
- **host 上只有 KV 两平面本体** (量化值 + 块 scale)。indexer key cache (打分要全量扫描)、打分/radix 工作区、staging、激活等全部仍在 GPU; NPU 侧完全不涉及。
- **staging 是每层一次性的临时副本**, 不是缓存: 每层注意力前把本层要读的行拷一份, 读完即弃, 不跨层/跨 token 复用 (各层 KV 本来就不同, sel 相同也无法复用)。GPU 段的行同样经 staging 走一遍 (显存内拷贝, 1338GB/s, 占比可忽略), 换取 attn 核对两段完全无感知。
- 因为 DSA 每 token 每层只读 top-2048 行, host 段"只按索引取行、从不整段参与", 这是方案成立的前提; 分界以内的上下文则与老路径完全一样全程显存直读。

## 3. DMA 路径与效率

所有 host↔GPU 数据移动都走**设备映射 pinned 的 kernel 零拷贝** (cuMemAllocHost + cuMemHostGetDevicePointer, kernel 拿设备指针直接读写, DMA 由 GPU 访存硬件发起), 热路径没有任何 cuMemcpy、没有 CPU 搬运、没有 host 同步点, 因此全部兼容 CUDA Graph。这是设计期 POC 选型 (见 allocation_and_quant.md §4): 对比 CPU gather / memcpy 方案, 索引零往返 (sel 在设备侧, topk 产出直接被 gather 消费)。

| 路径 | 方式 | 单次量 | 效率 |
|---|---|---|---|
| 写入 (rope 入缓存) | kernel 按行号分界直写 host 映射地址 (posted write, 写合并) | decode 48KB/token (612B×78 层), prefill ~48MB/chunk | 远低于链路, 不可见 |
| 读取 (gather 进 staging) | gather kernel 零拷贝乱序读, 每行一个 block 128 线程合并读 (576B 主平面 + 36B scale) | decode ≤2048 行×612B×78 层 ≤ 98MB/token; prefill 每 (层,chunk) 一次并集 | 乱序行 gather 实测 **~23.5GB/s** (PCIe 5.0 x16 pinned 顺序 57GB/s 的 ~41%, 受乱序小行的并发/延迟限制) |
| 磁盘前缀缓存 存/取 | host 段 = 生成线程 memcpy (pinned↔pageable, 内存带宽级, 不过 PCIe); GPU 段照旧 d2h/h2d | 50424B/token | 还原比全 GPU 更快 (少一程 h2d) |

- **decode**: 最坏 98MB/token ÷ 23.5GB/s ≈ 4.2ms 的 PCIe 读; gather 与本层注意力在同 stream 串行, 实测净增 +3.3ms/token (真实选择有一部分落在 GPU 段/重复行, 低于最坏)。
- **prefill**: 并集 gather 的量 = chunk 内全部 query 选中集的去重大小 (≤ min(总容量, T×2048+2048) 行); 它是 GPU front 的一部分, 流水下只要 front+gather 仍短于 NPU 批窗口 (~25ms) 就完全不可见, 深 ctx 下 front 本身变长后净开销实测 -11%~-13%。
- **一致性**: kernel 零拷贝写对后续 kernel 的可见性由同 stream 的 kernel 边界保证 (rope 写 → gather 读是相邻 kernel); CPU 侧读 host 平面 (写盘/调试) 前做一次 stream sync。

## 4. 实现要点

- **attn 核零改动**: 两个注意力核 (decode k_attn_sel / prefill k_attn_pf_mma) 本来就是 `ident = n_tok<=2048 ? 顺序读 : 按 sel 读`, 注意力前把要读的行 gather 进显存 staging, 把 staging 当 cache 传入即可 — 读到的字节与原路径完全相同, 所以 **开启模式与全 GPU 逐位一致**。
  - decode: `k_kv_gather` 按 attn 的枚举序 (恒等 / sel) 拉 ≤2048 行进 staging, attn 传恒等 sel; 全链在 CUDA Graph 内。
  - prefill: 每 (层, chunk) 对全部 query 的选中集求并 — bitmap 置位 (恒等前缀 [0, min(p0+T, 2048)) + 非 ident query 的 sel) → 单 block 前缀 popcount → 唯一行升序 gather 进 staging → sel 重映射成 staging 下标 (`k_pfg_prefix/mark/scan/list/copy/remap`)。恒等前缀保证升序压缩后前 2048 行 rank==t, ident query 直读 staging 依然成立。staging 按最坏固定分配 (1M 配置约 0.6GB 显存)。
- **写入**: rope kernel 加分界参数按行号直写两平面; 老路径分界参数 = 总容量, 恒走 GPU 平面, 行为逐位不变。
- **磁盘前缀缓存**: cache.h 的拷出/写回按分界拆成 GPU d2h/h2d + host memcpy 两段; 盘上格式与模式无关, 两种模式写的缓存可互相加载。

## 5. 验证 (全部通过)

逐位级 (logits 与 KV 行字节全等): 关闭模式 vs 改动前构建; 开启 (GPU 1024 + host 7168, 2850 token 跨 DSA 边界) vs 全 GPU 的 prefill; 开启 (GPU 32) 的 decode 输出跨界 vs 全 GPU; GLM_CTX=0 纯 host 的 prefill 与 decode vs 全 GPU; 流水 vs 串行; 跨模式前缀缓存双向 (全 GPU 写→分层载 / 分层写→全 GPU 载, 还原行逐字节一致、贪心输出一致)。端到端: 捞针 (全 GPU / 分层 / 纯 host)、test_prefill、test_prefix_cache (12.8k 大段写入/命中) 在分层模式下全过。

## 6. 性能

2026-12-07 实测 (空闲机器, tests/bench_ctx.py 与 tests/bench_pf_ctx.py, glm_bench_pos 伪造上下文; 分层配置 = GPU 4096 + host 258048)。伪造的 indexer 缓存使 DSA 选择全散布, 对分层模式偏最坏 (真实文本的选择偏向开头/近期段, GPU 段越大、落在 host 的行越少, 开销越小)。

decode (ms/token):

| ctx | 全 GPU | 分层 (GPU 4096) |
|---|---|---|
| 1k | 30.1 | 30.4 |
| 4k | 31.0 | 31.9 |
| 32k | 31.3 | 35.0 |
| 131k | 31.6 | 34.8 |
| 262k | 31.9 | — |
| 524k | 32.6 | — |
| 1M | 34.0 | — |

prefill (一对 chunk 2048 token, tok/s):

| 深度 | 全 GPU | 分层 (GPU 4096) |
|---|---|---|
| 0 | 479 | 479 |
| 32k | 447 | 400 |
| 131k | 429 | 371 |
| 262k | 403 | — |
| 524k | 352 | — |
| 1M | 278 | — |

即超出 GPU 段后 decode 约 +3.3ms/token (−10%), prefill 约 −11%~−13%; GPU 段内零开销。全 GPU 列与改动前 README 的数值持平, 关闭开关无任何回退。
