# glm5.3-mixed

GLM-5.3 (753B MoE) 的本地混合推理: 1x RTX 6000D (注意力/KV/共享专家/部分路由专家) + 4x Atlas 300I Duo 共 8x 310P3 (路由专家 W4 张量并行, decode A8 / prefill fp16 激活)。自研引擎, 不依赖推理框架。

当前状态: 端到端可用, **1M 上下文** (DSA top-2048 稀疏注意力 + Q8_0 KV, 全驻 GPU)。单流 decode 短 ctx **~30ms/token (~34 tok/s)**, 256k 31.3 tok/s, **960k 29.4 tok/s (34ms)** (打分 mma 后 ctx 曲线 1k→1M 仅 +4ms 量级); prefill 批量 (chunk 1024 跨 chunk 错层流水, GPU tensor core 全链 + NPU 两阶段 i8xi8 mmad, 专家激活 fp16, decode 仍 W4A8) **短上下文端到端 ~647 tok/s (输入 2000 的首 token 延迟折合, 不同长度中最快), 960k 深度 ~330 tok/s (单请求 0→960k 平均 432)**。数值逐层与 numpy 参考对照通过, DSA 选择与参考逐元素一致, 流水与串行输出逐位一致, 2.6k/20k 大海捞针通过 (当前实现见 [docs/impl.md](docs/impl.md), 版本历史见 [notes/opt_history.md](notes/opt_history.md))。

## 性能测试

测量全部通过 OpenAI 兼容服务的流式接口完成 (`tests/bench_api.py`, 客户端只用标准库计时, 服务端代码零改动), commit `63eb267`, 服务默认采样 (thinking 开, effort max, seed 固定), 问题设计为连续书写整数 (模型会一直续写不停)。

输出 (decode): 客户端逐 SSE 事件计时 (每个事件恰好一个 token), 收满目标数量后主动断开; ≥1024 的上下文由磁盘前缀缓存命中还原:

| 上下文 | 输出 token 数 | decode 速度 |
|---|---|---|
| 64 | 64 / 256 / 1024 | 34.3 / 33.9 / 33.7 tok/s |
| 1024 | 64 / 256 / 1024 | 33.5 / 33.6 / 33.6 tok/s |
| 4096 | 1024 | 32.1 tok/s |
| 16384 | 1024 | 32.0 tok/s |
| 65536 | 1024 | 31.7 tok/s |
| 256k | 1024 | 31.3 tok/s |
| 512k | 1024 | 30.7 tok/s |
| 960k | 1024 | 29.4 tok/s |

首 token 延迟 (现场 prefill; 请求体大头先发好、最后 1 字节发出时开始计时, 到收到第一个输出 token, 取 3 次中位; 输入规格故意取不到 1024 整数倍, 避免多出一个小 chunk):

| 输入 token 数 | 首 token 延迟 | 折合 tok/s (整段平均) |
|---|---|---|
| 960 | 2.57s | 373 |
| 2000 | 3.09s | 647 |
| 4000 | 6.43s | 622 |
| 8150 | 13.51s | 603 |
| 16300 | 27.44s | 594 |

输入 (prefill): 960 条恰好 1024 token 的 user 消息, 单个请求从空上下文一路 prefill 到 960k (983051 token 共 2278s, 平均 432 tok/s); 每条消息边界即一个前缀缓存点, 下图每个 chunk 对 (2048 token) 的速度取自各缓存点文件的落盘时刻, 原始计时数据在 [resources/pf_curve_960k.json](resources/pf_curve_960k.json):

![GLM-5.3 prefill 速度曲线 (0→960k)](resources/pf_curve_960k.png)

## 用法

OpenAI 兼容服务 (推荐, 详见 [docs/server.md](docs/server.md)):

```bash
source $CANN_HOME/set_env.sh   # 必须, 否则 dlopen libacl_rt.so 失败
python -u server.py --port 8000 --cache-dir /path/to/cache   # --cache-dir 可选 (输出 token 缓存 + 磁盘前缀缓存); 自定义采样另加 --sampler-rootfs /path/to/sampler_rootfs.tar
curl http://127.0.0.1:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "你好"}]}'
```

仓库根的 `start.sh` 是本人本地使用的启动脚本 (参数和路径写死为本机配置, 包括仓库外的缓存目录和编译镜像), 其它环境按需修改后再用。

自定义采样 (请求里带 C++ 代码, 编译成 wasm 代替内置采样) 见 [docs/custom_sampler.md](docs/custom_sampler.md), 需要的两样资源见下面"环境与构建"。

命令行单次问答:

```bash
source $CANN_HOME/set_env.sh   # 必须, 否则 dlopen libacl_rt.so 失败
python -u glm_chat.py "你的问题" --max-tokens 200 [--effort low|medium|high|max] [--temp 0.7] [--raw]
```

环境变量: `GLM_NPU=0` 回退纯 GPU + 专家盘上流式 (慢, A/B 用); `GLM_NPU_CARDS` 逗号分隔的 4 个 NPU 卡号 (npu-smi info -m 的 NPU ID, 整卡选取; 不传默认从卡号 58000 起升序选、到头回绕到更小的); `GLM_PROF=1/2/3` 输出相位分解 (≥2 时 prefill 强制串行); `GLM_CTX` 改 KV 容量 (默认 1048576); `GLM_KV_CPU=1` + `GLM_KV_CPU_CTX=N` 把 KV 的后段 N 个 token 放到 host 内存 (此时 GLM_CTX 是 GPU 段、允许 0, 总容量为两者之和且 ≤1M, 详见 [docs/kv_cpu.md](docs/kv_cpu.md))。

## 目录

- `docs/` — 设计文档: [allocation_and_quant.md](docs/allocation_and_quant.md) (显存分配与量化方案), [impl.md](docs/impl.md) (当前引擎实现: decode/prefill 路径、kernel、调度、性能), [local_format.md](docs/local_format.md) (纯二进制权重布局规范), [server.md](docs/server.md) (OpenAI 兼容服务: API、自实现 tokenizer、token 拼接规则、缓存), [custom_sampler.md](docs/custom_sampler.md) (自定义采样), [kv_cpu.md](docs/kv_cpu.md) (KV cache host 分层: 实现/验证/性能), [accuracy.md](docs/accuracy.md) (与在线 API 的输出概率对比), [gpu_4090.md](docs/gpu_4090.md) (48G 4090 等其它显卡的适配情况, 代码在分支 `npu-net-4090-test`)
- `notes/` — 历史记录: [opt_history.md](notes/opt_history.md) (v1-v20 版本时间线、性能演进、否决/证伪方案、踩坑记录、设计期预算)
- `src/` — 引擎源码 (扁平): `glm.cpp` (host 主体) + `kernels.cu` (CUDA) + `kernels_glm_npu.cpp` (Ascend C) + `npu.h` (8 芯调度 + 加载期专家 repack) + `repack.h` + `cu.h` + `cache.h` (磁盘前缀缓存) + `wasm_sampler.h` (自定义采样运行时); `compile.sh` 一键编译出 `libglm.so`
- 仓库根的 python: `server.py` (OpenAI 兼容服务) + `glm.py` (libglm.so 的 ctypes 包装) + `glm_tok.py` / `glm_tok_uni.py` (自实现 tokenizer 与 Unicode 差异表) + `wasm_sampler.py` (自定义采样的编译与缓存, `wasm_sampler/` 是强制包含的 prelude 与示例) + `glm_chat.py` (命令行单次问答)
- `resources/` — `WAMR-2.4.5.tar.gz` (自定义采样用的 wasm 解释器源码), `pf_curve_960k.*` (README 的 prefill 曲线与原始数据), `records/` (accuracy.md 的原始记录)
- `scripts/` — 权重管线: HF 范围下载、fp8→q4_K 转换、专家整合、纯二进制导出、显存预算计算器
- `hf_mirror/` — glm53_local 的 HF 镜像管线 (自包含, 依赖 libggml-base.so 已入库): 入口 hf_mirror_npu_experts.py 与 hf_mirror_cuda.sh, 从源仓库固定 commit 流式复现全部权重文件、与 glm53_local_manifest.json 逐字节比对后上传并校验远端 sha256, 无状态可换仓库重跑
- `tests/` — 保留的长期测试 (仓库内路径自推导, 任意目录可运行; 权重目录用 GLM_MODELS, tokenizer 目录用 GLM_POLLARD): test_layer (逐层数值对照 vs numpy), test_prefill (批量 prefill vs 逐 token 一致性), test_needle (大海捞针端到端, 参数为目标 ctx), test_idx_mma (indexer 打分 kernel vs numpy f32), cmp_run (改动前后 logits 对照工具), dbg_pipe (prefill 配置间逐位对拍: logits + 采样位 KV), bench_ctx (各 ctx decode 压测), bench_pf_ctx (各深度 prefill 压测), probe_pf_scaling (NPU prefill kernel 固定成本探针), fp8_ref (e4m3 numpy 参考实现); 服务相关的测试 (tokenizer/模板/缓存/续写/函数调用/自定义采样等) 见 [docs/server.md](docs/server.md) 第 5 节, `bench_api.py` 是上面性能测试的客户端
- `vendor/` — 入库的第三方参考: gguf-py (官方 q4_K 解码) 与 compressed-tensors 解包 helper。离线量化 (scripts/convert_cuda_q4k.py) 用的 q4_K 编码器是入库的 `hf_mirror/libggml-base.so` ([llama.cpp](https://github.com/ggml-org/llama.cpp) commit `b80ec40d` 的编译产物, 与当初量化用的逐字节相同), 不需要另外 clone llama.cpp

## 权重

权重不在本仓库, 两个目录各由一个环境变量控制完整路径 (默认值为本人本机路径): `GLM_MODELS` = 引擎权重目录 (默认 /mnt/tmp/models/glm53_local), `GLM_POLLARD` = tokenizer/模板所在目录 (默认 /root/local_llm/repos/outside/glm53_pollard_gptq):

- 引擎权重目录 (`$GLM_MODELS`) — 引擎实际读取的纯二进制 (布局见 [docs/local_format.md](docs/local_format.md)): `cuda/` 9 个文件 (q4_K 注意力等, 13GB) + `npu_experts/` 按层整合的专家 int4 (348GB, 8 芯 kernel 布局在加载期生成)
- 下载: 全部 84 个文件的完整 HF 镜像 [jtc1246/glm5.3-mixed-huawei-cuda](https://huggingface.co/jtc1246/glm5.3-mixed-huawei-cuda) (revision [`4cea91a5`](https://huggingface.co/jtc1246/glm5.3-mixed-huawei-cuda/tree/4cea91a514229f739db005f3ccca33f8c30cf86f), 远端 LFS sha256 与本地逐字节一致, 含逐文件清单 glm53_local_manifest.json 与生成日志 mirror.log)
- 来源: 专家取自 [bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ](https://huggingface.co/bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ) (int4 sym g128, GPTQ), 非专家取官方 [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) FP8 原值本地一次量化为 q4_K; tokenizer/chat 模板用官方原版
- **tokenizer 与模板 (必需, 不在上述镜像里)**: 服务和测试还需要 `tokenizer.json` + `chat_template.jinja` (官方原版, 共 ~20MB), 单独下载 [tokenizer.json](https://huggingface.co/bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ/resolve/main/tokenizer.json) 和 [chat_template.jinja](https://huggingface.co/bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ/resolve/main/chat_template.jinja), 放在 `$GLM_POLLARD` 目录下 (各脚本的默认位置, server 也可用 `--tokenizer` 指定)

## 环境与构建

python 环境与 [qwen3.8_27b_reference](https://github.com/jtc1246/qwen3.8_27b_reference) 相同 (conda env `local_llm`, 创建方式见其 README "环境准备"一节; conda 可用 [Miniforge](https://github.com/conda-forge/miniforge)), 之后没有再装过新的包; [requirements.txt](requirements.txt) 即该环境的 pip freeze (与 qwen 的 requirements_cuda.txt 相同):

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
conda install -n local_llm --override-channels -c conda-forge cuda-nvcc=13.2.86   # 编译 CUDA kernel 用
```

CANN (昇腾编译器 + 运行时, `CANN_HOME` 指向其 ascend-toolkit/latest) 的下载、校验与用户态安装见 [ascend_usage](https://github.com/jtc1246/ascend_usage); 昇腾驱动和 NVIDIA 驱动需自行装好。

自定义采样 (可选, 不用可以跳过, 其余功能不受影响) 需要两样资源:

- WAMR 源码 (编译 so 时用): 仓库内的 `resources/WAMR-2.4.5.tar.gz` (上游 [WAMR-2.4.5](https://github.com/bytecodealliance/wasm-micro-runtime/releases/tag/WAMR-2.4.5)), 不设置 `WAMR_DIR` 则编译出的 so 不支持自定义采样
- 编译镜像 (运行服务时用): [sampler_rootfs.tar.7z](https://github.com/jtc1246/glm5.3-mixed/releases/download/wasm/sampler_rootfs.tar.7z) (约 74MB, 解压后 `sampler_rootfs.tar` 约 360MB, 需要 `7z` 命令), 服务启动时用 `--sampler-rootfs` 指定; 运行服务的机器还需要 `tar`、`chroot`、`unshare` 命令及使用 `chroot` 和 `unshare --net` 的权限

```bash
# 在仓库根目录执行
mkdir -p ~/opt
tar -xzf resources/WAMR-2.4.5.tar.gz -C ~/opt
export WAMR_DIR=$HOME/opt/wasm-micro-runtime-WAMR-2.4.5   # 可选, 不设置则 so 不支持自定义采样
wget https://github.com/jtc1246/glm5.3-mixed/releases/download/wasm/sampler_rootfs.tar.7z
7z x sampler_rootfs.tar.7z
```

```bash
cd src && ./compile.sh   # 需 CANN_HOME、conda env local_llm (nvcc)、系统 g++, 可选 WAMR_DIR; CUDA kernel 只编 sm_120
```

## 相关仓库

- [qwen3.8_27b_reference](https://github.com/jtc1246/qwen3.8_27b_reference) — Qwen3.8-27B 自研推理引擎, 本项目的前置: NPU W4A8 kernel/doorbell 同步/gemv/tensor core gemm 等大量移植自该仓库, 其 notes/ 含本项目买卡前的大 MoE 可行性调研
- [ascend_usage](https://github.com/jtc1246/ascend_usage) — Atlas 300I Duo / Ascend 310P3 的纯 C++ 使用示例 (AscendCL 运行时、ACLNN MatMul、Ascend C 自定义 kernel, 不用 Torch/TorchNPU)
