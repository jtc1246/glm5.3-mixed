# glm5.3-mixed

GLM-5.3 (753B MoE) 的本地混合推理: 1x RTX 6000D (注意力/KV/共享专家/部分路由专家) + 4x Atlas 300I Duo 共 8x 310P3 (路由专家 W4A8 张量并行)。自研引擎, 不依赖推理框架。

当前状态: 端到端可用, **1M 上下文** (DSA top-2048 稀疏注意力 + Q8_0 KV, 全驻 GPU)。单流 decode 短 ctx **~30ms/token (33 tok/s)**, 256k 35.8ms (28 tok/s), 1M 48.1ms (20.8 tok/s); prefill 批量 (chunk 1024, GPU tensor core gemm + NPU **W4A8** 两阶段批量 i8xi8 mmad 无修正项, 与 decode 量化语义数学恒等) **~175-210 tok/s** (20k 稳态 175)。数值逐层与 numpy 参考对照通过, DSA 选择与参考逐元素一致, 2.6k/20k 大海捞针通过 (详见 docs/allocation_and_quant.md §4.6 v10-v14)。

## 用法

```bash
source $CANN_HOME/set_env.sh   # 必须, 否则 dlopen libacl_rt.so 失败
python -u glm_chat.py "你的问题" --max-tokens 200 [--effort low|medium|high|max] [--temp 0.7] [--raw]
```

环境变量: `GLM_NPU=0` 回退纯 GPU + 专家盘上流式 (慢, A/B 用); `GLM_PROF=1/2` 输出每 token 相位分解。

## 目录

- `docs/` — 设计文档: `allocation_and_quant.md` (分配/量化/KV/时间预算/实测进度), `local_format.md` (纯二进制权重布局规范)
- `src/` — 引擎源码 (扁平): `glm.cpp` (host 主体) + `kernels.cu` (CUDA) + `kernels_glm_npu.cpp` (Ascend C) + `npu.h` (8 芯调度) + `cu.h` + `repack_npu.cpp` (离线 repack 到 310P W4A8 布局); `compile.sh` 一键编译出 `libglm.so`
- `scripts/` — 权重管线: HF 范围下载、fp8→q4_K 转换、专家整合、纯二进制导出、显存预算计算器
- `tests/` — 保留的长期测试 (仓库内路径自推导, 任意目录可运行; 权重根目录用 GLM_MODELS): test_layer (逐层数值对照 vs numpy), test_prefill (批量 prefill vs 逐 token 一致性), test_needle (大海捞针端到端, 参数为目标 ctx), test_repack (npu_packed 固化格式校验), cmp_run (改动前后 logits 对照工具), bench_ctx (各 ctx decode 压测), fp8_ref (e4m3 numpy 参考实现)
- `vendor/` — gguf-py (官方 q4_K 解码) 与 compressed-tensors 解包参考; `llama.cpp/` 为浅 clone (不入库, 编译 libggml-base.so 供离线量化用: `git clone --depth 1 https://github.com/ggml-org/llama.cpp vendor/llama.cpp`)

## 权重

权重不在本仓库, 默认位于 `/root/local_llm/models/` (所有脚本/工具可用环境变量 `GLM_MODELS` 改权重根目录):

- `glm53_local/` — 引擎实际读取的纯二进制 (布局见 docs/local_format.md): `cuda/` 9 个文件 (q4_K 注意力等, 13GB) + `npu_experts/` 按层整合的专家 int4 (348GB) + `npu_packed/` 8 芯 W4A8 包 (378GB)
- 来源: 专家取自 bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ (int4 sym g128, GPTQ), 非专家取官方 zai-org/GLM-5.3 FP8 原值本地一次量化为 q4_K; tokenizer/chat 模板用官方原版

## 构建

```bash
cd src && ./compile.sh   # 需 CANN_HOME、conda env local_llm (nvcc)、系统 g++
```
