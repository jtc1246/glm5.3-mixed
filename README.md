# glm5.3-mixed

GLM-5.3 (753B MoE) 的本地混合推理: 1x RTX 6000D (注意力/KV/共享专家/部分路由专家) + 4x Atlas 300I Duo 共 8x 310P3 (路由专家 W4A8 张量并行)。自研引擎, 不依赖推理框架。

当前状态: 端到端可用, **1M 上下文** (DSA top-2048 稀疏注意力 + fp8 KV, 全驻 GPU)。单流 decode 短 ctx **~29ms/token (34 tok/s)**, 256k 34ms (29 tok/s), 1M 46.5ms (21.5 tok/s); prefill 批量 (chunk 256, GPU tensor core + NPU fp16 mmad) **~150-160 tok/s**。数值逐层与 numpy 参考对照通过, DSA 选择与参考逐元素一致, 2.6k/20k 大海捞针通过 (详见 docs/allocation_and_quant.md §4.6 v10/v11)。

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
- `tests/` — 测试与压测 (仓库内路径由脚本自推导, 任意目录可运行; 权重仍需在 models/glm53_local): 数值对照 (test_layer 逐层, test_idx/test_dsa DSA, test_npu_pf NPU prefill, test_lmq8/test_repack 格式), 一致性/端到端 (test_prefill 批量 vs 逐 token, test_needle* 大海捞针, cmp_run 改动前后 logits 对照), 压测 (bench_ctx/bench_prof 长 ctx, bench_npu 单芯链路); 子目录为硬件微基准: `host_pin` (pinned/zero-copy), `npu_fanout` (多芯并发小拷贝/拥塞延迟)
- `research/` — 模型选型与格式调研的原始材料
- `vendor/` — gguf-py (官方 q4_K 解码) 与 compressed-tensors 解包参考; `llama.cpp/` 为浅 clone (不入库, 编译 libggml-base.so 供离线量化用: `git clone --depth 1 https://github.com/ggml-org/llama.cpp vendor/llama.cpp`)

## 权重

权重不在本仓库, 默认位于 `/root/local_llm/models/` (所有脚本/工具可用环境变量 `GLM_MODELS` 改权重根目录):

- `glm53_local/` — 引擎实际读取的纯二进制 (布局见 docs/local_format.md): `cuda/` 9 个文件 (q4_K 注意力等, 13GB) + `npu_experts/` 按层整合的专家 int4 (348GB) + `npu_packed/` 8 芯 W4A8 包 (378GB)
- 来源: 专家取自 bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ (int4 sym g128, GPTQ), 非专家取官方 zai-org/GLM-5.3 FP8 原值本地一次量化为 q4_K; tokenizer/chat 模板用官方原版

## 构建

```bash
cd src && ./compile.sh   # 需 CANN_HOME、conda env local_llm (nvcc)、系统 g++
```
