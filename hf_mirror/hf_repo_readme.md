# GLM-5.3 glm53_local (W4A8 NPU + q4_K CUDA 混合推理引擎权重)

[glm5.3-mixed](https://github.com/jtc1246/glm5.3-mixed) 推理引擎 (RTX 6000D + 8x Ascend 310P) 直接读取的纯二进制权重, 布局见该仓库 docs/local_format.md。

本仓库全部权重文件由 glm5.3-mixed commit [`{GIT_COMMIT}`](https://github.com/jtc1246/glm5.3-mixed/tree/{GIT_COMMIT}) 的 `hf_mirror/` 目录 (hf_mirror_npu_experts.py + hf_mirror_cuda.sh, 依赖已全部入库) 从下述源仓库流式生成并逐字节校验, 可无状态复跑。

## 内容与来源

- `npu_experts/layer_03..77.bin` — 75 个 MoE 层各 256 个路由专家的 int4 sym g128 权重 (packed i32 + scale bf16), 逐字节取自
  [bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ](https://huggingface.co/bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ)
  commit `293ac4ef12822ec510c2bf8eadf8a875fa5d9c52` 的对应张量按固定顺序拼接 (零数值变换), 顺序: [gate|up|down 的 weight_packed] 后接 [同序 weight_scale], 各段内按专家 0..255 平铺
- `cuda/` — 非专家部分 9 个文件: attn/shared/dense 为 ggml q4_K (由官方 [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) commit `ba32f8c19c8738e2c57c71798c601d477a7bf844` 的 FP8 原值量化, 用入库的 libggml-base.so, llama.cpp `b80ec40d` 编译产物), embed/lm_head 为 bf16→fp16 (无损, 次正规微值舍入 ≤2.98e-8), norms/gate/indexer 为 f32/fp8 原值

## 校验

- `glm53_local_manifest.json` — 全部 84 个文件的大小与 sha256; 每个文件的 HF LFS oid (即 sha256) 与清单一致
- `mirror.log` — 生成时的完整日志: 所有输入 (index.json、各分片头部、每个张量实际使用的字节段) 与每个输出文件的 sha256, 可逐条对照
