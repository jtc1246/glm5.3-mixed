---
license: other
license_name: glm-5.3
license_link: https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE
base_model:
- gpustack/GLM-5.3-W4A8
tags:
- quantized
- compressed-tensors
- glm
- experimental
---
# GLM-5.3 mixed W4 candidate v1

Complete candidate checkpoint for the custom GLM-5.3 runtime. All parent
files, including routed-expert W4/G128 codes/scales and original metadata, are
preserved byte-for-byte from `gpustack/GLM-5.3-W4A8@f6d1e50d43edb5fb3f3141f19fc691511a50756c`. The original parent
model card and license are retained. This is not a newly GPTQ-calibrated expert
checkpoint, and arbitrary Transformers/GPU W4 attention loading is not qualified.

The `attention-w4/` companion quantizes Q-a, Q-b and O across all 78 layers:
234 matrices, signed narrow INT4 [-7,7], offset-binary packed INT32 storage and
true FP32 per-output-channel scales over full logical K. Native activations
use A8; INT32 dots rescale in FP32, TP partials round to BF16 and reduce through
ordered FP32 sums. Other attention tensors retain the parent representation.

Use the existing native loader on the complete downloaded directory, with
`additional_config.glm53.attention_weight_bits=4` and DP8/TP4. The default
BF16-attention mode still reads the preserved parent tensors. Cache INT4/G64 is
a separate runtime policy, with BF16 RoPE/indexer keys; it is not an offline
weight tensor. Prefill/decode share the normal scheduler-owned paged KV cache.

Calibration: the same 48 chat prompts and 16 disjoint heldout prompts, capped at
512 rendered tokens; 1536 calibration and 512 sampled heldout rows per matrix.
Full-Hessian GPTQ uses activation importance and weighted clipping. Damping and
persistent channel-scale refitting are chosen on the calibration-only tuning
quarter, then refitted on all calibration rows. Heldout observations do not enter
selection. Inputs follow the BF16-attention trajectory with unchanged parent
experts and native INT4 KV. No new corpus or quantized-trajectory recalibration
is claimed. Builder hashes, recipe, contract and exact evaluation source are
included; raw activation captures and credentials are excluded.

The assembled bank ran on all 32 v6e chips with identical rank results, comparing
BF16 attention against W4 attention with the same experts and INT4 KV:

| Heldout metric | Result |
| --- | --- |
| Scored next-token predictions | 8118 |
| Reference NLL (nats/token) | 1.8952646 |
| W4 NLL | 1.8867090 |
| NLL delta | -0.0085556 |
| Reference-to-W4 KL | 0.1540096 |
| Top-one agreement | 89.6773% |

There was no aggregate NLL increase on this small heldout set. This does not
establish a statistically reliable quality improvement. The worst prompt NLL
delta was +0.0725 nats/token. **Production quality remains unqualified:** free
generation, task accuracy, long-context quality and loaded serving performance
are separate gates. The serving contract permits 262144 total tokens; this
512-token evaluation does not qualify that context length. No public serving
admission is changed by publication.