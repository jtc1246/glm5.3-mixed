# lm_head int8 分组粒度误差实测: fp16 原值 vs int8 g128/g32/g16 (对称 RTN), 权重误差 + 模拟 logits 误差
import os
import numpy as np

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录  # 权重根目录 (环境变量可覆盖)
PATH = f'{LOCAL}/cuda/lm_head.fp16.bin'
VOCAB, D = 154880, 6144
rng = np.random.default_rng(7)
rows = np.sort(rng.choice(VOCAB, 4096, replace=False))
w = np.memmap(PATH, dtype=np.float16, mode='r', shape=(VOCAB, D))
ws = w[rows].astype(np.float32)  # (4096, 6144)
x = rng.standard_normal((D, 64)).astype(np.float32)  # 模拟 64 个隐状态方向
y_ref = ws @ x  # (4096, 64)
for g in [128, 32, 16]:
    v = ws.reshape(len(rows), D // g, g)
    amax = np.maximum(np.abs(v).max(axis=2, keepdims=True), 1e-30)  # (n, D/g, 1)
    q = np.rint(v * (127.0 / amax)).astype(np.int8)
    wq = (q.astype(np.float32) * (amax / 127.0)).reshape(len(rows), D)
    werr = np.abs(wq - ws).mean() / np.abs(ws).mean()
    y = wq @ x
    yerr = np.abs(y - y_ref).mean() / np.abs(y_ref).mean()
    ymax = np.abs(y - y_ref).max()
    print(f'g{g:3d}: 权重平均相对误差 {werr:.3e}, logits 平均相对误差 {yerr:.3e}, logits 最大绝对差 {ymax:.4f} (ref 幅度 ~{np.abs(y_ref).mean():.2f})')
