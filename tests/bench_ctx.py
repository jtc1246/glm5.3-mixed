# 长 ctx decode 压测: GLM_CTX=1048576 全量分配 + glm_bench_pos 伪造上下文, 测各 ctx 的真实 decode 单价
import os
import ctypes, sys, time
import numpy as np

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
VOCAB = 154880
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
for pos in [1024, 4096, 32768, 131072, 262144, 524288, 1000000]:
    lib.glm_bench_pos(pos)
    for _ in range(8):
        lib.glm_step(1000, lp)  # 热身
    t0 = time.time()
    n = 32
    for _ in range(n):
        lib.glm_step(1000, lp)
    dt = (time.time() - t0) / n * 1000
    print(f'ctx {pos:>8}: {dt:6.2f} ms/tok ({1000/dt:5.1f} tok/s)')
print('完成')
