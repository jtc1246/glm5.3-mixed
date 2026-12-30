# prefill 成本 vs ctx: glm_bench_pos 伪造已有上下文, 测各深度下一对 chunk (2048 token, 含错层流水) 的真实耗时
import ctypes
import os
import time

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
N = 2048
toks = (ctypes.c_int * N)(*([100] * N))
for pos in [0, 32768, 131072, 262144, 524288, 1000000]:
    lib.glm_bench_pos(pos)
    for i in range(2):  # 第 1 遍热身, 第 2 遍计时为准
        t0 = time.time()
        lib.glm_prefill(toks, N, None)
        dt = time.time() - t0
        print(f'ctx {pos + i * N:>8}: pair {dt * 1000:7.0f} ms ({N / dt:6.1f} tok/s)', flush=True)
print('完成')
