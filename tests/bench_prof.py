# 单点 ctx 相位分解: GLM_PROF=2 GLM_GRAPH=0 下跑若干步, 看 attn 细分里哪段随 ctx 涨
import ctypes, os, sys
import numpy as np

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
pos = int(sys.argv[1]) if len(sys.argv) > 1 else 1000000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
logits = np.zeros(154880, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
lib.glm_bench_pos(pos)
for i in range(33):
    lib.glm_step(1000, lp)
print('完成', file=sys.stderr)
