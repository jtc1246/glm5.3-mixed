# 固定 T 和总路由分配数, 改变激活专家数, 测量 NPU 每专家固定成本
import ctypes
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(f'{MODELS}/glm53_local'.encode()), 0)
T, D, NSLOT = 1024, 6144, 244
rng = np.random.default_rng(7)
x = rng.integers(-127, 128, (T, D), dtype=np.int8)
aux = np.full((T, 48), 0.01, dtype=np.float32)
wrt = np.full(T * 8 + 8, 0.1, dtype=np.float32)
y = np.zeros((T, D), dtype=np.float32)

def run(ne, repeat=3, abl=0):
    counts = np.full(ne, T * 8 // ne, dtype=np.int32)
    counts[:T * 8 % ne] += 1
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    etab = np.zeros((NSLOT, 2), dtype=np.int32)
    etab[:ne, 0], etab[:ne, 1] = counts, offsets[:-1]
    tix = np.zeros(T * 8 + 8, dtype=np.int32)
    tix[:T * 8] = np.arange(T * 8) % T  # 每 token 恰好 8 个分配 (与真实路由约束一致, rout 反查表要求 <=8)
    args = (0, abl << 8, T, x.ctypes.data_as(ctypes.c_void_p), aux.ctypes.data_as(ctypes.c_void_p),  # moe 高位 = 相位 ablation 掩码 (kernel 内解码)
            etab.ctypes.data_as(ctypes.c_void_p), tix.ctypes.data_as(ctypes.c_void_p),
            wrt.ctypes.data_as(ctypes.c_void_p), y.ctypes.data_as(ctypes.c_void_p))
    for i in range(repeat):
        print(f'🔍 激活专家 {ne}, 每专家 {counts.min()}..{counts.max()} token, 总分配 {offsets[-1]}, abl={abl}, 第 {i + 1} 次', file=__import__('sys').stderr, flush=True)
        lib.glm_npu_pf_dbg(*args)
    if os.environ.get('PF_DUMP'):
        y.tofile(os.environ['PF_DUMP'] + (f'.{abl}' if ',' in os.environ.get('PF_ABL', '') else ''))
    if os.environ.get('PF_REF'):  # 每次 run 后与参考 dump 逐位对比 (竞态压测用)
        ref = np.fromfile(os.environ['PF_REF'], dtype=np.float32).reshape(y.shape)
        d = int((y != ref).sum())
        print(f"{'✅' if d == 0 else '❌'} vs 参考 diff 元素 {d}", file=__import__('sys').stderr, flush=True)

if os.environ.get('PF_DUMP'):
    abls = os.environ.get('PF_ABL', '0')
    for a in abls.split(','):  # 多掩码一次进程各出一个 dump (后缀 .掩码)
        run(244, 1, int(a, 0))
elif os.environ.get('PF_ABL'):  # 一次进程内扫多个 ablation 掩码 (配合 GLM_PF_TIME 看 gu/down 分段)
    run(244, 1)
    for a in os.environ['PF_ABL'].split(','):
        run(244, 2, int(a, 0))
else:
    run(8, 1)
    for ne in (244, 32, 8):
        run(ne)
os._exit(0)  # NPU 常驻自旋线程会卡住正常退出
