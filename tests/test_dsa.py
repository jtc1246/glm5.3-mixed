# DSA 打分 + top-2048 选择对照: 引擎喂 2200 token (只跑前 7 层, 最后的 indexer 层是 layer 6 = slot 3),
# 最后一步 ctx>2048 触发打分; numpy 用引擎导出的 k cache / q / w32 重算分数 (容差), 并从引擎分数精确复算 topk (逐元素一致)
import os
import ctypes, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
sys.path.insert(0, f'{ROOT}/tests')
import fp8_ref as fp8

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
N, NL, SLOT, TOPSEL = 2200, 7, 3, 2048
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_reset()
rng = np.random.default_rng(42)
tokens = rng.integers(1000, 100000, N)
xe = np.zeros(6144, dtype=np.float32)
t0 = time.time()
for i, t in enumerate(tokens):
    lib.glm_dbg_step(int(t), NL, xe.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
print(f'ℹ️ {N} token x {NL} 层: {time.time()-t0:.1f}s', file=sys.stderr)
qh = np.zeros(4096, dtype=np.uint16)
w32 = np.zeros(32, dtype=np.float32)
scores = np.zeros(N, dtype=np.float32)
sel = np.zeros(TOPSEL, dtype=np.int32)
st = np.zeros(8, dtype=np.uint32)
lib.glm_dbg_dsa(qh.ctypes.data_as(ctypes.c_void_p), w32.ctypes.data_as(ctypes.c_void_p), scores.ctypes.data_as(ctypes.c_void_p), N, sel.ctypes.data_as(ctypes.c_void_p), st.ctypes.data_as(ctypes.c_void_p))
kc = np.zeros(N * 128, dtype=np.uint8)
lib.glm_dbg_idxcache(SLOT, 0, N, kc.ctypes.data_as(ctypes.c_void_p))
# 1. 分数对照 (numpy f32 vs 引擎 fp16 内积, 容差)
k = fp8.decode(kc).reshape(N, 128)
q = qh.view(np.float16).astype(np.float32).reshape(32, 128)
dots = (q @ k.T) * (128 ** -0.5)  # [32, N]
ref = w32 @ np.maximum(dots, 0.0)  # [N]
denom = max(np.abs(ref).max(), 1e-9)
err = np.abs(ref - scores).max() / denom
print(f'分数: 引擎 vs numpy 最大相对误差 {err:.3e} {"✅" if err < 2e-2 else "❌"} (分数范围 [{ref.min():.3f}, {ref.max():.3f}])')
# 2. topk 精确对照 (从引擎分数出发, 复刻 radix select 的 tie 规则: >阈值 按 t 升序, ==阈值 按 t 升序取前 need_eq)
key = scores.view(np.uint32)
key = np.where(key >> 31, ~key, key | 0x80000000).astype(np.uint32)
order = np.sort(key)[::-1]
thr = order[TOPSEL - 1]
gt_idx = np.where(key > thr)[0]
eq_idx = np.where(key == thr)[0][:TOPSEL - len(gt_idx)]
ref_sel = np.concatenate([gt_idx, eq_idx]).astype(np.int32)
same = int((ref_sel == sel).sum())
print(f'topk: 阈值 key {thr:#x} (引擎 {st[0]:#x}), gt {len(gt_idx)} (引擎 {st[4]}), 逐元素一致 {same}/{TOPSEL} {"✅" if same == TOPSEL else "❌"}')
if same != TOPSEL:
    bad = np.where(ref_sel != sel)[0][:10]
    print('  不一致位置:', bad, 'ref:', ref_sel[bad], 'eng:', sel[bad])
# 3. 自检: 选择集合确实是分数最高的 2048 个
smin_sel = scores[sel].min()
n_above = int((scores > smin_sel).sum())
print(f'选中最低分 {smin_sel:.4f}, 高于它的共 {n_above} 个 (应 <= 2048) {"✅" if n_above <= TOPSEL else "❌"}')
print('完成')
