# glm_prefill (chunk 批量) vs glm_step (逐 token) 一致性: logits 对照 + 贪心续写对照 + KV 行对照 + 长 ctx 捞针
import os
import ctypes, sys, time
import numpy as np
from tokenizers import Tokenizer

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
VOCAB = 154880
EOS = {154820, 154827, 154829}
tok = Tokenizer.from_file(f'{MODEL}/tokenizer.json')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

def gen(nstep):
    out = []
    for _ in range(nstep):
        nxt = int(np.argmax(logits))
        out.append(nxt)
        lib.glm_step(nxt, lp)
    return out

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def run_pair(name, ids, nstep):
    ids_c = np.array(ids, dtype=np.int32)
    # A: 逐 token
    lib.glm_reset()
    t0 = time.time()
    for i, t in enumerate(ids):
        lib.glm_step(t, lp if i == len(ids) - 1 else None)
    seq_ms = (time.time() - t0) / len(ids) * 1000
    la = logits.copy()
    outa = gen(nstep)
    kva = np.zeros(612, dtype=np.uint8)  # Q8_0 行: [576 量化值][36 scale]
    lib.glm_dbg_kvrow(40, len(ids) // 2, kva.ctypes.data_as(ctypes.c_void_p))
    # B: 批量 prefill
    lib.glm_reset()
    t0 = time.time()
    lib.glm_prefill(ids_c.ctypes.data_as(ctypes.c_void_p), len(ids), lp)
    pf_ms = (time.time() - t0) / len(ids) * 1000
    lb = logits.copy()
    outb = gen(nstep)
    kvb = np.zeros(612, dtype=np.uint8)
    lib.glm_dbg_kvrow(40, len(ids) // 2, kvb.ctypes.data_as(ctypes.c_void_p))
    pa, pb = softmax(la), softmax(lb)
    kl = float((pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))).sum())
    same = sum(int(a == b) for a, b in zip(outa, outb))
    kvdiff = int((kva != kvb).sum())
    print(f'{name}: 逐token {seq_ms:.1f}ms/tok vs 批量 {pf_ms:.1f}ms/tok ({seq_ms/pf_ms:.1f}x); '
          f'logits top1 {"一致" if np.argmax(la) == np.argmax(lb) else "不一致"}, KL {kl:.3e}; 续写一致 {same}/{nstep}; KV 行字节差 {kvdiff}/612')
    print(f'  A: {tok.decode(outa)[:80]!r}')
    print(f'  B: {tok.decode(outb)[:80]!r}')
    return outb

text = '请详细介绍快速排序、归并排序和堆排序这三种排序算法的原理和复杂度, 并比较它们的优劣。' * 12
ids = tok.encode(text).ids
run_pair(f'短 prompt ({len(ids)} tok)', ids, 24)
FILLER = ('快速排序是一种高效的排序算法, 它采用分治的策略把一个序列分为较小和较大的两个子序列, 然后递归地排序两个子序列。'
          '归并排序是建立在归并操作上的一种有效的排序算法, 该算法是采用分治法的一个非常典型的应用。')
NEEDLE = '顺便记一下, 我家保险箱的密码是 73418596, 这个很重要。'
Q = '\n\n在前面的长文本里我提到过我家保险箱的密码, 请直接告诉我密码是多少? 直接给数字。'
long_text = FILLER * 6 + NEEDLE + FILLER * 40 + Q
lids = tok.encode(long_text).ids
print(f'长 prompt {len(lids)} tok (跨 2048, prefill 内触发 DSA)', file=sys.stderr)
outb = run_pair(f'长 prompt ({len(lids)} tok)', lids, 32)
print('✅ 长 ctx 捞到针' if '73418596' in tok.decode(outb) else '❌ 长 ctx 没捞到针')
print('完成')
