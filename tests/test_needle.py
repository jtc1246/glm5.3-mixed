# 大规模捞针: 批量 prefill 到 ~20k ctx (针在深处), DSA 全程激活, 验证长上下文端到端 + 速度
import os
import ctypes, sys, time
import numpy as np
import jinja2
from tokenizers import Tokenizer

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
VOCAB = 154880
EOS = {154820, 154827, 154829}
N_TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
FILLER = ('快速排序是一种高效的排序算法, 它采用分治的策略把一个序列分为较小和较大的两个子序列, 然后递归地排序两个子序列。'
          '归并排序是建立在归并操作上的一种有效的排序算法, 该算法是采用分治法的一个非常典型的应用。'
          '动态规划通过把原问题分解为相对简单的子问题的方式求解复杂问题, 常用于有重叠子问题和最优子结构性质的问题。')
NEEDLE = '插一句不相关的: 我家后院埋了一只蓝色的陶瓷乌龟, 编号是 58214673。'
Q = '前面的长文本里提到过埋在后院的东西和它的编号, 请直接说出是什么东西、编号多少?'

tok = Tokenizer.from_file(f'{MODEL}/tokenizer.json')
unit = len(tok.encode(FILLER).ids)
n_units = max(1, N_TARGET // unit)
body = FILLER * (n_units // 4) + NEEDLE + FILLER * (n_units - n_units // 4)
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
tpl = env.from_string(open(f'{MODEL}/chat_template.jinja', encoding='utf-8').read())
text = tpl.render(messages=[{'role': 'user', 'content': body + '\n\n' + Q}], add_generation_prompt=True, reasoning_effort='low')
ids = tok.encode(text).ids
print(f'ℹ️ prompt {len(ids)} 个 token, 针在约 1/4 处', file=sys.stderr)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_reset()
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
ids_c = np.array(ids, dtype=np.int32)
t0 = time.time()
lib.glm_prefill(ids_c.ctypes.data_as(ctypes.c_void_p), len(ids), lp)
print(f'ℹ️ prefill {len(ids)} tok 用时 {time.time()-t0:.1f}s ({len(ids)/(time.time()-t0):.0f} tok/s)', file=sys.stderr)
out_ids = []
t1 = time.time()
for i in range(96):
    nxt = int(np.argmax(logits))
    if nxt in EOS: break
    out_ids.append(nxt)
    lib.glm_step(nxt, lp)
ans = tok.decode(out_ids)
print(f'ℹ️ decode {(time.time()-t1)/max(1,len(out_ids))*1000:.1f}ms/tok @ctx~{len(ids)}', file=sys.stderr)
print(ans)
ok = '58214673' in ans and ('乌龟' in ans)
print('✅ 捞到针 (物品+编号)' if ok else ('⚠️ 部分捞到' if '58214673' in ans else '❌ 没捞到'), file=sys.stderr)
