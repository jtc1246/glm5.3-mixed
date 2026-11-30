# DSA 端到端验证: 长 ctx (>2048) 大海捞针 + 贪心生成; 输出写 stdout, 配合 GLM_GRAPH=0/1 两次运行对照
import os
import ctypes, sys, time
import numpy as np
import jinja2
from tokenizers import Tokenizer

MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
LOCAL = f'{MODELS}/glm53_local'
MODEL = f'{MODELS}/glm53_pollard_gptq'
VOCAB = 154880
EOS = {154820, 154827, 154829}
FILLER = ('快速排序是一种高效的排序算法, 它采用分治的策略把一个序列分为较小和较大的两个子序列, 然后递归地排序两个子序列。'
          '归并排序是建立在归并操作上的一种有效的排序算法, 该算法是采用分治法的一个非常典型的应用。'
          '堆排序是指利用堆这种数据结构所设计的一种排序算法, 堆是一个近似完全二叉树的结构。')
NEEDLE = '顺便记一下, 我家保险箱的密码是 73418596, 这个很重要。'
QUESTION = '在前面的长文本里我提到过我家保险箱的密码, 请直接告诉我密码是多少?'

tok = Tokenizer.from_file(f'{MODEL}/tokenizer.json')
body = FILLER * 4 + NEEDLE + FILLER * 26
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
tpl = env.from_string(open(f'{MODEL}/chat_template.jinja', encoding='utf-8').read())
text = tpl.render(messages=[{'role': 'user', 'content': body + '\n\n' + QUESTION}], add_generation_prompt=True, reasoning_effort='low')
ids = tok.encode(text).ids
print(f'ℹ️ prompt {len(ids)} 个 token (needle 在前约 1/8 处)', file=sys.stderr)
assert len(ids) > 2300, '上下文必须超过 2048 才能触发 DSA'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_reset()
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
t0 = time.time()
for i, t in enumerate(ids):
    lib.glm_step(t, lp if i == len(ids) - 1 else None)
print(f'ℹ️ prefill {len(ids)} tok, {(time.time()-t0)/len(ids)*1000:.1f}ms/tok', file=sys.stderr)
out_ids = []
t1 = time.time()
for i in range(80):
    nxt = int(np.argmax(logits))
    if nxt in EOS: break
    out_ids.append(nxt)
    lib.glm_step(nxt, lp)
dt = (time.time() - t1) / max(1, len(out_ids)) * 1000
ans = tok.decode(out_ids)
print(f'ℹ️ decode {dt:.1f}ms/tok @ctx~{len(ids)}', file=sys.stderr)
print(ans)
print(f'{"✅ 捞到针" if "73418596" in ans else "❌ 没捞到针"}', file=sys.stderr)
