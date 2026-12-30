#!/usr/bin/env python3
# GLM-5.3 本地推理 CLI (里程碑1: GPU + 专家盘上流式): python -u glm_chat.py "问题" [--max-tokens N] [--temp T] [--raw] [--effort low|medium|high|max]
import os
import argparse, ctypes, sys, time
import numpy as np
import jinja2
from tokenizers import Tokenizer

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
VOCAB = 154880
EOS = {154820, 154827, 154829}

ap = argparse.ArgumentParser()
ap.add_argument('prompt')
ap.add_argument('--max-tokens', type=int, default=200)
ap.add_argument('--temp', type=float, default=0.0, help='0 为贪心')
ap.add_argument('--top-p', type=float, default=0.95)
ap.add_argument('--raw', action='store_true', help='不套 chat 模板, 纯补全')
ap.add_argument('--effort', default='medium')
args = ap.parse_args()

tok = Tokenizer.from_file(f'{MODEL}/tokenizer.json')
if args.raw:
    text = args.prompt
else:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
    tpl = env.from_string(open(f'{MODEL}/chat_template.jinja', encoding='utf-8').read())
    text = tpl.render(messages=[{'role': 'user', 'content': args.prompt}], add_generation_prompt=True, reasoning_effort=args.effort)
ids = tok.encode(text).ids
print(f'ℹ️ prompt {len(ids)} 个 token: {repr(text[:120])}', file=sys.stderr)

ROOT = os.path.dirname(os.path.abspath(__file__))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_reset()
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
t0 = time.time()
ids_c = np.array(ids, dtype=np.int32)
lib.glm_prefill(ids_c.ctypes.data_as(ctypes.c_void_p), len(ids), lp)  # chunk 批量 prefill
print(f'ℹ️ prefill {len(ids)} tok, {len(ids)/(time.time()-t0):.0f} tok/s', file=sys.stderr)
out_ids = []
printed = ''
t1 = time.time()
rng = np.random.default_rng(0)
for i in range(args.max_tokens):
    if args.temp <= 0:
        nxt = int(np.argmax(logits))
    else:
        l = logits / args.temp
        l -= l.max()
        p = np.exp(l)
        p /= p.sum()
        srt = np.argsort(-p)
        cum = np.cumsum(p[srt])
        keep = srt[:max(1, int(np.searchsorted(cum, args.top_p) + 1))]
        pk = p[keep] / p[keep].sum()
        nxt = int(rng.choice(keep, p=pk))
    if nxt in EOS:
        print(f'\n[EOS {nxt}]', file=sys.stderr)
        break
    out_ids.append(nxt)
    full = tok.decode(out_ids)
    safe = full[:-4] if len(full) > 4 else ''  # 扣住尾部 4 字符, 避免多字节 token 边界的半成品 "\ufffd" 被打出
    if safe.startswith(printed):
        sys.stdout.write(safe[len(printed):])
        sys.stdout.flush()
        printed = safe
    lib.glm_step(nxt, lp)
sys.stdout.write(tok.decode(out_ids)[len(printed):])
sys.stdout.flush()
print(f'\nℹ️ 生成 {len(out_ids)} tok, {(time.time()-t1)/max(1,len(out_ids))*1000:.0f}ms/tok', file=sys.stderr)
