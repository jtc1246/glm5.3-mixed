#!/usr/bin/env python3
# KV 格式/DSA 改动的端到端对照工具: 固定 prompt 贪心生成, 每步 logits 存 npz, 两次运行间用 cmp 模式比较
# 用法: python -u cmp_run.py save <输出.npz> [--steps N] / python -u cmp_run.py cmp <a.npz> <b.npz>
import os
import argparse, ctypes, sys, time
import numpy as np
from tokenizers import Tokenizer

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
VOCAB = 154880
PROMPT = '请用中文详细介绍一下快速排序算法的原理、复杂度和一个 C 语言实现。'

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=['save', 'cmp'])
ap.add_argument('paths', nargs='+')
ap.add_argument('--steps', type=int, default=64)
args = ap.parse_args()

if args.mode == 'cmp':
    a, b = np.load(args.paths[0]), np.load(args.paths[1])
    la, lb = a['logits'], b['logits']
    n = min(len(la), len(lb))
    same_tok = int((a['tokens'][:n] == b['tokens'][:n]).sum())
    kls = []
    for i in range(n):
        pa = la[i] - la[i].max(); pa = np.exp(pa); pa /= pa.sum()
        pb = lb[i] - lb[i].max(); pb = np.exp(pb); pb /= pb.sum()
        kls.append(float((pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))).sum()))
    top1 = int(sum(int(np.argmax(la[i]) == np.argmax(lb[i])) for i in range(n)))
    print(f'ℹ️ 对照 {n} 步: 生成 token 一致 {same_tok}/{n}, top1 一致 {top1}/{n}, KL 均值 {np.mean(kls):.3e} 最大 {np.max(kls):.3e}')
    sys.exit(0)

tok = Tokenizer.from_file(f'{MODEL}/tokenizer.json')
import jinja2
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
tpl = env.from_string(open(f'{MODEL}/chat_template.jinja', encoding='utf-8').read())
text = tpl.render(messages=[{'role': 'user', 'content': PROMPT}], add_generation_prompt=True, reasoning_effort='low')
ids = tok.encode(text).ids
print(f'ℹ️ prompt {len(ids)} 个 token', file=sys.stderr)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根 (脚本可在任意位置运行)
lib = ctypes.CDLL(f'{ROOT}/src/cmake_build/libglm.so')
lib.glm_init(ctypes.c_char_p(LOCAL.encode()), 0)
lib.glm_reset()
logits = np.zeros(VOCAB, dtype=np.float32)
lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
for i, t in enumerate(ids):
    lib.glm_step(t, lp if i == len(ids) - 1 else None)
all_logits, out_ids = [logits.copy()], []
t0 = time.time()
for i in range(args.steps):
    nxt = int(np.argmax(logits))
    out_ids.append(nxt)
    lib.glm_step(nxt, lp)
    all_logits.append(logits.copy())
dt = (time.time() - t0) / args.steps * 1000
np.savez_compressed(args.paths[0], tokens=np.array(out_ids, dtype=np.int32), logits=np.stack(all_logits).astype(np.float32))
print(f'ℹ️ {dt:.1f}ms/tok, 生成: {tok.decode(out_ids)!r}', file=sys.stderr)
print(f'✅ 已存 {args.paths[0]}', file=sys.stderr)
