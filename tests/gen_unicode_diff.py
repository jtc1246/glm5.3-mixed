#!/usr/bin/env python3
# 生成 glm_tok_uni.py: 用 HF tokenizers 的正则引擎 (与官方预分词同一引擎) 逐码位探测 \p{L} / \p{N} / \s,
# 与 python unicodedata 的分类对比, 把不一致的码位固化成表, 消除 Unicode 版本差异 (unicodedata 15.1 vs regex 引擎更新)
# 探测方法: 候选字符用 \x00 隔开, Split(单字符 pattern, isolated) 后, 匹配的字符一定是长度 1 的独立片段 (\x00 不匹配三种类别)
import os, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizers import Regex, pre_tokenizers
import glm_tok

CHUNK = 65536


def probe(pattern): # 返回匹配该 pattern 的码位集合
    sp = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
    hit = set()
    cps = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    for i in range(0, len(cps), CHUNK):
        s = "\x00" + "\x00".join(chr(c) for c in cps[i:i + CHUNK]) + "\x00"
        for piece, _ in sp.pre_tokenize_str(s):
            if len(piece) == 1 and piece != "\x00":
                hit.add(ord(piece))
    return hit


sets = {k: probe(p) for k, p in [("L", r"\p{L}"), ("N", r"\p{N}"), ("W", r"\s")]}
assert ord("a") in sets["L"] and ord("3") in sets["N"] and ord(" ") in sets["W"] # 探测框架自检
for k, v in sets.items():
    print(f"ℹ️ {k}: 引擎共 {len(v)} 个码位")
diff = {} # 码位 -> 引擎分类 (L/N/W/O), 只记录与 unicodedata 基础分类 (不含差异表) 不同的
for c in range(0x110000):
    if 0xD800 <= c < 0xE000:
        continue
    eng = "L" if c in sets["L"] else "N" if c in sets["N"] else "W" if c in sets["W"] else "O"
    k = unicodedata.category(chr(c))[0]
    base = "W" if chr(c) in glm_tok.WS else (k if k in "LN" else "O")
    if eng != base:
        diff[c] = eng
print(f"ℹ️ 与 unicodedata 分类不同的码位: {len(diff)} 个")
runs = [] # (起, 止, 类), 连续同类压成区间
for c in sorted(diff):
    if runs and c == runs[-1][1] + 1 and diff[c] == runs[-1][2]:
        runs[-1] = (runs[-1][0], c, diff[c])
    else:
        runs.append((c, c, diff[c]))
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "glm_tok_uni.py")
with open(out, "w") as f:
    f.write("# 由 tests/gen_unicode_diff.py 生成, 勿手改: 预分词正则引擎 (HF tokenizers) 与 python unicodedata 分类不同的码位\n")
    f.write("# (码位起, 码位止, 引擎的类别 L/N/W/O), 引擎是更新的 Unicode 版本, 以引擎为准\n")
    f.write(f"RUNS = {runs!r}\n")
print(f"✅ 已写 {out}: {len(runs)} 个区间")
