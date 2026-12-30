#!/usr/bin/env python3
# glm_tok (自己实现) vs HF tokenizers (参照): encode 逐 token 相同 (HF 用去掉 added token 的同一 tokenizer.json, 即纯文本分词), decode 相同; 再测速度
import os, sys, json, time, random, unicodedata
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # 仓库根
from tokenizers import Tokenizer
import glm_tok

MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
PATH = f"{MODEL}/tokenizer.json"
t0 = time.time()
glm_tok.load(PATH)
print(f"ℹ️ glm_tok.load {time.time() - t0:.2f}s", flush=True)
j = json.load(open(PATH))
full = Tokenizer.from_str(json.dumps(j))
j["added_tokens"] = []
ref = Tokenizer.from_str(json.dumps(j))
fails = 0


def chk(s, tag):
    global fails
    a, b = glm_tok.encode(s), ref.encode(s, add_special_tokens=False).ids
    if a != b:
        fails += 1
        if fails <= 15:
            k = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
            print(f"❌ {tag}: 第 {k} 个不同, 自己 {[glm_tok.decode([x]) for x in a[max(0, k - 2):k + 3]]} / 参照 {[glm_tok.decode([x]) for x in b[max(0, k - 2):k + 3]]}, 上下文 {s[max(0, len(glm_tok.decode(a[:k])) - 10):len(glm_tok.decode(a[:k])) + 10]!r}", flush=True)
    return len(b)


def load_chat(path): # Open WebUI 导出里的全部文本 (含思考)
    c = json.load(open(path))[0]["chat"]
    out = [c.get("system") or ""]
    for m in c["history"]["messages"].values():
        out.append(m.get("content") or "")
        for o in m.get("output") or []:
            for x in o.get("content") or []:
                if isinstance(x, dict) and isinstance(x.get("text"), str):
                    out.append(x["text"])
    return [t for t in out if t]


texts = []
for f in ["/root/local_llm/chats/chat-export-1794399975747.json", "/root/local_llm/chats/chat-export-1794399992529.json"]: # 本人本机的聊天导出 (未入库), 不存在则跳过, 其余真实文本用仓库自身文件
    if os.path.isfile(f):
        texts += load_chat(f)
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for root, _, fs in os.walk(repo):
    if "cmake_build" in root or ".git" in root:
        continue
    for f in fs:
        if f.endswith((".py", ".md", ".cpp", ".h", ".cu", ".txt", ".sh", ".json", ".jinja")):
            texts.append(open(os.path.join(root, f), errors="replace").read())
texts.append(open(f"{MODEL}/chat_template.jinja").read())
n = sum(chk(s, f"真实文本 {k}") for k, s in enumerate(texts))
print(f"{'✅' if not fails else '❌'} 真实文本 {len(texts)} 段, {n} tokens, 失败 {fails}", flush=True)

rng = random.Random(0)
cats = {}
for c in range(0x110000):
    if 0xD800 <= c < 0xE000:
        continue
    cats.setdefault(unicodedata.category(chr(c)), []).append(chr(c))
pool = [x for v in cats.values() for x in rng.sample(v, min(len(v), 300))]
edge = list(" \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0  ​    　﻿") + ["'s", "'S", "'ſ", "'re", "'RE", "'Re", "'ll", "'LL", "'ve", "'d", "'D", "'m", "'t", "'K", "'K", "'ß", "'İ", "''", "'", "é", "́", "ä́", "한ᅡ", "가", "ﬁ", "Å", "Ω", "１２３", "٣", "٣٤٥٦", "Ⅻ", "😀", "👨‍👩‍👧", "🇨🇳", "\r\n", "\n\n\n", "  \n ", " \t\n", "x  y", "x \ty", " !", " !!\n\n", "!\r\n\r\n", "中文。", "abc123", "1234567", "12345678901", " 1", " 123", "3.14159", "2026年12月2日", "áb", "é̂f"]
fails0, cnt = fails, 0
for t in range(20000):
    s = "".join(rng.choice(edge if rng.random() < 0.5 else pool) for _ in range(rng.randint(1, 40)))
    cnt += chk(s, f"随机 {t}")
print(f"{'✅' if fails == fails0 else '❌'} 随机 20000 段 ({cnt} tokens, 每个 Unicode 类别取样 + 边界字符), 失败 {fails - fails0}", flush=True)
fails0 = fails
for c in range(0x110000): # 每个码位单独 / 前后带空格和字母和数字
    if 0xD800 <= c < 0xE000:
        continue
    chk(chr(c), f"码位 U+{c:04X}")
    chk(" " + chr(chr(c).isspace() and 0x61 or c) + chr(c) + "a1\n", f"码位上下文 U+{c:04X}")
print(f"{'✅' if fails == fails0 else '❌'} 全部码位 (单独 + 上下文), 失败 {fails - fails0}", flush=True)

fails0 = fails
for t in range(3000): # decode: 随机 id (含控制 token、拆开的多字节字符)
    ids = [rng.randrange(154856) for _ in range(rng.randint(1, 30))]
    if glm_tok.decode(ids) != full.decode(ids, skip_special_tokens=False):
        fails += 1
print(f"{'✅' if fails == fails0 else '❌'} decode 3000 组随机 id 与参照相同, 失败 {fails - fails0}", flush=True)

big = "\n".join(texts)[:400000]
glm_tok.G_cache.clear()
t0 = time.time(); a = glm_tok.encode(big); t1 = time.time(); a2 = glm_tok.encode(big); t2 = time.time()
r = ref.encode(big, add_special_tokens=False).ids; t3 = time.time()
print(f"ℹ️ 速度: {len(a)} tokens, 自己 无缓存 {t1 - t0:.2f}s / 有缓存 {t2 - t1:.2f}s, HF {t3 - t2:.2f}s, 结果{'相同' if a == r else '不同'}", flush=True)
print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
