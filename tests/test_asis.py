#!/usr/bin/env python3
# as-is 验证 (不需要引擎): 模型输出和用户输入全部原样, 无 strip / 无补换行 / 不丢字节
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glm_tok
import glm
import server

MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
glm_tok.load(f"{MODEL}/tokenizer.json")
C = glm_tok.CTL
fails = 0


def chk(name, ok):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name}", flush=True)


# 1. Decoder: </think> 前后模型生成的换行/空白全部保留, </think> 和停止 token 本身不进文本
reasoning_text = "\n想一下。\n\n" # 模型生成的思考 (带首尾换行)
content_text = "\n\n  答案。 \n" # 模型生成的正文 (带首尾空白)
toks = glm_tok.encode(reasoning_text) + [glm.THINK_END] + glm_tok.encode(content_text) + [154827] # <|user|> 结束
dec = server.Decoder(True)
for t in toks:
    dec.push(t)
dec.finish()
chk(f"Decoder 思考原样 {dec.reasoning!r}", dec.reasoning == reasoning_text)
chk(f"Decoder 正文原样 {dec.content!r}", dec.content == content_text)
chk("Decoder ids 不含 </think>/停止 token", glm.THINK_END not in dec.ids["reasoning_content"] and 154827 not in dec.ids["content"])

# 2. Decoder: 多字节字符被 </think> 截断时, 不完整字节以 U+FFFD 吐出且不丢后续
b = "汉".encode() # 3 字节, 用逐字节 token 模拟卡在半个字符
byte_tok = lambda x: glm_tok.G_vocab[glm_tok.G_b2u[x]]
dec = server.Decoder(True)
dec.push(byte_tok(b[0]))
dec.push(glm.THINK_END) # 思考在半个字符处结束
dec.push(byte_tok(ord("A")))
dec.push(154820)
dec.finish()
chk(f"截断字节不丢 (U+FFFD) {dec.reasoning!r}/{dec.content!r}", dec.reasoning == "�" and dec.content == "A")

# 3. build_tokens: 用户输入 / assistant 历史 (思考与正文) 首尾空白原样, 不补任何换行
u = " \n 用户输入, 首尾有空白\t\n"
r = "\n思考\n\n"
a = "\n\n 回答 \n"
msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": a, "reasoning_content": r}, {"role": "user", "content": "x"}]
ids = server.build_tokens(msgs, True, "max")
want = [C["<|user|>"]] + glm_tok.encode(u) + [C["<|assistant|>"], C["<think>"]] + glm_tok.encode(r) + [C["</think>"]] + glm_tok.encode(a) + [C["<|user|>"]] + glm_tok.encode("x") + [C["<|assistant|>"], C["<think>"]]
chk("build_tokens 首尾空白原样且无补换行", ids[ids.index(C["<|user|>"]):] == want)

# 4. 非思考轮: 生成提示 <think></think> 之后无任何补字符, 历史同理
ids = server.build_tokens([{"role": "user", "content": "x"}, {"role": "assistant", "content": a}, {"role": "user", "content": "y"}], False, "max")
want = [C["<|assistant|>"], C["<think>"], C["</think>"]] + glm_tok.encode(a) + [C["<|user|>"]] + glm_tok.encode("y") + [C["<|assistant|>"], C["<think>"], C["</think>"]]
chk("非思考轮 <think></think> 前后无补字符", ids[ids.index(C["<|assistant|>"]):] == want)

# 5. 空串也原样: 空 reasoning / 空 content 不触发任何特殊分支
ids0 = server.build_tokens([{"role": "user", "content": ""}, {"role": "assistant", "content": "", "reasoning_content": ""}, {"role": "user", "content": ""}], True, "max")
want = [C["<|user|>"], C["<|assistant|>"], C["<think>"], C["</think>"], C["<|user|>"], C["<|assistant|>"], C["<think>"]]
chk("空串消息无特殊处理", ids0[ids0.index(C["<|user|>"]):] == want)

print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
