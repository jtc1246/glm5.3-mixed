#!/usr/bin/env python3
# 输出 token 缓存 (sqlite) 单元测试, 不需要引擎: 存取往返 + build_tokens 命中时原样用生成序列 (与重新分词不同也要还原)
import os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glm_tok
import server

MODEL = os.environ.get('GLM_POLLARD', '/mnt/tmp/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
glm_tok.load(f"{MODEL}/tokenizer.json")
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokdb_tmp")
shutil.rmtree(d, ignore_errors=True)
os.mkdir(d)
server.open_tokdb(d)
fails = 0

server.tokdb_put("你好世界", [1, 2, 3])
server.tokdb_put("你好世界", [4, 5]) # 覆盖
assert server.tokdb_get("你好世界") == [4, 5] and server.tokdb_get("不存在") is None
print("✅ 存取 / 覆盖 / 未命中", flush=True)

text = "思考内容: BPE 切分和生成时可能不同 1234567" # 构造一个与重新分词不同的"生成序列": 重新分词结果打乱合并
gen_ids = []
for t in glm_tok.encode(text): # 把每个 token 拆成逐字节的最小 token 序列, 解码相同但序列不同
    gen_ids += [glm_tok.G_vocab[glm_tok.G_b2u[b]] for b in glm_tok.token_bytes(t)]
assert glm_tok.decode(gen_ids) == text and gen_ids != glm_tok.encode(text)
server.tokdb_put(text, gen_ids)
msgs = [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "回答ok", "reasoning_content": text}, {"role": "user", "content": "继续"}]
ids = server.build_tokens(msgs, True, "max")
i0 = ids.index(glm_tok.CTL["<think>"]) + 1
got = ids[i0:i0 + len(gen_ids)]
ok = got == gen_ids and ids[i0 + len(gen_ids)] == glm_tok.CTL["</think>"]
fails += not ok
print(f"{'✅' if ok else '❌'} build_tokens 命中输出缓存时原样用生成序列 (不重新分词)", flush=True)

server.tokdb_put("回答ok", [15, 16, 17]) # 正文段也命中: <\/think> 后应直接是存的序列
ids = server.build_tokens(msgs, True, "max")
j = ids.index(glm_tok.CTL["</think>"]) + 1
ok = ids[j:j + 3] == [15, 16, 17] and ids[j + 3] == glm_tok.CTL["<|user|>"]
fails += not ok
print(f"{'✅' if ok else '❌'} 正文段命中", flush=True)

ids2 = server.build_tokens([{"role": "user", "content": "问题"}], True, "max") # 未命中路径不受影响: user 正文整段正常分词
ok = ids2[ids2.index(glm_tok.CTL["<|user|>"]) + 1:ids2.index(glm_tok.CTL["<|assistant|>"])] == glm_tok.encode("问题")
fails += not ok
print(f"{'✅' if ok else '❌'} 未命中段正常分词", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
sys.exit(1 if fails else 0)
