#!/usr/bin/env python3
# 磁盘前缀缓存端到端 (需要引擎, source CANN env): KV 字节盘上往返精确 -> 命中后贪心输出与不缓存逐 token 一致
# 覆盖: 全未命中写入 / 全命中 / 输出点多轮链命中 / 部分命中 (改最后一条消息) / 大输入段切子段 / 长输出追加 / 统计数字
import os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glm
import glm_tok
import server

LOCAL = os.environ.get('GLM_MODELS', '/mnt/tmp/models/glm53_local')  # 引擎权重目录 (环境变量可覆盖)
MODEL = os.environ.get('GLM_POLLARD', '/root/local_llm/repos/outside/glm53_pollard_gptq')  # tokenizer/模板目录 (环境变量可覆盖)
CACHE = "/root/local_llm/test_kv_caches/glm_prefix_cache_tmp" # 测试专用缓存目录, 每次清空重建
shutil.rmtree(CACHE, ignore_errors=True)
os.makedirs(CACHE)
glm_tok.load(f"{MODEL}/tokenizer.json")
glm.load(LOCAL, 0, cache_dir=CACHE)
fails = 0


def chk(name, ok, extra=""):
    global fails
    fails += not ok
    print(f"{'✅' if ok else '❌'} {name} {extra}", flush=True)


def gen(ids, use_cache=True, max_new=64):
    plan = glm.cache_plan(ids) if use_cache else None
    out = list(glm.generate(ids, max_new, thinking=True, seed=7, cache=plan, temperature=0.0))
    ev = out[:-1] if out and out[-1] in glm.EOS_IDS else out # 算进 KV 的输出 (不含结束 token)
    return out, ev, (glm.cache_stats() if use_cache else (0, 0, 0)), plan


def n_points():
    n = 0
    for root, dirs, files in os.walk(CACHE):
        n += "metadata.txt" in files
    return n


ids1 = server.build_tokens([{"role": "user", "content": "请背诵静夜思的前两句。"}], True, "low")
out_nc, ev_nc, _, _ = gen(ids1, use_cache=False) # 基准 (不用缓存)
out1, ev1, st1, plan1 = gen(ids1) # 第一次: 全未命中, 写入
chk("首次与不缓存输出一致", out1 == out_nc, f"{len(out1)} tokens")
chk("首次统计", st1[0] == 0 and st1[1] == plan1[0][-1] and st1[2] == len(ids1) + len(ev1) - plan1[0][-1], f"stats={st1} 点数={n_points()}")
out2, ev2, st2, _ = gen(ids1) # 第二次: 输入点全命中, 输出点已存在不重写
chk("全命中输出一致", out2 == out1)
chk("全命中统计 (命中=最后输入点, 零写入)", st2 == (plan1[0][-1], 0, 0), f"stats={st2}")

# 多轮: 上一轮输出原样拼回 (模拟输出 token 缓存还原), 应命中到输出缓存点
# 注意不与"不缓存全量重算"比: 上轮输出重算走批量 prefill, 与生成时的逐 token KV 有量化噪声差 (KL ~3e-3, 见 opt_history), 贪心可能分叉;
# 命中路径用的是生成时的精确 KV, 反而更忠实。这里验证: 命中位置正确 + 两次命中输出逐 token 相同 + 内容正确
ids2 = ids1 + ev1 + [154827] + glm_tok.encode("后两句是什么?") + [glm_tok.CTL["<|assistant|>"], glm_tok.CTL["<think>"]]
out3, ev3, st3, _ = gen(ids2)
out3b, _, st3b, _ = gen(ids2)
chk("多轮命中到输出点", st3[0] == len(ids1) + len(ev1), f"stats={st3}, prompt {len(ids2)}")
chk("多轮命中输出确定且内容正确", out3b == out3 and "思故乡" in glm_tok.decode(out3), repr(glm_tok.decode(out3)[:50]))

# 部分命中: 改最后一条 user 内容, 只命中到之前的边界
ids2b = ids1 + ev1 + [154827] + glm_tok.encode("换一首诗背诵。") + [glm_tok.CTL["<|assistant|>"], glm_tok.CTL["<think>"]]
out4, ev4, st4, plan4 = gen(ids2b)
chk("部分命中 (到上一轮输出点)", st4[0] == len(ids1) + len(ev1) and st4[1] == plan4[0][-1] - st4[0], f"stats={st4}")

# 大输入段 (超过 SUB_TOK=8192, 切多个子段) + 系统消息边界
big = "测试句子, 用来充长度。" * 1600 # ~9600+ tokens
ids3 = server.build_tokens([{"role": "system", "content": big}, {"role": "user", "content": "上面重复了多少遍? 不用数, 随便说个数字。"}], True, "low")
out5, ev5, st5, plan5 = gen(ids3, max_new=24)
out6, ev6, st6, _ = gen(ids3, max_new=24)
chk("大段写入后全命中", st6[0] == plan5[0][-1] and out6 == out5, f"prompt {len(ids3)}, stats {st5} -> {st6}")

# 长输出 (超过 FLUSH_OUT=1024, 输出点多子段追加) + 再命中
ids4 = server.build_tokens([{"role": "user", "content": "从 1 数到 600, 用逗号隔开, 不要换行, 不要省略。"}], True, "low")
out7, ev7, st7, _ = gen(ids4, max_new=3000)
ids5 = ids4 + ev7 + [154827] + glm_tok.encode("好的, 谢谢。") + [glm_tok.CTL["<|assistant|>"], glm_tok.CTL["<think>"]]
out8, ev8, st8, _ = gen(ids5, max_new=16)
chk("长输出 (>1024) 输出点命中", len(ev7) > 1024 and st8[0] == len(ids4) + len(ev7), f"输出 {len(ev7)} tokens, stats={st8}")

print(f"ℹ️ 缓存点总数 {n_points()}", flush=True)
print("✅ 全部通过" if not fails else f"❌ 失败 {fails}", flush=True)
os._exit(1 if fails else 0) # 引擎有常驻线程 (生成/写盘), 正常退出路径会挂住, 直接退
