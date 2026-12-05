#!/usr/bin/env python3
# 函数调用的 token 级验证 (不需要推理引擎):
# 1. tools 块 / 历史 tool_calls / tool 结果的渲染与官方 chat_template.jinja + HF 整段编码逐 token 一致 (tojson 用 transformers 的实现: 不排序 key、不转义 HTML)
# 2. tool_call_seq 的重建优先级 (raw_token_ids > raw_output > name/arguments) 与格式校验
# 3. parse_tool_calls 的类型解析 (按 schema)、重复 key、raw_* 往返
# 4. check_tool_flow / build_prompt 的 400 用例; Decoder 的函数调用段分流
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jinja2
from tokenizers import Tokenizer
import glm
import glm_tok
import server

MODELS = os.environ.get("GLM_MODELS", "/root/local_llm/models")
glm_tok.load(f"{MODELS}/glm53_pollard_gptq/tokenizer.json")
full = Tokenizer.from_file(f"{MODELS}/glm53_pollard_gptq/tokenizer.json")
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, ensure_ascii=False, **kw: json.dumps(x, ensure_ascii=ensure_ascii, **kw) # transformers 的 tojson (jinja 自带的会排序 key 并转义 <>&)
env.tests["string"] = lambda x: isinstance(x, str)
tpl = env.from_string(open(f"{MODELS}/glm53_pollard_gptq/chat_template.jinja", encoding="utf-8").read())
C = glm_tok.CTL
enc = glm_tok.encode
fails = 0


def chk(tag, ok):
    global fails
    print(f"{'✅' if ok else '❌'} {tag}", flush=True)
    fails += not ok


def cmp(tag, msgs, tools, add_gen=True): # 与官方路径对拍 (effort max)
    global fails
    a = server.build_tokens(msgs, True, "max", None, None, tools) if add_gen else server.build_tokens(msgs, True, "max", "content", {}, tools)
    b = full.encode(tpl.render(messages=msgs, tools=tools, add_generation_prompt=add_gen, reasoning_effort="max"), add_special_tokens=False).ids
    if a != b:
        fails += 1
        k = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
        print(f"❌ {tag}: 第 {k} 个不同\n  自己 {a[max(0, k - 3):k + 4]} {[glm_tok.decode([t]) for t in a[max(0, k - 3):k + 4]]}\n  参照 {b[max(0, k - 3):k + 4]} {[glm_tok.decode([t]) for t in b[max(0, k - 3):k + 4]]}", flush=True)
    else:
        print(f"✅ {tag}: {len(a)} tokens 一致", flush=True)


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "查询天气 <城市>", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "城市名"}, "days": {"type": "integer"}, "detail": {"type": "boolean"}, "tags": {"type": "array"}},
    "required": ["city"]}}}
CALC = {"name": "calc", "description": "计算器", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}, "strict": True} # 无外壳 + strict 应被跳过
DEFER = {"type": "function", "function": {"name": "hidden", "description": "x", "defer_loading": True, "parameters": {}}}
U = {"role": "user", "content": "北京天气怎么样"}

cmp("tools 块 (单工具)", [U], [WEATHER])
cmp("tools 块 (多工具 + 无外壳 + strict 跳过)", [U], [WEATHER, CALC])
cmp("tools 块 (defer_loading 工具不进列表)", [U], [WEATHER, DEFER])
A_TC = {"role": "assistant", "content": "我来查一下。", "reasoning_content": "需要调用天气接口。", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "北京", "days": 3, "detail": True, "tags": ["a", "b"]}}}]}
T_RES = {"role": "tool", "tool_call_id": "call_1", "content": "晴, 5°C"}
cmp("历史 tool_calls (dict 参数, string 原样/其它 tojson) + 结果 + 新问题", [U, A_TC, T_RES, {"role": "user", "content": "那上海呢"}], [WEATHER])
A_TC2 = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [
    {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "北京"}}},
    {"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "上海"}}}]}
cmp("并行两个调用 + 两条结果 (</tool_call> 与 <tool_call> 紧邻)", [U, A_TC2, {"role": "tool", "tool_call_id": "c1", "content": "晴"}, {"role": "tool", "tool_call_id": "c2", "content": "雨"}, U], [WEATHER])
cmp("无参数调用 <tool_call>name</tool_call>", [U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c1", "function": {"name": "calc", "arguments": {}}}]}, {"role": "tool", "content": "ok"}, U], [CALC])

# arguments 为 JSON 字符串与 dict 等价
a1 = server.build_tokens([U, A_TC, T_RES, U], True, "max", None, None, [WEATHER])
A_S = {**A_TC, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "北京", "days": 3, "detail": True, "tags": ["a", "b"]}, ensure_ascii=False)}}]}
chk("arguments 字符串与 dict 渲染一致", server.build_tokens([U, A_S, T_RES, U], True, "max", None, None, [WEATHER]) == a1)

# tool_call_seq 重建优先级
tc_ids = [enc("get_weather"), enc("city"), enc("北京")]
raw = {"id": "x", "function": {"name": "别的", "arguments": "{}"}, "raw_output": ["get_weather", "city", "北京"], "template_level_protocol": server.TPL_VER,
       "tokenizer_match_version": server.TOK_VER, "raw_token_ids": [server.ids_b64(s) for s in tc_ids]}
want = [C["<tool_call>"]] + tc_ids[0] + [C["<arg_key>"]] + tc_ids[1] + [C["</arg_key>"], C["<arg_value>"]] + tc_ids[2] + [C["</arg_value>"], C["</tool_call>"]]
got = server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [raw]}, {"role": "tool", "content": "r"}, U], True, "max")
chk("版本匹配时用 raw_token_ids (忽略 name/arguments)", "".join(map(str, want)) in "".join(map(str, got)) and all(t in got for t in (C["<tool_call>"], C["</tool_call>"])))
fake = [server.ids_b64([999001]), server.ids_b64([999002]), server.ids_b64([999003])] # 故意不是真分词结果, 验证原样拼接
raw2 = {**raw, "raw_token_ids": fake}
got2 = server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [raw2]}, {"role": "tool", "content": "r"}, U], True, "max")
chk("raw_token_ids 原样拼接 (不重新分词)", all(x in got2 for x in (999001, 999002, 999003)))
raw3 = {**raw, "tokenizer_match_version": "other.v9"} # tokenizer 版本不同 -> 用 raw_output 重新分词
got3 = server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [raw3]}, {"role": "tool", "content": "r"}, U], True, "max")
chk("版本不同时用 raw_output", got3 == got)
raw4 = {"function": {"name": "get_weather", "arguments": {"city": "北京"}}} # 都没有 -> name/arguments
got4 = server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [raw4]}, {"role": "tool", "content": "r"}, U], True, "max")
chk("没有 raw_* 时按 name/arguments 重建", got4 == got)
raw5 = {**raw3, "template_level_protocol": "jtc.raw_xml.qwen35.v1_0", "raw_output": ["<function=f>"]} # 不认别家协议的 raw_output -> 跳到 name/arguments
got5 = server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{**raw5, "function": {"name": "get_weather", "arguments": {"city": "北京"}}}]}, {"role": "tool", "content": "r"}, U], True, "max")
chk("template_level_protocol 不匹配时跳过 raw_output", got5 == got)
for bad, tag in [({**raw, "raw_token_ids": [server.ids_b64(enc("a")), server.ids_b64(enc("b"))]}, "raw_token_ids 偶数段报错"),
                 ({**raw, "raw_token_ids": ["@@@", server.ids_b64([1]), server.ids_b64([2])]}, "raw_token_ids 非法 base64 报错"),
                 ({"raw_output": ["f", "k"]}, "raw_output 偶数段报错"),
                 ({"raw_output": []}, "raw_output 空列表报错"),
                 ({"function": {"name": "f", "arguments": "{bad"}}, "arguments 非法 JSON 报错"),
                 ({"function": {"arguments": {}}}, "缺 name 报错")]:
    try:
        server.build_tokens([U, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [bad]}, {"role": "tool", "content": "r"}, U], True, "max")
        chk(tag, False)
    except server.BadRequest:
        chk(tag, True)

# parse_tool_calls: 类型解析 / 重复 key / raw_* 往返
props = server.tool_props([WEATHER])
chk("tool_props", props == {"get_weather": {"city": "string", "days": "integer", "detail": "boolean", "tags": "array"}})
def mk(*segs): # [名字, k, v, k, v...] -> 函数调用段 token
    out = [C["<tool_call>"]] + enc(segs[0])
    for j in range(1, len(segs), 2):
        out += [C["<arg_key>"]] + enc(segs[j]) + [C["</arg_key>"], C["<arg_value>"]] + enc(segs[j + 1]) + [C["</arg_value>"]]
    return out + [C["</tool_call>"]]
calls = server.parse_tool_calls(mk("get_weather", "city", "123", "days", "3", "detail", "true", "tags", '["x", 1]'), props)
args = json.loads(calls[0]["function"]["arguments"])
chk("类型解析: string 原样 (哪怕像数字), 其它按 JSON", args == {"city": "123", "days": 3, "detail": True, "tags": ["x", 1]})
calls = server.parse_tool_calls(mk("get_weather", "days", "不是数字", "未知参数", "42"), props)
chk("解析失败 / 未声明参数保持字符串", json.loads(calls[0]["function"]["arguments"]) == {"days": "不是数字", "未知参数": "42"})
calls = server.parse_tool_calls(mk("没这个函数", "k", "1"), props)
chk("不存在的函数不报错, 参数全字符串", calls[0]["function"]["name"] == "没这个函数" and json.loads(calls[0]["function"]["arguments"]) == {"k": "1"})
calls = server.parse_tool_calls(mk("get_weather", "city", "北京", "city", "上海"), props)
chk("重复 key 后者覆盖", json.loads(calls[0]["function"]["arguments"]) == {"city": "上海"})
toks = mk(" get_weather\n", "city", " 北京 ")
calls = server.parse_tool_calls(toks, props)
chk("名字/值原文不 strip", calls[0]["function"]["name"] == " get_weather\n" and calls[0]["raw_output"] == [" get_weather\n", "city", " 北京 "])
want_rt = [C["<tool_call>"], ("t", server.b64_ids(calls[0]["raw_token_ids"][0])), C["<arg_key>"], ("t", server.b64_ids(calls[0]["raw_token_ids"][1])), C["</arg_key>"], C["<arg_value>"], ("t", server.b64_ids(calls[0]["raw_token_ids"][2])), C["</arg_value>"], C["</tool_call>"]]
chk("raw_token_ids (int24 base64) 与原 token 往返一致", server.tool_call_seq(calls[0]) == want_rt and calls[0]["template_level_protocol"] == server.TPL_VER)
two = server.parse_tool_calls(mk("calc", "expr", "1+1") + mk("calc", "expr", "2*3"), {})
chk("并行调用解析", len(two) == 2 and json.loads(two[1]["function"]["arguments"]) == {"expr": "2*3"} and two[0]["id"] != two[1]["id"])
part = mk("calc", "expr", "1+1") + [C["<tool_call>"]] + enc("calc") # 第二个没结束 (长度截断)
chk("未完成的调用丢弃", len(server.parse_tool_calls(part, {})) == 1)

# 请求级校验 (build_prompt)
def bp(body):
    try:
        server.build_prompt(body)
        return None
    except server.BadRequest as e:
        return str(e)
AC = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "a", "function": {"name": "calc", "arguments": {}}}, {"id": "b", "function": {"name": "calc", "arguments": {}}}]}
TA, TB = {"role": "tool", "tool_call_id": "a", "content": "1"}, {"role": "tool", "tool_call_id": "b", "content": "2"}
chk("tools 空列表 400", bp({"messages": [U], "tools": []}) is not None)
chk("tools 非列表 400", bp({"messages": [U], "tools": {"a": 1}}) is not None)
chk("带 tool_calls 的 assistant 不跟结果 400", bp({"messages": [U, AC, {"role": "user", "content": "嗯"}]}) is not None)
chk("结果数量不足 400", bp({"messages": [U, AC, TA, {"role": "user", "content": "嗯"}]}) is not None)
chk("结果数量超出 400", bp({"messages": [U, AC, TA, TB, {"role": "tool", "content": "3"}, U]}) is not None)
chk("结果顺序不符 400", bp({"messages": [U, AC, TB, TA, U]}) is not None)
chk("结尾是带 tool_calls 的 assistant 400", bp({"messages": [U, AC]}) is not None)
chk("数量顺序正确通过", bp({"messages": [U, AC, TA, TB, {"role": "user", "content": "嗯"}]}) is None)
chk("结果没带 id 也通过 (按位置)", bp({"messages": [U, AC, {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}, U]}) is None)
chk("游离 tool 消息块仍允许", bp({"messages": [U, {"role": "assistant", "content": "x"}, {"role": "tool", "content": "r"}, U]}) is None)
chk("message 的 tool_calls 空列表等同没有", bp({"messages": [U, {"role": "assistant", "content": "x", "tool_calls": []}, U]}) is None)
p = server.build_prompt({"messages": [U], "tools": [WEATHER], "tool_choice": "required"})
chk("tools 是唯一开关 (tool_choice 等忽略)", p["tools"] is True and p["tool_props"])
chk("关闭函数调用时历史里的调用照常渲染", bp({"messages": [U, AC, TA, TB, U]}) is None and server.build_prompt({"messages": [U, AC, TA, TB, U]})["tools"] is False)

# Decoder: 函数调用段分流, 不进正文和输出 token 缓存的 ids
dec = server.Decoder(True)
stream = enc("想。") + [glm.THINK_END] + enc("好的") + mk("calc", "expr", "1+1") + [154829] # <|observation|> 结束
outs = [dec.push(t) for t in stream]
chk("Decoder: 正文/思考不含函数调用段", dec.reasoning == "想。" and dec.content == "好的" and dec.ids["content"] == enc("好的"))
chk("Decoder: tool_toks 完整且不含结束 token", dec.tool_toks == mk("calc", "expr", "1+1"))
chk("Decoder: 函数调用段每个 token 返回空串", all(t == "" for _, t in outs[len(enc('想。')) + 1 + len(enc('好的')):]))

print(f"{'✅ 全部通过' if not fails else f'❌ 失败 {fails}'}", flush=True)
sys.exit(1 if fails else 0)
