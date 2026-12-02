#!/usr/bin/env python3
# OpenAI 兼容服务的端到端测试 (标准库 urllib), 需要先启动 server.py
import sys, json, time, argparse, threading, urllib.request, urllib.error

G_base = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def post(body, stream=False):
    req = urllib.request.Request(G_base + "/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=3600)
    if not stream:
        return json.load(resp)
    reasoning, content, finish, usage = "", "", None, None
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ch = json.loads(line[6:])
        usage = ch.get("usage") or usage
        if ch.get("choices"):
            reasoning += ch["choices"][0]["delta"].get("reasoning_content", "")
            content += ch["choices"][0]["delta"].get("content", "")
            finish = ch["choices"][0].get("finish_reason") or finish
    return {"reasoning": reasoning, "content": content, "finish": finish, "usage": usage}


def main():
    global G_base
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000/v1")
    args = p.parse_args()
    G_base = args.base
    fails = 0
    log(f"ℹ️ models: {json.load(urllib.request.urlopen(G_base + '/models'))}")
    r = post({"messages": [{"role": "system", "content": "你是一个只用一句话回答的助手。"}, {"role": "user", "content": "1+1等于几?"}], "temperature": 0, "reasoning_effort": "low"})
    m = r["choices"][0]["message"]
    ok = "reasoning_content" in m and r["choices"][0]["finish_reason"] == "stop"
    fails += not ok
    log(f"{'✅' if ok else '❌'} [system + 思考 low + 非流式] reasoning={m.get('reasoning_content', '')[:60]!r} content={m['content']!r} finish={r['choices'][0]['finish_reason']} usage={r['usage']}")
    r = post({"messages": [{"role": "user", "content": "2+3等于几? 只回答数字。"}], "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    ok = r["finish"] == "stop" and r["usage"] is not None
    fails += not ok
    log(f"{'✅' if ok else '❌'} [思考 low + 流式 + usage] reasoning={r['reasoning'][:60]!r} content={r['content']!r} finish={r['finish']} usage={r['usage']}")
    r = post({"messages": [{"role": "user", "content": "只说一个词: 苹果的英文。"}], "enable_thinking": False, "temperature": 0})
    m = r["choices"][0]["message"]
    ok = "reasoning_content" not in m and m["content"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [关闭思考] {m['content']!r}")
    body = {"messages": [{"role": "user", "content": "随便说一个水果的名字, 只说名字。"}], "enable_thinking": False, "temperature": 1.3, "seed": 1234}
    a, b = post(body), post(body)
    ok = a["choices"][0]["message"] == b["choices"][0]["message"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [seed 一致性] {a['choices'][0]['message']['content']!r} vs {b['choices'][0]['message']['content']!r}")
    body = {"messages": [{"role": "user", "content": "我心里想了一个数字 37, 记住它。只回答好的。"}], "reasoning_effort": "low", "temperature": 0}
    r1 = post(body)
    m1 = r1["choices"][0]["message"]
    r1b = post(body) # 相同请求: 启用缓存目录时应命中前缀缓存
    cached = r1b["usage"]["prompt_tokens_details"].get("cached_tokens", 0)
    ok = r1b["choices"][0]["message"] == m1 and cached > 0
    fails += not ok
    log(f"{'✅' if ok else '❌'} [重复请求命中前缀缓存] cached_tokens={cached} usage={r1b['usage']}")
    msgs = [{"role": "user", "content": "我心里想了一个数字 37, 记住它。只回答好的。"},
            {"role": "assistant", "content": m1["content"], "reasoning_content": m1.get("reasoning_content", "")},
            {"role": "user", "content": "我刚才想的数字是多少? 只回答数字。"}]
    r2 = post({"messages": msgs, "reasoning_effort": "low", "temperature": 0})
    c = r2["choices"][0]["message"]["content"]
    ok = "37" in c and r2["usage"]["prompt_tokens_details"].get("cached_tokens", 0) >= r1["usage"]["prompt_tokens"]
    fails += not ok
    log(f"{'✅' if ok else '❌'} [多轮 (tokdb 还原 + 命中到上一轮输出点)] {c!r} usage={r2['usage']}")
    try:
        post({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"})
        fails += 1
        log("❌ [非法 effort] 没有返回 400")
    except urllib.error.HTTPError as e:
        log(f"✅ [非法 effort -> 400] {json.load(e)['error']['message']}")
    res = [None, None]
    def worker(i):
        res[i] = post({"messages": [{"role": "user", "content": f"用一句话介绍数字 {i + 7}。"}], "enable_thinking": False, "temperature": 0})
    t0 = time.time()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i in range(2):
        ok = res[i] and res[i]["choices"][0]["message"]["content"]
        fails += not ok
        log(f"{'✅' if ok else '❌'} [并发 {i}] {res[i]['choices'][0]['message']['content']!r}")
    log(f"ℹ️ 2 个并发请求总耗时 {time.time() - t0:.1f}s")
    log("✅ 全部通过" if not fails else f"❌ 失败 {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
