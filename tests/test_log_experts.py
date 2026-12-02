#!/usr/bin/env python3
# log_experts (记录每 token 选中的专家) 的端到端测试 (标准库), 需要先启动 server.py (建议带 --cache-dir)
# 检查: 不开时无字段; 尺寸 = (prompt-start + 输出-1)*600; 每组 8 个 id 两两不同; 贪心下重发命中缓存后输出部分 experts 逐字节相同 (KV 往返精确的强校验); 流式两段拼接与非流式一致
import sys, json, time, base64, argparse, urllib.request

G_base = None
TOK = 600 # 每 token 75 层 * 8 个 uint8


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def check(cond, msg):
    if not cond:
        log(f"❌ {msg}")
        sys.exit(1)
    log(f"✅ {msg}")


def post(body, stream=False): # 非流式返回响应 json; 流式返回 {"experts": [(start, bytes), ...], "usage", "n_chunks"}
    req = urllib.request.Request(G_base + "/chat/completions", data=json.dumps({**body, "stream": stream}, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=3600)
    if not stream:
        return json.load(resp)
    out = {"experts": [], "usage": None, "n_chunks": 0}
    for line in resp:
        line = line.decode()
        if not line.startswith("data: ") or line.startswith("data: [DONE]"):
            continue
        obj = json.loads(line[6:])
        if "experts" in obj:
            out["experts"].append((obj["experts"]["start"], base64.b64decode(obj["experts"]["data"])))
        if obj.get("usage"):
            out["usage"] = obj["usage"]
        if obj.get("choices"):
            out["n_chunks"] += 1
    return out


def validate(data, what): # 每 8 个一组: id 两两不同 (top8 不会重复)
    assert len(data) % TOK == 0
    for g in range(0, len(data), 8):
        grp = data[g:g + 8]
        if len(set(grp)) != 8:
            log(f"❌ {what}: 第 {g // 8} 组专家 id 有重复: {list(grp)}")
            sys.exit(1)
    log(f"✅ {what}: {len(data) // TOK} tokens, 全部 {len(data) // 8} 组 top8 无重复")


def main():
    global G_base
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000/v1")
    args = p.parse_args()
    G_base = args.base.rstrip("/")
    mark = str(int(time.time())) # 带时间戳避开以前请求写的前缀缓存
    body = {"messages": [{"role": "user", "content": f"口令 {mark}。用一句话介绍一下杭州。"}], "enable_thinking": False, "temperature": 0, "log_experts": True}
    r0 = post({**body, "log_experts": False})
    check("experts" not in r0, "不开 log_experts 时响应无 experts 字段")
    r1 = post(body)
    u1, e1 = r1["usage"], r1["experts"]
    d1 = base64.b64decode(e1["data"])
    n_exp = u1["prompt_tokens"] - e1["start"] + u1["completion_tokens"] - 1 # 最后一个输出 token 未前向
    check(len(d1) == n_exp * TOK, f"非流式尺寸: start={e1['start']}, prompt={u1['prompt_tokens']}, 输出={u1['completion_tokens']}, {len(d1)} 字节 = {n_exp}*600")
    check(e1["start"] == u1["prompt_tokens_details"]["cached_tokens"], f"start = 命中数 (r0 已写缓存, 单轮命中上限是最后一个输入点)")
    validate(d1, "非流式记录")
    out_off = (u1["prompt_tokens"] - e1["start"]) * TOK
    r2 = post(body) # 重发: 命中状态相同, 贪心 + KV 字节级往返 → 全部 experts 应逐字节相同
    e2 = r2["experts"]
    d2 = base64.b64decode(e2["data"])
    check(r2["choices"][0]["message"] == r1["choices"][0]["message"], "重发输出文本相同 (贪心)")
    check(e2["start"] == e1["start"] and d2 == d1, "重发 experts 逐字节相同 (prefill 重算 + 逐 token 生成都确定)")
    s = post(body, stream=True) # 流式: 输入 chunk (第一个 token 前) + 输出 chunk (结束前), 拼接与非流式一致
    check(len(s["experts"]) == 2, f"流式收到 2 个 experts chunk (输入 / 输出)")
    (si, di), (so, do) = s["experts"]
    check(si == e1["start"] and so == s["usage"]["prompt_tokens"], f"流式分段位置: 输入 start={si}, 输出 start={so}")
    check(len(di) == (so - si) * TOK and len(do) == (s["usage"]["completion_tokens"] - 1) * TOK, f"流式分段尺寸: 输入 {len(di) // TOK} tokens, 输出 {len(do) // TOK} tokens")
    check(di + do == d2, "流式两段拼接与非流式 (同命中状态) 逐字节相同")
    cnt = [0] * 256 # 频率观感: 输出部分全层合并的 top 专家
    for b in d1[out_off:]:
        cnt[b] += 1
    top = sorted(range(256), key=lambda e: -cnt[e])[:8]
    log(f"ℹ️ 输出部分专家频率 top8: {[(e, cnt[e]) for e in top]}")
    log("✅ 全部通过")


if __name__ == "__main__":
    main()
