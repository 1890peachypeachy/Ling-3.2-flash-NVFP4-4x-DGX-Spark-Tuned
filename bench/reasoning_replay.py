#!/usr/bin/env python3
"""Replay real agent tool-steps against Ling at different thinking levels.

Input JSON: {"cases":[{"kind":"tool|final","orig_calls":[...],"messages":[...]}], "tools":[...]}
Modes: default (thinking on, no cap), off (enable_thinking=false), or a token budget (thinking_token_budget=N).
Reports per mode: completion tokens, reasoning tokens (parsed), wall time, valid-tool-call rate,
tool-name agreement with the original agent turn, truncation / malformed-call rate.
"""
import argparse, json, time, statistics as st, concurrent.futures as cf, urllib.request, sys

def call(url, model, case, tools, mode, max_tokens):
    body = {"model": model, "messages": case["messages"], "tools": tools, "max_tokens": max_tokens}
    if mode == "off": body["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode.startswith("b"): body["thinking_token_budget"] = int(mode[1:])
    t0 = time.time()
    try:
        req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except Exception as e:
        return dict(err=str(e)[:200], wall=time.time() - t0)
    m = r["choices"][0]["message"]; fr = r["choices"][0]["finish_reason"]
    rs = m.get("reasoning_content") or m.get("reasoning") or ""
    calls = m.get("tool_calls") or []
    ok_json = True
    for c in calls:
        try: json.loads(c["function"]["arguments"])
        except Exception: ok_json = False
    return dict(wall=time.time() - t0, ctoks=r["usage"]["completion_tokens"], rchars=len(rs), fr=fr,
                names=[c["function"]["name"] for c in calls], ok_json=ok_json, content=bool((m.get("content") or "").strip()))

def score(case, o):
    if "err" in o: return dict(valid=False, agree=False, bad=True)
    if case["kind"] == "tool":
        valid = bool(o["names"]) and o["ok_json"] and o["fr"] != "length"
        agree = valid and o["names"][0] == (case["orig_calls"] or [None])[0]
    else:
        valid = o["content"] and not o["names"] and o["fr"] != "length"; agree = valid
    return dict(valid=valid, agree=agree, bad=(o["fr"] == "length") or (not o["ok_json"]) or (not o["names"] and not o["content"]))

def pct(v, p): v = sorted(v); return v[min(len(v) - 1, int(len(v) * p))] if v else 0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases"); ap.add_argument("--url", default="http://localhost:8888/v1")
    ap.add_argument("--model", default="ling-3.2-flash"); ap.add_argument("--modes", default="default,off,b1024,b4096,b16384")
    ap.add_argument("--conc", type=int, default=6); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--out", default="replay_results.json"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    D = json.load(open(a.cases)); cases = D["cases"][:a.limit or None]; tools = D["tools"]
    res = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        with cf.ThreadPoolExecutor(a.conc) as ex:
            outs = list(ex.map(lambda c: call(a.url, a.model, c, tools, mode, a.max_tokens), cases))
        sc = [score(c, o) for c, o in zip(cases, outs)]; ok = [o for o in outs if "err" not in o]
        row = dict(mode=mode, n=len(cases), errors=len(outs) - len(ok),
                   valid=sum(s["valid"] for s in sc) / len(sc), agree_tool=sum(s["agree"] for s, c in zip(sc, cases) if c["kind"] == "tool") / max(1, sum(c["kind"] == "tool" for c in cases)),
                   bad=sum(s["bad"] for s in sc), ctoks_mean=st.mean(o["ctoks"] for o in ok), ctoks_p50=pct([o["ctoks"] for o in ok], .5),
                   ctoks_p90=pct([o["ctoks"] for o in ok], .9), ctoks_max=max(o["ctoks"] for o in ok),
                   rtoks_est_mean=st.mean(o["rchars"] for o in ok) / 3.6, wall_mean=st.mean(o["wall"] for o in ok), wall_p90=pct([o["wall"] for o in ok], .9),
                   wall_total=time.time() - t0)
        res[mode] = dict(summary=row, per_case=[dict(kind=c["kind"], **{k: o.get(k) for k in ("ctoks", "wall", "fr", "names")}, **s) for c, o, s in zip(cases, outs, sc)])
        print(json.dumps(row), flush=True)
        json.dump(res, open(a.out, "w"))
