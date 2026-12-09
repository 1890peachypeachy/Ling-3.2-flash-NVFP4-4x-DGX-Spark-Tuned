#!/usr/bin/env python3
"""Standardized Hill-Climb Benchmark Suite for Ling-3.2-flash on 4x DGX Spark."""
import concurrent.futures
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8888"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
MODEL = sys.argv[3] if len(sys.argv) > 3 else "ling-3.2-flash"


def get_metrics():
    with urllib.request.urlopen(f"{BASE}/metrics", timeout=10) as r:
        txt = r.read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_hits_total",
        ):
            if line.startswith(key + "{"):
                out[key] = float(line.rsplit(" ", 1)[-1])
    return out


def req_stream(messages, max_tokens=256, thinking=False, temp=0.7, tools=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    out_toks = 0
    prompt_toks = 0
    text = []
    tool_calls = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                prompt_toks = obj["usage"].get("prompt_tokens", 0)
                out_toks = obj["usage"].get("completion_tokens", 0)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                if c and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    text.append(c)
    t1 = time.perf_counter()
    total_s = t1 - t0
    gen_s = max(total_s - (ttft or total_s), 1e-6)
    tps = (out_toks - 1) / gen_s if out_toks > 1 else 0.0
    return {
        "ttft": ttft or total_s,
        "total_s": total_s,
        "prompt_toks": prompt_toks,
        "out_toks": out_toks,
        "tps": tps,
        "text": "".join(text),
        "tool_calls": tool_calls,
    }


def main():
    res = {"label": LABEL, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 0. Quality + Tool Gate
    q_math = req_stream(
        [{"role": "user", "content": "What is 17 * 23? Reply with only the integer."}],
        max_tokens=16,
        temp=0.0,
    )
    q_tool = req_stream(
        [{"role": "user", "content": "What is the weather in Tokyo?"}],
        max_tokens=64,
        temp=0.0,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    res["gate_math"] = "391" in q_math["text"]
    res["gate_tool"] = len(q_tool["tool_calls"]) > 0
    print(f"[{LABEL}] GATES: math={res['gate_math']} ({q_math['text'].strip()!r}), tool={res['gate_tool']}")

    # 1. C1 Decode (4 prompt types)
    m0 = get_metrics()
    c1_prompts = {
        "code": "Write a Python asyncio token bucket rate limiter class with type hints and docstrings.",
        "json": "Return a detailed JSON object describing a 5-node Kubernetes cluster with deployments, services, and resource limits.",
        "math": "Prove step by step that the sum of the first n odd positive integers equals n^2, then compute it for n=42.",
        "explain": "Explain how RoCE v2 RDMA with Priority Flow Control (PFC) works across a 200G switch fabric.",
    }
    c1 = {}
    for k, p in c1_prompts.items():
        r = req_stream([{"role": "user", "content": p}], max_tokens=256)
        c1[k] = round(r["tps"], 2)
    m1 = get_metrics()
    drafts = max(m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0), 1)
    acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    res["c1_mean"] = round(sum(c1.values()) / len(c1), 2)
    res["c1_by_type"] = c1
    res["c1_mtp_accept"] = round(1.0 + acc / drafts, 2)
    print(f"[{LABEL}] C1 mean={res['c1_mean']} tok/s | {c1} | MTP accept={res['c1_mtp_accept']}")

    # 2. Prefill 16K Cold + Warm Prefix Cache (unique salt so cold is truly cold)
    salt = f"RUN_{int(time.time())}"
    sys_16k = f"Session {salt}. You are an autonomous assistant. " + (
        "Here is a detailed tool schema, knowledge graph memory block, and DGX Spark cluster state entry for multi-turn agent reasoning. "
        * 750
    )
    r_cold = req_stream(
        [{"role": "system", "content": sys_16k}, {"role": "user", "content": "Reply OK and one short sentence."}],
        max_tokens=32,
    )
    pf_tps = r_cold["prompt_toks"] / r_cold["ttft"]
    r_warm = req_stream(
        [
            {"role": "system", "content": sys_16k},
            {"role": "user", "content": "Reply OK and one short sentence."},
            {"role": "assistant", "content": r_cold["text"][:100]},
            {"role": "user", "content": "Give one short follow-up sentence."},
        ],
        max_tokens=32,
    )
    res["pf16k_toks"] = r_cold["prompt_toks"]
    res["pf16k_cold_ttft"] = round(r_cold["ttft"], 2)
    res["pf16k_cold_tps"] = round(pf_tps, 1)
    res["pf16k_warm_ttft"] = round(r_warm["ttft"], 2)
    print(
        f"[{LABEL}] PF16K ({r_cold['prompt_toks']} tok): cold={res['pf16k_cold_ttft']}s ({res['pf16k_cold_tps']} tok/s) | warm={res['pf16k_warm_ttft']}s"
    )

    # 3. Concurrency Sweep (C=4, 8, 16, 32)
    prompts = list(c1_prompts.values())
    conc = {}
    for n in [4, 8, 16, 32]:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [
                ex.submit(req_stream, [{"role": "user", "content": prompts[i % len(prompts)]}], 192, False)
                for i in range(n)
            ]
            rs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot = sum(x["out_toks"] for x in rs)
        avg_ttft = sum(x["ttft"] for x in rs) / n
        conc[f"c{n}"] = {"total_tps": round(tot / wall, 1), "per_stream": round(tot / wall / n, 1), "avg_ttft": round(avg_ttft, 2)}
        print(f"[{LABEL}] C={n:2d}: total={tot/wall:6.1f} tok/s | per={tot/wall/n:5.1f} | avg_TTFT={avg_ttft:.2f}s")
    res["conc"] = conc

    print("JSON_RESULT:" + json.dumps(res))


if __name__ == "__main__":
    main()
