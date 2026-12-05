#!/usr/bin/env python3
"""Deterministic + realistic A/B benchmark for Qwen4-35B-A3B on 2x DGX Spark."""
import argparse
import concurrent.futures
import json
import re
import statistics
import time
import urllib.request


def get_metrics(base_url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
            txt = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for k in [
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:inter_token_latency_seconds_sum",
        "vllm:inter_token_latency_seconds_count",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
    ]:
        matches = re.findall(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        out[k] = sum(float(x) for x in matches) if matches else 0.0
    return out


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    reasoning_effort: str | None = "none",
    temperature: float = 0.0,
    seed: int = 42,
    tools: list[dict] | None = None,
    timeout: int = 300,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if tools:
        body["tools"] = tools

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    usage = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning") or delta.get("reasoning_content")
                tc = delta.get("tool_calls")
                if c or rc or tc:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if rc:
                        reasoning_parts.append(rc)
                    if tc:
                        tool_calls.extend(tc)

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_time = ((t_last or t_end) - t_first) if t_first and (t_last or t_end) > t_first else 1e-6
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    decode_tps = max(comp_toks - 1, 1) / gen_time if comp_toks > 1 else comp_toks / gen_time
    wall_tps = comp_toks / max(t_end - t0, 1e-6)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "wall_tps": round(wall_tps, 2),
        "wall_s": round(t_end - t0, 3),
        "text": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": len(tool_calls),
    }


def make_long_code_context(n_blocks: int = 190, salt: str = "v1") -> str:
    parts = [f"# Repository Snapshot ({salt})\n"]
    for i in range(n_blocks):
        parts.append(
            f"## Module module_{i:03d}.py\n"
            f"```python\n"
            f"class Service_{i:03d}:\n"
            f'    """Handles partition {i} routing, retry backoff, and cache invalidation ({salt})."""\n'
            f"    def __init__(self, shard_id={i}, capacity={1024 + i * 17}):\n"
            f"        self.shard_id = shard_id\n"
            f"        self.capacity = capacity\n"
            f"        self.entries = {{}}\n"
            f"    def upsert(self, key: str, value: bytes, ttl_s: int = {60 + (i % 30)}) -> bool:\n"
            f"        if len(self.entries) >= self.capacity and key not in self.entries:\n"
            f"            oldest = next(iter(self.entries))\n"
            f"            del self.entries[oldest]\n"
            f"        self.entries[key] = (value, ttl_s)\n"
            f"        return True\n"
            f"    def checksum(self) -> int:\n"
            f"        return sum(len(v[0]) * (idx + 1) + v[1] for idx, v in enumerate(self.entries.values())) ^ {i * 2654435761 & 0xffffffff}\n"
            f"```\n"
        )
    return "\n".join(parts)


def step_stats(m0: dict[str, float], m1: dict[str, float]) -> tuple[float, float]:
    if not m0 or not m1:
        return 0.0, 0.0
    dd = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
    da = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
    ds = m1.get("vllm:inter_token_latency_seconds_sum", 0.0) - m0.get("vllm:inter_token_latency_seconds_sum", 0.0)
    dc = m1.get("vllm:inter_token_latency_seconds_count", 0.0) - m0.get("vllm:inter_token_latency_seconds_count", 0.0)
    acc = (1.0 + da / dd) if dd > 0 else 0.0
    ms_step = (ds / dc * 1000.0) if dc > 0 else 0.0
    return acc, ms_step


def run_concurrent(base_url: str, model: str, n: int, salt: str, max_tokens: int = 512, reasoning_effort: str = "none") -> dict:
    prompt = "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration, O(1) get/put, and unit tests using unittest."
    t0 = time.perf_counter()

    def worker(idx: int) -> dict:
        return stream_chat(
            base_url,
            model,
            [{"role": "user", "content": f"[c{n}-{idx}-{salt}] {prompt}"}],
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=0.0,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(worker, range(n)))
    wall = time.perf_counter() - t0
    total_toks = sum(r["completion_tokens"] for r in results)
    agg_tps = total_toks / max(wall, 1e-6)
    per_stream = [r["decode_tps"] for r in results]
    return {
        "n": n,
        "total_tokens": total_toks,
        "wall_s": round(wall, 3),
        "agg_tps": round(agg_tps, 2),
        "per_stream_median": round(statistics.median(per_stream), 2),
        "per_stream": per_stream,
    }


def run_suite(base_url: str, model: str, label: str, salt: str, quick: bool = False, metrics_url: str | None = None) -> dict:
    murl = metrics_url or base_url
    print(f"\n================ {label} ({base_url}, model={model}) ================", flush=True)
    summary: dict = {"label": label, "model": model, "url": base_url}

    short_prompt = "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration, O(1) get/put, and unit tests using unittest."

    # 1. Warmup (not counted)
    stream_chat(base_url, model, [{"role": "user", "content": f"[warmup {salt}] Say hi in 10 words."}], max_tokens=32, reasoning_effort="none", temperature=0.0)

    # 2. Single-stream deterministic, thinking OFF (2 reps)
    s0_runs = []
    m0 = get_metrics(murl)
    for rep in range(2):
        r = stream_chat(base_url, model, [{"role": "user", "content": f"[det-nothink-{rep}-{salt}] {short_prompt}"}], max_tokens=512, reasoning_effort="none", temperature=0.0)
        s0_runs.append(r)
    m1 = get_metrics(murl)
    acc_nt, ms_nt = step_stats(m0, m1)
    med_nt = round(statistics.median([r["decode_tps"] for r in s0_runs]), 2)
    print(f"  c=1 no-think(T=0):  decode={med_nt} tok/s ({[r['decode_tps'] for r in s0_runs]}) ttft={s0_runs[0]['ttft_s']}s | accept={acc_nt:.2f} step={ms_nt:.1f}ms", flush=True)
    summary["c1_nothink"] = {"median_tps": med_nt, "runs": [r["decode_tps"] for r in s0_runs], "ttft_s": s0_runs[0]["ttft_s"], "accept": round(acc_nt, 2), "ms_step": round(ms_nt, 1)}

    # 3. Single-stream deterministic, thinking ON (2 reps)
    st_runs = []
    m0 = get_metrics(murl)
    for rep in range(2):
        r = stream_chat(base_url, model, [{"role": "user", "content": f"[det-think-{rep}-{salt}] {short_prompt}"}], max_tokens=512, reasoning_effort="low", temperature=0.0)
        st_runs.append(r)
    m1 = get_metrics(murl)
    acc_th, ms_th = step_stats(m0, m1)
    med_th = round(statistics.median([r["decode_tps"] for r in st_runs]), 2)
    print(f"  c=1 think(T=0):     decode={med_th} tok/s ({[r['decode_tps'] for r in st_runs]}) ttft={st_runs[0]['ttft_s']}s | accept={acc_th:.2f} step={ms_th:.1f}ms | rlen={len(st_runs[0]['reasoning'])}", flush=True)
    summary["c1_think"] = {"median_tps": med_th, "runs": [r["decode_tps"] for r in st_runs], "ttft_s": st_runs[0]["ttft_s"], "accept": round(acc_th, 2), "ms_step": round(ms_th, 1), "reasoning_len": len(st_runs[0]["reasoning"])}

    # 4. Concurrent c=2 and c=4 (thinking OFF)
    c2 = run_concurrent(base_url, model, 2, salt, max_tokens=512, reasoning_effort="none")
    print(f"  c=2 no-think:       agg={c2['agg_tps']} tok/s (per-stream={c2['per_stream']})", flush=True)
    summary["c2_nothink"] = c2

    c4 = run_concurrent(base_url, model, 4, salt, max_tokens=512, reasoning_effort="none")
    print(f"  c=4 no-think:       agg={c4['agg_tps']} tok/s (per-stream={c4['per_stream']})", flush=True)
    summary["c4_nothink"] = c4

    if not quick:
        # 5. Long context (~47.5k tokens) cold prefill + decode + needle accuracy
        long_doc = make_long_code_context(n_blocks=190, salt=salt)
        msgs = [
            {"role": "system", "content": "You are a senior systems engineer reviewing a Python codebase. Be concise and exact."},
            {"role": "user", "content": long_doc + "\n\nFind module_142.py and report its exact default capacity and ttl_s, then write a short benchmark harness for Service_142."},
        ]
        m0 = get_metrics(murl)
        r_cold = stream_chat(base_url, model, msgs, max_tokens=384, reasoning_effort="none", temperature=0.0)
        m1 = get_metrics(murl)
        acc_lc, ms_lc = step_stats(m0, m1)
        needle_ok = ("3438" in r_cold["text"]) and ("82" in r_cold["text"])
        prefill_tps = round(r_cold["prompt_tokens"] / max(r_cold["ttft_s"], 1e-3), 1)
        print(f"  long-cold(47.5k):   prompt={r_cold['prompt_tokens']} ttft={r_cold['ttft_s']}s ({prefill_tps} p/s) decode={r_cold['decode_tps']} tok/s | accept={acc_lc:.2f} step={ms_lc:.1f}ms | needle={needle_ok}", flush=True)
        summary["long_cold"] = {"prompt_tokens": r_cold["prompt_tokens"], "ttft_s": r_cold["ttft_s"], "prefill_tps": prefill_tps, "decode_tps": r_cold["decode_tps"], "needle_ok": needle_ok}

        # 6. Warm multi-turn followups (2 turns)
        followups = [
            "Now check module_077.py and report its exact capacity and ttl_s.",
            "Next inspect module_019.py and write a thread-safe wrapper class around Service_019 using threading.RLock.",
        ]
        warm_rows = []
        for idx, q in enumerate(followups):
            msgs.append({"role": "assistant", "content": f"Checked turn {idx}: proceeding with detailed analysis."})
            msgs.append({"role": "user", "content": q})
            rw = stream_chat(base_url, model, msgs, max_tokens=256, reasoning_effort="none", temperature=0.0)
            extra = ""
            if idx == 0:
                extra = f" | needle77={('2333' in rw['text']) and ('77' in rw['text'])}"
            print(f"  long-warm t{idx+2}:      ttft={rw['ttft_s']}s decode={rw['decode_tps']} tok/s{extra}", flush=True)
            warm_rows.append({"ttft_s": rw["ttft_s"], "decode_tps": rw["decode_tps"]})
        summary["long_warm"] = warm_rows

    # 7. Tool call sanity
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    rt = stream_chat(base_url, model, [{"role": "user", "content": "Call get_weather for Seattle."}], max_tokens=128, reasoning_effort="none", temperature=0.0, tools=tools)
    print(f"  tool-call:          ok={rt['tool_calls'] > 0} ttft={rt['ttft_s']}s", flush=True)
    summary["tool_call_ok"] = rt["tool_calls"] > 0

    print(
        f"  SUMMARY [{label}]: c1_nt={med_nt} c1_th={med_th} c2_agg={c2['agg_tps']} c4_agg={c4['agg_tps']} "
        f"| tool={summary['tool_call_ok']}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--metrics-url", default=None)
    ap.add_argument("--model", default="qwen-4")
    ap.add_argument("--label", default="run")
    ap.add_argument("--salt", default=str(int(time.time())))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    res = run_suite(args.url, args.model, args.label, args.salt, quick=args.quick, metrics_url=args.metrics_url)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)
