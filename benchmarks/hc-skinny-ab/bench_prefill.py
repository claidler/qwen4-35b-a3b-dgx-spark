#!/usr/bin/env python3
"""Measure cold prefill throughput at ~48K and ~114K tokens."""
import argparse
import json
import time
import urllib.request


def make_doc(n_blocks: int, salt: str) -> str:
    parts = [f"# Snapshot {salt}\n"]
    for i in range(n_blocks):
        parts.append(
            f"## Module m_{i:04d}.py\n```python\nclass Svc_{i:04d}:\n"
            f"    def __init__(self, sid={i}, cap={1024 + i * 17}):\n"
            f"        self.sid, self.cap, self.items = sid, cap, {{}}\n"
            f"    def put(self, k: str, v: bytes, ttl: int = {60 + (i % 30)}) -> bool:\n"
            f"        if len(self.items) >= self.cap and k not in self.items:\n"
            f"            del self.items[next(iter(self.items))]\n"
            f"        self.items[k] = (v, ttl); return True\n"
            f"    def h(self) -> int:\n"
            f"        return sum(len(v[0])*(j+1)+v[1] for j,v in enumerate(self.items.values())) ^ {i*2654435761 & 0xffffffff}\n```\n"
        )
    return "\n".join(parts)


def probe(url: str, model: str, n_blocks: int, salt: str) -> dict:
    doc = make_doc(n_blocks, salt)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": doc + "\nReply with just OK."}],
        "max_tokens": 8,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            obj = json.loads(p)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content") and t_first is None:
                t_first = time.perf_counter()
    ttft = (t_first or time.perf_counter()) - t0
    ptok = (usage or {}).get("prompt_tokens", 0)
    tps = ptok / max(ttft, 1e-6)
    return {
        "blocks": n_blocks,
        "prompt_tokens": ptok,
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(tps, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen-4")
    ap.add_argument("--salt", required=True)
    args = ap.parse_args()
    for nb in (220, 520):
        res = probe(args.url, args.model, nb, f"{args.salt}-{nb}")
        ptok = res["prompt_tokens"]
        ttft = res["ttft_s"]
        tps = res["prefill_tps"]
        print(f"  prefill({ptok:6d} tok): ttft={ttft:6.3f}s  tput={tps:7.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
