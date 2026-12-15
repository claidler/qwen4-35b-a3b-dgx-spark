#!/usr/bin/env python3
"""Controlled A/B benchmark for Qwen4-35B-A3B speculative decoding (k sweep & dynamic k).

Covers:
  - c=1 no-think (T=0.0): single-stream speed ceiling
  - c=1 think (T=0.0): single-stream reasoning
  - c=4, c=8, c=16, c=22 realistic stochastic agentic/reasoning workload (T=0.7,
    ~3.5K shared system/repo prefix + unique task prompts) designed to match
    production acceptance rates (~2.5-2.9 tok/step) and concurrency up to 22.
"""
import argparse
import concurrent.futures
import json
import re
import statistics
import sys
import time
import urllib.request
import os as _os
def _auth_headers(extra=None):
    h = dict(extra or {})
    k = _os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        h["Authorization"] = f"Bearer {k}"
    return h



BASE_METRICS = [
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_verified_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
]


def get_metrics(base_url: str) -> dict:
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base_url}/metrics", headers=_auth_headers()), timeout=10) as r:
            txt = r.read().decode("utf-8", errors="ignore")
    except Exception:
        txt = ""
    out: dict = {}
    for k in BASE_METRICS:
        matches = re.findall(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        out[k] = sum(float(x) for x in matches) if matches else 0.0
    per_pos_acc: dict[int, float] = {}
    for pos, val in re.findall(
        r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)',
        txt,
        re.M,
    ):
        per_pos_acc[int(pos)] = per_pos_acc.get(int(pos), 0.0) + float(val)
    per_pos_ver: dict[int, float] = {}
    for pos, val in re.findall(
        r'^vllm:spec_decode_num_verified_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)',
        txt,
        re.M,
    ):
        per_pos_ver[int(pos)] = per_pos_ver.get(int(pos), 0.0) + float(val)
    out["per_pos_acc"] = per_pos_acc
    out["per_pos_ver"] = per_pos_ver
    return out


def wait_idle(base_url: str, timeout_s: int = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        m = get_metrics(base_url)
        if m["vllm:num_requests_running"] == 0 and m["vllm:num_requests_waiting"] == 0:
            return
        time.sleep(0.5)
    raise RuntimeError("Server not idle (foreign requests running/waiting)")


def diff_spec(m0: dict, m1: dict, wall_s: float) -> dict:
    drafts = m1["vllm:spec_decode_num_drafts_total"] - m0["vllm:spec_decode_num_drafts_total"]
    draft_toks = m1["vllm:spec_decode_num_draft_tokens_total"] - m0["vllm:spec_decode_num_draft_tokens_total"]
    acc_toks = m1["vllm:spec_decode_num_accepted_tokens_total"] - m0["vllm:spec_decode_num_accepted_tokens_total"]
    ver_toks = m1["vllm:spec_decode_num_verified_tokens_total"] - m0["vllm:spec_decode_num_verified_tokens_total"]
    gen_toks = m1["vllm:generation_tokens_total"] - m0["vllm:generation_tokens_total"]
    prompt_toks = m1["vllm:prompt_tokens_total"] - m0["vllm:prompt_tokens_total"]
    pc_q = m1["vllm:prefix_cache_queries_total"] - m0["vllm:prefix_cache_queries_total"]
    pc_h = m1["vllm:prefix_cache_hits_total"] - m0["vllm:prefix_cache_hits_total"]

    mean_acc_len = (1.0 + acc_toks / drafts) if drafts > 0 else 1.0
    acc_rate = (acc_toks / draft_toks) if draft_toks > 0 else 0.0
    eff_k = (draft_toks / drafts) if drafts > 0 else 0.0
    per_pos = {}
    all_pos = sorted(set(m1["per_pos_acc"].keys()) | set(m1["per_pos_ver"].keys()))
    for p in all_pos:
        da = m1["per_pos_acc"].get(p, 0.0) - m0["per_pos_acc"].get(p, 0.0)
        dv = m1["per_pos_ver"].get(p, 0.0) - m0["per_pos_ver"].get(p, 0.0)
        if dv > 0:
            per_pos[str(p)] = round(da / dv, 3)
        elif drafts > 0:
            per_pos[str(p)] = round(da / drafts, 3)
    return {
        "drafts": int(drafts),
        "eff_k": round(eff_k, 2),
        "mean_acc_len": round(mean_acc_len, 3),
        "draft_acc_rate": round(acc_rate, 3),
        "per_pos_acc": per_pos,
        "server_gen_toks": int(gen_toks),
        "server_gen_tps": round(gen_toks / max(wall_s, 1e-6), 2),
        "server_prompt_toks": int(prompt_toks),
        "prefix_hit_rate": round(pc_h / pc_q, 3) if pc_q > 0 else 0.0,
    }


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 384,
    reasoning_effort: str | None = "none",
    temperature: float = 0.0,
    seed: int | None = 42,
    timeout: int = 300,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=_auth_headers({"Content-Type": "application/json"}),
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    usage = None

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
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_time = ((t_last or t_end) - t_first) if t_first and (t_last or t_end) > t_first else 1e-6
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    decode_tps = max(comp_toks - 1, 1) / gen_time if comp_toks > 1 else comp_toks / gen_time
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "wall_s": round(t_end - t0, 3),
    }


def make_shared_system_context(salt: str, n_blocks: int = 16) -> str:
    """~3.5K token shared system/repo context, realistic for agentic loops."""
    lines = [
        f"You are an autonomous software architect and systems analyst (session={salt}).",
        "Below is the reference architecture specification for our distributed scheduler:",
    ]
    for i in range(n_blocks):
        lines.append(
            f"### Subsystem {i:02d}: CoordinatorShard_{i:02d}\n"
            f"- Lease TTL: {30 + i * 5}s, Heartbeat interval: {2 + (i % 4)}s, Max inflight RPCs: {64 + i * 16}\n"
            f"- Retry policy: exponential backoff base={100 + i * 25}ms cap={5000 + i * 500}ms jitter=full\n"
            f"- Storage engine: WAL segment size {16 + (i % 8) * 8}MiB, fsync_group_commit_us={250 + i * 50}\n"
            f"- Known failure mode FM-{i:02d}: split-brain under asymmetric packet drop > {15 + i}% "
            f"when quorum witness node-{i % 5} lags behind committed raft index by more than {128 + i * 32} entries.\n"
            f"- Telemetry counters: rpc_queue_depth_{i}, wal_stall_ms_{i}, compaction_debt_mb_{i}, lease_renew_err_{i}.\n"
        )
    return "\n".join(lines)


DIVERSE_TASKS = [
    "Design a lock-free ring buffer and trace three subtle memory-ordering bugs under ARM64 weak memory.",
    "Compare Raft, Multi-Paxos, and Viewstamped Replication for leader failover latency under asymmetric partitions.",
    "Analyze why tail latency spikes during LSM-tree L0->L1 compaction and propose a token-bucket pacing algorithm.",
    "Explain subtle edge cases in POSIX advisory vs mandatory file locks across NFSv4 and local ext4 filesystems.",
    "Write a concrete postmortem analysis for a cascading retry storm caused by misconfigured circuit breakers.",
    "Derive the exact queueing delay trade-off between work-stealing and work-sharing schedulers under heavy-tailed jobs.",
    "Critique three approaches to distributed rate limiting (token bucket in Redis, gossip counters, local quota leases).",
    "Explain how TCP BBRv2 interacts with Cubic flows on a shallow-buffer 10GbE ToR switch and suggest mitigations.",
    "Design a deterministic simulation testing harness for a distributed KV store with fault injection and time warping.",
    "Compare copy-on-write B-trees, Bw-trees, and adaptive radix trees for in-memory transactional indexes.",
    "Analyze the trade-offs of epoch-based reclamation vs hazard pointers in concurrent hash tables.",
    "Explain how kernel page cache writeback throttling can cause multi-second stalls on unified-memory GPU hosts.",
    "Propose a zero-downtime schema migration protocol for a sharded relational database handling 50k TPS.",
    "Walk through how to diagnose false sharing and NUMA remote-memory bottlenecks using Linux perf counters.",
    "Design a hybrid clock (HLC) timestamp scheme for snapshot isolation and prove its causal consistency invariant.",
    "Evaluate three compression algorithms (LZ4, Zstd, Snappy) for WAL replication over a 25GbE WAN link.",
    "Explain why speculative execution and branch mispredictions matter in tight hash-join inner loops.",
    "Design an admission control controller using Little's Law and gradient-based concurrency limits (Vegas/Gradient2).",
    "Analyze how io_uring submission queue polling changes CPU utilization profiles for NVMe storage servers.",
    "Explain the failure modes of distributed locks backed by etcd leases when GC pauses exceed the lease TTL.",
    "Compare consistent hashing with bounded loads vs Rendezvous hashing for stateful shard placement.",
    "Propose an observability sampling strategy (head vs tail sampling) that captures 100% of p99 latency outliers.",
]


def run_single_prompt(base_url: str, model: str, salt: str, reasoning_effort: str, prompt: str, reps: int = 2, max_tokens: int = 512) -> dict:
    wait_idle(base_url)
    runs = []
    m0 = get_metrics(base_url)
    t_wall0 = time.perf_counter()
    for r in range(reps):
        msgs = [{"role": "user", "content": f"[run {r} salt {salt}] {prompt}"}]
        res = stream_chat(
            base_url, model, msgs,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=0.0,
            seed=100 + r,
        )
        runs.append(res)
    wall = time.perf_counter() - t_wall0
    m1 = get_metrics(base_url)
    spec = diff_spec(m0, m1, wall)
    med_tps = round(statistics.median([x["decode_tps"] for x in runs]), 2)
    med_ttft = round(statistics.median([x["ttft_s"] for x in runs]), 3)
    return {
        "median_decode_tps": med_tps,
        "runs_decode_tps": [x["decode_tps"] for x in runs],
        "median_ttft_s": med_ttft,
        "completion_tokens": [x["completion_tokens"] for x in runs],
        "spec": spec,
    }


def run_single(base_url: str, model: str, salt: str, reasoning_effort: str, reps: int = 2, max_tokens: int = 512) -> dict:
    prompt_base = (
        f"Context tag {salt}. Write a thorough technical explanation of how RoCEv2 lossless Ethernet "
        f"flow control (PFC + ECN/DCQCN) works in a 2-node GPU cluster, including congestion notification "
        f"packets, pause frames, head-of-line blocking, and tuning guidelines."
    )
    return run_single_prompt(base_url, model, salt, reasoning_effort, prompt_base, reps=reps, max_tokens=max_tokens)


def run_concurrent_realistic(
    base_url: str,
    model: str,
    n: int,
    salt: str,
    shared_sys: str,
    max_tokens: int = 384,
    temperature: float = 0.7,
    reasoning_effort: str = "medium",
) -> dict:
    wait_idle(base_url)
    # Prime prefix cache with one tiny request first so all concurrent requests hit shared_sys
    _ = stream_chat(
        base_url, model,
        [{"role": "system", "content": shared_sys}, {"role": "user", "content": f"Acknowledge {salt}."}],
        max_tokens=8, reasoning_effort="none", temperature=0.0, seed=1,
    )
    wait_idle(base_url)

    m0 = get_metrics(base_url)
    t0 = time.perf_counter()

    def one(i: int) -> dict:
        task = DIVERSE_TASKS[i % len(DIVERSE_TASKS)]
        msgs = [
            {"role": "system", "content": shared_sys},
            {
                "role": "user",
                "content": (
                    f"[Worker #{i:02d} salt={salt}-c{n}] Referencing Subsystem {i % 16:02d}, {task} "
                    f"Give concrete reasoning, trade-offs, and a concise implementation checklist."
                ),
            },
        ]
        return stream_chat(
            base_url, model, msgs,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            seed=1000 + n * 100 + i,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(one, range(n)))
    wall = time.perf_counter() - t0
    m1 = get_metrics(base_url)
    spec = diff_spec(m0, m1, wall)

    total_comp = sum(r["completion_tokens"] for r in results)
    agg_tps = round(total_comp / max(wall, 1e-6), 2)
    per_stream_tps = sorted(r["decode_tps"] for r in results)
    ttfts = sorted(r["ttft_s"] for r in results)
    p95_idx = min(len(ttfts) - 1, int(0.95 * len(ttfts)))
    return {
        "n": n,
        "wall_s": round(wall, 2),
        "total_comp_tokens": total_comp,
        "agg_tps": agg_tps,
        "median_stream_tps": round(statistics.median(per_stream_tps), 2),
        "min_stream_tps": per_stream_tps[0],
        "max_stream_tps": per_stream_tps[-1],
        "median_ttft_s": round(statistics.median(ttfts), 3),
        "p95_ttft_s": ttfts[p95_idx],
        "spec": spec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen-4")
    ap.add_argument("--label", required=True)
    ap.add_argument("--salt", default=str(int(time.time())))
    ap.add_argument("--concurrencies", default="4,8,16,22")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    shared_sys = make_shared_system_context(args.salt)

    print(f"=== Benchmark [{args.label}] url={args.url} salt={args.salt} ===", flush=True)
    # Warmup
    wait_idle(args.url)
    _ = stream_chat(
        args.url, args.model,
        [{"role": "user", "content": f"Warmup {args.salt}: list 5 prime numbers."}],
        max_tokens=32, reasoning_effort="none", temperature=0.0,
    )

    out: dict = {"label": args.label, "salt": args.salt, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    c1_code = run_single_prompt(
        args.url, args.model, args.salt, "none",
        prompt=(
            "Write a clean, self-contained Python LRU cache with TTL expiration using "
            "collections.OrderedDict, supporting get, put, delete, stats, and thread safety "
            "with threading.RLock. Include comprehensive docstrings and unit tests."
        ),
        reps=2, max_tokens=512,
    )
    print(
        f"  c=1 code     (T=0): decode={c1_code['median_decode_tps']:6.2f} tok/s "
        f"(runs={c1_code['runs_decode_tps']}) ttft={c1_code['median_ttft_s']:.3f}s | "
        f"eff_k={c1_code['spec']['eff_k']} acc_len={c1_code['spec']['mean_acc_len']:.2f} "
        f"acc_rate={c1_code['spec']['draft_acc_rate']*100:.1f}%",
        flush=True,
    )
    out["c1_code"] = c1_code

    c1_nt = run_single(args.url, args.model, args.salt, "none", reps=2, max_tokens=512)
    print(
        f"  c=1 prose    (T=0): decode={c1_nt['median_decode_tps']:6.2f} tok/s "
        f"(runs={c1_nt['runs_decode_tps']}) ttft={c1_nt['median_ttft_s']:.3f}s | "
        f"eff_k={c1_nt['spec']['eff_k']} acc_len={c1_nt['spec']['mean_acc_len']:.2f} "
        f"acc_rate={c1_nt['spec']['draft_acc_rate']*100:.1f}%",
        flush=True,
    )
    out["c1_nothink"] = c1_nt

    c1_th = run_single(args.url, args.model, args.salt, "low", reps=2, max_tokens=512)
    print(
        f"  c=1 think    (T=0): decode={c1_th['median_decode_tps']:6.2f} tok/s "
        f"(runs={c1_th['runs_decode_tps']}) ttft={c1_th['median_ttft_s']:.3f}s | "
        f"eff_k={c1_th['spec']['eff_k']} acc_len={c1_th['spec']['mean_acc_len']:.2f} "
        f"acc_rate={c1_th['spec']['draft_acc_rate']*100:.1f}%",
        flush=True,
    )
    out["c1_think"] = c1_th

    out["concurrent"] = {}
    for c in concs:
        res = run_concurrent_realistic(
            args.url, args.model, c, args.salt, shared_sys,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
        )
        sp = res["spec"]
        print(
            f"  c={c:<2d} realistic(T={args.temperature}): agg={res['agg_tps']:7.2f} tok/s "
            f"(srv={sp['server_gen_tps']:7.2f}) med_stream={res['median_stream_tps']:5.2f} "
            f"ttft_med={res['median_ttft_s']:.2f}s p95={res['p95_ttft_s']:.2f}s | "
            f"eff_k={sp['eff_k']} acc_len={sp['mean_acc_len']:.2f} "
            f"acc_rate={sp['draft_acc_rate']*100:.1f}% pfx={sp['prefix_hit_rate']*100:.0f}% "
            f"wall={res['wall_s']:.1f}s",
            flush=True,
        )
        out["concurrent"][str(c)] = res

    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
