#!/usr/bin/env python3
"""Send N long, cache-disjoint chat requests at the same time and check each one.

Each prompt starts with a unique tag (so no request reuses another's prefix cache) and hides
one "vault code" needle at a different depth. While the requests run, /metrics is polled to
confirm they were resident together (num_requests_running == N, no preemptions) and to record
peak KV usage. Stdlib only.

  python3 tools/long_concurrency_probe.py                     # 2 x ~258K tokens
  python3 tools/long_concurrency_probe.py --tokens 32000      # quick dry run
  python3 tools/long_concurrency_probe.py --followup          # then resend with a new question (prefix-cache check)
"""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("GLIMMER_BASE_URL", "http://127.0.0.1:6005")
MODEL = "muse-glimmer-1.5-30b"
COLORS = "amber azure crimson ivory jade cobalt scarlet olive teal umber violet slate".split()
THINGS = "falcon lantern harbor quarry orchard beacon glacier meadow canyon furnace ledger compass".split()


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def count_tokens(text):
    with post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False}) as r:
        return json.load(r)["count"]


def filler_line(rng, i):
    return (f"Log {i:06d}: the {rng.choice(COLORS)} {rng.choice(THINGS)} in sector "
            f"{rng.randint(10, 999)} reported reading {rng.randint(1000, 99999)} at "
            f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}.\n")


def build_prompt(tag, target_tokens, depth, code, seed):
    rng = random.Random(seed)
    sample = "".join(filler_line(rng, i) for i in range(200))
    per_line = count_tokens(sample) / 200
    n = int(target_tokens / per_line)
    rng = random.Random(seed)
    lines = [f"Archive {tag}. Read the whole archive carefully.\n"]
    lines += [filler_line(rng, i) for i in range(n)]
    lines.insert(int(len(lines) * depth), f"IMPORTANT: the vault code for archive {tag} is {code}.\n")
    body = "".join(lines)
    # Trim or pad to land near the target.
    toks = count_tokens(body)
    while toks > target_tokens:
        cut = max(1, int((toks - target_tokens) / per_line) + 1)
        keep = [l for l in body.splitlines(keepends=True)]
        needle_idx = next(i for i, l in enumerate(keep) if l.startswith("IMPORTANT"))
        keep = keep[:max(needle_idx + 1, len(keep) - cut)]
        body = "".join(keep)
        toks = count_tokens(body)
    return body, toks


def metrics_snapshot():
    out = {}
    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as r:
        for line in r.read().decode().splitlines():
            m = re.match(r"^(vllm:[a-z_]+)\{[^}]*\} ([0-9.e+-]+)$", line)
            if m and m.group(1) in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                                    "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
                                    "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def run_request(idx, prompt, question, max_tokens, results):
    body = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "reasoning_effort": "low",
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt + "\n\n" + question}]}
    t0 = time.time()
    ttft, content, reasoning, usage, err = None, [], [], None, None
    try:
        with post("/v1/chat/completions", body) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    if (d.get("content") or d.get("reasoning")) and ttft is None:
                        ttft = time.time() - t0
                    content.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning") or "")
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    results[idx] = {"ttft_s": ttft, "total_s": time.time() - t0, "content": "".join(content).strip(),
                    "reasoning_chars": len("".join(reasoning)), "usage": usage, "error": err}


def run_round(label, prompts, questions, codes, max_tokens):
    results = [None] * len(prompts)
    peak = {"running": 0.0, "waiting": 0.0, "kv": 0.0}
    stop = threading.Event()
    m0 = metrics_snapshot()

    def poll():
        while not stop.is_set():
            try:
                s = metrics_snapshot()
                peak["running"] = max(peak["running"], s.get("vllm:num_requests_running", 0))
                peak["waiting"] = max(peak["waiting"], s.get("vllm:num_requests_waiting", 0))
                peak["kv"] = max(peak["kv"], s.get("vllm:kv_cache_usage_perc", 0))
            except Exception:  # noqa: BLE001
                pass
            stop.wait(2)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    threads = [threading.Thread(target=run_request, args=(i, p, q, max_tokens, results))
               for i, (p, q) in enumerate(zip(prompts, questions))]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    poller.join()
    m1 = metrics_snapshot()
    ok = True
    print(f"\n== {label}: wall {time.time() - t0:.1f}s, peak running {peak['running']:.0f}, "
          f"peak waiting {peak['waiting']:.0f}, peak KV usage {peak['kv'] * 100:.1f}%, preemptions "
          f"+{m1.get('vllm:num_preemptions_total', 0) - m0.get('vllm:num_preemptions_total', 0):.0f}, "
          f"prefix-cache hits +{m1.get('vllm:prefix_cache_hits_total', 0) - m0.get('vllm:prefix_cache_hits_total', 0):.0f}"
          f" of +{m1.get('vllm:prefix_cache_queries_total', 0) - m0.get('vllm:prefix_cache_queries_total', 0):.0f} queried")
    for i, r in enumerate(results):
        found = codes[i] in r["content"]
        ok &= found and r["error"] is None
        u = r["usage"] or {}
        print(f"  req {i}: prompt {u.get('prompt_tokens')} tok, completion {u.get('completion_tokens')}, "
              f"TTFT {r['ttft_s'] if r['ttft_s'] is None else round(r['ttft_s'], 1)} s, "
              f"total {r['total_s']:.1f} s, needle {'FOUND' if found else 'MISSING'}"
              f"{', error ' + r['error'] if r['error'] else ''}")
        print(f"         answer: {r['content'][:160]!r}")
    return ok, peak, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=258000, help="prompt tokens per request")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--followup", action="store_true", help="resend the same archives with a new question")
    ap.add_argument("--json", default="", help="write results here")
    a = ap.parse_args()

    run_id = f"{int(time.time()) % 100000:05d}"
    prompts, codes = [], []
    for i in range(a.n):
        tag = f"R{run_id}-{i}"
        code = f"{random.Random(i + 7).randint(100000, 999999)}"
        depth = (i + 1) / (a.n + 1)
        p, toks = build_prompt(tag, a.tokens, depth, code, seed=hash(tag) & 0xFFFF)
        print(f"built {tag}: {toks} tokens, needle at {depth:.0%}")
        prompts.append(p)
        codes.append(code)
    q = "What is the vault code for this archive? Reply with only the code."
    ok, peak, res = run_round(f"{a.n} x ~{a.tokens} cold, concurrent", prompts, [q] * a.n, codes, a.max_tokens)
    out = {"cold": {"peak": peak, "results": res}}
    if a.followup:
        q2 = "Quote the IMPORTANT line from this archive exactly, including the vault code."
        ok2, peak2, res2 = run_round("follow-up (same archives, new question)", prompts, [q2] * a.n, codes, a.max_tokens)
        ok &= ok2
        out["followup"] = {"peak": peak2, "results": res2}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    concurrent = peak["running"] >= a.n
    print(f"\nRESULT: {'PASS' if ok and concurrent else 'FAIL'} "
          f"(needles {'ok' if ok else 'missing/errors'}, ran concurrently: {concurrent})")
    sys.exit(0 if ok and concurrent else 1)


if __name__ == "__main__":
    main()
