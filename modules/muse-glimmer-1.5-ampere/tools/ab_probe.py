#!/usr/bin/env python3
"""A/B probe for engine flags: reports ms per decode step, not just tok/s.

Decode tok/s moves with DFlash-2 draft acceptance, which changes with sampling. A decode step
(one draft + one verify pass) costs the same whatever is accepted, so ms/step is the number to
compare between arms. Prompts are greedy; long prompts are cache-disjoint and carry a needle.

  python3 tools/ab_probe.py --label baseline --json benchmarks/ab/baseline.json
"""
import argparse
import json
import statistics
import threading
import time

import long_concurrency_probe as lcp

SHORT = {
    "code": "Write a Python LRU cache class with get/put in O(1) using a dict and a doubly linked "
            "list, plus 5 unittest tests. Output only code.",
    "prose": "Write a 400-word essay on why lighthouses were important to 19th-century shipping.",
}
ASK = ("State the vault code for this archive first. Then write about 300 words describing the "
       "structure of these log lines.")
DRAFTS = "vllm:spec_decode_num_drafts_total"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"


def counters():
    out = {}
    with lcp.urllib.request.urlopen(lcp.BASE + "/metrics", timeout=10) as r:
        for line in r.read().decode().splitlines():
            name = line.split("{")[0]
            if name in (DRAFTS, ACCEPTED):
                out[name] = float(line.split()[-1])
    return out


def stream(prompt, max_tokens):
    body = {"model": lcp.MODEL, "stream": True, "temperature": 0, "max_tokens": max_tokens,
            "reasoning_effort": "low", "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}]}
    t0, first, usage, text, think = time.time(), None, None, [], []
    with lcp.post("/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning"):
                    first = first or time.time()
                text.append(d.get("content") or "")
                think.append(d.get("reasoning") or "")
    end = time.time()
    return {"prompt": usage["prompt_tokens"], "completion": usage["completion_tokens"],
            "ttft": first - t0, "decode_s": end - first, "text": "".join(text),
            "reasoning": "".join(think)}


def single(prompt, max_tokens):
    m0 = counters()
    r = stream(prompt, max_tokens)
    m1 = counters()
    # The first token comes from prefill, so every draft belongs to the decode window.
    r["steps"] = m1[DRAFTS] - m0[DRAFTS]
    r["ms_step"] = r["decode_s"] / r["steps"] * 1000
    r["tok_step"] = 1 + (m1[ACCEPTED] - m0[ACCEPTED]) / r["steps"]
    r["tps"] = (r["completion"] - 1) / r["decode_s"]
    r["prefill_tps"] = r["prompt"] / r["ttft"]
    return r


def show(name, runs):
    med = {k: statistics.median(x[k] for x in runs)
           for k in ("ms_step", "tps", "tok_step", "prefill_tps", "ttft")}
    spread = [round(x["ms_step"], 1) for x in runs]
    print(f"{name:10s} ms/step {med['ms_step']:6.1f} {spread}  tok/s {med['tps']:6.1f}  "
          f"tok/step {med['tok_step']:5.2f}  prefill {med['prefill_tps']:6.0f} tok/s  "
          f"TTFT {med['ttft']:.2f}s", flush=True)
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--lengths", type=int, nargs="*", default=[8000, 32000, 100000])
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = {"label": a.label, "summary": {}, "runs": {}, "needles_ok": True}

    for p in SHORT.values():  # warm-up: kernel JIT and graph replay
        stream(p, 256)
    warm, _ = lcp.build_prompt(f"WARM-{time.time()}", 6000, 0.5, "111111", 1)
    stream(warm + "\n\n" + ASK, 64)

    for name, p in SHORT.items():
        runs = [single(p, 800) for _ in range(a.repeats)]
        out["runs"][name], out["summary"][name] = runs, show(name, runs)

    for n in a.lengths:
        runs = []
        for i in range(2 if n > 50000 else a.repeats):
            code = str(200000 + n + i)
            # Fixed seed per (length, repeat): every arm reads the same text after the unique tag.
            p, _ = lcp.build_prompt(f"{a.label}-{time.time():.0f}-{i}", n, 0.4, code, n + i)
            # Reasoning counts against max_tokens; 500 sometimes ended before the answer began.
            r = single(p + "\n\n" + ASK, 1500)
            r["needle"] = code in r["text"]
            out["needles_ok"] &= r["needle"]
            runs.append(r)
        out["runs"][str(n)], out["summary"][str(n)] = runs, show(f"{n // 1000}K", runs)

    # Two short streams together: aggregate rate, the deployment's max concurrency.
    pair = [None, None]
    prompts = list(SHORT.values())
    t0, m0 = time.time(), counters()
    ts = [threading.Thread(target=lambda i=i: pair.__setitem__(i, stream(prompts[i], 800))) for i in (0, 1)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    agg = sum(r["completion"] for r in pair) / (time.time() - t0)
    out["summary"]["pair_tps"] = agg
    print(f"2 streams  {agg:.0f} tok/s aggregate   needles {'ok' if out['needles_ok'] else 'MISSING'}")

    for runs in out["runs"].values():
        for r in runs:
            r["text"], r["reasoning"] = r["text"][:300], r["reasoning"][:300]
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
