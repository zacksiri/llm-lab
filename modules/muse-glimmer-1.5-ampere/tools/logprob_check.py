#!/usr/bin/env python3
"""Score a fixed text (files in this repo) and compare per-token log-probabilities with a reference
server's. Catches kernels that are fast but wrong. Without --ref it only writes the file.

  GLIMMER_BASE_URL=http://127.0.0.1:6002 python3 tools/logprob_check.py --out ref.json
"""
import argparse
import json
import math
import os
from pathlib import Path

import long_concurrency_probe as lcp

HERE = Path(__file__).resolve().parent
TEXTS = [HERE / "smoke.py", HERE.parent / "NOTICE", HERE.parent / "LICENSE",
         HERE.parent.parent.parent / "notes/qwen3.8-flash-next-investigation.md"]


def score(text):
    body = {"model": lcp.MODEL, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1}
    with lcp.post("/v1/completions", body) as r:
        rows = json.load(r)["choices"][0]["prompt_logprobs"]
    out = []
    for row in rows[1:]:  # the first token has no prediction
        items = list(row.items())
        # The actual token comes first; rank 1 is the model's own top choice.
        top = next(t for t, v in items if v["rank"] == 1)
        out.append([items[0][0], items[0][1]["logprob"], top])
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ref")
a = ap.parse_args()
got = {p.name: score(p.read_text()[:24000]) for p in TEXTS}
json.dump(got, open(a.out, "w"))
flat = [x for rows in got.values() for x in rows]
nll = -sum(x[1] for x in flat) / len(flat)
print(f"logprobs   {len(flat)} tokens, mean NLL {nll:.4f}", end="")
if a.ref and os.path.exists(a.ref):
    ref = [x for rows in json.load(open(a.ref)).values() for x in rows]
    assert [x[0] for x in ref] == [x[0] for x in flat], "token mismatch with reference"
    rnll = -sum(x[1] for x in ref) / len(ref)
    agree = sum(x[2] == y[2] for x, y in zip(flat, ref)) / len(ref)
    print(f", vs reference: dNLL {nll - rnll:+.4f}, top-1 agreement {agree:.2%}", end="")
assert math.isfinite(nll)
print()
