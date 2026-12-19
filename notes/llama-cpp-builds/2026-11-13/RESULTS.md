# llama.cpp b11913 versus b12352 — 2026-11-13

## Decision

Leave b12352 running. Only the image tag in `/home/zacksiri/llm/compose.yaml` changed. The old b11913 image remains local; `compose.original.yaml` preserves the pre-upgrade configuration.

The image pulled successfully with digest `sha256:972893f6c06ff28bca0d49ea5871941c67ccc2882a2acb0c501e01df3f5fb60e`. `/props` confirms `b12352-5676dfbe0`, two slots, and 200192-token capacity per slot. Health and systemd service checks pass. A JSON-mode chat smoke test returned `{"ok": true}`.

## Measurements

Reused the October benchmark script: synthetic prompts, 256 output tokens, 128-token warmup, three repetitions of each short workload, fixed seeds, one long/cached sequence, and one pair of concurrent requests. Both builds used the identical model path, snapshot `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`, with unchanged inference flags. The existing b11913 process was idle before measurement; b12352 was freshly initialized via the existing systemd supervisor. Both long-cold requests report zero cache hits.

| Workload | b11913 tokens/s | b12352 tokens/s | Change |
| --- | ---: | ---: | ---: |
| Greedy coding, median | 75.41 | 82.23 | +9.0% |
| Greedy reasoning, median | 64.99 | 73.34 | +12.8% |
| Sampled coding, median | 76.43 | 78.79 | +3.1% |
| Two concurrent requests, aggregate wall throughput | 76.89 | 104.18 | +35.5% |
| Cold 9636-token prefill | 1295.14 | 1293.70 | -0.1% |

Related cached follow-up TTFT: 0.774 -> 0.726 seconds. Exact cached repeat TTFT: 0.225 -> 0.208 seconds. Corresponding cache-hit counts matched (9120 and 9645).

These are initial workload measurements, not established general speedups: there was no reverse-order confirmation, the concurrent workload was measured once, sampling/output differences can affect speed, and temperature/clock effects were not controlled. No model-quality evaluation was performed. Historical October numbers should not be treated as the current baseline because the cached model snapshot has changed since then.

## Stability and cautions

- All benchmark requests and JSON chat smoke test passed. No OOM observed; benchmark requests reported zero graph reallocations.
- MTP remains active. Tensor-split backend sampling still falls back to CPU, as before.
- Post-suite free VRAM is extremely tight: about 34 MiB per A4500 on b12352 versus 40 MiB on this b11913 baseline. Do not increase context/batch settings based on these tests. Larger image inputs, actual 200k-token prompts, and long-duration stability remain untested.
- New-build GPUs reached approximately 80/77 C after the suite.

## Artifacts

`b11913.json`, `b12352.json`, per-build benchmark/server logs, `b12352-chat-smoke.json`, unchanged `benchmark.py`, and `compose.original.yaml`.

## Rollback

Change only the image tag in `/home/zacksiri/llm/compose.yaml` back to `ghcr.io/ggml-org/llama.cpp:server-cuda-b11913`, then:

```sh
cd /home/zacksiri/llm
docker compose stop -t 120 llm
# The existing llm.service supervisor restarts the stack after its 10-second delay.
# Wait for model initialization, then verify:
curl -f http://localhost:6001/health
```

Do not overwrite unrelated future configuration changes with the full backup. No systemd, GPU, or other system configuration was modified.
