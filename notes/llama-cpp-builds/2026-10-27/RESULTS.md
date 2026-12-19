# llama.cpp b10603 versus b11913 — 2026-10-27

## Decision

Keep `ghcr.io/ggml-org/llama.cpp:server-cuda-b11913` for now. It outperformed b10603 in the tested generation and concurrency workloads. This does not establish the root cause or a specific fix for upstream issue #28484.

Only the image tag in `/home/zacksiri/llm/compose.yaml` was changed. No model, inference flags, driver, systemd unit, or GPU configuration was changed. The old image is retained locally.

## Configuration and method

- Same cached Qwen3.8-27B UD-Q4_K_XL GGUF for all runs, snapshot `4ca720788d1e01f1bff70c033e0d0028fd02e502`.
- Two NVLink-connected RTX A4500s, tensor split 1,1; A1000 assigned to mmproj.
- Same 200192-token capacity per slot, two slots, Q8 K/V and draft caches, MTP maximum depth 3, temperature/top-k/top-p/min-p unchanged in the server command.
- Controlled request overrides: greedy temperature 0 and sampled temperature 1, top-k 20, top-p 0.95, min-p 0, fixed seeds. No probabilistic-draft option was enabled.
- Streaming `/completion`, 256 generated tokens per measured request, EOS ignored to hold output length constant; an unmeasured 128-token warmup precedes each suite.
- Three repetitions each of short greedy coding, short greedy reasoning, and sampled coding. Fresh server initialization before each suite.
- One cold 9636-token synthetic inventory prompt, a related cached follow-up, an exact cached repeat, and two concurrent 256-token requests per suite.
- Test order: b10603, b11913, b10603 confirmation. All completed suites exited successfully.
- An initial attempt was interrupted when a direct container restart caused the existing systemd supervisor to restart the stack again. It was discarded; all results below are from subsequent complete runs.

## Results

Short single-request figures are median server-reported generation tokens/sec. Concurrent figures are total 512 output tokens divided by the wall time until both requests finish, including prompt processing.

| Workload | b10603 initial | b11913 | Change vs initial | b10603 confirmation |
| --- | ---: | ---: | ---: | ---: |
| Greedy coding | 70.89 | 77.48 | +9.3% | 68.83 |
| Greedy reasoning | 61.26 | 71.50 | +16.7% | 59.32 |
| Temperature-one coding | 69.22 | 70.78 | +2.3% | 68.60 |
| Two concurrent requests, aggregate | 70.08 | 79.62 | +13.6% | 69.92 |

Temperature-one improvement is small relative to workload variance; three seed samples do not establish a statistically reliable gain. The greedy improvements were consistent across the three repetitions and persisted against the reverse-order baseline check.

| Long/cached workload | b10603 initial | b11913 |
| --- | ---: | ---: |
| 9636-token cold prompt processing, tokens/sec | 1211.79 | 1281.73 |
| Cold prompt time to first streamed content | 8.093 s | 7.635 s |
| Related follow-up time to first streamed content | 0.825 s | 0.754 s |
| Exact cached repeat time to first streamed content | 0.237 s | 0.219 s |
| Cold-prompt generation, tokens/sec | 55.54 | 63.42 |
| Related follow-up generation, tokens/sec | 58.02 | 62.89 |
| Exact cached repeat generation, tokens/sec | 58.05 | 62.77 |

Cache reuse counts matched: 9120 cached tokens for the related follow-up and 9645 for the exact repeat. The cold requests had zero cached tokens.

## Stability, compatibility, and limitations

- b11913 initialized with the original configured context capacity, without OOM or inference errors in this test. Inference logs reported zero graph reallocations during measured requests.
- MTP remained active. Backend sampling still falls back to CPU with tensor splitting; that is not newly introduced by b11913.
- Per-A4500 free VRAM after the suite was approximately 86 MiB on b11913 versus 108 MiB on the first b10603 suite. Headroom remains extremely tight; do not infer that larger batches or more allocations are safe.
- GPUs reached approximately 79–80 C on the warmer card. No clock/power controls were changed. The reverse-order baseline helps check for temperature/order effects, but these are not precision laboratory measurements.
- Generated text was not generally bit-identical across versions, even at temperature zero. Greedy coding acceptance was nearly unchanged, while other workloads differed modestly. These are fixed-prompt/output-length workload benchmarks, not identical-token replay or a model-quality evaluation.
- Largest actual prompt tested was about 9.6k tokens. Although the original 200k-per-slot capacity was allocated successfully, actual 200k-token prompts, large image inputs, and long-duration stability were not tested.
- After returning to b11913, `/health` passed, and a `/v1/chat/completions` request with JSON response formatting returned exactly `{"ok": true}`. `llm.service` remained active.

## Artifacts and reproduction

- `benchmark.py`: synthetic fixtures and HTTP benchmark runner.
- `b10603.json`, `b11913.json`, `b10603-confirm.json`: raw final responses, timing measurements, output text/hashes, GPU snapshots, and summaries.
- `*-benchmark.log`: per-request timing output.
- `*-server.log`: server logs captured after the suites.
- `b11913-startup.log`, `b11913-chat-smoke.json`, `pull.log`.
- `compose.original.yaml`: original b10603 configuration.

To benchmark an idle, freshly initialized server with the same script:

```sh
python3 ~/llm/benchmarks/2026-10-27/benchmark.py NEW_LABEL
```

A fresh server is important for the cold-prompt comparison; otherwise the host prompt cache may retain the synthetic long prompt.

## Rollback

The stack is managed by `llm.service` (`Restart=always`, foreground Compose). Do not directly run a container restart and assume it is the only restart: the foreground Compose process exiting triggers its systemd lifecycle, including Compose down and a delayed restart.

To restore the exact original compose file and let the existing supervisor bring up b10603:

```sh
cp ~/llm/benchmarks/2026-10-27/compose.original.yaml ~/llm/compose.yaml
docker compose -f ~/llm/compose.yaml stop -t 120 llm
# Allow roughly 20–40 seconds for the existing supervisor and model startup.
curl -f http://localhost:6001/health
curl -s http://localhost:6001/props | python3 -c 'import json,sys; print(json.load(sys.stdin)["build_info"])'
```

If future unrelated compose changes have been made, change only the image tag back to b10603 rather than overwriting those changes with this backup.
