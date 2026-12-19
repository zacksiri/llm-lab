# Inkling 2 Mini vLLM BF16 capacity probe

Patched vLLM preview on two RTX A4500s, TP2, text only, DSpark off, decode-only CUDA graphs, 2,048-token chunks, one active sequence, async scheduling off, GPU memory utilization 0.90. Both KV and short-convolution cache remain BF16. The settings above describe the original single-request probe. The live profile now uses the two-slot configuration described below.

- vLLM finalized `--max-model-len auto` at **274,304 tokens** (prompt plus generation) after graph capture/warmup. KV pool: 6,080 blocks / 5.94 GiB per GPU.
- `nvidia-smi` observed 15,792 MiB per GPU after startup and 16,330 MiB peak per GPU during the probes (250 ms sampling), out of 20,470 MiB per GPU.
- Text and tool round trip passed. Pi defaults to `local-vllm/inkling-2-mini` with a conservative 200,000-token window.

| Prompt tokens | Completion tokens | First generated token | Total | Archive phrase |
|---:|---:|---:|---:|---|
| 199,878 | 112 | 55.6 s | 57.6 s | Exact |
| 273,571 | 105 | 88.5 s | 90.5 s | Exact |

First-token latency includes a reasoning token. Requests used distinct cache salts. An initial 32-token completion cap on the 199,878-token input was exhausted during reasoning; the retry used a 512-token budget. Results are two synthetic retrieval checks, not a broad long-context quality or throughput benchmark.

## Two-slot test at 93% VRAM budget

Active profile: `../../compose.yaml` includes `../../compose.inkling.vllm.yaml` with `../../.env.inkling-vllm-probe`: 200,000 tokens per request, two active slots, 2,048-token chunks and async scheduling off. The pool grew to 6,352 blocks / **6.20 GiB per GPU**, with **16,592 MiB** observed peak total VRAM per GPU. Details are in `concurrent-93/`.

| Cold prompt pair | Retrieval | Overlap | Preemptions |
|---|---|---|---:|
| 199,367 and 199,366 | Exact, both | None; the second queued (55.0 s and 112.0 s TTFT) | 0 |
| 63,872 and 63,871 | Exact, both | 41 half-second samples with both active | 0 |

Concurrent prompt admission remains enabled with its full-input check. These results establish two active slots for moderate prompts and 200K per request individually, not two simultaneously resident 200K contexts.

Rollback: restore `compose.yaml` to include `compose.inkling-tp.yaml`, then `docker compose stop -t 30 llm` from `~/llm` to let `llm.service` recreate it. Restore Pi's `defaultProvider` to `local-llama-tp` if rolling back.
