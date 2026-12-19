# Inkling 2 Mini: deployment history

How Inkling 2 Mini was served on the author's two-A4500 host before this module existed, moved here on 2026-12-19
from the host's former `~/llm` deployment directory (paths in these files refer to it). Nothing here is needed to
run the module.

| Path | Contents |
| --- | --- |
| `INKLING_2_MINI.md` | Serving notes: llama.cpp first, then the patched vLLM preview with INT8 KV and DSpark |
| `INKLING_LLAMA_TP_PLAN.md`, `inkling-tp-mask-probe.cpp` | Plan and probe for tensor parallelism in llama.cpp |
| `benchmarks/inkling-vllm-bf16/` | BF16 KV capacity and long-context probes (vLLM preview, TP2) |
| `benchmarks/inkling-vllm-int8/` | Mixed INT8/BF16 KV runs: 250K retrieval, A/B sweeps, DSpark, vision, hardware audit |

All prompts in the benchmark logs are synthetic (filler text, needles, canned tool-call fixtures).
