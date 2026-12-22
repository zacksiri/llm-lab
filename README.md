# LLM Lab

Reproducible local inference experiments. Each module has its own build, runtime configuration, tests, and upstream attribution. No model weights or API keys are stored here.

| Module | What it runs |
| --- | --- |
| [Inkling 2 Mini on Ampere](modules/inkling2-mini-ampere/) | Patched vLLM on two SM86 GPUs: mixed INT8/BF16 KV, images, and optional DSpark. |
| [Qwen3.8-27B on Ampere](modules/qwen3.8-27b-ampere/) | Stock vLLM on two SM86 GPUs: GPTQ INT4, with optional INT8 KV, MTP, and vision. |
| [Qwen4-35B-A3B on Ampere](modules/qwen4-35b-a3b-ampere/) | Qwen4 vLLM preview on two SM86 GPUs: NVFP4 weights via Marlin, with optional MTP and FP8 KV. |
| [Muse Glimmer 1.5 on Ampere](modules/muse-glimmer-1.5-ampere/) | Qwen4 image plus vLLM PR #75696 on two SM86 GPUs: Meta NVFP4/MXFP8 via Humming, DFlash-2, images, and two concurrent 262K requests on BF16 KV (INT8 KV fallback). |

Cross-module investigations (Qwen3.8-Flash-Next, llama.cpp build comparisons) are in [`notes/`](notes/). Validated modules are promoted to the author's host deployment, which lives in a separate private repository.
