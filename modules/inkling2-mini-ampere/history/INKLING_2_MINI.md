# Inkling 2 Mini on this host

`compose.yaml` loads `compose.inkling.q4.yaml` as the default for `llm.service`. The API remains at `http://127.0.0.1:6001/v1` for Pi; the existing port mapping, tailnet gateway target and Prometheus target stay the same. New Pi sessions default to `local-llama/inkling-2-mini` with low thinking. Resumed sessions retain their previous model selection.

## Active: IQ4_NL at 200K

- Upstream `ggml-org` **IQ4_NL** (17.6 GB) on both RTX A4500s, with the existing BF16 vision projector on the A1000. The 16:33 layer split balances weight and KV memory. The slot is 200,192 tokens after llama.cpp alignment; Pi is configured conservatively at 200,000 total tokens and 8,192 maximum output tokens.
- Flash attention and FP16 KV are enabled. During startup the pipelined scratch allocation does not fit; llama.cpp retries successfully without pipeline parallelism. After the short tests each A4500 used about 16.5–16.7 GiB of 20 GiB. Text, vision and tool-call round trips passed.
- A 67,509-token cold prompt successfully retrieved a phrase near the start of the input: 269 seconds of prefill (251 tok/s) and 4.7 seconds of generation. The full 200K window has not been tested. The server has one slot, so other requests wait while a long prefill is running.
- To revert to Q8, change the include in `compose.yaml` to `compose.inkling.yaml`, stop the service container as below, and restore the Inkling entry in `~/.pi/agent/models.json` to `Q8_0` / `65536`. The API alias and Pi default do not change.

## Previous baseline: Q8_0 at 64K

- `ggml-org/Inkling-2-Mini-GGUF` **Q8_0** (27.8 GB) across both 20 GiB RTX A4500s, with the BF16 vision projector on the desktop RTX A1000. Layer split 12:37 puts 12 of the 24 physical weight layers on each A4500; the looped layers take extra runtime slots, not extra copies of their weights. Observed VRAM after the tests: 18,470 and 18,850 MiB of 20,470 MiB on the A4500s.
- One 65,536-token slot, FP16 KV cache, 512/128 batch/microbatch, 8 GiB host prompt cache, and an 8,192-token default generation ceiling. The model card advertises 1M tokens, but that was not configured or tested here. No Qwen MTP flags: Inkling's DSpark support was still a separate upstream PR.
- Upstream llama.cpp **b12602** binaries pinned by checksum in `Dockerfile.inkling`, reusing the CUDA 12.8 runtime from the prior Qwen image. The `server-cuda` image available during setup predated Inkling support. The installed NVIDIA 580 driver works with this container.
- Flash attention on gave about **31–34 tok/s decode** and **424–487 tok/s cold prefill** in two synthetic tests (1.2K and 9.9K input tokens, 192 generated tokens each). With flash attention off, the initial split gave about **26–27 tok/s decode** and **400–432 tok/s prefill**; llama.cpp also had to retry compute-buffer allocation without pipeline parallelism. The final configuration passed text, image and function-call tests with no allocation errors in the logs. Pi also successfully used its `read` tool with Inkling as the default model.
- The [historical Qwen tests](benchmarks/2026-11-13/RESULTS.md) were substantially faster (73–82 tok/s decode in single-request tests). These are different workloads, not a controlled model-quality or speed comparison. Inkling evaluates its middle layers three times per token. The current release's [early CUDA reports](https://github.com/ggml-org/llama.cpp/issues/32710) warrant retesting after llama.cpp updates or if longer requests become unstable.

## SGLang reference (not runnable on this host)

`compose.inkling.sglang.yaml` follows the [SGLang H200 Balanced recipe](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini) with four H200s (TP4/EP4), a 200K context cap, no DSpark, and a separate loopback endpoint at `127.0.0.1:6002`. It pins the preview image and the published model revision. On a compatible host, start it with `docker compose -f compose.inkling.sglang.yaml --profile h200 up -d`.

The pinned image's [Inkling expert loader](https://github.com/sgl-project/sglang/blob/03fde9cc392a5f84a54a365635ffed0061cdf1b8/python/sglang/srt/models/inkling_common/inkling2_moe.py#L458-L493) selects an SM90-specific Hopper path or supported Blackwell kernels, and rejects SM86 for the official checkpoint's NVFP4 experts. Generic Marlin or Triton flags don't change that model-specific check. This file was validated with Compose but not run. It isn't included by the default stack, and Pi still points to llama.cpp on port 6001.

## Experimental vLLM on Ampere

`compose.inkling.vllm.yaml` adapts the [community SM80 patches](https://github.com/snailbrainx/inkling-2-mini-sm80) at `23dbf478a5b9fc4dd314b26c9d58c94692c06395` in `~/Projects/inkling-2-mini-sm80`. It mounts the files on the exact upstream preview image instead of building vLLM. The official HF checkpoint (revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`) is cached under `models/inkling-2-mini-hf/`.

The trial profile uses both A4500s (TP2), 48,000 tokens of context (initially 32K), one active sequence, and no vision or DSpark. It binds only to `127.0.0.1:6002`. It now defaults to batch-one `FULL_DECODE_ONLY` CUDA graphs with Inductor compilation disabled. Set `INKLING_VLLM_GRAPH_MODE=NONE` for the no-graph baseline. It shares GPUs with the default stack and must not be started alongside it. Pi remains configured for llama.cpp on port 6001.

**Result: TP2 works on both SM86 A4500s.** The original overlay failed on the fused vocab-shard embedding and then on GA100-sized CUDA kernel configurations. The two local overlays under `artifacts/inkling-vllm/` select the native embedding path and cap the GEMV pipeline stages for SM86; the Compose file also sets smaller Humming MoE tiles and uses PyTorch NCCL. A separate BF16 NCCL all-reduce probe passed on this GPU pair.

Text, tool call, and tool-result round trips passed. Both engines recovered the same phrase from an identical cold 26,288-token prompt: **5.1 s vs 72.0 s** to first token (vLLM vs llama.cpp IQ4_NL), and **17.8 s vs 74.5 s** total. vLLM decode on that request was only about 6–7 tok/s in eager mode with DSpark off. These are single measurements with different model quantizations, not production latency estimates.

With batch-one CUDA graphs enabled and DSpark still off, the same prompt returned the same phrase and generated the same 83 tokens. Time to first token was **4.77 s**, and total time was **5.62 s**. Approximate decode throughput, excluding the first token, rose from **6.5 to 96 tok/s** on that request. Text and the tool round trip passed again. This is one matched prompt, not a broad benchmark.

Weights used 8.88 GiB per GPU. The KV pool fell from **50,319** to **49,794 tokens** with graphs, with 32,768 configured per request. Graph capture took about a second and used 0.06 GiB per GPU. 200K, vision, and DSpark were not tested. The experiment automatically restored the healthy 200K llama.cpp stack after the benchmark. Pi configuration was unchanged.

At the 48K setting vLLM reported a 68,846-token BF16 KV pool. A cold 43,538-token prompt correctly retrieved the test phrase in 12.4 seconds to first token (13.8 seconds total). The pinned Inkling attention code only enables FP8 KV on SM12x, not on the SM86 A4500s.

## Rebuild or roll back

Run `docker compose build` from `~/llm` to rebuild with the cached `artifacts/llama-b12602-bin-ubuntu-cuda-12.8-x64.tar.gz`. If missing, download it from the [b12602 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12602); the Dockerfile checks its SHA-256. Model files are in `models/inkling-2-mini/` with a `SHA256SUMS` manifest. Both weights and projector were verified before startup.

To restore Qwen, change the include in `~/llm/compose.yaml` to `compose.qwen.yaml`, then run `docker compose stop -t 120 llm` from `~/llm`. The existing `llm.service` supervisor restarts the stack after 10 seconds. Check `/health` and `/v1/models` on port 6001, then set `defaultModel` to `qwen3.8-27b` in `~/.pi/agent/settings.json`. Both Pi model definitions are retained for switching, but this endpoint serves only one model at a time.

Sources: [Thinking Machines model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [upstream GGUF calibration and sizes](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), [llama.cpp architecture support](https://github.com/ggml-org/llama.cpp/pull/32694), [DSpark PR](https://github.com/ggml-org/llama.cpp/pull/32218), [sampling recommendations](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support).
