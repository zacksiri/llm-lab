# Muse Glimmer 1.5 30B on two RTX A4500s

Lab profile for the NVLink-connected SM86 pair (20 GiB per card), with a loopback API on port **6005**. It serves
Meta's [NVFP4 ModelOpt checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604)
with its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43)
on the same `vllm/vllm-openai:qwen4` image (`5db74326…`, vLLM `0.1.dev26393+gf247de72b`) that `llm.service` runs. The
target, **two concurrent 262,144-token requests**, is met with a BF16 KV cache.

On SM86 every quantized layer runs weight-only through Marlin with BF16 activations: NVFP4 for the language model,
`lm_head` and drafter, MXFP8 for the vision tower, and an NVFP4 row-gather for the embeddings. Meta documents W4A16 as
the serving mode for hardware without native FP4. No released vLLM supports Glimmer 1.5 yet (v0.35.0 is the latest;
v0.36.0rc1 is a tag without images), so the model file comes from the open draft
[PR #75696](https://github.com/vllm-project/vllm/pull/75696).

## Why NVFP4, not INT4

Meta ships two QAD 4-bit checkpoints. NVFP4 loads in stock vLLM, and Meta measures less loss for it (1.3% vs 2.0%
averaged over 16 benchmarks). On Ampere it costs ~9.7 GiB per card including the drafter, because the vision tower
stays quantized. The INT4 checkpoint (`fractional_q4`: group size 256, fractional zero points) cannot be read by any
vLLM 4-bit path. The [2x RTX 3090 community recipe](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090)
serves it with a custom Triton plugin using INT8 activations. That path is the alternative to evaluate if prompt
processing needs to be faster. INT8 tensor cores are only 2x BF16 on the A4500 (4x on a 3090 with FP32 accumulation),
so expect a smaller gain here.

## Stage and run

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --cache-dir /tank/backups/llm-models/hub
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --cache-dir /tank/backups/llm-models/hub
docker compose config -q
```

About 19.3 GB. Set `GLIMMER_HF_HUB` for another cache root (the parent directory that holds `blobs/`). The GPUs are
shared with `llm.service`:

```sh
sudo systemctl stop llm.service
docker compose up -d && docker compose logs -f glimmer
```

First boot takes ~4 min (78 s of torch.compile, cached in the `kernel-cache` volume). The log should show
`MarlinNvFp4LinearKernel` (311 layers), `MarlinMxfp8LinearKernel` (150), `ModelOptNvFp4EmbeddingMethod`,
`Using FlashAttention version 2`, `Model loading took 9.66 GiB` and the KV pool line. To restore:
`docker compose down && sudo systemctl start llm.service`.

## Measured (2026-12-19, this host)

| | Result |
|---|---|
| KV pool, BF16, `UTIL=0.94` | **926,843 tokens**: 3.54x a full 262,144-token request (7.75 GiB KV per card) |
| **2 x ~258K cold, concurrent** | both needles found (33% and 67% depth), both resident, 0 preemptions, peak KV 40.8%; 397 s for 515,803 prompt tokens (~1,300 tok/s combined) |
| Same two, follow-up question | 515,584 of 515,801 tokens from prefix cache, first token in **1.1 / 1.4 s**, peak KV 48.4% |
| 2 x 32K cold, concurrent | 64K prompt tokens in 33.8 s (~1,900 tok/s); follow-up 0.2 / 0.4 s |
| Decode, one request, warm (`reasoning_effort: low`) | code 350-423 tok/s, JSON 359-378 tok/s, prose 80-127 tok/s |
| DFlash-2 acceptance (15 drafts) | code 52-64%, JSON 56-59%, prose 7-15% |
| Power | both cards at the 200 W cap during long prefill, SM clock 1,320-1,410 MHz |

Prompt processing is the cost of a dense 30B model: a fresh 100K prompt takes about a minute, and an agent turn that
mostly hits the prefix cache takes a second or two. Raw output: [`benchmarks/`](benchmarks/). Reproduce:

```sh
python3 tools/smoke.py                                      # models, chat, tool call, vision, 22K needle + prefix cache, decode
python3 tools/long_concurrency_probe.py --followup          # 2 x ~258K, ~7 min
python3 tools/long_concurrency_probe.py --tokens 32000      # quick
python3 tools/decode_probe.py
./tools/meta_load_check.sh                                  # CPU only: every checkpoint tensor maps to a parameter
```

`tools/smoke.py` passed 8/8 on this host (vision: one generated image).

## INT8 KV fallback (not needed for 2 x 262K)

`compose.int8-kv.yaml` switches to vLLM's `int8_per_token_head` KV on `TRITON_ATTN`. It keeps a BF16 cache for the
drafter and mounts the community KV page-planning fix, which stops vLLM padding int8 pages to the largest page size
(on 3090s: 272K tokens without it, 1.68M with it). Use it for more or longer slots; on 3090s it cut 100K-prompt
processing from 2,146 to 1,568 tok/s. `GLIMMER_INT8_KV_DTYPE=int4_per_token_head` is the last resort.

```sh
docker compose -f compose.yaml -f compose.int8-kv.yaml up -d
```

## Images per request

`--limit-mm-per-prompt` allows **8 images** (video off). The limit counts every image in the request, including
earlier turns. Pi resends the whole history, so with a limit of 1 the second screenshot in a session made every later
turn fail with HTTP 400 (`At most 1 image(s) may be provided in one prompt`). Each image costs up to ~4,096 context
tokens.

## Knobs

`GLIMMER_GPU_MEMORY_UTILIZATION` (0.94), `GLIMMER_MAX_MODEL_LEN` (262144), `GLIMMER_MAX_NUM_SEQS` (2),
`GLIMMER_PREFILL_CHUNK` (4096), `GLIMMER_SPEC_K` (15; the drafter's block is 16), `GLIMMER_CUDAGRAPH_SIZES`
(`[1,2,4,8,16,32]` = slots x (1 + K)), `GLIMMER_KV_CACHE_DTYPE` / `GLIMMER_ATTENTION_BACKEND`, `GLIMMER_GPU_0/1`,
`GLIMMER_HOST_PORT`, `GLIMMER_CUSTOM_AR_FLAG` (`--enable-custom-all-reduce`), `GLIMMER_VISION_FLAG` (`--language-model-only`). Defaults are in [`.env.example`](.env.example).

Not yet tested: real-world images and video (video is off), custom all-reduce, more slots, lower `SPEC_K` for
prose, and the INT4 plugin as an A/B. Known quirks from the 3090 recipe apply to the model and parsers: reasoning is
always on (`low`/`medium`/`high`/`xhigh`; default `xhigh`), reasoning counts against `max_tokens`, and strict
`json_schema` and `tool_choice` are not enforced.

## Provenance

The files in [`overlay/`](overlay/) come from
[`tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090` at `8c15c4d`](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090/tree/8c15c4dab02d61d359b115b0883579f51a4b85d5)
(Apache-2.0), and are verified to be the image's stock files plus that repo's published diffs, kept in
[`patches/`](patches/). See [NOTICE](NOTICE).
No weights are stored here.
