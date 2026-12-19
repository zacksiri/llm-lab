# Inkling 2 Mini mixed INT8/BF16 KV on Ampere

The text-only concurrency probe ran on two A4500s with `local/inkling-vllm-int8:sm86` (`sha256:1a2012b786f282608eaf9f6ccbd327da27d76702baab5ade42f9c389b20c34c7`). Full-attention passes use per-token, per-KV-head INT8 K and V with inline FP32 scales. Sliding-window KV and short-convolution state stay BF16; model weights are unchanged. BLHNC mixed-page packing is enabled. No vision or speculation.

Settings matched the BF16 two-slot test: 200,000 tokens per request (including output), two slots, 2,048-token prefill chunks, async scheduling off, 93% memory budget, and batch-one decode graphs. No change to Pi configuration. Text and tool-call round trip passed.

| Metric | BF16 | Mixed INT8/BF16 |
|---|---:|---:|
| KV pool per GPU | 6.20 GiB | 6.21 GiB |
| Reported KV capacity at 200K per request (est.) | 258,316 tokens | 367,995 tokens |
| Peak observed VRAM per GPU | 16,592 MiB | 16,608 MiB |
| Two distinct ~199.4K prompts | Exact retrieval, queued sequentially | Exact retrieval, overlapped with zero preemptions |

The second request initially queued and was admitted while the first was decoding. Polling observed 168 half-second samples with both active; the second generated its first token before the first finished. TTFT was 83.4 s and 168.9 s; wall times were 169.7 s and 177.8 s. This is a retrieval/concurrency result, not a guarantee that two maximum-length requests are admitted immediately. The first response took longer than the corresponding BF16 test (~55 s TTFT); no controlled single-request throughput sweep yet.

NVML still showed ~3.4 GiB free per GPU during the probe. Startup reported 10.09 GiB free after warmup and kept 2.44 GiB for transient reservations; the allocator also subtracts a safety margin (about 1.45 GiB here). It is close to that physical-headroom bound at the current budget, so increasing the budget alone may not help much. Reducing prefill chunk size is the next experiment if lower concurrent queueing or higher limits are needed.

## Vision-enabled follow-up (before DSpark)

`local/inkling-vllm-int8:vision-sm86` selects FA2 for the vision encoder on Ampere. The live config allows one image per request and no video. INT8 full-attention KV, 200K per request, and two slots remain configured. The encoder reduced the pool to 5.64 GiB per GPU (estimated 334,646 tokens at the 200K setting); long-context concurrency has not been retested with vision enabled. Image color retrieval passed via the API and Pi; text and tool calls passed as well. Pi now advertises image input. Speculation was disabled in this run.

## Vision and DSpark

`compose.inkling.vllm-dspark.yaml` adds `INKLING_SM80_INT8_DSPARK=1` and `--speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"probabilistic"}'` over the INT8 vision profile. The target uses mixed INT8/BF16 KV, the drafter uses BF16 KV, and Pi still accepts images. Text, tools and an image prompt in Pi passed (163/268 draft tokens accepted across smoke tests).

A cold 199,368-token prompt retrieved its exact phrase in 88.3 s (83.2 s TTFT, zero preemptions); DSpark accepted an additional 46/124 draft tokens. Peak observed VRAM was 16,566 MiB per A4500. The KV pool is now 5.09 GiB per GPU, with an estimated 265,719-token capacity at the configured 200K per request (1.33×). Two near-200K requests have not been revalidated in this mode. There is no matched decode benchmark establishing a speedup yet.

### Decode graph fix (live)

The old `cudagraph_capture_sizes: [1]` described one token, not one request; it left no valid verification shape with four DSpark tokens. The new `decode_cudagraph_capture_request_sizes: [1,2]` and `max_decode_cudagraph_capture_tokens: 10` captured both full decode graphs. Prefill remains eager. Captures take 0.13 GiB per A4500; the KV pool is now 4.96 GiB per GPU and the server still advertises 200K per request.

The warmed-up 384-token code completion probe improved from median **23.2** to **210.4 tok/s** (two timed runs per mode). The prose probe measured **111.9 tok/s** after capture; its before-run did not finish the benchmark in the tool timeout. Two simultaneous short completions both passed at about 156 and 102 tok/s respectively. Text/tools and Pi image input also passed. These are short-context decode measurements, not promises about 200K prefill or throughput.

DSpark rollback: remove `compose.inkling.vllm-dspark.yaml` from the include list in `~/llm/compose.yaml`; while idle, stop `llm` with Docker Compose and let the supervisor recreate INT8+vision.

Text-only INT8 rollback: remove `INKLING_VLLM_INT8_IMAGE` and `INKLING_VLLM_VISION_FLAG` from `~/llm/.env.inkling-vllm-int8`, restore Pi's text-only input, and let the supervisor recreate the container while idle.

BF16 rollback: in `~/llm/compose.yaml`, remove the INT8 Compose overlay and restore `.env.inkling-vllm-probe` as the include env file. Verify the service is idle and run `docker compose stop -t 30 llm` from `~/llm`; the supervisor will recreate BF16. The endpoint and Pi configuration are the same.
