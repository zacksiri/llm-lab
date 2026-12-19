# Qwen3.8-Flash-Next: local feasibility investigation

Investigated 2026-11-15. This is a hardware/support assessment, **not a local Flash-Next benchmark**. No model weights were downloaded, no inference workload was submitted, and the running service/configuration was not changed.

## Conclusion

This machine has enough RAM, GPU capacity and SSD space to try the original Flash-Next with all experts retained, using quantized weights and hybrid placement. It does not have enough VRAM for a comfortable fully GPU-resident deployment at the recommended quality levels.

Strata is not required: the installed llama.cpp b12352 already supports the architecture, sparse loading of the n-gram embedding, and a dynamic GPU cache for CPU-resident experts. Establish a baseline with that build, then compare Strata on the same GGUF if performance warrants it. Strata is a particularly relevant alternative because Flash-Next hybrid inference is a primary use case for its custom engine.

## Verified machine and current service

- Intel Xeon E5-2697 v4: 18 cores / 36 threads, AVX2, no AVX-512.
- 125 GiB visible system RAM, about 99 GiB available during inspection.
- Two RTX A4500 cards: 20 GB each, connected by NV4 NVLink; PCIe 3.0 x16 links.
- RTX A1000: 8 GB, drives the desktop and currently runs the vision projector. Its host link is x4.
- NVIDIA driver 580.178.04. Meets Strata's documented driver 580 minimum for its CUDA 13 packages.
- WD Black SN770 NVMe system/model-cache storage; about 181 GiB free on the filesystem.
- Active service: `llm-llm-1`, `ghcr.io/ggml-org/llama.cpp:server-cuda-b12352`, Qwen3.8-27B, port 6001.
- Both A4500s are occupied by that server: about 20,014 MiB allocated on each when inspected. An alternative cannot use their full capacity concurrently with this configuration.
- Existing configuration: `compose.yaml`; historical measurements: `benchmarks/2026-11-13/RESULTS.md`.

The existing 27B benchmark reports about 73–82 generated tokens/s for its tested single-request workloads. Do not treat Flash-Next feasibility as evidence that it will be faster than this baseline.

## Why it can fit

The official model card specifies **125B parameters with 6B activated**, **plus 51B n-gram embedding and 4B MTP**. The full weight footprint is not that of a 6B dense model. It has 512 routed experts per layer, selects 10 per token, and has a shared expert.

The n-gram embedding is a lookup table rather than a conventional matrix multiplication. In the ISTA GGUFs it is a separate **28.8 GB** shard, accessed sparsely. llama.cpp can leave it mmap-backed on the NVMe SSD instead of keeping it in VRAM. Strata documents the same sparse SSD access strategy.

The remaining weights can be divided between RAM and GPU memory. Strata retains experts in RAM, caches frequently used experts in VRAM and computes uncached experts on CPU, with optional PCIe work sharing. llama.cpp b12352 also has an expert-cache path, with cache-miss CPU/upload sharing that needs tuning.

NVLink does not turn the two cards into a single transparent 40 GB allocation. Placement and per-device buffers still matter.

## Candidate GGUFs

The following are **ISTA-DASLab GSQ-RCO original-model packs**, not Unsloth packs with similar suffixes. Sizes are decimal GB, including both shards, excluding optional vision/draft/runtime files.

| Pack | Transformer shard | N-gram shard | Total download | Role |
| --- | ---: | ---: | ---: | --- |
| Q2_0 | 37.6 GB | 28.8 GB | 66.4 GB | Speed-first experiment |
| IQ2_XS | 39.2 GB | 28.8 GB | 68.0 GB | Alternative low-bit quality/speed trade-off |
| IQ3_XXS | 47.0 GB | 28.8 GB | 75.8 GB | Balanced candidate |
| IQ3_S | 54.8 GB | 28.8 GB | 83.6 GB | Quality-first candidate |

All four are plausible hybrid deployments on this machine. Q2_0's transformer shard alone is about 35 GiB, leaving limited room on the A4500 pair for context, scratch buffers and optional MTP; do not assume it all fits on GPU just because 37.6 is less than 40.

ISTA's published tests put IQ3_S near the BF16 base model on their selected reasoning/coding tasks. This is not proof of equal quality on every workload. These four packs retain all experts; the separate Coder variant prunes half the routed experts and is unnecessary just to satisfy this machine's memory budget.

For comparison, live Unsloth file totals are 93.7 GB for UD-IQ4_XS, 111.3 GB for UD-Q4_K_XL, 158.3 GB for UD-Q5_K_XL, 169.2 GB for UD-Q6_K_XL, and 188.2 GB for Q8_0. The higher-bit files are not the sensible first download given available disk, other workloads and runtime/preparation headroom. Their n-gram precision/size can also differ; do not apply the 28.8 GB assumption to every pack.

Start with **one** pack. Allow extra disk for Strata preparation, draft assets and caches; consult its launch plan rather than assuming the download total is the entire installation size.

## llama.cpp: verified capabilities and important constraint

Read-only inspection of the installed executable's `--help` confirms:

- `--cpu-moe` / `--n-cpu-moe`.
- `--moe-cache-mib` and `--moe-cache-cpu-share`.
- `--load-mode mmap` and `--lazy-mode on` (auto already applies to eligible tensors above 4 GiB).
- Layer and tensor split modes.

The matching b12352 source contains `src/models/qwen4exp.cpp` with n-gram/PLE handling, and `docs/moe-cache.md` describes the expert cache and tuning procedure.

**Critical configuration difference:** `src/llama-moe-cache.cpp` explicitly rejects tensor parallelism: `MoE cache does not support tensor parallelism`. The active 27B configuration uses `--split-mode tensor`. A Flash-Next experiment using the expert cache must use a compatible split, starting with **layer**. Do not simply replace the model name in the active Compose file.

Suggested baseline design, still untested:

1. Separate experimental Compose file/service and alternate port; preserve the existing stack for rollback.
2. A4500 pair only for language inference; keep the A1000 out of the language split.
3. Start at 32K context, one request/slot, no vision and no speculative decoding.
4. GPU-offload the dense path, keep routed experts on CPU, enable a conservatively sized GPU expert cache, and mmap/lazy-load the n-gram table.
5. Measure cache size and cache-miss CPU share. PCIe 3.0 and the older Xeon make this worth measuring rather than guessing.
6. Verify coherent output, then benchmark and add MTP/vision/concurrency individually.

The upstream cache guide includes `scripts/moe-cache-tune.py`, but it starts the server repeatedly; do not run it against occupied GPUs or production traffic without arranging a test window.

## Strata: relevant strengths and limits

- Independent engine using some ggml/llama.cpp components; not just a llama.cpp launcher.
- Documented AVX2 CPU support and sm_86 support covering RTX A2000–A6000.
- Hybrid CPU/GPU experts, adaptive expert cache, MTP and chunked streaming prefill are core features.
- Supports multiple NVIDIA GPUs via a contiguous layer/pipeline split.
- Its documented inter-GPU hand-off goes through pinned host RAM; it does **not** require or specifically exploit NVLink for tensor parallelism.
- Each GPU carries extra dense/state/buffer allocations. Two cards can add capacity without increasing speed.
- Leave the A1000 out of the language split initially; investigate separate vision placement later.
- Current latest release observed: v0.2.13. Pin the tested release and preserve default/full routing; do not conflate optional routing-bias or speed-projection changes with an equal-quality speed comparison.

After installing a reviewed/pinned Strata release, its documented dry-run syntax for the quality-first test is:

```sh
strata launch --family qwen --model IQ3_S --gpu 1,2 --plan
```

This command was **not run** here; Strata was not installed. Verify device numbering in the selected environment, especially inside Docker.

## Performance evidence, not a prediction

A published Strata community test on **2x Tesla P40 24 GB + Xeon E5-2699 v3 (18c/36t, AVX2) + 125 GB RAM** ran original Flash-Next IQ3_S at 131K configured context:

- Short decode: median **35.0 tokens/s**.
- Fresh ~3.9K prompt: **350 tokens/s**.
- Fresh ~21.9K prompt: **558 tokens/s**.
- Six simple needle checks passed.

This is useful evidence that a similar-generation Xeon can run the model interactively. It is **not a forecast** for these A4500s: the GPUs, VRAM, engine version and settings differ. Modern single-GPU headline numbers are also not directly transferable. Older Strata-vs-llama comparisons do not settle the comparison with the expert-cache functionality present in this installed llama.cpp build.

## Recommended next experiment

Use **IQ3_S for quality-first evaluation**, or **Q2_0 if throughput is the first priority**. Establish the installed llama.cpp baseline, then compare Strata using the same pack. Use a planned service window because both A4500s are occupied.

Measure fresh 4K and 32K prefill, cached follow-up TTFT, decode, coding/tool-call correctness, peak RAM/VRAM, and errors. Start at 32K configured context; validate 128K only after the basic setup works. Measure MTP separately and do not copy the current 400K context/two-slot configuration unchanged.

## Sources

- Official architecture/card: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- ISTA sizes, evaluation and llama.cpp usage: https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
- ISTA revision inspected: `ed59f92082b1e93c0e96d60a8b11aab089b52f09`.
- Unsloth files: https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main
- Unsloth revision inspected: `f5d175de2cf7f720d45d6064019a81fcf056e986`.
- llama expert cache: https://github.com/ggml-org/llama.cpp/blob/b12352/docs/moe-cache.md
- llama cache split constraint: https://github.com/ggml-org/llama.cpp/blob/b12352/src/llama-moe-cache.cpp
- Strata model/memory guide: https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md
- Strata multi-GPU design: https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md
- Strata hardware requirements: https://github.com/Niko1221/Strata/blob/main/docs/INSTALL.md
- Comparable Xeon community measurement: https://github.com/Niko1221/Strata/blob/main/bench/results/2026-10-10-community-2x-p40-iq3_s/README.md

Research downloads are under `/tmp/qwen-flash-investigation/`; they are temporary source snapshots, not model files.

## Follow-up: NVLink / tensor-parallel options

Further investigation found a closer small-VRAM tensor-parallel candidate than the initial hybrid llama.cpp/Strata comparison:

**https://github.com/DominikBucko/qwen38-flash-next-2x3090**

This community deployment uses a pinned, patched vLLM build and a custom AutoRound INT4 / FP8-PLE checkpoint. Its actual launcher (`scripts/serve-container.sh`) passes:

```text
--tensor-parallel-size 2
--enable-expert-parallel
--all2all-backend allgather_reducescatter
--moe-backend humming
```

The regular profiles keep CPU-resident experts with an adaptive GPU cache. The 64 GB RAM profile keeps a GPU-owned hot expert set, computes cold experts on CPU plus a PCIe GPU share, and file-maps the PLE table on NVMe. This latter profile is relevant even on a 128 GB host with other services consuming RAM.

### NVLink status and collectives

Read-only driver checks on this machine now confirm:

- `nvidia-smi topo -p2p r` and `-p2p w`: **OK in both directions between GPU1 and GPU2**.
- `nvidia-smi nvlink --status`: four active links per A4500, each reporting 14.062 GB/s.

This establishes active links and driver-reported P2P capability, not a successful application-level all-reduce benchmark. NCCL can use NVLink for supported peer collectives. The community recipe additionally documents a custom P2P all-reduce option (`DISABLE_CUSTOM_ALL_REDUCE=0`), which requires testing its allocator and CUDA-graph compatibility. In its pinned runtime that option must be paired with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. The safer defaults disable custom all-reduce; this does not disable tensor parallelism or imply that NCCL cannot use NVLink.

The author's benchmark host had no NVLink, but did have bidirectional PCIe P2P. This is therefore a TP/P2P-capable deployment that could benefit from this machine's NVLink, **not a published A4500/NVLink validation**.

### Porting caveats

- Published profiles are for **2x24 GB**, not this machine's **2x20 GB**. They are not drop-in compatible.
- Start with reduced hot-expert capacity, smaller explicit KV reservation and 32K configured context; reduce prefill chunks/staging if necessary. Lowering context alone does not shrink an explicitly fixed KV allocation.
- The CUDA skinny kernels cover sm_86; the low-RAM CPU expert extension explicitly builds for AVX2/FMA/F16C, which this Xeon supports.
- Explicitly select physical GPUs **1 and 2**. The public container launcher otherwise defaults to visible GPUs `0,1`, and its Compose grants all GPUs. This machine's GPU0 is the smaller desktop A1000.
- The checkpoint is not GGUF: target payload **116.183 GiB** plus **3.855 GiB** compact MTP. Disk headroom is materially tighter than for an ISTA pack, before image/build/cache costs.
- Its full-RAM profiles retain roughly 58 GiB experts plus 48 GiB PLE in RAM; account for existing services. The file-backed-PLE/CPU-expert profile is a better starting design here.
- Published ~100+ token/s figures are from a Threadripper PRO 5975WX, eight populated DDR4-3200 channels and PCIe 4.0 x16 links. Do not project them onto the E5-2697 v4 / PCIe 3.0 machine.
- Keep the optional runtime model-modification mode off when evaluating the original model.

### Other options and distinction from the first conclusion

- **Stock llama.cpp:** Flash-Next itself supports tensor splitting. The limitation previously identified is specifically **tensor splitting plus its dynamic MoE cache**, which b12352 rejects. Static CPU expert placement without that cache is a separate experiment, not ruled out by the cache error.
- **Official vLLM:** the Qwen recipe documents tensor plus expert parallel deployment, primarily on large datacenter GPUs. Hardware-specific quantization support and expert placement prevent treating those commands as a small-Ampere-card recipe.
- **Official SGLang:** also has Flash-Next multi-GPU serving and PLE offload, but its published recipes do not establish a fit on 2x20 GB A4500s.
- **Strata:** its documented split remains pipeline/layer based, not tensor parallel.
- **ExLlamaV3/TabbyAPI:** the explicit Flash-Next TP request (`turboderp-org/exllamav3#343`) is still open; the maintainer notes sparse-attention complications. Do not assume generic ExLlama TP support covers this architecture.

Given a specific goal of using NVLink/TP with CPU expert offload, **the patched-vLLM 2x3090 deployment is the strongest concrete lead found**, subject to a 20 GB memory adaptation and local validation. No code from that repository was executed and no running service was changed.

Additional sources:

- Launcher: https://github.com/DominikBucko/qwen38-flash-next-2x3090/blob/main/scripts/serve-container.sh
- P2P/allocator guidance: https://github.com/DominikBucko/qwen38-flash-next-2x3090/blob/main/docs/performance.md#cuda-p2p-and-custom-all-reduce
- Low-RAM profile: https://github.com/DominikBucko/qwen38-flash-next-2x3090/blob/main/configs/2x3090-64gb.env
- Benchmark hardware: https://github.com/DominikBucko/qwen38-flash-next-2x3090/blob/main/docs/hardware.md
- Official vLLM recipe: https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next
- Official SGLang recipe: https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next
- ExLlama model-specific TP request: https://github.com/turboderp-org/exllamav3/issues/343
