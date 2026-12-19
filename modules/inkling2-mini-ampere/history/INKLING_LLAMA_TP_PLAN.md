# Inkling 2 Mini tensor parallelism in llama.cpp

Source checkout: `~/Projects/llama.cpp`, local branch `inkling2-mini-tensor-parallel` based on upstream `690b87d88151dbd775bb6eff5581663688785928` (includes #32704, shared weights/scales across loop slots). Local changes only. The running vLLM service was not changed.

## First local checkpoint: sharded Flash Attention mask

`benchmarks/inkling-tp-mask-probe.cpp` uses two logical CPU backends to isolate GGML Meta split propagation from the model. Four query heads have distinct expected outputs when each head selects a different value token. On base, the broadcast mask passed and the head-sharded mask aborted in `handle_flash_attn_ext`. A narrow, uncommitted change in `ggml/src/ggml-backend-meta.cpp` now allows a mask whose contiguous head slices match the query's; both probe cases pass. The model guard and Inkling graph are still unchanged.

The expanded probe now passes on both CPU Meta and the two RTX A4500s (SM86, one CUDA rank per card and the desktop GPU excluded). It uses Inkling's 24 query heads, 8 KV heads and 128-wide heads, with 256 cached positions and both 1 and 16 query tokens. Broadcast and head-sharded masks passed in all four CUDA cases; maximum relative error against the analytic result was 0.0142%. This validates the isolated operator, not the Inkling graph or full-model TP. No vLLM downtime was needed.

Configured `build-sm86/` with CMake 4.2.1 via mise, CUDA under `/opt/cuda`, `CMAKE_CUDA_ARCHITECTURES=86`, and detected system NCCL. The CUDA backend built successfully. The broader `test-llama-archs` build continues in the background; log: `/tmp/inkling-llama-tp-build.log`. Next: run the unchanged Inkling fixture as a CUDA baseline, then wire the relative-bias/mask path and validate it on both GPUs before tackling recurrent-state layout.

## Second local checkpoint: relative-position mask

The local branch now assigns Inkling's relative projection, Q/relative clip weights and sink projection the same query-head split granularity as attention. In tensor mode, the zero-sink tensor inherits the projected sink's head layout. The architecture guard is unchanged.

The standalone probe starts from sharded projection weights, projects the relative and sink logits, gathers the relative bias by position, adds the broadcast mask, and runs Flash Attention with a zero sink. All 12 probe cases (CPU/CUDA Meta, decode/prefill shapes, broadcast/static-sharded/computed relative masks) passed. The computed relative mask's worst CUDA error against the analytic result was 0.0662%. The generated `inkling2_loop` architecture fixture also passed on CPU and each A4500 before and after; it still skips Meta because the guard is in place. The remaining blocker is the full graph, especially packed convolution histories and independent loop-pass state. vLLM stayed online.

## Third local checkpoint: recurrent state and full fixture bring-up

The tensor-only Inkling Mini graph now uses separate K and V convolution histories in the recurrent R/S rows and a mirrored post-convolution row. Layer split still uses the old packed row. Cache allocation is per logical pass; the split callback uses the matching physical layer only for shard placement, not storage identity. Row I/O takes the allocated tensor sizes. The output head stays mirrored for now so the padded-vocabulary trim does not remove tokens independently on each rank.

For a local diagnostic build only, the architecture guard was temporarily opened and the generated fixture was widened to 128-wide heads (the original 32-wide fixture's per-head Flash Attention fell back to CPU on these cards) and 256-wide experts. The TP2 fixture completed inference on both A4500s; split traces confirmed separate K/V buffers and mirrored post-convolution history. However, its logits failed parity: NMSE `7.96e-03` vs CPU at seed 42, above the test threshold `1e-04`. The widened fixture passed on CPU and each card individually (CUDA NMSE `3.68e-07`). Guard is restored, and the normal build again passes its three non-TP tests. No claim of recurrent numeric parity, checkpoint round-trip, or real-model correctness yet. Logs: `/tmp/inkling-tp-conv-meta128.log` and `/tmp/inkling-tp-conv-mirror-head.log`.

Next: compare selected intermediate tensors on single GPU vs Meta, first on one token with empty histories and then on a continuation, to separate a graph/weight mismatch from a state writeback mismatch. Do not enable real-model TP until this passes. vLLM stayed online.

## Fourth local checkpoint: TP2 fixture parity

A per-node comparison showed that a first token and a one-token continuation matched before the fix. The first material divergence in a cold 16-token prefill was dynamic K/V convolution at layer 1: the third tap differed even though its linear projection, history/window input and the first two products matched. The Meta backend was rescaling an offset inside a packed head. Tensor mode now makes one contiguous plane per lag and takes each view at a plane boundary; layer mode retains the original layout.

After the fix, 2/16/64/65/128-token diagnostics passed on both A4500s in TP2. The temporary trace code was removed. The regular CUDA architecture fixture now uses 6 Q heads / 2 KV heads at width 128 (the real model's 3:1 GQA ratio), and all four reference comparisons passed for seeds 42 and 12345. TP2 logits NMSE against CPU was `6.50e-06` and `5.50e-06` (threshold `1e-04`), down from `7.96e-03` in the prior 128-token diagnostic. Logs: `/tmp/inkling-tp-gqa-{42,12345}.log` and `/tmp/inkling-tp-trace-dynamic.log`.

The guard now permits only `INKLING2_LOOP` on this uncommitted local branch. No live service uses it; vLLM is unchanged. Next: build the CLI/bench tools, then validate the real IQ4_NL weights with F16 KV at short context against layer split, including a saved-state continuation, before attempting 200K or claiming a speedup.

## Docker build and local test profile

`~/llm/Dockerfile.inkling-tp` builds the current local source tree (including uncommitted changes) for SM86 against pinned CUDA 13.0.3 development/runtime bases, and fails configuration if NCCL is missing. It packages `llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`, and `test-llama-archs`. Build from `~/llm`:

```sh
repo="$HOME/Projects/llama.cpp"
LLAMA_BASE_REVISION="$(git -C "$repo" rev-parse HEAD)" \
LLAMA_PATCH_SHA256="$(git -C "$repo" diff --binary HEAD | sha256sum | cut -d' ' -f1)" \
  docker compose -f compose.inkling-tp.yaml --progress plain build
```

The isolated profile uses `local/llama-inkling-tp:sm86`, both A4500s and loopback port 6003. It uses IQ4_NL, default 48K context and F16 KV. Set `INKLING_TP_CONTEXT=4096` for the initial short-context configuration. `INKLING_TP_SPLIT_MODE=layer` selects the layer baseline; use `INKLING_TP_SPLIT=16,33` for the existing layer placement ratio, or omit both for TP2 at `1,1`. Do not run the full model alongside vLLM. Building the image does not stop vLLM or alter Pi. Build log: `/tmp/inkling-tp-docker-build.log`.

Build verified: `local/llama-inkling-tp:sm86` (`sha256:9a49cf6a65c20288a692b72a8e7789777d169d02d36d81faec9df7ec9091762a`). The runtime resolved `libcuda.so.1` and `libnccl.so.2`, listed only the two A4500s, and passed the Inkling fixture on CPU, both cards individually and TP2 (seed 42 TP2 NMSE `6.50e-06`). vLLM remained healthy during the build.

Service switch: `compose.yaml` now includes `compose.inkling-tp.yaml` under the existing supervisor. Full IQ4_NL loaded at 4K and 48K in TP2, with text and tool-call smoke tests passing at both settings. At 48K, `/props` reported 48,128 tokens after alignment; use is approximately 10.7 GiB per A4500. Pi now defaults to `local-llama-tp/inkling-2-mini` at 48,000 tokens with high thinking. Vision and DSpark are off. Neither long-context output parity nor a performance comparison against layer split has been measured yet.

Rollback to vLLM: change `compose.yaml` to include `compose.inkling.vllm.yaml`, then run `docker compose stop -t 30 llm` from `~/llm`. Wait for `http://127.0.0.1:6002/health` and restore Pi's `defaultProvider` to `local-vllm`.

## Relevant upstream work

- [#32718: co-locate loop state with shared weights](https://github.com/ggml-org/llama.cpp/issues/32718). The [#32723](https://github.com/ggml-org/llama.cpp/pull/32723) and [#32724](https://github.com/ggml-org/llama.cpp/pull/32724) implementations were closed without merge. This is **layer split**, not TP, but it is the cheapest local comparison to run first. The author reports synthetic A/B/A on dual T4s: 167 to 196 tok/s prefill and 19.5 to 25.9 tok/s decode; one 131K test was slower in prefill despite faster decode. Do not project those numbers onto the A4500s. Co-location changes the VRAM balance, so retune the layer split before trying 200K.
- [#27574: split-state propagation](https://github.com/ggml-org/llama.cpp/pull/27574), merged: attention gate/sink alignment, GQA/MQA, segmented recurrent state, and generated-model regression coverage. The closest framework precedent.
- [#25860: DeepSeek V4 tensor split](https://github.com/ggml-org/llama.cpp/pull/25860), open: useful example of enabling TP for a nonstandard architecture, not a dependency or an Inkling patch.
- [#22129: delayed MoE all-reduce](https://github.com/ggml-org/llama.cpp/pull/22129) and [#22362: recurrent state serialization](https://github.com/ggml-org/llama.cpp/pull/22362), merged: precedents for expert reductions and cache save/restore testing.
- [#32707: IQ4_NL slow prefill](https://github.com/ggml-org/llama.cpp/issues/32707) tracks the symptom, not TP. [#32695](https://github.com/ggml-org/llama.cpp/pull/32695) is an alternate architecture PR, not TP. No dedicated Inkling tensor-parallel issue/PR found in the public upstream search.

## Source audit

1. `src/llama-arch.cpp` rejects both `INKLING2` and `INKLING2_LOOP` for `--split-mode tensor`. Keep the production guard until parity tests pass; a local bring-up can temporarily enable only `INKLING2_LOOP`.
2. `src/llama-model.cpp:llama_meta_device_get_split_state` has standard Q/K/V/O, attention gate, fused gate/up expert and expert-down split rules. Inkling also needs aligned head-wise rules for relative projections/clip, sink projection, and dynamic K/V convolution taps/weights. Do not rely on generic fallbacks for those tensors. Initially replicate the small loop controllers, residual mixers, and router. Shard expert intermediate width using the existing fused-gate/up + row-parallel down pattern rather than adding expert parallelism.
3. `src/models/inkling2.cpp:build_layer` builds a per-head relative bias through `GET_ROWS` and the relative-position `build_attn` overload in `src/llama-graph.cpp` folds it into the Flash Attention mask. `ggml/src/ggml-backend-meta.cpp:handle_flash_attn_ext` currently requires a **mirrored mask even when Q/K/V heads are sharded**. This is a concrete blocker for a proper head-sharded implementation. Prototype and unit-test head-sharded mask propagation and local mask indexing; reuse the existing Flash Attention math before considering a new kernel. Check alignment of grouped-query heads, gathered bias, sinks, and both global and local attention. Test for accidental dense per-head mask materialization at long context.
4. `src/models/inkling2-loop.cpp` maps logical slots to shared physical tensors; `src/models/inkling2.cpp:convolve` views and writes packed K, V, attention-post and FFN-post histories. The generic `cache_r_l*` split rule is keyed off `ssm_out.weight` and is not an Inkling layout. Plan explicit state segmentation (or separate buffers) so K/V history follows its head shards and post-conv history follows the reduced, replicated activation. Use physical-layer ownership for weights and the same shard mapping for each corresponding logical slot, but never alias their KV or conv history. Audit `VIEW`, `CPY`, `SET_ROWS`, and `SSM_CONV` split propagation in that order during bring-up.

## Implementation and validation gates

1. **Reproducible baseline.** Build the pinned checkout separately for CUDA `sm_86` and confirm CMake finds NCCL (`GGML_CUDA_NCCL=ON`). CUDA toolkit is under `/opt/cuda`; the current build uses CMake from mise and system NCCL. Keep the desktop GPU out, use the two NVLink A4500s, and keep vLLM running until an agreed GPU test window. Measure the existing IQ4_NL layer split and then the co-location experiment on the same build, prompt and microbatch. Keep the co-location experiment separate from the TP patch.
2. **Correctness-first TP2.** Use the generated Inkling fixture in `tests/test-llama-archs.cpp` for CPU/layer/TP comparison and add focused coverage in `test-backend-ops` for the head-sharded mask and state layout. Bring up IQ4_NL with symmetric 1:1 sharding, text-only, short context, Flash Attention, F16 KV, one slot, and no draft. Compare logits/top-k and greedy tokens against layer mode; use tolerance for TP reduction order, not tolerance for NaNs or systematic divergence. Include multi-token prefill, repeated decode, a second request, and cache/state save/restore before enabling support.
3. **Measure before optimizing.** Compare cold time to first token on the same 26,288-token prompt, warmed decode at short and long context, per-GPU VRAM, and NCCL/reduction time. Preserve exact prompts and flags; run multiple reps. Current reference points are patched vLLM TP2 (~4.8 s first token on that prompt) and llama.cpp IQ4_NL layer split (~72 s) from single runs. If collectives dominate, identify which reductions to combine rather than inferring speed from NVLink alone.
4. **Long context and server acceptance.** Step through 32K, 64K, 128K and 200K with cold early/middle/late retrieval, follow-ups, and sustained decode. Validate tools and vision afterward. Treat quantized KV and DSpark as separate projects; the existing TP KV-quantization work is not proof of support for Inkling. If F16 capacity or dense attention scratch blocks 200K, measure those allocations before changing cache precision or writing a new attention kernel.

Recommendation: **benchmark the smaller layer-placement change first**, then pursue TP if the remaining prefill gap justifies it. The known per-head mask and mixed recurrent-state layouts make TP more than a loader flag change. No issue/PR was filed; see upstream `AGENTS.md` and `CONTRIBUTING.md` before any submission, especially the human-authorship and AI-disclosure rules.
