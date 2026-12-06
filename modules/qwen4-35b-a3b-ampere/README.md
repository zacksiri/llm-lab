# Qwen4-35B-A3B on two RTX A4500s

Lab profile for the NVLink-connected SM86 pair (20 GiB per card), with a loopback API on port **6004**. It pins the [RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and the amd64 Qwen4 preview image. On Ampere, the expected path is weight-only FP4 Marlin, not Blackwell W4A4. The Qwen4 engine offloads the n-gram table to host RAM by default.

## Stage before the maintenance window

From this directory, with the Hugging Face `hf` CLI installed:

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7
docker compose pull
```

The checkpoint is ~44 GiB. Compose mounts the parent HF cache directory read-only so both snapshot links and links to shared `blobs/` resolve. If using a non-default cache, set `QWEN4_MODEL_CACHE` to its `models--RadixArk--Qwen4-35B-A3B-NVFP4` subdirectory. The preview requires `--trust-remote-code` for the pinned checkpoint's tokenizer/processor; review those files before first use.

## Run one MTP setting

During a maintenance window, free GPUs 1 and 2 from Inkling (`sudo systemctl stop llm.service`) before starting this profile:

```sh
docker compose -f compose.yaml -f compose.mtp.yaml up -d
docker compose logs -f qwen
```

This is text-only, TP2 over NVLink, BF16 KV, 32K context, and two request slots. The checkpoint contains a BF16 MTP head, but vLLM does not enable it just because the head is present. The overlay enables **one draft token** and QSA index sharing, with no additional checkpoint. For a no-MTP control, recreate with `docker compose up -d` (no overlay).

Once ready, verify Marlin, the KV pool size, and nonzero draft/accepted counters after sending a request:

```sh
curl -fsS http://127.0.0.1:6004/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Explain NVLink in two sentences."}],"max_tokens":128}'
curl -fsS http://127.0.0.1:6004/metrics | grep -E 'spec_decode_num_(draft|accepted)_tokens'
```

## Try an 8-bit KV cache separately

**INT8 is not supported by [Qwen4's sparse attention (QSA) backend](https://github.com/vllm-project/vllm/pull/71659/files).** The Qwen3.8 `TRITON_ATTN` + `int8_per_token_head` setting and Inkling's INT8 kernel are not drop-in replacements. Qwen4's QSA Triton implementation supports **FP8 E4M3** cache storage with byte decoding below SM89. This is an 8-bit floating-point cache, not INT8 or native FP8 matmul. It changes the main attention KV storage, not the separate indexer cache or Gated DeltaNet recurrent state.

Keep MTP and context unchanged for the KV comparison:

```sh
QWEN4_KV_CACHE_DTYPE=fp8_e4m3 \
  docker compose -f compose.yaml -f compose.mtp.yaml up -d
```

Compare KV capacity, cold retrieval accuracy, time to first token, decode throughput, and MTP acceptance at the same prompt lengths and sampling settings before raising the context limit. Omit `QWEN4_KV_CACHE_DTYPE` to return to BF16. To restore Inkling, run `docker compose down` and `sudo systemctl start llm.service`.

Compose configurations are validated locally; actual checkpoint load, MTP and FP8 KV on the A4500 pair still need a GPU test.
