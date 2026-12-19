#!/usr/bin/env bash
# CPU-only: build the model on the meta device with the overlaid model file and
# check that every NVFP4 checkpoint tensor maps onto a parameter. No GPU, no network.
#
#   ./tools/meta_load_check.sh
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
HUB="${GLIMMER_HF_HUB:-/tank/backups/llm-models/hub}"
REV="${GLIMMER_MODEL_REVISION:-10be8b0abc62ea899ac715f7d9ad29517b203604}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae}"
P=/usr/local/lib/python3.14/dist-packages/vllm

exec docker run --rm --network none --memory "${MEM:-16g}" \
  -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e GLIMMER_MODEL_PATH="/hf-hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/$REV" \
  -v "$HUB":/hf-hub:ro \
  -v "$D/overlay/muse_glimmer.py":"$P/model_executor/models/muse_glimmer.py":ro \
  -v "$D/tools/meta_load_check.py":/opt/glimmer/meta_load_check.py:ro \
  --entrypoint python3 "$IMAGE" /opt/glimmer/meta_load_check.py
