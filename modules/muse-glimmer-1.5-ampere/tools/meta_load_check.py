# SPDX-License-Identifier: Apache-2.0
"""Offline (CPU, no weights read) check of the NVFP4 checkpoint against the
overlaid vLLM model file.

Builds MuseGlimmerForConditionalGeneration on the meta device at TP=1 with the
checkpoint's ModelOpt config, reports which quantization method each layer got,
then feeds every checkpoint tensor (as an empty meta tensor of the right shape
and dtype) through the model's own load_weights and lists parameters that no
tensor reached. Kernel selection and weight post-processing (Marlin repack) are
GPU-only and are not exercised here.

Adapted from tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090 tests/test_model_meta_cpu.py
(Apache-2.0). Run via tools/meta_load_check.sh.
"""
import collections
import json
import os
import sys

import torch

MODEL = os.environ.get("GLIMMER_MODEL_PATH", "/models/model")

# In the CUDA kernel registries these come before Marlin and all need SM100+
# (or vLLM's compiled ops, absent on CPU). On SM86 they reject themselves, so
# skipping them here reproduces the SM86 selection without probing them.
os.environ.setdefault("VLLM_DISABLED_KERNELS", ",".join([
    "FlashInferCuteDslNvFp4LinearKernel",
    "FlashInferCutlassNvFp4LinearKernel",
    "FlashInferB12xNvFp4LinearKernel",
    "CutlassNvFp4LinearKernel",
    "FlashInferCuteDslNvFp4W4A16LinearKernel",
    "FlashInferCutedslMxfp8LinearKernel",
    "FlashInferCutlassMxfp8LinearKernel",
]))

from vllm.config import (  # noqa: E402
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (  # noqa: E402
    ensure_model_parallel_initialized,
    init_distributed_environment,
)

mc = ModelConfig(
    model=MODEL,
    max_model_len=262144,
    limit_mm_per_prompt={"image": 1, "video": 0},
)
print("quantization:", mc.quantization)
vc = VllmConfig(model_config=mc, device_config=DeviceConfig(device="cpu"), load_config=LoadConfig())
ctx = set_current_vllm_config(vc)
ctx.__enter__()
init_distributed_environment(
    world_size=1, rank=0, local_rank=0, backend="gloo",
    distributed_init_method="tcp://127.0.0.1:29535",
)
ensure_model_parallel_initialized(1, 1)

# No GPU: construction only, so hand every attention layer the Triton backend class.
import vllm.v1.attention.selector as _sel  # noqa: E402
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend  # noqa: E402


def _fake_backend(*_a, **_k):
    return TritonAttentionBackend


_sel.get_attn_backend = _fake_backend
for _name, _mod in list(sys.modules.items()):
    if _name.startswith("vllm") and getattr(_mod, "get_attn_backend", None) is not None:
        try:
            _mod.get_attn_backend = _fake_backend
        except Exception:
            pass

# Kernels are chosen in create_weights. On the A4500s (SM86) Marlin serves NVFP4
# and MXFP8 weights; CPU has no Marlin, so report it available for construction.
import importlib  # noqa: E402

for _modname in (
    "vllm.model_executor.layers.quantization.utils.marlin_utils_fp4",
    "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8",
    "vllm.model_executor.kernels.linear.nvfp4.marlin",
    "vllm.model_executor.kernels.linear.mxfp8.marlin",
):
    importlib.import_module(_modname)
for _name, _mod in list(sys.modules.items()):
    if not _name.startswith("vllm"):
        continue
    for _fn in ("is_fp4_marlin_supported", "is_fp8_marlin_supported"):
        if callable(getattr(_mod, _fn, None)):
            try:
                setattr(_mod, _fn, lambda *a, **k: True)
            except Exception:
                pass

# Run ModelOpt's kernel selection against the CUDA registry. The CPU reports no
# compute capability, so (as on SM86) the native FP4/FP8 kernels reject
# themselves and selection falls through to the Marlin weight-only kernels.
import vllm.model_executor.layers.quantization.modelopt as _modelopt  # noqa: E402
from vllm.platforms import PlatformEnum, current_platform  # noqa: E402


def _cuda_registry(fn):
    def wrapped(*args, **kwargs):
        old = current_platform._enum
        current_platform._enum = PlatformEnum.CUDA
        try:
            return fn(*args, **kwargs)
        finally:
            current_platform._enum = old

    return wrapped


for _fn in ("init_nvfp4_linear_kernel", "init_mxfp8_linear_kernel"):
    setattr(_modelopt, _fn, _cuda_registry(getattr(_modelopt, _fn)))

from vllm.model_executor.model_loader.utils import (  # noqa: E402
    get_model_architecture,
    initialize_model,
)

cls, arch = get_model_architecture(mc)
print("class", cls.__name__, arch)
torch.set_default_dtype(torch.bfloat16)
# initialize_model applies the model's hf_to_vllm_mapper to the quant config, as serving does.
with torch.device("meta"):
    model = initialize_model(vllm_config=vc)

methods = collections.Counter()
for _n, m in model.named_modules():
    qm = getattr(m, "quant_method", None)
    if qm is not None:
        tag = type(qm).__name__
        kernel = getattr(qm, "kernel", None)
        if kernel is not None:
            tag += f"[{type(kernel).__name__}]"
        methods[(type(m).__name__, tag)] += 1
for (layer, method), count in sorted(methods.items()):
    print(f"  {layer:34s} -> {method:40s} x{count}")

params = dict(model.named_parameters())
WM = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
print("params", len(params), "checkpoint tensors", len(WM))

from safetensors import safe_open  # noqa: E402

DT = {
    "U8": torch.uint8, "I8": torch.int8, "F16": torch.float16, "BF16": torch.bfloat16,
    "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8,
    "I32": torch.int32, "I64": torch.int64,
}
by_file = collections.defaultdict(list)
for name, shard in WM.items():
    by_file[shard].append(name)


def meta_weights():
    for shard, names in by_file.items():
        with safe_open(f"{MODEL}/{shard}", "pt") as fh:
            for name in names:
                sl = fh.get_slice(name)
                yield name, torch.empty(sl.get_shape(), dtype=DT[sl.get_dtype()], device="meta")


loaded = set(model.load_weights(meta_weights()) or ())
modules = dict(model.named_modules())


def _expected_unloaded(param_name: str) -> bool:
    # W4A16 NVFP4 layers register a NaN input_scale placeholder for legacy
    # checkpoints and retire it after loading; genuine exports have none.
    mod_name, _, leaf = param_name.rpartition(".")
    qm = getattr(modules.get(mod_name), "quant_method", None)
    return leaf == "input_scale" and getattr(qm, "fmt", None) is _modelopt._DROP_INPUT_SCALE


unloaded = sorted(set(params) - loaded)
placeholders = [n for n in unloaded if _expected_unloaded(n)]
missing = [n for n in unloaded if not _expected_unloaded(n)]
print("loaded params", len(loaded), "W4A16 input_scale placeholders", len(placeholders),
      "missing", len(missing))
for name in missing[:20]:
    print("  missing:", name)
print("META_LOAD_OK" if not missing else "META_LOAD_MISSING")
sys.exit(0 if not missing else 1)
