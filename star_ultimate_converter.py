import os
import re
import json
import time
import glob
import math
import inspect
import gc
import subprocess
import tempfile
import shutil

import torch
import folder_paths
import safetensors
import safetensors.torch
import comfy.utils

from collections import Counter, OrderedDict

try:
    import gguf
    GGUF_AVAILABLE = True
except ImportError:
    gguf = None
    GGUF_AVAILABLE = False
    print("⚠️ [Star Ultimate Model Converter] gguf package not found. GGUF target formats will not be available (pip install gguf).")

try:
    import comfy_kitchen as ck
    from comfy_kitchen.registry import registry as ck_registry
    from comfy_kitchen.tensor import (
        TensorCoreConvRotW4A4Layout,
        TensorCoreMXFP8Layout,
        TensorCoreNVFP4Layout,
        TensorWiseINT8Layout,
    )
    KITCHEN_AVAILABLE = True
except ImportError:
    ck = None
    ck_registry = None
    TensorCoreConvRotW4A4Layout = None
    TensorCoreMXFP8Layout = None
    TensorCoreNVFP4Layout = None
    TensorWiseINT8Layout = None
    KITCHEN_AVAILABLE = False
    print("⚠️ [Star Ultimate Model Converter] comfy-kitchen not found.")

W4A8_LAYOUT = None
try:
    from comfy_kitchen.tensor import AsymW4A8Int8Layout as W4A8_LAYOUT
except ImportError:
    try:
        from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout as W4A8_LAYOUT
    except ImportError:
        W4A8_LAYOUT = None

W4A8_AVAILABLE = W4A8_LAYOUT is not None

AWQ_W4A16_LAYOUT = None
try:
    from comfy_kitchen.tensor import TensorCoreAWQW4A16Layout as AWQ_W4A16_LAYOUT
except ImportError:
    try:
        from comfy_kitchen.tensor.awq_w4a16 import TensorCoreAWQW4A16Layout as AWQ_W4A16_LAYOUT
    except ImportError:
        AWQ_W4A16_LAYOUT = None

AWQ_W4A16_AVAILABLE = AWQ_W4A16_LAYOUT is not None

NODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_JSON = os.path.join(NODE_DIR, "models.json")

EXTENDED_METADATA_KEYS = ["config", "license", "encrypted_wandb_properties"]
AIO_MODEL_PREFIX = "model.diffusion_model."

TARGET_FORMATS = [
    "nvfp4",
    "fp8",
    "mxfp8",
    "int8",
    "int8_convrot",
    "int4_convrot",
    "int8_convrot_pruned",
    "int4_convrot_pruned",
    # [W8A16] Same storage as int8 / int8_convrot, plus the per-module
    # "full_precision_matrix_mult": true flag (see W8A16_TARGET_FORMATS below).
    "w8a16",
    "w8a16_convrot",
    "w8a16_convrot_pruned",
    "w4a8_convrot",
    "w4a8_convrot_pruned",
    "w6a8_convrot",
    "w6a8_convrot_pruned",
    # [W3A8 / W5A8] Same comfy-kitchen AsymW4A8Int8Layout class, bits=3 and
    # bits=5. Constants and design notes live in the W3A8_* / W5A8_* block below.
    "w3a8_convrot",
    "w3a8_convrot_pruned",
    "w5a8_convrot",
    "w5a8_convrot_pruned",
    "awq_w4a16",
    "w4a4",
    "minimax_h3_native_mix",
    "svdquant_w4a4",
    "fp16",
    "fp32",

    # GGUF legacy targets
    "gguf_f16",
    "gguf_bf16",
    "gguf_q8_0",
    "gguf_q5_1",
    "gguf_q5_0",
    "gguf_q4_1",
    "gguf_q4_0",

    # GGUF K-quant targets
    "gguf_q3_k_s",
    "gguf_q3_k_m",
    "gguf_q4_k_s",
    "gguf_q4_k_m",
    "gguf_q5_k_s",
    "gguf_q5_k_m",
    "gguf_q6_k",
]

# [W8A16] int8 weights, bf16 compute.
#
# These targets store byte-for-byte what `int8` / `int8_convrot` store: an
# int8_tensorwise weight (int8 qdata + weight_scale, optional ConvRot GS:256),
# because ComfyUI has no separate 8-bit "activation" storage -- activations are
# never saved. What differs is one per-module comfy_quant flag,
# "full_precision_matrix_mult": true, which makes ComfyUI dequantize the weight
# to the compute dtype and run a plain bf16 matmul instead of the fused int8 GEMM
# (comfy-kitchen's int8_linear, which quantizes activations per row inside the
# kernel). So: no activation quantization error, at ~2x matmul cost and a bf16
# copy of each weight during the layer. See ComfyUI's QUANTIZATION.md,
# "Format options" -> full_precision_matrix_mult.
W8A16_TARGET_FORMATS = ("w8a16", "w8a16_convrot", "w8a16_convrot_pruned")

GGUF_LEGACY_QUANT_MAP = {
    # None means "no override": the writer then keeps each tensor's source
    # dtype, so gguf_f16 and gguf_bf16 produced identical files and neither
    # converted to the precision in its name.
    "gguf_f16": "F16",
    "gguf_bf16": "BF16",
    "gguf_q8_0": "Q8_0",
    "gguf_q5_1": "Q5_1",
    "gguf_q5_0": "Q5_0",
    "gguf_q4_1": "Q4_1",
    "gguf_q4_0": "Q4_0",
}

GGUF_KQUANT_MAP = {
    "gguf_q3_k_s": "q3_k_s",
    "gguf_q3_k_m": "q3_k_m",
    "gguf_q4_k_s": "q4_k_s",
    "gguf_q4_k_m": "q4_k_m",
    "gguf_q5_k_s": "q5_k_s",
    "gguf_q5_k_m": "q5_k_m",
    "gguf_q6_k": "q6_k",
}

GGUF_TARGET_FORMATS = set(GGUF_LEGACY_QUANT_MAP) | set(GGUF_KQUANT_MAP)
GGUF_QUANTIZATION_THRESHOLD = 1024

GGUF_IMG_ARCH_LIST = {
    "flux", "sd1", "sdxl", "sd3", "aura", "hidream", "cosmos", "ltxv",
    "ltxv_upscaler", "hyvid", "wan", "lumina2", "qwen_image", "ideogram",
    "krea2", "minimax_h3", "minimax_h3_vae", "minimax_music3",
}

GGUF_TXT_ARCH_LIST = {
    "t5", "t5encoder", "llama", "qwen2vl", "qwen3", "qwen3vl", "qwen35",
    "gemma3", "gemma4", "minimax_music3",
}

MODEL_TYPE_TO_GGUF_ARCH = {
    "Chroma": "flux",
    "Flux1 / Flux2": "flux",
    "Flux 2 Tight": "flux",
    "Ideogram-4": "ideogram",
    "Krea-2": "krea2",
    "LTX-Video (All Versions)": "ltxv",
    "LTX-2.5": "ltxv",
    "Qwen-Image": "qwen_image",
    "Qwen-Image W4A8": "qwen_image",
    "SDXL (Not NVFP4)": "sdxl",
    "Wan (All Versions)": "wan",
    "minimax_h3": "minimax_h3",
    "minimax_h3_ref_nvfp4_fp8": "minimax_h3",
    "minimax_h3_ref_nvfp4_int8convrot": "minimax_h3",
    "minimax_h3_int4_tensorwise_experimental": "minimax_h3",
    "minimax_h3_int8convrot_int4fc2": "minimax_h3",
    "minimax_h3_int8convrot_int4mlp": "minimax_h3",
    "minimax_h3_vae": "minimax_h3_vae",
}

GGUF_MAX_TENSOR_NAME_LENGTH = 127
GGUF_MAX_TENSOR_DIMS = 4
# A hung llama-quantize otherwise blocks the ComfyUI worker forever.
KQUANT_TIMEOUT_SECONDS = 3600

MINIMAX_H3_BOUNDARY_BLOCKS = {0, 1, 47, 48, 49}
MINIMAX_H3_NVFP4_GROUPSIZE = 16

CONVROT_GROUPSIZE = 256
INT4_QUANT_GROUPSIZE = 64

SVDQ_OVERSAMPLE = 16
SVDQ_NITER = 2

AWQ_PRESCALE_ALPHA = 0.5

W4A8_GROUP_SIZE = 16
W4A8_CONVROT_GROUPSIZE = 256
W4A8_FORMAT_NAME = "asym_w4a8_int8"
W4A8_SYMMETRIC = True
W4A8_CODEBOOK = True

# W6A8: same AsymW4A8Int8Layout class as W4A8, selected via bits=6 (default
# is 4). Landed in Comfy-Org/comfy-kitchen#191 (merged commit e33c9bd,
# "Add w6a8 quantization support"), with CUDA, HIP/ROCm, eager, and Triton
# backend coverage all added in the same commit -- this is not CUDA-only.
# ComfyUI-core support is Comfy-Org/ComfyUI#16483. Still requires a
# comfy-kitchen build that actually contains this commit; the "bits" kwarg
# check below is the runtime capability probe for that, so an older
# installed comfy-kitchen still fails with a clear error instead of silently
# misquantizing. group_size=16 matches the PR's own benchmark notes: group
# sizes below 16 don't help at 6 bits since g16 already sits on the int8
# rounding floor. codebook=False is used for W6A8's uniform (non-codebook)
# 6-bit path, per the PR's original design description -- this node's
# TypeError-fallback path exists as a safety net for this codebook default
# should it turn out to differ from what a specific installed build expects.
W6A8_GROUP_SIZE = 16
W6A8_CONVROT_GROUPSIZE = 256
W6A8_BITS = 6
W6A8_FORMAT_NAME = "w6a8_int8"

# W3A8 / W5A8: the same AsymW4A8Int8Layout class a third and fourth time, selected
# via bits=3 and bits=5. Landed in Comfy-Org/comfy-kitchen#303 ("Add w3 and w5
# quantization formats", kijai's w3w5 branch). The bit depth is implied by the
# packed row width, so the checkpoint needs no extra metadata:
#   bits=3 -> 3K/8 bytes per row: 2-bit plane (K/4) + 1-bit plane (K/8), 8-entry
#             codebook (the PR's frozen Lloyd-Max LUT8)   -> codebook=True
#   bits=5 -> 5K/8 bytes per row: nibble plane (K/2) + 1-bit plane (K/8), uniform
#             -15..15 levels, no codebook               -> codebook=False
# The layout's own state_dict_tensors() emits the 8-entry "_codebook" tensor for
# bits=3, which store_w4a8_quantized_weight() already routes to weight_codebook.
# ComfyUI still needs the matching "w3a8_int8" / "w5a8_int8" loader registration
# (comfy-kitchen's ops.py / quant_ops.py); until that lands this node can write
# these files but ComfyUI cannot load them.
W3A8_GROUP_SIZE = 16
W3A8_CONVROT_GROUPSIZE = 256
W3A8_BITS = 3
W3A8_CODEBOOK = True
W3A8_FORMAT_NAME = "w3a8_int8"

W5A8_GROUP_SIZE = 16
W5A8_CONVROT_GROUPSIZE = 256
W5A8_BITS = 5
W5A8_CODEBOOK = False
W5A8_FORMAT_NAME = "w5a8_int8"

AWQ_W4A16_GROUP_SIZE = 64
LEARNED_ROUNDING_DEFAULT_ITERS = 200
LEARNED_ROUNDING_DEFAULT_LR = 0.01
LEARNED_ROUNDING_DEFAULT_TOPK_RATIO = 0.25
AWQ_W4A16_FORMAT_NAME = "awq_w4a16"

PRECISION_RE = re.compile(
    r"[-_.]("
    r"fp32|fp16|bf16|mxfp8|"
    r"fp8(?:_e[45]m[23](?:fn|fnuz)?)?(?:_scaled)?(?:_fast)?|"
    r"int[48](?:_convrot)?(?:_tensorwise)?(?:_pruned)?|"
    r"w[3456]a8(?:_convrot)?(?:_pruned)?|"
    r"w8a16(?:_convrot)?(?:_pruned)?|"
    r"awq_w4a16|"
    r"nvfp4|svdquant_w4a4|w4a4|minimax_h3_native_mix"
    r")(?=[-_.]|$)",
    re.IGNORECASE,
)

# ROCm/AWQ toolchains can emit the fnuz variants; without them those tensors are
# treated as ordinary floats and pass through un-dequantized.
FP8_DTYPES = tuple(
    d for d in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
    ) if d is not None
)
E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)

DTYPE_NAMES = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "fp8_e4m3fn",
    torch.float8_e5m2: "fp8_e5m2",
    torch.int8: "int8",
}


def detect_input_format(sd, metadata):
    counts = Counter(DTYPE_NAMES.get(v.dtype, str(v.dtype)) for v in sd.values())
    parts = [f"{name} ({n} tensors)" for name, n in counts.most_common()]
    fmt = ", ".join(parts)

    if "scaled_fp8" in sd:
        fmt += " [ComfyUI scaled fp8]"
    elif metadata and "_quantization_metadata" in metadata:
        fmt += " [quantization metadata]"

    return fmt


def format_size(num_bytes):
    return f"{num_bytes / (1024**3):.2f} GB"


def load_model_configs():
    with open(MODELS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


_VARIANT_META_FIELDS = ("_note", "when_has", "when_missing", "variants")


def _variant_matches(variant, tensor_keys):
    """True when every ``when_has`` marker appears inside some tensor name and no
    ``when_missing`` marker does. A variant with neither matches nothing."""
    has = variant.get("when_has") or []
    missing = variant.get("when_missing") or []
    if has and not all(any(marker in key for key in tensor_keys) for marker in has):
        return False
    if missing and any(any(marker in key for key in tensor_keys) for marker in missing):
        return False
    return bool(has or missing)


def _apply_variant(profile, variant, default):
    """Overlay a variant on its base profile.

    ``<field>`` replaces the base value, ``<field>_add`` appends to it. Meta keys
    (``_note``, ``when_*``, ``variants``) never reach the profile.
    """
    merged = dict(profile)
    for field, value in variant.items():
        if field in _VARIANT_META_FIELDS:
            continue
        if field.endswith("_add"):
            target = field[:-4]
            base = list(merged.get(target, default.get(target, [])))
            for entry in value:
                if entry not in base:
                    base.append(entry)
            merged[target] = base
        else:
            merged[field] = value
    return merged


def _pick_variant(profile, tensor_keys):
    keys = tuple(tensor_keys or ())
    if not keys:
        return None
    for variant in profile.get("variants") or []:
        if _variant_matches(variant, keys):
            return variant
    return None


def profile_variant_note(configs, model_type, tensor_keys):
    """Description of the variant that applies to these tensor keys, if any."""
    profile = configs["models"].get(model_type, configs["default"])
    variant = _pick_variant(profile, tensor_keys)
    if variant is None:
        return None
    return variant.get("_note") or "unnamed variant"


def get_profile(configs, model_type, tensor_keys=None):
    default = configs["default"]
    profile = configs["models"].get(model_type, default)

    variant = _pick_variant(profile, tensor_keys)
    if variant is not None:
        profile = _apply_variant(profile, variant, default)

    return (
        profile.get("blacklist", default.get("blacklist", [])),
        profile.get("fp8_layers", default.get("fp8_layers", [])),
        profile.get("preserve_extended_metadata", default.get("preserve_extended_metadata", False)),
        profile.get("force_int8_layers", default.get("force_int8_layers", [])),
        profile.get("awq_prescale_layers", default.get("awq_prescale_layers", [])),
        profile.get("pruned_extra_blacklist", default.get("pruned_extra_blacklist", [])),
        profile.get("int8_convrot_layers", default.get("int8_convrot_layers", [])),
        profile.get("int4_convrot_layers", default.get("int4_convrot_layers", [])),
        profile.get("keep_fp32", default.get("keep_fp32", [])),
        profile.get("keep_fp16", default.get("keep_fp16", [])),
        profile.get("w4a8_blacklist", default.get("w4a8_blacklist", [])),
        profile.get("w4a8_keep_fp32", default.get("w4a8_keep_fp32", [])),
        profile.get("w4a8_keep_fp16", default.get("w4a8_keep_fp16", [])),
        profile.get("awq_w4a16_layers", default.get("awq_w4a16_layers", [])),
    )


def blacklisted_dtype(k: str, keep_fp32, keep_fp16) -> torch.dtype:
    if keep_fp32 and any(name in k for name in keep_fp32):
        return torch.float32
    if keep_fp16 and any(name in k for name in keep_fp16):
        return torch.float16
    return torch.bfloat16


def resolve_input(mode, diffusion_model, checkpoint, text_encoder, custom_path, vae="None"):
    if mode == "Custom Path":
        custom_path = (custom_path or "").strip().strip('"')
        if not custom_path:
            raise ValueError("Mode is 'Custom Path' but no custom path was provided.")

        src = os.path.normpath(os.path.expanduser(custom_path))
        # [SECURITY PATCH] path traversal guard v3.
        # Accept a path when EITHER its logical location is inside an allowed folder
        # (so a symlink/junction *placed inside* models\ works -- e.g. a staging
        # folder that lives on another drive) OR its resolved target is inside one
        # (so a link pointing into another registered model root also works).
        # Trusting the logical location is safe enough here: a workflow cannot create
        # a symlink, so only links the user already made are honoured.
        allowed_dirs = []
        for _fps in folder_paths.folder_names_and_paths.values():
            allowed_dirs.extend([p for p in _fps[0]])
        allowed_dirs.append(os.path.dirname(folder_paths.__file__))
        allowed_dirs = [(_a, _r) for _a, _r in
                        ((os.path.abspath(p), os.path.realpath(p)) for p in allowed_dirs if p)]
        def _star_within(_p):
            _logical = os.path.normcase(os.path.abspath(_p))
            _real = os.path.normcase(os.path.realpath(_p))
            for _la, _lr in allowed_dirs:
                _la = os.path.normcase(_la)
                _lr = os.path.normcase(_lr)
                if (_logical == _la or _logical.startswith(_la + os.sep)
                        or _real == _lr or _real.startswith(_lr + os.sep)):
                    return True
            return False
        _star_parent = os.path.dirname(src)
        if not (_star_within(src) or (os.path.isdir(_star_parent) and _star_within(_star_parent))):
            raise ValueError(
                f"Security Error: custom path '{src}' is outside all registered "
                "ComfyUI folders. Use a path inside your ComfyUI model/input/output "
                "directories (or a folder added via extra_model_paths.yaml)."
            )

        if os.path.isdir(src):
            files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
            if files:
                return files, os.path.dirname(src), os.path.basename(src)

            # No safetensors shards found -- look for a single pickle-format
            # checkpoint (.pth/.pt/.ckpt) instead. Unlike safetensors shards,
            # multiple matches here are NOT safely mergeable as "parts of one
            # model" (e.g. a repo folder with a separate VAE .pth alongside
            # a separate DiT .pth) -- refuse rather than silently combining
            # unrelated checkpoints into one broken state dict.
            pickle_files = sorted(
                glob.glob(os.path.join(src, "*.pth"))
                + glob.glob(os.path.join(src, "*.pt"))
                + glob.glob(os.path.join(src, "*.ckpt"))
            )
            if len(pickle_files) == 1:
                fp = pickle_files[0]
                return [fp], os.path.dirname(fp), os.path.splitext(os.path.basename(fp))[0]
            if len(pickle_files) > 1:
                names = ", ".join(os.path.basename(f) for f in pickle_files)
                raise ValueError(
                    f"Found {len(pickle_files)} .pth/.pt/.ckpt files in {src} ({names}) -- "
                    "these are not safely assumed to be shards of one model (unlike "
                    ".safetensors shards). Point Custom Path directly at the one specific "
                    "file you want to convert instead of this folder."
                )
            raise ValueError(
                f"No .safetensors, .pth, .pt, or .ckpt files found in: {src}"
            )

        if os.path.isfile(src):
            return [src], os.path.dirname(src), os.path.splitext(os.path.basename(src))[0]

        raise ValueError(f"Path not found: {src}")

    elif mode == "Diffusion Model":
        if not diffusion_model or diffusion_model == "None":
            raise ValueError("No Diffusion Model selected. Please choose a model from the dropdown.")

        path = folder_paths.get_full_path("diffusion_models", diffusion_model)
        if not path:
            raise ValueError(f"Diffusion Model not found: {diffusion_model}")

        return [path], os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]

    elif mode == "VAE":
        if not vae or vae == "None":
            raise ValueError("No VAE selected. Please choose a model from the dropdown.")

        path = folder_paths.get_full_path("vae", vae)
        if not path:
            raise ValueError(f"VAE not found: {vae}")

        return [path], os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]

    elif mode == "Text-Encoder":
        if not text_encoder or text_encoder == "None":
            raise ValueError("No Text-Encoder selected. Please choose a model from the dropdown.")

        path = folder_paths.get_full_path("text_encoders", text_encoder)
        if not path:
            path = folder_paths.get_full_path("clip", text_encoder)
        if not path:
            raise ValueError(f"Text-Encoder not found: {text_encoder}")

        return [path], os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]

    raise ValueError(f"Unknown mode: {mode}")


def diffusion_models_dir():
    paths = folder_paths.get_folder_paths("diffusion_models") or []
    for p in paths:
        if os.path.basename(os.path.normpath(p)) == "diffusion_models":
            return p
    if not paths:
        raise ValueError(
            "No 'diffusion_models' folder is registered with ComfyUI, so there is "
            "nowhere to write the converted model."
        )
    return paths[0]


def pick_nvfp4_backend(device):
    """Probe NVFP4 quantization once and pick a backend that actually works.

    comfy-kitchen dispatches quantize_nvfp4 hip -> cuda -> triton -> eager and
    does not fall back when a backend raises. ROCm has no HIP NVFP4 kernel, so
    dispatch lands on the Triton kernel (NVIDIA inline PTX), which cannot be
    compiled for AMD GPUs. Returns None if the default backend works, otherwise
    the name of a backend that does.
    """
    if not KITCHEN_AVAILABLE or TensorCoreNVFP4Layout is None:
        raise RuntimeError("NVFP4 requires comfy-kitchen TensorCoreNVFP4Layout.")
    probe = torch.randn(32, 32, device=device, dtype=torch.float32)
    try:
        TensorCoreNVFP4Layout.quantize(probe)
        return None
    except Exception as e:
        first_line = (str(e).splitlines() or [""])[0][:160]
        print(f"⚠️ NVFP4 default backend failed ({first_line}). Trying fallback backends...")
        for backend in ("triton", "eager"):
            try:
                with ck.use_backend(backend):
                    TensorCoreNVFP4Layout.quantize(probe)
                print(f"✅ NVFP4: using '{backend}' backend")
                return backend
            except Exception:
                continue
    raise RuntimeError(
        "NVFP4 quantization failed on every comfy_kitchen backend in this environment. "
        "Try converting with device=cpu, or update comfy-kitchen."
    )


def pick_mxfp8_backend(device):
    if not KITCHEN_AVAILABLE or TensorCoreMXFP8Layout is None:
        raise RuntimeError("MXFP8 requires comfy-kitchen TensorCoreMXFP8Layout.")

    probe = torch.randn(32, 32, device=device, dtype=torch.float32)

    try:
        TensorCoreMXFP8Layout.quantize(probe)
        return None
    except Exception as e:
        print(f"⚠️ MXFP8 default backend failed ({e}). Trying fallback backends...")

    for backend in ("triton", "eager"):
        try:
            with ck_registry.use_backend(backend):
                TensorCoreMXFP8Layout.quantize(probe)
            print(f"✅ MXFP8: using '{backend}' backend")
            return backend
        except Exception:
            continue

    raise RuntimeError(
        "MXFP8 quantization is not supported by any comfy_kitchen backend in this environment. "
        "Try updating comfy-kitchen and PyTorch."
    )


_HADAMARD_CACHE = {}


def build_hadamard(size: int, device="cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Normalized regular orthogonal Hadamard matrix (Kronecker/Theorem-3.3
    construction for power-of-4 sizes, scipy fallback otherwise). Ported
    verbatim from silveroxides/convert_to_quant's utils/convrot.py.
    """
    cache_key = (size, str(device), dtype)
    if cache_key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[cache_key]
    if size < 4 or (size & (size - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {size}")

    is_power_of_4 = (size.bit_length() - 1) % 2 == 0
    if not is_power_of_4:
        from scipy.linalg import hadamard as scipy_hadamard
        h_np = scipy_hadamard(size)
        h = torch.from_numpy(h_np).to(device=device, dtype=dtype) / (size ** 0.5)
        _HADAMARD_CACHE[cache_key] = h
        return h

    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype, device=device,
    )
    h = h4
    current_size = 4
    while current_size < size:
        h = torch.kron(h, h4)
        current_size *= 4
    h = h / (size ** 0.5)
    _HADAMARD_CACHE[cache_key] = h
    return h


def rotate_weight(weight: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    """W_rot = W @ H_block^T, applied group-wise along in_features. Ported verbatim from convrot.py."""
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {group_size}")
    n_groups = in_f // group_size
    w_grouped = weight.view(out_f, n_groups, group_size)
    h_t = h.T.to(dtype=weight.dtype, device=weight.device)
    return torch.matmul(w_grouped, h_t).reshape(out_f, in_f)


def resolve_int8_convrot_group_size(in_features: int, requested_group_size: int):
    """Largest usable regular-Hadamard group, halving by 4: 256 -> 64 -> 16 -> 4.

    Every step is a power of four, so `build_hadamard` can construct it. The chain
    stops at no rotation, which is what the reference convrot.py does for sizes that
    divide none of them. Group 16 matters in practice: Qwen3.5's vision block
    `mlp.linear_fc2` has in_features 4304 (= 269 * 16), and Comfy-Org's own
    qwen3.5_9b int8 file records `convrot_groupsize: 16` for those 27 layers rather
    than leaving them unrotated.
    """
    gs = requested_group_size
    while gs >= 4:
        if in_features % gs == 0:
            return gs
        gs //= 4
    return None


def _required_convrot_gs(in_features: int) -> int:
    """ConvRot W4A4/W4A8 have no unrotated mode: a layer with no usable 256/64/16/4
    group must fail loudly instead of being quantized with a group size the
    layout will reject (the caller degrades it to bf16 and counts the failure)."""
    gs = resolve_int8_convrot_group_size(in_features, CONVROT_GROUPSIZE)
    if gs is None:
        raise ValueError(
            f"in_features {in_features} is not divisible by 4; "
            "ConvRot W4A4/W4A8 needs a rotate group of 256, 64, 16 or 4"
        )
    return gs


def as_w8a16_conf(layer_conf):
    """[W8A16] Mark an int8_tensorwise layer as weight-only, in place.

    ComfyUI reads this from the module's comfy_quant JSON and then dequantizes
    the int8 weight for a bf16 matmul instead of running the int8 GEMM.
    """
    layer_conf["full_precision_matrix_mult"] = True
    return layer_conf


def quantize_int8_rowwise_convrot(
    weight_f32: torch.Tensor,
    convrot_groupsize: int = CONVROT_GROUPSIZE,
    use_learned_rounding: bool = False,
    learned_rounding_iters: int = LEARNED_ROUNDING_DEFAULT_ITERS,
    learned_rounding_lr: float = LEARNED_ROUNDING_DEFAULT_LR,
    learned_rounding_topk_ratio: float = LEARNED_ROUNDING_DEFAULT_TOPK_RATIO,
):
    """
    Row-wise INT8 quantization with optional group-wise ConvRot rotation and
    optional learned-rounding refinement. Storage convention (weight.shape =
    (out_features, in_features)) and the exact metadata keys below were
    confirmed against silveroxides/convert_to_quant's own
    test_int8_convrot_serialization.py:
      qdata: int8, shape (out_features, in_features)
      scale: float32, shape (out_features, 1)
      quant_conf: {"format": "int8_tensorwise", "per_row": True,
                   "convrot": bool, "convrot_groupsize": int (only if rotated)}
    """
    out_f, in_f = weight_f32.shape
    resolved_gs = resolve_int8_convrot_group_size(in_f, convrot_groupsize)

    w = weight_f32
    convrot_used = False
    if resolved_gs is not None:
        try:
            h = build_hadamard(resolved_gs, device=weight_f32.device, dtype=torch.float32)
            w = rotate_weight(weight_f32, h, resolved_gs)
            convrot_used = True
        except Exception as e:
            print(f"⚠️ ConvRot rotation failed, falling back to unrotated INT8: {e}")
            w = weight_f32
            convrot_used = False

    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / 127.0

    if use_learned_rounding:
        qdata = learned_round_refine(
            w, 1.0 / scale, torch.int8,
            num_iter=learned_rounding_iters,
            lr=learned_rounding_lr,
            topk_ratio=learned_rounding_topk_ratio,
        )
    else:
        qdata = (w / scale).round().clamp(-127, 127).to(torch.int8)

    quant_conf = {"format": "int8_tensorwise", "per_row": True}
    if convrot_used:
        quant_conf["convrot"] = True
        quant_conf["convrot_groupsize"] = resolved_gs

    return qdata, scale.to(torch.float32), quant_conf


def learned_round_refine(
    weight_f32: torch.Tensor,
    scale: torch.Tensor,
    target_dtype: torch.dtype,
    num_iter: int = LEARNED_ROUNDING_DEFAULT_ITERS,
    lr: float = LEARNED_ROUNDING_DEFAULT_LR,
    topk_ratio: float = LEARNED_ROUNDING_DEFAULT_TOPK_RATIO,
):
    """
    Refine a naive round-to-nearest quantization by gradient descent on a
    continuous delta added to the rounded value, minimizing reconstruction
    error projected onto the weight's own top-k SVD subspace.

    Ported (leaner: AdamW only, no optimizer/scheduler variants, no
    early-stop heuristics) from silveroxides/convert_to_quant's
    learned_rounding.py. Calibration-free: U_k/Vh_k come from the weight's
    own SVD, no activation data. Output format is unchanged -- this only
    changes which grid value each weight rounds to, so it stays fully
    compatible with the existing dequantize/loader pipeline.

    weight_f32: the original float32 weight, shape (M, N)
    scale: per-tensor or per-row scale already used to produce the naive
           quantization (weight_f32 / scale must land in target_dtype's range)
    target_dtype: e.g. torch.float8_e4m3fn or torch.int8
    Returns: refined weight tensor already cast to target_dtype
    """
    # ComfyUI runs node FUNCTION calls inside torch.inference_mode(), which
    # permanently tags every tensor created there as a non-differentiable
    # "inference tensor" -- requires_grad=True on such a tensor is silently
    # defeated, so loss.backward() below would fail with "does not require
    # grad and does not have a grad_fn" even though delta is explicitly
    # created with requires_grad=True. Step out of inference_mode and clone
    # the incoming tensors so this function's whole computation graph is
    # built from ordinary (non-inference) tensors.
    with torch.inference_mode(False), torch.enable_grad():
        weight_f32 = weight_f32.clone()
        scale = scale.clone()

        device = weight_f32.device
        m, n = weight_f32.shape
        k = max(1, min(int(min(m, n) * topk_ratio), min(m, n)))

        # The refinement adds a sub-step offset to the rounded value and then
        # re-quantizes, so "round" must mean the TARGET's own grid. int8 is a unit
        # grid -- round before the cast. float8_e4m3fn is not (0.125 steps in
        # [1,2), 8 in [64,128)): rounding to integers first discards mantissa bits
        # and zeroes everything below half a step, which made the fp8 path
        # measurably WORSE than plain rounding (+3.3% weight error, 23% of
        # weights changed, 200 iters). For float targets, clamp only and let the
        # cast round.
        is_fp = target_dtype.is_floating_point
        clamp_min = torch.finfo(target_dtype).min if is_fp else -127
        clamp_max = torch.finfo(target_dtype).max if is_fp else 127

        def _to_grid(x):
            if not is_fp:
                x = x.round()
            return x.clamp(clamp_min, clamp_max).to(target_dtype).to(torch.float32)

        with torch.no_grad():
            try:
                u, s, v = torch.svd_lowrank(weight_f32, q=min(k + 8, min(m, n)), niter=2)
                u_k, vh_k = u[:, :k].contiguous(), v[:, :k].transpose(-2, -1).contiguous()
            except Exception:
                # Degenerate (all-zero / non-finite) tensor: no SVD subspace to
                # project onto, so just return the naive quantization untouched.
                # Cast to the storage dtype: _to_grid stays float32 so the SVD math
                # below runs in fp32, but callers store the return value verbatim and
                # write int8 / float8 metadata for it -- a float32 payload there makes
                # the file contradict its own comfy_quant record.
                return _to_grid(weight_f32 * scale).to(target_dtype)

            w_rounded = _to_grid(weight_f32 * scale)

        delta = torch.zeros_like(w_rounded, requires_grad=True)
        optimizer = torch.optim.AdamW([delta], lr=lr)

        best_loss = float("inf")
        best_delta = torch.zeros_like(w_rounded)

        for _ in range(max(1, num_iter)):
            optimizer.zero_grad()
            dequant = (w_rounded + delta) / scale
            error = dequant - weight_f32
            projected_error = u_k.T @ error @ vh_k.T
            loss = torch.linalg.norm(projected_error)
            if not torch.isfinite(loss):
                break
            loss_val = loss.item()
            if loss_val < best_loss:
                best_loss = loss_val
                best_delta = delta.detach().clone()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        # w_rounded holds grid values and best_delta is a sub-step offset, so the
        # final re-quantization has to use the same grid as _to_grid(): a bare
        # .to() truncates toward zero for int8 and therefore shifts every weight
        # whose delta points toward zero by a full LSB (measured on Qwen3.5-9B:
        # ~49% of all weights moved one LSB, +155% relative weight error versus
        # plain round-to-nearest).
        return _to_grid(w_rounded + best_delta).to(target_dtype)


def compute_awq_prescale(weight: torch.Tensor, alpha: float = AWQ_PRESCALE_ALPHA) -> torch.Tensor:
    w = weight.float()
    channel_mag = w.abs().mean(dim=0).clamp(min=1e-5)
    s = channel_mag.pow(alpha)
    s = (s / s.mean()).clamp(min=1e-4)
    return s


def pack_int4_nibbles(q: torch.Tensor) -> torch.Tensor:
    if q.shape[1] % 2 != 0:
        raise ValueError(f"in_features {q.shape[1]} is odd, cannot pack 2-per-byte cleanly.")

    low = (q[:, 0::2] & 0x0F).to(torch.uint8)
    high = (q[:, 1::2] & 0x0F).to(torch.uint8)
    packed = low | (high << 4)
    return packed


def block_index_from_key(k: str):
    # AIO checkpoints keep the 'model.diffusion_model.' prefix on tensor keys.
    if k.startswith(AIO_MODEL_PREFIX):
        k = k[len(AIO_MODEL_PREFIX):]
    if not k.startswith("blocks."):
        return None

    parts = k.split(".", 2)
    try:
        return int(parts[1])
    except (IndexError, ValueError):
        return None


def svd_lowrank(weight: torch.Tensor, rank: int, oversample: int = SVDQ_OVERSAMPLE, niter: int = SVDQ_NITER):
    w = weight.float()
    min_dim = min(w.shape)
    rank = max(1, min(int(rank), min_dim))
    q = min(rank + max(0, int(oversample)), min_dim)

    if min_dim <= max(q, 32):
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        u_r, s_r, vh_r = u[:, :rank], s[:rank], vh[:rank, :]
    else:
        u, s, v = torch.svd_lowrank(w, q=q, niter=max(0, int(niter)))
        u_r, s_r, vh_r = u[:, :rank], s[:rank], v[:, :rank].transpose(-2, -1)

    return (u_r * s_r.unsqueeze(0)).contiguous(), vh_r.contiguous()


def svdquant_split(weight: torch.Tensor, rank: int, groupsize: int, refine_iters: int):
    if TensorCoreConvRotW4A4Layout is None:
        raise RuntimeError("SVDQuant W4A4 requires comfy-kitchen TensorCoreConvRotW4A4Layout.")

    w = weight.float()
    w_norm = torch.linalg.matrix_norm(w).item()
    if not math.isfinite(w_norm) or w_norm == 0.0:
        return None

    layout = TensorCoreConvRotW4A4Layout
    qw = torch.zeros((), device=w.device, dtype=torch.float32)

    best = None
    best_err = float("inf")

    for _ in range(max(1, refine_iters)):
        target = w - qw
        l1, l2 = svd_lowrank(target, rank, oversample=SVDQ_OVERSAMPLE, niter=SVDQ_NITER)

        l1 = l1.to(torch.bfloat16)
        l2 = l2.to(torch.bfloat16)

        lw = l1.float() @ l2.float()
        residual = (w - lw).to(torch.bfloat16)

        qdata, params = layout.quantize(residual.float().contiguous(), convrot_groupsize=groupsize)
        qw = layout.dequantize(qdata, params).float()

        left = w - (lw + qw)
        err = (torch.linalg.matrix_norm(left) / w_norm).item()
        del lw, left

        if not math.isfinite(err):
            break

        if best is not None and err >= best_err - 1e-6:
            break

        # Reuse the exact qdata/params the error estimate was computed against
        # instead of requantizing the returned residual in the caller.
        best_err, best = err, (qdata, params, l1, l2)

    return best


def build_output_path(out_dir, base_name, target_format):
    stem = PRECISION_RE.sub("", base_name).rstrip("-_.")
    return os.path.join(out_dir, f"{stem}-{target_format.strip()}.safetensors")


def refuse_overwriting_input(output_path, input_files):
    """Refuse a conversion whose output path is one of its own inputs.

    build_output_path() strips the precision suffix and re-appends the target
    format, so converting "flux1-dev-fp8.safetensors" to fp8 resolves to the
    very file being read: save_file() then truncates the source before writing
    the new bytes. There is no undo for that, so fail before touching it.
    """
    out = os.path.normcase(os.path.abspath(output_path))
    for f in input_files:
        try:
            same = os.path.normcase(os.path.abspath(f)) == out
        except OSError:
            continue
        if same:
            raise ValueError(
                f"Refusing to overwrite the input model: {output_path} is the file "
                "being converted. The output name keeps the target suffix, so "
                "converting an already-<format> file resolves to itself. Rename or "
                "move the source, or convert from the higher-precision original."
            )


_SHARD_NAME_RE = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")


def shard_index_keys(files):
    """Validates the resolved file set against model.safetensors.index.json and
    returns the key set it claims, or None when the input isn't an indexed HF
    shard folder.

    load_input() unions every .safetensors it is given, so without this an
    incomplete download (a missing shard) or a folder holding several variants
    of the same model (bf16 + fp8 + int8, or a monolithic model.safetensors next
    to the shards) converts silently into a broken or mixed file.
    """
    folder = os.path.dirname(files[0])
    # HF uses model.safetensors.index.json, but some repos prefix it differently
    # (diffusion_pytorch_model.safetensors.index.json, ...).
    index_candidates = sorted(glob.glob(os.path.join(folder, "*.safetensors.index.json")))
    index_path = index_candidates[0] if index_candidates else None
    if len(index_candidates) > 1:
        _cand_names = ", ".join(os.path.basename(p) for p in index_candidates)
        print(f"⚠️ {len(index_candidates)} *.safetensors.index.json beside these files "
              f"({_cand_names}); using '{os.path.basename(index_path)}'. Point the "
              "converter at one specific file if that is not the variant you meant.")

    if index_path is None:
        if len(files) > 1:
            odd = [os.path.basename(f) for f in files
                   if not _SHARD_NAME_RE.search(os.path.basename(f))]
            if odd:
                print(f"⚠️ No *.safetensors.index.json next to these files, and "
                      f"{len(odd)}/{len(files)} of them don't look like HF shards "
                      f"(e.g. '{odd[0]}'). Merging every .safetensors in the folder — "
                      "point the converter at one specific file if that's not intended.")
        return None

    try:
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map") or {}
    except Exception as e:
        raise ValueError(f"Could not read '{index_path}': {e}") from e
    if not weight_map:
        return None

    expected = set(weight_map.values())
    present = {os.path.basename(f) for f in files}
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        raise ValueError(
            f"Incomplete shard set: {len(missing)} file(s) listed in "
            f"model.safetensors.index.json are missing ({', '.join(missing[:4])}"
            f"{', ...' if len(missing) > 4 else ''}). Refusing to convert a partial model."
        )
    if extra:
        raise ValueError(
            f"{len(extra)} .safetensors file(s) in '{folder}' are not part of "
            f"model.safetensors.index.json ({', '.join(extra[:4])}"
            f"{', ...' if len(extra) > 4 else ''}). Point the converter at one specific "
            "file, or use a folder that contains only this model's shards."
        )
    return set(weight_map)


def load_input(files, check_shards=True):
    expected_keys = shard_index_keys(files) if check_shards else None

    sd = {}

    for i, fp in enumerate(files):
        if len(files) > 1:
            print(f"📦 Loading shard {i + 1}/{len(files)}: {os.path.basename(fp)}")

        try:
            part = comfy.utils.load_torch_file(fp, safe_load=True)  # [PTH-FIX] pickle-aware load_input
        except Exception as _e:
            if fp.lower().endswith((".pth", ".pt", ".ckpt")):
                print(f"⚠️ weights_only load failed for {os.path.basename(fp)} ({_e}); retrying with full unpickling.")
                part = comfy.utils.load_torch_file(fp, safe_load=False)
            else:
                raise
        # A plain state dict can be wrapped by a training/serialization dump
        # ("state_dict", "module", "model"). Unwrap it before anything looks at
        # v.dtype, otherwise detect_input_format() dies with AttributeError.
        if len(part) <= 3:
            for wrapper in ("state_dict", "module", "model"):
                inner = part.get(wrapper)
                if isinstance(inner, dict) and any(
                    isinstance(t, torch.Tensor) for t in inner.values()
                ):
                    print(f"🔓 Unwrapping nested '{wrapper}' mapping in {os.path.basename(fp)}")
                    part = inner
                    break
        for _nk in [_k for _k in part if not isinstance(part[_k], torch.Tensor)]:
            print(f"⚠️ Skipping non-tensor entry '{_nk}' ({type(part[_nk]).__name__}) in {os.path.basename(fp)}")
            del part[_nk]
        # A duplicate key is impossible within a valid shard set (the index
        # guarantees uniqueness), so it means the wrong file set was picked.
        # Only tolerate it when both copies are byte-identical.
        for k in list(part):
            if k in sd:
                if not torch.equal(sd[k], part[k]):
                    raise ValueError(
                        f"Key '{k}' from '{os.path.basename(fp)}' collides with a "
                        "different tensor already merged — these files are not shards "
                        "of one model (mixed quantizations or several models in one "
                        "folder?). Point the converter at a single file or a clean "
                        "shard set."
                    )
                print(f"⚠️ Duplicate key '{k}' in {os.path.basename(fp)} is identical — keeping one copy")
                del part[k]
        sd.update(part)
        # Free the shard as soon as its tensors are referenced by sd: a 9B bf16
        # set is ~18 GB and the quantized output needs another 9-12 GB.
        del part
        gc.collect()

    if expected_keys is not None:
        missing = sorted(expected_keys - set(sd))
        if missing:
            raise ValueError(
                f"The merged state dict is missing {len(missing)} tensor(s) listed in "
                f"model.safetensors.index.json (e.g. '{missing[0]}'). The shard files do "
                "not match the index — refusing to write a broken model."
            )
        unexpected = sorted(set(sd) - expected_keys)
        if unexpected:
            print(f"⚠️ {len(unexpected)} tensor(s) are present in the shards but not "
                  f"listed in the index (e.g. '{unexpected[0]}') — keeping them.")

    # [PTH-VAE-FIX] guard safetensors metadata read for pickle (.pth/.pt/.ckpt) inputs
    orig_meta = None
    if files[0].lower().endswith((".safetensors", ".sft")):
        try:
            with safetensors.safe_open(files[0], framework="pt") as f:
                orig_meta = f.metadata()
        except Exception as e:
            print(f"⚠️ Could not read safetensors metadata from {os.path.basename(files[0])}: {e}")
    else:
        print(f"🧪 Pickle source detected ({os.path.basename(files[0])}) -- skipping safetensors metadata read.")
    return sd, orig_meta


def assign_quantized_tensor(new_sd, key, tensor):
    if E8M0_DTYPE is not None and tensor.dtype == E8M0_DTYPE:
        new_sd[key] = tensor.view(torch.uint8).cpu()
    elif tensor.dtype in FP8_DTYPES:
        new_sd[key] = tensor.view(torch.uint8).cpu().view(tensor.dtype)
    else:
        new_sd[key] = tensor.cpu()


def _dedupe_save_tensors(new_sd):
    """Make a state dict safe for safetensors.save_file().

    save_file() refuses two tensors that share storage and any non-contiguous
    tensor. The passthrough branches keep the input object when its dtype already
    matches (``.to()`` is a no-op then), so a pickle checkpoint with tied weights,
    or a transposed source tensor, would otherwise abort at save time with a
    confusing "some tensors share memory" / "non-contiguous" error.
    """
    seen = set()
    for key, value in list(new_sd.items()):
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            continue
        try:
            ptr = value.untyped_storage().data_ptr()
        except Exception:
            continue
        # Two independent repairs: a tensor can share storage (clone it) *and* be
        # non-contiguous (value.t() is both), and clone() keeps the strides, so the
        # elif left exactly the tensors this helper exists for non-contiguous.
        if ptr in seen:
            new_sd[key] = value.clone()
            value = new_sd[key]
        if not value.is_contiguous():
            new_sd[key] = value.contiguous()
            value = new_sd[key]
        seen.add(value.untyped_storage().data_ptr())
    return new_sd


def store_quantized_weight(new_sd, original_weight_key, tensors):
    for suffix, tensor in tensors.items():
        if suffix == ".comfy_quant":
            continue

        if not suffix:
            out_key = original_weight_key
        elif suffix.startswith(".") or suffix.startswith("_"):
            out_key = original_weight_key + suffix
        else:
            out_key = f"{original_weight_key}.{suffix}"

        assign_quantized_tensor(new_sd, out_key, tensor)


def store_w4a8_quantized_weight(new_sd, original_weight_key, tensors):
    seen_suffixes = list(tensors.keys())
    mapped = {}

    for suffix, tensor in tensors.items():
        if suffix == ".comfy_quant":
            continue

        if not suffix:
            canonical = ""
        else:
            key_norm = suffix.lstrip("._").lower()
            if key_norm in ("s_rel", "rel", "group_scale", "gscale", "scale"):
                canonical = "_s_rel"
            elif key_norm in ("s_channel", "channel_scale", "cscale"):
                canonical = "_s_channel"
            elif key_norm in ("codebook", "cb"):
                canonical = "_codebook"
            else:
                canonical = None

        if canonical is None:
            print(f"⚠️ W4A8: unrecognized tensor suffix '{suffix}' for {original_weight_key}, storing as-is")
            canonical = suffix if suffix.startswith((".", "_")) else f".{suffix}"

        if canonical in mapped:
            raise RuntimeError(
                f"W4A8: tensor suffix collision for '{original_weight_key}' -- "
                f"'{suffix}' and an earlier suffix both map to '{canonical}' "
                f"(all suffixes: {seen_suffixes}). Refusing to drop one of them."
            )
        mapped[canonical] = tensor

    if "_s_rel" not in mapped:
        raise RuntimeError(
            f"W4A8 quantization for '{original_weight_key}' did not produce a per-group scale tensor. "
            f"comfy-kitchen's AsymW4A8Int8Layout.state_dict_tensors() returned suffixes: {seen_suffixes}. "
            f"comfy/ops.py's asym_w4a8_int8 loader requires a 'weight_s_rel' tensor to load this layer. "
            f"Update comfy-kitchen to a build that emits it, or map the correct suffix above."
        )

    for canonical, tensor in mapped.items():
        out_key = original_weight_key if not canonical else original_weight_key + canonical
        assign_quantized_tensor(new_sd, out_key, tensor)


def store_awq_w4a16_quantized_weight(new_sd, original_weight_key, tensors):
    seen_suffixes = list(tensors.keys())
    mapped = {}

    for suffix, tensor in tensors.items():
        if suffix == ".comfy_quant":
            continue

        if not suffix:
            canonical = ""
        else:
            key_norm = suffix.lstrip("._").lower()
            if key_norm in ("scale", "weight_scale", "s", "scales"):
                canonical = "_scale"
            elif key_norm in ("zero", "zeros", "weight_zero", "z"):
                canonical = "_zero"
            else:
                canonical = None

        if canonical is None:
            print(f"⚠️ AWQ W4A16: unrecognized tensor suffix '{suffix}' for {original_weight_key}, storing as-is")
            canonical = suffix if suffix.startswith((".", "_")) else f".{suffix}"

        if canonical in mapped:
            raise RuntimeError(
                f"AWQ W4A16: tensor suffix collision for '{original_weight_key}' -- "
                f"'{suffix}' and an earlier suffix both map to '{canonical}' "
                f"(all suffixes: {seen_suffixes}). Refusing to drop one of them."
            )
        mapped[canonical] = tensor

    if "_scale" not in mapped or "_zero" not in mapped:
        raise RuntimeError(
            f"AWQ W4A16 quantization for '{original_weight_key}' did not produce both scale and zero-point "
            f"tensors. comfy-kitchen's TensorCoreAWQW4A16Layout.state_dict_tensors() returned suffixes: "
            f"{seen_suffixes}. ComfyUI's awq_w4a16 loader requires 'weight_scale' and 'weight_zero' tensors. "
            f"Update comfy-kitchen to a build that emits them, or map the correct suffixes above."
        )

    for canonical, tensor in mapped.items():
        out_key = original_weight_key if not canonical else original_weight_key + canonical
        assign_quantized_tensor(new_sd, out_key, tensor)


def quantize_w4a8_convrot(weight_f32: torch.Tensor, convrot_groupsize=None):
    if not W4A8_AVAILABLE:
        raise RuntimeError(
            "W4A8 ConvRot requires comfy-kitchen AsymW4A8Int8Layout. "
            "Update comfy-kitchen to a build that contains it."
        )

    # 256 -> 64 -> raise, the same fallback the int8 convrot paths use. A 1088-wide
    # layer has no 256 group but does have 17 groups of 64, and the layout rejects
    # convrot_groupsize=256 for it ("K=1088 must be divisible by ..."), which used to
    # send every such layer to bf16 even though W4A8 can hold it at GS=64.
    if convrot_groupsize is None:
        convrot_groupsize = _required_convrot_gs(weight_f32.shape[-1])

    try:
        sig = inspect.signature(W4A8_LAYOUT.quantize)
        kwargs = {}

        if "group_size" in sig.parameters:
            kwargs["group_size"] = W4A8_GROUP_SIZE
        elif "quant_group_size" in sig.parameters:
            kwargs["quant_group_size"] = W4A8_GROUP_SIZE

        if "convrot_groupsize" in sig.parameters:
            kwargs["convrot_groupsize"] = convrot_groupsize

        if "convrot" in sig.parameters:
            kwargs["convrot"] = True

        if "codebook" in sig.parameters:
            kwargs["codebook"] = W4A8_CODEBOOK

        if "symmetric" in sig.parameters:
            kwargs["symmetric"] = W4A8_SYMMETRIC

        return W4A8_LAYOUT.quantize(weight_f32, **kwargs)

    except TypeError as exc:
        # Only a signature mismatch should reach the retry: a TypeError raised
        # inside quantize used to be rewritten as "unexpected keyword argument".
        if "unexpected keyword argument" not in str(exc):
            raise
        return W4A8_LAYOUT.quantize(
            weight_f32,
            group_size=W4A8_GROUP_SIZE,
            convrot_groupsize=convrot_groupsize,
            symmetric=W4A8_SYMMETRIC,
            codebook=W4A8_CODEBOOK,
        )


_WXA8_BITS_SUPPORT_CACHE = {}


def _probe_wxa8_bits(bits: int, codebook: bool, device="cpu") -> bool:
    """True when the installed comfy-kitchen can actually quantize at ``bits``.

    The ``bits`` kwarg has existed since W6A8 landed, so checking the signature
    is not enough: a build without the 3/5-bit work (comfy-kitchen#303) accepts
    the parameter and then dies deep in the backend with a bare "bits must be
    4 or 6". One tiny quantize per (bits, codebook) pair, cached, gives a single
    actionable error up front instead of one traceback per layer.
    """
    cache_key = (bits, codebook, str(device))
    if cache_key in _WXA8_BITS_SUPPORT_CACHE:
        return _WXA8_BITS_SUPPORT_CACHE[cache_key]

    supported = False

    if W4A8_AVAILABLE and "bits" in inspect.signature(W4A8_LAYOUT.quantize).parameters:
        try:
            probe = torch.randn(16, 256, dtype=torch.float32, device=device)  # randn: all-zero input takes a degenerate amax=0 path
            W4A8_LAYOUT.quantize(
                probe,
                bits=bits,
                codebook=codebook,
                group_size=W4A8_GROUP_SIZE,
                convrot_groupsize=W4A8_CONVROT_GROUPSIZE,
                symmetric=W4A8_SYMMETRIC,
            )
            supported = True
        except Exception:
            supported = False

    _WXA8_BITS_SUPPORT_CACHE[cache_key] = supported
    return supported


def _require_wxa8_bits(bits: int, codebook: bool, label: str, pr_hint: str, device="cpu"):
    if not W4A8_AVAILABLE:
        raise RuntimeError(
            f"{label} requires comfy-kitchen AsymW4A8Int8Layout (the class W4A8 uses). "
            "Update comfy-kitchen to a build that contains it."
        )

    if not _probe_wxa8_bits(bits, codebook, device):
        raise RuntimeError(
            f"{label} requires a comfy-kitchen build with {bits}-bit AsymW4A8Int8Layout "
            f"support ({pr_hint}). The installed build only accepts bits=4 and bits=6 -- "
            f"install a build that contains that work before converting to {label}."
        )


def _quantize_asym_wxa8_convrot(
    weight_f32: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    convrot_groupsize: int,
    codebook: bool,
    label: str,
    pr_hint: str,
):
    """Shared quantize call for the W3A8 / W5A8 / W6A8 bit widths.

    All three are the same AsymW4A8Int8Layout class; only ``bits`` (and the
    matching codebook choice) differ. The kwargs are built from the live
    signature so an older build's missing/renamed parameter still fails through
    the TypeError fallback rather than a hard crash at import time.
    """
    _require_wxa8_bits(bits, codebook, label, pr_hint, getattr(weight_f32, "device", "cpu"))

    sig = inspect.signature(W4A8_LAYOUT.quantize)
    kwargs = {"bits": bits, "codebook": codebook}

    if "group_size" in sig.parameters:
        kwargs["group_size"] = group_size
    elif "quant_group_size" in sig.parameters:
        kwargs["quant_group_size"] = group_size

    if "convrot_groupsize" in sig.parameters:
        kwargs["convrot_groupsize"] = convrot_groupsize

    if "convrot" in sig.parameters:
        kwargs["convrot"] = True

    if "symmetric" in sig.parameters:
        kwargs["symmetric"] = W4A8_SYMMETRIC

    try:
        return W4A8_LAYOUT.quantize(weight_f32, **kwargs)

    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        return W4A8_LAYOUT.quantize(
            weight_f32,
            bits=bits,
            codebook=codebook,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            symmetric=W4A8_SYMMETRIC,
        )


def quantize_w6a8_convrot(weight_f32: torch.Tensor, convrot_groupsize=None):
    """
    W6A8: same comfy-kitchen AsymW4A8Int8Layout class as W4A8, with bits=6
    instead of the 4-bit default. Landed in comfy-kitchen#191 (merged
    commit e33c9bd) with CUDA/HIP/eager/Triton backend coverage. codebook is
    set False here for W6A8's uniform (non-codebook) 6-bit path, per that
    PR's design. Requires an installed comfy-kitchen build new enough to
    contain that commit; the "bits" kwarg check below is the runtime
    capability probe for that, raising a clear RuntimeError otherwise
    instead of silently falling back to 4-bit or misquantizing.
    """
    if convrot_groupsize is None:
        convrot_groupsize = _required_convrot_gs(weight_f32.shape[-1])
    return _quantize_asym_wxa8_convrot(
        weight_f32,
        bits=W6A8_BITS,
        group_size=W6A8_GROUP_SIZE,
        convrot_groupsize=convrot_groupsize,
        codebook=False,
        label="W6A8",
        pr_hint="comfy-kitchen#191, merged commit e33c9bd",
    )


def quantize_w3a8_convrot(weight_f32: torch.Tensor, convrot_groupsize=None):
    """
    W3A8: AsymW4A8Int8Layout at bits=3, from comfy-kitchen#303.

    Storage is 3K/8 bytes per output row: a 2-bit plane of the low two bits
    (K/4 bytes) followed by a 1-bit plane of the top bit (K/8 bytes). The code
    is decoded through an 8-entry codebook, so the layout emits its own
    ``_codebook`` tensor (the PR's frozen Lloyd-Max LUT8) next to the group
    scales. At ~1.3x lower weight error than 4-bit's 4K/8 rows, at 75% of the
    bytes -- and roughly 3x the error of 5-bit, which is the trade this format
    exists to make. Requires a comfy-kitchen build containing that PR; the
    probe raises instead of writing a file nothing can load.
    """
    if convrot_groupsize is None:
        convrot_groupsize = _required_convrot_gs(weight_f32.shape[-1])
    return _quantize_asym_wxa8_convrot(
        weight_f32,
        bits=W3A8_BITS,
        group_size=W3A8_GROUP_SIZE,
        convrot_groupsize=convrot_groupsize,
        codebook=W3A8_CODEBOOK,
        label="W3A8",
        pr_hint="Comfy-Org/comfy-kitchen#303, 'Add w3 and w5 quantization formats'",
    )


def quantize_w5a8_convrot(weight_f32: torch.Tensor, convrot_groupsize=None):
    """
    W5A8: AsymW4A8Int8Layout at bits=5, from comfy-kitchen#303.

    Storage is 5K/8 bytes per output row: the usual nibble plane (K/2 bytes)
    plus a 1-bit plane of the top bit (K/8 bytes). 5-bit is uniform -15..15 with
    no codebook, like 6-bit but half a byte per row narrower -- worth picking
    over 6-bit when the extra 2.5% relative error is acceptable, and over 4-bit
    when the ~2x better error is worth the +25% bytes.
    """
    if convrot_groupsize is None:
        convrot_groupsize = _required_convrot_gs(weight_f32.shape[-1])
    return _quantize_asym_wxa8_convrot(
        weight_f32,
        bits=W5A8_BITS,
        group_size=W5A8_GROUP_SIZE,
        convrot_groupsize=convrot_groupsize,
        codebook=W5A8_CODEBOOK,
        label="W5A8",
        pr_hint="Comfy-Org/comfy-kitchen#303, 'Add w3 and w5 quantization formats'",
    )


def quantize_awq_w4a16(weight_f32: torch.Tensor, group_size: int = AWQ_W4A16_GROUP_SIZE):
    if not AWQ_W4A16_AVAILABLE:
        raise RuntimeError(
            "AWQ W4A16 requires comfy-kitchen TensorCoreAWQW4A16Layout. "
            "Update comfy-kitchen to a build that contains it."
        )

    try:
        sig = inspect.signature(AWQ_W4A16_LAYOUT.quantize)
        kwargs = {}

        if "group_size" in sig.parameters:
            kwargs["group_size"] = group_size
        elif "quant_group_size" in sig.parameters:
            kwargs["quant_group_size"] = group_size

        return AWQ_W4A16_LAYOUT.quantize(weight_f32, **kwargs)

    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        return AWQ_W4A16_LAYOUT.quantize(weight_f32, group_size=group_size)


def dequantize_input(sd, metadata):
    quant_layers = {}

    if metadata and "_quantization_metadata" in metadata:
        quant_layers = json.loads(metadata["_quantization_metadata"]).get("layers", {})

    for k in [k for k in sd if k.endswith(".comfy_quant")]:
        conf = sd.pop(k)
        layer = k[:-len(".comfy_quant")]

        if layer not in quant_layers:
            try:
                quant_layers[layer] = json.loads(bytes(conf.cpu().to(torch.uint8).tolist()))
            except Exception:
                print(f"⚠️ Could not parse embedded quant config for '{layer}', ignoring.")

    for layer, info in quant_layers.items():
        fmt = info.get("format")

        if fmt == "convrot_w4a4" and info.get("svdquant"):
            raise ValueError(
                f"Input model contains SVDQuant W4A4 layer '{layer}'. "
                "This converter cannot yet dequantize SVDQuant sources "
                "(needs TensorCoreConvRotW4A4Layout.dequantize + the svdq_l1/"
                "svdq_l2 branches). Use a higher-precision source model."
            )

        if fmt in ("nvfp4", "mxfp8", "convrot_w4a4", "w4a4", "asym_w4a8_int8", "w3a8_int8",
                   "w5a8_int8", "w6a8_int8", "awq_w4a16"):
            raise ValueError(
                f"Input model contains {fmt} layers ('{layer}'), "
                "which cannot be dequantized losslessly. Use a higher precision source model."
            )

        if info.get("convrot") and fmt not in ("convrot_w4a4", "w4a4", "asym_w4a8_int8",
                                               "w3a8_int8", "w5a8_int8", "w6a8_int8"):
            raise ValueError(
                f"Input model contains ConvRot-rotated INT8 layers ('{layer}'). "
                "Use a higher precision source model."
            )

    if "scaled_fp8" in sd:
        sd.pop("scaled_fp8")

        for k in [k for k in sd if k.endswith(".scale_weight")]:
            scale = sd.pop(k)
            wk = k[:-len(".scale_weight")] + ".weight"
            if wk in sd:
                sd[wk] = (sd[wk].to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)

        for k in [k for k in sd if k.endswith(".scale_input")]:
            sd.pop(k)

    for k in list(sd.keys()):
        if k not in sd or not k.endswith(".weight"):
            continue

        v = sd[k]

        if v.dtype in FP8_DTYPES or v.dtype == torch.int8:
            scale = sd.pop(k + "_scale", None)
            if scale is not None:
                sd[k] = (v.to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)
            elif v.dtype == torch.int8:
                raise ValueError(f"int8 weight '{k}' has no '{k}_scale' tensor, cannot dequantize.")

    for k, v in sd.items():
        if v.dtype in FP8_DTYPES:
            sd[k] = v.to(torch.bfloat16)

    # Stray scales: a bf16 (or already-dequantized) weight can still carry the
    # companion tensors of a format we did not need to dequantize. They are 2-D
    # (out, 1) / 1-D and would otherwise be picked up by the main loop as if they
    # were weights (bug: 'foo.weight_scale' contains '.weight').
    stray_suffixes = (
        ".weight_scale", ".weight_scale_2", ".scale_weight", ".scale_input",
        ".pre_quant_scale", ".input_scale", ".svdq_l1", ".svdq_l2",
        "_scale", ".weight_zero", ".weight_codebook", ".weight_s_rel",
        ".weight_s_channel",
    )
    dropped = []
    for k in list(sd.keys()):
        if any(k.endswith(sfx) for sfx in stray_suffixes):
            sd.pop(k)
            dropped.append(k)
    if dropped:
        print(f"🧹 Dropped {len(dropped)} leftover scale/quant companion tensor(s) "
              f"(e.g. '{dropped[0]}') so they are not quantized as weights.")

    return sd


def find_llama_quantize_binary(explicit_path=None):
    candidates = []

    if explicit_path:
        candidates.append(explicit_path)

    env_path = os.environ.get("LLAMA_QUANTIZE_BIN")
    if env_path:
        candidates.append(env_path)

    for name in ("llama-quantize", "llama-quantize.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate the 'llama-quantize' binary. GGUF K-quant target formats "
        f"({', '.join(sorted(GGUF_KQUANT_MAP))}) require llama.cpp's compiled "
        "llama-quantize tool -- gguf-py's own Python quantizer only implements "
        "F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0; K-quant types are dequantize-only there. "
        "Build llama.cpp (https://github.com/ggml-org/llama.cpp) or download a release "
        "binary, then either put it on PATH, set the LLAMA_QUANTIZE_BIN environment "
        "variable, or fill in the node's 'llama_quantize_bin' field."
    )


def _gguf_default_qtype(torch_dtype):
    # "Default"/protected tensors keep their source precision: F32 stays F32
    # (F16 would throw away 13 mantissa bits), bf16 stays BF16, fp16 stays F16.
    if torch_dtype == torch.bfloat16:
        return gguf.GGMLQuantizationType.BF16
    if torch_dtype == torch.float32:
        return gguf.GGMLQuantizationType.F32
    return gguf.GGMLQuantizationType.F16


def build_gguf_output_path(out_dir, base_name, target_format):
    stem = PRECISION_RE.sub("", base_name).rstrip("-_.")
    suffix = target_format[len("gguf_"):].upper()
    return os.path.join(out_dir, f"{stem}-{suffix}.gguf")


def write_gguf_tensors(writer, sd, blacklist, keep_fp32, keep_fp16, gguf_quant_type, verbose=True):
    counts = Counter()

    for key, tensor in sd.items():
        if tensor.dim() == 0:
            counts["skipped_scalar"] += 1
            continue

        if key.endswith(".comfy_quant") or (key.endswith("_scale") and tensor.dim() == 0):
            counts["skipped_scale_meta"] += 1
            continue

        old_dtype = tensor.dtype

        if tensor.dtype == torch.bfloat16:
            data = tensor.to(torch.float32).numpy()
        elif tensor.dtype in FP8_DTYPES:
            data = tensor.to(torch.float32).numpy()
        else:
            data = tensor.numpy()

        n_dims = data.ndim

        if n_dims > GGUF_MAX_TENSOR_DIMS:
            raise ValueError(
                f"Tensor '{key}' has {n_dims} dims (shape {tensor.shape}); GGUF supports "
                f"at most {GGUF_MAX_TENSOR_DIMS}. This node does not reshape/flatten "
                "oversized tensors for GGUF export."
            )

        if len(key) > GGUF_MAX_TENSOR_NAME_LENGTH:
            raise ValueError(
                f"Tensor name '{key}' is {len(key)} chars; GGUF limits names to "
                f"{GGUF_MAX_TENSOR_NAME_LENGTH}."
            )

        n_params = data.size
        data_qtype = _gguf_default_qtype(old_dtype)

        if n_dims == 1 or n_params <= GGUF_QUANTIZATION_THRESHOLD:
            data_qtype = gguf.GGMLQuantizationType.F32
            counts["f32_protected"] += 1
        elif keep_fp32 and any(name in key for name in keep_fp32):
            data_qtype = gguf.GGMLQuantizationType.F32
            counts["f32_protected"] += 1
        elif keep_fp16 and any(name in key for name in keep_fp16):
            data_qtype = gguf.GGMLQuantizationType.F16
            counts["f16_protected"] += 1
        elif blacklist and any(name in key for name in blacklist):
            counts["kept_default"] += 1
        elif n_dims == 4 and "conv" in key.lower():
            data_qtype = gguf.GGMLQuantizationType.F16
            counts["f16_conv"] += 1
        elif gguf_quant_type is not None and n_dims >= 2:
            data_qtype = gguf_quant_type
            counts[gguf_quant_type.name] += 1
        else:
            counts["kept_default"] += 1

        try:
            out_data = gguf.quants.quantize(data, data_qtype)
        except (AttributeError, gguf.QuantError) as e:
            if verbose:
                print(f"⚠️ GGUF: '{key}' falling back to F16 ({e})")
            data_qtype = gguf.GGMLQuantizationType.F16
            out_data = gguf.quants.quantize(data, data_qtype)
            counts["f16_fallback"] += 1

        writer.add_tensor(key, out_data, raw_dtype=data_qtype)

    return counts


class StarUltimateModelConverter:
    @classmethod
    def INPUT_TYPES(s):
        configs = load_model_configs()

        tenc_list = []
        if "text_encoders" in folder_paths.folder_names_and_paths:
            tenc_list.extend(folder_paths.get_filename_list("text_encoders") or [])
        if "clip" in folder_paths.folder_names_and_paths:
            tenc_list.extend(folder_paths.get_filename_list("clip") or [])
        tenc_list = sorted(list(set(tenc_list)))
        tenc_list.insert(0, "None")

        diff_list = folder_paths.get_filename_list("diffusion_models") or []
        diff_list = sorted(diff_list)
        diff_list.insert(0, "None")

        ckpt_list = folder_paths.get_filename_list("checkpoints") or []
        ckpt_list = sorted(ckpt_list)
        ckpt_list.insert(0, "None")

        vae_list = folder_paths.get_filename_list("vae") or []
        vae_list = sorted(vae_list)
        vae_list.insert(0, "None")

        return {
            "required": {
                "mode": (
                    ["Diffusion Model", "Checkpoint", "AIO", "Text-Encoder", "VAE", "Custom Path"],
                    {
                        "default": "Diffusion Model",
                        "tooltip": "Select the source type. 'AIO' processes UNet + CLIP together and ignores VAE. 'VAE' targets the models/vae/ folder.",
                    },
                ),
                "diffusion_model": (diff_list, {"tooltip": "Used if Mode is 'Diffusion Model'."}),
                "checkpoint": (ckpt_list, {"tooltip": "Used if Mode is 'Checkpoint' or 'AIO'."}),
                "text_encoder": (tenc_list, {"tooltip": "Used if Mode is 'Text-Encoder'."}),
                "vae": (vae_list, {"tooltip": "Used if Mode is 'VAE'."}),
                "model_type": (
                    list(configs["models"].keys()),
                    {"tooltip": "Choose the model architecture profile."},
                ),
                "target_format": (TARGET_FORMATS, {"default": "nvfp4"}),
                "device": (["cuda", "cpu"], {"default": "cpu"}),
            },
            "optional": {
                "custom_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "Enter path to .safetensors file or folder",
                        "tooltip": "Used only if Mode is set to 'Custom Path'.",
                    },
                ),
                "svdquant_rank": (
                    "INT",
                    {
                        "default": 64,
                        "min": 8,
                        "max": 512,
                        "step": 8,
                        "tooltip": "[svdquant_w4a4 only] Rank of the low-rank bf16 branch. Higher = better fidelity, larger file.",
                    },
                ),
                "svdquant_refine_iters": (
                    "INT",
                    {
                        "default": 10,
                        "min": 0,
                        "max": 200,
                        "tooltip": "[svdquant_w4a4 only] Refine the low-rank branch against the quantization error.",
                    },
                ),
                "gguf_arch": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "e.g. flux, sd3, wan, qwen_image, sdxl, ltxv, krea2, ideogram",
                        "tooltip": (
                            "[gguf_* targets only] Architecture string written into the GGUF header. "
                            "ComfyUI-GGUF's loader hard-rejects values outside its whitelist."
                        ),
                    },
                ),
                "llama_quantize_bin": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "placeholder": "path to llama-quantize (K-quant targets only)",
                        "tooltip": (
                            "[gguf_q*_k_* / gguf_q6_k targets only] Path to llama.cpp's compiled "
                            "llama-quantize binary. Leave blank to use LLAMA_QUANTIZE_BIN or PATH."
                        ),
                    },
                ),
                "keep_intermediate_gguf": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "[K-quant targets only] Keep the intermediate F16/BF16 GGUF written "
                            "before llama-quantize runs."
                        ),
                    },
                ),
                "learned_rounding": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "[fp8 and int8_convrot targets, phase 1] Refine each weight's "
                            "quantized rounding via gradient descent instead of one-shot "
                            "round-to-nearest, minimizing reconstruction error in the weight's "
                            "own top-k SVD subspace. Also applies to any layer opted into "
                            "int8_convrot via a model_type profile's int8_convrot_layers "
                            "override, regardless of the selected target_format. "
                            "Calibration-free (no activation data needed), but MUCH slower -- "
                            "runs learned_rounding_iters gradient steps per eligible weight "
                            "matrix instead of a single round() call. Output format is "
                            "unchanged, fully compatible with the normal loader. "
                            "Reality check, measured on Qwen3.5-9B TE: per-element nearest "
                            "rounding is already optimal for the global weight error, so this "
                            "can only trade global error for error in the chosen subspace "
                            "(~1-4% there), and it changes nothing at all unless the deltas "
                            "grow past 0.5 of a step -- i.e. unless learned_rounding_lr is "
                            "roughly 0.5 or higher. At the default 0.01 the output is "
                            "identical to plain rounding (measured: 0 of 131072 weights "
                            "changed, and lr 0.1 changes none either); leave this off unless "
                            "you are deliberately testing it."
                        ),
                    },
                ),
                "learned_rounding_iters": (
                    "INT",
                    {
                        "default": LEARNED_ROUNDING_DEFAULT_ITERS,
                        "min": 10,
                        "max": 5000,
                        "tooltip": (
                            "[learned_rounding only] Gradient-descent steps per weight "
                            "matrix. Only matters once the refined value crosses the 0.5 "
                            "grid boundary; at the default learning rate extra iterations "
                            "usually reproduce plain rounding exactly."
                        ),
                    },
                ),
                "learned_rounding_lr": (
                    "FLOAT",
                    {
                        "default": LEARNED_ROUNDING_DEFAULT_LR,
                        "min": 0.0001,
                        "max": 1.0,
                        "step": 0.0001,
                        "tooltip": (
                            "[learned_rounding only] AdamW learning rate for the "
                            "rounding-refinement delta. Must be large enough for the "
                            "accumulated delta to pass 0.5 of a quantization step, "
                            "otherwise no weight ever changes grid value."
                        ),
                    },
                ),
                "learned_rounding_topk_ratio": (
                    "FLOAT",
                    {
                        "default": LEARNED_ROUNDING_DEFAULT_TOPK_RATIO,
                        "min": 0.01,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "[learned_rounding only] Fraction of singular vectors used to weight the reconstruction loss. Higher = considers more of the weight's structure, slower.",
                    },
                ),
                "strict": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Abort instead of writing a file when any layer falls back to "
                            "full precision. Off by default: on ROCm, NVFP4/W4A4 have no "
                            "HIP kernels, and the per-layer fallback is the normal outcome."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "convert"
    CATEGORY = "⭐StarNodes/Model Tools"
    OUTPUT_NODE = True

    def convert(
        self,
        mode,
        diffusion_model,
        checkpoint,
        text_encoder,
        model_type,
        target_format,
        device,
        custom_path="",
        vae="None",
        svdquant_rank=64,
        svdquant_refine_iters=10,
        gguf_arch="",
        llama_quantize_bin="",
        keep_intermediate_gguf=False,
        learned_rounding=False,
        learned_rounding_iters=LEARNED_ROUNDING_DEFAULT_ITERS,
        learned_rounding_lr=LEARNED_ROUNDING_DEFAULT_LR,
        learned_rounding_topk_ratio=LEARNED_ROUNDING_DEFAULT_TOPK_RATIO,
        strict=False,
    ):
        target_format = target_format.strip()

        configs = load_model_configs()

        (
            blacklist,
            fp8_layers,
            preserve_extended,
            force_int8_layers,
            awq_prescale_layers,
            pruned_extra_blacklist,
            int8_convrot_layers,
            int4_convrot_layers,
            keep_fp32,
            keep_fp16,
            w4a8_blacklist,
            w4a8_keep_fp32,
            w4a8_keep_fp16,
            awq_w4a16_layers,
        ) = get_profile(configs, model_type)

        (
            te_blacklist,
            te_fp8_layers,
            _,
            te_force_int8_layers,
            te_awq_prescale_layers,
            te_pruned_extra_blacklist,
            te_int8_convrot_layers,
            te_int4_convrot_layers,
            te_keep_fp32,
            te_keep_fp16,
            te_w4a8_blacklist,
            te_w4a8_keep_fp32,
            te_w4a8_keep_fp16,
            te_awq_w4a16_layers,
        ) = get_profile(configs, "Text-Encoder")

        is_pruned_format = target_format.endswith("_pruned")
        is_w4a8 = target_format in ("w4a8_convrot", "w4a8_convrot_pruned")
        is_w6a8 = target_format in ("w6a8_convrot", "w6a8_convrot_pruned")
        is_w3a8 = target_format in ("w3a8_convrot", "w3a8_convrot_pruned")
        is_w5a8 = target_format in ("w5a8_convrot", "w5a8_convrot_pruned")
        is_awq_w4a16 = target_format == "awq_w4a16"
        is_w4a4 = target_format == "w4a4"
        is_w8a16 = target_format in W8A16_TARGET_FORMATS
        is_gguf = target_format in GGUF_TARGET_FORMATS
        is_gguf_kquant = target_format in GGUF_KQUANT_MAP

        if target_format not in ("fp16", "fp32"):
            if is_gguf:
                if not GGUF_AVAILABLE:
                    raise ValueError(
                        "GGUF target formats require the 'gguf' Python package. "
                        "Install it in ComfyUI's environment with: pip install gguf"
                    )

                if mode == "AIO":
                    raise ValueError(
                        "GGUF target formats do not support AIO mode. ComfyUI-GGUF loads the "
                        "UNet and CLIP as separate .gguf files -- convert the diffusion model "
                        "and text encoder separately."
                    )

                if mode == "Text-Encoder":
                    raise ValueError(
                        "GGUF export for Text-Encoder mode is not supported by this node. "
                        "Use one of the safetensors target formats for text encoders instead."
                    )

                if is_gguf_kquant:
                    find_llama_quantize_binary(llama_quantize_bin or None)
                    print(
                        "⚠️ K-quant GGUF targets are not reliably supported by ComfyUI-GGUF's "
                        "diffusion-model loader. Verify before relying on this output."
                    )

            elif is_w4a8:
                if not W4A8_AVAILABLE:
                    raise ValueError(
                        "W4A8 ConvRot requires comfy-kitchen with AsymW4A8Int8Layout. "
                        "Update comfy-kitchen or use a build that includes the W4A8 layout."
                    )

            elif is_w6a8:
                if not W4A8_AVAILABLE:
                    raise ValueError(
                        "W6A8 requires comfy-kitchen with AsymW4A8Int8Layout (same class "
                        "W4A8 uses). Update comfy-kitchen or use a build that includes it."
                    )
                if "bits" not in inspect.signature(W4A8_LAYOUT.quantize).parameters:
                    raise ValueError(
                        "W6A8 requires a comfy-kitchen build whose AsymW4A8Int8Layout."
                        "quantize() accepts a 'bits' parameter. W6A8 landed in "
                        "comfy-kitchen#191 (merged commit e33c9bd) -- update comfy-kitchen "
                        "to a build that includes it."
                    )

            elif is_w3a8 or is_w5a8:
                _wxa8_bits = W3A8_BITS if is_w3a8 else W5A8_BITS
                _wxa8_codebook = W3A8_CODEBOOK if is_w3a8 else W5A8_CODEBOOK
                _wxa8_label = "W3A8" if is_w3a8 else "W5A8"

                if not W4A8_AVAILABLE:
                    raise ValueError(
                        f"{_wxa8_label} requires comfy-kitchen with AsymW4A8Int8Layout "
                        "(same class W4A8 uses). Update comfy-kitchen or use a build that "
                        "includes it."
                    )

                if not _probe_wxa8_bits(_wxa8_bits, _wxa8_codebook, device):
                    raise ValueError(
                        f"{_wxa8_label} requires a comfy-kitchen build with {_wxa8_bits}-bit "
                        "AsymW4A8Int8Layout support (Comfy-Org/comfy-kitchen#303). The installed "
                        "build only accepts bits=4 and bits=6. Install a comfy-kitchen build "
                        f"that contains that PR before converting to {target_format}."
                    )

            elif is_awq_w4a16:
                if not AWQ_W4A16_AVAILABLE:
                    raise ValueError(
                        "AWQ W4A16 requires comfy-kitchen with TensorCoreAWQW4A16Layout. "
                        "Update comfy-kitchen to a build that includes the AWQ W4A16 layout."
                    )

            elif is_w4a4:
                if not KITCHEN_AVAILABLE or TensorCoreConvRotW4A4Layout is None:
                    raise ValueError(
                        "w4a4 requires comfy-kitchen TensorCoreConvRotW4A4Layout. "
                        "Update comfy-kitchen to a build that contains it."
                    )

            elif target_format == "svdquant_w4a4":
                if not KITCHEN_AVAILABLE or TensorCoreConvRotW4A4Layout is None:
                    raise ValueError(
                        "svdquant_w4a4 requires comfy-kitchen TensorCoreConvRotW4A4Layout. "
                        "Update comfy-kitchen to a build that contains it."
                    )

            elif is_w8a16:
                # Same INT8 storage as int8 / int8_convrot; only the loader flag
                # differs. Requires the tensor-wise INT8 layout (and, for the
                # _convrot variants, its ConvRot rotation path).
                if not KITCHEN_AVAILABLE or TensorWiseINT8Layout is None:
                    raise ValueError(
                        "The w8a16 targets store INT8 weights through comfy-kitchen's "
                        "TensorWiseINT8Layout. Update comfy-kitchen to a build that "
                        "contains it."
                    )

            elif not KITCHEN_AVAILABLE:
                raise ValueError("comfy-kitchen is required for this target format.")

        start_time = time.time()
        print(f"🚀 [Star Ultimate Model Converter] Mode: {mode} | Profile: {model_type} | Target: {target_format}")

        if target_format == "svdquant_w4a4":
            print(f"🧬 SVDQuant rank: {svdquant_rank}  refine_iters: {svdquant_refine_iters}")

        if mode in ("Checkpoint", "AIO"):
            if not checkpoint or checkpoint == "None":
                raise ValueError(f"Mode is '{mode}' but no checkpoint is selected. Please choose a model from the dropdown.")

            ckpt_path = folder_paths.get_full_path("checkpoints", checkpoint)
            if not ckpt_path:
                raise ValueError(
                    f"Checkpoint not found: '{checkpoint}'. It is no longer in the "
                    "'checkpoints' folder -- pick another file from the dropdown."
                )
            base_name = os.path.splitext(os.path.basename(ckpt_path))[0]

            # Same hardened loader the other modes use: safetensors metadata,
            # .pt/.pth/.ckpt pickle fallback, non-tensor filtering, nested unwrap.
            full_sd, orig_meta = load_input([ckpt_path], check_shards=False)

            if mode == "Checkpoint":
                print(f"✂️ Extracting diffusion model from AIO checkpoint: {checkpoint}")

                sd = {
                    k[len(AIO_MODEL_PREFIX):]: v
                    for k, v in full_sd.items()
                    if k.startswith(AIO_MODEL_PREFIX)
                }

                if not sd:
                    raise ValueError(
                        f"No '{AIO_MODEL_PREFIX}' keys in {checkpoint} — that is not an "
                        "all-in-one checkpoint. Use 'Diffusion Model' mode for a plain "
                        "diffusion model file, or 'AIO' to convert the whole checkpoint."
                    )

                input_bytes = sum(v.numel() * v.element_size() for v in sd.values())
                output_path = (
                    build_gguf_output_path(diffusion_models_dir(), base_name, target_format)
                    if is_gguf else
                    build_output_path(diffusion_models_dir(), base_name, target_format)
                )

                files = [ckpt_path]
                del full_sd

            else:
                print(f"🔄 AIO Mode: Processing entire checkpoint intact: {checkpoint}")

                sd = full_sd
                input_bytes = os.path.getsize(ckpt_path)

                checkpoints_dir = folder_paths.get_folder_paths("checkpoints")[0]
                output_path = build_output_path(checkpoints_dir, f"{base_name}_AIO", target_format)

                files = [ckpt_path]

        else:
            files, out_dir, base_name = resolve_input(
                mode,
                diffusion_model,
                checkpoint,
                text_encoder,
                custom_path,
                vae,
            )

            output_path = (
                build_gguf_output_path(out_dir, base_name, target_format)
                if is_gguf else
                build_output_path(out_dir, base_name, target_format)
            )

            input_bytes = sum(os.path.getsize(f) for f in files)
            sd, orig_meta = load_input(files)

        refuse_overwriting_input(output_path, files)

        temp_diffusers_meta = {}

        if orig_meta:
            if "format" in orig_meta:
                temp_diffusers_meta["format"] = orig_meta["format"]

            if "modelspec.architecture" in orig_meta:
                temp_diffusers_meta["modelspec.architecture"] = orig_meta["modelspec.architecture"]

            if preserve_extended:
                for key in EXTENDED_METADATA_KEYS:
                    if key in orig_meta:
                        temp_diffusers_meta[key] = orig_meta[key]

        input_format = detect_input_format(sd, orig_meta)
        sd = dequantize_input(sd, orig_meta)

        # Profile variants: one dropdown entry can apply a different policy to a
        # family of checkpoints by matching markers in the tensor names (see the
        # "variants" key in models.json). Resolved here because the state dict is
        # the first point where the tensor names are known. When nothing matches
        # the profile is left untouched, so existing conversions are unchanged.
        tensor_keys = tuple(sd.keys())
        _applied_variants = []
        for _profile_name in sorted({model_type, "Text-Encoder"}):
            _note = profile_variant_note(configs, _profile_name, tensor_keys)
            if _note:
                _applied_variants.append((_profile_name, _note))
        if _applied_variants:
            for _profile_name, _note in _applied_variants:
                print(f"🧬 Profile '{_profile_name}' + variant: {_note}")
            (
                blacklist,
                fp8_layers,
                preserve_extended,
                force_int8_layers,
                awq_prescale_layers,
                pruned_extra_blacklist,
                int8_convrot_layers,
                int4_convrot_layers,
                keep_fp32,
                keep_fp16,
                w4a8_blacklist,
                w4a8_keep_fp32,
                w4a8_keep_fp16,
                awq_w4a16_layers,
            ) = get_profile(configs, model_type, tensor_keys)
            (
                te_blacklist,
                te_fp8_layers,
                _,
                te_force_int8_layers,
                te_awq_prescale_layers,
                te_pruned_extra_blacklist,
                te_int8_convrot_layers,
                te_int4_convrot_layers,
                te_keep_fp32,
                te_keep_fp16,
                te_w4a8_blacklist,
                te_w4a8_keep_fp32,
                te_w4a8_keep_fp16,
                te_awq_w4a16_layers,
            ) = get_profile(configs, "Text-Encoder", tensor_keys)

        if is_gguf:
            gguf_blacklist, gguf_keep_fp32, gguf_keep_fp16 = blacklist, keep_fp32, keep_fp16

            resolved_arch = (
                gguf_arch.strip()
                or configs["models"].get(model_type, {}).get("gguf_arch")
                or MODEL_TYPE_TO_GGUF_ARCH.get(model_type)
            )

            if resolved_arch not in GGUF_IMG_ARCH_LIST:
                raise ValueError(
                    f"No confirmed GGUF architecture mapping for model_type '{model_type}'. "
                    f"ComfyUI-GGUF's loader hard-rejects any GGUF whose 'general.architecture' "
                    f"header isn't one of: {', '.join(sorted(GGUF_IMG_ARCH_LIST))}. "
                    "Fill in the node's 'gguf_arch' field if you know this model is compatible."
                )

            return self._convert_to_gguf(
                sd=sd,
                target_format=target_format,
                output_path=output_path,
                blacklist=gguf_blacklist,
                keep_fp32=gguf_keep_fp32,
                keep_fp16=gguf_keep_fp16,
                arch=resolved_arch,
                model_type=model_type,
                mode=mode,
                input_bytes=input_bytes,
                input_format=input_format,
                files=files,
                start_time=start_time,
                llama_quantize_bin=llama_quantize_bin,
                keep_intermediate_gguf=keep_intermediate_gguf,
            )

        quant_map = {"format_version": "1.0", "layers": {}}
        new_sd = {}
        counts = Counter()

        pbar = comfy.utils.ProgressBar(len(sd))
        print(f"⚙️ Converting on: {device}")

        mxfp8_backend = pick_mxfp8_backend(device) if target_format == "mxfp8" else None
        nvfp4_backend = pick_nvfp4_backend(device) if target_format in ("nvfp4", "minimax_h3_native_mix") else None

        if target_format in ("fp16", "fp32"):
            target_dtype = torch.float16 if target_format == "fp16" else torch.float32

            for i, (k, v) in enumerate(sd.items()):
                pbar.update_absolute(i + 1)

                if not v.dtype.is_floating_point:
                    new_sd[k] = v
                    counts["kept"] += 1
                    continue

                # Honour the profile's precision pins: a keep_fp32 layer stays F32
                # even when the target is fp16, and keep_fp16 stays F16.
                if keep_fp32 and any(name in k for name in keep_fp32):
                    new_sd[k] = v.to(torch.float32)
                    counts["fp32 pinned"] += 1
                elif keep_fp16 and any(name in k for name in keep_fp16):
                    new_sd[k] = v.to(torch.float16)
                    counts["fp16 pinned"] += 1
                else:
                    new_sd[k] = v.to(target_dtype)
                    counts[target_format] += 1

        else:
            for i, (k, v) in enumerate(sd.items()):
                pbar.update_absolute(i + 1)

                if mode == "AIO":
                    if k.startswith(AIO_MODEL_PREFIX):
                        active_blacklist = blacklist
                        active_fp8 = fp8_layers
                        active_force_int8 = force_int8_layers
                        active_awq_prescale = awq_prescale_layers
                        active_pruned_extra = pruned_extra_blacklist
                        active_int8_convrot = int8_convrot_layers
                        active_int4_convrot = int4_convrot_layers
                        active_keep_fp32 = keep_fp32
                        active_keep_fp16 = keep_fp16
                        active_w4a8_blacklist = w4a8_blacklist
                        active_w4a8_keep_fp32 = w4a8_keep_fp32
                        active_w4a8_keep_fp16 = w4a8_keep_fp16
                        active_awq_w4a16_layers = awq_w4a16_layers

                    elif (
                        k.startswith("cond_stage_model.")
                        or k.startswith("conditioner.")
                        or k.startswith("text_encoders.")
                    ):
                        active_blacklist = te_blacklist
                        active_fp8 = te_fp8_layers
                        active_force_int8 = te_force_int8_layers
                        active_awq_prescale = te_awq_prescale_layers
                        active_pruned_extra = te_pruned_extra_blacklist
                        active_int8_convrot = te_int8_convrot_layers
                        active_int4_convrot = te_int4_convrot_layers
                        active_keep_fp32 = te_keep_fp32
                        active_keep_fp16 = te_keep_fp16
                        active_w4a8_blacklist = te_w4a8_blacklist
                        active_w4a8_keep_fp32 = te_w4a8_keep_fp32
                        active_w4a8_keep_fp16 = te_w4a8_keep_fp16
                        active_awq_w4a16_layers = te_awq_w4a16_layers

                    else:
                        if v.dtype.is_floating_point:
                            new_sd[k] = v.to(dtype=torch.bfloat16)
                            counts["kept bf16 (VAE/Misc)"] += 1
                        else:
                            new_sd[k] = v
                            counts["kept (VAE/Misc)"] += 1
                        continue

                else:
                    active_blacklist = blacklist
                    active_fp8 = fp8_layers
                    active_force_int8 = force_int8_layers
                    active_awq_prescale = awq_prescale_layers
                    active_pruned_extra = pruned_extra_blacklist
                    active_int8_convrot = int8_convrot_layers
                    active_int4_convrot = int4_convrot_layers
                    active_keep_fp32 = keep_fp32
                    active_keep_fp16 = keep_fp16
                    active_w4a8_blacklist = w4a8_blacklist
                    active_w4a8_keep_fp32 = w4a8_keep_fp32
                    active_w4a8_keep_fp16 = w4a8_keep_fp16
                    active_awq_w4a16_layers = awq_w4a16_layers

                if is_pruned_format and active_pruned_extra:
                    if any(name in k for name in active_pruned_extra) and not any(name in k for name in active_blacklist):
                        active_blacklist = list(active_blacklist) + [n for n in active_pruned_extra if n in k]

                if any(name in k for name in active_blacklist):
                    if v.dtype.is_floating_point:
                        new_sd[k] = v.to(dtype=blacklisted_dtype(k, active_keep_fp32, active_keep_fp16))
                        counts["kept bf16/f16/f32"] += 1
                    else:
                        new_sd[k] = v
                        counts["kept"] += 1
                    continue

                if v.ndim == 2 and k.endswith(".weight"):
                    base_k_file = k[:-len(".weight")]
                    # Keep the AIO prefix on the comfy_quant record. ComfyUI's
                    # load_model_weights() copies only the keys that start with
                    # 'model.diffusion_model.' and strips that prefix while doing
                    # so; an unprefixed '<layer>.comfy_quant' is therefore dropped
                    # and the int8 payload is loaded as a raw bf16 weight. The
                    # file-level _quantization_metadata uses this same key, so the
                    # comfy_quant injection in convert_old_quants() lands on the
                    # same path.
                    base_k_meta = base_k_file

                    # [EMBED-GUARD] ComfyUI's format spec only accepts
                    # float8_e4m3fn, float8_e5m2, or int8_tensorwise for
                    # quantized embeddings. Every other target produces an
                    # embedding tensor the loader rejects at inference time,
                    # and the failure surfaces at load, not at conversion.
                    # Keep bf16 unless the target or an embedding-friendly
                    # profile override explicitly supports them.
                    if "embed" in k.lower():
                        _embed_ok_target = target_format in (
                            "fp8", "int8", "int8_convrot", "int8_convrot_pruned",
                        ) or target_format in W8A16_TARGET_FORMATS
                        _embed_ok_override = (
                            (active_fp8 and any(n in k for n in active_fp8))
                            or (active_force_int8 and any(n in k for n in active_force_int8))
                            or (active_int8_convrot and any(n in k for n in active_int8_convrot))
                        )
                        if not (_embed_ok_target or _embed_ok_override):
                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["kept bf16 (embedding, unsupported format)"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept (embedding)"] += 1
                            continue

                    v_tensor = v.to(device=device, dtype=torch.bfloat16)
                    # ConvRot rotation group for this layer: 256 -> 64 -> None,
                    # matching the reference convrot.py. Every convrot branch below
                    # uses this instead of the bare constant, and records it in the
                    # layer metadata so the loader inverts the rotation correctly.
                    _convrot_gs = resolve_int8_convrot_group_size(
                        v_tensor.shape[1], CONVROT_GROUPSIZE)

                    if (
                        active_force_int8
                        and any(name in k for name in active_force_int8)
                    ):
                        print(f"🔒 FORCE-INT8: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            qdata, params = TensorWiseINT8Layout.quantize(v_tensor_ready)
                            tensors = TensorWiseINT8Layout.state_dict_tensors(qdata, params)

                            store_quantized_weight(new_sd, k, tensors)
                            forced_conf = {"format": "int8_tensorwise"}
                            if is_w8a16:
                                as_w8a16_conf(forced_conf)
                            quant_map["layers"][base_k_meta] = forced_conf
                            counts["forced_int8"] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ Forced INT8 failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if active_int4_convrot and any(name in k for name in active_int4_convrot):
                        print(f"💎 OVERRIDE int4_convrot: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()

                            qdata, params = TensorCoreConvRotW4A4Layout.quantize(
                                v_tensor_ready,
                                convrot_groupsize=_required_convrot_gs(v_tensor_ready.shape[1]),
                                quant_group_size=INT4_QUANT_GROUPSIZE,
                            )

                            tensors = TensorCoreConvRotW4A4Layout.state_dict_tensors(qdata, params)

                            store_quantized_weight(new_sd, k, tensors)

                            quant_map["layers"][base_k_meta] = {
                                "format": "convrot_w4a4",
                                "convrot_groupsize": _required_convrot_gs(v_tensor_ready.shape[1]),
                                "quant_group_size": INT4_QUANT_GROUPSIZE,
                            }

                            counts["override_int4_convrot"] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ OVERRIDE int4_convrot failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if active_int8_convrot and any(name in k for name in active_int8_convrot):
                        print(f"💎 OVERRIDE int8_convrot{' + learned rounding' if learned_rounding else ''}: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()

                            if learned_rounding:
                                qdata, scale, quant_conf = quantize_int8_rowwise_convrot(
                                    v_tensor_ready,
                                    convrot_groupsize=CONVROT_GROUPSIZE,
                                    use_learned_rounding=True,
                                    learned_rounding_iters=learned_rounding_iters,
                                    learned_rounding_lr=learned_rounding_lr,
                                    learned_rounding_topk_ratio=learned_rounding_topk_ratio,
                                )
                                new_sd[k] = qdata.cpu()
                                # Keep the per-row scale in F32, matching TensorWiseINT8Layout.state_dict_tensors
                                # and the official int8_convrot files: bf16 scales have an 8-bit
                                # mantissa and buy only ~2 MB across the whole file.
                                new_sd[f"{base_k_file}.weight_scale"] = scale.to(torch.float32).cpu()
                                if is_w8a16:
                                    as_w8a16_conf(quant_conf)
                                quant_map["layers"][base_k_meta] = quant_conf
                            else:
                                qdata, params = TensorWiseINT8Layout.quantize(
                                    v_tensor_ready,
                                    per_channel=True,
                                    convrot=_convrot_gs is not None,
                                    convrot_groupsize=_convrot_gs or CONVROT_GROUPSIZE,
                                )
                                tensors = TensorWiseINT8Layout.state_dict_tensors(qdata, params)
                                store_quantized_weight(new_sd, k, tensors)
                                override_conf = {"format": "int8_tensorwise"}
                                if _convrot_gs is not None:
                                    override_conf["convrot"] = True
                                    override_conf["convrot_groupsize"] = _convrot_gs
                                if is_w8a16:
                                    as_w8a16_conf(override_conf)
                                quant_map["layers"][base_k_meta] = override_conf

                            counts["override_int8_convrot"] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ OVERRIDE int8_convrot failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if (
                        active_awq_w4a16_layers
                        and any(name in k for name in active_awq_w4a16_layers)
                        and target_format != "awq_w4a16"
                    ):
                        print(f"💎 OVERRIDE awq_w4a16: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            qdata, params = quantize_awq_w4a16(v_tensor_ready)
                            tensors = AWQ_W4A16_LAYOUT.state_dict_tensors(qdata, params)

                            store_awq_w4a16_quantized_weight(new_sd, k, tensors)

                            quant_map["layers"][base_k_meta] = {
                                "format": AWQ_W4A16_FORMAT_NAME,
                                "group_size": AWQ_W4A16_GROUP_SIZE,
                            }

                            counts["override_awq_w4a16"] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ OVERRIDE awq_w4a16 failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if target_format == "fp8" or (active_fp8 and any(name in k for name in active_fp8)):
                        weight_scale = (v_tensor.abs().max() / 448.0).clamp(min=1e-12).float()

                        if learned_rounding and v_tensor.dim() == 2:
                            print(f"🎯 FP8 (learned rounding, {learned_rounding_iters} iters): {k}")
                            try:
                                v_tensor_ready = v_tensor.float().contiguous()
                                inv_scale = 1.0 / weight_scale
                                weight_quantized = learned_round_refine(
                                    v_tensor_ready,
                                    inv_scale,
                                    torch.float8_e4m3fn,
                                    num_iter=learned_rounding_iters,
                                    lr=learned_rounding_lr,
                                    topk_ratio=learned_rounding_topk_ratio,
                                )
                            except Exception as e:
                                print(f"⚠️ Learned rounding failed for {k}, falling back to naive round: {e}")
                                weight_quantized = ck.quantize_per_tensor_fp8(v_tensor, weight_scale)
                        else:
                            print(f"🌸 FP8: {k}")
                            weight_quantized = ck.quantize_per_tensor_fp8(v_tensor, weight_scale)

                        new_sd[k] = weight_quantized.cpu()
                        # Keep the scale in F32, like every other scale in this file:
                        # weight_scale is computed and used in f32, and a bf16 round
                        # trip changes the value the loader dequantizes with by up to
                        # 2^-9 -- a systematic per-layer gain error on every fp8 layer.
                        new_sd[f"{base_k_file}.weight_scale"] = weight_scale.to(torch.float32).cpu()

                        quant_map["layers"][base_k_meta] = {"format": "float8_e4m3fn"}
                        counts["fp8"] += 1

                        if device == "cuda":
                            del v_tensor

                        continue

                    if target_format == "svdquant_w4a4":
                        print(f"💎 SVDQUANT_W4A4 (rank {svdquant_rank}): {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            layout = TensorCoreConvRotW4A4Layout
                            _gs4 = _required_convrot_gs(v_tensor_ready.shape[1])

                            split = svdquant_split(
                                v_tensor_ready,
                                svdquant_rank,
                                _gs4,
                                svdquant_refine_iters,
                            )

                            if split is None:
                                print(
                                    f"  warning: {k} is degenerate (zero or non-finite); "
                                    f"quantizing as plain W4A4 (no low-rank branch)"
                                )
                                qdata, params = layout.quantize(
                                    v_tensor_ready, convrot_groupsize=_gs4,
                                )
                                l1 = l2 = None
                            else:
                                qdata, params, l1, l2 = split

                            store_quantized_weight(
                                new_sd, k, layout.state_dict_tensors(qdata, params),
                            )

                            layer_conf = {
                                "format": "convrot_w4a4",
                                "convrot_groupsize": _gs4,
                            }
                            if l1 is not None:
                                layer_conf["svdquant"] = True
                                layer_conf["svdquant_rank"] = int(l1.shape[1])
                                new_sd[f"{base_k_file}.svdq_l1"] = l1.cpu()
                                new_sd[f"{base_k_file}.svdq_l2"] = l2.cpu()

                            quant_map["layers"][base_k_meta] = layer_conf
                            counts["svdquant_w4a4"] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ SVDQuant failed for {k}, falling back to plain W4A4: {e}")
                            try:
                                v_tensor_ready = v_tensor.float().contiguous()
                                _gs4 = _required_convrot_gs(v_tensor_ready.shape[1])
                                qdata, params = TensorCoreConvRotW4A4Layout.quantize(
                                    v_tensor_ready, convrot_groupsize=_gs4,
                                )
                                store_quantized_weight(
                                    new_sd, k,
                                    TensorCoreConvRotW4A4Layout.state_dict_tensors(qdata, params),
                                )
                                quant_map["layers"][base_k_meta] = {
                                    "format": "convrot_w4a4",
                                    "convrot_groupsize": _gs4,
                                }
                                counts["svdquant_w4a4_fallback_w4a4"] += 1
                            except Exception as e2:
                                print(f"⚠️ Plain W4A4 fallback also failed for {k}: {e2}")
                                if v.dtype.is_floating_point:
                                    new_sd[k] = v.to(dtype=torch.bfloat16)
                                    counts["FAILED bf16"] += 1
                                else:
                                    new_sd[k] = v
                                    counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if target_format == "minimax_h3_native_mix":
                        blk_idx = block_index_from_key(k)

                        if "attn.out_proj" in k:
                            new_sd[k] = v.to(dtype=torch.bfloat16)
                            counts["kept bf16 (out_proj)"] += 1
                            continue

                        if blk_idx in MINIMAX_H3_BOUNDARY_BLOCKS:
                            new_sd[k] = v.to(dtype=torch.bfloat16)
                            counts["kept bf16 (boundary block)"] += 1
                            continue

                        if "attn.qkv_proj" in k:
                            print(f"💎 NATIVE_MIX int8_convrot: {k}")

                            try:
                                v_tensor_ready = v_tensor.float().contiguous()

                                qdata, params = TensorWiseINT8Layout.quantize(
                                    v_tensor_ready,
                                    per_channel=True,
                                    convrot=_convrot_gs is not None,
                                    convrot_groupsize=_convrot_gs or CONVROT_GROUPSIZE,
                                )

                                tensors = TensorWiseINT8Layout.state_dict_tensors(qdata, params)
                                store_quantized_weight(new_sd, k, tensors)

                                native_conf = {"format": "int8_tensorwise"}
                                if _convrot_gs is not None:
                                    native_conf["convrot"] = True
                                    native_conf["convrot_groupsize"] = _convrot_gs
                                quant_map["layers"][base_k_meta] = native_conf

                                counts["native_mix_qkv_int8convrot"] += 1

                                if device == "cuda":
                                    del v_tensor, v_tensor_ready

                            except Exception as e:
                                print(f"⚠️ NATIVE_MIX qkv_proj failed for {k}: {e}")
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1

                                if device == "cuda":
                                    del v_tensor

                            continue

                        if "mlp.fc1" in k or "mlp.fc2" in k:
                            print(f"💎 NATIVE_MIX nvfp4: {k}")

                            try:
                                v_tensor_ready = v_tensor.float().contiguous()

                                if nvfp4_backend is not None:
                                    with ck.use_backend(nvfp4_backend):
                                        qdata, params = TensorCoreNVFP4Layout.quantize(v_tensor_ready)
                                else:
                                    qdata, params = TensorCoreNVFP4Layout.quantize(v_tensor_ready)
                                tensors = TensorCoreNVFP4Layout.state_dict_tensors(qdata, params)

                                store_quantized_weight(new_sd, k, tensors)

                                quant_map["layers"][base_k_meta] = {
                                    "format": "nvfp4",
                                    "group_size": MINIMAX_H3_NVFP4_GROUPSIZE,
                                }

                                counts["native_mix_mlp_nvfp4"] += 1

                                if device == "cuda":
                                    del v_tensor, v_tensor_ready

                            except Exception as e:
                                print(f"⚠️ NATIVE_MIX mlp failed for {k}: {e}")
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["FAILED bf16"] += 1

                                if device == "cuda":
                                    del v_tensor

                            continue

                        new_sd[k] = v.to(dtype=torch.bfloat16)
                        counts["kept bf16 (native_mix other)"] += 1
                        continue

                    if is_w4a8:
                        if active_w4a8_blacklist and any(name in k for name in active_w4a8_blacklist):
                            target_dtype = blacklisted_dtype(
                                k,
                                active_w4a8_keep_fp32 or active_keep_fp32,
                                active_w4a8_keep_fp16 or active_keep_fp16,
                            )
                            new_sd[k] = v.to(dtype=target_dtype)
                            counts["w4a8_blacklisted"] += 1
                            continue

                        print(f"💎 W4A8_CONVROT: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            _w4a8_gs = _required_convrot_gs(v_tensor_ready.shape[-1])
                            qdata, params = quantize_w4a8_convrot(v_tensor_ready, _w4a8_gs)
                            tensors = W4A8_LAYOUT.state_dict_tensors(qdata, params)

                            store_w4a8_quantized_weight(new_sd, k, tensors)

                            quant_map["layers"][base_k_meta] = {
                                "format": W4A8_FORMAT_NAME,
                                "group_size": W4A8_GROUP_SIZE,
                                "convrot": True,
                                "convrot_groupsize": _w4a8_gs,
                            }

                            counts[target_format] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ W4A8 ConvRot failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["w4a8_failed_bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if is_w3a8 or is_w5a8 or is_w6a8:
                        if is_w3a8:
                            _wxa8_label = "W3A8"
                            _wxa8_fmt_name = W3A8_FORMAT_NAME
                            _wxa8_group_size = W3A8_GROUP_SIZE
                            _wxa8_convrot_gs = W3A8_CONVROT_GROUPSIZE
                            _wxa8_quantize = quantize_w3a8_convrot
                        elif is_w5a8:
                            _wxa8_label = "W5A8"
                            _wxa8_fmt_name = W5A8_FORMAT_NAME
                            _wxa8_group_size = W5A8_GROUP_SIZE
                            _wxa8_convrot_gs = W5A8_CONVROT_GROUPSIZE
                            _wxa8_quantize = quantize_w5a8_convrot
                        else:
                            _wxa8_label = "W6A8"
                            _wxa8_fmt_name = W6A8_FORMAT_NAME
                            _wxa8_group_size = W6A8_GROUP_SIZE
                            _wxa8_convrot_gs = W6A8_CONVROT_GROUPSIZE
                            _wxa8_quantize = quantize_w6a8_convrot

                        if active_w4a8_blacklist and any(name in k for name in active_w4a8_blacklist):
                            target_dtype = blacklisted_dtype(
                                k,
                                active_w4a8_keep_fp32 or active_keep_fp32,
                                active_w4a8_keep_fp16 or active_keep_fp16,
                            )
                            new_sd[k] = v.to(dtype=target_dtype)
                            counts[f"{_wxa8_label.lower()}_blacklisted"] += 1
                            continue

                        print(f"💎 {_wxa8_label}_CONVROT: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            _wxa8_convrot_gs = _required_convrot_gs(v_tensor_ready.shape[-1])
                            qdata, params = _wxa8_quantize(v_tensor_ready, _wxa8_convrot_gs)
                            tensors = W4A8_LAYOUT.state_dict_tensors(qdata, params)

                            # Same tensor-suffix contract as W4A8 (weight_s_rel /
                            # weight_s_channel, plus weight_codebook at bits=3) --
                            # ComfyUI's loader treats these formats identically apart
                            # from the bit width it infers from the packed row.
                            store_w4a8_quantized_weight(new_sd, k, tensors)

                            quant_map["layers"][base_k_meta] = {
                                "format": _wxa8_fmt_name,
                                "group_size": _wxa8_group_size,
                                "convrot": True,
                                "convrot_groupsize": _wxa8_convrot_gs,
                            }

                            counts[target_format] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ {_wxa8_label} ConvRot failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts[f"{_wxa8_label.lower()}_failed_bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    if is_awq_w4a16:
                        print(f"💎 AWQ_W4A16: {k}")

                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            qdata, params = quantize_awq_w4a16(v_tensor_ready)
                            tensors = AWQ_W4A16_LAYOUT.state_dict_tensors(qdata, params)

                            store_awq_w4a16_quantized_weight(new_sd, k, tensors)

                            quant_map["layers"][base_k_meta] = {
                                "format": AWQ_W4A16_FORMAT_NAME,
                                "group_size": AWQ_W4A16_GROUP_SIZE,
                            }

                            counts[target_format] += 1

                            if device == "cuda":
                                del v_tensor, v_tensor_ready

                        except Exception as e:
                            print(f"⚠️ AWQ W4A16 failed for {k}: {e}")

                            if v.dtype.is_floating_point:
                                new_sd[k] = v.to(dtype=torch.bfloat16)
                                counts["awq_w4a16_failed_bf16"] += 1
                            else:
                                new_sd[k] = v
                                counts["kept"] += 1

                            if device == "cuda":
                                del v_tensor

                        continue

                    int8_convrot = target_format in (
                        "int8_convrot", "int8_convrot_pruned",
                        "w8a16_convrot", "w8a16_convrot_pruned",
                    )
                    int4_convrot = target_format in ("int4_convrot", "int4_convrot_pruned", "w4a4")

                    if int8_convrot and learned_rounding:
                        print(f"🎯 {target_format.upper()} (learned rounding, {learned_rounding_iters} iters): {k}")
                        try:
                            v_tensor_ready = v_tensor.float().contiguous()
                            qdata, scale, quant_conf = quantize_int8_rowwise_convrot(
                                v_tensor_ready,
                                convrot_groupsize=CONVROT_GROUPSIZE,
                                use_learned_rounding=True,
                                learned_rounding_iters=learned_rounding_iters,
                                learned_rounding_lr=learned_rounding_lr,
                                learned_rounding_topk_ratio=learned_rounding_topk_ratio,
                            )
                            new_sd[k] = qdata.cpu()
                            # Keep the per-row scale in F32, matching TensorWiseINT8Layout.state_dict_tensors
                            # and the official int8_convrot files: bf16 scales have an 8-bit
                            # mantissa and buy only ~2 MB across the whole file.
                            new_sd[f"{base_k_file}.weight_scale"] = scale.to(torch.float32).cpu()
                            if is_w8a16:
                                as_w8a16_conf(quant_conf)
                            quant_map["layers"][base_k_meta] = quant_conf
                            counts[target_format] += 1
                            if device == "cuda":
                                del v_tensor, v_tensor_ready
                        except Exception as e:
                            print(f"⚠️ Learned-rounding {target_format} failed for {k}, falling back to naive: {e}")
                            try:
                                v_tensor_ready = v_tensor.float().contiguous()
                                qdata, params = TensorWiseINT8Layout.quantize(
                                    v_tensor_ready, per_channel=True,
                                    convrot=_convrot_gs is not None,
                                    convrot_groupsize=_convrot_gs or CONVROT_GROUPSIZE,
                                )
                                tensors = TensorWiseINT8Layout.state_dict_tensors(qdata, params)
                                store_quantized_weight(new_sd, k, tensors)
                                naive_conf = {"format": "int8_tensorwise"}
                                if _convrot_gs is not None:
                                    naive_conf["convrot"] = True
                                    naive_conf["convrot_groupsize"] = _convrot_gs
                                if is_w8a16:
                                    as_w8a16_conf(naive_conf)
                                quant_map["layers"][base_k_meta] = naive_conf
                                counts[target_format] += 1
                            except Exception as e2:
                                print(f"⚠️ Naive fallback also failed for {k}: {e2}")
                                if v.dtype.is_floating_point:
                                    new_sd[k] = v.to(dtype=torch.bfloat16)
                                    counts["FAILED bf16"] += 1
                                else:
                                    new_sd[k] = v
                                    counts["kept"] += 1
                            if device == "cuda":
                                del v_tensor
                        continue

                    if target_format in ("int8", "int8_convrot", "int8_convrot_pruned",
                                         *W8A16_TARGET_FORMATS):
                        layout = TensorWiseINT8Layout
                        fmt_name = "int8_tensorwise"
                    elif target_format in ("int4_convrot", "int4_convrot_pruned", "w4a4"):
                        layout = TensorCoreConvRotW4A4Layout
                        fmt_name = "convrot_w4a4"
                    elif target_format == "mxfp8":
                        layout = TensorCoreMXFP8Layout
                        fmt_name = "mxfp8"
                    elif target_format == "nvfp4":
                        layout = TensorCoreNVFP4Layout
                        fmt_name = "nvfp4"
                    else:
                        raise ValueError(
                            f"Unhandled target_format '{target_format}' reached the generic "
                            "quantization fallback. Refusing to silently quantize to NVFP4 -- "
                            "this catch-all is what produced NVFP4 layers inside w4a8_convrot files."
                        )

                    print(f"💎 {target_format.upper()}: {k}")

                    try:
                        v_tensor_ready = v_tensor.float().contiguous()
                        pre_quant_scale = None

                        if (
                            target_format == "nvfp4"
                            and active_awq_prescale
                            and any(name in k for name in active_awq_prescale)
                        ):
                            # AWQ smoothing: W' = W diag(s), with s boosting the
                            # low-magnitude input channels. ComfyUI's nvfp4 forward
                            # multiplies the input by the stored pre_quant_scale, so it
                            # must hold 1/s -- storing s applies the scale twice in the
                            # same direction (off by s^2 at inference).
                            _s = compute_awq_prescale(v_tensor_ready)
                            pre_quant_scale = (1.0 / _s).to(torch.float32)
                            v_tensor_ready = v_tensor_ready * _s.unsqueeze(0)

                        if int8_convrot:
                            qdata, params = layout.quantize(
                                v_tensor_ready,
                                per_channel=True,
                                convrot=_convrot_gs is not None,
                                convrot_groupsize=_convrot_gs or CONVROT_GROUPSIZE,
                            )
                        elif int4_convrot:
                            qdata, params = layout.quantize(
                                v_tensor_ready,
                                convrot_groupsize=_required_convrot_gs(v_tensor_ready.shape[1]),
                                quant_group_size=INT4_QUANT_GROUPSIZE,
                            )
                        elif target_format == "mxfp8" and mxfp8_backend is not None:
                            with ck_registry.use_backend(mxfp8_backend):
                                qdata, params = layout.quantize(v_tensor_ready)
                        elif target_format == "nvfp4" and nvfp4_backend is not None:
                            with ck.use_backend(nvfp4_backend):
                                qdata, params = layout.quantize(v_tensor_ready)
                        else:
                            qdata, params = layout.quantize(v_tensor_ready)

                        tensors = layout.state_dict_tensors(qdata, params)
                        store_quantized_weight(new_sd, k, tensors)

                        if pre_quant_scale is not None:
                            # F32: bf16 has an 8-bit mantissa, so s and 1/s would no
                            # longer cancel and the smoothing adds a systematic error.
                            new_sd[f"{base_k_file}.pre_quant_scale"] = pre_quant_scale.to(torch.float32).cpu()

                        layer_conf = {"format": fmt_name}

                        if int8_convrot:
                            if _convrot_gs is not None:
                                layer_conf["convrot"] = True
                                layer_conf["convrot_groupsize"] = _convrot_gs
                        elif int4_convrot:
                            layer_conf["convrot_groupsize"] = _required_convrot_gs(v_tensor_ready.shape[1])
                            layer_conf["quant_group_size"] = INT4_QUANT_GROUPSIZE

                        if pre_quant_scale is not None:
                            layer_conf["awq_prescale"] = True

                        if is_w8a16:
                            as_w8a16_conf(layer_conf)

                        quant_map["layers"][base_k_meta] = layer_conf
                        counts[target_format] += 1

                    except Exception as e:
                        print(f"⚠️ Quantization failed for {k}: {e}")

                        if v.dtype.is_floating_point:
                            new_sd[k] = v.to(dtype=torch.bfloat16)
                            counts["FAILED bf16"] += 1
                        else:
                            new_sd[k] = v
                            counts["kept"] += 1

                    if device == "cuda":
                        del v_tensor

                else:
                    if v.dtype.is_floating_point:
                        new_sd[k] = v.to(dtype=torch.bfloat16)
                        counts["kept bf16"] += 1
                    else:
                        new_sd[k] = v
                        counts["kept"] += 1

        # Counters that mean "this layer did not get the requested format". Most are
        # named FAILED bf16 / *_failed_bf16, but the SVDQuant -> plain-W4A4 degradation
        # counter is named *_fallback_*, so a substring test on "failed" alone let
        # strict=True report success on a degraded file. f16_fallback is a benign
        # per-tensor GGUF choice and stays out.
        failed_total = sum(
            n for name, n in counts.items()
            if "failed" in name.lower() or name == "svdquant_w4a4_fallback_w4a4"
        )
        if strict and failed_total:
            raise RuntimeError(
                f"strict=True: {failed_total} layer(s) failed to quantize to {target_format} "
                f"and were kept in full precision. Counts: {dict(counts)}"
            )

        if not new_sd:
            raise RuntimeError(
                "Refusing to write an empty model: no tensor survived the conversion "
                "(wrong input format for the selected mode?)."
            )
        new_sd = {k: v for k, v in new_sd.items() if not k.endswith(".comfy_quant")}

        # [COMIFY-QUANT] Emit per-module <layer>.comfy_quant uint8 JSON
        # tensors -- the current format. The file-level
        # _quantization_metadata header below is kept alongside for
        # readers that predate per-module entries; new readers prefer the
        # per-module tensors and treat the header as legacy.
        #
        # Key convention: comfy_quant sits next to its weight using the
        # SAME key path as the weight tensors (base_k_file, which keeps the
        # AIO 'model.diffusion_model.' prefix). ComfyUI's load_model_weights()
        # only copies keys that start with the detected prefix and strips it
        # while copying, so an unprefixed record would be dropped and the int8
        # payload loaded as raw bf16.
        for _layer_path, _layer_conf in quant_map["layers"].items():
            _cq_key = f"{_layer_path}.comfy_quant"
            if _cq_key not in new_sd:
                new_sd[_cq_key] = torch.tensor(
                    list(json.dumps(_layer_conf).encode("utf-8")),
                    dtype=torch.uint8,
                )

        final_metadata = OrderedDict()

        if quant_map["layers"]:
            final_metadata["_quantization_metadata"] = json.dumps(quant_map)

        final_metadata["converted_by"] = "Star Ultimate Model Converter"

        if target_format == "svdquant_w4a4":
            final_metadata["svdquant_rank"] = str(svdquant_rank)
            final_metadata["svdquant_refine_iters"] = str(svdquant_refine_iters)

        for k, v in temp_diffusers_meta.items():
            final_metadata[k] = v

        print(f"💾 Saving | Type: {model_type} | Path: {output_path}")
        _dedupe_save_tensors(new_sd)
        safetensors.torch.save_file(new_sd, output_path, metadata=final_metadata)

        output_bytes = os.path.getsize(output_path)
        duration = time.time() - start_time
        reduction = (1 - output_bytes / input_bytes) * 100 if input_bytes else 0

        print(f"✅ Done. Final size: {format_size(output_bytes)}")

        if mode == "AIO":
            input_desc = f"Full AIO Checkpoint {os.path.basename(files[0])}"
        elif mode == "Checkpoint":
            input_desc = f"diffusion model from AIO checkpoint {os.path.basename(files[0])}"
        elif len(files) > 1:
            input_desc = f"{len(files)} files from {os.path.basename(os.path.dirname(files[0]))}"
        else:
            input_desc = os.path.basename(files[0])

        layers_desc = ", ".join(f"{n} {name}" for name, n in counts.most_common())

        headline = (
            f"⚠️ Completed with {failed_total} layer failure(s) ({model_type} → {target_format})"
            if failed_total else f"✅ Success ({model_type} → {target_format})"
        )

        status = "\n".join(
            [
                headline,
                f"Input: {input_desc}",
                f"Original format: {input_format}",
                f"Original size: {format_size(input_bytes)}",
                f"New size: {format_size(output_bytes)} ({reduction:.1f}% smaller)",
                f"Layers: {layers_desc}",
                f"Device: {device} | Time: {duration:.1f}s",
                f"Saved to: {output_path}",
            ]
        )

        return (status,)

    def _convert_to_gguf(
        self,
        sd,
        target_format,
        output_path,
        blacklist,
        keep_fp32,
        keep_fp16,
        arch,
        model_type,
        mode,
        input_bytes,
        input_format,
        files,
        start_time,
        llama_quantize_bin,
        keep_intermediate_gguf,
    ):
        is_kquant = target_format in GGUF_KQUANT_MAP
        gguf_type_name = GGUF_LEGACY_QUANT_MAP.get(target_format)
        gguf_quant_type = getattr(gguf.GGMLQuantizationType, gguf_type_name) if gguf_type_name else None

        print(f"🧱 GGUF arch: '{arch}'")

        def write_gguf(dst_path, quant_type):
            writer = gguf.GGUFWriter(path=None, arch=arch)
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

            try:
                counts = write_gguf_tensors(
                    writer, sd, blacklist, keep_fp32, keep_fp16, quant_type)

                writer.write_header_to_file(path=dst_path)
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file(progress=True)

                return counts
            finally:
                # Always release the handle. The k-quant stage below removes its
                # intermediate file in a finally block, and on Windows an open handle
                # turns that removal into a PermissionError that hides the real
                # failure and leaves a multi-GB temp GGUF behind.
                try:
                    writer.close()
                except Exception:
                    pass

        if not is_kquant:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
            counts = write_gguf(output_path, gguf_quant_type)
        else:
            llama_bin = find_llama_quantize_binary(llama_quantize_bin or None)

            out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
            os.makedirs(out_dir, exist_ok=True)

            fd, intermediate_path = tempfile.mkstemp(suffix=".gguf", prefix="kquant_stage_", dir=out_dir)
            os.close(fd)
            os.remove(intermediate_path)

            try:
                print(f"* Stage 1/2: writing intermediate F16/BF16 GGUF -> {intermediate_path}")
                counts = write_gguf(intermediate_path, None)

                cli_type = GGUF_KQUANT_MAP[target_format]
                print(f"* Stage 2/2: llama-quantize --pure {cli_type} -> {output_path}")

                command = [llama_bin, "--pure", intermediate_path, output_path, cli_type]
                result = subprocess.run(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=KQUANT_TIMEOUT_SECONDS,
                )

                if result.stdout:
                    for line in result.stdout.splitlines():
                        print(f"[llama-quantize] {line}")

                if result.returncode != 0:
                    raise RuntimeError(
                        f"llama-quantize exited with code {result.returncode} while producing "
                        f"{target_format}. See the log above for details."
                    )

                if not os.path.isfile(output_path):
                    raise RuntimeError(
                        f"llama-quantize reported success but no output file was found at {output_path}."
                    )

            finally:
                if os.path.isfile(intermediate_path):
                    if keep_intermediate_gguf:
                        print(f"Kept intermediate GGUF at {intermediate_path}")
                    else:
                        os.remove(intermediate_path)

        output_bytes = os.path.getsize(output_path)
        duration = time.time() - start_time
        reduction = (1 - output_bytes / input_bytes) * 100 if input_bytes else 0

        print(f"✅ Done. Final size: {format_size(output_bytes)}")

        if mode == "Checkpoint":
            input_desc = f"diffusion model from AIO checkpoint {os.path.basename(files[0])}"
        elif len(files) > 1:
            input_desc = f"{len(files)} files from {os.path.basename(os.path.dirname(files[0]))}"
        else:
            input_desc = os.path.basename(files[0])

        layers_desc = ", ".join(f"{n} {name}" for name, n in counts.most_common())

        status = "\n".join(
            [
                f"✅ Success ({model_type} → {target_format})",
                f"Input: {input_desc}",
                f"Original format: {input_format}",
                f"Original size: {format_size(input_bytes)}",
                f"New size: {format_size(output_bytes)} ({reduction:.1f}% smaller)",
                f"GGUF arch: {arch}",
                f"Layers: {layers_desc}",
                f"Time: {duration:.1f}s",
                f"Saved to: {output_path}",
            ]
        )

        return (status,)


NODE_CLASS_MAPPINGS = {
    "StarUltimateModelConverter": StarUltimateModelConverter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarUltimateModelConverter": "⭐ Star Ultimate Model Converter",
}