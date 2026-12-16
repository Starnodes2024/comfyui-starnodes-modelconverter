# ⭐ StarNodes Model Converter v1.9.2

**Quantize, convert, split and inspect diffusion models — inside ComfyUI.**

Profiles for 51 model families, formats from FP32 down to 4-bit, an analyzer that tells you
exactly what ended up in the file, and tools to take an all-in-one checkpoint apart or put one
back together.

---

## 🎉 v1.9.2 — Bonsai Image 4B profile

Bonsai Image Ternary 4B is Prism ML's 1.58-bit ternary release of FLUX.2 Klein 4B (gemlite INT2).
The new **Bonsai Image 4B** profile targets the ComfyUI single-file bf16 dequant
(`bonsai_4b.safetensors`, 153 tensors): exactly **70** linear weights quantize — per double block
`img_attn.qkv`, `img_attn.proj`, `img_mlp.0`, `img_mlp.2`, `txt_mlp.0`, `txt_mlp.2` (30) and per
single block `linear1`, `linear2` (40) — while the other **83** stay BF16: `txt_attn` qkv/proj,
all QK norms, the img/txt/time embedders, the modulation streams, `final_layer` and the four
zero biases. That holds for `int8_convrot`, `w6a8_convrot` and `nvfp4`.

Measured on a 16 GB RX 7800 XT (ComfyUI 0.49.0, ROCm): 7.22 GiB bf16 → **3.97 GiB** `int8_convrot`
(PSNR 34.04 dB vs bf16, seed 42, Flux2Scheduler), **3.36 GiB** `w6a8_convrot` (31.90 dB) and
**2.54 GiB** `nvfp4` (28.63 dB). Weights: `aksugator/bonsai-image-ternary-4B-comfyui`.

---

## 🎉 v1.9.1 — Ideogram 4.6 profile

Ideogram 4.6 is ideogram-ai's open-weight generation/edit model: a 34-block NextDiT/Lumina2-family
transformer that packs `[text, references, image]` into one sequence, conditioned on a 13-layer
Qwen3-VL-8B tap (53248 dims). ComfyUI 0.48.0 added the architecture (core PR #18322).

The new **Ideogram-4.6** profile is target-format-agnostic: the same blacklist drives `int8`,
`int8_convrot`, `w8a16`, `w4a8`/`w5a8`/`w6a8`, `nvfp4` and `fp8` — the same 204 modules quantize
and the same 257 tensors stay BF16. `int8_convrot` is only the format of the official file used as
the reference. It reproduces that layout tensor-for-tensor
from the 461-tensor bf16 release: exactly **204** linear weights quantize — each block's
`attention.qkv`, `attention.o`, `feed_forward.w1/w2/w3` and `adaln_modulation` — while the other
257 tensors stay BF16: `input_proj`, `llm_cond_norm`/`llm_cond_proj` (the 490 MB 53248→4608
projection), `t_embedding`, `adaln_proj`, both indicator embeddings (including the 4.6-only
`reference_latent_indicator`), `ref_latent_proj`, all q/k RMSNorms and block norms, every bias and
`final_layer`. 17.29 GiB BF16 → **8.93 GiB** at `int8_convrot` (204 I8 weights, 204 F32 per-row
`[N,1]` scales, 204 `comfy_quant` records) — the same tensor set and payload sizes as
`ideogram_4.6_int8_convrot.safetensors`; the official file additionally carries 34 optional
attention-backend records, which this converter does not emit.

The profile's `_note` records the naming traps: protect `final_layer` while leaving
`layers.N.adaln_modulation` quantized, and 4.6 renamed `t_embedder`→`t_embedding` plus added
`ref_latent_proj`/`reference_latent_indicator` — names the older **Ideogram-4** profile does not
know. Verified header-for-header against the official file: same 204 quantized modules, same
scales/dtypes/shapes, same 9,588,121,184 bytes of tensor payload (minus the optional attention
records). End-to-end on ROCm: the 17.29 GiB bf16 source converts in **37 s** on a 16 GB RX 7800 XT,
and the converted file renders the repository's `ideogram4.6t2i` workflow (2:3 at 2 MP, 12 steps,
euler) in 152 s wall time through ComfyUI 0.48.0.

---

## 🎉 v1.9 — Profile variants: one profile, model-aware policy

A profile can now carry a `variants` list. The converter matches the markers in
`when_has` / `when_missing` against the tensor names of the file it is about to convert and
overlays the first matching variant onto the base profile — so a single dropdown entry can serve
a whole model family without a second profile entry.

The first user is the text-encoder entry. Comfy-Org ships one canonical `qwen3vl_4b_int8_convrot`
(Krea-2 and RMBG-3.0-Comfy point at the same blob) with the entire vision tower in BF16 — 253
device tensors, `embed_tokens` + 36 × 7 language linears. The generic Text-Encoder policy,
reverse-engineered from Comfy-Org's qwen3.5_9b file, pins `visual.` to `int8_convrot` and
therefore produced 355 tensors in 4.17 GiB with no official counterpart. `qwen3vl-4b` checkpoints
now take a variant that blacklists `visual.`, while the 9B policy is left exactly as it was.

---

## 🎉 v1.8.2 — Kandinsky ImageSR 2.0 profile

Kandinsky ImageSR 2.0 is kandinskylab's one-step super-resolution DiT: a single 4.5 B Kandinsky 5
transformer that does ×1 (native-size enhancement), ×2 and ×4, working in FLUX VAE latents with its
text conditioning pre-baked — 50 visual blocks, width 2560, 128-channel heads, 2×2 patches. The new
**KandinskyImageSR** profile quantizes the six per-block projections (`self_attention.to_query`,
`to_key`, `to_value`, `out_layer`, `feed_forward.in_layer`, `out_layer`) and keeps the rest as the
release ships it: the per-timestep baked tables (`visual_modulation_table`, `xattn_bias_table`),
`time_embed_table`, the patch embedding, the final `out_layer`, every bias and the q/k RMSNorms.
7.42 GB BF16 → **3.76 GB** at `int8_convrot` (300 int8 tensors, 0.0089 mean relative weight error),
verified against an independent conversion of the 28 Nov 2026 release: same tensor set, qdata within
1 LSB, scales within 0.39 %, and the converted model renders ×1 at **56.88 dB** against the reference
output.

One trap is written into the profile's `_note`: match the final layer as `out_layer.out_layer`. A bare
`out_layer` would also blacklist each block's `self_attention.out_layer`, which **is** quantized — the
file would load and quietly leave 200 attention projections unquantized.

## 🎉 v1.8 — BRIA RMBG-3.0 profile

RMBG-3.0 is Bria's generative background remover — Fibo 2.0 edit-turbo distilled to produce a
4-step alpha matte — and its ComfyUI repack is a Fibo-2.0-shaped transformer with an extra
Perceiver. The new **RMBG-3.0** profile reproduces Bria's official `int8_convrot` layout: all 215
linears quantize (191 block, 16 Perceiver, 8 noise-refiner), while embedders, the final layer,
modulation, norms, biases and RoPE stay BF16. Unlike the Fibo-2.0-edit-turbo recipes, the
Perceiver **is** quantized here. 15.7 GB BF16 → ~7.8 GiB at `int8_convrot`, verified
tensor-for-tensor against the official `briaai/RMBG-3.0-Comfy` file. The official file also
carries `comfy_attention` backend records, which this converter leaves out — ComfyUI treats them
as optional.

---

## 🎉 v1.7 — W8A16 targets (INT8 weights, 16-bit compute)

ComfyUI has never stored activations, so "W8A16" isn't a file format — it's a **compute choice**
attached to INT8 weights. v1.7 makes that choice a first-class target format:

| Target | Weights | Matmul | Use when |
|---|---|---|---|
| `int8_convrot` | INT8 + per-row scale, Hadamard-rotated | fused INT8 GEMM (activations quantized per row inside the kernel) | default: fastest |
| **`w8a16_convrot`** | **identical bytes** | **weight dequantized to bf16, plain bf16 matmul** | activation-quantization error matters |
| `w8a16` | INT8 + scalar scale | same bf16 matmul | same, unrotated (worse quality — prefer `_convrot`) |
| `w8a16_convrot_pruned` | as `w8a16_convrot`, pruned-profile blacklists applied | same | pruned models |

New targets: **`w8a16`**, **`w8a16_convrot`**, **`w8a16_convrot_pruned`**. Pick one in
`target_format` like any other format — everything else about the conversion is unchanged.

**What it writes.** Exactly what `int8` / `int8_convrot` write (an `int8_tensorwise` weight plus
`weight_scale`, optionally ConvRot GS:256), and adds one flag to every quantized module:

```json
{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256,
 "full_precision_matrix_mult": true}
```

ComfyUI reads `full_precision_matrix_mult` and dequantizes the weight for a bf16 matmul instead of
running `comfy-kitchen`'s `int8_linear`, which quantizes activations per row on the fly. So the
weights stay 8-bit on disk **and in VRAM**, while the arithmetic is 16-bit.

**What it costs.** File size is unchanged — this is not a size win.

- Matmul runs ~2× slower than `int8_convrot`: the INT8 tensor cores sit idle.
- Each weight is materialised as bf16 for the duration of its layer, so peak VRAM rises above the
  resident INT8 size (the resident weight is still INT8).
- In exchange, activation-quantization error is gone — the output is perceptually bf16-level.

**Verified** on ROCm (RX 7800 XT, gfx1101): a 9.47 GB bf16 MOSS-Image source → **5.04 GB**
`w8a16_convrot` in **15 s**, all **168/168** block linears flagged, size identical to the INT8
ConvRot twin. Through ComfyUI's loader the module comes back as an INT8 `QuantizedTensor` with
`_full_precision_mm = True`, and its forward is **bit-identical** to a bf16 matmul on the
dequantized weight.

The Layers Info node labels these layers `INT8_CONVROT (GS:256) [W8A16]` so you can confirm what a
file actually is.

---

## Included nodes

| Node | What it does |
|---|---|
| ⭐ **Star Ultimate Model Converter** | Convert a diffusion model / text encoder / VAE / AIO checkpoint to any supported format, with architecture-aware layer protection |
| ⭐ **Star Model Layers Info** | Per-layer report of storage format, quantization config, parameter count and size; optional profile export |
| ⭐ **Starnodes AIO Splitter** | Split an all-in-one checkpoint into diffusion model + text encoder + VAE |
| ⭐ **Star Ultimate Model Converter Pro** | Profile-driven mixed-precision quantization with strict conversion rules |
| ⭐ **Star Quant Key Fixer** | Repair quantization metadata / tensor-key prefixes in converted files |
| ⭐ **Star Checkpoint Saver (AIO)** | Save model + CLIP + VAE as one AIO checkpoint (mixed quantizations supported) |
| ⭐ **Starnodes AIO Saver** | Assemble an AIO checkpoint from files already on disk |

<img width="1000" alt="Star Ultimate Model Converter and Star Model Layers Info running in ComfyUI" src="docs/star-ultimate-model-converter.png" />

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Starnodes2024/comfyui-starnodes-modelconverter
pip install -r comfyui-starnodes-modelconverter/requirements.txt
```

Restart ComfyUI. All nodes appear under the **⭐StarNodes** category.

## Requirements

- **ComfyUI** — recent version. ConvRot formats (`int8_convrot`, `int4_convrot`, `w8a16_convrot`)
  need ComfyUI with `comfy_quant` per-module support.
- **comfy-kitchen** — the quantization library. Ships with recent ComfyUI; otherwise
  `pip install comfy-kitchen`. `w6a8_convrot` additionally needs a build containing
  [comfy-kitchen#191](https://github.com/Comfy-Org/comfy-kitchen) (the `bits` parameter);
  `w3a8_convrot` / `w5a8_convrot` are provided by **comfy-kitchen 0.2.42** and later, and need
  **ComfyUI 0.46.0** or later for the `w3a8_int8` / `w5a8_int8` loader registration
  ([ComfyUI#17938](https://github.com/Comfy-Org/ComfyUI/pull/17938)). The node probes the
  installed build and refuses with a clear message rather than misquantizing.
- **PyTorch 2.0+**.
- **GPU** — CUDA or ROCm. `device: cuda` is 10–50× faster than `cpu`; every format also converts on
  `cpu` if VRAM is the bottleneck. Native NVFP4 *compute* is NVIDIA-oriented, but NVFP4
  *conversion* works on AMD (fixed in v1.5.8).

### Memory

The converter holds the full input state dict **and** the accumulating output in system RAM, so
budget roughly **1.6× the source file size**:

| Source | RAM needed |
|---|---|
| 10 GB bf16 | ~16 GB |
| 20 GB bf16 | ~32 GB |
| 40 GB bf16 | ~64 GB |

64 GB+ RAM and a large pagefile (100 GB+ on Windows) are recommended for 20 GB+ models. If VRAM is
short, convert on `cpu` — slower, same result.

---

## Quick start

1. Add **⭐ Star Ultimate Model Converter**.
2. `mode` → `Diffusion Model`, `diffusion_model` → your file, `model_type` → the architecture profile.
3. `target_format` → e.g. `int8_convrot` or `w8a16_convrot`, `device` → `cuda`.
4. Run. The converted file lands next to the source.
5. Add **⭐ Star Model Layers Info** on the result to confirm the layer formats.

---

## ⭐ Star Ultimate Model Converter

### Inputs

| Widget | Meaning |
|---|---|
| `mode` | `Diffusion Model` · `Checkpoint` · `AIO` · `Text-Encoder` · `VAE` · `Custom Path` |
| `diffusion_model` | File from `models/diffusion_models` (used when `mode` = Diffusion Model) |
| `checkpoint` | File from `models/checkpoints` (Checkpoint / AIO modes) |
| `text_encoder` | File from `models/text_encoders` (Text-Encoder mode) |
| `vae` | File from `models/vae` (VAE mode) |
| `model_type` | Architecture profile — 51 available, see [Supported models](#supported-models) |
| `target_format` | See [Target formats](#target-formats) |
| `device` | `cuda` (fast) or `cpu` (works with any VRAM budget) |
| `custom_path` | *(optional)* File, shard folder or HF snapshot dir, used with `mode` = Custom Path. Must be inside a ComfyUI model folder (path-traversal guard) |
| `svdquant_rank` / `svdquant_refine_iters` | *(optional)* `svdquant_w4a4` only — low-rank branch size and refinement passes |
| `gguf_arch` | *(optional)* Architecture string written into the GGUF header (must be in ComfyUI-GGUF's whitelist) |
| `llama_quantize_bin` | *(optional)* Path to `llama-quantize` for K-quant GGUF targets |
| `keep_intermediate_gguf` | *(optional)* Keep the F16/BF16 intermediate GGUF |
| `learned_rounding` | *(optional)* Refine FP8 / INT8 ConvRot rounding by gradient descent on the weight's own top-k SVD subspace (calibration-free, **much** slower). Off by default and usually not worth it: per-element nearest rounding is already optimal for the global weight error, so this can only trade it for subspace error (~1–4 %), and it changes nothing unless `learned_rounding_lr` is high enough for the delta to cross half a quantization step |
| `learned_rounding_iters` / `_lr` / `_topk_ratio` | *(optional)* Learned-rounding controls (10–5000 steps, AdamW lr, subspace ratio) |

### Modes

- **Diffusion Model** — converts `models/diffusion_models/<file>` in place (output beside it).
- **Checkpoint** — extracts the diffusion model from an AIO checkpoint *without* the text encoder/VAE.
- **AIO** — converts UNet + CLIP together, ignores the VAE, saves to `models/checkpoints`.
- **Text-Encoder** — converts a CLIP/T5/Qwen text encoder.
- **VAE** — converts a VAE.
- **Custom Path** — file, shard folder (`*.safetensors` + optional `model.safetensors.index.json`) or
  HuggingFace snapshot directory.

Sharded inputs are validated against their index before merging, so an incomplete download or a
folder holding two different models is refused instead of silently producing a broken file.

### Target formats

| `target_format` | Bits | Storage | Notes |
|---|---|---|---|
| `nvfp4` | 4 | FP4 E2M1 + FP8 block scales (16) | smallest; NVIDIA-native compute |
| `fp8` | 8 | FP8 E4M3FN + scalar scale | broad support |
| `mxfp8` | 8 | FP8 + E8M0 block scales (32) | OCP microscaling, near-FP16 quality |
| `int8` | 8 | INT8 + scalar scale | most compatible 8-bit |
| `int8_convrot` | 8 | INT8 + per-row scale + Hadamard GS:256 | best 8-bit quality/speed balance |
| **`w8a16`** | 8 | INT8 + scalar scale, bf16 matmul | weight-only 8-bit |
| **`w8a16_convrot`** | 8 | INT8 + per-row scale + GS:256, bf16 matmul | weight-only 8-bit, high quality |
| `int4_convrot` | 4 | INT4 + group scales + rotation GS:256/QGS:64 | ~25% size |
| `w3a8_convrot` | 3 | packed 3-bit codes + 8-entry codebook + FP8 per-group scale | comfy-kitchen ≥ 0.2.42, ComfyUI ≥ 0.46.0 |
| `w4a8_convrot` | 4 | packed 4-bit codes + FP8 per-group scale | needs `AsymW4A8Int8Layout` |
| `w5a8_convrot` | 5 | packed 5-bit codes (uniform ±15) + FP8 per-group scale | comfy-kitchen ≥ 0.2.42, ComfyUI ≥ 0.46.0 |
| `w6a8_convrot` | 6 | packed 6-bit codes + FP8 per-group scale | needs comfy-kitchen#191 |
| `awq_w4a16` | 4 | 4-bit + scale/zero (group 64) | weight-only 4-bit |
| `w4a4` | 4 | INT4 weights + INT4 activations | fastest 4-bit path |
| `svdquant_w4a4` | 4 + bf16 | low-rank bf16 branch + INT4 residual | best 4-bit quality, slowest |
| `minimax_h3_native_mix` | mixed | INT8 ConvRot `attn.qkv_proj`, NVFP4 MLP, BF16 boundaries | MiniMax-H3 official recipe |
| `fp16` / `fp32` | 16 / 32 | plain float | no compression |
| `gguf_*` | — | `gguf_f16/bf16/q8_0/q5_1/q5_0/q4_1/q4_0` and `q3_k_s/m`, `q4_k_s/m`, `q5_k_s/m`, `q6_k` | K-quants need `llama-quantize` |

`int8_convrot_pruned`, `int4_convrot_pruned`, `w3a8_convrot_pruned`, `w4a8_convrot_pruned`,
`w5a8_convrot_pruned`, `w6a8_convrot_pruned` and `w8a16_convrot_pruned` apply the profile's extra
"pruned model" blacklist.

### Profile variants

A profile in `models.json` may add a `variants` list; each variant is matched against the tensor
names of the source checkpoint. Markers are plain substrings, so one rule covers a whole family:

| key | meaning |
|---|---|
| `when_has` | every marker must appear inside some tensor name |
| `when_missing` | no marker may appear |
| `_note` | printed as `🧬 Profile '<name>' + variant: <note>` when it matches |
| `<field>` | replaces the base value (`int8_convrot_layers`, `keep_fp16`, …) |
| `<field>_add` | appends to the base list (`blacklist_add`, `keep_fp32_add`, …) |

Variants are resolved after the state dict is read, and only when a marker matches — profiles
without `variants` behave exactly as before. The shipped qwen3vl-4b text-encoder rule:

```json
"variants": [
  {
    "_note": "qwen3vl-4b: the official int8 file leaves the vision tower in BF16",
    "when_has": ["visual.deepstack_merger_list."],
    "when_missing": ["linear_attn."],
    "blacklist_add": ["visual."],
    "int8_convrot_layers": ["embed_tokens", "lm_head"]
  }
]
```

### Output

Saved beside the source with the format appended, existing precision suffixes stripped:

```
flux-dev-fp16.safetensors   →   flux-dev-int8_convrot.safetensors
moss_image_sft_bf16.safetensors → moss_image_sft-w8a16_convrot.safetensors
```

The status output lists input/output sizes, compression ratio, per-format layer counts, device,
duration and the output path.

---

## ⭐ Star Model Layers Info

Reads a `.safetensors` or `.gguf` file and reports every layer: storage format, quantization config
(including ConvRot group size and the W8A16 flag), parameter count and size.

- **Normal View** — flat list.
- **Tree View** — grouped by layer ranges, e.g. `[0-27]`.
- **save_profile** — writes `profiles/<model>.json`, usable with Converter Pro.

Writes `output/modelinfo/<model>_<view>.txt`. Labels look like `INT8_CONVROT (GS:256)`,
`INT8_CONVROT (GS:256) [W8A16]`, `NVFP4 (GS:16)`, `W4A8 (QGS:16)`, `BF16`.

## ⭐ Starnodes AIO Splitter

Splits an all-in-one checkpoint into ComfyUI's folders:

| Widget | Result |
|---|---|
| `save_model` | `models/diffusion_models/<name>_model.safetensors` |
| `save_text_encoder` | `models/text_encoders/<name>_clip.safetensors` |
| `save_vae` | `models/vae/<name>_vae.safetensors` |

Missing components are skipped with a warning rather than written empty.

## ⭐ Star Quant Key Fixer

Repairs converted files whose tensor keys or quantization metadata don't match what ComfyUI's
loader expects. Modes: report-only, fix keys, fix metadata; `verify_bytes` checks the rewrite
tensor-by-tensor and `overwrite` controls whether the original is replaced.

## ⭐ Star Checkpoint Saver (AIO) / Starnodes AIO Saver

`Star Checkpoint Saver (AIO)` takes a loaded `MODEL` + `CLIP` + `VAE` (and optional `CLIP_VISION`)
and writes a single AIO checkpoint — mixed quantizations are fine (NVFP4 model + NVFP4 text encoder
+ BF16 VAE). `Starnodes AIO Saver` assembles one from files already in your model folders, with
configurable key prefixes.

## ⭐ Star Ultimate Model Converter Pro

Profile-driven mixed-precision conversion with explicit rules instead of a single target format:
**blacklist → manual mode → profile → fallback**. Use it when you want some layers in BF16, some in
NVFP4 and some in INT4 within one file. `target_quant_format` accepts `NVFP4`, `INT4_CONVROT`,
`FP8`, `INT8`, `INT8_CONVROT`, `MXFP8`.

---

## Supported models

51 profiles ship in `models.json`:

- **Flux**: Flux1 / Flux2, Flux 2 Tight, Flux 3 Klein, Flux 3 Klein MaxQ
- **Bonsai**: Bonsai Image 4B (Prism ML's ternary FLUX.2 Klein 4B single-file; 70 linears quantized, 83 BF16)
- **Qwen**: Qwen-Image, Qwen-Image W4A8, Qwen-Image-2.1, Qwen-Image-2.1 MaxQ
- **Z-Image**: Z-Image, Z-Image MaxQ
- **Krea**: Krea-2 · **Wan**: Wan (All Versions) · **LTX**: LTX-Video, LTX-2.5, `ltx25_gemma4_te`, `ltx25_vae`
- **Kandinsky**: ImageSR 2.0 (one-step ×1/×2/×4 SR; the baked per-timestep tables stay FP32)
- **MiniMax-H3**: `minimax_h3`, `minimax_h3_ref_nvfp4_fp8`, `minimax_h3_ref_nvfp4_int8convrot`,
  `minimax_h3_int4_tensorwise_experimental`, `minimax_h3_int8convrot_int4fc2`,
  `minimax_h3_int8convrot_int4mlp`, `minimax_h3_te`, `minimax_h3_vae`, plus **P-H3-Image**
  (PrunaAI's 8 MP image model, reproduces its official int8 ConvRot layout) and **H3-Image**
  (`minimax_h3_image`, MiniMax's 16 MP image model, matches the Comfy-Org int8 ConvRot repack)
- **MOSS**: MOSS-Image, MOSS-Image MaxQ · **Fibo**: Fibo-2.0-edit-turbo, HQ, MaxQ
- **BRIA**: RMBG-3.0 (generative alpha matte, Fibo 2.0 edit-turbo base)
- **SeedVR**: SeedVR (All Versions), SeedVR MaxQ · **Ideogram-4**, **Ideogram-4.6** · **Chroma** · **Anima**
- **Ming-Image** · **ERNIE-Image** · **Boogu-Image** · **Lens** · **ACE-Step** · **YuE2**
- **SDXL (Not NVFP4)**
- **Text encoders**: Text-Encoder, Text-Encoder HQ, Text-Encoder MaxQ
- **Unknown** — generic profile, quantizes every 2D `.weight` it safely can

Each profile is a blacklist: embedders, norms, modulators, final layers and architecture-specific
critical paths stay BF16 while the rest is quantized.

---

## Format comparison

| Format | Size | Quality | Compatibility | Speed |
|--------|------|---------|---------------|-------|
| NVFP4 | ★★★★★ | ★★★★☆ | NVIDIA-native compute | ★★★★★ |
| FP8 | ★★★★☆ | ★★★★☆ | Broad | ★★★★☆ |
| MXFP8 | ★★★★☆ | ★★★★★ | Growing (OCP) | ★★★★★ |
| INT8 | ★★★☆☆ | ★★★☆☆ | Most hardware | ★★★☆☆ |
| INT8 ConvRot | ★★★☆☆ | ★★★★☆ | ComfyUI with `comfy_quant` | ★★★☆☆ |
| W8A16 ConvRot | ★★★☆☆ | ★★★★☆ | ComfyUI with `comfy_quant` | ★★☆☆☆ |
| INT4 ConvRot | ★★★★★ | ★★★★☆ | SM 8.0+ / ROCm | ★★★★☆ |
| W3A8 / W4A8 / W5A8 / W6A8 ConvRot | ★★★★★ | ★★★★☆ | comfy-kitchen with `AsymW4A8Int8Layout` (3/5-bit need kitchen ≥ 0.2.42) | ★★★★☆ |
| SVDQuant W4A4 | ★★★★★ | ★★★★★ | comfy-kitchen, needs `TensorCoreConvRotW4A4Layout` | ★★☆☆☆ |
| FP16 | ★★☆☆☆ | ★★★★★ | All hardware | ★★★★☆ |
| FP32 | ★☆☆☆☆ | ★★★★★ | All hardware | ★★☆☆☆ |

---

## How the quantization is stored

Converted files are ordinary safetensors whose tensor names are unchanged. Each quantized module
carries a `<module>.comfy_quant` tensor holding UTF-8 JSON, plus its scale tensors:

```
layers.0.proj.qkv.weight          int8   [N, K]
layers.0.proj.qkv.weight_scale    bf16   [N, 1]   (per-row) or scalar
layers.0.proj.qkv.comfy_quant     uint8  {"format": "int8_tensorwise", "convrot": true,
                                          "convrot_groupsize": 256,
                                          "full_precision_matrix_mult": true}
```

The older file-level `_quantization_metadata` header is written alongside for tools that predate
per-module entries; ComfyUI prefers the per-module ones. See ComfyUI's
[QUANTIZATION.md](https://github.com/Comfy-Org/ComfyUI/blob/master/QUANTIZATION.md) for the full
format specification.

**Re-conversion safety.** Loading an already-quantized model triggers automatic dequantization, but
formats that cannot be dequantized losslessly (NVFP4, MXFP8, W4A4, AWQ W4A16, ConvRot-rotated INT8)
are refused, so you get an error instead of a silently double-quantized file.

**File naming.** Existing precision suffixes are stripped before the new format is appended, so
re-converting `model-w8a16_convrot.safetensors` to INT8 gives `model-int8_convrot.safetensors`, not a
stacked chain.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `comfy-kitchen is required for this target format` | `pip install comfy-kitchen`, restart ComfyUI |
| `W6A8 requires a comfy-kitchen build whose ... accepts a 'bits' parameter` | Update comfy-kitchen to a build containing comfy-kitchen#191 |
| `Refusing to convert a partial model` | The shard set doesn't match its index — re-download the missing shard |
| `cannot be dequantized losslessly` | The source is already quantized; convert from a bf16/fp16 source instead |
| Out of memory during conversion | `device: cpu`, more pagefile/swap, or a smaller source |
| Output looks worse than expected | Check `model_type` matches the architecture; try `int8_convrot` → `w8a16_convrot` → `fp16` in that order |
| Converting on AMD | NVFP4 conversion is fixed for AMD since v1.5.8; INT8/ConvRot use comfy-kitchen's HIP backend |

## Performance tips

1. `device: cuda` — 10–50× faster than CPU.
2. Close ComfyUI's loaded models (and any local LLM) during big conversions; RAM is the usual limit, not VRAM.
3. Convert straight from a shard folder — no need to merge first.
4. Use Layers Info to verify one converted model per format before batch-converting a library.

---

## Contributing

1. Test the model with the **Unknown** profile and note which layers must stay high precision.
2. Add a profile to `models.json` with a tuned blacklist.
3. Verify with Layers Info (`BF16` on the sensitive rows, target format elsewhere).
4. Open a PR with the profile and a short note on what you checked.

## Credits

- **[Comfy-Org](https://github.com/Comfy-Org)** for
  [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) — NVFP4, FP8, MXFP8, INT8/INT4 ConvRot,
  W4A8/W6A8, AWQ W4A16 and SVDQuant layouts, plus the HIP backend used on AMD.
- Community PRs from **[@aksugat](https://github.com/aksugat)** — ConvRot layer display fix, quant key
  fixer, and the W8A16 targets in v1.7.
- The ComfyUI community for testing and feedback.

## License

MIT — see [LICENSE](LICENSE). Respect the licenses of the models you convert.

---

## Changelog

### v1.9.2 (2026-12-16)
- 🆕 **Bonsai Image 4B profile** — Prism ML's ternary FLUX.2 Klein 4B single-file (`bonsai_4b.safetensors`, 153 tensors): 70 linears quantize (double blocks img_attn.qkv/proj, img_mlp.0/2, txt_mlp.0/2 = 30; single blocks linear1/2 = 40), 83 stay BF16. Verified int8_convrot 3.97 GiB (PSNR 34.04 dB), w6a8_convrot 3.36 GiB (31.90 dB), nvfp4 2.54 GiB (28.63 dB) on ROCm / ComfyUI 0.49.0.

### v1.9.1 (2026-12-09)
- 🆕 **Ideogram 4.6 profile** — reproduces the official `ideogram_4.6_int8_convrot` layout from the
  461-tensor bf16 release (18.56 GB): exactly 204 block linears quantize (`attention.qkv`,
  `attention.o`, `feed_forward.w1/w2/w3`, `adaln_modulation` in all 34 blocks), the other 257
  tensors stay BF16, 17.29 GiB → 8.93 GiB. Verified header-for-header: same 204 modules, same
  scales/dtypes/shapes, same tensor payload bytes. The official file also carries 34 optional
  attention-backend records this converter does not emit. End-to-end on ROCm: conversion 37 s,
  and the result renders the t2i workflow at 2 MP / 12 steps in ComfyUI 0.48.0.

### v1.9 (2026-12-02)
- 🆕 **Profile variants** — a profile can branch on tensor-name markers
  (`when_has` / `when_missing`) and overlay its rules with `<field>` / `<field>_add`, so one
  dropdown entry serves a whole family. Resolved only when a marker matches; every existing
  profile converts exactly as before.
- 🆕 **qwen3vl-4b text-encoder variant** — reproduces the official
  `qwen3vl_4b_int8_convrot` layout from `qwen3vl_4b_bf16`: 253 int8 tensors with the vision
  tower in BF16, 4.52 GiB, instead of the 355-tensor / 4.17 GiB layout the qwen3.5_9b-derived
  policy produced.

### v1.8.1 (2026-11-24)
- 🆕 **W3A8 / W5A8 ConvRot** — 3-bit and 5-bit targets for the smallest files. Needs
  comfy-kitchen 0.2.42+ and ComfyUI 0.46.0+.

### v1.8 (2026-11-21)
- 🆕 **RMBG-3.0 profile** — BRIA's Fibo 2.0-based generative matte model: 215 linears at
  `int8_convrot` (191 block + 16 Perceiver + 8 noise-refiner), everything else BF16; verified
  tensor-for-tensor against the official `briaai/RMBG-3.0-Comfy` int8 file (15.7 GB → ~7.8 GiB).
- 🐛 **Correctness pass (2026-11-11).** ConvRot resolves its rotation group per layer (256 → 64 →
  none) instead of assuming 256; per-layer failures report `⚠️` instead of `✅` (new `strict`
  widget); AIO outputs keep the `model.diffusion_model.` prefix on their quant records, which
  ComfyUI previously dropped at load; learned rounding quantizes on the target's own grid;
  `Checkpoint` mode refuses non-AIO files. Plus AWQ-prescale, GGUF, `fp16`/`fp32` pinning and
  hardening fixes — technical detail in commit `823966e`.

### v1.7
- 🆕 **W8A16 targets** — `w8a16`, `w8a16_convrot`, `w8a16_convrot_pruned`: INT8 weights, bf16 matmul
  via `full_precision_matrix_mult`. Same size as INT8 ConvRot, no activation-quantization error,
  ~2× matmul cost. Verified on ROCm and through ComfyUI's loader.
- 🔍 Layers Info labels W8A16 layers with a `[W8A16]` marker.
- 🛡️ Hardened sharded-input merging: shard sets are validated against their index, and folders
  holding several models or an incomplete download are refused instead of merged.
- 📖 README rebuilt: accurate widget reference for the current node, complete format table, real
  memory guidance.

### v1.6
- Fibo-2.0-edit-turbo profiles (standard, HQ, MaxQ).
- MOSS-Image profiles; NVFP4 conversion fixed on AMD GPUs.
- Flux 3 Klein and Flux 3 Klein MaxQ profiles.

### v1.5
- W6A8 ConvRot support (needs comfy-kitchen#191) incl. pruned profile.
- Profiles: Ming-Image, Qwen-Image-2.1 MaxQ, Z-Image MaxQ, Flux 3, plus two maximum-quality
  text-encoder profiles.
- Star Checkpoint Saver (AIO); learned-rounding fixes; AMD NVFP4 fix; W4A8/SVDQuant/AWQ W4A16 and
  Minimax-H3 native-mix targets; layers-info metadata prefix matching.

### v1.3.0 (2026-07-14)
- Pro converter enhanced: `models.json` blacklist integration with 15+ profiles.
- Manual mode for per-dtype quantization control.
- Real NVFP4 / INT4 ConvRot / MXFP8 quantization through comfy-kitchen.
- Priority system: blacklist → manual mode → profile → fallback.
- Format normalization for complex profile values (`FP8_E4M3FN + SCALE`).

### v1.2.0 (2025-01-13)
- New nodes: Star Model Layers Info, Star Ultimate Model Converter Pro.
- Profile system: extract a blueprint from an optimized model and apply it to others.
- Normal/Tree layer views, hover tooltips, profile metadata API endpoint.

### v1.1.0 (2025-01-10)
- INT4 ConvRot support (~25% size), requires SM 8.0+.
- RAM/pagefile guidance for large models; updated format comparison.

### v1.0.0
- Initial release: NVFP4, FP8, MXFP8, INT8, INT8 ConvRot, AIO splitter, architecture profiles,
  automatic dequantization, metadata preservation.
