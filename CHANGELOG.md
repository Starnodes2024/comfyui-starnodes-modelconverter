# Changelog

Notable changes to StarNodes Model Converter. Feature write-ups with numbers live in
[README.md](README.md); this file is the one-line-per-change index.

## v1.9.2 — Bonsai Image 4B profile

### Added
- **`Bonsai Image 4B`** model type in `models.json`: 70 linears quantize (double_blocks img_attn.qkv/proj,
  img_mlp.0/2, txt_mlp.0/2; single_blocks linear1/2), 83 tensors stay BF16 (`txt_attn`, QK norms,
  img_in/txt_in/time_in, modulation streams, final_layer, biases).
- README: v1.9.2 release notes and the model under *Supported models*.

### Verified
- ComfyUI 0.49.0 / ROCm RX 7800 XT, seed 42 with Flux2Scheduler: int8_convrot 3.97 GiB, PSNR 34.04 dB;
  w6a8_convrot 3.36 GiB, 31.90 dB; nvfp4 2.54 GiB, 28.63 dB (all vs bf16).
- Weights: aksugator/bonsai-image-ternary-4B-comfyui.

## v1.8.2 — Kandinsky ImageSR 2.0 profile

### Added
- **`KandinskyImageSR`** model type in `models.json`: quantizes the six per-block projections of
  `visual_transformer_blocks`, keeps the per-timestep baked tables, `time_embed_table`, the patch
  embedding, the final `out_layer`, biases and q/k RMSNorms in FP32/BF16.
- **`profiles/kandinsky_imagesr_2.0_28nov_int8_convrot.json`** — layer dump (1307 entries) for the
  Converter Pro profile tooltip.
- README: release notes section and the model under *Supported models*.

### Verified
- `int8_convrot`: 7.42 GB BF16 → 3.76 GB, 300 int8 tensors, 0.0089 mean relative weight error.
- Against an independent conversion of the same release: identical tensor set, int8 qdata within 1 LSB,
  weight scales within 0.39 %.
- Render check through a Kandinsky ImageSR loader: ×1 at 56.88 dB versus the reference output.

## Earlier

Releases before v1.8.2 are documented as sections in [README.md](README.md).
