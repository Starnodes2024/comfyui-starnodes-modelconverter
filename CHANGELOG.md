# Changelog

Notable changes to StarNodes Model Converter. Feature write-ups with numbers live in
[README.md](README.md); this file is the one-line-per-change index.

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
