# Changelog

## 0.2.0 (2026-12-26)

Mixture-of-experts models.

* Expert layers (`QuantizedSwitchLinear`) are packed and run from the packed
  weights: `TritSwitchLinear`, with a Metal kernel for decoding and an
  on-the-fly 2-bit unpack for prefill.
* Models with one scale per output row keep one scale per row (1.64 bits per
  weight for Maple) instead of repeating it for every group.
* `repack --trust-remote-code` for models that bring their own mlx-lm model
  file; the file is carried inside `mlx_ternary_pack_model.py`, so plain mlx-lm
  loads the result.
* Packing expert layers runs on the GPU.
* Reads PrismML's `PQ2_0` GGUF tensors.
* New builds: Nemotron 3.5 Lightning 30B-A3B (Nota Ternary; 10.24 -> 7.86 GB,
  214 tok/s on an M5 Max), Maple-Preview (5.31 -> 4.40 GB, 309 tok/s) and Swift
  Bonsai 2 27B (7.00 GB with image input).

## 0.1.2 (2026-12-17)

* Token embeddings can be packed too, also when they are tied to the output head.
* `repack` compares every packed layer bit for bit with its source.
* `trit-manifest.json` with a SHA-256 for every file and tensor, and `verify`
  to check a download against it.
* Fix for loading through mlx-vlm.

## 0.1.1 (2026-12-17)

* The runtime ships inside each model repo as a model file, so plain mlx-lm can
  load it with `--trust-remote-code`.

## 0.1.0 (2026-12-17)

* First release: 5 weights per byte, Metal kernels, `small` and `fast` modes,
  repack tool, mlx-lm and mlx-vlm loaders.
