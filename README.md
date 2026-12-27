# mlx-ternary-pack

Ternary models in **1.75 bits per weight** on Apple silicon, with MLX and Metal,
dense and mixture-of-experts.

Ternary models (every weight is -1, 0 or +1 times a per-group scale, e.g.
PrismML Bonsai, Microsoft BitNet b1.58, Loyal-6GB, DeepGrove Maple) are shipped for MLX as
2-bit codes, which wastes a quarter of the memory. mlx-ternary-pack stores 5
weights per byte (3^5 = 243 fits in 256) and runs the matrix products
straight from that layout with Metal kernels compiled at run time. No
toolchain needed, stock MLX.

* **Lossless**: repacking a ternary 2-bit MLX build gives the exact same
  weights, checked bit for bit. `stock` mode gives the original's output token
  for token. `small` and `fast` add the numbers up in another order, so in a
  long answer they can pick the other word where two are practically tied.
* **Smaller**: packed layers shrink by 22% against MLX 2-bit (1.75 instead of
  2.25 bits per weight). Whole downloads shrink by 6-23%, depending on how much
  of the model is not ternary (Ternary Bonsai 8B: 2.30 -> 1.79 GB; Ternary
  Bonsai 2.5 27B with its vision tower: 8.60 -> 7.00 GB; BitNet b1.58 2B:
  1.18 -> 1.11 GB). Per-model numbers are in the table below.
* **Two ways to run, same files**: `small` keeps the weights packed and needs
  the least memory. `fast` unpacks them to 2 bits at load and decodes with our
  own kernels: 5-26% faster than the original 2-bit build on the dense
  models below, in about the same memory. See [Modes](#modes).
* **Text and vision**: through mlx-lm, and through mlx-vlm for image input.
* **Mixture of experts**: expert layers run from the packed weights too, with
  their own Metal kernels. Nota AI's ternary Nemotron 3.5 Lightning 30B-A3B:
  10.24 -> 7.86 GB, 215 tok/s in `small`, 233 in `fast`. See
  [below](#mixture-of-experts).

What changed in each version: [CHANGELOG](CHANGELOG.md).

Technical report: [When Does Packing Ternary Weights Pay Off? Dense and Mixture-of-Experts Models on Apple Silicon](https://doi.org/10.5281/zenodo.25680871). Its kernels, scripts and raw results are in [paper/](paper/).

## Install

```bash
pip install git+https://github.com/internet-projects/mlx-ternary-pack                       # text (mlx-lm)
pip install "mlx-ternary-pack[vision] @ git+https://github.com/internet-projects/mlx-ternary-pack"  # + image input (mlx-vlm)
```

## Run

```bash
mlx-ternary-pack generate --model netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit --prompt "Hello" --mode small
mlx-ternary-pack chat     --model netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit
mlx-ternary-pack server   --model netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit --port 8080   # OpenAI-compatible
mlx-ternary-pack vlm-generate --model netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit --image photo.jpg --prompt "Describe this image."
```

`generate`, `chat` and `server` are mlx-lm's own tools and take the same
options; `vlm-generate`, `vlm-chat` and `vlm-server` are mlx-vlm's. Add
`--mode fast` for more speed.

From Python:

```python
from mlx_ternary_pack import load
from mlx_lm import generate

model, tok = load("netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit", mode="small")
print(generate(model, tok, "Hello", max_tokens=50))
```

or call `mlx_ternary_pack.patch_mlx_lm()` (or `patch_mlx_vlm()`) once, and
existing `mlx_lm.load` / `mlx_vlm.load` code loads 1.75-bit folders as well.

### Without installing this package

Each 1.75-bit model repo also carries `mlx_ternary_pack_model.py`, a single
file with this package's runtime that `config.json` names as `model_file`.
Plain mlx-lm (0.32.2 or newer) runs it when you allow checkpoint code:

```bash
pip install mlx-lm
mlx_lm.generate --model netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit --trust-remote-code --prompt "Hello"
MLX_TERNARY_MODE=fast mlx_lm.generate --model ... --trust-remote-code --prompt "Hello"   # faster, more memory
```

Text only (image input needs the package and mlx-vlm). The installed package
ignores the file. `mlx-ternary-pack add-model-file DIR` adds it to a folder
packed by an older version; `repack` adds it by default.

### Modes

| `--mode` | weights in memory | decoding | use it when |
|---|---|---|---|
| `small` (default) | packed, 1.75 bits | our kernels, straight from the packed weights | memory is short |
| `fast` | 2 bits plus a scale, 2.125 bits | our kernels; MLX's own for prompts | speed matters more |
| `stock` | MLX 2-bit layers, 2.25 bits | MLX | you want exactly the original's output |

In a ternary model the offset of every 2-bit group is minus its scale, so `fast`
does not store it. That is where its speed comes from: fewer bytes to read for
the same weights.

In `small` mode the command-line tools read prompts 512 tokens at a time instead
of 2,048, which needs less work memory (Ternary Bonsai 27B: 1.7 GB less for the
whole process). `--prefill-step-size` sets another value.

From plain mlx-lm or mlx-vlm code, `MLX_TERNARY_MODE` sets the mode.

## Repack any ternary MLX build

```bash
mlx-ternary-pack repack prism-ml/Ternary-Bonsai-2-9B-mlx-2bit ./Ternary-Bonsai-2-9B-mlx-1.75bit
```

Works on ternary 2-bit `QuantizedLinear` layers, expert layers
(`QuantizedSwitchLinear`) and token embeddings
(`QuantizedEmbedding`, also when tied to the output head), PrismML
Hadamard-rotated layers (`prism_hadamard_qwen35`) and mlx-lm `BitLinear`
(BitNet). Other tensors (non-ternary embeddings or heads, vision tower, MTP
head) are copied unchanged. The tool:

* checks every packed layer **bit for bit** against the source (codes,
  scales, biases) and stops on any difference;
* writes `trit-manifest.json` with a SHA-256 for every file and every tensor;
* reloads the result and checks that the first greedy tokens match the source.

A model that brings its own mlx-lm model file (an architecture mlx-lm does not
have) needs your consent to run that code, and says which extra tensors to keep:

```bash
mlx-ternary-pack repack SRC DST --trust-remote-code --extra "lm_head_flash*"
```

Check a download (or a local folder) against its manifest:

```bash
mlx-ternary-pack verify netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit
```

## Speed and memory

MacBook Pro M5 Max (40 GPU cores), MLX 0.33.0, mlx-lm 0.32.2, greedy decode of
128 tokens after a prompt of about 2,000, median of three runs. Memory is the
peak of the whole process. `2-bit` is `stock` mode, the original's own layers; the
original build itself needs up to 1 GB less, because nothing is unpacked while
it loads.

| model | tok/s: 2-bit | small | fast | memory, GB: 2-bit | small | fast |
|---|---|---|---|---|---|---|
| Ternary Bonsai 8B | 157 | 152 | **171** | 4.4 | **3.7** | 4.3 |
| Ternary Bonsai 27B | 56 | 51 | **62** | 11.9 | **8.8** | 11.5 |
| Ternary Bonsai 2 9B | 128 | 145 | **158** | 7.2 | **5.1** | 6.8 |
| Ternary Bonsai 2.5 27B | 44 | 46 | **55** | 15.9 | **10.7** | 15.3 |
| Loyal-6GB (27B) | 50 | 46 | **52** | 13.1 | **9.5** | 12.4 |
| BitNet b1.58 2B-4T | 251 | 247 | **267** | 3.0 | **2.8** | 2.9 |

`small` read the prompt 512 tokens at a time, the others 2,048; that is part of
its lower memory. It read them 2-19% slower on most of these models; `fast`
reads them as fast as `stock`, within the noise. Microsoft's own BitNet build has a
format of its own and is not in the table. The mixture-of-experts models have
[their own table](#mixture-of-experts).

The gain over the original is larger on Bonsai 2 and 2.5 because those builds
store their scales in another number format than they compute in, and MLX
converts the scales at every step.

### Downloads

In our [1.75-bit Ternary MLX collection](https://huggingface.co/collections/netprojects/175-bit-ternary-mlx-6b280f204ebe9eb3b7331397):

| model | download, 2-bit -> packed |
|---|---|
| [Ternary-Bonsai-1.7B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-1.7B-mlx-1.75bit) | 0.48 -> 0.38 GB (-22%) |
| [Ternary-Bonsai-4B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-4B-mlx-1.75bit) | 1.13 -> 0.88 GB (-22%) |
| [Ternary-Bonsai-8B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-8B-mlx-1.75bit) | 2.30 -> 1.79 GB (-22%) |
| [Ternary-Bonsai-27B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-27B-mlx-1.75bit) | 8.49 -> 6.83 GB (-20%) |
| [Ternary-Bonsai-2-2B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-2-2B-mlx-1.75bit) | 1.20 -> 1.11 GB (-7%) |
| [Ternary-Bonsai-2-4B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-2-4B-mlx-1.75bit) | 1.87 -> 1.65 GB (-12%) |
| [Ternary-Bonsai-2-9B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-2-9B-mlx-1.75bit) | 3.46 -> 2.97 GB (-14%) |
| [Ternary-Bonsai-2-27B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-2-27B-mlx-1.75bit) | 8.60 -> 7.00 GB (-19%) |
| [Ternary-Bonsai-2.5-27B-mlx-1.75bit](https://huggingface.co/netprojects/Ternary-Bonsai-2.5-27B-mlx-1.75bit) | 8.60 -> 7.00 GB (-19%) |
| [Loyal-6GB-MLX-1.75bit](https://huggingface.co/netprojects/Loyal-6GB-MLX-1.75bit) | 8.34 -> 6.82 GB (-18%) |
| [BitNet-b1.58-2B-4T-MLX-1.75bit](https://huggingface.co/netprojects/BitNet-b1.58-2B-4T-MLX-1.75bit) | 1.18 -> 1.11 GB (-6%) |
| [Swift-Bonsai-2-27B-MLX-1.75bit](https://huggingface.co/netprojects/Swift-Bonsai-2-27B-MLX-1.75bit) | 8.60 -> 7.00 GB (-19%) |

The Bonsai 2, Bonsai 2.5 and Swift sizes include their vision towers. BitNet's own
checkpoint already stores 2 bits per weight with one scale per tensor, so its
packed layers shrink by 12% rather than 22%.

## Mixture of experts

In a mixture-of-experts model each token uses a few experts out of many, so the
expert layers are read a few small matrices at a time. The packed form of
mlx-lm's `QuantizedSwitchLinear` is `TritSwitchLinear`:

* **Decode**: a Metal kernel multiplies each (token, expert) pair straight from
  the packed weights (`small`) or from the 2-bit words (`fast`).
* **Prefill**: with many pairs, MLX's own `gather_qmm` does the product; in
  `small` mode the layer is unpacked to 2 bits on the fly for it.

Same machine and method as above:

| model | download, 2-bit -> packed | tok/s: 2-bit | small | fast | memory, GB: 2-bit | small | fast |
|---|---|---|---|---|---|---|---|
| [Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1.9bit](https://huggingface.co/netprojects/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1.9bit) | 10.24 -> 7.86 GB (-23%) | 65 | 215 | **233** | 16.8 | **11.7** | 15.2 |
| [Maple-Preview-MLX-1.64bit](https://huggingface.co/netprojects/Maple-Preview-MLX-1.64bit) | 5.31 -> 4.40 GB (-17%) | **362** | 321 | 352 | 7.8 | **6.1** | 7.3 |

The large difference on Nemotron is not a general gain over 2-bit. That model
stores its scales in another 16-bit format than it computes in, and stock MLX
converts the scales of all 128 experts at every step; our kernels read only the
experts a token needs. With its scales converted once by hand, stock 2-bit runs
at about 199 tok/s. On Maple, plain 2-bit is still the fastest. `small` reads
prompts about a quarter to a third slower than `stock` on these two models.

## Format

Per output row and group of G weights (G = 128 by default): G/5 rounded up
bytes, each holding 5 base-3 digits in the llama.cpp TQ1_0 byte code, laid
out "planar" (24 body bytes whose 5 digits map to 5 contiguous runs of
inputs, then 2 tail bytes) so a kernel lane reads 4 bytes and 5 aligned
vectors of activations. One fp16 scale per group (optional per-group bias).
G = 128: 1.625 bits of codes + 0.125 of scale = **1.75 bpw** (MLX 2-bit
g128 with scale and bias: 2.25). Models trained with groups of 64 come out at
**1.875 bpw** (2-bit: 2.5), and models with one scale per output row, such as
Maple, at **1.64 bpw**. The `config.json` of a packed model has a
`"trit"` section listing the packed layers.

## Tests

```bash
pip install -e ".[test]" && pytest
```

## Not a ternary model?

For models with normal weights, see [LayerFit](https://github.com/internet-projects/layerfit),
our recipe for compressing them for MLX and GGUF, down to 1.75 bits per weight.

## Related work

* [inductiveML/ternel](https://github.com/inductiveML/ternel) packs Ternary
  Bonsai 27B for MLX at 1.75 bits per weight as well
  ([model](https://huggingface.co/inductiveML/Ternary-Bonsai-27B-mlx-lossless-1.75bpw)),
  with its own layout and Metal kernels, loaded by plain mlx-lm through a
  shipped model file.
* llama.cpp `TQ1_0` and PrismML's `PTQ1_0` store ternary weights at about the
  same density for GGUF.
* [Jakevin/mlx-ternary](https://huggingface.co/Jakevin/mlx-ternary) keeps 2-bit codes without an offset, as our
  `fast` mode does.
* [FaizPalwala/mlx-ternary](https://github.com/FaizPalwala/mlx-ternary) packs
  5 trits per byte in padded 32-byte blocks (2.0 bits per weight), for
  Bonsai 27B.

## Citation

```bibtex
@techreport{michalas2026ternary,
  author      = {Michalas, Paraschos (Paris)},
  title       = {When Does Packing Ternary Weights Pay Off? Dense and Mixture-of-Experts Models on Apple Silicon},
  institution = {Internet Projects Ltd (NetProjects)},
  year        = {2026},
  publisher   = {Zenodo},
  doi         = {10.5281/zenodo.25680871},
  url         = {https://doi.org/10.5281/zenodo.25680871}
}
```

## Licence and credits

Apache-2.0. Built by Paris Michalas, [NetProjects](https://netprojects.com).
Ternary byte code from llama.cpp TQ1_0. Hadamard-rotated packs follow
PrismML's Bonsai format as implemented in mlx-lm / mlx-vlm.
