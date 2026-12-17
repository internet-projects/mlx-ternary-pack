"""Support for Hadamard-rotated ternary packs (PrismML Bonsai / Loyal style).

mlx-lm's `prism_hadamard_qwen35` stores each ternary layer as a 2-bit affine
`HadamardQuantizedLinear`: the input activations get a signed blockwise
Walsh-Hadamard rotation, then a 2-bit quantized matmul. Here the 2-bit
weights are swapped for T5 codes (lossless); the rotation stays the same.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .layers import TritLinear


class _Affine2(nn.Module):
    """Duck-typed view so TritLinear.from_quantized_linear accepts the layer."""

    def __init__(self, src):
        super().__init__()
        self.weight = src.weight
        self.scales = src.scales
        self.biases = src.biases
        self.group_size = src.group_size
        self.bits = src.bits
        self.mode = "affine"


class HadamardTritLinear(nn.Module):
    def __init__(self, block: int, signs, inner: TritLinear):
        super().__init__()
        self.block = block
        if block:
            self.signs = signs
        self.inner = inner
        self.freeze()

    def __call__(self, x):
        if self.block:
            from mlx_lm.models.prism_hadamard_qwen35 import hadamard_rotate

            x = hadamard_rotate(x, self.block, self.signs)
        return self.inner(x)


def is_hadamard_linear(mod) -> bool:
    return type(mod).__name__ == "HadamardQuantizedLinear"


def from_hadamard_linear(mod) -> HadamardTritLinear:
    inner = TritLinear.from_quantized_linear(_Affine2(mod))
    return HadamardTritLinear(mod.block, mod.signs if mod.block else None, inner)
