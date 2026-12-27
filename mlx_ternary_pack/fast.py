"""Layers of "fast" mode: the weights as MLX 2-bit words, without offsets.

A stock MLX 2-bit layer stores a scale and an offset for every group. In a
ternary layer the offset is always -scale, so these layers keep the scale
only (2.125 bits per weight in groups of 128 instead of 2.25). One to four
tokens at a time, as in decoding, run on the q2 kernel of kernels_v3; longer
inputs, as in prompts, run on MLX's own 2-bit kernels, from the same array.

The kernel converts a scale when it reads it. MLX's kernels instead convert
the whole array at every call when a model stores its scales in another type
than its activations, which is slow for expert layers: all experts are
converted, although a token uses a few.
"""

from __future__ import annotations

import json
import math
import os

import mlx.core as mx
import mlx.nn as nn

# tokens -> [rows, simdgroups, chunk] of kernels_v3.q2_qmv; other counts run on
# MLX's kernel. Expert layers: [rows, simdgroups, chunk] and the largest number
# of (token, expert) pairs, counted per expert of the layer: with more tokens for
# each expert, MLX's kernel for sorted experts wins (M5 Max: 64 experts, between
# 2 and 4; 128 experts, above 3). The environment variables are for tuning runs.
Q2_CFG = {int(k): v for k, v in json.loads(os.environ.get(
    "TRIT_Q2_CFG", '{"1": [2, 4, 32], "2": [4, 4, 16], "3": [4, 2, 16], "4": [4, 2, 8]}')).items()}
Q2_MOE_CFG = json.loads(os.environ.get("TRIT_Q2_MOE_CFG", "[2, 4, 16]"))
Q2_MOE_MAX_PER_EXPERT = float(os.environ.get("TRIT_Q2_MOE_MAX_PER_EXPERT", "3"))


def _metal() -> bool:
    from .layers import _metal as m

    return m()


class FastLinear(nn.Module):
    """y = x @ W.T + bias, W in MLX 2-bit words (codes 0, 1, 2) times a scale per group.

      weight uint32 [out, in / 16]
      scales [out, in / group_size]
      bias   [out]  optional
    """

    def __init__(self, weight, scales, group_size, bias=None):
        super().__init__()
        self.weight, self.scales, self.group_size = weight, scales, group_size
        if bias is not None:
            self.bias = bias
        self.freeze()

    @property
    def input_dims(self):
        return self.weight.shape[-1] * 16

    @property
    def output_dims(self):
        return self.weight.shape[-2]

    def _matmul(self, x):
        k, n = self.input_dims, self.output_dims
        cfg = Q2_CFG.get(x.size // k) if _metal() else None
        if cfg is not None:
            from . import kernels_v3

            r, sgs, chunk = cfg
            y = kernels_v3.q2_qmv(x.reshape(-1, k), self.weight, self.scales, k, self.group_size,
                                  rows=r, simdgroups=sgs, chunk=chunk)
            return y.reshape(*x.shape[:-1], n)
        s = self.scales.astype(x.dtype)
        return mx.quantized_matmul(x, self.weight, s, -s, transpose=True, group_size=self.group_size, bits=2)

    def __call__(self, x):
        y = self._matmul(x)
        return y + self.bias if "bias" in self else y

    def _extra_repr(self):
        return f"input_dims={self.input_dims}, output_dims={self.output_dims}, group_size={self.group_size}"


class FastEmbedding(FastLinear):
    """Token embedding in the same form; as_linear() is the tied output head."""

    def __call__(self, ids):
        s = self.scales[ids]
        return mx.dequantize(self.weight[ids], s, -s, group_size=self.group_size, bits=2)

    def as_linear(self, x):
        return self._matmul(x)


class FastSwitchLinear(nn.Module):
    """All experts of one projection: weight uint32 [experts, out, in / 16],
    scales [experts, out, in / group_size] or [experts, out, 1]."""

    def __init__(self, weight, scales, group_size, bias=None):
        super().__init__()
        self.weight, self.scales, self.group_size = weight, scales, group_size
        if bias is not None:
            self.bias = bias
        self.freeze()

    def __call__(self, x, indices, sorted_indices=False):
        k, n = self.weight.shape[-1] * 16, self.weight.shape[-2]
        batch = mx.broadcast_shapes(x.shape[:-2], indices.shape)
        if _metal() and x.shape[-2] == 1 and math.prod(batch) <= Q2_MOE_MAX_PER_EXPERT * self.weight.shape[0]:
            from . import kernels_v3

            r, sgs, chunk = Q2_MOE_CFG
            y = kernels_v3.q2_gather_qmv(rows_for(x, batch), self.weight, self.scales, mx.broadcast_to(indices, batch), k,
                                         self.group_size, rows=r, simdgroups=sgs, chunk=chunk).reshape(*batch, 1, n)
        else:
            s = self.scales.astype(x.dtype)
            if s.shape[-1] != k // self.group_size:
                s = mx.contiguous(mx.broadcast_to(s, (*s.shape[:2], k // self.group_size)))
            y = mx.gather_qmm(x, self.weight, s, -s, rhs_indices=indices, transpose=True,
                              group_size=self.group_size, bits=2, sorted_indices=sorted_indices)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[indices], -2)
        return y

    def _extra_repr(self):
        e, n, w = self.weight.shape
        return f"input_dims={w * 16}, output_dims={n}, num_experts={e}, group_size={self.group_size}"


def rows_for(x, batch):
    """x [..., 1, K] as [M, K] for the gather kernels, which give each row of x
    the same number of consecutive products."""
    k, xb, full = x.shape[-1], x.shape[:-2], tuple(batch)
    xb = (1,) * (len(batch) - len(xb)) + tuple(xb)
    while xb and xb[-1] == 1:
        xb, batch = xb[:-1], batch[:-1]
    if xb != tuple(batch):  # some other broadcast
        x = mx.contiguous(mx.broadcast_to(x, (*full, 1, k)))
    return x.reshape(-1, k)
