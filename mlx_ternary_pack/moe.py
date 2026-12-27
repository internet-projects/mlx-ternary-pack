"""Packed mixture-of-experts layers.

TritSwitchLinear replaces mlx-lm's (and mlx-vlm's) 2-bit QuantizedSwitchLinear:
all experts of one projection in one tensor, [experts, out, in]. It keeps the
call signature (x, indices, sorted_indices), so SwitchGLU, SwitchMLP and
models with their own expert blocks use it unchanged.

Few (token, expert) pairs, as in decoding, run on the gather kernel straight
from the packed weights. Many pairs, as in prefill, transcode the layer to
stock 2-bit on the fly and use MLX's own gather_qmm, which groups the tokens
of one expert.
"""

from __future__ import annotations

import json
import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import pack, planar

# Up to this many (token, expert) pairs run on the gather kernel; for more, the
# layer is unpacked to 2 bits first.
MOE_MAX_PAIRS = int(os.environ.get("TRIT_MOE_MAXPAIRS", "384"))
FP5_MOE_CFG = json.loads(os.environ.get("TRIT_FP5_MOE_CFG", "[4, 2]"))  # rows, simdgroups of kernels_v3


def is_switch_linear(mod) -> bool:
    return type(mod).__name__ == "QuantizedSwitchLinear"


def _metal() -> bool:
    from .layers import _metal as m

    return m()


_PACK_IDX: dict = {}


def pack_q2(weight, k, group_size):
    """MLX 2-bit words uint32 [n, K/16] -> planar codes uint8 [n, row_bytes].

    MLX ops only, so it runs on the GPU. Raises ValueError when a code is 3."""
    if group_size not in _PACK_IDX:
        pos = planar._positions(group_size)
        _PACK_IDX[group_size] = mx.array(np.where(pos < 0, group_size, pos).reshape(-1).astype(np.int32))
    n = weight.shape[0]
    ng = k // group_size
    bb, bt = planar.body_tail(group_size)
    d = ((weight[..., None] >> mx.arange(0, 32, 2, dtype=mx.uint32)) & 3).astype(mx.uint8)
    d = d.reshape(n * ng, group_size)
    d = mx.concatenate([d, mx.ones((n * ng, 1), mx.uint8)], axis=1)  # pad digit
    d5 = mx.take(d, _PACK_IDX[group_size], axis=1).reshape(n, ng, bb + bt, 5).astype(mx.uint16)
    v = (((d5[..., 0] * 3 + d5[..., 1]) * 3 + d5[..., 2]) * 3 + d5[..., 3]) * 3 + d5[..., 4]
    c = ((v * 256 + 242) // 243).astype(mx.uint8)
    parts = [c[:, :, :bb].reshape(n, ng * bb), c[:, :, bb:].reshape(n, ng * bt)]
    rb = planar.row_bytes(k, group_size)
    if rb > ng * (bb + bt):
        parts.append(mx.full((n, rb - ng * (bb + bt)), pack.ZERO_BYTE, dtype=mx.uint8))
    out = mx.concatenate(parts, axis=1)
    bad = mx.any(d == 3)
    mx.eval(out, bad)
    if bad.item():
        raise ValueError("2-bit codes include 3: not a ternary layer")
    return out


class TritSwitchLinear(nn.Module):
    """y = x @ W[expert].T with all experts in the T5 ternary format.

      trits   uint8 [experts, out, row_bytes]
      tscales [experts, out, in // group_size], or [experts, out, 1] when the
              model has one scale per output row
      bias    [experts, out]  optional
    """

    def __init__(self, input_dims, output_dims, num_experts, bias=False, group_size=128,
                 row_scale=False, scale_dtype=mx.float16):
        super().__init__()
        self.group_size = group_size
        self.layout = "p5"
        self.input_dims, self.output_dims, self.num_experts = input_dims, output_dims, num_experts
        self.trits = mx.full((num_experts, output_dims, planar.row_bytes(input_dims, group_size)),
                             pack.ZERO_BYTE, dtype=mx.uint8)
        self.tscales = mx.zeros((num_experts, output_dims, 1 if row_scale else input_dims // group_size),
                                dtype=scale_dtype)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims), dtype=scale_dtype)
        self.freeze()

    @classmethod
    def from_quantized_switch(cls, qs, chunk=16):
        """Lossless from an affine 2-bit QuantizedSwitchLinear whose codes use
        only {0, 1, 2} and whose biases are exactly -scale."""
        if getattr(qs, "mode", "affine") != "affine" or qs.bits != 2:
            raise ValueError("need an affine 2-bit QuantizedSwitchLinear")
        if qs.get("biases") is None or not mx.all(qs.biases == -qs.scales).item():
            raise ValueError("biases are not -scale; layer is not symmetric ternary")
        e, n, words = qs.weight.shape
        k, g = words * 16, qs.group_size
        codes = [pack_q2(qs.weight[i : i + chunk].reshape(-1, words), k, g).reshape(-1, n, planar.row_bytes(k, g))
                 for i in range(0, e, chunk)]
        row = k // g > 1 and mx.all(qs.scales == qs.scales[..., :1]).item()
        t = cls(k, n, e, bias="bias" in qs, group_size=g, row_scale=row, scale_dtype=qs.scales.dtype)
        t.trits = mx.concatenate(codes, axis=0)
        t.tscales = mx.contiguous(qs.scales[..., :1]) if row else qs.scales
        if "bias" in qs:
            t.bias = qs.bias
        return t

    @property
    def row_scale(self):
        return self.tscales.shape[-1] == 1 and self.input_dims > self.group_size

    def group_scales(self):
        ng = self.input_dims // self.group_size
        if self.tscales.shape[-1] == ng:
            return self.tscales
        return mx.contiguous(mx.broadcast_to(self.tscales, (*self.tscales.shape[:2], ng)))

    def dequantize(self, dtype=mx.float32):
        """[experts, out, in], MLX ops only (reference for the kernels)."""
        from .layers import dequantize_ref_p5

        e, n, rb = self.trits.shape
        w = dequantize_ref_p5(self.trits.reshape(e * n, rb), self.group_scales().reshape(e * n, -1),
                              None, self.input_dims, self.group_size, dtype)
        return w.reshape(e, n, self.input_dims)

    def _q2_words(self):
        e, n, rb = self.trits.shape
        if _metal():
            from . import kernels7

            wq = kernels7.p5_to_q2(self.trits.reshape(e * n, rb), self.input_dims, self.group_size)
        else:
            d = planar.unpack_trits(np.array(self.trits).reshape(e * n, rb), self.input_dims, self.group_size) + 1
            d = d.astype(np.uint32).reshape(e * n, -1, 16)
            wq = mx.array((d << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32))
        return wq.reshape(e, n, self.input_dims // 16)

    def __call__(self, x, indices, sorted_indices=False):
        batch = mx.broadcast_shapes(x.shape[:-2], indices.shape)
        if not _metal():
            # MLX's CPU gather_mm knows float32 only
            y = mx.gather_mm(x.astype(mx.float32), self.dequantize().swapaxes(-1, -2), rhs_indices=indices,
                             sorted_indices=sorted_indices).astype(x.dtype)
        elif x.shape[-2] == 1 and math.prod(batch) <= MOE_MAX_PAIRS:
            from . import kernels_v3
            from .fast import rows_for

            r, sgs = FP5_MOE_CFG
            y = kernels_v3.fp5_gather_qmv(rows_for(x, batch), self.trits, self.tscales, mx.broadcast_to(indices, batch),
                                          self.input_dims, self.group_size, rows=r, simdgroups=sgs)
            y = y.reshape(*batch, 1, self.output_dims)
        else:
            s = self.group_scales().astype(x.dtype)
            y = mx.gather_qmm(x, self._q2_words(), s, -s, rhs_indices=indices, transpose=True,
                              group_size=self.group_size, bits=2, sorted_indices=sorted_indices)
        if "bias" in self:
            y = y + mx.expand_dims(self.bias[indices], -2)
        return y

    def to_fast(self):
        """The layer for "fast" mode."""
        from .fast import FastSwitchLinear

        return FastSwitchLinear(self._q2_words(), self.tscales, self.group_size, self.get("bias"))

    def to_quantized_switch(self):
        """Lossless conversion to a stock MLX 2-bit QuantizedSwitchLinear ("stock" mode)."""
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear

        q = QuantizedSwitchLinear(self.group_size, 1, 1, bias=False, group_size=self.group_size, bits=2)
        q.weight = self._q2_words()
        q.scales = self.group_scales()
        q.biases = -q.scales
        if "bias" in self:
            q.bias = self.bias
        q.freeze()
        return q

    def _extra_repr(self):
        return (f"input_dims={self.input_dims}, output_dims={self.output_dims}, num_experts={self.num_experts}, "
                f"group_size={self.group_size}, row_scale={self.row_scale}, layout={self.layout}")

    @property
    def bits_per_weight(self) -> float:
        return 8 * (self.trits.nbytes + self.tscales.nbytes) / (self.input_dims * self.output_dims * self.num_experts)
