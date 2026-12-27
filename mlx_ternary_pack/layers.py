"""TritLinear: a drop-in nn.Linear replacement storing T5 ternary weights."""

from __future__ import annotations

import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import pack

# Up to this many input rows use the matrix-vector kernel; larger batches
# (prefill) dequantize to dense weights and use the regular matmul.
QMV_MAX_ROWS = 8
# "v4" is the default (best real-model decode, tr-05 vs tr-08). "v8": split activation tables for 1-2 tokens, group-aligned byte
# kernel for 3-6, transcode to stock 2-bit for 7+ (tr-07). Older: "v7" (same
# with unmerged tables), "v4", "v3", "v2", v1 "alu"/"luth"/"lutf".
DEFAULT_VARIANT = os.environ.get("TRIT_VARIANT", "v4")
# Planar kernel routing: up to P5_MAX_ROWS tokens use the matrix-vector kernel,
# more tokens transcode to stock 2-bit. P5_CFG maps a token count to a tuned
# kernels14.p5x_qmv setting [rows, simdgroups, tb, vec, wpl, lut]; counts not
# listed use kernels7.p5_qmv(rows=4). Both can be set from the environment
# (TRIT_P5_MAXROWS, TRIT_P5CFG as JSON) for tuning runs.
P5_MAX_ROWS = int(os.environ.get("TRIT_P5_MAXROWS", "4"))
# tr-14 (M5 Max, chained up->down): tuned settings win at 3 and 4 tokens
# (0.78x / 0.83x of stock 2-bit vs 0.85x / 0.97x before); 1-2 tokens keep p5_qmv.
_P5_DEFAULT = '{"3": [2, 4, 3, 0, 1, "tg"], "4": [2, 2, 4, 0, 1, "tg"]}'
# One token, symmetric weights: "fp5" computes the digits (kernels_v3), "table"
# looks them up (kernels7.p5_qmv). "auto" is what was faster in whole models on an
# M5 Max: fp5 with FP32 activations, table with 16-bit ones.
P5_ONE = os.environ.get("TRIT_P5_ONE", "auto")
FP5_CFG = __import__("json").loads(os.environ.get("TRIT_FP5_CFG", "[4, 4]"))  # rows, simdgroups
P5_CFG = {int(k): v for k, v in __import__("json").loads(os.environ.get("TRIT_P5CFG", _P5_DEFAULT)).items()}


def _metal() -> bool:
    try:
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    except Exception:
        return False


_POW3 = None


def dequantize_ref(codes, scales, biases, k, group_size, dtype=mx.float32):
    """Pure MLX-op dequantization (any device). Reference for the kernels."""
    global _POW3
    if _POW3 is None:
        _POW3 = mx.array([1, 3, 9, 27, 81], dtype=mx.uint16)
    n = codes.shape[0]
    ng = k // group_size
    b = pack.group_bytes(group_size)
    c = codes[:, : ng * b].astype(mx.uint16).reshape(n, ng, b, 1)
    t = (c * _POW3) & 0xFF
    d = ((t * 3) >> 8).astype(mx.float32).reshape(n, ng, b * 5)[:, :, :group_size]
    s = scales.astype(mx.float32)[..., None]
    if biases is None:
        w = (d - 1.0) * s
    else:
        w = d * s + biases.astype(mx.float32)[..., None]
    return w.reshape(n, k).astype(dtype)


_P5_IDX = {}


def dequantize_ref_p5(codes, scales, biases, k, group_size, dtype=mx.float32):
    """Pure MLX-op dequantization of the planar ("p5") layout."""
    global _POW3
    from . import planar

    if _POW3 is None:
        _POW3 = mx.array([1, 3, 9, 27, 81], dtype=mx.uint16)
    if group_size not in _P5_IDX:
        pos = planar._positions(group_size)
        inv = np.zeros(group_size, np.int32)
        for b in range(pos.shape[0]):
            for n_ in range(5):
                if pos[b, n_] >= 0:
                    inv[pos[b, n_]] = b * 5 + n_
        _P5_IDX[group_size] = mx.array(inv)
    bb, bt = planar.body_tail(group_size)
    n = codes.shape[0]
    ng = k // group_size
    body = codes[:, : ng * bb].reshape(n, ng, bb)
    tail = codes[:, ng * bb : ng * (bb + bt)].reshape(n, ng, bt)
    c = mx.concatenate([body, tail], axis=2).astype(mx.uint16)[..., None]
    t = (c * _POW3) & 0xFF
    d = ((t * 3) >> 8).astype(mx.float32).reshape(n, ng, (bb + bt) * 5)
    d = mx.take(d, _P5_IDX[group_size], axis=2)
    s = scales.astype(mx.float32)[..., None]
    if biases is None:
        w = (d - 1.0) * s
    else:
        w = d * s + biases.astype(mx.float32)[..., None]
    return w.reshape(n, k).astype(dtype)


# Layout for new conversions: "p5" (planar, tr-09: about 2-bit speed at 1-2
# tokens) or "t5" (original). Both use the same bytes per group.
DEFAULT_LAYOUT = os.environ.get("TRIT_LAYOUT", "p5")


class TritLinear(nn.Module):
    """y = x @ W.T + bias with W in the T5 ternary format.

    Parameters stored (and saved) under these names:
      trits   uint8 [out, row_bytes]   packed codes
      tscales [out, in // group_size]  per-group scales
      tbiases [out, in // group_size]  optional per-group affine offsets
      bias    [out]                    optional layer bias
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        bias: bool = False,
        group_size: int = 128,
        affine: bool = False,
        scale_dtype=mx.float16,
        layout: str = None,
    ):
        super().__init__()
        from . import planar

        self.input_dims = input_dims
        self.output_dims = output_dims
        self.group_size = group_size
        self.layout = layout or DEFAULT_LAYOUT
        if self.layout not in ("t5", "p5"):
            raise ValueError("layout must be 't5' or 'p5'")
        rb = (planar.row_bytes if self.layout == "p5" else pack.row_bytes)(input_dims, group_size)
        self.trits = mx.full((output_dims, rb), pack.ZERO_BYTE, dtype=mx.uint8)
        self.tscales = mx.zeros((output_dims, input_dims // group_size), dtype=scale_dtype)
        if affine:
            self.tbiases = mx.zeros_like(self.tscales)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=scale_dtype)
        self.freeze()

    # ----- construction -------------------------------------------------
    @classmethod
    def from_trits(cls, trits, scales, group_size=128, bias=None, biases=None, layout=None):
        """trits int [out, in] in {-1,0,1}; scales [out, in/G]."""
        from . import planar

        trits = np.asarray(trits)
        n, k = trits.shape
        scales = mx.array(scales) if not isinstance(scales, mx.array) else scales
        layer = cls(
            k,
            n,
            bias=bias is not None,
            group_size=group_size,
            affine=biases is not None,
            scale_dtype=scales.dtype,
            layout=layout,
        )
        packer = planar.pack_trits if layer.layout == "p5" else pack.pack_trits
        layer.trits = mx.array(packer(trits, group_size))
        layer.tscales = scales
        if biases is not None:
            layer.tbiases = mx.array(biases).astype(scales.dtype)
        if bias is not None:
            layer.bias = mx.array(bias)
        return layer

    @classmethod
    def from_quantized_linear(cls, ql: nn.QuantizedLinear, symmetric="auto"):
        """Lossless conversion of an affine 2-bit QuantizedLinear whose codes
        use only {0,1,2} (ternary checkpoints such as Bonsai MLX packs).

        symmetric: "auto" keeps no biases when every bias == -scale, True
        requires that, False always keeps the affine biases.
        """
        if getattr(ql, "mode", "affine") != "affine" or ql.bits != 2:
            raise ValueError("need an affine 2-bit QuantizedLinear")
        w = np.array(ql.weight.view(mx.uint32))  # [N, K/16]
        n = w.shape[0]
        shifts = (np.arange(16, dtype=np.uint32) * 2)[None, None, :]
        codes = ((w[:, :, None] >> shifts) & 3).reshape(n, -1).astype(np.int8)
        if (codes == 3).any():
            raise ValueError("2-bit codes include 3: not a ternary layer")
        k = codes.shape[1]
        g = ql.group_size
        scales = ql.scales
        qb = ql.biases
        sym_ok = bool(mx.all(qb == -scales).item()) if qb is not None else True
        if symmetric is True and not sym_ok:
            raise ValueError("biases are not -scale; layer is not symmetric ternary")
        use_bias = (symmetric is False) or (symmetric == "auto" and not sym_ok)
        bias = ql.bias if "bias" in ql else None
        return cls.from_trits(
            codes - 1,
            scales,
            group_size=g,
            bias=bias,
            biases=qb if use_bias else None,
        )

    @classmethod
    def from_bitlinear(cls, bl, group_size=128):
        """Lossless conversion of mlx-lm's BitLinear (BitNet b1.58: 4 trits per
        byte packed along the output axis, one scale per tensor)."""
        w = np.array(bl.weight)  # uint8 [ceil(out/4), in]
        p, k = w.shape
        n = bl.out_features
        if k % group_size:
            raise ValueError("in_features must be a multiple of group_size")
        codes = np.concatenate([(w >> (2 * i)) & 3 for i in range(4)], axis=0)[:n]
        if (codes == 3).any():
            raise ValueError("BitLinear codes include 3")
        ws = float(np.array(bl.weight_scale.astype(mx.float32)).reshape(-1)[0])
        scale = 1.0 / ws if bl.invert_weight_scales else ws
        sdt = bl.weight_scale.dtype if bl.weight_scale.dtype in (mx.float16, mx.bfloat16) else mx.float16
        scales = mx.full((n, k // group_size), scale, dtype=sdt)
        bias = bl.bias if getattr(bl, "bias", None) is not None else None
        return cls.from_trits(codes.astype(np.int8) - 1, scales, group_size=group_size, bias=bias)

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size=128, method="exact"):
        """From a float nn.Linear. method "exact" requires the weights to be
        exactly scale*{-1,0,1} per group; "absmean" ternarises (lossy)."""
        w = np.array(lin.weight.astype(mx.float32))
        if method == "exact":
            t, s = pack.exact_ternary(w, group_size)
        elif method == "absmean":
            t, s = pack.quantize_absmean(w, group_size)
        else:
            raise ValueError(method)
        bias = lin.bias if "bias" in lin else None
        return cls.from_trits(t, mx.array(s).astype(mx.float16), group_size, bias=bias)

    # ----- compute ------------------------------------------------------
    def dequantize(self, dtype=mx.float16):
        biases = self.get("tbiases")
        if self.layout == "p5":
            return dequantize_ref_p5(
                self.trits, self.tscales, biases, self.input_dims, self.group_size, dtype
            )
        if _metal():
            from . import kernels

            return kernels.dequantize(
                self.trits, self.tscales, biases, self.input_dims, self.group_size, dtype
            )
        return dequantize_ref(
            self.trits, self.tscales, biases, self.input_dims, self.group_size, dtype
        )

    def __call__(self, x):
        shape = x.shape
        x2 = x.reshape(-1, self.input_dims)
        rows = x2.shape[0]
        biases = self.get("tbiases")
        if self.layout == "p5":
            y = self._call_p5(x2, rows, biases)
        elif _metal() and DEFAULT_VARIANT in ("v7", "v8"):
            y = self._call_v8(x2, rows, biases)
        elif (
            _metal()
            and DEFAULT_VARIANT == "v4"
            and rows >= 5
            and self.group_size in (32, 64, 128)
        ):
            # tr-07: from 5 tokens, transcoding to stock 2-bit beats the byte kernel.
            from . import kernels7

            y = kernels7.qmm_via_q2_tab(
                x2, self.trits, self.tscales, biases, self.input_dims, self.group_size
            )
        elif _metal() and rows <= QMV_MAX_ROWS:
            from . import kernels

            if DEFAULT_VARIANT == "v4":
                # tr-04 (M5 Max): 8 rows per simdgroup for 1 and 3-8 tokens,
                # 4 rows for 2 tokens.
                y = kernels.qmv_bytes(
                    x2,
                    self.trits,
                    self.tscales,
                    biases,
                    self.input_dims,
                    self.group_size,
                    rows=4 if rows == 2 else 8,
                )
            elif DEFAULT_VARIANT == "v3":
                if rows == 1 and self.group_size >= 32:
                    y = kernels.qmv_xt(
                        x2, self.trits, self.tscales, biases, self.input_dims, self.group_size
                    )
                else:
                    y = kernels.qmv_multi(
                        x2, self.trits, self.tscales, biases, self.input_dims, self.group_size
                    )
            elif DEFAULT_VARIANT == "v2":
                y = kernels.qmv2(
                    x2, self.trits, self.tscales, biases, self.input_dims, self.group_size
                )
            else:
                y = kernels.qmv(
                    x2,
                    self.trits,
                    self.tscales,
                    biases,
                    self.input_dims,
                    self.group_size,
                    DEFAULT_VARIANT,
                )
        elif _metal() and self.group_size in (32, 64, 128):
            from . import kernels7

            y = kernels7.qmm_via_q2_tab(
                x2, self.trits, self.tscales, biases, self.input_dims, self.group_size
            )
        else:
            w = self.dequantize(x.dtype)
            y = x2 @ w.T
        if "bias" in self:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.output_dims)

    def _call_p5(self, x2, rows, biases):
        k, g = self.input_dims, self.group_size
        if _metal():
            from . import kernels7

            one = P5_ONE if P5_ONE != "auto" else "fp5" if x2.dtype == mx.float32 else "table"
            if rows == 1 and biases is None and one == "fp5":
                from . import kernels_v3

                r, sgs = FP5_CFG
                return kernels_v3.fp5_qmv(x2, self.trits, self.tscales, k, g, rows=r, simdgroups=sgs)
            if rows <= P5_MAX_ROWS:
                cfg = P5_CFG.get(rows)
                if cfg is not None:
                    from . import kernels14

                    r, sgs, tb, vec, wpl, lut = cfg
                    return kernels14.p5x_qmv(x2, self.trits, self.tscales, biases, k, g, rows=r,
                                             simdgroups=sgs, tb=tb, vec=bool(vec), wpl=wpl, lut=lut)
                if rows <= 4:
                    # tr-09 chained timing: rows=4 per simdgroup is best at 1-4 tokens.
                    return kernels7.p5_qmv(x2, self.trits, self.tscales, biases, k, g, rows=4)
            if g in (32, 64, 128):
                return kernels7.p5_qmm_via_q2(x2, self.trits, self.tscales, biases, k, g)
        w = self.dequantize(x2.dtype)
        return x2 @ w.T

    def _call_v8(self, x2, rows, biases):
        from . import kernels, kernels7

        k, g = self.input_dims, self.group_size
        q2_ok = g in (32, 64, 128)
        if rows >= 7 and q2_ok:
            return kernels7.qmm_via_q2_tab(x2, self.trits, self.tscales, biases, k, g)
        if rows > 8:
            w = self.dequantize(x2.dtype)
            return x2 @ w.T
        table = rows == 1 or (rows == 2 and k <= 8192)
        if table:
            if DEFAULT_VARIANT == "v8":
                return kernels7.gt27m_qmv(x2, self.trits, self.tscales, biases, k, g)
            return kernels7.gt27_qmv(x2, self.trits, self.tscales, biases, k, g)
        if rows == 2:
            return kernels7.qg_qmv(x2, self.trits, self.tscales, biases, k, g, rows=4)
        return kernels7.qg_qmv(x2, self.trits, self.tscales, biases, k, g, rows=2)

    def _q2_words(self):
        """The weights as MLX 2-bit words, uint32 [out, in / 16]."""
        g = self.group_size
        if g not in (32, 64, 128):
            raise ValueError("MLX 2-bit needs group_size 32, 64 or 128")
        if _metal():
            from . import kernels7

            if self.layout == "p5":
                wq = kernels7.p5_to_q2(self.trits, self.input_dims, g)
            else:
                wq = kernels7.to_q2_tab(self.trits, self.input_dims, g)
        else:
            from . import planar

            unpack = planar.unpack_trits if self.layout == "p5" else pack.unpack_trits
            d = unpack(np.array(self.trits), self.input_dims, g) + 1
            d = d.astype(np.uint32).reshape(self.output_dims, -1, 16)
            wq = mx.array((d << (np.arange(16, dtype=np.uint32) * 2)).sum(-1).astype(np.uint32))
        return wq

    def to_fast(self):
        """The layer for "fast" mode (stock 2-bit when it has offsets of its own)."""
        from .fast import FastLinear

        if "tbiases" in self:
            return self.to_quantized_linear()
        return FastLinear(self._q2_words(), self.tscales, self.group_size, self.get("bias"))

    def to_quantized_linear(self) -> nn.QuantizedLinear:
        """Lossless conversion to a stock MLX affine 2-bit QuantizedLinear ("stock" mode)."""
        g = self.group_size
        wq = self._q2_words()
        ql = nn.QuantizedLinear(
            self.input_dims, self.output_dims, bias="bias" in self, group_size=g, bits=2
        )
        ql.weight = wq
        ql.scales = self.tscales
        ql.biases = self.tbiases if "tbiases" in self else -self.tscales
        if "bias" in self:
            ql.bias = self.bias
        return ql

    def _extra_repr(self):
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
            f"group_size={self.group_size}, affine={'tbiases' in self}, layout={self.layout}"
        )

    @property
    def bits_per_weight(self) -> float:
        nbytes = self.trits.nbytes + self.tscales.nbytes
        if "tbiases" in self:
            nbytes += self.tbiases.nbytes
        return 8 * nbytes / (self.input_dims * self.output_dims)


class TritEmbedding(TritLinear):
    """Token embedding with T5 ternary rows (vocab x dims), same tensors as
    TritLinear (trits, tscales, optional tbiases). __call__ gathers and
    unpacks only the requested rows; as_linear() is the tied output head and
    runs the TritLinear kernels."""

    def __init__(self, num_embeddings, dims, group_size=128, affine=False, scale_dtype=mx.float16, layout=None):
        super().__init__(dims, num_embeddings, bias=False, group_size=group_size,
                         affine=affine, scale_dtype=scale_dtype, layout=layout)

    @property
    def num_embeddings(self):
        return self.output_dims

    @property
    def dims(self):
        return self.input_dims

    @classmethod
    def from_quantized_embedding(cls, qe, symmetric="auto"):
        """Lossless from an affine 2-bit QuantizedEmbedding with codes in {0,1,2}."""
        tl = TritLinear.from_quantized_linear(qe, symmetric=symmetric)
        e = cls(tl.output_dims, tl.input_dims, group_size=tl.group_size,
                affine="tbiases" in tl, scale_dtype=tl.tscales.dtype, layout=tl.layout)
        e.trits, e.tscales = tl.trits, tl.tscales
        if "tbiases" in tl:
            e.tbiases = tl.tbiases
        return e

    def __call__(self, ids):
        shape = ids.shape
        flat = ids.reshape(-1)
        codes = mx.take(self.trits, flat, axis=0)
        scales = mx.take(self.tscales, flat, axis=0)
        biases = self.get("tbiases")
        if biases is not None:
            biases = mx.take(biases, flat, axis=0)
        deq = dequantize_ref_p5 if self.layout == "p5" else dequantize_ref
        w = deq(codes, scales, biases, self.input_dims, self.group_size, self.tscales.dtype)
        return w.reshape(*shape, self.input_dims)

    def as_linear(self, x):
        return TritLinear.__call__(self, x)

    def to_fast(self):
        from .fast import FastEmbedding

        if "tbiases" in self:
            return self.to_quantized_embedding()
        return FastEmbedding(self._q2_words(), self.tscales, self.group_size)

    def to_quantized_embedding(self) -> nn.QuantizedEmbedding:
        ql = self.to_quantized_linear()
        qe = nn.QuantizedEmbedding(self.output_dims, self.input_dims, group_size=self.group_size, bits=2)
        qe.weight, qe.scales, qe.biases = ql.weight, ql.scales, ql.biases
        return qe

    def _extra_repr(self):
        return f"{self.num_embeddings}, {self.dims}, group_size={self.group_size}, layout={self.layout}"
