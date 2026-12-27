"""Fuse sibling projections that read the same input (gate+up, q/k/v, ...).

After `fuse_siblings(model)`, the first sibling called with an input runs one
kernel over the concatenated rows of all siblings; the others get their slice
of that result when they are called with the same input object. One kernel
instead of 2-3 means fewer launches and x is read once (and, for Hadamard
packs, rotated once).

Works for TritLinear (small mode), FastLinear (fast mode), nn.QuantizedLinear
(stock mode) and the Hadamard wrapper of small mode. A fused model is for inference only: do not save it.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .fast import FastLinear
from .layers import TritLinear

GROUPS = [
    ("gate_proj", "up_proj"),
    ("q_proj", "k_proj", "v_proj"),
    ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
    ("w1", "w3"),
]


def _unwrap(mod):
    """(hadamard block or 0, signs or None, inner linear) or None if unsupported."""
    if type(mod).__name__ in ("HadamardTritLinear", "HadamardQuantizedLinear"):
        if type(mod).__name__ == "HadamardQuantizedLinear":
            return None  # stock 2-bit Hadamard layers: leave alone
        block = mod.block
        return block, (mod.signs if block else None), mod.inner
    if type(mod) is FastLinear or isinstance(mod, (TritLinear, nn.QuantizedLinear)):
        return 0, None, mod
    return None


def _sig(lin):
    if isinstance(lin, TritLinear):
        return ("trit", lin.input_dims, lin.group_size, lin.layout, "tbiases" in lin, lin.tscales.dtype)
    if isinstance(lin, FastLinear):
        return ("fast", lin.input_dims, lin.group_size, lin.scales.shape[-1], lin.scales.dtype)
    return ("q", lin.weight.shape[1], lin.group_size, lin.bits, getattr(lin, "mode", "affine"),
            "biases" in lin, lin.scales.dtype)


def _out_dims(lin):
    return lin.output_dims if isinstance(lin, TritLinear) else lin.weight.shape[0]


def _concat(lins):
    first = lins[0]
    has_bias = any("bias" in l for l in lins)

    def bias_of(l):
        if "bias" in l:
            return l.bias
        return mx.zeros((_out_dims(l),), dtype=(l.tscales if isinstance(l, TritLinear) else l.scales).dtype)

    if isinstance(first, TritLinear):
        out = sum(l.output_dims for l in lins)
        new = TritLinear(first.input_dims, out, bias=has_bias, group_size=first.group_size,
                         affine="tbiases" in first, scale_dtype=first.tscales.dtype, layout=first.layout)
        new.trits = mx.concatenate([l.trits for l in lins])
        new.tscales = mx.concatenate([l.tscales for l in lins])
        if "tbiases" in first:
            new.tbiases = mx.concatenate([l.tbiases for l in lins])
    elif isinstance(first, FastLinear):
        new = FastLinear(mx.concatenate([l.weight for l in lins]), mx.concatenate([l.scales for l in lins]), first.group_size)
    else:
        out = sum(l.weight.shape[0] for l in lins)
        k = first.weight.shape[1] * 32 // first.bits
        kw = dict(bias=has_bias, group_size=first.group_size, bits=first.bits)
        if hasattr(first, "mode"):
            kw["mode"] = first.mode
        new = nn.QuantizedLinear(k, out, **kw)
        new.weight = mx.concatenate([l.weight for l in lins])
        new.scales = mx.concatenate([l.scales for l in lins])
        if "biases" in first:
            new.biases = mx.concatenate([l.biases for l in lins])
    if has_bias:
        new.bias = mx.concatenate([bias_of(l) for l in lins])
    new.freeze()
    return new


class FusedCore(nn.Module):
    def __init__(self, lin, block, signs, splits):
        super().__init__()
        self.lin = lin
        self.block = block
        if block:
            self.signs = signs
        object.__setattr__(self, "_splits", list(splits))  # [(start, end)]
        object.__setattr__(self, "_x", None)
        object.__setattr__(self, "_y", None)
        object.__setattr__(self, "_used", set())
        self.freeze()

    def fetch(self, x, idx):
        if self._x is not x or idx in self._used:
            xin = x
            if self.block:
                from mlx_lm.models.prism_hadamard_qwen35 import hadamard_rotate

                xin = hadamard_rotate(x, self.block, self.signs)
            object.__setattr__(self, "_y", self.lin(xin))
            object.__setattr__(self, "_x", x)
            object.__setattr__(self, "_used", set())
        self._used.add(idx)
        s, e = self._splits[idx]
        y = self._y[..., s:e]
        if len(self._used) == len(self._splits):
            object.__setattr__(self, "_x", None)
            object.__setattr__(self, "_y", None)
        return y


class FusedSlice(nn.Module):
    """Stands in for one sibling; the leader (idx 0) owns the core's weights."""

    def __init__(self, core, idx, output_dims):
        super().__init__()
        if idx == 0:
            self.core = core
        object.__setattr__(self, "_core", core)
        object.__setattr__(self, "_idx", idx)
        self.output_dims = output_dims

    def __call__(self, x):
        return self._core.fetch(x, self._idx)


def fuse_siblings(model, groups=GROUPS, verbose=False):
    """Replace compatible sibling projections with fused slices. Returns count of groups fused."""
    fused = 0
    for _, parent in list(model.named_modules()):
        for names in groups:
            present = [n for n in names if n in parent and isinstance(parent[n], nn.Module)]
            if len(present) < 2:
                continue
            info = {n: _unwrap(parent[n]) for n in present}
            # Largest compatible set, keeping the declared order.
            buckets = {}
            for n in present:
                if info[n] is None:
                    continue
                block, signs, lin = info[n]
                key = (block, _sig(lin))
                buckets.setdefault(key, []).append(n)
            for (block, _), members in buckets.items():
                if len(members) < 2:
                    continue
                if block:
                    s0 = info[members[0]][1]
                    if not all(bool(mx.array_equal(info[m][1], s0).item()) for m in members[1:]):
                        continue
                lins = [info[m][2] for m in members]
                splits, off = [], 0
                for l in lins:
                    d = _out_dims(l)
                    splits.append((off, off + d))
                    off += d
                core = FusedCore(_concat(lins), block, info[members[0]][1] if block else None, splits)
                mx.eval(core.parameters())
                for i, m in enumerate(members):
                    setattr(parent, m, FusedSlice(core, i, splits[i][1] - splits[i][0]))
                fused += 1
    if verbose:
        print(f"[mlx_ternary_pack] fused {fused} sibling groups")
    return fused
