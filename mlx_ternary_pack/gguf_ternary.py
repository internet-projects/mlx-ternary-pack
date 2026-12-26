"""Read ternary GGUF tensors (TQ1_0, PTQ1_0, TQ2_0, PQ2_0) into trits + scales.

Pure numpy, mirrors ggml-quants.c (PTQ1_0 and PQ2_0: the PrismML fork's). Use it to move a ternary GGUF tensor into
the T5 format without going through floats:

    trits, scales, g = decode_tensor(raw_bytes, k, "TQ1_0")
    layer = TritLinear.from_trits(trits, scales, group_size=g)
"""

from __future__ import annotations

import numpy as np

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)

# name: (weights per block, bytes per block)
BLOCKS = {
    "TQ1_0": (256, 54),   # qs[48] qh[4] d
    "PTQ1_0": (128, 28),  # qs[24] qh[2] d
    "TQ2_0": (256, 66),   # qs[64] d
    "PQ2_0": (128, 34),   # d qs[32]
}


def _digits(b: np.ndarray, n: int) -> np.ndarray:
    q = (b.astype(np.uint16) * _POW3[n]) & 0xFF
    return ((q * 3) >> 8).astype(np.int8)


def _decode_tq1_like(blocks: np.ndarray, qk: int, stages) -> np.ndarray:
    nqs = (qk - 4 * qk // 64) // 5
    nqh = qk // 64
    qs = blocks[:, :nqs]
    qh = blocks[:, nqs : nqs + nqh]
    out = []
    j = 0
    for c in stages:
        while j + c <= nqs:
            for n in range(5):
                out.append(_digits(qs[:, j : j + c], n))
            j += c
    for n in range(4):
        out.append(_digits(qh, n))
    d = np.concatenate(out, axis=1)
    assert d.shape[1] == qk
    return d - 1


def decode_blocks(raw: np.ndarray, qtype: str):
    """raw uint8 [n_blocks, block_bytes] -> (trits int8 [n_blocks, qk], d fp16 [n_blocks])."""
    qk, bb = BLOCKS[qtype]
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, bb)
    at = 0 if qtype == "PQ2_0" else bb - 2
    d = blocks[:, at : at + 2].copy().view(np.float16).reshape(-1)
    if qtype == "TQ1_0":
        t = _decode_tq1_like(blocks, 256, (32, 16))
    elif qtype == "PTQ1_0":
        t = _decode_tq1_like(blocks, 128, (32, 16, 8))
    elif qtype == "TQ2_0":
        qs = blocks[:, :64]
        parts = []
        for j in (0, 32):
            for l in range(4):
                parts.append(((qs[:, j : j + 32] >> (2 * l)) & 3).astype(np.int8))
        t = np.concatenate(parts, axis=1) - 1
    elif qtype == "PQ2_0":
        q = (blocks[:, 2:, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
        if (q == 3).any():
            raise ValueError("PQ2_0 codes include 3: not a ternary tensor")
        t = q.astype(np.int8).reshape(-1, qk) - 1
    else:
        raise ValueError(qtype)
    return t, d


def decode_tensor(raw: np.ndarray, k: int, qtype: str):
    """Raw tensor bytes with rows of k weights -> (trits [N,k], scales fp16 [N,k/qk], qk)."""
    qk, bb = BLOCKS[qtype]
    if k % qk:
        raise ValueError(f"row length {k} not a multiple of {qk}")
    t, d = decode_blocks(raw, qtype)
    n = t.shape[0] * qk // k
    return t.reshape(n, k), d.reshape(n, k // qk), qk


def encode_tq1_0(trits: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Inverse of decode for TQ1_0 (used by the tests)."""
    t = np.asarray(trits, np.int16).reshape(-1, 256) + 1
    nb = t.shape[0]
    out = np.zeros((nb, 54), np.uint8)

    def enc(cols):  # list of 5 (or 4) [nb, c] digit arrays, most significant first
        q = np.zeros_like(cols[0], dtype=np.uint16)
        for c in cols:
            q = q * 3 + c
        if len(cols) == 4:
            q = q * 3
        return ((q * 256 + 242) // 243).astype(np.uint8)

    out[:, 0:32] = enc([t[:, n * 32 : n * 32 + 32] for n in range(5)])
    out[:, 32:48] = enc([t[:, 160 + n * 16 : 160 + n * 16 + 16] for n in range(5)])
    out[:, 48:52] = enc([t[:, 240 + n * 4 : 240 + n * 4 + 4] for n in range(4)])
    out[:, 52:54] = np.asarray(d, np.float16).reshape(nb, 1).view(np.uint8)
    return out
