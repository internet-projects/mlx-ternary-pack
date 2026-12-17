"""Trit packing for the T5 format.

Layout (per output row, per group of G weights):

* Each group of G ternary weights t in {-1, 0, +1} is padded with zero trits
  to a multiple of 5 and packed 5 trits per byte, so a group takes
  B = ceil(G / 5) bytes. Groups never share a byte. G=128 -> 26 bytes,
  G=256 -> 52 bytes, G=64 -> 13 bytes.
* Byte j of a group holds trits 5j .. 5j+4 of that group. With digits
  d = t + 1 in {0, 1, 2}, the byte value is v = sum_n d_n * 3**(4 - n)
  (digit 0 is the most significant), stored as ceil(v * 256 / 243), the
  same byte encoding as GGUF TQ1_0. Digit n is recovered with
  ((byte * 3**n) & 255) * 3 >> 8, which needs no division.
* Rows are padded with zero-trit bytes (value 128) to a multiple of 4 bytes
  so kernels can read whole 32-bit words.
* Scales: one per group, shape [N, K // G], float16 / bfloat16 / float32.
  Optional biases of the same shape make the format affine:
  w = scale * d + bias with d in {0, 1, 2}. With no biases the format is
  symmetric: w = scale * t (bias = -scale).

Bits per weight for the codes: 8 * ceil(G/5) / G = 1.625 for G in {64, 128,
256}; with fp16 scales the total is 1.75 (G=128) or 1.6875 (G=256), the same
as llama.cpp PTQ1_0 and TQ1_0.
"""

from __future__ import annotations

import numpy as np

POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)
ZERO_BYTE = 128  # five zero trits (digits all 1): v = 121 -> ceil(121*256/243) = 128


def group_bytes(group_size: int) -> int:
    return (group_size + 4) // 5


def row_bytes(k: int, group_size: int) -> int:
    """Padded row stride in bytes (multiple of 4)."""
    if k % group_size:
        raise ValueError(f"K={k} must be a multiple of group_size={group_size}")
    rb = (k // group_size) * group_size_bytes(group_size)
    return (rb + 3) // 4 * 4


def group_size_bytes(group_size: int) -> int:  # alias
    return group_bytes(group_size)


def encode_digits(d5: np.ndarray) -> np.ndarray:
    """[..., 5] digits in {0,1,2} (most significant first) -> stored bytes."""
    d5 = d5.astype(np.uint16)
    v = (((d5[..., 0] * 3 + d5[..., 1]) * 3 + d5[..., 2]) * 3 + d5[..., 3]) * 3 + d5[..., 4]
    return ((v * 256 + 242) // 243).astype(np.uint8)


def decode_bytes(b: np.ndarray) -> np.ndarray:
    """Stored bytes -> [..., 5] digits in {0,1,2} (TQ1_0 multiply-shift trick)."""
    q = b.astype(np.uint16)[..., None]
    t = (q * POW3[:5]) & 0xFF
    return ((t * 3) >> 8).astype(np.uint8)


def pack_trits(trits: np.ndarray, group_size: int = 128) -> np.ndarray:
    """int8 trits [N, K] in {-1,0,1} -> uint8 codes [N, row_bytes]."""
    trits = np.asarray(trits)
    if trits.ndim != 2:
        raise ValueError("trits must be 2-D [N, K]")
    n, k = trits.shape
    if k % group_size:
        raise ValueError(f"K={k} must be a multiple of group_size={group_size}")
    if trits.min(initial=0) < -1 or trits.max(initial=0) > 1:
        raise ValueError("trits must be in {-1, 0, 1}")
    ng = k // group_size
    b = group_bytes(group_size)
    d = (trits.astype(np.int16) + 1).astype(np.uint8).reshape(n, ng, group_size)
    pad = b * 5 - group_size
    if pad:
        d = np.concatenate([d, np.ones((n, ng, pad), np.uint8)], axis=2)
    codes = encode_digits(d.reshape(n, ng, b, 5)).reshape(n, ng * b)
    rb = row_bytes(k, group_size)
    if rb > ng * b:
        codes = np.concatenate(
            [codes, np.full((n, rb - ng * b), ZERO_BYTE, np.uint8)], axis=1
        )
    return np.ascontiguousarray(codes)


def unpack_trits(codes: np.ndarray, k: int, group_size: int = 128) -> np.ndarray:
    """uint8 codes [N, row_bytes] -> int8 trits [N, K]."""
    codes = np.asarray(codes, dtype=np.uint8)
    n = codes.shape[0]
    ng = k // group_size
    b = group_bytes(group_size)
    d = decode_bytes(codes[:, : ng * b].reshape(n, ng, b))  # [n, ng, b, 5]
    d = d.reshape(n, ng, b * 5)[:, :, :group_size]
    return (d.astype(np.int8) - 1).reshape(n, k)


def dequantize_np(codes, scales, k, group_size=128, biases=None, dtype=np.float32):
    """Reference dequantization in numpy -> [N, K]."""
    t = unpack_trits(codes, k, group_size).astype(np.float32)
    n = t.shape[0]
    s = np.asarray(scales, dtype=np.float32).reshape(n, k // group_size, 1)
    t = t.reshape(n, k // group_size, group_size)
    if biases is None:
        w = t * s
    else:
        z = np.asarray(biases, dtype=np.float32).reshape(n, k // group_size, 1)
        w = (t + 1.0) * s + z
    return w.reshape(n, k).astype(dtype)


def quantize_absmean(w: np.ndarray, group_size: int = 128):
    """BitNet b1.58 style per-group absmean ternarisation (for float weights).

    Not lossless; use only for models trained to be ternary whose released
    weights are stored unpacked in floating point.
    Returns (trits int8 [N,K], scales float32 [N, K/G]).
    """
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    g = w.reshape(n, k // group_size, group_size)
    s = np.abs(g).mean(axis=2, keepdims=True)
    s = np.where(s == 0, 1.0, s)
    t = np.clip(np.round(g / s), -1, 1).astype(np.int8)
    return t.reshape(n, k), s.reshape(n, k // group_size)


def exact_ternary(w: np.ndarray, group_size: int = 128, atol: float = 0.0):
    """Split float weights that are exactly scale * {-1,0,1} per group.

    Raises ValueError if a group holds more than one magnitude.
    """
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    g = w.reshape(n, k // group_size, group_size)
    s = np.abs(g).max(axis=2, keepdims=True)
    safe = np.where(s == 0, 1.0, s)
    t = np.round(g / safe)
    if np.abs(t * s - g).max(initial=0.0) > atol:
        raise ValueError("weights are not exactly ternary per group")
    return t.astype(np.int8).reshape(n, k), s.reshape(n, k // group_size)
