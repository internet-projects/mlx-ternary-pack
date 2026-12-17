"""Planar T5 layout ("p5"), proposed in an outside review.

Same byte code and the same bytes per group as T5 (26 for G=128), but the
trits inside a group are placed so that activations can be read as aligned
vectors:

* Body: Bb = 4 * floor(floor(G/5) / 4) bytes per group (24 for G=128).
  Body byte j holds group positions j, j+Bb, j+2Bb, j+3Bb, j+4Bb (digit n
  -> position j + n*Bb). Four consecutive body bytes therefore cover four
  adjacent positions in each of the five planes, and every plane starts at a
  multiple of 4.
* Tail: Bt = ceil((G - 5*Bb) / 5) bytes per group (2 for G=128) holding
  positions 5*Bb .. G-1 in order, padded with zero trits.
* Row = all groups' bodies back to back, then all tails, then padding with
  ZERO_BYTE to a multiple of 4. Bodies are contiguous, so body words never
  straddle a group.

Existing T5 bytes cannot be reinterpreted as p5: convert through trits.
"""

from __future__ import annotations

import numpy as np

from .pack import ZERO_BYTE, decode_bytes, encode_digits


def body_tail(group_size: int):
    bb = (group_size // 5) // 4 * 4
    bt = (group_size - 5 * bb + 4) // 5
    return bb, bt


def row_bytes(k: int, group_size: int) -> int:
    bb, bt = body_tail(group_size)
    rb = (k // group_size) * (bb + bt)
    return (rb + 3) // 4 * 4


def _positions(group_size):
    """[bytes, 5] group position for each (byte, digit), -1 = pad."""
    bb, bt = body_tail(group_size)
    pos = np.full((bb + bt, 5), -1, np.int64)
    for j in range(bb):
        pos[j] = j + bb * np.arange(5)
    for i in range(bt):
        p = 5 * bb + 5 * i + np.arange(5)
        pos[bb + i] = np.where(p < group_size, p, -1)
    return pos


def pack_trits(trits: np.ndarray, group_size: int = 128) -> np.ndarray:
    trits = np.asarray(trits)
    n, k = trits.shape
    if k % group_size:
        raise ValueError("K must be a multiple of group_size")
    ng = k // group_size
    bb, bt = body_tail(group_size)
    pos = _positions(group_size)
    d = (trits.astype(np.int16) + 1).astype(np.uint8).reshape(n, ng, group_size)
    dpad = np.concatenate([d, np.ones((n, ng, 1), np.uint8)], axis=2)  # index -1 -> pad digit 1
    dig = dpad[:, :, np.where(pos < 0, group_size, pos)]  # [n, ng, bytes, 5]
    codes = encode_digits(dig)  # [n, ng, bytes]
    body = codes[:, :, :bb].reshape(n, ng * bb)
    tail = codes[:, :, bb:].reshape(n, ng * bt)
    out = np.concatenate([body, tail], axis=1)
    rb = row_bytes(k, group_size)
    if rb > out.shape[1]:
        out = np.concatenate([out, np.full((n, rb - out.shape[1]), ZERO_BYTE, np.uint8)], axis=1)
    return np.ascontiguousarray(out)


def unpack_trits(codes: np.ndarray, k: int, group_size: int = 128) -> np.ndarray:
    codes = np.asarray(codes, np.uint8)
    n = codes.shape[0]
    ng = k // group_size
    bb, bt = body_tail(group_size)
    body = codes[:, : ng * bb].reshape(n, ng, bb)
    tail = codes[:, ng * bb : ng * (bb + bt)].reshape(n, ng, bt)
    allb = np.concatenate([body, tail], axis=2)
    dig = decode_bytes(allb).astype(np.int8) - 1  # [n, ng, bytes, 5]
    pos = _positions(group_size)
    out = np.zeros((n, ng, group_size), np.int8)
    m = pos >= 0
    out[:, :, pos[m]] = dig[:, :, m]
    return out.reshape(n, k)
