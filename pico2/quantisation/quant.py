"""Quantisation convention shared by training (fake-quant), export and every runtime.

Per-row symmetric quantisation of a 2-D weight matrix W[rows, cols]:
    qmax  = 7 (INT4) | 127 (INT8)
    s_r   = f16( max_j |W[r, j]| / qmax )   (s_r = 1.0 if the row is all zeros)   -- stored as IEEE binary16
    q_rj  = clamp(round_half_even(W[r, j] / s_r), -qmax-1, qmax)
    W'_rj = q_rj * s_r                       (dequantised value used in training forward and as reference)
Runtime matvec:  y_r = s_r * sum_j q_rj * x_j  + b_r   (integer weights, float32 activations / accumulator)
INT4 packing: two's-complement nibbles, element k of the row-major flattened tensor goes to byte k//2,
low nibble for even k, high nibble for odd k; odd-length tensors pad the last high nibble with 0.
Biases are stored as float32 (they are < 3 % of bytes at H >= 32).
"""
from __future__ import annotations

import numpy as np

QMAX = {4: 7, 8: 127}


def row_scales(w: np.ndarray, bits: int) -> np.ndarray:
    m = np.abs(w).max(axis=1)
    s = np.where(m > 0, m / QMAX[bits], 1.0).astype(np.float32)
    s = s.astype(np.float16).astype(np.float32)
    s[s == 0] = np.float32(np.float16(6.0e-8))  # f16 underflow guard (subnormal min)
    return s


def quantise(w: np.ndarray, bits: int):
    w = np.asarray(w, np.float32)
    s = row_scales(w, bits)
    q = np.clip(np.round(w / s[:, None]), -QMAX[bits] - 1, QMAX[bits]).astype(np.int8)
    return q, s


def dequantise(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * s[:, None].astype(np.float32)


def pack_int4(q: np.ndarray) -> bytes:
    flat = q.astype(np.int16).ravel()
    if flat.min(initial=0) < -8 or flat.max(initial=0) > 7:
        raise ValueError("int4 value out of range")
    u = (flat & 0x0F).astype(np.uint8)
    if u.size % 2:
        u = np.concatenate([u, np.zeros(1, np.uint8)])
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()


def unpack_int4(buf: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(buf, np.uint8)
    v = np.empty(b.size * 2, np.int8)
    v[0::2] = (b & 0x0F).astype(np.int8)
    v[1::2] = (b >> 4).astype(np.int8)
    v[v > 7] -= 16
    return v[:n]
