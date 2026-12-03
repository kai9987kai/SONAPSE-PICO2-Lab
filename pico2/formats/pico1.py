"""Safe reader for the original SONAPSE-PICO `.pico` v1 format (frozen reference, read-only).

Independent re-implementation of the v1 spec in sonapse_pico/runtime.py @ fce93a2:
  0 4s magic b"PICO" | 4 u16 version=1 | 6 u16 flags | 8 u32 header_len (<= 65536) | JSON header |
  zero padding to 8-byte alignment | payload | trailing SHA-256 of all preceding bytes.
i4 = signed nibbles in [-8,7], row-major, low nibble first; per-row f16 symmetric scales.
No pickle, bounded sizes, checksum verified.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

MAGIC, MAX_HEADER, MAX_DIM = b"PICO", 65536, 1 << 16
DTYPE_BYTES = {"i8": 1.0, "i4": 0.5, "f16": 2.0, "f32": 4.0}


class Pico1FormatError(ValueError):
    pass


def unpack_i4(buf: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(buf, np.uint8)
    v = np.empty(b.size * 2, np.int8)
    v[0::2] = (b & 0x0F).astype(np.int8)
    v[1::2] = (b >> 4).astype(np.int8)
    v[v > 7] -= 16
    return v[:n]


def parse(data: bytes):
    """Returns (header dict, {name: (dequantised float32 array, int codes or None, scale or None)})."""
    if len(data) < 44:
        raise Pico1FormatError("file too small")
    magic, ver, _flags, hlen = struct.unpack_from("<4sHHI", data, 0)
    if magic != MAGIC or ver != 1:
        raise Pico1FormatError("not a PICO v1 file")
    if hlen > MAX_HEADER or 12 + hlen > len(data) - 32:
        raise Pico1FormatError("bad header length")
    if hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise Pico1FormatError("checksum mismatch")
    hdr = json.loads(data[12:12 + hlen].decode("utf-8"))
    p0 = (12 + hlen + 7) // 8 * 8
    plen = len(data) - 32 - p0
    out = {}
    for t in hdr["tensors"]:
        shape = t["shape"]
        if t["dtype"] not in DTYPE_BYTES or len(shape) != 2 or not all(
                isinstance(d, int) and 0 < d <= MAX_DIM for d in shape):
            raise Pico1FormatError(f"bad tensor spec {t.get('name')}")
        n = shape[0] * shape[1]
        o, nb = t["offset"], t["nbytes"]
        if nb != int(np.ceil(n * DTYPE_BYTES[t["dtype"]])) or o < 0 or o + nb > plen:
            raise Pico1FormatError(f"bad offset/size for {t['name']}")
        raw = data[p0 + o:p0 + o + nb]
        if t["dtype"] in ("f32", "f16"):
            w = np.frombuffer(raw, "<f4" if t["dtype"] == "f32" else "<f2").astype(np.float32).reshape(shape)
            out[t["name"]] = (w, None, None)
        else:
            q = (np.frombuffer(raw, np.int8) if t["dtype"] == "i8" else unpack_i4(raw, n)).reshape(shape)
            s = t.get("scale")
            if s is None or s["nbytes"] != 2 * shape[0] or s["offset"] < 0 or s["offset"] + s["nbytes"] > plen:
                raise Pico1FormatError(f"bad scale for {t['name']}")
            sc = np.frombuffer(data[p0 + s["offset"]:p0 + s["offset"] + s["nbytes"]], "<f2").astype(np.float32)
            out[t["name"]] = ((q.astype(np.float32) * sc[:, None]), q.copy(), sc)
    return hdr, out


def load(path: str):
    with open(path, "rb") as f:
        return parse(f.read())
