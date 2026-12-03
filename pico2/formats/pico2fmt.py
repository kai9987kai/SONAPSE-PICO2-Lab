"""`.pico2` binary model format, version 1.0 (spec: docs/PICO2_FORMAT_SPEC.md).  All integers little-endian.

Header (64 bytes)
  0  char[4] magic "PIC2"         4  u16 version_major (1)   6  u16 version_minor (0)
  8  u32 header_bytes (64)        12 u32 file_bytes (whole file incl. CRC trailer)
  16 u16 arch (1 = GRU)           18 u16 flags (bit0 encoder, bit1 diagnostic heads)
  20 u16 obs_dim                  22 u16 act_dim
  24 u16 hidden                   26 u16 enc_dim (0 = none)
  28 u16 n_tensors (<= 32)        30 u16 reserved (0)
  32 u32 table_offset (64)        36 u32 meta_offset        40 u32 meta_bytes
  44 u32 payload_offset (4-aligned) 48 u32 payload_bytes    52..63 reserved (0)
Tensor table: n_tensors x 32 bytes
  u16 id, u8 dtype (0 f32, 1 f16, 2 i8, 3 i4), u8 reserved, u32 rows, u32 cols,
  u32 data_offset, u32 data_bytes, u32 scale_offset, u32 scale_bytes, u32 reserved   (offsets relative to payload)
Meta: optional UTF-8 JSON provenance (ignored by runtimes).
Payload: tensors, each 4-byte aligned.  i8/i4 tensors carry per-row f16 scales (scale_bytes == 2*rows).
Trailer: u32 CRC-32 (IEEE 802.3, reflected, poly 0xEDB88320) of every preceding byte.
"""
from __future__ import annotations

import json
import struct
import zlib

import numpy as np

from ..quantisation.quant import pack_int4, quantise, unpack_int4

MAGIC = b"PIC2"
HEADER = 64
ENTRY = 32
MAX_TENSORS = 32
MAX_DIM = 4096
ARCH_GRU = 1
DT = {"f32": 0, "f16": 1, "i8": 2, "i4": 3}
DT_INV = {v: k for k, v in DT.items()}
IDS = {"enc_w": 1, "enc_b": 2, "w_ih": 3, "w_hh": 4, "b_ih": 5, "b_hh": 6, "head_w": 7, "head_b": 8,
       "occ_w": 16, "occ_b": 17, "res_w": 18, "res_b": 19, "vis_w": 20, "vis_b": 21, "fr_w": 22, "fr_b": 23}
NAMES = {v: k for k, v in IDS.items()}
WEIGHTS = {"enc_w", "w_ih", "w_hh", "head_w", "occ_w", "res_w", "vis_w", "fr_w"}


class Pico2FormatError(ValueError):
    pass


def _align(n, a=4):
    return (n + a - 1) // a * a


def write(params: dict, bits: int | None, meta: dict | None = None, codes: dict | None = None,
          weight_dtype: str | None = None) -> bytes:
    """params: float32 arrays (weights 2-D, biases 1-D).  bits: 4/8 -> weights stored as i4/i8 using `codes` when
    given (exact training codes) or re-quantised; None -> f32 (or weight_dtype='f16')."""
    names = [n for n in IDS if n in params]
    H = params["w_hh"].shape[1]
    E = params["enc_w"].shape[0] if "enc_w" in params else 0
    D = params["enc_w"].shape[1] if E else params["w_ih"].shape[1]
    A = params["head_w"].shape[0]
    flags = (1 if E else 0) | (2 if any(n.startswith(("occ", "res", "vis", "fr")) for n in names) else 0)
    payload = bytearray()
    entries = []
    for n in names:
        a = np.asarray(params[n], np.float32)
        if a.ndim == 1:
            a = a[None, :]
        rows, cols = a.shape
        if n in WEIGHTS and bits:
            q, s = codes[n] if codes and n in codes else quantise(a, bits)
            data = pack_int4(q) if bits == 4 else q.astype(np.int8).tobytes()
            dt = DT["i4" if bits == 4 else "i8"]
            sbytes = s.astype("<f2").tobytes()
        elif n in WEIGHTS and weight_dtype == "f16":
            data, dt, sbytes = a.astype("<f2").tobytes(), DT["f16"], b""
        else:
            data, dt, sbytes = a.astype("<f4").tobytes(), DT["f32"], b""
        payload += b"\0" * (_align(len(payload)) - len(payload))
        doff = len(payload)
        payload += data
        soff = 0
        if sbytes:
            payload += b"\0" * (_align(len(payload)) - len(payload))
            soff = len(payload)
            payload += sbytes
        entries.append(struct.pack("<HBBIIIIIII", IDS[n], dt, 0, rows, cols, doff, len(data), soff, len(sbytes), 0))
    payload += b"\0" * (_align(len(payload)) - len(payload))
    mb = json.dumps(meta or {}, sort_keys=True, separators=(",", ":")).encode() if meta else b""
    table_off = HEADER
    meta_off = table_off + ENTRY * len(entries)
    pay_off = _align(meta_off + len(mb))
    total = pay_off + len(payload) + 4
    hdr = struct.pack("<4sHHIIHHHHHHHHIIIIIIII", MAGIC, 1, 0, HEADER, total, ARCH_GRU, flags, D, A, H, E,
                      len(entries), 0, table_off, meta_off, len(mb), pay_off, len(payload), 0, 0, 0)
    assert len(hdr) == HEADER
    body = hdr + b"".join(entries) + mb + b"\0" * (pay_off - meta_off - len(mb)) + bytes(payload)
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def read(data: bytes, verify: bool = True):
    """Validate and decode.  Returns (header dict, meta dict, {name: dict(dtype, rows, cols, float array,
    codes, scales)}).  Raises Pico2FormatError on any malformed input."""
    n = len(data)
    if n < HEADER + 4:
        raise Pico2FormatError("file too small")
    f = struct.unpack_from("<4sHHIIHHHHHHHHIIIIIIII", data, 0)
    (magic, vmaj, vmin, hb, fb, arch, flags, D, A, H, E, nt, _r, toff, moff, mbytes, poff, pbytes) = f[:18]
    if magic != MAGIC:
        raise Pico2FormatError("bad magic")
    if vmaj != 1:
        raise Pico2FormatError(f"unsupported major version {vmaj}")
    if hb != HEADER or fb != n:
        raise Pico2FormatError("header/file size mismatch")
    if verify and (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != struct.unpack_from("<I", data, n - 4)[0]:
        raise Pico2FormatError("CRC mismatch")
    if arch != ARCH_GRU:
        raise Pico2FormatError(f"unsupported architecture {arch}")
    if not (0 < nt <= MAX_TENSORS) or toff != HEADER or toff + nt * ENTRY > n - 4:
        raise Pico2FormatError("bad tensor table")
    if moff != toff + nt * ENTRY or moff + mbytes > n - 4 or poff < moff + mbytes or poff % 4:
        raise Pico2FormatError("bad meta/payload offsets")
    if poff + pbytes != n - 4:
        raise Pico2FormatError("payload length inconsistent")
    for d in (D, A, H):
        if not (0 < d <= MAX_DIM):
            raise Pico2FormatError("bad dimension")
    if E > MAX_DIM or bool(E) != bool(flags & 1):
        raise Pico2FormatError("encoder flag inconsistent")
    meta = {}
    if mbytes:
        try:
            meta = json.loads(data[moff:moff + mbytes].decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            raise Pico2FormatError(f"bad meta json: {e}") from None
    In = E if E else D
    expect = {"w_ih": (3 * H, In), "w_hh": (3 * H, H), "b_ih": (1, 3 * H), "b_hh": (1, 3 * H),
              "head_w": (A, H), "head_b": (1, A), "enc_w": (E, D), "enc_b": (1, E),
              "occ_w": (243, H), "occ_b": (1, 243), "res_w": (81, H), "res_b": (1, 81),
              "vis_w": (81, H), "vis_b": (1, 81), "fr_w": (5, H), "fr_b": (1, 5)}
    out = {}
    for i in range(nt):
        tid, dt, _r1, rows, cols, doff, dbytes, soff, sbytes, _r2 = struct.unpack_from("<HBBIIIIIII", data,
                                                                                     toff + i * ENTRY)
        name = NAMES.get(tid)
        if name is None:
            raise Pico2FormatError(f"unknown tensor id {tid}")
        if name in out:
            raise Pico2FormatError(f"duplicate tensor {name}")
        if dt not in DT_INV:
            raise Pico2FormatError("bad dtype")
        if (rows, cols) != expect[name]:
            raise Pico2FormatError(f"bad shape for {name}: {(rows, cols)} expected {expect[name]}")
        cnt = rows * cols
        need = {0: 4 * cnt, 1: 2 * cnt, 2: cnt, 3: (cnt + 1) // 2}[dt]
        if dbytes != need or doff + dbytes > pbytes or doff % 4:
            raise Pico2FormatError(f"bad data range for {name}")
        if name not in WEIGHTS and dt not in (0, 1):
            raise Pico2FormatError(f"bias {name} must be float")
        raw = data[poff + doff:poff + doff + dbytes]
        q = s = None
        if dt in (2, 3):
            if sbytes != 2 * rows or soff % 2 or soff + sbytes > pbytes:
                raise Pico2FormatError(f"bad scales for {name}")
            s = np.frombuffer(data[poff + soff:poff + soff + sbytes], "<f2").astype(np.float32)
            if not np.all(np.isfinite(s)):
                raise Pico2FormatError("non-finite scale")
            q = (np.frombuffer(raw, np.int8) if dt == 2 else unpack_int4(raw, cnt)).reshape(rows, cols)
            arr = q.astype(np.float32) * s[:, None]
        else:
            if sbytes:
                raise Pico2FormatError("float tensor with scales")
            arr = np.frombuffer(raw, "<f4" if dt == 0 else "<f2").astype(np.float32).reshape(rows, cols)
            if not np.all(np.isfinite(arr)):
                raise Pico2FormatError("non-finite weights")
        out[name] = {"dtype": DT_INV[dt], "rows": rows, "cols": cols, "array": arr, "codes": q, "scales": s,
                     "bytes": dbytes + sbytes}
    for req in ("w_ih", "w_hh", "b_ih", "b_hh", "head_w", "head_b") + (("enc_w", "enc_b") if E else ()):
        if req not in out:
            raise Pico2FormatError(f"missing tensor {req}")
    hdr = {"version": f"{vmaj}.{vmin}", "arch": arch, "flags": flags, "obs_dim": D, "act_dim": A, "hidden": H,
           "enc_dim": E, "n_tensors": nt, "file_bytes": n, "meta_bytes": mbytes, "payload_bytes": pbytes}
    return hdr, meta, out


def to_params(tensors: dict) -> dict:
    p = {}
    for k, v in tensors.items():
        a = v["array"]
        p[k] = a[0] if k not in WEIGHTS else a
    return p


def load_params(path: str) -> dict:
    with open(path, "rb") as f:
        return to_params(read(f.read())[2])
