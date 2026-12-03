"""Convert a SONAPSE-PICO `.pico` v1 GRU model to `.pico2` losslessly (same per-row f16-scale INT4/INT8
convention: the integer codes and scales are copied, not re-quantised).

usage: python tools/convert_pico.py in.pico out.pico2
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico2.formats import pico1, pico2fmt  # noqa: E402


def convert(src: str, dst: str):
    hdr, t = pico1.load(src)
    if hdr["model"]["kind"] != "gru":
        raise SystemExit("only GRU PICO1 models can be converted (connectome is not supported by PICO2 v1)")
    params, codes, bits = {}, {}, set()
    for name, (arr, q, s) in t.items():
        key = name
        params[key] = arr[0] if name.startswith("b_") or name == "head_b" else arr
        if q is not None:
            codes[key] = (q, s)
            bits.add(4 if next(e for e in hdr["tensors"] if e["name"] == name)["dtype"] == "i4" else 8)
    if len(bits) > 1:
        raise SystemExit("mixed precision PICO1 files are not supported")
    b = bits.pop() if bits else None
    meta = {"converted_from": "SONAPSE-PICO .pico v1", "source_model": hdr.get("model"),
            "source_meta": hdr.get("meta", {})}
    data = pico2fmt.write(params, b, meta=meta, codes=codes)
    Path(dst).write_bytes(data)
    return len(data)


if __name__ == "__main__":
    n = convert(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]} ({n} bytes)")
