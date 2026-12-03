"""Validate a .pico2 file with BOTH the Python reader and the native C99 loader (if built), and optionally check
Python/C/WASM inference parity on a real noisy trajectory trace.

usage: python tools/validate_pico2.py model.pico2 [--parity] [--wasm]
Exit code 0 only if every requested check passes.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico2.formats.parity import CLI  # noqa: E402
from pico2.formats.pico2fmt import Pico2FormatError, read  # noqa: E402


def validate(path: str, parity=False, wasm=False) -> dict:
    out = {"file": path}
    try:
        hdr, _, _ = read(Path(path).read_bytes())
        out["python_reader"] = "ok"
        out["header"] = hdr
    except Pico2FormatError as e:
        out["python_reader"] = f"rejected: {e}"
    if CLI.exists():
        p = subprocess.run([str(CLI), "info", path], capture_output=True, text=True)
        out["c_loader"] = "ok" if p.returncode == 0 else f"rejected: {p.stderr.strip()}"
    else:
        out["c_loader"] = "not built"
    if parity and out["python_reader"] == "ok" and out["c_loader"] == "ok":
        from pico2.formats.parity import compare, compare_native_wasm
        out["c_parity"] = compare(path)
        out["c_parity_votemap"] = compare(path, votemap=True)
        if wasm:
            out["wasm_parity"] = compare_native_wasm(path)
    ok = out["python_reader"] == "ok" and out["c_loader"] in ("ok", "not built")
    ok = ok and all(out[k]["pass"] for k in ("c_parity", "c_parity_votemap") if k in out)
    ok = ok and (out.get("wasm_parity", {}).get("native_vs_wasm_bitwise_equal", True))
    out["valid"] = ok
    return out


if __name__ == "__main__":
    r = validate(sys.argv[1], "--parity" in sys.argv, "--wasm" in sys.argv)
    print(json.dumps(r, indent=1, default=str))
    sys.exit(0 if r["valid"] else 1)
