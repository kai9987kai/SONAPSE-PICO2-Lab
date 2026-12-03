"""Byte-level breakdown of a .pico2 file.   usage: python tools/inspect_pico2.py model.pico2 [--json]"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico2.formats.pico2fmt import WEIGHTS, read  # noqa: E402


def inspect(path: str) -> dict:
    data = Path(path).read_bytes()
    hdr, meta, t = read(data)
    rows = []
    groups = {"weights": 0, "scales": 0, "biases": 0, "diagnostic": 0}
    for name, v in t.items():
        sb = 2 * v["rows"] if v["scales"] is not None else 0
        db = v["bytes"] - sb
        diag = name.startswith(("occ", "res", "vis", "fr"))
        rows.append({"name": name, "dtype": v["dtype"], "shape": [v["rows"], v["cols"]], "data_bytes": db,
                     "scale_bytes": sb, "diagnostic": diag})
        if diag:
            groups["diagnostic"] += v["bytes"]
        elif name not in WEIGHTS:
            groups["biases"] += db
        else:
            groups["weights"] += db
            groups["scales"] += sb
    groups["header_table_meta_padding_crc"] = hdr["file_bytes"] - sum(groups.values())
    return {"file": str(path), "sha256": hashlib.sha256(data).hexdigest(), "header": hdr, "meta": meta,
            "tensors": rows, "bytes": groups,
            "deploy_bytes_without_diagnostics": hdr["file_bytes"] - groups["diagnostic"]}


if __name__ == "__main__":
    r = inspect(sys.argv[1])
    if "--json" in sys.argv:
        print(json.dumps(r, indent=1))
    else:
        h = r["header"]
        print(f"{r['file']}  {h['file_bytes']} B  sha256 {r['sha256'][:16]}…  H={h['hidden']} E={h['enc_dim']}")
        for t in r["tensors"]:
            print(f"  {t['name']:8s} {t['dtype']:4s} {str(t['shape']):12s} data {t['data_bytes']:7d} B"
                  f"  scales {t['scale_bytes']:5d} B{'  [diagnostic]' if t['diagnostic'] else ''}")
        print("  totals:", r["bytes"])
