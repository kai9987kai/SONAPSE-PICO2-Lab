"""Export a trained run directory (experiments/runs/<run>/model.pt + train_info.json) to .pico2.

usage: python tools/export_pico2.py RUN_DIR OUT.pico2 [--bits 4|8|0] [--diagnostic]
  --bits 0       FP32 reference model
  --diagnostic   also store the auxiliary belief heads (occ/res/vis/fr) for visualisation; reported separately,
                 never required for inference.
The integer codes written are exactly those produced by pico2.quantisation.quant (same as the QAT forward).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def export(run_dir: Path, out: Path, bits: int | None, diagnostic=False) -> dict:
    from pico2.formats import pico2fmt
    from pico2.training.train import load_net
    net = load_net(run_dir)
    info = json.loads((run_dir / "train_info.json").read_text())
    params, codes = net.export_params(bits=bits, include_aux=diagnostic)
    meta = {"project": "SONAPSE-PICO2", "run": run_dir.name, "cfg_hash": info["cfg_hash"],
            "quantisation": f"int{bits} per-row symmetric f16 scale" if bits else "fp32",
            "diagnostic_heads": bool(diagnostic)}
    data = pico2fmt.write(params, bits, meta=meta, codes=codes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    pico2fmt.read(data)  # round-trip validation
    return {"path": str(out), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--diagnostic", action="store_true")
    a = ap.parse_args()
    print(json.dumps(export(Path(a.run_dir), Path(a.out), a.bits or None, a.diagnostic), indent=1))
