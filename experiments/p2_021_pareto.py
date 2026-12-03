"""P2-021: collect every pilot run, export each to .pico2 (deploy bytes, INT4 unless the run used no QAT), and
write evidence/p2_021_pareto.json with bytes vs validation success (clean / flip 5% / flip 5% + VoteMap)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from pico2.formats import pico2fmt
    from pico2.training.train import load_net
    rows = []
    for ev in sorted((ROOT / "experiments" / "runs").glob("*/eval.json")):
        r = json.loads(ev.read_text())
        net = load_net(ev.parent)
        bits = r["deploy_bits"] or None
        params, codes = net.export_params(bits=bits)
        nbytes = len(pico2fmt.write(params, bits, codes=codes))
        e = r["eval"]
        rows.append({"run": ev.parent.name, "arm": r["arm"], "hidden": r["hidden"], "seed": r["seed"],
                     "bits": bits, "deploy_bytes": nbytes, "params": r["deploy_params"],
                     "clean": e["clean"]["success"], "flip05": e["flip05"]["success"],
                     "flip10": e["flip10"]["success"], "clean_vm": e["clean+votemap"]["success"],
                     "flip05_vm": e["flip05+votemap"]["success"], "flip10_vm": e["flip10+votemap"]["success"],
                     "acc_clean": e["action_acc_clean"], "acc_flip05": e["action_acc_flip05"]})
    pts = sorted(rows, key=lambda x: x["deploy_bytes"])
    for key in ("clean", "flip05", "flip05_vm"):
        best = -1
        for p in pts:
            p[f"pareto_{key}"] = p[key] > best
            best = max(best, p[key])
    out = ROOT / "evidence" / "p2_021_pareto.json"
    out.write_text(json.dumps({"experiment": "P2-021", "split": "val", "n_per_cell": 500, "rows": rows}, indent=1))
    for p in pts:
        print(f"{p['run']:40s} {p['deploy_bytes']:7d} B clean {p['clean']:.3f} flip05 {p['flip05']:.3f} "
              f"flip05+vm {p['flip05_vm']:.3f}")


if __name__ == "__main__":
    main()
