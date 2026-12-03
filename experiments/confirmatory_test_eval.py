"""Confirmatory test-split evaluation (only reachable via `reproduce.py --tier confirmatory`, which checks
research/PROTOCOL_LOCK.json).  Evaluates the frozen finalists in models/registry.json and the PICO1 package on
the locked test split and runs the three pre-specified paired contrasts with Holm correction."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from pico2.architectures.numpy_policy import from_pico1
    from pico2.environments.gridworld import TEST0
    from pico2.evaluation.rollout import rollout, summary
    from pico2.evaluation.stats import holm, mcnemar
    from pico2.formats.pico2fmt import load_params
    lock = json.loads((ROOT / "research" / "PROTOCOL_LOCK.json").read_text())
    n = int(lock.get("n_test", 2000))
    reg = {m["id"]: m for m in json.loads((ROOT / "models" / "registry.json").read_text())["models"]}
    for k in ("neural", "hybrid"):
        b = (ROOT / reg[k]["path"]).read_bytes()
        if hashlib.sha256(b).hexdigest() != reg[k]["sha256"]:
            sys.exit(f"finalist {k} does not match its frozen hash")
    agents = {"pico1": ("net", from_pico1(str(ROOT / "baselines/pico1/pico1_gru256_int4qat.pico")).p, None),
              "neural": ("net", load_params(str(ROOT / reg["neural"]["path"])), None),
              "hybrid": ("net", load_params(str(ROOT / reg["hybrid"]["path"])), "votemap16")}
    out, oc = {"n": n, "results": {}}, {}
    seeds = range(TEST0, TEST0 + n)
    for cond, lvl in (("clean", 0.0), ("flip05", 0.05)):
        for a, spec in agents.items():
            r = rollout(spec, seeds, level=lvl)
            out["results"][f"{a}/{cond}"] = summary(r)
            oc[(a, cond)] = r["success"]
    pv = {}
    for name, (a, b, c) in {"neural_vs_pico1_flip05": ("pico1", "neural", "flip05"),
                            "neural_vs_pico1_clean": ("pico1", "neural", "clean"),
                            "hybrid_vs_neural_flip05": ("neural", "hybrid", "flip05")}.items():
        n01, n10, p = mcnemar(oc[(a, c)], oc[(b, c)])
        out[name] = {"variant_only": n01, "baseline_only": n10, "p": p,
                     "delta": float(oc[(b, c)].mean() - oc[(a, c)].mean())}
        pv[name] = p
    out["holm"] = holm(pv)
    (ROOT / "evidence" / "confirmatory_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
