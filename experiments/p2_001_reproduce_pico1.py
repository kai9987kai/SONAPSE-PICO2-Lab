"""P2-001: reproduce the SONAPSE-PICO (PICO1) test results with the frozen PICO-1 package.

Matched definitions (PICO1 REPORT.md Q3): test split seeds 2,000,000+i; n=1000 clean, n=500 for robustness
conditions; "accuracy" = episode success.  Agents: PICO1 package (NumPy reference of the .pico v1 file),
MapperExpert, privileged OracleBFS.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico2.architectures.numpy_policy import from_pico1  # noqa: E402
from pico2.environments.gridworld import TEST0  # noqa: E402
from pico2.evaluation.rollout import rollout, summary  # noqa: E402

HIST = {"test_clean": {"pico1": 0.807, "expert": 0.943, "oracle": 1.0},
        "noise5": {"pico1": 0.092, "expert": 0.178, "oracle": 1.0},
        "big15": {"pico1": 0.794, "expert": 0.986, "oracle": 1.0},
        "dense": {"pico1": 0.612, "expert": 0.892, "oracle": 1.0}}


def main():
    pol = from_pico1(str(ROOT / "baselines/pico1/pico1_gru256_int4qat.pico"))
    agents = {"pico1": ("net", pol.p, None), "expert": ("expert",), "oracle": ("oracle",)}
    conds = {"test_clean": ("default", 0.0, 1000), "noise5": ("default", 0.05, 500),
             "big15": ("big15", 0.0, 500), "dense": ("dense", 0.0, 500)}
    out = {"experiment": "P2-001", "split": "test", "definition": "episode success (all resources collected)",
           "results": {}}
    t0 = time.time()
    for cname, (cond, noise, n) in conds.items():
        for aname, spec in agents.items():
            r = rollout(spec, range(TEST0, TEST0 + n), condition=cond, mech="flip", level=noise)
            s = summary(r)
            s["historical"] = HIST[cname][aname]
            s["delta_vs_historical_pp"] = round(100 * (s["success"] - s["historical"]), 2)
            out["results"][f"{cname}/{aname}"] = s
            print(f"{cname:10s} {aname:7s} {s['success']:.3f} hist {s['historical']:.3f} "
                  f"ci [{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}]", flush=True)
    out["wall_seconds"] = round(time.time() - t0, 1)
    p = ROOT / "evidence/p2_001_reproduce_pico1.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
