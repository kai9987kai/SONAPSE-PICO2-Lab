"""Export evidence packages for SONAPSE-central / SUPERMIX-central (prepared locally; never pushed or uploaded).

Writes evidence/central_export/:
  experiments.jsonl   one record per experiment / pilot run (metadata, config hash, source commit, metrics, seeds,
                      intervals, artifact hashes, reproduction command, outcome class)
  mechanisms.json     reusable mechanisms and failed mechanisms, shaped like SONAPSE-central research/mechanisms.json
                      entries ({mechanism_id, name, programme, project, revision, evidence, status})
  MANIFEST.sha256     SHA-256 of every exported and referenced artifact
Integration into the central repositories is a separate, manual, reviewed step.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "evidence" / "central_export"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_rev() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or "uncommitted"


def main():
    from pico2.evaluation.stats import wilson
    OUT.mkdir(parents=True, exist_ok=True)
    rev = git_rev()
    recs = []
    p1 = ROOT / "evidence" / "p2_001_reproduce_pico1.json"
    if p1.exists():
        d = json.loads(p1.read_text())
        recs.append({"experiment_id": "P2-001", "project": "SONAPSE-PICO2", "programme": "sonapse", "revision": rev,
                     "split": "test", "kind": "reproduction", "metrics": d["results"],
                     "artifacts": {"baselines/pico1/pico1_gru256_int4qat.pico":
                                   sha(ROOT / "baselines/pico1/pico1_gru256_int4qat.pico")},
                     "reproduce": "python experiments/p2_001_reproduce_pico1.py", "outcome": "confirmed"})
    for ev in sorted((ROOT / "experiments" / "runs").glob("*/eval.json")):
        r = json.loads(ev.read_text())
        m = {}
        for c, v in r["eval"].items():
            if isinstance(v, dict):
                m[c] = {"success": v["success"], "ci95": list(wilson(v["wins"], v["n"])), "n": v["n"]}
            else:
                m[c] = v
        recs.append({"experiment_id": f"pilot/{r['arm']}", "project": "SONAPSE-PICO2", "programme": "sonapse",
                     "revision": rev, "split": "val", "kind": "exploratory_pilot", "seeds": [r["seed"]],
                     "hidden": r["hidden"], "cfg_hash": r["cfg_hash"], "deploy_bits": r["deploy_bits"],
                     "deploy_params": r["deploy_params"], "resources": {"train_seconds": r["train_seconds"],
                                                                         "eval_seconds": r.get("eval_seconds")},
                     "metrics": m, "artifacts": {f"{ev.parent.name}/eval.json": sha(ev)},
                     "reproduce": f"python experiments/run_arm.py {r['arm']} --hidden {r['hidden']} --seed {r['seed']}",
                     "outcome": "exploratory"})
    for name, eid in (("p2_014_delayed_cue_pilot.json", "P2-014"), ("p2_021_pareto.json", "P2-021"),
                      ("deployment.json", "P2-019/020 deployment")):
        p = ROOT / "evidence" / name
        if p.exists():
            recs.append({"experiment_id": eid, "project": "SONAPSE-PICO2", "revision": rev,
                         "data": json.loads(p.read_text()), "artifacts": {f"evidence/{name}": sha(p)}})
    with open(OUT / "experiments.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    mech = json.loads((ROOT / "research" / "mechanisms_status.json").read_text()) \
        if (ROOT / "research" / "mechanisms_status.json").exists() else []
    for m in mech:
        m.setdefault("programme", "sonapse")
        m.setdefault("project", "SONAPSE-PICO2")
        m["revision"] = rev
    (OUT / "mechanisms.json").write_text(json.dumps(mech, indent=1), encoding="utf-8")
    lines = []
    for p in sorted(list(OUT.glob("*.json*")) + list((ROOT / "models").glob("*.pico2")) +
                    list((ROOT / "evidence").glob("*.json"))):
        lines.append(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}")
    (OUT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"exported {len(recs)} experiment records, {len(mech)} mechanisms, {len(lines)} hashed files")


if __name__ == "__main__":
    main()
