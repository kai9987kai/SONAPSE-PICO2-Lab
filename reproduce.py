"""Single-command reproduction.

    python reproduce.py --tier smoke          # tests, native + wasm build, tiny training run, parity (~3 min)
    python reproduce.py --tier pilot          # P2-001, core exploratory arms (1 seed), P2-014 pilot, packaging
    python reproduce.py --tier standard       # pilot arms x 3 seeds + size ladder (validation only)
    python reproduce.py --tier confirmatory   # refuses unless research/PROTOCOL_LOCK.json matches PROTOCOL.md
    python reproduce.py --tier pilot --dry-run
    python reproduce.py --only P2-001

Every step is resumable (completed runs are skipped by config hash).  Workers / threads: PICO2_WORKERS (default
min(4, cpus-2)).  Disk guard: PICO2_MIN_FREE_GB (default 3).  The confirmatory tier never runs in CI.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

CORE_ARMS = ["A_base", "B_belief", "C_noise", "D_belief_noise", "E_belief_noise_cons", "M_noqat"]
EXTRA_ARMS = ["F_uniform", "G_fixed", "H_occ_only", "I_vis_only", "J_fr_only", "K_pred_only", "L_res_only"]


def steps_for(tier):
    s = []
    if tier == "smoke":
        s += [("tests", [PY, "-m", "pytest", "-q", "tests"]),
              ("build-native", [PY, "tools/build_native.py"]),
              ("build-wasm", ["sh", "runtime/wasm/build_wasm.sh"] if os.name != "nt" else
               ["powershell", "-ExecutionPolicy", "Bypass", "-File", "runtime/wasm/build_wasm.ps1"]),
              ("convert-pico1", [PY, "tools/convert_pico.py", "baselines/pico1/pico1_gru256_int4qat.pico",
                                 "models/reference/pico1_gru256_int4.pico2"]),
              ("smoke-arm", [PY, "experiments/run_arm.py", "D_belief_noise", "--tier", "smoke", "--hidden", "16"]),
              ("validate-pico1", [PY, "tools/validate_pico2.py", "models/reference/pico1_gru256_int4.pico2",
                                  "--parity"])]
    if tier in ("pilot", "standard"):
        s += [("P2-001", [PY, "experiments/p2_001_reproduce_pico1.py"])]
        seeds = [0] if tier == "pilot" else [0, 1, 2]
        arms = CORE_ARMS + (EXTRA_ARMS if tier == "standard" else [])
        s += [("arms", [PY, "experiments/run_queue.py"] + [f"{a}:64:{sd}" for sd in seeds for a in arms])]
        if tier == "standard":
            s += [("size-ladder", [PY, "experiments/run_queue.py"] + [f"D_belief_noise:{h}:0" for h in (16, 32, 128)])]
        s += [("P2-014", [PY, "experiments/p2_014_delayed_cue.py", "2"]),
              ("P2-021-pareto", [PY, "experiments/p2_021_pareto.py"]),
              ("package", [PY, "tools/package_release.py"]),
              ("reports", [PY, "tools/make_reports.py"])]
    return s


def protocol_locked():
    lock = ROOT / "research" / "PROTOCOL_LOCK.json"
    if not lock.exists():
        return False, "research/PROTOCOL_LOCK.json missing (confirmatory protocol not locked)"
    want = json.loads(lock.read_text())["protocol_sha256"]
    have = hashlib.sha256((ROOT / "research" / "PROTOCOL.md").read_bytes()).hexdigest()
    return want == have, ("ok" if want == have else "PROTOCOL.md changed after locking")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["smoke", "pilot", "standard", "confirmatory"], default="smoke")
    ap.add_argument("--only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.tier == "confirmatory":
        ok, why = protocol_locked()
        if not ok:
            sys.exit(f"confirmatory tier refused: {why}")
        steps = [("confirmatory", [PY, "experiments/confirmatory_test_eval.py"])]
    else:
        steps = steps_for(a.tier)
    if a.only:
        steps = [s for s in steps if s[0] == a.only] or sys.exit(f"no step {a.only} in tier {a.tier}")
    for name, cmd in steps:
        print(f"== {name}: {' '.join(cmd)}", flush=True)
        if a.dry_run:
            continue
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < float(os.environ.get("PICO2_MIN_FREE_GB", "3")):
            sys.exit(f"stopping: {free:.1f} GB free")
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step {name} failed (exit {r.returncode})")
    print("done")


if __name__ == "__main__":
    main()
