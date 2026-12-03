"""Run a list of arms sequentially (each skips itself when already complete with the same config hash).

usage: python experiments/queue.py ARM[:hidden[:seed]] ...
Stops launching new arms when free disk space falls below PICO2_MIN_FREE_GB (default 3).
"""
import shutil
import subprocess
import sys
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
MIN_FREE = float(os.environ.get("PICO2_MIN_FREE_GB", "3"))

def main():
    for spec in sys.argv[1:]:
        parts = spec.split(":")
        arm, h, s = parts[0], (parts[1] if len(parts) > 1 else "64"), (parts[2] if len(parts) > 2 else "0")
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < MIN_FREE:
            print(f"STOP: only {free:.1f} GB free (< {MIN_FREE})", flush=True)
            break
        log = ROOT / "experiments" / "logs" / f"pilot_{arm}_h{h}_s{s}.log"
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, str(ROOT / "experiments" / "run_arm.py"), arm, "--hidden", h,
                                 "--seed", s], stdout=f, stderr=subprocess.STDOUT).returncode
        tail = log.read_text().strip().splitlines()[-1:] if log.exists() else []
        print(f"{spec} rc={rc} {tail}", flush=True)


if __name__ == "__main__":
    main()
