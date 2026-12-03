"""Build the native C99 CLI (and optionally a UBSan-trapping variant / extra targets) with zig cc or $CC.

usage: python tools/build_native.py [--ubsan] [--target aarch64-windows-gnu ...]
Default output: build/pico2_cli(.exe) for the host toolchain target.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = [ROOT / "runtime/c" / f for f in ("pico2_cli.c", "pico2_rt.c", "pico2_model.c", "pico2_kernels.c")]
FLAGS = ["-std=c99", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion",
         "-Wno-sign-conversion"]


def cc():
    if os.environ.get("CC"):
        return shlex.split(os.environ["CC"])
    return [sys.executable, "-m", "ziglang", "cc"]


def build(out: Path, extra=(), target=None):
    cmd = cc() + FLAGS + list(extra) + (["-target", target] if target else []) + ["-o", str(out)] + [str(s) for s in SRC]
    out.parent.mkdir(exist_ok=True)
    subprocess.run(cmd, check=True)
    return out


if __name__ == "__main__":
    exe = ".exe" if os.name == "nt" else ""
    print(build(ROOT / "build" / f"pico2_cli{exe}"))
    if "--ubsan" in sys.argv:
        print(build(ROOT / "build" / f"pico2_cli_ubsan{exe}", ["-O1", "-g", "-fsanitize=undefined",
                                                                 "-fsanitize-trap=undefined"]))
    if "--target" in sys.argv:
        t = sys.argv[sys.argv.index("--target") + 1]
        print(build(ROOT / "build" / f"pico2_cli_{t}{exe}", target=t))
