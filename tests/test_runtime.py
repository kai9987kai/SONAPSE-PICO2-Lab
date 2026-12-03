"""Native C99 and WASM runtime tests (skipped when the binaries / node are unavailable)."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pico2.formats import pico2fmt
from pico2.formats.parity import CLI, ROOT, compare, compare_native_wasm

from test_core import malformed_variants, rand_params

needs_cli = pytest.mark.skipif(not CLI.exists(), reason="native CLI not built (python tools/build_native.py)")
WASM = ROOT / "runtime" / "wasm" / "pico2.wasm"
needs_wasm = pytest.mark.skipif(not (WASM.exists() and shutil.which("node")), reason="wasm or node unavailable")


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return p


@needs_cli
@pytest.mark.parametrize("name", list(malformed_variants()))
def test_malformed_rejected_c(tmp_path, name):
    p = _write(tmp_path, "bad.pico2", malformed_variants()[name])
    r = subprocess.run([str(CLI), "info", str(p)], capture_output=True)
    assert r.returncode == 3, (name, r.stderr)


@needs_cli
def test_c_fuzz_never_crashes(tmp_path):
    good = pico2fmt.write(rand_params(H=5), 4)
    rng = np.random.default_rng(0)
    for i in range(150):
        b = bytearray(good)
        for _ in range(rng.integers(1, 6)):
            b[rng.integers(0, len(b))] = rng.integers(0, 256)
        if rng.random() < 0.5:  # fix CRC so deeper validation paths are exercised
            import struct, zlib
            b[-4:] = struct.pack("<I", zlib.crc32(bytes(b[:-4])) & 0xFFFFFFFF)
        p = _write(tmp_path, f"f{i}.pico2", bytes(b))
        r = subprocess.run([str(CLI), "info", str(p)], capture_output=True)
        assert r.returncode in (0, 3), (i, r.returncode, r.stderr)
        py_ok = True
        try:
            pico2fmt.read(bytes(b))
        except pico2fmt.Pico2FormatError:
            py_ok = False
        assert py_ok == (r.returncode == 0), f"Python/C validation disagree on fuzz case {i}"


@needs_cli
@pytest.mark.parametrize("bits,E", [(4, 0), (8, 0), (None, 0), (4, 12)])
def test_c_parity_multistep(tmp_path, bits, E):
    p = _write(tmp_path, "m.pico2", pico2fmt.write(rand_params(H=24, E=E, seed=3), bits))
    r = compare(p, n_eps=6, noise=0.05)
    assert r["pass"], r
    r = compare(p, n_eps=6, noise=0.05, votemap=True)
    assert r["pass"], r


@needs_cli
def test_pico1_converted_parity():
    p = ROOT / "models" / "reference" / "pico1_gru256_int4.pico2"
    if not p.exists():
        pytest.skip("run tools/convert_pico.py first")
    assert compare(p, n_eps=4)["pass"]


@needs_cli
@needs_wasm
def test_wasm_bitwise_equals_native(tmp_path):
    p = _write(tmp_path, "m.pico2", pico2fmt.write(rand_params(H=16, seed=4), 4))
    r = compare_native_wasm(p, n_eps=4)
    assert r["native_vs_wasm_bitwise_equal"] and r["wasm_vs_python_action_agreement"] == 1.0, r
    r = compare_native_wasm(p, n_eps=4, votemap=True)
    assert r["native_vs_wasm_bitwise_equal"], r
