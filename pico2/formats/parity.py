"""Python <-> C99 / WASM parity harness: build a trace of real observations, run it through a native or wasm
runtime, compare logits (tolerance) and actions (agreement)."""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..architectures.numpy_policy import NumpyGRUPolicy
from ..environments.gridworld import VAL0
from ..evaluation.rollout import rollout
from ..memory.belief_filter import VoteMap
from .pico2fmt import load_params

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "build" / ("pico2_cli.exe" if os.name == "nt" else "pico2_cli")


def make_trace(n_eps=20, noise=0.05, seed0=VAL0 + 900_000):
    """Real MapperExpert trajectories with flip noise; returns (resets [N], obs [N,55])."""
    r = rollout(("expert",), range(seed0, seed0 + n_eps), level=noise, record=True, workers=1)
    obs, act = r["obs"].astype(np.float32), r["act"]
    rs, os_ = [], []
    for e in range(len(obs)):
        T = int((act[e] >= 0).sum())
        for t in range(T):
            rs.append(1.0 if t == 0 else 0.0)
            os_.append(obs[e, t])
    return np.array(rs, np.float32), np.array(os_, np.float32)


def write_trace(path, resets, obs):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", len(obs), obs.shape[1]))
        f.write(np.concatenate([resets[:, None], obs], 1).astype("<f4").tobytes())


def python_reference(params, resets, obs, votemap=False):
    pol = NumpyGRUPolicy(params)
    vm = VoteMap(16) if votemap else None
    logits, filt = [], []
    for k in range(len(obs)):
        if resets[k] > 0.5:
            pol.reset(1)
            if vm:
                vm.reset(1)
        x = obs[k:k + 1]
        if vm:
            x = vm.step(x)
            filt.append(x[0])
        logits.append(pol.step(x)[0])
    return np.array(logits), (np.array(filt) if vm else None)


def run_native(model_path, resets, obs, votemap=False, cli=CLI):
    with tempfile.TemporaryDirectory() as td:
        tin, tout = Path(td) / "in.trc", Path(td) / "out.bin"
        write_trace(tin, resets, obs)
        cmd = [str(cli), "run", str(model_path), str(tin), str(tout)] + (["--votemap"] if votemap else [])
        subprocess.run(cmd, check=True, capture_output=True)
        y = np.frombuffer(tout.read_bytes(), "<f4")
    return y


def compare(model_path, n_eps=20, noise=0.05, votemap=False, tol=1e-4):
    params = load_params(str(model_path))
    A = params["head_w"].shape[0]
    resets, obs = make_trace(n_eps, noise)
    ref, rfilt = python_reference(params, resets, obs, votemap)
    y = run_native(model_path, resets, obs, votemap)
    w = A + (55 if votemap else 0)
    y = y.reshape(len(obs), w)
    cl = y[:, :A]
    out = {"steps": len(obs), "max_abs_logit_diff": float(np.abs(cl - ref).max()),
           "action_agreement": float((cl.argmax(1) == ref.argmax(1)).mean()), "tolerance": tol}
    if votemap:
        out["filter_mismatch_values"] = int((y[:, A:] != rfilt).sum())
    out["pass"] = out["max_abs_logit_diff"] <= tol and out["action_agreement"] == 1.0 and \
        out.get("filter_mismatch_values", 0) == 0
    return out


def run_wasm(model_path, resets, obs, votemap=False):
    wasm = ROOT / "runtime" / "wasm" / "pico2.wasm"
    script = ROOT / "tools" / "wasm_run_trace.js"
    with tempfile.TemporaryDirectory() as td:
        tin, tout = Path(td) / "in.trc", Path(td) / "out.bin"
        write_trace(tin, resets, obs)
        cmd = ["node", str(script), str(wasm), str(model_path), str(tin), str(tout)] + (["--votemap"] if votemap else [])
        subprocess.run(cmd, check=True, capture_output=True)
        return np.frombuffer(tout.read_bytes(), "<f4")


def compare_native_wasm(model_path, n_eps=20, noise=0.05, votemap=False):
    resets, obs = make_trace(n_eps, noise)
    a = run_native(model_path, resets, obs, votemap)
    b = run_wasm(model_path, resets, obs, votemap)
    params = load_params(str(model_path))
    ref, _ = python_reference(params, resets, obs, votemap)
    A = params["head_w"].shape[0]
    w = A + (55 if votemap else 0)
    bl = b.reshape(len(obs), w)[:, :A]
    return {"steps": len(obs), "native_vs_wasm_bitwise_equal": bool(np.array_equal(a, b)),
            "max_abs_diff_native_wasm": float(np.abs(a - b).max()),
            "wasm_vs_python_max_abs_logit_diff": float(np.abs(bl - ref).max()),
            "wasm_vs_python_action_agreement": float((bl.argmax(1) == ref.argmax(1)).mean())}
