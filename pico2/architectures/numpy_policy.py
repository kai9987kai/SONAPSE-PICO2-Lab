"""NumPy reference forward pass for deployed PICO2 / PICO1 recurrent policies (used for rollouts and as the
parity reference for the C99 and WASM runtimes).

Parameter dict (float32, already dequantised where applicable):
  enc_w [E, D], enc_b [E]           optional ReLU encoder (absent when E = 0)
  w_ih [3H, In], w_hh [3H, H], b_ih [3H], b_hh [3H]   GRU (PyTorch gate order r, z, n)
  head_w [A, H], head_b [A]
GRU: r = sig(Wir x + bir + Whr h + bhr); z = sig(Wiz x + biz + Whz h + bhz);
     n = tanh(Win x + bin + r * (Whn h + bhn)); h' = (1 - z) * n + z * h
"""
from __future__ import annotations

import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyGRUPolicy:
    def __init__(self, params: dict, name: str = "net"):
        self.p = {k: np.asarray(v, np.float32) for k, v in params.items()}
        self.H = self.p["w_hh"].shape[1]
        self.name = name
        self.h = None

    def reset(self, batch: int = 1):
        self.h = np.zeros((batch, self.H), np.float32)

    def step(self, x: np.ndarray) -> np.ndarray:
        P, H = self.p, self.H
        x = np.asarray(x, np.float32)
        if "enc_w" in P:
            x = np.maximum(x @ P["enc_w"].T + P["enc_b"], 0)
        gi = x @ P["w_ih"].T + P["b_ih"]
        gh = self.h @ P["w_hh"].T + P["b_hh"]
        r = _sig(gi[:, :H] + gh[:, :H])
        z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        self.h = ((1 - z) * n + z * self.h).astype(np.float32)
        return self.h @ P["head_w"].T + P["head_b"]

    def aux(self, name: str) -> np.ndarray | None:
        """Diagnostic heads (only present in diagnostic exports)."""
        if f"{name}_w" not in self.p:
            return None
        return self.h @ self.p[f"{name}_w"].T + self.p[f"{name}_b"]


def from_pico1(path: str) -> NumpyGRUPolicy:
    from ..formats.pico1 import load
    hdr, t = load(path)
    if hdr["model"]["kind"] != "gru":
        raise ValueError("only GRU PICO1 models are supported by the PICO2 reference path")
    p = {k: v[0] for k, v in t.items()}
    p = {"w_ih": p["w_ih"], "w_hh": p["w_hh"], "b_ih": p["b_ih"][0], "b_hh": p["b_hh"][0],
         "head_w": p["head_w"], "head_b": p["head_b"][0]}
    return NumpyGRUPolicy(p, name="pico1")
