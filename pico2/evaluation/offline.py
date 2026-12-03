"""Offline per-step action accuracy (teacher forcing on held-out clean MapperExpert trajectories).

Definition used throughout PICO2 reports ("action accuracy"):
  fraction of valid steps on validation/test expert trajectories where argmax(policy) == expert action,
  the policy observing the trajectory's frames with flip corruption at level p applied independently per bit
  (p = 0 -> clean).  Labels are always the clean expert's actions.  This is NOT closed-loop success; both are
  reported, because high imitation accuracy does not guarantee task completion.
"""
from __future__ import annotations

import numpy as np

from ..architectures.numpy_policy import NumpyGRUPolicy
from ..environments.gridworld import TEST0, VAL0
from .rollout import rollout

_CACHE = {}


def expert_trajs(split: str, n: int):
    key = (split, n)
    if key not in _CACHE:
        base = VAL0 if split == "val" else TEST0
        r = rollout(("expert",), range(base + 500_000, base + 500_000 + n), record=True)
        _CACHE[key] = (r["obs"].astype(np.float32), r["act"].astype(np.int64))
    return _CACHE[key]


def action_accuracy(params: dict, split="val", n=500, p=0.0, seed=0, filt=None) -> float:
    obs, act = expert_trajs(split, n)
    x = obs.copy()
    if p > 0:
        rng = np.random.default_rng(seed)
        f = rng.random(x[..., :50].shape) < p
        x[..., :50] = np.where(f, 1 - x[..., :50], x[..., :50])
    pol = NumpyGRUPolicy(params)
    pol.reset(len(x))
    if filt is not None:
        filt.reset(len(x))
    ok = tot = 0
    for t in range(x.shape[1]):
        m = act[:, t] >= 0
        if not m.any():
            break
        xt = filt.step(x[:, t]) if filt is not None else x[:, t]
        a = pol.step(xt).argmax(-1)
        ok += int((a[m] == act[m, t]).sum())
        tot += int(m.sum())
    return ok / max(1, tot)
