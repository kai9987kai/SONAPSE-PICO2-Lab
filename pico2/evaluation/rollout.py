"""Batched closed-loop rollouts, DAgger labelling and belief-target recording.

An *agent spec* is a picklable tuple so rollouts can run in worker processes:
  ("expert",)                         MapperExpert acting on what it observes (noisy if corrupted)
  ("oracle",)                         privileged full-map BFS (upper reference)
  ("net", params, filter_name|None)   NumPy GRU policy (optionally behind the VoteMap hybrid filter)
  ("mix", params, beta)               DAgger mixture: expert (clean) with prob beta per step, else net
Every agent receives ONLY the 55-d (possibly corrupted) observation, except the privileged oracle.
Labels (`record=True`) always come from a MapperExpert that observes the *clean* frame stream of the same
trajectory (training-time privileged supervision; never available to the student at inference).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..architectures.numpy_policy import NumpyGRUPolicy
from ..environments.corruption import Corruptor
from ..environments.expert import MapperExpert, OracleBFS
from ..environments.gridworld import CONDITIONS, OBS_DIM, make_env
from ..memory.belief_filter import VoteMap

AUX = 81


def _make_filter(name):
    if name in (None, "none"):
        return None
    if name == "votemap16":
        return VoteMap(16)
    if name == "votemap20":
        return VoteMap(20)
    raise ValueError(name)


def _run_chunk(args):
    spec, seeds, condition, mech, level, record, eps_seed = args
    B = len(seeds)
    flip = level if mech == "flip" else 0.0
    envs = [make_env(s, condition, noise=flip) for s in seeds]
    cors = [Corruptor(mech, level, s) for s in seeds]
    size = CONDITIONS[condition]["size"]
    span = 2 * size + 21
    lab = [MapperExpert(span=span, seed=s) for s in seeds] if (record or spec[0] in ("mix",)) else None
    actors = None
    net = filt = None
    oracle = OracleBFS()
    if spec[0] == "expert":
        actors = [MapperExpert(span=span, seed=s) for s in seeds]
    elif spec[0] in ("net", "mix"):
        net = NumpyGRUPolicy(spec[1])
        net.reset(B)
        filt = _make_filter(spec[2]) if spec[0] == "net" else None
        if filt:
            filt.reset(B)
    rng = np.random.default_rng(eps_seed)
    T = max(CONDITIONS[condition]["max_steps"], 1)
    if record:
        rec_obs = np.zeros((B, T, OBS_DIM), np.uint8)
        rec_clean = np.zeros((B, T, OBS_DIM), np.uint8)
        rec_act = np.full((B, T), -1, np.int8)
        rec_occ = np.zeros((B, T, AUX), np.uint8)
        rec_res = np.zeros((B, T, AUX), np.uint8)
        rec_vis = np.zeros((B, T, AUX), np.uint8)
        rec_fr = np.zeros((B, T), np.int8)
    agree = np.zeros(B)
    nlab = np.zeros(B)
    alive = np.ones(B, bool)
    first_coll = np.full(B, -1)
    t = 0
    while alive.any():
        obs = np.zeros((B, OBS_DIM), np.float32)
        cln = np.zeros((B, OBS_DIM), np.float32)
        for b in range(B):
            if alive[b]:
                o, c = envs[b].obs_pair()
                obs[b] = cors[b](o)
                cln[b] = c
        labels = np.full(B, -1)
        if lab is not None:
            for b in range(B):
                if alive[b]:
                    lab[b].observe(cln[b])
                    labels[b] = lab[b].act()
                    if record:
                        occ, res, vis, fr = lab[b].aux_targets()
                        rec_occ[b, t], rec_res[b, t], rec_vis[b, t], rec_fr[b, t] = occ, res, vis, fr
        if record:
            rec_obs[:, t] = obs.astype(np.uint8)
            rec_clean[:, t] = cln.astype(np.uint8)
            rec_act[:, t] = np.where(alive, labels, -1)
        # choose actions
        if spec[0] == "expert":
            acts = np.zeros(B, int)
            for b in range(B):
                if alive[b]:
                    actors[b].observe(obs[b])
                    acts[b] = actors[b].act()
        elif spec[0] == "oracle":
            acts = np.array([oracle.act(e) if alive[b] else 0 for b, e in enumerate(envs)])
        else:
            x = filt.step(obs) if filt else obs
            logits = net.step(x)
            acts = logits.argmax(-1)
            if spec[0] == "mix":
                use_exp = rng.random(B) < spec[2]
                acts = np.where(use_exp, labels, acts)
        if lab is not None:
            m = alive & (labels >= 0)
            agree += m & (acts == labels)
            nlab += m
        for b in range(B):
            if alive[b]:
                a = int(acts[b])
                if spec[0] == "expert":
                    actors[b].commit(a)
                if lab is not None:
                    lab[b].commit(a)
                envs[b].step(a)
                if envs[b].collected > 0 and first_coll[b] < 0:
                    first_coll[b] = envs[b].t
                if envs[b].done:
                    alive[b] = False
        t += 1
    res = {
        "seed": np.array(seeds),
        "success": np.array([e.success for e in envs]),
        "collected": np.array([e.collected for e in envs]),
        "n_res": np.array([e.n_res for e in envs]),
        "steps": np.array([e.t for e in envs]),
        "bumps": np.array([e.bumps for e in envs]),
        "agree": agree, "nlab": nlab,
    }
    if record:
        res.update(obs=rec_obs, clean=rec_clean, act=rec_act, occ=rec_occ, res=rec_res, vis=rec_vis, fr=rec_fr)
    return res


def _cat(parts):
    out = {}
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts])
    return out


_POOL = None
_POOL_N = 0


def _worker_init():
    # keep workers lean: no BLAS thread oversubscription
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _get_pool(n):
    """One persistent pool per process (re-creating pools per call exhausted Windows resources)."""
    global _POOL, _POOL_N
    if _POOL is None or _POOL_N != n:
        if _POOL is not None:
            _POOL.shutdown(wait=True)
        import multiprocessing as mp
        _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"), initializer=_worker_init)
        _POOL_N = n
    return _POOL


def default_workers() -> int:
    return int(os.environ.get("PICO2_WORKERS", max(1, min(4, (os.cpu_count() or 2) - 2))))


def rollout(spec, seeds, condition="default", mech="flip", level=0.0, record=False, workers=None,
            chunk=64, eps_seed=0):
    seeds = list(seeds)
    workers = workers or default_workers()
    chunks = [(spec, seeds[i:i + chunk], condition, mech, level, record, eps_seed + i)
              for i in range(0, len(seeds), chunk)]
    if workers <= 1 or len(chunks) == 1:
        parts = [_run_chunk(c) for c in chunks]
    else:
        parts = list(_get_pool(workers).map(_run_chunk, chunks))
    return _cat(parts)


def summary(r) -> dict:
    n = len(r["success"])
    s = r["success"].astype(float)
    k = int(s.sum())
    from .stats import wilson
    lo, hi = wilson(k, n)
    return {
        "n": n, "success": k / n, "ci95": [lo, hi], "wins": k,
        "collected_frac": float((r["collected"] / r["n_res"]).mean()),
        "bumps_per_ep": float(r["bumps"].mean()),
        "steps_mean": float(r["steps"].mean()),
        "steps_per_resource": float(r["steps"].sum() / max(1, r["collected"].sum())),
        "onpolicy_action_agreement": float(r["agree"].sum() / max(1, r["nlab"].sum())) if r["nlab"].sum() else None,
    }
