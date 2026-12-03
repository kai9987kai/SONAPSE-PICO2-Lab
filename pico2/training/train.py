"""PICO2 training: behaviour cloning on MapperExpert data -> DAgger rounds (noisy on-policy states, clean-expert
labels) -> optional INT4/INT8 quantisation-aware fine-tuning.  Every loss term is independently switchable:

L = L_action + l_occ L_occ + l_res L_res + l_vis L_vis + l_fr L_frontier + l_pred L_pred + l_cons L_consistency
    (+ quantisation via fake-quant STE during the QAT phase)

Consistency (when l_cons > 0): the same trajectory is run twice, clean and corrupted;
  L_cons = MSE(h_corrupt, stopgrad(h_clean)) + KL(stopgrad(pi_clean) || pi_corrupt)
Corruption augmentation is applied on the fly to the 50 sensor values of each training episode, according to
the noise schedule (see `noise_level`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..architectures.torch_model import Pico2Net, n_deploy_params
from ..environments.gridworld import TRAIN0
from ..evaluation.rollout import rollout

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "cache"

DEFAULT = dict(
    name="pico2", seed=0, hidden=64, enc=0, cell="gru",
    aux={"occ": 0.0, "res": 0.0, "vis": 0.0, "fr": 0.0, "pred": 0.0},
    cons=0.0,
    noise={"schedule": "none", "pmax": 0.0, "mech": "flip", "clean_frac": 0.25},
    qat_bits=4,
    n_expert=6000, dagger_rounds=3, dagger_eps=2500, dagger_beta=(0.5, 0.25, 0.0, 0.0, 0.0, 0.0),
    epochs0=12, epochs_round=5, epochs_qat=5, lr=3e-3, batch=128, threads=4,
)


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def cfg_hash(cfg) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- data
def expert_dataset(n: int, offset: int = 0):
    """Clean MapperExpert demonstrations on train seeds [offset, offset+n). Cached (npz) by (n, offset)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"expert_n{n}_o{offset}.npz"
    if p.exists():
        return dict(np.load(p))
    r = rollout(("expert",), range(TRAIN0 + offset, TRAIN0 + offset + n), record=True)
    d = {k: r[k] for k in ("obs", "clean", "act", "occ", "res", "vis", "fr")}
    np.savez_compressed(p, **d)
    return d


def cat_data(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


# ---------------------------------------------------------------- noise schedule
def noise_level(sched: dict, progress: float, rng: np.random.Generator, n: int) -> np.ndarray:
    """Per-episode corruption level for a batch.  progress in [0,1] over the whole training run.
    none: 0 | fixed: pmax | uniform: U(0,pmax) | curriculum: stage max in [0, .02, .05, .10, pmax] by progress
    A fraction `clean_frac` of episodes is always left clean (fixed/uniform/curriculum)."""
    s = sched.get("schedule", "none")
    if s == "none" or sched.get("pmax", 0) <= 0:
        return np.zeros(n)
    pmax = sched["pmax"]
    if s == "fixed":
        p = np.full(n, pmax)
    elif s == "uniform":
        p = rng.uniform(0, pmax, n)
    elif s == "curriculum":
        stages = [0.0, 0.02, 0.05, 0.10, pmax]
        cap = stages[min(len(stages) - 1, int(progress * len(stages)))]
        p = rng.uniform(0, cap, n) if cap > 0 else np.zeros(n)
    else:
        raise ValueError(s)
    p[rng.random(n) < sched.get("clean_frac", 0.25)] = 0
    return p


def corrupt_torch(x: torch.Tensor, p: torch.Tensor, mech: str, gen: torch.Generator) -> torch.Tensor:
    """x [B,T,55] clean (or already noisy) frames; p [B] level.  Only sensor dims 0..49 are modified."""
    B, T, _ = x.shape
    s = x[..., :50]
    pp = p.view(B, 1, 1)
    if mech == "mixed":
        mk = torch.randint(0, 4, (B,), generator=gen)
    else:
        mk = torch.full((B,), {"flip": 0, "false_wall": 1, "miss_wall": 2, "dropout": 3}[mech])
    u = torch.rand(B, T, 50, generator=gen)
    flip = (u < pp) & (mk.view(B, 1, 1) == 0)
    wallmask = torch.zeros(50, dtype=torch.bool)
    wallmask[:25] = True
    fw = (u < pp) & (mk.view(B, 1, 1) == 1) & wallmask & (s < 0.5)
    mw = (u < pp) & (mk.view(B, 1, 1) == 2) & wallmask & (s > 0.5)
    drop = (torch.rand(B, T, 1, generator=gen) < pp) & (mk.view(B, 1, 1) == 3)
    s2 = torch.where(flip | fw | mw, 1 - s, s)
    s2 = torch.where(drop, torch.zeros_like(s2), s2)
    return torch.cat([s2, x[..., 50:]], -1)


# ---------------------------------------------------------------- training
def _epoch(net, opt, data, cfg, progress0, progress1, rng, gen, log):
    N = len(data["act"])
    idx = rng.permutation(N)
    B = cfg["batch"]
    aux_w = cfg["aux"]
    net.train()
    tot = {}
    nb = 0
    nbatches = max(1, (N + B - 1) // B)
    for bi, i in enumerate(range(0, N, B)):
        j = idx[i:i + B]
        act = torch.from_numpy(data["act"][j].astype(np.int64))
        mask = act >= 0
        Tm = int(mask.any(0).nonzero().max()) + 1
        act, mask = act[:, :Tm], mask[:, :Tm]
        obs = torch.from_numpy(data["obs"][j, :Tm].astype(np.float32))
        clean = torch.from_numpy(data["clean"][j, :Tm].astype(np.float32))
        prog = progress0 + (progress1 - progress0) * bi / nbatches
        p = torch.from_numpy(noise_level(cfg["noise"], prog, rng, len(j)).astype(np.float32))
        x = corrupt_torch(obs, p, cfg["noise"]["mech"], gen) if float(p.max()) > 0 else obs
        logits, h = net(x)
        m = mask.float()
        msum = m.sum().clamp(min=1)
        L = {"action": (F.cross_entropy(logits.reshape(-1, 4), act.clamp(min=0).reshape(-1), reduction="none")
                        * m.reshape(-1)).sum() / msum}
        if any(v > 0 for v in aux_w.values()):
            ao = net.aux_out(h, act)
            if aux_w.get("occ", 0) > 0:
                tgt = torch.from_numpy(data["occ"][j, :Tm].astype(np.int64))
                ce = F.cross_entropy(ao["occ"].reshape(-1, 3), tgt.reshape(-1), reduction="none").view(*tgt.shape)
                L["occ"] = (ce.mean(-1) * m).sum() / msum
            for k in ("res", "vis"):
                if aux_w.get(k, 0) > 0:
                    tgt = torch.from_numpy(data[k][j, :Tm].astype(np.float32))
                    bce = F.binary_cross_entropy_with_logits(ao[k], tgt, reduction="none").mean(-1)
                    L[k] = (bce * m).sum() / msum
            if aux_w.get("fr", 0) > 0:
                tgt = torch.from_numpy(data["fr"][j, :Tm].astype(np.int64))
                ce = F.cross_entropy(ao["fr"].reshape(-1, 5), tgt.reshape(-1), reduction="none").view(*tgt.shape)
                L["fr"] = (ce * m).sum() / msum
            if aux_w.get("pred", 0) > 0 and Tm > 1:
                nxt = clean[:, 1:, :50]
                m2 = (mask[:, 1:] & mask[:, :-1]).float()
                bce = F.binary_cross_entropy_with_logits(ao["pred"][:, :-1], nxt, reduction="none").mean(-1)
                L["pred"] = (bce * m2).sum() / m2.sum().clamp(min=1)
        if cfg["cons"] > 0 and float(p.max()) > 0:
            lc, hc = net(clean)
            hm = (((h - hc.detach()) ** 2).mean(-1) * m).sum() / msum
            kl = (F.kl_div(F.log_softmax(logits, -1), F.softmax(lc.detach(), -1), reduction="none").sum(-1)
                  * m).sum() / msum
            L["cons"] = hm + kl
        loss = L["action"] + sum(aux_w.get(k, 0) * v for k, v in L.items() if k in aux_w) + \
            cfg["cons"] * L.get("cons", 0.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        for k, v in L.items():
            tot[k] = tot.get(k, 0.0) + float(v.detach()) if torch.is_tensor(v) else tot.get(k, 0.0) + float(v)
        nb += 1
    log.append({k: round(v / nb, 5) for k, v in tot.items()})


def train_agent(over: dict, out_dir: Path | None = None, verbose=True):
    cfg = merge(DEFAULT, over)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 17)
    gen = torch.Generator().manual_seed(cfg["seed"] + 23)
    t0 = time.time()
    data = expert_dataset(cfg["n_expert"])
    net = Pico2Net(cfg["hidden"], cfg["enc"], tuple(k for k, v in cfg["aux"].items() if v > 0), cfg["cell"])
    total_epochs = cfg["epochs0"] + cfg["dagger_rounds"] * cfg["epochs_round"] + cfg["epochs_qat"]
    log, ep = [], 0

    def run_epochs(n, lr):
        nonlocal ep
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, n))
        for _ in range(n):
            _epoch(net, opt, data, cfg, ep / total_epochs, (ep + 1) / total_epochs, rng, gen, log)
            sched.step()
            ep += 1
            if verbose:
                print(f"  [{cfg['name']}] ep {ep}/{total_epochs} {log[-1]} n={len(data['act'])} "
                      f"{time.time() - t0:.0f}s", flush=True)

    run_epochs(cfg["epochs0"], cfg["lr"])
    off = 500_000 + 100_000 * cfg["seed"]  # DAgger seeds: disjoint from the expert set, still in train split
    for k in range(cfg["dagger_rounds"]):
        params, _ = net.export_params()
        beta = cfg["dagger_beta"][k] if k < len(cfg["dagger_beta"]) else 0.0
        # on-policy states: half the episodes at the schedule's current noise level, half clean
        prog = ep / total_epochs
        lv = float(noise_level({**cfg["noise"], "clean_frac": 0.0}, prog, rng, 1)[0]) \
            if cfg["noise"]["schedule"] != "none" else 0.0
        n = cfg["dagger_eps"]
        seeds = range(TRAIN0 + off + k * n, TRAIN0 + off + (k + 1) * n)
        sl = list(seeds)
        parts = []
        for grp, level in ((sl[: n // 2], lv), (sl[n // 2:], 0.0)):
            mech = "flip" if cfg["noise"]["mech"] in ("flip", "mixed") else "flip"
            r = rollout(("mix", params, beta), grp, mech=mech, level=level, record=True, eps_seed=cfg["seed"] * 7 + k)
            parts.append({kk: r[kk] for kk in data})
        for pt in parts:
            data = cat_data(data, pt)
        run_epochs(cfg["epochs_round"], cfg["lr"] * 0.5)
    if cfg["qat_bits"]:
        net.bits = cfg["qat_bits"]
        run_epochs(cfg["epochs_qat"], cfg["lr"] * 0.2)
    net.eval()
    info = {"cfg": cfg, "cfg_hash": cfg_hash(cfg), "train_seconds": round(time.time() - t0, 1),
            "n_train_episodes": int(len(data["act"])), "deploy_params": n_deploy_params(net), "log": log}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out_dir / "model.pt")
        (out_dir / "train_info.json").write_text(json.dumps(info, indent=1))
    return net, info


def load_net(out_dir: Path) -> Pico2Net:
    info = json.loads((out_dir / "train_info.json").read_text())
    cfg = info["cfg"]
    net = Pico2Net(cfg["hidden"], cfg["enc"], tuple(k for k, v in cfg["aux"].items() if v > 0), cfg["cell"])
    net.load_state_dict(torch.load(out_dir / "model.pt", weights_only=True))
    net.bits = cfg["qat_bits"] or None
    net.eval()
    return net
