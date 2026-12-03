"""P2-014 (exploratory pilot): delayed-cue memory, connectome-style vs conventional recurrent cells.

Task v2 (see `batch`): at t=0 one of K=4 cues is shown with a marker bit.  For `delay` steps the agent sees
distractor cues in the SAME channel (w.p. 0.3 per step, no marker) plus 8 random noise bits, and must ignore them.
(v1 put distractors in a separate channel; a plain GRU scored 100% at every delay up to 480 on seed 0 — a ceiling,
archived in evidence/p2_014_v1_easy_ceiling.json.)  At the final step a "decide" bit is set and the
agent must output the original cue.  Success = correct decision.  Chance = 25%.

Arms (parameter-matched to ~4.6-5.2k recurrent+head params):
  gru      dense GRU
  lstm     dense LSTM
  ssm      diagonal linear state-space recurrence (h' = a*h + B x, a = sigmoid(learned)), readout MLP-free
  mtgru    multi-timescale GRU: per-unit fixed leak bank alpha in [1, 1/64]: h' = (1-alpha) h + alpha GRU(x, h)
  conn     block-sparse "connectome" GRU: 4 regions, w_hh masked to chain + feedback + self blocks (vectorised)
  latch    explicit finite memory (algorithmic): stores the t=0 observation (16 bits of state); upper reference
Training (v3): delay ~ U(2, cap), cap ramping 5 -> 120 over the first 60% of 2,500 steps; test at delays 10, 30, 60, 120, 240, 480 (240/480 = extrapolation).
Seeds: 3 per arm (pilot; seed count for confirmation to be set from pilot variance).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
K, NOISE = 4, 8
D = K + 1 + NOISE + 1
DELAYS = [10, 30, 60, 120, 240, 480]


def batch(n, delay, g):
    """v2 (hard): distractor cues appear in the SAME one-hot channel as the true cue (w.p. 0.3 per step); only a
    marker bit at t=0 identifies the true cue, so the cell must gate-in once and ignore identical later inputs.
    Plus 8 random noise bits.  Layout: [cue one-hot K | marker | noise NOISE | decide]."""
    T = delay + 2
    x = torch.zeros(n, T, D)
    cue = torch.randint(0, K, (n,), generator=g)
    flash = torch.rand(n, T, generator=g) < 0.3
    fc = torch.randint(0, K, (n, T), generator=g)
    x[:, :, :K] = F.one_hot(fc, K).float() * flash[..., None]
    x[:, 0, :K] = F.one_hot(cue, K).float()
    x[:, 0, K] = 1
    x[:, -1, :K] = 0
    x[:, :, K + 1:K + 1 + NOISE] = (torch.rand(n, T, NOISE, generator=g) < 0.5).float()
    x[:, -1, -1] = 1
    return x, cue


class MT(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.cell = nn.GRUCell(D, H)
        self.register_buffer("alpha", torch.logspace(0, -math.log10(64), H))
        self.H = H

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.H)
        for t in range(x.shape[1]):
            h = (1 - self.alpha) * h + self.alpha * self.cell(x[:, t], h)
        return h


class Conn(nn.Module):
    """Block-sparse recurrent GRU: H = R*S units; w_hh masked to self, chain (r-1 -> r), feedback (r+1 -> r)."""
    def __init__(self, H, R=4):
        super().__init__()
        self.cell = nn.GRUCell(D, H)
        S = H // R
        m = torch.zeros(H, H)
        for r in range(R):
            for s in (r - 1, r, r + 1):
                if 0 <= s < R:
                    m[r * S:(r + 1) * S, s * S:(s + 1) * S] = 1
        self.register_buffer("mask", m.repeat(3, 1))
        self.H = H

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.H)
        c = self.cell
        w_hh = c.weight_hh * self.mask
        for t in range(x.shape[1]):
            h = torch._VF.gru_cell(x[:, t], h, c.weight_ih, w_hh, c.bias_ih, c.bias_hh)
        return h

    def n_effective(self):
        return int(self.mask.sum()) + self.cell.weight_ih.numel() + 2 * self.cell.bias_ih.numel()


class SSM(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.B = nn.Linear(D, H)
        self.a = nn.Parameter(torch.linspace(0, 6, H))
        self.mix = nn.Linear(H, H)
        self.H = H

    def forward(self, x):
        a = torch.sigmoid(self.a)
        u = self.B(x)
        h = x.new_zeros(x.shape[0], self.H)
        for t in range(x.shape[1]):
            h = a * h + (1 - a) * u[:, t]
        return torch.tanh(self.mix(h))


class Model(nn.Module):
    def __init__(self, kind, H):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.core = nn.GRU(D, H, batch_first=True)
        elif kind == "lstm":
            self.core = nn.LSTM(D, H, batch_first=True)
        elif kind == "mtgru":
            self.core = MT(H)
        elif kind == "conn":
            self.core = Conn(H)
        elif kind == "ssm":
            self.core = SSM(H)
        self.head = nn.Linear(H, K)

    def forward(self, x):
        if self.kind in ("gru", "lstm"):
            h = self.core(x)[0][:, -1]
        else:
            h = self.core(x)
        return self.head(h)

    def n_params(self):
        n = sum(p.numel() for p in self.parameters())
        if self.kind == "conn":
            c = self.core.cell
            n = n - c.weight_hh.numel() + int(self.core.mask.sum())
        return n


HID = {"gru": 32, "lstm": 27, "mtgru": 32, "conn": 40, "ssm": 56}


def train_eval(kind, seed, steps=2500, n_test=1000):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = Model(kind, HID[kind])
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    t0 = time.time()
    for it in range(steps):
        # v3 delay curriculum (identical for every cell): cap ramps 5 -> 120 over the first 60% of steps
        cap = int(5 + (120 - 5) * min(1.0, it / (0.6 * steps)))
        d = int(torch.randint(2, cap + 1, (1,), generator=g))
        x, y = batch(64, d, g)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    res = {}
    gt = torch.Generator().manual_seed(10_000 + seed)
    with torch.no_grad():
        for d in DELAYS:
            ok = 0
            for _ in range(n_test // 250):
                x, y = batch(250, d, gt)
                ok += int((m(x).argmax(-1) == y).sum())
            res[d] = ok / n_test
    return {"kind": kind, "seed": seed, "params": m.n_params(), "train_s": round(time.time() - t0, 1), "acc": res}


def main():
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    out = ROOT / "evidence" / "p2_014_delayed_cue_pilot.json"
    done = json.loads(out.read_text()) if out.exists() else {"runs": []}
    have = {(r["kind"], r["seed"]) for r in done["runs"]}
    for seed in range(3):
        for kind in ["gru", "lstm", "ssm", "mtgru", "conn"]:
            if (kind, seed) in have:
                continue
            r = train_eval(kind, seed)
            done["runs"].append(r)
            out.write_text(json.dumps(done, indent=1))
            print(json.dumps(r), flush=True)
    done["latch"] = {"params": 0, "state_bits": 16, "acc": {d: 1.0 for d in DELAYS},
                     "note": "explicit memory stores the t=0 frame; correct by construction"}
    done["protocol"] = __doc__
    out.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
