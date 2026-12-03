"""Training-time PICO2 network: GRU belief core + policy head + removable auxiliary belief heads.

Deployed path (exported, runs in C99/WASM):  [optional ReLU encoder] -> GRU(H) -> policy head (4 logits)
Training-only heads (never needed at inference; optionally exported for diagnostics):
  occ  : 9x9 egocentric belief map, 3 classes {unknown, free, wall}       (81 x 3 logits)
  res  : 9x9 remembered-resource map                                      (81 logits, BCE)
  vis  : 9x9 visited-cell map                                             (81 logits, BCE)
  fr   : direction to the nearest frontier (4 actions + none)             (5 logits)
  pred : next clean sensor frame given (h_t, a_t)                         (50 logits, BCE)
Fake quantisation (straight-through estimator) follows pico2.quantisation.quant exactly, including the f16
rounding of the per-row scale, so the exported integer model reproduces the trained forward pass.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..environments.gridworld import N_ACT, OBS_DIM

QMAX = {4: 7, 8: 127}


def fake_quant(w: torch.Tensor, bits: int | None) -> torch.Tensor:
    if not bits:
        return w
    qmax = QMAX[bits]
    m = w.detach().abs().amax(dim=1, keepdim=True)
    s = torch.where(m > 0, m / qmax, torch.ones_like(m)).half().float()
    s = torch.clamp(s, min=6.0e-8)
    q = torch.clamp(torch.round(w / s), -qmax - 1, qmax) * s
    return w + (q - w).detach()


class Pico2Net(nn.Module):
    def __init__(self, hidden=64, enc=0, aux=("occ", "res", "vis", "fr", "pred"), cell="gru"):
        super().__init__()
        self.H, self.E, self.cell = hidden, enc, cell
        D = OBS_DIM
        if enc:
            self.enc = nn.Linear(D, enc)
            D = enc
        self.rnn = nn.GRU(D, hidden, batch_first=True) if cell == "gru" else nn.LSTM(D, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_ACT)
        self.aux_names = tuple(aux)
        heads = {"occ": 81 * 3, "res": 81, "vis": 81, "fr": 5}
        self.aux = nn.ModuleDict({k: nn.Linear(hidden, heads[k]) for k in aux if k in heads})
        if "pred" in aux:
            self.pred = nn.Linear(hidden + N_ACT, 50)
        self.bits = None

    def _w(self, w):
        return fake_quant(w, self.bits)

    def core(self, x):
        if self.E:
            x = F.relu(F.linear(x, self._w(self.enc.weight), self.enc.bias))
        if self.cell == "gru":
            r = self.rnn
            h, _ = torch._VF.gru(x, torch.zeros(1, x.shape[0], self.H, device=x.device),
                                 [self._w(r.weight_ih_l0), self._w(r.weight_hh_l0), r.bias_ih_l0, r.bias_hh_l0],
                                 True, 1, 0.0, self.training, False, True)
        else:
            h, _ = self.rnn(x)
        return h

    def forward(self, x):
        h = self.core(x)
        logits = F.linear(h, self._w(self.head.weight), self.head.bias)
        return logits, h

    def aux_out(self, h, actions=None):
        out = {k: m(h) for k, m in self.aux.items()}
        if hasattr(self, "pred") and actions is not None:
            a = F.one_hot(actions.clamp(min=0).long(), N_ACT).float()
            out["pred"] = self.pred(torch.cat([h, a], -1))
        return out

    @torch.no_grad()
    def export_params(self, bits=None, include_aux=False):
        """Float32 numpy parameters with weights dequantised under the deployment convention, plus integer codes."""
        from ..quantisation.quant import dequantise, quantise
        def W(t):
            w = t.detach().cpu().numpy().astype("float32")
            if not bits:
                return w, None, None
            q, s = quantise(w, bits)
            return dequantise(q, s), q, s
        if self.cell != "gru":
            raise ValueError("only GRU cells are exportable to the C runtime")
        p, codes = {}, {}
        mats = {"w_ih": self.rnn.weight_ih_l0, "w_hh": self.rnn.weight_hh_l0, "head_w": self.head.weight}
        if self.E:
            mats["enc_w"] = self.enc.weight
            p["enc_b"] = self.enc.bias.detach().numpy().astype("float32")
        if include_aux:
            for k, m in self.aux.items():
                mats[f"{k}_w"] = m.weight
                p[f"{k}_b"] = m.bias.detach().numpy().astype("float32")
        for k, t in mats.items():
            w, q, s = W(t)
            p[k] = w
            if q is not None:
                codes[k] = (q, s)
        p["b_ih"] = self.rnn.bias_ih_l0.detach().numpy().astype("float32")
        p["b_hh"] = self.rnn.bias_hh_l0.detach().numpy().astype("float32")
        p["head_b"] = self.head.bias.detach().numpy().astype("float32")
        return p, codes


def n_deploy_params(net: Pico2Net) -> int:
    n = sum(t.numel() for t in net.rnn.parameters()) + sum(t.numel() for t in net.head.parameters())
    if net.E:
        n += sum(t.numel() for t in net.enc.parameters())
    return n
