"""VoteMap: a compact explicit belief memory used by the *hybrid* PICO2 agent (reported separately from the pure
neural agent).

Motivation: SONAPSE-PICO-ASCENT showed that an explicit invariant-gated consensus map (ASCE, 548 B) restores most
noisy-sensor performance.  VoteMap is an independent, simpler design in the same family (no code reused):

state (bit-packed in C, 292 bytes for T = 16):
  per torus cell (T x T, dead-reckoned coordinates mod T):
     wall vote  int4 in [-8, 7]   (+1 observed wall, -1 observed free, saturating)
     res  vote  int4 in [-8, 7]   (+1 observed resource, -1 observed empty; set to -8 when visited)
     visited    1 bit
  y, x (u8), gate flag (u8), reserved (u8)

Per step:
 1. dead-reckon: if a previous action exists and the target cell's wall vote <= 0, move.
 2. consistency check (before update): the gate opens permanently if any visible cell contradicts a
    confident belief (|vote| >= 2 with opposite sign), the agent's own cell reads as wall, or a resource is
    reported on a visited cell.
 3. update votes with the current frame.
 4. output: gate closed -> observation unchanged (exact clean identity, zero clean regression in static worlds);
    gate open -> wall = vote > 0 (vote == 0 -> observed bit), resource = res vote >= 2 and not visited and not
    believed wall; own cell is always free/no-resource.
The proprioceptive tail (obs[50:55]) is never modified.
"""
from __future__ import annotations

import numpy as np

from ..environments.gridworld import ACTIONS, VIEW, W


class VoteMap:
    name = "votemap16"

    def __init__(self, T: int = 16):
        self.T = T

    @property
    def state_bytes(self) -> int:
        return (self.T * self.T * 9 + 7) // 8 + 4

    def reset(self, batch: int = 1):
        T = self.T
        self.wv = np.zeros((batch, T, T), np.int8)
        self.rv = np.zeros((batch, T, T), np.int8)
        self.vis = np.zeros((batch, T, T), bool)
        self.pos = np.zeros((batch, 2), np.int64)
        self.gate = np.zeros(batch, bool)

    def filter_one(self, b: int, x: np.ndarray) -> np.ndarray:
        T = self.T
        la = x[50:54]
        a = int(np.argmax(la)) if la.max() > 0.5 else -1
        if a >= 0:
            ny, nx = (self.pos[b] + ACTIONS[a]) % T
            if self.wv[b, ny, nx] <= 0:
                self.pos[b] = (ny, nx)
        ry, rx = self.pos[b]
        iy = (ry + np.arange(-VIEW, VIEW + 1)) % T
        ix = (rx + np.arange(-VIEW, VIEW + 1)) % T
        g = np.ix_(iy, ix)
        ow = (x[:25].reshape(W, W) > 0.5)
        orr = (x[25:50].reshape(W, W) > 0.5)
        wv = self.wv[b][g].astype(np.int16)
        rv = self.rv[b][g].astype(np.int16)
        self.vis[b, ry, rx] = True
        vis = self.vis[b][g]
        if not self.gate[b]:
            bad = ((wv >= 2) & ~ow) | ((wv <= -2) & ow)
            if bad.any() or ow[VIEW, VIEW] or (orr & vis).any():
                self.gate[b] = True
        wv = np.clip(wv + np.where(ow, 1, -1), -8, 7)
        rv = np.clip(rv + np.where(orr, 1, -1), -8, 7)
        rv = np.where(vis, -8, rv)
        self.wv[b][g] = wv.astype(np.int8)
        self.rv[b][g] = rv.astype(np.int8)
        if not self.gate[b]:
            return x
        wall = np.where(wv > 0, True, np.where(wv < 0, False, ow))
        res = (rv >= 2) & ~vis & ~wall
        wall[VIEW, VIEW] = False
        res[VIEW, VIEW] = False
        y = x.copy()
        y[:25] = wall.ravel()
        y[25:50] = res.ravel()
        return y

    def step(self, obs: np.ndarray) -> np.ndarray:
        out = np.array(obs, np.float32, copy=True)
        for b in range(len(out)):
            out[b] = self.filter_one(b, out[b])
        return out
