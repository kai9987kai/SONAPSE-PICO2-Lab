"""Structured observation corruption.

All mechanisms act only on the 50 sensor values (wall + resource channels); the proprioceptive tail
(previous action, collected flag) is never corrupted.  Every mechanism is parameterised by a level p in [0, 1]
with the precise meaning below.  `flip` at level p is *identical* to the PICO1 `noise=p` definition and is applied
inside the env (same RNG stream); every other mechanism uses its own RNG seeded from (episode seed, mechanism).

| name        | meaning of level p                                                                   |
|-------------|--------------------------------------------------------------------------------------|
| flip        | each of the 50 sensor bits flips independently with prob p (PICO1 definition)          |
| false_wall  | each wall-channel 0 independently becomes 1 with prob p                               |
| miss_wall   | each wall-channel 1 independently becomes 0 with prob p                               |
| dropout     | with prob p the whole 50-value frame is zeroed (sensor returned nothing)               |
| burst       | with prob p/4 per step a blackout starts lasting 4 steps (expected blanked fraction ~p)|
| occlusion   | with prob p per step a random 3x3 patch of both channels is zeroed                   |
| delay       | with prob p per step the agent receives the previous step's frame (stale sensor)      |
| sticky      | temporally correlated flips: a flipped cell stays flipped w.p. 0.8 next step;         |
|             | new flips start w.p. p*0.2 so the stationary flipped fraction is ~p                  |
| partial     | a fixed fraction p of the 50 sensor cells is dead (reads 0) for the whole episode     |
| res_flip    | flips only on the resource channel, prob p per cell                                  |
| mixed       | each step picks one of {flip, false_wall, dropout, occlusion, delay} at level p       |

`UNSEEN` lists mechanisms that are never used during training and are reserved for unseen-corruption tests.
"""
from __future__ import annotations

import zlib

import numpy as np

SENSE = 50
MECHANISMS = ["flip", "false_wall", "miss_wall", "dropout", "burst", "occlusion", "delay", "sticky",
              "partial", "res_flip", "mixed"]
TRAIN_MECHANISMS = ["flip", "false_wall", "miss_wall", "dropout", "occlusion"]
UNSEEN = ["burst", "delay", "sticky", "partial", "res_flip"]
LEVELS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]


class Corruptor:
    def __init__(self, mechanism: str, level: float, seed: int):
        if mechanism not in MECHANISMS:
            raise ValueError(f"unknown corruption {mechanism}")
        self.mech, self.p = mechanism, float(level)
        self.rng = np.random.default_rng((seed * 1_000_003 + zlib.crc32(mechanism.encode())) & 0xFFFFFFFF)
        self.prev = None
        self.burst_left = 0
        self.sticky = np.zeros(SENSE, bool)
        n_dead = int(round(self.p * SENSE))
        self.dead = self.rng.choice(SENSE, n_dead, replace=False) if mechanism == "partial" and n_dead else None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.p <= 0 or self.mech == "flip":
            return obs  # flip is applied by the env itself
        x = obs.copy()
        s = x[:SENSE]
        m = self.mech
        if m == "mixed":
            m = ["flip_ext", "false_wall", "dropout", "occlusion", "delay"][self.rng.integers(5)]
        if m == "flip_ext":
            f = self.rng.random(SENSE) < self.p
            s[f] = 1 - s[f]
        elif m == "false_wall":
            f = (self.rng.random(25) < self.p) & (s[:25] < 0.5)
            s[:25][f] = 1
        elif m == "miss_wall":
            f = (self.rng.random(25) < self.p) & (s[:25] > 0.5)
            s[:25][f] = 0
        elif m == "res_flip":
            f = self.rng.random(25) < self.p
            s[25:][f] = 1 - s[25:][f]
        elif m == "dropout":
            if self.rng.random() < self.p:
                s[:] = 0
        elif m == "burst":
            if self.burst_left == 0 and self.rng.random() < self.p / 4:
                self.burst_left = 4
            if self.burst_left > 0:
                s[:] = 0
                self.burst_left -= 1
        elif m == "occlusion":
            if self.rng.random() < self.p:
                cy, cx = self.rng.integers(0, 3, 2)
                for ch in range(2):
                    g = s[ch * 25:(ch + 1) * 25].reshape(5, 5)
                    g[cy:cy + 3, cx:cx + 3] = 0
        elif m == "delay":
            cur = obs[:SENSE].copy()
            if self.prev is not None and self.rng.random() < self.p:
                s[:] = self.prev
            self.prev = cur
        elif m == "sticky":
            keep = self.sticky & (self.rng.random(SENSE) < 0.8)
            new = self.rng.random(SENSE) < self.p * 0.2
            self.sticky = keep | new
            s[self.sticky] = 1 - s[self.sticky]
        elif m == "partial":
            if self.dead is not None:
                s[self.dead] = 0
        return x
