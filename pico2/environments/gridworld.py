"""Partially observable resource-collection grid world.

Behaviourally identical re-implementation of the SONAPSE-PICO task (src/sonapse_pico/env.py @ fce93a2)
so that PICO1 and PICO2 are evaluated on the *same* layouts and the same noise stream:

* 13x13 world (default), border walls, wall probability 0.18, 5 resources, 60-step horizon.
* 5x5 egocentric view -> observation of 55 floats:
    [0:25]  wall channel (row-major 5x5, out-of-bounds = 1)
    [25:50] resource channel
    [50:54] one-hot previous action (zeros at t=0)
    [54]    "collected a resource on the previous step" flag
* Seeds define layouts.  Splits are disjoint seed ranges fixed before any data generation:
    train [0, 1e6), validation [1e6, 2e6), test [2e6, 3e6).
* Success == every resource collected before the horizon (this is what the PICO1 report called
  "accuracy"; it is an *episode success rate*, not per-step action accuracy).

`tests/test_env_parity.py` checks layout/observation identity against the original implementation when it is
available locally.
"""
from __future__ import annotations

from collections import deque

import numpy as np

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)  # up, down, left, right
N_ACT = 4
VIEW = 2
W = 2 * VIEW + 1
OBS_DIM = 2 * W * W + N_ACT + 1  # 55
TRAIN0, VAL0, TEST0 = 0, 1_000_000, 2_000_000
SPLITS = {"train": TRAIN0, "val": VAL0, "test": TEST0}


def split_seed(split: str, i: int) -> int:
    if i < 0 or i >= 1_000_000:
        raise ValueError("seed index out of range for split")
    return SPLITS[split] + i


def bfs_dist(walls: np.ndarray, start) -> np.ndarray:
    d = -np.ones(walls.shape, int)
    d[start] = 0
    q = deque([start])
    H, Wd = walls.shape
    while q:
        y, x = q.popleft()
        for dy, dx in ACTIONS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < Wd and not walls[ny, nx] and d[ny, nx] < 0:
                d[ny, nx] = d[y, x] + 1
                q.append((ny, nx))
    return d


class GridWorld:
    """Single episode.  `noise` is the PICO1 independent bit-flip probability, applied with the env's own RNG
    (consumed after layout generation, exactly as PICO1 did).  Other corruption mechanisms live in
    `pico2.environments.corruption` and are applied outside the env with their own RNG."""

    def __init__(self, seed: int, size: int = 13, n_res: int = 5, wall_p: float = 0.18,
                 max_steps: int = 60, noise: float = 0.0, dynamic_p: float = 0.0):
        self.size, self.n_res, self.wall_p = size, n_res, wall_p
        self.max_steps, self.noise = max_steps, noise
        self.dynamic_p = dynamic_p
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._gen()

    def _gen(self):
        s = self.size
        while True:
            w = self.rng.random((s, s)) < self.wall_p
            w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            free = np.argwhere(~w)
            if len(free) < self.n_res + 5:
                continue
            idx = self.rng.choice(len(free), self.n_res + 1, replace=False)
            pos = tuple(int(v) for v in free[idx[0]])
            res = {tuple(int(v) for v in free[i]) for i in idx[1:]}
            reach = bfs_dist(w, pos)
            if all(reach[r] >= 0 for r in res):
                break
        self.walls, self.pos, self.res = w, pos, res
        self.start = pos
        self.t, self.last_a, self.got = 0, -1, 0.0
        self.collected = 0
        self.bumps = 0
        self._pad_walls()

    def _pad_walls(self):
        p = np.ones((self.size + 2 * VIEW, self.size + 2 * VIEW), np.float32)
        p[VIEW:VIEW + self.size, VIEW:VIEW + self.size] = self.walls
        self._pw = p

    def clean_view(self) -> np.ndarray:
        """(2, 5, 5) clean egocentric view."""
        y, x = self.pos
        o = np.zeros((2, W, W), np.float32)
        o[0] = self._pw[y:y + W, x:x + W]
        for (ry, rx) in self.res:
            dy, dx = ry - y + VIEW, rx - x + VIEW
            if 0 <= dy < W and 0 <= dx < W:
                o[1, dy, dx] = 1.0
        return o

    def _tail(self) -> np.ndarray:
        la = np.zeros(N_ACT + 1, np.float32)
        if self.last_a >= 0:
            la[self.last_a] = 1
        la[-1] = self.got
        return la

    def obs_pair(self):
        """Returns (observed, clean) 55-d vectors.  The flip noise stream is identical to PICO1."""
        o = self.clean_view()
        clean = np.concatenate([o.ravel(), self._tail()])
        if self.noise > 0:
            flip = self.rng.random(o.shape) < self.noise
            o = np.where(flip, 1 - o, o).astype(np.float32)
            return np.concatenate([o.ravel(), self._tail()]), clean
        return clean.copy(), clean

    def obs(self):
        return self.obs_pair()[0]

    def step(self, a: int) -> bool:
        dy, dx = ACTIONS[a]
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        if not self.walls[ny, nx]:
            self.pos = (int(ny), int(nx))
        else:
            self.bumps += 1
        self.got = 0.0
        if self.pos in self.res:
            self.res.discard(self.pos)
            self.got = 1.0
            self.collected += 1
        self.t += 1
        self.last_a = int(a)
        if self.dynamic_p > 0:
            self._move_obstacles()
        return self.done

    def _move_obstacles(self):
        """Dynamic-obstacle OOD variant: each interior wall cell may slide into an adjacent free, non-resource,
        non-agent cell with probability dynamic_p per step (uses a separate RNG so the noise stream is unchanged)."""
        if not hasattr(self, "_drng"):
            self._drng = np.random.default_rng(self.seed ^ 0x5EED)
        s = self.size
        cells = np.argwhere(self.walls[1:-1, 1:-1]) + 1
        for (y, x) in cells:
            if self._drng.random() >= self.dynamic_p:
                continue
            dy, dx = ACTIONS[self._drng.integers(4)]
            ny, nx = y + dy, x + dx
            if 1 <= ny < s - 1 and 1 <= nx < s - 1 and not self.walls[ny, nx] and (ny, nx) != self.pos \
                    and (ny, nx) not in self.res:
                self.walls[y, x], self.walls[ny, nx] = False, True
        self._pad_walls()

    @property
    def success(self) -> bool:
        return len(self.res) == 0

    @property
    def done(self) -> bool:
        return self.success or self.t >= self.max_steps


# Named environment conditions.  "default" is the PICO1 training/test distribution.
CONDITIONS = {
    "default": dict(size=13, n_res=5, wall_p=0.18, max_steps=60),
    "big15": dict(size=15, n_res=6, wall_p=0.18, max_steps=90),      # PICO1 report "15x15, 6 res, 90 steps"
    "dense": dict(size=13, n_res=5, wall_p=0.28, max_steps=60),      # PICO1 report "wall density 0.28"
    "big17": dict(size=17, n_res=7, wall_p=0.18, max_steps=120),
    "sparse": dict(size=13, n_res=5, wall_p=0.08, max_steps=60),
    "dynamic": dict(size=13, n_res=5, wall_p=0.18, max_steps=60, dynamic_p=0.02),
    "long": dict(size=13, n_res=8, wall_p=0.18, max_steps=100),
}


def make_env(seed: int, condition: str = "default", noise: float = 0.0) -> GridWorld:
    return GridWorld(seed, noise=noise, **CONDITIONS[condition])
