"""Algorithmic agents.

* `MapperExpert` - NON-privileged expert (same information as the student).  Behaviourally identical port of
  SONAPSE-PICO's MapperExpert: dead-reckons a local map from the observation stream, goes to the nearest known
  resource, else the nearest frontier (BFS).  It is the imitation teacher-of-record and the algorithmic baseline.
  It also exposes the belief-state supervision targets used by PICO2's auxiliary heads (`aux_targets`).
* `OracleBFS` - privileged (full map) greedy nearest-resource upper reference.  Never used as a student input.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .gridworld import ACTIONS, VIEW, W

AUX_K = 9           # egocentric belief window (9x9 > 5x5 view, so it requires memory)
AUX_R = AUX_K // 2


def bfs_first_action(passable: np.ndarray, start, is_target):
    H, Wd = passable.shape
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c != start and is_target(c):
            while prev[c] != start:
                c = prev[c]
            d = (c[0] - start[0], c[1] - start[1])
            for a in range(4):
                if ACTIONS[a, 0] == d[0] and ACTIONS[a, 1] == d[1]:
                    return a
        y, x = c
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (y + dy, x + dx)
            if 0 <= n[0] < H and 0 <= n[1] < Wd and n not in prev and passable[n]:
                prev[n] = c
                q.append(n)
    return None


class MapperExpert:
    """Works in a local frame centred on the start, reconstructed from observations only."""

    def __init__(self, span: int = 41, seed: int = 0):
        self.span = span
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.map = -np.ones((self.span, self.span), np.int8)  # -1 unknown, 0 free, 1 wall
        self.res = np.zeros((self.span, self.span), bool)
        self.visited = np.zeros((self.span, self.span), bool)
        self.pos = (self.span // 2, self.span // 2)
        self.pending = None

    def observe(self, obs: np.ndarray):
        o = obs[: 2 * W * W].reshape(2, W, W)
        if self.pending is not None:
            dy, dx = ACTIONS[self.pending]
            n = (self.pos[0] + int(dy), self.pos[1] + int(dx))
            if self.map[n] != 1:
                self.pos = n
            self.pending = None
        y0, x0 = self.pos[0] - VIEW, self.pos[1] - VIEW
        self.map[y0:y0 + W, x0:x0 + W] = o[0].astype(np.int8)
        self.res[y0:y0 + W, x0:x0 + W] = o[1] > 0.5
        self.res[self.pos] = False
        self.visited[self.pos] = True

    def _frontier_fn(self):
        unk = self.map == -1

        def frontier(c):
            y, x = c
            return unk[y - 1:y + 2, x - 1:x + 2].any()
        return frontier

    def act(self) -> int:
        free = self.map == 0
        a = None
        if self.res.any():
            a = bfs_first_action(free, self.pos, lambda c: self.res[c])
        if a is None:
            a = bfs_first_action(free, self.pos, self._frontier_fn())
        if a is None:
            a = int(self.rng.integers(4))
        return a

    def commit(self, a: int):
        self.pending = a

    def aux_targets(self):
        """Belief-state supervision derived from the *clean* observation history (privileged only in that the
        expert observed clean frames; it never sees the true map).  Returns
        occ (81,) int in {0 unknown, 1 free, 2 wall}, res (81,), vis (81,), frontier action (int, 4 = none)."""
        y, x = self.pos
        sl = (slice(y - AUX_R, y + AUX_R + 1), slice(x - AUX_R, x + AUX_R + 1))
        m = self.map[sl]
        occ = np.where(m < 0, 0, m + 1).astype(np.int64).ravel()
        res = self.res[sl].astype(np.float32).ravel()
        vis = self.visited[sl].astype(np.float32).ravel()
        fa = bfs_first_action(self.map == 0, self.pos, self._frontier_fn())
        return occ, res, vis, (4 if fa is None else fa)


class OracleBFS:
    def act(self, env) -> int:
        a = bfs_first_action(~env.walls, env.pos, lambda c: c in env.res)
        return 0 if a is None else a
