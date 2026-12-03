/* PICO2 browser environments, algorithmic expert and structured sensor corruption.
 * Same rules and 55-value observation interface as pico2/environments (Python).  The browser uses its own seeded
 * PRNG (mulberry32), so browser layouts are NOT the Python train/val/test seeds; browser statistics are
 * demonstrations, not the reported benchmark. */
"use strict";
const ACTIONS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
const ACT_NAMES = ["up", "down", "left", "right"];

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PRESETS = {
  collect: { label: "Resource collection (PICO1 task)", size: 13, nRes: 5, wallP: 0.18, maxSteps: 60 },
  maze: { label: "Maze navigation (dense walls 0.28)", size: 13, nRes: 5, wallP: 0.28, maxSteps: 60 },
  explore: { label: "Exploration (17x17, coverage)", size: 17, nRes: 7, wallP: 0.18, maxSteps: 120 },
  goal: { label: "Goal retrieval (one distant goal)", size: 15, nRes: 1, wallP: 0.18, maxSteps: 90, farGoal: true },
  dynamic: { label: "Dynamic obstacles", size: 13, nRes: 5, wallP: 0.18, maxSteps: 60, dynamicP: 0.02 },
  multigoal: { label: "Multi-goal navigation (15x15, 6)", size: 15, nRes: 6, wallP: 0.18, maxSteps: 90 },
  failure: { label: "Sensor-failure recovery (blackouts)", size: 13, nRes: 5, wallP: 0.18, maxSteps: 60,
    blackouts: [[10, 17], [30, 34]] },
  sparse: { label: "Open field (walls 0.08)", size: 13, nRes: 5, wallP: 0.08, maxSteps: 60 },
};

function bfsDist(walls, size, start) {
  const d = new Int32Array(size * size).fill(-1);
  const q = [start]; d[start[0] * size + start[1]] = 0;
  for (let h = 0; h < q.length; h++) {
    const [y, x] = q[h];
    for (const [dy, dx] of ACTIONS) {
      const ny = y + dy, nx = x + dx;
      if (ny >= 0 && ny < size && nx >= 0 && nx < size && !walls[ny * size + nx] && d[ny * size + nx] < 0) {
        d[ny * size + nx] = d[y * size + x] + 1; q.push([ny, nx]);
      }
    }
  }
  return d;
}

class GridEnv {
  constructor(seed, preset) {
    this.p = preset; this.seed = seed; this.size = preset.size;
    this.rng = mulberry32(seed >>> 0); this.drng = mulberry32((seed ^ 0x5eed) >>> 0);
    this.gen();
  }
  gen() {
    const s = this.size, P = this.p;
    for (;;) {
      const w = new Uint8Array(s * s);
      for (let i = 0; i < s * s; i++) w[i] = this.rng() < P.wallP ? 1 : 0;
      for (let i = 0; i < s; i++) { w[i] = w[(s - 1) * s + i] = w[i * s] = w[i * s + s - 1] = 1; }
      const free = [];
      for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) if (!w[y * s + x]) free.push([y, x]);
      if (free.length < P.nRes + 5) continue;
      for (let i = free.length - 1; i > 0; i--) { const j = Math.floor(this.rng() * (i + 1)); [free[i], free[j]] = [free[j], free[i]]; }
      const pos = free[0];
      const d = bfsDist(w, s, pos);
      let res;
      if (P.farGoal) {
        let best = null, bd = -1;
        for (const c of free.slice(1)) { const v = d[c[0] * s + c[1]]; if (v > bd) { bd = v; best = c; } }
        if (bd < 8) continue;
        res = [best];
      } else res = free.slice(1, 1 + P.nRes);
      if (res.every((c) => d[c[0] * s + c[1]] >= 0)) {
        this.walls = w; this.pos = pos.slice(); this.start = pos.slice();
        this.res = new Set(res.map((c) => c[0] * s + c[1]));
        this.nRes = res.length; break;
      }
    }
    this.t = 0; this.lastA = -1; this.got = 0; this.collected = 0; this.bumps = 0;
    this.visited = new Set([this.pos[0] * this.size + this.pos[1]]);
    this.seen = new Set(); this.markSeen();
  }
  wallAt(y, x) { return (y < 0 || y >= this.size || x < 0 || x >= this.size) ? 1 : this.walls[y * this.size + x]; }
  markSeen() {
    for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) {
      const y = this.pos[0] + i, x = this.pos[1] + j;
      if (y >= 0 && y < this.size && x >= 0 && x < this.size) this.seen.add(y * this.size + x);
    }
  }
  obs() {
    const o = new Float32Array(55);
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
      const y = this.pos[0] + i - 2, x = this.pos[1] + j - 2;
      o[i * 5 + j] = this.wallAt(y, x);
      o[25 + i * 5 + j] = (y >= 0 && x >= 0 && y < this.size && x < this.size && this.res.has(y * this.size + x)) ? 1 : 0;
    }
    if (this.lastA >= 0) o[50 + this.lastA] = 1;
    o[54] = this.got;
    return o;
  }
  step(a) {
    const [dy, dx] = ACTIONS[a];
    const ny = this.pos[0] + dy, nx = this.pos[1] + dx;
    if (!this.wallAt(ny, nx)) this.pos = [ny, nx]; else this.bumps++;
    this.got = 0;
    const k = this.pos[0] * this.size + this.pos[1];
    this.visited.add(k);
    if (this.res.has(k)) { this.res.delete(k); this.got = 1; this.collected++; }
    this.t++; this.lastA = a;
    if (this.p.dynamicP) this.moveObstacles();
    this.markSeen();
    return this.done();
  }
  moveObstacles() {
    const s = this.size;
    for (let y = 1; y < s - 1; y++) for (let x = 1; x < s - 1; x++) {
      if (!this.walls[y * s + x] || this.drng() >= this.p.dynamicP) continue;
      const [dy, dx] = ACTIONS[Math.floor(this.drng() * 4)];
      const ny = y + dy, nx = x + dx, k = ny * s + nx;
      if (ny >= 1 && ny < s - 1 && nx >= 1 && nx < s - 1 && !this.walls[k] && !(ny === this.pos[0] && nx === this.pos[1]) && !this.res.has(k)) {
        this.walls[y * s + x] = 0; this.walls[k] = 1;
      }
    }
  }
  success() { return this.res.size === 0; }
  done() { return this.success() || this.t >= this.p.maxSteps; }
  coverage() {
    let free = 0;
    for (let i = 0; i < this.walls.length; i++) if (!this.walls[i]) free++;
    let v = 0; for (const k of this.seen) if (!this.walls[k]) v++;
    return v / free;
  }
}

/* MapperExpert: non-privileged mapping + nearest resource / frontier BFS (same algorithm as Python). */
class MapperExpert {
  constructor(span, seed) { this.span = span; this.rng = mulberry32(seed); this.reset(); }
  reset() {
    const n = this.span * this.span;
    this.map = new Int8Array(n).fill(-1); this.res = new Uint8Array(n);
    this.pos = [this.span >> 1, this.span >> 1]; this.pending = null;
  }
  observe(o) {
    const S = this.span;
    if (this.pending !== null) {
      const [dy, dx] = ACTIONS[this.pending];
      const n = [this.pos[0] + dy, this.pos[1] + dx];
      if (this.map[n[0] * S + n[1]] !== 1) this.pos = n;
      this.pending = null;
    }
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
      const k = (this.pos[0] + i - 2) * S + (this.pos[1] + j - 2);
      this.map[k] = o[i * 5 + j] > 0.5 ? 1 : 0;
      this.res[k] = o[25 + i * 5 + j] > 0.5 ? 1 : 0;
    }
    this.res[this.pos[0] * S + this.pos[1]] = 0;
  }
  bfs(target) {
    const S = this.span, start = this.pos[0] * S + this.pos[1];
    const prev = new Int32Array(S * S).fill(-2); prev[start] = -1;
    const q = [start];
    for (let h = 0; h < q.length; h++) {
      const c = q[h];
      if (c !== start && target(c)) {
        let x = c; while (prev[x] !== start) x = prev[x];
        const dy = Math.floor(x / S) - this.pos[0], dx = (x % S) - this.pos[1];
        return ACTIONS.findIndex(([a, b]) => a === dy && b === dx);
      }
      const y = Math.floor(c / S), x = c % S;
      for (const [dy, dx] of ACTIONS) {
        const ny = y + dy, nx = x + dx;
        if (ny < 0 || ny >= S || nx < 0 || nx >= S) continue;
        const n = ny * S + nx;
        if (prev[n] === -2 && this.map[n] === 0) { prev[n] = c; q.push(n); }
      }
    }
    return null;
  }
  act() {
    const S = this.span;
    let a = null;
    if (this.res.some((v) => v)) a = this.bfs((c) => this.res[c] === 1);
    if (a === null) a = this.bfs((c) => {
      const y = Math.floor(c / S), x = c % S;
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) if (this.map[(y + i) * S + x + j] === -1) return true;
      return false;
    });
    if (a === null) a = Math.floor(this.rng() * 4);
    return a;
  }
  commit(a) { this.pending = a; }
}

const CORRUPTIONS = {
  none: "none", flip: "bit flips (PICO1 definition)", false_wall: "false obstacles", miss_wall: "missing obstacles",
  dropout: "frame dropout", burst: "burst blackouts", occlusion: "3x3 occlusion", delay: "stale/delayed frames",
  sticky: "temporally correlated flips", partial: "dead sensor cells",
};

class Corruptor {
  constructor(mech, p, seed) {
    this.m = mech; this.p = p; this.rng = mulberry32((seed * 2654435761) >>> 0); this.prev = null;
    this.burst = 0; this.sticky = new Uint8Array(50);
    this.dead = new Uint8Array(50);
    if (mech === "partial") { let n = Math.round(p * 50); while (n > 0) { const i = Math.floor(this.rng() * 50); if (!this.dead[i]) { this.dead[i] = 1; n--; } } }
  }
  apply(o, t, blackouts) {
    const x = Float32Array.from(o), r = this.rng, p = this.p;
    if (blackouts && blackouts.some(([a, b]) => t >= a && t < b)) { for (let i = 0; i < 50; i++) x[i] = 0; return x; }
    if (this.m === "none" || p <= 0) return x;
    switch (this.m) {
      case "flip": for (let i = 0; i < 50; i++) if (r() < p) x[i] = 1 - x[i]; break;
      case "false_wall": for (let i = 0; i < 25; i++) if (r() < p && x[i] < 0.5) x[i] = 1; break;
      case "miss_wall": for (let i = 0; i < 25; i++) if (r() < p && x[i] > 0.5) x[i] = 0; break;
      case "dropout": if (r() < p) for (let i = 0; i < 50; i++) x[i] = 0; break;
      case "burst":
        if (this.burst === 0 && r() < p / 4) this.burst = 4;
        if (this.burst > 0) { for (let i = 0; i < 50; i++) x[i] = 0; this.burst--; } break;
      case "occlusion":
        if (r() < p) { const cy = Math.floor(r() * 3), cx = Math.floor(r() * 3);
          for (let c = 0; c < 2; c++) for (let i = cy; i < cy + 3; i++) for (let j = cx; j < cx + 3; j++) x[c * 25 + i * 5 + j] = 0; } break;
      case "delay": { const cur = o.slice(0, 50); if (this.prev && r() < p) x.set(this.prev); this.prev = cur; break; }
      case "sticky":
        for (let i = 0; i < 50; i++) { this.sticky[i] = (this.sticky[i] && r() < 0.8) || r() < p * 0.2 ? 1 : 0; if (this.sticky[i]) x[i] = 1 - x[i]; } break;
      case "partial": for (let i = 0; i < 50; i++) if (this.dead[i]) x[i] = 0; break;
    }
    return x;
  }
}

if (typeof module !== "undefined") module.exports = { GridEnv, MapperExpert, Corruptor, PRESETS, CORRUPTIONS, ACTIONS, ACT_NAMES, mulberry32 };
