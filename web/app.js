/* SONAPSE-PICO2 Lab controller.  Neural inference: pico2.wasm only. */
"use strict";
(async function () {
  const $ = (id) => document.getElementById(id);
  const WASM_URL = "../runtime/wasm/pico2.wasm";
  const sizes = {};
  let manifest = { models: [] };
  const runtimes = {};       // model id -> {rt, info, bytes}
  let cur = null;            // current model id
  let env, expert, corr, timer = null, done = false, lat = [];
  let lastRaw = null, lastIn = null, lastLogits = null, lastGate = 0;
  let wasmBytes;

  // ---------- setup ----------
  for (const [k, p] of Object.entries(PRESETS)) $("preset").add(new Option(p.label, k));
  $("preset").add(new Option("Delayed-cue memory (needs a cue-task model; not bundled)", "cue"));
  $("preset").options[$("preset").options.length - 1].disabled = true;
  for (const [k, v] of Object.entries(CORRUPTIONS)) $("corr").add(new Option(v, k));
  try {
    const r = await fetch(WASM_URL);
    wasmBytes = await r.arrayBuffer();
    sizes["pico2.wasm (runtime)"] = wasmBytes.byteLength;
    const lr = await fetch("../runtime/wasm/pico2_loader.js"); sizes["pico2_loader.js"] = (await lr.arrayBuffer()).byteLength;
    for (const f of ["env.js", "app.js", "index.html"]) { const x = await fetch(f); sizes[f + " (demo UI)"] = (await x.arrayBuffer()).byteLength; }
    manifest = await (await fetch("models/models.json")).json();
  } catch (e) {
    $("modelErr").textContent = "Failed to load assets: " + e.message + "\nServe the repository root over HTTP (e.g. python -m http.server) and open /web/.";
  }
  for (const m of manifest.models) $("model").add(new Option(`${m.label} — ${(m.bytes / 1024).toFixed(1)} KB`, m.id));

  async function ensureModel(id, bytes, label) {
    if (runtimes[id]) return runtimes[id];
    const rt = await Pico2.create(wasmBytes.slice(0));
    if (!bytes) {
      const m = manifest.models.find((x) => x.id === id);
      bytes = new Uint8Array(await (await fetch("models/" + m.file)).arrayBuffer());
      label = m.label;
    }
    const info = rt.loadModel(bytes);
    runtimes[id] = { rt, info, bytes: bytes.length, label };
    return runtimes[id];
  }

  async function selectModel(id) {
    $("modelErr").textContent = "";
    try {
      const R = await ensureModel(id);
      cur = id;
      const me = manifest.models.find((x) => x.id === id);
      if (me && me.hybrid && $("agent").value === "net") $("agent").value = "hybrid";
      for (const k of Object.keys(sizes)) if (k.startsWith("model: ")) delete sizes[k];
      sizes["model: " + R.label] = R.bytes;
      sizes["WASM linear memory (reserved)"] = R.rt.linearMemoryBytes();
      sizes["recurrent state (persistent)"] = R.info.persistentStateBytes;
      sizes["state + scratch"] = R.info.stateBytes;
      sizes["VoteMap filter state"] = R.info.filterBytes;
      $("beliefNote").textContent = R.info.hasDiagnostics ? "This model includes diagnostic decoder heads (counted in its file size; the minimal deployment omits them)." : "This model has no diagnostic heads; belief overlay unavailable.";
      $("hidNote").textContent = `${R.info.hidden} units, ${R.info.persistentStateBytes} B persistent state.`;
      renderSizes();
      reset();
    } catch (e) { $("modelErr").textContent = e.message; }
  }

  $("file").addEventListener("change", async (ev) => {
    const f = ev.target.files[0]; if (!f) return;
    const bytes = new Uint8Array(await f.arrayBuffer());
    const id = "custom:" + f.name + ":" + bytes.length;
    try {
      delete runtimes[id];
      await ensureModel(id, bytes, f.name);
      if (![...$("model").options].some((o) => o.value === id)) $("model").add(new Option(`${f.name} (custom) — ${(bytes.length / 1024).toFixed(1)} KB`, id));
      $("model").value = id; await selectModel(id);
    } catch (e) { $("modelErr").textContent = `Rejected ${f.name}: ${e.message}`; }
  });

  // ---------- episode ----------
  const preset = () => PRESETS[$("preset").value];
  function reset() {
    stop();
    const seed = parseInt($("seed").value || "0", 10) >>> 0;
    env = new GridEnv(seed, preset());
    expert = new MapperExpert(2 * env.size + 21, seed);
    corr = new Corruptor($("corr").value, parseInt($("level").value, 10) / 100, seed + 1);
    if (cur && runtimes[cur]) runtimes[cur].rt.reset(0);
    done = false; lat = []; lastRaw = lastIn = lastLogits = null; lastGate = 0;
    $("presetNote").textContent = `${env.size}×${env.size}, ${env.nRes} goal${env.nRes > 1 ? "s" : ""}, ${preset().maxSteps} steps` + (preset().blackouts ? ", scheduled sensor blackouts" : "");
    draw();
  }

  function decide(rawObs, agentKind, R, slot) {
    // returns {a, logits, input, gate, us}
    if (agentKind === "expert") { expert.observe(rawObs); const a = expert.act(); expert.commit(a); return { a, input: rawObs }; }
    const r = R.rt.step(slot, rawObs, agentKind === "hybrid");
    return { a: r.action, logits: r.logits, input: r.filtered || rawObs, gate: r.gate, us: r.ms * 1000 };
  }

  function tick(manualA) {
    if (done) return;
    const kind = $("agent").value;
    const R = runtimes[cur];
    const raw = corr.apply(env.obs(), env.t, preset().blackouts);
    let a;
    if (kind === "manual") {
      if (manualA === undefined) return;
      a = manualA; lastIn = raw;
      if (R) { const r = R.rt.step(0, raw, false); lastLogits = r.logits; }
    } else {
      if ((kind === "net" || kind === "hybrid") && !R) return;
      const d = decide(raw, kind, R, 0);
      a = d.a; lastIn = d.input; lastLogits = d.logits || null; lastGate = d.gate || 0;
      if (d.us !== undefined) { lat.push(d.us); if (lat.length > 2000) lat.shift(); }
    }
    lastRaw = raw;
    done = env.step(a);
    if (done) stop();
    draw();
  }

  function play() {
    if (timer) { stop(); return; }
    if (done) reset();
    $("play").textContent = "Pause";
    timer = setInterval(() => tick(), 1000 / parseInt($("speed").value, 10));
  }
  function stop() { if (timer) clearInterval(timer); timer = null; $("play").textContent = "Play"; }

  // ---------- drawing ----------
  function draw() {
    const c = $("world"), g = c.getContext("2d"), s = env.size, cs = c.width / s;
    g.fillStyle = "#0b0e13"; g.fillRect(0, 0, c.width, c.height);
    const truth = $("showTruth").checked;
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
      const k = y * s + x, seen = env.seen.has(k);
      if (!truth && !seen) continue;
      g.fillStyle = env.walls[k] ? "#3b4452" : (seen ? "#161b22" : "#10141a");
      g.fillRect(x * cs + 1, y * cs + 1, cs - 2, cs - 2);
      if (env.res.has(k)) { g.fillStyle = "#e3b341"; g.beginPath(); g.arc(x * cs + cs / 2, y * cs + cs / 2, cs * 0.28, 0, 7); g.fill(); }
    }
    if ($("showVisited").checked) {
      g.fillStyle = "#1f6feb55";
      for (const k of env.visited) { const y = Math.floor(k / s), x = k % s; g.fillRect(x * cs + 3, y * cs + 3, cs - 6, cs - 6); }
    }
    // belief overlay from diagnostic occupancy head (9x9 around agent)
    const R = runtimes[cur];
    if ($("showBelief").checked && R && R.info.hasDiagnostics && ($("agent").value !== "expert")) {
      const occ = R.rt.aux(0, 16);
      if (occ) for (let i = 0; i < 81; i++) {
        const l = [occ[i * 3], occ[i * 3 + 1], occ[i * 3 + 2]], m = Math.max(...l);
        const e = l.map((v) => Math.exp(v - m)), z = e[0] + e[1] + e[2];
        const pw = e[2] / z, pf = e[1] / z;
        const y = env.pos[0] + Math.floor(i / 9) - 4, x = env.pos[1] + (i % 9) - 4;
        if (y < 0 || x < 0 || y >= s || x >= s) continue;
        g.strokeStyle = `rgba(248,81,73,${pw.toFixed(2)})`; g.lineWidth = 2;
        if (pw > 0.15) g.strokeRect(x * cs + 4, y * cs + 4, cs - 8, cs - 8);
        if (pf > 0.5) { g.fillStyle = `rgba(63,185,80,${(pf * 0.35).toFixed(2)})`; g.fillRect(x * cs + 6, y * cs + 6, cs - 12, cs - 12); }
      }
    }
    g.strokeStyle = "#ffffffaa"; g.lineWidth = 1.5;
    g.strokeRect((env.pos[1] - 2) * cs, (env.pos[0] - 2) * cs, cs * 5, cs * 5);
    g.fillStyle = "#58a6ff"; g.beginPath(); g.arc(env.pos[1] * cs + cs / 2, env.pos[0] * cs + cs / 2, cs * 0.36, 0, 7); g.fill();
    drawObs($("obsRaw"), lastRaw); drawObs($("obsFilt"), lastIn);
    drawBars(); drawHidden();
    $("sStep").textContent = `${env.t}/${preset().maxSteps}`;
    $("sColl").textContent = `${env.collected}/${env.nRes}`;
    $("sBump").textContent = env.bumps;
    $("sCov").textContent = (100 * env.coverage()).toFixed(0) + "%";
    if (lat.length) {
      const srt = [...lat].sort((a, b) => a - b);
      $("sLat").textContent = (lat.reduce((a, b) => a + b, 0) / lat.length).toFixed(1);
      $("sP95").textContent = srt[Math.floor(srt.length * 0.95)].toFixed(1);
    } else { $("sLat").textContent = "–"; $("sP95").textContent = "–"; }
    $("sGate").textContent = $("agent").value === "hybrid" ? (lastGate ? "filtering" : "pass-through") : "n/a";
    $("sRes").textContent = done ? (env.success() ? "success" : "timeout") : "running";
    $("sRes").style.color = done ? (env.success() ? "var(--ok)" : "var(--bad)") : "";
  }
  function drawObs(c, o) {
    const g = c.getContext("2d"), cs = c.width / 5;
    g.fillStyle = "#0b0e13"; g.fillRect(0, 0, c.width, c.height);
    if (!o) return;
    for (let i = 0; i < 25; i++) {
      const y = Math.floor(i / 5), x = i % 5;
      g.fillStyle = o[i] > 0.5 ? "#3b4452" : "#161b22"; g.fillRect(x * cs + 1, y * cs + 1, cs - 2, cs - 2);
      if (o[25 + i] > 0.5) { g.fillStyle = "#e3b341"; g.beginPath(); g.arc(x * cs + cs / 2, y * cs + cs / 2, cs * 0.25, 0, 7); g.fill(); }
    }
    g.fillStyle = "#58a6ff"; g.fillRect(2 * cs + cs * 0.3, 2 * cs + cs * 0.3, cs * 0.4, cs * 0.4);
  }
  function drawBars() {
    const el = $("bars");
    if (!lastLogits) { el.innerHTML = '<div class="note">no neural output</div>'; return; }
    const m = Math.max(...lastLogits), e = Array.from(lastLogits, (v) => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0);
    el.innerHTML = e.map((v, i) => `<div><span style="width:40px">${ACT_NAMES[i]}</span><i style="width:${(160 * v / z).toFixed(0)}px"></i><span>${(100 * v / z).toFixed(1)}%</span></div>`).join("");
  }
  function drawHidden() {
    const c = $("hid"), g = c.getContext("2d");
    g.fillStyle = "#0b0e13"; g.fillRect(0, 0, c.width, c.height);
    const R = runtimes[cur]; if (!R) return;
    const h = R.rt.hidden(0), n = h.length, cols = Math.min(n, 32), rows = Math.ceil(n / cols);
    const cw = c.width / cols, ch = c.height / rows;
    for (let i = 0; i < n; i++) {
      const v = Math.max(-1, Math.min(1, h[i]));
      g.fillStyle = v >= 0 ? `rgba(88,166,255,${v})` : `rgba(248,81,73,${-v})`;
      g.fillRect((i % cols) * cw, Math.floor(i / cols) * ch, cw - 1, ch - 1);
    }
  }
  function renderSizes() {
    const rows = Object.entries(sizes).map(([k, v]) => `<tr><td>${k}</td><td>${v.toLocaleString()} B</td></tr>`);
    $("sizes").innerHTML = rows.join("");
  }

  // ---------- comparison ----------
  let report = null;
  async function runComparison() {
    const n = Math.max(10, Math.min(2000, parseInt($("nEps").value, 10) || 100));
    const P = preset(), mech = $("corr").value, lvl = parseInt($("level").value, 10) / 100;
    const base = parseInt($("seed").value || "0", 10) >>> 0;
    const R = runtimes[cur];
    const agents = ["expert"].concat(R ? ["net", "hybrid"] : []);
    $("cmpOut").textContent = "running…";
    await new Promise((r) => setTimeout(r, 20));
    const res = {};
    for (const kind of agents) {
      let wins = 0, coll = 0, bumps = 0, steps = 0, cov = 0; const us = [];
      for (let i = 0; i < n; i++) {
        const e = new GridEnv(base + 1000 + i, P), ex = new MapperExpert(2 * e.size + 21, base + 1000 + i);
        const co = new Corruptor(mech, lvl, base + 1001 + i);
        if (R) R.rt.reset(1);
        while (!e.done()) {
          const raw = co.apply(e.obs(), e.t, P.blackouts);
          let a;
          if (kind === "expert") { ex.observe(raw); a = ex.act(); ex.commit(a); }
          else { const r = R.rt.step(1, raw, kind === "hybrid"); a = r.action; us.push(r.ms * 1000); }
          e.step(a);
        }
        wins += e.success() ? 1 : 0; coll += e.collected / e.nRes; bumps += e.bumps; steps += e.t; cov += e.coverage();
      }
      const srt = us.sort((a, b) => a - b);
      res[kind] = { episodes: n, success: wins / n, collected_frac: coll / n, collisions_per_ep: bumps / n,
        mean_steps: steps / n, coverage: cov / n,
        wasm_step_us_mean: srt.length ? srt.reduce((a, b) => a + b, 0) / srt.length : null,
        wasm_step_us_p95: srt.length ? srt[Math.floor(srt.length * 0.95)] : null };
    }
    const label = { expert: "MapperExpert (algorithmic)", net: "Neural: " + (R ? R.label : ""), hybrid: "Hybrid: VoteMap + " + (R ? R.label : "") };
    $("cmpOut").innerHTML = `<table><tr><th>agent</th><th>success</th><th>collected</th><th>collisions</th><th>coverage</th><th>µs/step</th></tr>` +
      Object.entries(res).map(([k, v]) => `<tr><td>${label[k]}</td><td>${(100 * v.success).toFixed(1)}%</td><td>${(100 * v.collected_frac).toFixed(1)}%</td><td>${v.collisions_per_ep.toFixed(2)}</td><td>${(100 * v.coverage).toFixed(0)}%</td><td>${v.wasm_step_us_mean ? v.wasm_step_us_mean.toFixed(1) : "–"}</td></tr>`).join("") +
      `</table><div class="note">${n} browser-seeded episodes; timer resolution limits µs precision (browsers coarsen performance.now()).</div>`;
    report = { generated: new Date().toISOString(), task: $("preset").value, preset: P, corruption: mech, level: lvl,
      seed_base: base, model: cur, model_bytes: R ? R.bytes : null, sizes, results: res,
      caveat: "Browser PRNG layouts; not the Python benchmark splits." };
  }
  $("runCmp").onclick = runComparison;
  $("dlReport").onclick = () => {
    if (!report) { $("cmpOut").textContent = "Run a comparison first."; return; }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 1)], { type: "application/json" }));
    a.download = `pico2_browser_report_${Date.now()}.json`; a.click();
  };

  // ---------- events ----------
  $("play").onclick = play; $("step").onclick = () => tick(); $("reset").onclick = reset;
  $("newSeed").onclick = () => { $("seed").value = Math.floor(Math.random() * 1e6); reset(); };
  ["preset", "seed", "corr", "agent"].forEach((id) => $(id).addEventListener("change", reset));
  $("level").addEventListener("input", () => { $("levelVal").textContent = $("level").value + "%"; });
  $("level").addEventListener("change", reset);
  $("model").addEventListener("change", () => selectModel($("model").value));
  ["showTruth", "showVisited", "showBelief"].forEach((id) => $(id).addEventListener("change", draw));
  $("speed").addEventListener("change", () => { if (timer) { stop(); play(); } });
  document.addEventListener("keydown", (e) => {
    if ($("agent").value !== "manual" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const m = { ArrowUp: 0, KeyW: 0, ArrowDown: 1, KeyS: 1, ArrowLeft: 2, KeyA: 2, ArrowRight: 3, KeyD: 3 }[e.code];
    if (m !== undefined) { e.preventDefault(); tick(m); }
  });
  let touch = null;
  $("world").addEventListener("touchstart", (e) => { touch = [e.touches[0].clientX, e.touches[0].clientY]; }, { passive: true });
  $("world").addEventListener("touchend", (e) => {
    if (!touch || $("agent").value !== "manual") return;
    const dx = e.changedTouches[0].clientX - touch[0], dy = e.changedTouches[0].clientY - touch[1];
    tick(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 3 : 2) : (dy > 0 ? 1 : 0));
  });

  renderSizes();
  if (manifest.models.length) { $("model").value = manifest.default || manifest.models[0].id; await selectModel($("model").value); }
  else reset();
})();
