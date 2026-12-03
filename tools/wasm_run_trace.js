// Node: run a PICO2 trace through pico2.wasm (same CLI contract as `pico2_cli run`).
// usage: node tools/wasm_run_trace.js runtime/wasm/pico2.wasm model.pico2 in.trc out.bin [--votemap]
"use strict";
const fs = require("fs");
const path = require("path");
const Pico2 = require(path.join(__dirname, "..", "runtime", "wasm", "pico2_loader.js"));

(async () => {
  const [wasmPath, modelPath, inPath, outPath] = process.argv.slice(2);
  const vm = process.argv.includes("--votemap");
  const rt = await Pico2.create(fs.readFileSync(wasmPath));
  const info = rt.loadModel(fs.readFileSync(modelPath));
  const tb = fs.readFileSync(inPath);
  const n = tb.readUInt32LE(0), dim = tb.readUInt32LE(4);
  if (dim !== info.obsDim) throw new Error("dim mismatch");
  const all = new Float32Array(tb.buffer.slice(tb.byteOffset + 8, tb.byteOffset + 8 + n * (dim + 1) * 4));
  const out = [];
  for (let k = 0; k < n; k++) {
    const rec = all.subarray(k * (dim + 1), (k + 1) * (dim + 1));
    if (rec[0] > 0.5) rt.reset(0);
    const r = rt.step(0, rec.subarray(1), vm);
    out.push(...r.logits);
    if (vm) out.push(...r.filtered);
  }
  fs.writeFileSync(outPath, Buffer.from(new Float32Array(out).buffer));
})().catch((e) => { console.error(e.message); process.exit(1); });
