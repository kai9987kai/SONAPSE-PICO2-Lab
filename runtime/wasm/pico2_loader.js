/* PICO2 WebAssembly loader (browser + Node).  All inference runs inside pico2.wasm (compiled from the same C99
 * sources as the native runtime); this file only moves bytes and exposes a small API.
 *
 *   const rt = await Pico2.create(wasmBytesOrUrl);
 *   rt.loadModel(uint8ArrayOfPico2File)   -> throws on invalid models (error code + message)
 *   rt.reset(slot); const {action, logits, ms} = rt.step(slot, Float32Array(55), useFilter)
 */
(function (root) {
  "use strict";
  const ERR = {
    "-1": "bad argument", "-2": "size mismatch", "-3": "bad magic", "-4": "unsupported version",
    "-5": "CRC mismatch", "-6": "unsupported architecture", "-7": "malformed tensor table",
    "-8": "malformed tensor", "-9": "required tensor missing", "-10": "state not initialised",
  };
  const now = (typeof performance !== "undefined" && performance.now) ? () => performance.now() : () => Date.now();

  class Pico2Runtime {
    constructor(instance) {
      this.ex = instance.exports;
      this.mem = this.ex.memory;
      this.info = null;
    }
    static async create(src) {
      let bytes = src;
      if (typeof src === "string") {
        const r = await fetch(src);
        if (!r.ok) throw new Error("cannot fetch " + src);
        bytes = await r.arrayBuffer();
      }
      const { instance } = await WebAssembly.instantiate(bytes, {});
      return new Pico2Runtime(instance);
    }
    loadModel(u8) {
      const cap = this.ex.pico2w_model_capacity();
      if (!(u8 instanceof Uint8Array)) u8 = new Uint8Array(u8);
      if (u8.length > cap) throw new Error(`model too large (${u8.length} > ${cap} bytes)`);
      new Uint8Array(this.mem.buffer, this.ex.pico2w_model_buffer(), u8.length).set(u8);
      const rc = this.ex.pico2w_load(u8.length);
      if (rc !== 0) { this.info = null; throw new Error(`invalid .pico2 model: ${ERR[rc] || rc} (${rc})`); }
      const f = (i) => this.ex.pico2w_info(i);
      this.info = { obsDim: f(0), actDim: f(1), hidden: f(2), encDim: f(3), flags: f(4), stateBytes: f(5),
        persistentStateBytes: f(6), filterBytes: f(7), modelBytes: f(8),
        hasDiagnostics: (f(4) & 2) !== 0 };
      return this.info;
    }
    reset(slot) { this.ex.pico2w_reset(slot); }
    step(slot, obs, useFilter) {
      if (!this.info) throw new Error("no model loaded");
      new Float32Array(this.mem.buffer, this.ex.pico2w_obs_ptr(slot), obs.length).set(obs);
      const t0 = now();
      const a = this.ex.pico2w_step(slot, useFilter ? 1 : 0);
      const ms = now() - t0;
      if (a < 0) throw new Error("step failed: " + (ERR[a] || a));
      const logits = Float32Array.from(new Float32Array(this.mem.buffer, this.ex.pico2w_out_ptr(slot), this.info.actDim));
      const filtered = useFilter ? Float32Array.from(new Float32Array(this.mem.buffer, this.ex.pico2w_filt_ptr(slot), 55)) : null;
      return { action: a, logits, filtered, ms, gate: this.ex.pico2w_gate(slot) };
    }
    hidden(slot) {
      return Float32Array.from(new Float32Array(this.mem.buffer, this.ex.pico2w_hidden_ptr(slot), this.info.hidden));
    }
    aux(slot, wid) {
      const n = this.ex.pico2w_aux(slot, wid);
      if (n < 0) return null;
      return Float32Array.from(new Float32Array(this.mem.buffer, this.ex.pico2w_out_ptr(slot), n));
    }
    linearMemoryBytes() { return this.mem.buffer.byteLength; }
  }
  const api = { create: Pico2Runtime.create, Pico2Runtime };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.Pico2 = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
