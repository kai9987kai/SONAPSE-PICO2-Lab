# SONAPSE-PICO2

Compact recurrent agents for a partially observable grid world, trained with belief-state supervision and
structured sensor corruption, deployed as a packed-INT4 `.pico2` file executed by a dependency-free C99 runtime
that also compiles to WebAssembly.

> **Status: v0.1 exploratory release.** All learned-model results are validation-split pilots with one training
> seed per arm. No PICO2 model has been evaluated on the locked test split. Read
> [STATUS.md](STATUS.md) and [research/LIMITATIONS.md](research/LIMITATIONS.md) before quoting any number.

## What is here

| Part | Where | State |
|---|---|---|
| PICO1-identical environment, expert, splits | `pico2/environments/` | behaviour-identical to SONAPSE-PICO (verified step-by-step) |
| Structured corruption (11 mechanisms, defined levels) | `pico2/environments/corruption.py` | implemented, tested |
| Belief-state training (occupancy / resource / visited / frontier / prediction heads), consistency loss, noise curricula, DAgger, INT4/INT8 QAT | `pico2/training/`, `pico2/architectures/` | implemented; pilot ablations in `reports/` |
| VoteMap explicit belief filter (292 B, hybrid arm) | `pico2/memory/belief_filter.py`, `runtime/c/pico2_rt.c` | Python ≡ C bit-exact |
| `.pico2` format + export / inspect / validate / convert | `pico2/formats/`, `tools/`, `docs/PICO2_FORMAT_SPEC.md` | lossless PICO1 conversion |
| C99 runtime (no libm, no malloc in core, packed INT4/INT8 kernels) | `runtime/c/` | `-Wall -Wextra -Wpedantic -Wconversion` clean; UBSan-trap fuzz tested |
| WebAssembly build of the same C sources | `runtime/wasm/` | bit-identical to native |
| Browser lab + minimal deployment page | `web/index.html`, `web/minimal.html` | functional |
| Delayed-cue memory study (P2-014) | `experiments/p2_014_delayed_cue.py` | pilot |
| Evidence audit, protocol, negative results | `research/` | |

## Quick start (Windows PowerShell)
```powershell
python -m pip install -r requirements.txt ziglang
python reproduce.py --tier smoke            # tests + native/WASM builds + tiny training run + parity
python -m http.server 8765                  # then open http://127.0.0.1:8765/web/
```
POSIX: identical commands; `sh runtime/wasm/build_wasm.sh` builds the WASM module.

Native CLI:
```powershell
python tools/build_native.py
build\pico2_cli.exe info  models\reference\pico1_gru256_int4.pico2
build\pico2_cli.exe bench models\reference\pico1_gru256_int4.pico2 20000 --votemap
python tools/validate_pico2.py models\reference\pico1_gru256_int4.pico2 --parity --wasm
```

Embedding (C):
```c
Pico2Model m; Pico2State s; static float mem[4096];
if (pico2_load(&m, model_bytes, model_len) != PICO2_OK) { /* reject */ }
pico2_state_init(&m, &s, mem, sizeof mem);           /* pico2_state_bytes(&m) tells you how much */
float logits[4];
pico2_step(&m, &s, observation55, logits);            /* optional: pico2_votemap_step() first (hybrid) */
int action = pico2_argmax(logits, 4);
```

## Results
Generated from evidence files by `python tools/make_reports.py`:
* [P2-001 PICO1 reproduction](reports/generated/P2_001_REPRODUCTION.md)
* [Pilot arms](reports/generated/PILOT_ARMS.md) and [paired contrasts](reports/generated/PILOT_CONTRASTS.md)
* [Size / robustness frontier](reports/generated/P2_021_PARETO.md)
* [Delayed-cue memory pilot](reports/generated/P2_014_DELAYED_CUE.md)
* [Deployment measurements](reports/generated/DEPLOYMENT.md)

Narrative: [reports/SCIENTIFIC_REPORT.md](reports/SCIENTIFIC_REPORT.md).

## Observation / action interface
55 float inputs: 5×5 egocentric wall bits (row-major, out-of-bounds = 1), 5×5 resource bits, one-hot previous
action (up, down, left, right), "collected last step" flag. 4 action logits out. Any environment that produces
this vector can use the runtime unchanged; other interfaces need a model with matching `obs_dim`/`act_dim`
(the format and runtime are dimension-generic).

## License
MIT (same as SONAPSE-PICO, whose frozen PICO1 package is redistributed in `baselines/pico1/`).
