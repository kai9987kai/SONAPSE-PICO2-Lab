---
license: mit
tags: [reinforcement-learning, gru, int4, quantization, wasm, tiny-models, pico2]
---
# SONAPSE-PICO2 finalists (pilot, v0.1)

Tiny GRU-64 policies (INT4 per-row quantised, 14,300 bytes each) for a 13x13 resource-collection grid world with a
5x5 binary egocentric view. Format: `.pico2` (spec in `docs/PICO2_FORMAT_SPEC.md`), runtime: zero-dependency C99 / WASM.

| file | role | val success clean / 5% flip / 5% flip + VoteMap |
|---|---|---|
| pico2_neural_C_noise_h64_int4.pico2 | neural finalist (noise-curriculum DAgger) | 74.4% / 34.4% / 62.4% |
| pico2_hybrid_B_belief_h64_int4.pico2 | hybrid finalist (belief heads; use with VoteMap filter) | 74.2% / 18.8% / 64.0% |
| *_diag.pico2 | same + diagnostic belief heads (visualisation only) | - |

Seed replication (3 training seeds, validation): noise-curriculum recipe 72.4% clean / 32.1% at 5% flip (vs 76.1% / 11.5% for the
plain recipe). The hybrid finalist's belief heads did **not** show a replicated advantage (A_base+VoteMap 65.7% vs B 64.3% at 5% flip);
B was selected by the pre-registered seed-0 rule. Larger GRU-128 (40,284 B, seed 0): 77.4% / 43.2% / 58.8%.

## Locked test-split result (n=2,000, evaluated once, protocol locked before running)
| | clean | 5% flip |
|---|---:|---:|
| PICO1 GRU-256 INT4 (126.5 KB) | 80.7% | 10.8% |
| PICO2 neural (14.3 KB) | 72.1% | 35.1% |
| PICO2 hybrid + VoteMap | 73.2% | 62.1% |

Robustness at 5% noise improved significantly (+24.3 pp neural, Holm p<1e-80); clean non-inferiority vs PICO1 (margin 3 pp) **failed** (-8.7 pp).
Two specific models, one training seed each; the recipe itself is not confirmed.

## Limitations (read this)
* Pilot numbers above are validation; finalist files are **single-seed** models (seeds 1-2 of the recipes were run for comparison only), n=500 episodes per cell (Wilson half-width ~4 pp). 
* The hybrid number depends on the 292-byte VoteMap filter (assumes a static world); neural and hybrid are different systems.
* One synthetic task. Not evidence of general intelligence or anything beyond this benchmark.
* Neural robustness at 10% flip noise is still poor (~17% success).

Code, tests, protocol and negative results: https://github.com/kai9987kai/SONAPSE-PICO2-Lab
