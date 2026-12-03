# Limitations (v0.1)

**Evidence strength**
* Every PICO2 learned-model number is a validation-split **pilot with one training seed**. Paired episode-level
  tests compare two trained models, not two training recipes. Seed variance at this size is unknown for this
  recipe (ASCENT measured sd 0.8 pp at 4.9 KB and 6.9 pp at 444 B on a related recipe).
* No PICO2 model has touched the locked test split. The only test-split numbers in this release are the P2-001
  reproduction of the frozen PICO1 package.
* One synthetic task family: a 13×13 grid world with a 5×5 egocentric binary view. Nothing here supports claims
  about general intelligence, biological plausibility, or other domains.

**Task / benchmark**
* "Action accuracy" is measured offline against a heuristic expert (MapperExpert), which itself only reaches
  ~94% success; matching it is not optimality.
* Noise is synthetic. The `flip` mechanism matches PICO1; other mechanisms are defined in
  `pico2/environments/corruption.py` and have not been validated against any real sensor.
* The browser lab uses its own PRNG; its layouts are not the Python splits. Browser statistics are demonstrations.

**Hybrid agent**
* VoteMap assumes a static world and dead-reckoned odometry. It is expected to hurt in dynamic worlds (as ASCE did
  in ASCENT) and has a torus of 16 cells, which aliases in worlds wider than 14 interior cells.
* Hybrid and neural results are always reported separately; VoteMap gains are not evidence of better learned
  representations.

**Runtime**
* Latencies were measured on a Snapdragon X Plus laptop, mostly with an x86-64 binary under emulation, while other
  workloads were running. Microcontroller timing is unmeasured.
* The scalar kernel is not SIMD-optimised. Native and WASM are bit-identical by construction (shared C, no FMA
  contraction, own `expf`); NumPy parity is tolerance-based (≤ 1e-4 logits, 100% action agreement on the tested
  traces), not exact.
* WASM memory figures are the instance's reserved linear memory (static 1 MiB model arena), not browser RSS.

**Not done (see STATUS.md)**: P2-009 distillation ladder, P2-011 pruning, P2-012 low-rank recurrence,
P2-017/018 continual learning, P2-023 structured-failure recovery study, multi-seed replication, confirmatory runs.
