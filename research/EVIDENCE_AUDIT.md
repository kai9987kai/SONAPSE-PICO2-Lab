# Evidence audit (SONAPSE-PICO2, 2026-12-03)

Scope: what prior SONAPSE / SUPERMIX evidence PICO2 can reuse, and what it must not reintroduce.
Method: shallow, read-only clones of the repositories below (no checkpoints or datasets downloaded; no source
repository modified). Every row gives the source, the commit inspected and the classification. "Via central" means
the finding was read from the SONAPSE-central / SUPERMIX-central synthesis reports, not from the originating repo.

| Repository | Commit inspected | How inspected |
|---|---|---|
| kai9987kai/SONAPSE-PICO | `fce93a2b2f1f` | full read of env, experts, runtime, REPORT.md; model `exports/pico-1/model.pico` re-evaluated (P2-001) |
| kai9987kai/SONAPSE-PICO-ASCENT | `81e0e51669c0` | README, TRANSFERABLE_FINDINGS, NEGATIVE_RESULTS (v0.1–v0.3), ROBUSTNESS, CONTINUAL_LEARNING, filters.py |
| kai9987kai/SONAPSE-central | `7673f6efb642` | RESEARCH_INDEX, Campaign III + IV BEST_SUPPORTED_MECHANISMS |
| kai9987kai/SUPERMIX-central | `1acd3bbd8bd3` | directory/index listing only |
| kai9987kai/SONAPSE-PLATONIC | `a9c86fb85e6c` | README pilot summary |
| kai9987kai/SONAPSE-SUPERMIX-PROMETHEAN | `1c66983b042a` | README |
| NEXUS, RECURSION, ONEIRIS, CONNECTOME, Supermix-Tether | not cloned | via central / ASCENT synthesis only — **unverified at source** |

SONAPSE-PICO-ASCENT was not in the brief's repository list but was found through the account index. It is the most
relevant prior work: a 5 KB-class successor to PICO1 with a C99 runtime, browser lab and an explicit noise filter.

## Findings

| # | Technique / finding | Source | Measured result (as reported) | Uncertainty / limits | Class | PICO2 decision |
|---|---|---|---|---|---|---|
| 1 | PICO1 task, splits and "accuracy" definition | PICO REPORT.md, env.py | "accuracy" = episode success (all 5 resources in 60 steps), not per-step action accuracy | — | Confirmed (re-run, P2-001) | Adopted unchanged; PICO2 reports both success and per-step action accuracy, defined separately |
| 2 | PICO1 GRU-256 INT4-QAT: 80.7% test, 9.2% at 5% flip noise | PICO Q3 | 80.7% [78.1, 83.0] n=1000 | 1 training seed | Confirmed (exact reproduction, P2-001) | Frozen reference baseline |
| 3 | INT4 needs QAT (PTQ −5.6 pp at GRU-64) | PICO Q6 / P10 | 70.7 → 76.3% | 1 seed, val | Promising | Re-tested as arm `M_noqat` (P2-010) |
| 4 | Beyond ~130 KB, bytes buy nothing; limiter is imitation quality | PICO Q10 | GRU-512/768 ≤ GRU-256 on val | exploratory | Promising | PICO2 targets 10–60 KB students and more DAgger, not larger models |
| 5 | Procrustes / hidden-state KD ≈ shuffled control | PICO P03/P04; PLATONIC pilot (ridge ≈ Procrustes) | 75.7 vs 74.8 (shuffled) | 3 seeds | Inconclusive / null | **Not used**; plain behaviour cloning + DAgger |
| 6 | Region connectome below GRU at equal params, 4× slower | PICO P06 | 65–68% vs GRU-32 67–68% | 2 seeds | Negative (this task) | Not in the deploy path; only the separate delayed-cue study (P2-014) may revisit it |
| 7 | Real connectome wiring vs shuffled/rewired adds nothing | central Campaign III (Expanse-v2 R-CNS-006, Supermix v91) | −0.11% loss vs −0.25% preregistered | 3 new seeds | Negative | Do not claim connectome benefits without a task where memory is the bottleneck |
| 8 | Causal (ablation) pruning > magnitude | PICO P09; ASCENT | 75.0 vs 64.3% at 25% | 1 seed; ASCENT: no effect after full training (−1.4 pp n.s.) | Inconclusive | Not used in v0.1 |
| 9 | Explicit invariant-gated consensus map fixes flip noise (ASCE, 548 B) | ASCENT ROBUSTNESS | teacher 20/256 → 174/256 at 5%; 0 clean changes | independently replicated (Argon/Astra) | Confirmed (external) | Independent re-design **VoteMap** (292 B) as the *hybrid* arm, reported separately |
| 10 | Noise-aware training + filter worse than filter alone; noise training costs ~4 pp clean | ASCENT NEGATIVE 3 | −6.0 pp; −4.0 pp clean | 3 seeds, Holm | Negative (for flip-only noise-aware distillation) | Re-tested with *belief supervision* + structured noise (arms C/D/E); interaction with VoteMap measured, not assumed |
| 11 | Filter harmful in non-stationary worlds and under persistent bias | ASCENT NEGATIVE 6 | −6.6 pp clean (dynamic) | — | Confirmed (external) | Evaluated on `dynamic` condition; documented limit |
| 12 | Predictive (MPMC) loss did not improve policy; prediction gate catastrophic | ASCENT NEGATIVE 11–12 | −9.1/−0.8/−0.1 pp | 3 seeds | Negative | Predictive head kept only as a removable auxiliary loss, ablated alone (`K_pred_only`); no prediction gate |
| 13 | Recurrent prediction success does not transfer to closed-loop control; imagined planning < reactive | RECURSION, ONEIRIS (via ASCENT/central) | 55/96 vs 96/96 | via synthesis | Negative (unverified at source) | No planning/imagination module |
| 14 | EWC only cost plasticity on default→dense; no forgetting occurred | ASCENT CONTINUAL | −2.0 to −4.5 pp new task | 3 seeds | Negative (compatible task pair) | Continual study (P2-017/018) must use interfering tasks; pending |
| 15 | Replay forms the retention/plasticity Pareto front | central Campaign IV | split digits 0.185 → 0.544 | 10 seeds, synthetic/UCI | Confirmed (other domain) | Preferred continual mechanism when P2-017 runs |
| 16 | Hard routing / grafting / failure-guided learning | central Campaign III | rejected | multi-seed | Negative | Not used |
| 17 | Tether specialist-reliability gating | central rank 1 | +14 to +23 pts under damage | synthetic digits | Promising (other domain) | Not applicable to single-agent v0.1 |
| 18 | Upstream C runtime f16/i8/i4 bias bug | ASCENT V03 NEGATIVE 1 | 138/240 actions | — | Confirmed bug class | PICO2 C loader tests every dtype path with multi-step parity |
| 19 | Strict sequential fp32 sum misses 1e-5 logit tolerance on GRU-256 | ASCENT V03 NEGATIVE 2 | 1.3e-5 | — | Confirmed | PICO2 tolerance is 1e-4 logits + 100% action agreement; native vs WASM required bit-exact (they share code) |
| 20 | Packed streaming kernels slower than expanded FP32 on small models | ASCENT V03 NEGATIVE 3 | 3.1 vs 1.7 µs | emulated x86 | Confirmed | PICO2 accepts this cost for RAM; latency reported honestly |

## Not inspected (blockers)
* Hugging Face banks (`Kai9987kai/SONAPSE-EVIDENCE`, `SONAPSE-CHECKPOINTS`, …) were not accessed in this session:
  nothing in PICO2's first milestone required their checkpoints, and the brief asks for targeted retrieval only.
* NEXUS, RECURSION, ONEIRIS, CONNECTOME and Tether were not cloned; their rows above are second-hand.
