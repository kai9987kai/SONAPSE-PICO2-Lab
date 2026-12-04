# PICO2 research protocol (v0.1, written 2026-12-03 before pilot arms B–M reported)

## Splits (fixed before any data generation; inherited from PICO1)
| split | seeds | use |
|---|---|---|
| train | 0 – 999,999 | expert demonstrations [0, n), DAgger seeds from 500,000 + 100,000·seed |
| validation | 1,000,000 – 1,999,999 | all model selection; closed-loop eval uses 1,000,000 + i; offline action accuracy uses 1,500,000 + i |
| test (locked) | 2,000,000 – 2,999,999 | P2-001 reproduction of the *frozen PICO1 package* only; no PICO2 model is evaluated on test until the confirmatory lock below |

`tests/test_core.py::test_split_isolation` asserts the ranges are disjoint.

## Metrics (definitions)
* **Success**: all resources collected within the horizon (PICO1's "accuracy"). Wilson 95% CI over episodes for
  one trained model; across training seeds, a t-interval over seed means (the replication unit is the training seed,
  never the episode).
* **Action accuracy**: per-step agreement with the clean MapperExpert on held-out expert trajectories, the policy
  seeing flip-corrupted frames at level p (`pico2/evaluation/offline.py`).
* **Noise level p** for each mechanism: `pico2/environments/corruption.py` (table in the module docstring).
  `flip` at p is identical to PICO1's `noise=p`.
* Paired comparisons on identical seeds: exact McNemar; Holm correction within a family.

## Exploratory pilot (this release)
Arms in `experiments/arms.py`, GRU-64, INT4-QAT, 1 training seed, validation n = 500 per condition.
Families: (a) belief supervision {A vs B, C vs D}; (b) noise training {A vs C, B vs D}; (c) consistency {D vs E};
(d) QAT {D vs M (PTQ8/PTQ4)}; (e) hybrid VoteMap on every arm.
Pilot results are **exploratory**. They select candidates; they do not establish effects.

### Finalist selection rule (fixed before B–M results were seen)
* Neural finalist: argmax over pilot arms of mean(val success clean, val success flip 5%), no filter.
* Hybrid finalist: argmax of mean(val success clean + VoteMap, val success flip 5% + VoteMap).
* Ties within 0.5 pp → fewer deployed bytes, then arm name order.
* The size ladder (P2-021) re-trains the neural finalist recipe at H ∈ {16, 32, 64, 128}.

## Continuation criteria for expensive branches
A mechanism is carried into a 3-seed standard run only if its pilot effect on the selection metric is ≥ +2 pp
over its family baseline, or it is required for the deployed system. Otherwise it is recorded as
"not continued" with its pilot numbers in NEGATIVE_RESULTS.md.

## Confirmatory stage (NOT yet run)
Before any PICO2 test-split evaluation: (1) freeze finalists (SHA-256 in `models/registry.json`); (2) set the
seed count from pilot variance (`research/STATISTICAL_ANALYSIS.md`); (3) write `research/PROTOCOL_LOCK.json`
containing the SHA-256 of this file and commit it. `reproduce.py --tier confirmatory` refuses to run otherwise.
Primary confirmatory contrasts (pre-specified): neural finalist vs PICO1 package at 5% flip noise (paired, test);
neural finalist vs PICO1 clean (non-inferiority margin 3 pp); hybrid finalist vs neural finalist at 5% flip.

## Deviations
Record every deviation here with date and reason.
* 2026-12-03: first launch of the pilot queue crashed (process cascade caused by `experiments/queue.py` shadowing
  the stdlib `queue` module). No results were produced or inspected from it; the script was renamed and rerun.
* 2026-12-03: P2-014 v1 (distractor cues in a separate channel) reached ceiling — dense GRU 100% at every delay
  10–480 on seed 0 — so it could not discriminate architectures. Archived as `evidence/p2_014_v1_easy_ceiling.json`;
  the pilot was stopped and replaced by v2 (distractors share the cue channel; a t=0 marker identifies the cue).
  Parameter counts changed with the input width (GRU 4,740; LSTM 4,756; MT-GRU 4,740; block-sparse 5,084;
  diagonal SSM 4,316 — within −9 % / +7 % of the GRU).
* 2026-12-03: P2-014 v2 without a curriculum stayed at chance for dense GRU (23.5–27.5%) and LSTM (24.5–26.7%) on
  seed 0 after 1,500 steps — no arm could learn the task, so it could not discriminate either. Archived as
  `evidence/p2_014_v2_nocurriculum_chance.json`. v3 adds a delay curriculum and 2,500 steps, applied identically to
  every cell. Task difficulty was calibrated on the GRU/LSTM baselines only; no experimental cell was inspected.

## Confirmatory lock (written 2026-12-04, before any PICO2 model was evaluated on the test split)
* **Scope.** The test evaluates the *specific frozen finalist files* in `models/registry.json` (neural = pilot_C_noise_h64_s0,
  hybrid = pilot_B_belief_h64_s0, selected by the pre-registered rule on seed 0) against the frozen PICO1 package. Inference is
  episode-level for those trained models. It does **not** test the training recipes: seed-level recipe confirmation (≥10 paired
  seeds, from pilot sd_d) is *not* part of this stage and is not claimed.
* **Test set.** n_test = 2000 test-split layouts (seeds 2,000,000 … 2,001,999), identical layouts and noise streams for all agents.
* **Conditions.** clean and flip 5% (PICO1 `noise=0.05` definition). One evaluation, no re-runs, no tuning after viewing.
* **Pre-specified contrasts (Holm over the three):**
  1. neural finalist vs PICO1 at flip 5% — success if Δ > 0 with Holm p < 0.05;
  2. neural finalist vs PICO1 clean — non-inferiority: supported only if the lower 95% bound of Δ (Wilson-based, paired) is > −3 pp;
     otherwise reported as *not shown non-inferior*;
  3. hybrid finalist vs neural finalist at flip 5% — two-sided.
* **Reporting.** All outcomes, including failures to meet these criteria, are reported in `evidence/confirmatory_test.json`
  and NEGATIVE_RESULTS.md. The test split is then considered spent for these finalists.
