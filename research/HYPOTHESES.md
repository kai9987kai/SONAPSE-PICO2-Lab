# Hypotheses (written before the pilot arms B–M reported)

| ID | Hypothesis | Primary contrast | Metric | Direction / threshold for continuation |
|---|---|---|---|---|
| H1 (P2-002…005) | Auxiliary belief-state supervision (occupancy, resources, visited, frontier, prediction) improves a compact GRU policy | A vs B; C vs D | val success, clean and 5% flip | ≥ +2 pp on mean(clean, 5%) |
| H2 (P2-006) | Training on structured corruption (DAgger on noisy states with clean-expert labels + on-the-fly corruption) raises 5% flip success far above PICO1's ~10% | A vs C; B vs D | val success at 5% flip | ≥ +10 pp at 5% with ≤ 3 pp clean loss |
| H3 (P2-007) | A noise curriculum beats uniform and fixed noise sampling | D vs F, D vs G | mean(clean, 5%) | ≥ +2 pp |
| H4 (P2-008) | Representation + policy consistency between clean and corrupted runs adds robustness | D vs E | 5% flip | ≥ +2 pp |
| H5 (P2-010) | INT4 QAT recovers the PTQ loss at GRU-64 | D (QAT4) vs M (PTQ4) | mean(clean, 5%) | QAT ≥ PTQ4 + 2 pp |
| H6 (P2-016) | The explicit 292 B VoteMap filter adds robustness on top of the best neural policy | each arm ± VoteMap | 5% flip | prior evidence (ASCENT) predicts large gains for clean-trained policies and smaller gains for noise-trained ones |
| H7 (P2-014) | A connectome-style block-sparse or multi-timescale cell retains a delayed cue better than a parameter-matched dense GRU / LSTM | each vs GRU | accuracy at delays 240 / 480 | ≥ +3 pp (practical threshold from the brief) |
| H8 (P2-021) | Below ~10 KB, success degrades steeply (ASCENT: knee between 1 and 2.5 KB) | H ∈ {16,32,64,128} | success vs deploy bytes | descriptive |

Prior evidence and negative results that shaped these (see EVIDENCE_AUDIT.md): ASCENT found noise-aware training
costs ~4 pp clean and is worse than the filter alone (H2/H6 risk); predictive losses did not help (H1 risk for the
`pred` head, tested alone in arm K); connectome topology has not helped anywhere in the programme (H7 risk).
