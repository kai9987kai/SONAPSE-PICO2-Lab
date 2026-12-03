# Pilot paired contrasts (validation)

| contrast / condition | baseline | variant | base | variant | Δ pp | variant-only wins | base-only wins | p (McNemar) | p (Holm, all) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| belief supervision (no noise training) / clean | A_base | B_belief | 71.6% | 74.2% | +2.6 | 75 | 62 | 0.305 | 1 |
| belief supervision (no noise training) / flip05 | A_base | B_belief | 10.2% | 18.8% | +8.6 | 63 | 20 | 2.43e-06 | 4.86e-05 |
| belief supervision (no noise training) / flip05+votemap | A_base | B_belief | 61.0% | 64.0% | +3.0 | 94 | 79 | 0.287 | 1 |
| belief supervision (with noise curriculum) / clean | C_noise | D_belief_noise | 74.4% | 67.6% | -6.8 | 46 | 80 | 0.00313 | 0.05 |
| belief supervision (with noise curriculum) / flip05 | C_noise | D_belief_noise | 34.4% | 37.8% | +3.4 | 99 | 82 | 0.234 | 1 |
| belief supervision (with noise curriculum) / flip05+votemap | C_noise | D_belief_noise | 62.4% | 55.4% | -7.0 | 63 | 98 | 0.00718 | 0.108 |
| noise curriculum (no belief) / clean | A_base | C_noise | 71.6% | 74.4% | +2.8 | 73 | 59 | 0.258 | 1 |
| noise curriculum (no belief) / flip05 | A_base | C_noise | 10.2% | 34.4% | +24.2 | 148 | 27 | 2.06e-21 | 4.52e-20 |
| noise curriculum (no belief) / flip05+votemap | A_base | C_noise | 61.0% | 62.4% | +1.4 | 89 | 82 | 0.646 | 1 |
| noise curriculum (with belief) / clean | B_belief | D_belief_noise | 74.2% | 67.6% | -6.6 | 58 | 91 | 0.00853 | 0.119 |
| noise curriculum (with belief) / flip05 | B_belief | D_belief_noise | 18.8% | 37.8% | +19.0 | 137 | 42 | 5.91e-13 | 1.24e-11 |
| noise curriculum (with belief) / flip05+votemap | B_belief | D_belief_noise | 64.0% | 55.4% | -8.6 | 69 | 112 | 0.00172 | 0.0327 |
| consistency loss / clean | D_belief_noise | E_belief_noise_cons | 67.6% | 62.2% | -5.4 | 45 | 72 | 0.0159 | 0.206 |
| consistency loss / flip05 | D_belief_noise | E_belief_noise_cons | 37.8% | 35.0% | -2.8 | 67 | 81 | 0.285 | 1 |
| consistency loss / flip05+votemap | D_belief_noise | E_belief_noise_cons | 55.4% | 48.2% | -7.2 | 48 | 84 | 0.00219 | 0.0395 |
| INT4 QAT vs no-QAT (FP32 deploy) / clean | M_noqat | D_belief_noise | 66.2% | 67.6% | +1.4 | 57 | 50 | 0.562 | 1 |
| INT4 QAT vs no-QAT (FP32 deploy) / flip05 | M_noqat | D_belief_noise | 34.8% | 37.8% | +3.0 | 69 | 54 | 0.207 | 1 |
| INT4 QAT vs no-QAT (FP32 deploy) / flip05+votemap | M_noqat | D_belief_noise | 54.2% | 55.4% | +1.2 | 64 | 58 | 0.651 | 1 |
| QAT INT4 vs PTQ4 of no-QAT model / clean | M_noqat ptq4 | D_belief_noise | 60.2% | 67.6% | +7.4 | 91 | 54 | 0.00267 | 0.0454 |
| QAT INT4 vs PTQ4 of no-QAT model / flip05 | M_noqat ptq4 | D_belief_noise | 33.2% | 37.8% | +4.6 | 80 | 57 | 0.0598 | 0.717 |
| QAT INT4 vs PTQ8 of no-QAT model / clean | M_noqat ptq8 | D_belief_noise | 66.8% | 67.6% | +0.8 | 53 | 49 | 0.767 | 1 |
| QAT INT4 vs PTQ8 of no-QAT model / flip05 | M_noqat ptq8 | D_belief_noise | 35.6% | 37.8% | +2.2 | 68 | 57 | 0.371 | 1 |

Paired on identical validation layouts and noise streams; **one training seed per arm** — these are episode-level tests of two specific trained models, not evidence about the training recipe. Seed-level replication is pending.
