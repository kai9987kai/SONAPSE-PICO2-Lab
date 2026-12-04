# P2-021 size / robustness frontier (validation)

| run | deploy bytes | clean | flip 5% | flip 5% + VoteMap | Pareto (clean / 5% / 5%+VM) |
|---|---:|---:|---:|---:|---|
| pilot_C_noise_h16_s0 | 2,596 | 50.6% | 23.6% | 39.2% | ✓ ✓ ✓ |
| pilot_C_noise_h32_s0 | 5,676 | 62.8% | 23.0% | 51.0% | ✓ · ✓ |
| pilot_A_base_h64_s0 | 14,140 | 71.6% | 10.2% | 61.0% | ✓ · ✓ |
| pilot_A_base_h64_s1 | 14,140 | 79.0% | 12.2% | 69.0% | ✓ · ✓ |
| pilot_A_base_h64_s2 | 14,140 | 77.8% | 12.0% | 67.2% | · · · |
| pilot_B_belief_h64_s0 | 14,140 | 74.2% | 18.8% | 64.0% | · · · |
| pilot_B_belief_h64_s1 | 14,140 | 73.4% | 18.0% | 64.8% | · · · |
| pilot_B_belief_h64_s2 | 14,140 | 70.2% | 14.0% | 64.2% | · · · |
| pilot_C_noise_h64_s0 | 14,140 | 74.4% | 34.4% | 62.4% | · ✓ · |
| pilot_C_noise_h64_s1 | 14,140 | 69.6% | 30.8% | 56.8% | · · · |
| pilot_C_noise_h64_s2 | 14,140 | 73.2% | 31.0% | 58.8% | · · · |
| pilot_D_belief_noise_h64_s0 | 14,140 | 67.6% | 37.8% | 55.4% | · ✓ · |
| pilot_E_belief_noise_cons_h64_s0 | 14,140 | 62.2% | 35.0% | 48.2% | · · · |
| pilot_C_noise_h128_s0 | 40,284 | 77.4% | 43.2% | 58.8% | · ✓ · |
| pilot_M_noqat_h64_s0 | 94,228 | 66.2% | 34.8% | 54.2% | · · · |
