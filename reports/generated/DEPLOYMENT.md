# Deployment measurements

| item | bytes |
|---|---:|
| pico2.wasm | 9,848 |
| pico2_loader.js | 3,562 |
| minimal.html (inline loader) | 2,508 |
| native_cli_bytes | 220,672 |
| c_sources_bytes | 28,385 |
| model `pico2_neural_C_noise_h64_int4.pico2` (neural) | 14,300 |
| — same + diagnostic belief heads (visualisation only) | 14,296 |
| — runtime state + scratch / persistent state | 1,792 / 256 |
| model `pico2_hybrid_B_belief_h64_int4.pico2` (hybrid) | 14,300 |
| — same + diagnostic belief heads (visualisation only) | 30,144 |
| — runtime state + scratch / persistent state | 1,792 / 256 |
| **minimal_browser_distribution_neural** (pico2.wasm + pico2_neural_C_noise_h64_int4.pico2 + minimal.html) | **26,656** |
| **minimal_browser_distribution_hybrid** (pico2.wasm + pico2_hybrid_B_belief_h64_int4.pico2 + minimal.html) | **26,656** |

| model | mode | mean µs | median µs | p95 µs | p99 µs |
|---|---|---:|---:|---:|---:|
| neural | net | 14.05 | 14.00 | 14.10 | 15.30 |
| hybrid | net | 14.09 | 14.00 | 14.10 | 15.70 |
| hybrid | VoteMap + net | 14.16 | 14.10 | 14.20 | 14.40 |
