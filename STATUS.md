# STATUS (2026-12-03)

## Completed and verified
* Environment/expert parity with PICO1 (0 mismatches / 80 episodes); P2-001 reproduction on the test split.
* `.pico2` format + spec, Python reader/writer, malformed-input tests; zero-dependency C99 runtime (native + UBSan build);
  WASM build bit-identical to native; NumPy parity max |dlogit| ~1e-6, 100% action agreement (1,074 steps).
* 46 tests pass (`python -m pytest tests`).
* Web lab + minimal demo run both finalists in-browser (verified in the in-app browser).
* Pilot arms A,B,C,D,E,M (GRU-64, 1 seed, val n=500); size points C h16/h32; P2-014 (5 cells x 3 seeds).

## Results (validation pilots, see reports/generated and research/NEGATIVE_RESULTS.md)
* Noise-curriculum DAgger: 5% flip 10.2% -> 34.4% at equal clean success (1 seed).
* VoteMap hybrid reaches 62-64% at 5% flip; best hybrid is the clean-trained belief-head model (B).
* Consistency loss and belief-heads-with-noise: negative. SSM memory cell: negative. Connectome/multi-timescale: tie at ceiling (H7 untested).
* Selected by the pre-registered rule: neural = C_noise (54.4%), hybrid = B_belief (69.1%). 14,300 B INT4 files, ~14 us/step native.

## Seed replication (3 seeds, GRU-64): noise training replicates (+20.6 pp at 5% flip); belief-head gain and 'B is best hybrid' do NOT replicate (see NEGATIVE_RESULTS N7).

## Not done / pending
* Completed after first push: C_noise h128 (77.4 / 43.2 / 58.8 clean/5%/5%+VoteMap, 40,284 B) and seeds 1-2 for A, B, C (see SEED_REPLICATION.md).
* DONE 2026-12-04: confirmatory test (n=2000) of frozen finalists - see NEGATIVE_RESULTS N8 (robustness win at 5% flip; clean non-inferiority FAILED, -8.7 pp).
* Not run: P2-007 (F/G arms), P2-009, 011, 012, 017, 018, 022, 023, 024, 025; confirmatory test-split evaluation of PICO2 models.
* Full SCIENTIFIC/PERFORMANCE/ABLATION/REPRODUCIBILITY reports not written; use reports/generated/*.md and research/*.md.
* Every PICO2 number is a single-seed validation pilot. Test split now spent for the two frozen finalists only (N8).

## Resources
Snapdragon X Plus laptop, 4 worker processes, ~16 GB disk free at start; total experiments dir < 10 MB.

## Next
Finish seeds/h128, rerun `tools/package_release.py` + `tools/make_reports.py`, set seed count from pilot variance, lock protocol, then confirmatory.
