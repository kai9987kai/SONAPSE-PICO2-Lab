# Statistical analysis plan and pilot variance

## Units
* **Replication unit = training seed.** Effects of a *recipe* are estimated from per-seed means with a t-interval
  (`pico2.evaluation.stats.seed_ci`). Episodes are never treated as independent training replicates.
* **Within one trained model**, outcomes on identical validation layouts and noise streams are paired: exact
  two-sided McNemar test (`stats.mcnemar`), Wilson 95% intervals for single proportions.
* **Multiplicity**: Holm correction over all contrasts reported in one table (`stats.holm`), i.e. the pilot
  contrast table is one family. Effect sizes: difference in proportions (pp) and Cohen's h.

## Pilot (this release)
One seed per arm. The pilot tables are used only to (1) select finalists by the pre-registered rule in
PROTOCOL.md and (2) decide which branches continue (≥ +2 pp on the selection metric). They do not test the
recipe-level hypotheses in HYPOTHESES.md.

## Seed-count planning for confirmation
With seed sd σ (pp) and a practical effect δ = 3 pp, a two-sided paired t-test at α = 0.05 and power 0.8 needs
n ≈ ((1.96 + 0.84)·σ_d / δ)² + 1 seeds, σ_d being the sd of per-seed paired differences.
* σ is not yet estimated for PICO2 recipes (1 seed per arm). Prior estimate from ASCENT (related recipe, 4.9 KB):
  sd 0.8 pp → σ_d ≈ 1.1 pp → **n ≈ 3** seeds; at 444 B sd 6.9 pp → σ_d ≈ 9.8 pp → n ≈ 85 (infeasible; tiny models
  need larger δ or a different design).
* Planned next step: 3 seeds of the two finalists and their family baselines, estimate σ_d, then fix n in
  PROTOCOL_LOCK.json before the test split is opened.
* P2-014 reports mean ± sd over 3 seeds per cell and will use the same formula.
