"""Generate reports/generated/*.md tables from evidence/ and experiments/runs/ (no hand-entered numbers).

usage: python tools/make_reports.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico2.evaluation.stats import holm, mcnemar, wilson  # noqa: E402

GEN = ROOT / "reports" / "generated"


def pct(x):
    return "pending" if x is None else f"{100 * x:.1f}%"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def load_runs():
    runs = {}
    for ev in sorted((ROOT / "experiments" / "runs").glob("pilot_*/eval.json")):
        r = json.loads(ev.read_text())
        runs[(r["arm"], r["hidden"], r["seed"])] = r
    return runs


def p2_001():
    p = ROOT / "evidence" / "p2_001_reproduce_pico1.json"
    if not p.exists():
        return "P2-001: pending\n"
    d = json.loads(p.read_text())
    s = ["| condition | agent | n | success (95% CI) | historical | Δ pp |", "|---|---|---:|---|---:|---:|"]
    for k, v in d["results"].items():
        c, a = k.split("/")
        s.append(f"| {c} | {a} | {v['n']} | {pct(v['success'])} {ci(v['wins'], v['n'])} | {pct(v['historical'])} "
                 f"| {v['delta_vs_historical_pp']:+.1f} |")
    return "\n".join(s) + "\n"


CONDS = ["clean", "flip05", "flip10", "clean+votemap", "flip05+votemap", "flip10+votemap"]


def arms_table(runs):
    s = ["| arm | H | bits | params | " + " | ".join(CONDS) + " | act acc clean | act acc 5% | train s |",
         "|---|---:|---:|---:|" + "---:|" * len(CONDS) + "---:|---:|---:|"]
    for (arm, h, sd), r in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        e = r["eval"]
        cells = [f"{pct(e[c]['success'])}" for c in CONDS]
        s.append(f"| {arm} (s{sd}) | {h} | {r['deploy_bits'] or 'fp32'} | {r['deploy_params']} | " + " | ".join(cells) +
                 f" | {pct(e['action_acc_clean'])} | {pct(e['action_acc_flip05'])} | {r['train_seconds']:.0f} |")
    s.append("\nn = 500 validation layouts per cell (seeds 1,000,000+i); Wilson 95% half-width ≈ ±4 pp near 50%.")
    return "\n".join(s) + "\n"


FAMILIES = {
    "belief supervision (no noise training)": ("A_base", "B_belief"),
    "belief supervision (with noise curriculum)": ("C_noise", "D_belief_noise"),
    "noise curriculum (no belief)": ("A_base", "C_noise"),
    "noise curriculum (with belief)": ("B_belief", "D_belief_noise"),
    "consistency loss": ("D_belief_noise", "E_belief_noise_cons"),
    "INT4 QAT vs no-QAT (FP32 deploy)": ("M_noqat", "D_belief_noise"),
    "curriculum vs uniform": ("F_uniform", "D_belief_noise"),
    "curriculum vs fixed 5%": ("G_fixed", "D_belief_noise"),
}


def contrasts(runs, h=64, seed=0):
    rows, pv = [], {}
    for fam, (a, b) in FAMILIES.items():
        ra, rb = runs.get((a, h, seed)), runs.get((b, h, seed))
        if not ra or not rb:
            continue
        for c in ("clean", "flip05", "flip05+votemap"):
            oa = np.array(ra["eval"][c]["outcomes"], bool)
            ob = np.array(rb["eval"][c]["outcomes"], bool)
            n01, n10, p = mcnemar(oa, ob)
            key = f"{fam} / {c}"
            pv[key] = p
            rows.append((key, a, b, oa.mean(), ob.mean(), n01, n10, p))
    rm, rd = runs.get(("M_noqat", h, seed)), runs.get(("D_belief_noise", h, seed))
    if rm and rd:  # P2-010: QAT INT4 (arm D) vs post-training quantisation of the no-QAT model (arm M)
        for b in ("ptq4", "ptq8"):
            if b not in rm:
                continue
            for c in ("clean", "flip05"):
                oa = np.array(rm[b][c]["outcomes"], bool)
                ob = np.array(rd["eval"][c]["outcomes"], bool)
                n01, n10, p = mcnemar(oa, ob)
                key = f"QAT INT4 vs {b.upper()} of no-QAT model / {c}"
                pv[key] = p
                rows.append((key, f"M_noqat {b}", "D_belief_noise", oa.mean(), ob.mean(), n01, n10, p))
    adj = holm(pv) if pv else {}
    s = ["| contrast / condition | baseline | variant | base | variant | Δ pp | variant-only wins | base-only wins | p (McNemar) | p (Holm, all) |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, a, b, ma, mb, n01, n10, p in rows:
        s.append(f"| {key} | {a} | {b} | {pct(ma)} | {pct(mb)} | {100 * (mb - ma):+.1f} | {n01} | {n10} | {p:.3g} | {adj[key]:.3g} |")
    s.append("\nPaired on identical validation layouts and noise streams; **one training seed per arm** — these are "
             "episode-level tests of two specific trained models, not evidence about the training recipe. "
             "Seed-level replication is pending.")
    return "\n".join(s) + "\n"


def seed_table(runs, h=64):
    """Seed-level replication: per-recipe mean, sd and t-interval over training seeds (replication unit = seed)."""
    from pico2.evaluation.stats import seed_ci
    by = {}
    for (arm, hh, sd), r in runs.items():
        if hh == h:
            by.setdefault(arm, {})[sd] = r
    metrics = {"clean": lambda e: e["clean"]["success"], "flip05": lambda e: e["flip05"]["success"],
               "selection (mean clean, 5%)": lambda e: (e["clean"]["success"] + e["flip05"]["success"]) / 2,
               "flip05+VoteMap": lambda e: e["flip05+votemap"]["success"]}
    s = ["| recipe | seeds | " + " | ".join(metrics) + " |", "|---|---:|" + "---:|" * len(metrics)]
    multi = {a: d for a, d in by.items() if len(d) > 1}
    for arm, d in sorted(multi.items()):
        cells = []
        for f in metrics.values():
            v = [f(d[k]["eval"]) for k in sorted(d)]
            m, (lo, hi) = seed_ci(v)
            cells.append(f"{100 * m:.1f} ± {100 * np.std(v, ddof=1):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        s.append(f"| {arm} | {len(d)} | " + " | ".join(cells) + " |")
    s.append("\nmean ± sd over training seeds [95% t-interval]. Paired recipe differences (same seed index):\n")
    s.append("| contrast | seeds | Δ selection pp (mean [95% t-CI]) | Δ clean pp | Δ flip05 pp | per-seed Δ selection |")
    s.append("|---|---:|---|---|---|---|")
    for a, b in (("A_base", "C_noise"), ("A_base", "B_belief"), ("C_noise", "B_belief")):
        if a in multi and b in multi:
            common = sorted(set(multi[a]) & set(multi[b]))
            out = []
            for key in ("selection (mean clean, 5%)", "clean", "flip05"):
                dv = [metrics[key](multi[b][k]["eval"]) - metrics[key](multi[a][k]["eval"]) for k in common]
                m, (lo, hi) = seed_ci(dv)
                out.append((f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]", dv))
            s.append(f"| {b} − {a} | {len(common)} | {out[0][0]} | {out[1][0]} | {out[2][0]} | "
                     + ", ".join(f"{100 * x:+.1f}" for x in out[0][1]) + " |")
    if not multi:
        return "Seed replication: pending\n"
    return "\n".join(s) + "\n"


def p2_014():
    p = ROOT / "evidence" / "p2_014_delayed_cue_pilot.json"
    if not p.exists():
        return "P2-014: pending\n"
    d = json.loads(p.read_text())
    by = {}
    for r in d["runs"]:
        by.setdefault(r["kind"], []).append(r)
    delays = ["10", "30", "60", "120", "240", "480"]
    s = ["| cell | params | seeds | " + " | ".join(f"delay {x}" for x in delays) + " |",
         "|---|---:|---:|" + "---:|" * len(delays)]
    for k, rs in by.items():
        cells = []
        for dl in delays:
            v = np.array([r["acc"][dl] if dl in r["acc"] else r["acc"][int(dl)] for r in rs])
            cells.append(f"{100 * v.mean():.1f} ± {100 * v.std(ddof=1) if len(v) > 1 else 0:.1f}")
        s.append(f"| {k} | {rs[0]['params']} | {len(rs)} | " + " | ".join(cells) + " |")
    if "latch" in d:
        s.append("| explicit latch (algorithmic) | 0 (16 bits state) | – | " + " | ".join("100.0" for _ in delays) + " |")
    s.append("\nAccuracy % (mean ± sd over training seeds; 1,000 test sequences per delay; chance 25%). "
             "Training delays 10–120; 240 and 480 are extrapolation.")
    return "\n".join(s) + "\n"


def pareto():
    p = ROOT / "evidence" / "p2_021_pareto.json"
    if not p.exists():
        return "P2-021: pending\n"
    d = json.loads(p.read_text())
    s = ["| run | deploy bytes | clean | flip 5% | flip 5% + VoteMap | Pareto (clean / 5% / 5%+VM) |", "|---|---:|---:|---:|---:|---|"]
    for r in sorted(d["rows"], key=lambda x: x["deploy_bytes"]):
        s.append(f"| {r['run']} | {r['deploy_bytes']:,} | {pct(r['clean'])} | {pct(r['flip05'])} | {pct(r['flip05_vm'])} | "
                 f"{'✓' if r['pareto_clean'] else '·'} {'✓' if r['pareto_flip05'] else '·'} {'✓' if r['pareto_flip05_vm'] else '·'} |")
    return "\n".join(s) + "\n"


def deployment():
    p = ROOT / "evidence" / "deployment.json"
    if not p.exists():
        return "deployment: pending\n"
    d = json.loads(p.read_text())
    s = ["| item | bytes |", "|---|---:|"]
    for k, v in d["runtime"].items():
        s.append(f"| {k} | {v if v is None else f'{v:,}'} |")
    for role, m in d["models"].items():
        s.append(f"| model `{m['file']}` ({role}) | {m['bytes']:,} |")
        s.append(f"| — same + diagnostic belief heads (visualisation only) | {m['diag_bytes']:,} |")
        if "c_info" in m:
            s.append(f"| — runtime state + scratch / persistent state | {m['c_info']['state_bytes']:,} / {m['c_info']['persistent_state_bytes']:,} |")
    for k, v in d.items():
        if k.startswith("minimal_browser"):
            s.append(f"| **{k}** ({' + '.join(v['files'])}) | **{v['bytes']:,}** |")
    s.append("")
    s.append("| model | mode | mean µs | median µs | p95 µs | p99 µs |")
    s.append("|---|---|---:|---:|---:|---:|")
    for role, m in d["models"].items():
        for key in ("bench", "bench_votemap"):
            if key in m:
                b = m[key]
                s.append(f"| {role} | {'VoteMap + net' if 'votemap' in key else 'net'} | {b['mean_ns'] / 1e3:.2f} | "
                         f"{b['median_ns'] / 1e3:.2f} | {b['p95_ns'] / 1e3:.2f} | {b['p99_ns'] / 1e3:.2f} |")
    return "\n".join(s) + "\n"


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    (GEN / "P2_001_REPRODUCTION.md").write_text("# P2-001 PICO1 reproduction (test split, frozen PICO1 package)\n\n" + p2_001(), encoding="utf-8")
    (GEN / "PILOT_ARMS.md").write_text("# Pilot arms (validation split)\n\n" + arms_table(runs), encoding="utf-8")
    (GEN / "PILOT_CONTRASTS.md").write_text("# Pilot paired contrasts (validation)\n\n" + contrasts(runs), encoding="utf-8")
    (GEN / "SEED_REPLICATION.md").write_text("# Seed-level replication (validation, GRU-64 INT4)\n\n" + seed_table(runs), encoding="utf-8")
    (GEN / "P2_014_DELAYED_CUE.md").write_text("# P2-014 delayed-cue memory pilot\n\n" + p2_014(), encoding="utf-8")
    (GEN / "P2_021_PARETO.md").write_text("# P2-021 size / robustness frontier (validation)\n\n" + pareto(), encoding="utf-8")
    (GEN / "DEPLOYMENT.md").write_text("# Deployment measurements\n\n" + deployment(), encoding="utf-8")
    print("wrote", sorted(p.name for p in GEN.glob("*.md")))


if __name__ == "__main__":
    main()
