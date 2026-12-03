"""Train + evaluate one exploratory arm on the VALIDATION split.  Resumable: skips if eval.json exists with the
same config hash.

usage: python experiments/run_arm.py ARM [--seed S] [--hidden H] [--tier pilot|smoke] [--bits 4]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# NOTE: heavy imports (torch) live inside functions so that spawned rollout workers, which re-import this
# module as __mp_main__ on Windows, stay lightweight.

TIERS = {
    "smoke": dict(n_expert=300, dagger_rounds=1, dagger_eps=200, epochs0=2, epochs_round=1, epochs_qat=1),
    "pilot": {},
}
EVAL_N = {"smoke": 100, "pilot": 500}


def evaluate(params, n, bits_label=""):
    from pico2.environments.gridworld import VAL0
    from pico2.evaluation.offline import action_accuracy
    from pico2.evaluation.rollout import rollout, summary
    from pico2.memory.belief_filter import VoteMap
    seeds = range(VAL0, VAL0 + n)
    ev = {}
    for name, (lvl, filt) in {"clean": (0.0, None), "flip05": (0.05, None), "flip10": (0.10, None),
                              "clean+votemap": (0.0, "votemap16"), "flip05+votemap": (0.05, "votemap16"),
                              "flip10+votemap": (0.10, "votemap16")}.items():
        r = rollout(("net", params, filt), seeds, level=lvl)
        ev[name] = summary(r)
        ev[name]["outcomes"] = r["success"].astype(int).tolist()
    ev["action_acc_clean"] = action_accuracy(params, "val", n, 0.0)
    ev["action_acc_flip05"] = action_accuracy(params, "val", n, 0.05, seed=1)
    ev["action_acc_flip05+votemap"] = action_accuracy(params, "val", n, 0.05, seed=1, filt=VoteMap(16))
    return ev


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pico2_arms", ROOT / "experiments" / "arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ARMS = mod.ARMS
    from pico2.training.train import cfg_hash, load_net, merge, DEFAULT, train_agent
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--tier", default="pilot")
    ap.add_argument("--extra", default="{}", help="JSON overrides")
    a = ap.parse_args()
    over = merge(merge({"name": a.arm, "seed": a.seed, "hidden": a.hidden}, ARMS[a.arm]), TIERS[a.tier])
    over = merge(over, json.loads(a.extra))
    cfg = merge(DEFAULT, over)
    h = cfg_hash(cfg)
    out = ROOT / "experiments" / "runs" / f"{a.tier}_{a.arm}_h{a.hidden}_s{a.seed}"
    evp = out / "eval.json"
    if evp.exists() and json.loads(evp.read_text()).get("cfg_hash") == h:
        print("already done", out)
        return
    if (out / "model.pt").exists() and json.loads((out / "train_info.json").read_text())["cfg_hash"] == h:
        net = load_net(out)
        info = json.loads((out / "train_info.json").read_text())
    else:
        net, info = train_agent(over, out)
    t0 = time.time()
    bits = cfg["qat_bits"] or None
    params, _ = net.export_params(bits=bits)
    res = {"arm": a.arm, "seed": a.seed, "hidden": a.hidden, "tier": a.tier, "cfg_hash": h, "split": "val",
           "deploy_bits": bits, "deploy_params": info["deploy_params"], "train_seconds": info["train_seconds"],
           "eval": evaluate(params, EVAL_N[a.tier])}
    if not cfg["qat_bits"]:  # PTQ controls for P2-010
        for b in (8, 4):
            p2, _ = net.export_params(bits=b)
            res[f"ptq{b}"] = {k: v for k, v in evaluate(p2, EVAL_N[a.tier]).items()}
    res["eval_seconds"] = round(time.time() - t0, 1)
    evp.write_text(json.dumps(res))
    e = res["eval"]
    print(f"{a.arm} h{a.hidden} s{a.seed}: clean {e['clean']['success']:.3f} flip05 {e['flip05']['success']:.3f} "
          f"flip05+vm {e['flip05+votemap']['success']:.3f} acc {e['action_acc_clean']:.3f}/"
          f"{e['action_acc_flip05']:.3f} train {info['train_seconds']}s")


if __name__ == "__main__":
    main()
