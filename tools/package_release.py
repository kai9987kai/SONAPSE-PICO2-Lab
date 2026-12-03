"""Select finalists by the pre-registered validation rule (research/PROTOCOL.md), export deploy + diagnostic .pico2
files, validate them (Python + C loaders, C parity, WASM bit-exactness), measure the runtime, and write
models/registry.json, models/*.manifest.json and evidence/deployment.json.

usage: python tools/package_release.py
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def score(e, hybrid):
    if hybrid:
        return (e["clean+votemap"]["success"] + e["flip05+votemap"]["success"]) / 2
    return (e["clean"]["success"] + e["flip05"]["success"]) / 2


def main():
    from pico2.formats.parity import CLI
    from tools.export_pico2 import export
    from tools.validate_pico2 import validate
    runs = []
    for ev in sorted((ROOT / "experiments" / "runs").glob("pilot_*_h64_s0/eval.json")):
        r = json.loads(ev.read_text())
        runs.append((ev.parent, r))
    if not runs:
        sys.exit("no pilot runs")

    def pick(hybrid):
        best = max(runs, key=lambda x: (round(score(x[1]["eval"], hybrid), 3), -x[1]["deploy_params"], x[0].name))
        return best
    out_models, reg = ROOT / "models", []
    deployment = {"runtime": {}, "models": {}}
    for role, hybrid in (("neural", False), ("hybrid", True)):
        d, r = pick(hybrid)
        bits = r["deploy_bits"] or 4
        name = f"pico2_{role}_{r['arm']}_h{r['hidden']}_int{bits}"
        dep = export(d, out_models / f"{name}.pico2", bits)
        diag = export(d, out_models / f"{name}_diag.pico2", bits, diagnostic=True)
        val = validate(dep["path"], parity=True, wasm=True)
        man = {"role": role, "selection_rule": "research/PROTOCOL.md (pre-registered)",
               "selection_score_val": score(r["eval"], hybrid), "run": d.name, "arm": r["arm"],
               "cfg_hash": r["cfg_hash"], "deploy": dep, "diagnostic": diag, "requires_votemap": hybrid,
               "validation_split_results": {k: r["eval"][k]["success"] for k in
                                            ("clean", "flip05", "flip10", "clean+votemap", "flip05+votemap",
                                             "flip10+votemap")},
               "action_accuracy_val": {k: r["eval"][k] for k in ("action_acc_clean", "action_acc_flip05",
                                                                  "action_acc_flip05+votemap")},
               "validation": {k: val[k] for k in val if k != "header"},
               "test_split": "not evaluated (locked until confirmatory protocol)"}
        (out_models / f"{name}.manifest.json").write_text(json.dumps(man, indent=1, default=str))
        reg.append({"id": role, "label": f"PICO2 {role} ({r['arm']}, GRU-{r['hidden']} INT{bits})",
                    "path": f"models/{name}.pico2", "sha256": dep["sha256"], "bytes": dep["bytes"],
                    "hybrid": hybrid})
        reg.append({"id": role + "_diag", "label": f"PICO2 {role} + diagnostic belief heads",
                    "path": f"models/{name}_diag.pico2", "sha256": diag["sha256"], "bytes": diag["bytes"],
                    "diagnostic": True})
        deployment["models"][role] = {"file": name + ".pico2", "bytes": dep["bytes"], "diag_bytes": diag["bytes"],
                                      "parity": val}
        if CLI.exists():
            for vm in ([False, True] if hybrid else [False]):
                b = subprocess.run([str(CLI), "bench", dep["path"], "20000"] + (["--votemap"] if vm else []),
                                   capture_output=True, text=True, check=True)
                deployment["models"][role]["bench" + ("_votemap" if vm else "")] = json.loads(b.stdout)
            info = subprocess.run([str(CLI), "info", dep["path"]], capture_output=True, text=True, check=True)
            deployment["models"][role]["c_info"] = json.loads(info.stdout)
    (out_models / "registry.json").write_text(json.dumps({"models": reg}, indent=1))
    wasm = ROOT / "runtime" / "wasm" / "pico2.wasm"
    loader = ROOT / "runtime" / "wasm" / "pico2_loader.js"
    mini = ROOT / "web" / "minimal.html"
    deployment["runtime"] = {
        "pico2.wasm": wasm.stat().st_size, "pico2_loader.js": loader.stat().st_size,
        "minimal.html (inline loader)": mini.stat().st_size,
        "native_cli_bytes": CLI.stat().st_size if CLI.exists() else None,
        "c_sources_bytes": sum(p.stat().st_size for p in (ROOT / "runtime" / "c").glob("*.[ch]")),
    }
    for role in ("neural", "hybrid"):
        m = deployment["models"][role]
        deployment[f"minimal_browser_distribution_{role}"] = {
            "files": ["pico2.wasm", m["file"], "minimal.html"],
            "bytes": deployment["runtime"]["pico2.wasm"] + m["bytes"] + deployment["runtime"]["minimal.html (inline loader)"]}
    deployment["host"] = {"cpu": os.environ.get("PROCESSOR_IDENTIFIER", "unknown"), "os": os.name}
    (ROOT / "evidence" / "deployment.json").write_text(json.dumps(deployment, indent=1, default=str))
    print(json.dumps({k: v for k, v in deployment.items() if k.startswith("minimal")}, indent=1))
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_web.py"), "--default", "hybrid"], check=True)


if __name__ == "__main__":
    main()
