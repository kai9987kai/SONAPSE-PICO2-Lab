"""Copy deployable .pico2 models into web/models/ and write web/models/models.json (sizes + SHA-256).

usage: python tools/build_web.py [--default ID]
Models are taken from models/registry.json (written by tools/package_release.py) plus the converted PICO1
reference.  Diagnostic variants are listed separately so their bytes are never confused with the deploy model.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "models"


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    entries = []
    reg = ROOT / "models" / "registry.json"
    items = json.loads(reg.read_text())["models"] if reg.exists() else []
    ref = ROOT / "models" / "reference" / "pico1_gru256_int4.pico2"
    if ref.exists():
        items.append({"id": "pico1_ref", "label": "PICO1 reference GRU-256 INT4 (converted)", "path": str(ref.relative_to(ROOT))})
    for it in items:
        src = ROOT / it["path"]
        if not src.exists():
            continue
        dst = WEB / src.name
        shutil.copyfile(src, dst)
        b = dst.read_bytes()
        entries.append({"id": it["id"], "label": it["label"], "file": src.name, "bytes": len(b),
                        "sha256": hashlib.sha256(b).hexdigest(), "diagnostic": bool(it.get("diagnostic")),
                        "hybrid": bool(it.get("hybrid"))})
    # Stable names for web/minimal.html: pico2_deploy.pico2 (neural finalist), pico2_hybrid.pico2 (hybrid finalist,
    # use with ?model=models/pico2_hybrid.pico2&filter=1).
    for it in items:
        alias = {"neural": "pico2_deploy.pico2", "hybrid": "pico2_hybrid.pico2"}.get(it["id"])
        if alias and (ROOT / it["path"]).exists():
            shutil.copyfile(ROOT / it["path"], WEB / alias)
    default = sys.argv[sys.argv.index("--default") + 1] if "--default" in sys.argv else (entries[0]["id"] if entries else None)
    (WEB / "models.json").write_text(json.dumps({"default": default, "models": entries}, indent=1))
    print(json.dumps(entries, indent=1))


if __name__ == "__main__":
    main()
