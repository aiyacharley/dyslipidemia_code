"""Pre-flight check: are the dependencies and the input files in place?"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from utils import paths  # noqa: E402

PY_DEPS = ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "matplotlib"]
PY_OPTIONAL = {"docx": "supplementary table package", "fitz": "figure PDF audit"}

problems: list[str] = []
missing_mods = []
for mod in PY_DEPS:
    try:
        importlib.import_module(mod)
    except Exception as exc:                                  # noqa: BLE001
        missing_mods.append(f"{mod} ({exc.__class__.__name__})")

missing_opt = []
for mod, why in PY_OPTIONAL.items():
    try:
        importlib.import_module(mod)
    except Exception:                                         # noqa: BLE001
        missing_opt.append(f"{mod} ({why})")

missing_raw = [p.name for p in paths.CHECKSUMMED_INPUTS if not p.is_file()]
missing_proc = [p.name for p in paths.PROCESSED_FILES.values() if not p.is_file()]

print(f"repository root : {paths.ROOT}")
print(f"python          : {sys.version.split()[0]}")
print()
print("python modules  : " + ("all present" if not missing_mods else ", ".join(missing_mods)))
print("optional        : " + ("all present" if not missing_opt else ", ".join(missing_opt)))
print("data/raw        : " + ("all present" if not missing_raw
                              else f"{len(missing_raw)} missing -> {missing_raw}"))
print("data/processed  : " + ("all present" if not missing_proc
                              else f"{len(missing_proc)} missing (built by src/utils/check_inputs.py)"))
print()
if paths.SHA256_MANIFEST.is_file():
    print(f"checksum manifest: {paths.SHA256_MANIFEST.relative_to(paths.ROOT).as_posix()}")
else:
    print("checksum manifest: absent (only needed if you want the input-integrity check)")

if missing_mods:
    problems.append("install the missing python modules: pip install -r requirements.txt")
if missing_raw:
    problems.append("put the six input files listed in data/README.md into data/raw/")
if problems:
    print()
    for p in problems:
        print("TO DO: " + p)
    sys.exit(1)
print()
print("OK - ready. Next: see docs/PIPELINE.md for the stage order.")
