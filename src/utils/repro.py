"""Reproducibility bookkeeping: session info, seeds, run logs, output manifest.

Every pipeline script opens with :func:`start_run` and closes with
:func:`finish_run`; that pair writes a machine-readable record of

* the git state (commit, dirty flag, diff stat) when the project is versioned,
* the Python/R versions and the exact versions of every imported package,
* the seeds used,
* every input's SHA256 and every output's path + SHA256,
* wall-clock duration and exit status.

The record lands in ``outputs/99_repro/`` (one JSON per run plus a rolling
``run_index.tsv``), so a reviewer's "was this computed from these files?" can
be answered without re-reading the code.

Seed policy (project-wide, stated once here so scripts cannot drift):
``BASE_SEED = 20261111``. Each analysis derives its own seed as
``derive_seed("layer.step", replicate)`` -- a stable hash of the label, so the
same step always gets the same seed regardless of run order, and adding a new
step never shifts an existing one.
"""

from __future__ import annotations

import atexit
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # package import (normal use: scripts add src/ to sys.path)
    from .paths import OUTPUT_SUBDIRS, RAW_DIR, ROOT, rel
except ImportError:  # direct execution: python src/utils/repro.py
    from paths import OUTPUT_SUBDIRS, RAW_DIR, ROOT, rel

# --------------------------------------------------------------------------- #
# Seeds
# --------------------------------------------------------------------------- #
BASE_SEED = 20261111
#: Number of repeated splits for any resampled procedure (10, per protocol).
N_SPLITS = 10
#: Replicate seed stride: split r uses BASE_SEED + r * SEED_STRIDE.
SEED_STRIDE = 100


def derive_seed(label: str, replicate: int = 0) -> int:
    """Stable seed from a human-readable label; independent of call order.

    ``derive_seed("phenotype.models", 3)`` always returns the same value, so
    re-running one step alone reproduces that step exactly.
    """
    key = f"{BASE_SEED}:{label}:{replicate}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "big") % (2 ** 31 - 1)


def split_seed(replicate: int) -> int:
    """Seed for stratified split number *replicate* (0-based)."""
    return BASE_SEED + replicate * SEED_STRIDE


def split_seeds(n: int = N_SPLITS) -> list[int]:
    """Seeds for the n repeated splits."""
    return [split_seed(i) for i in range(n)]


# --------------------------------------------------------------------------- #
# Environment capture
# --------------------------------------------------------------------------- #
def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return ""


def python_packages(packages: Sequence[str] | None = None) -> dict[str, str]:
    """Versions of the scientific stack actually required by this project."""
    default = [
        "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib",
        "seaborn", "xgboost", "shap", "boruta", "networkx", "pillow",
        "matplotlib-venn", "joblib", "openpyxl", "python-pptx", "pyyaml",
    ]
    names = list(packages) if packages is not None else default
    out = {}
    for n in names:
        v = _pkg_version(n)
        out[n] = v if v else "NOT INSTALLED"
    return out


def r_version(rscript: str | None = None) -> dict[str, Any]:
    """R version string and the R packages the pipeline depends on.

    Missing packages are reported explicitly (``"NOT INSTALLED"``) rather than
    silently skipped: the protocol document lists the fallbacks.
    """
    exe = rscript or os.environ.get("RSCRIPT") or _find_rscript()
    if not exe:
        return dict(available=False, rscript=None, version="", packages={})
    probe = (
        'cat(R.version.string, "\\n");'
        'for (p in c("lme4","lmerTest","mediation","ropls","Maaslin2","vegan",'
        '"qvalue","tableone","boot","mice","glmnet","rms","ggplot2","ggpubr",'
        '"patchwork","pheatmap","ComplexHeatmap","pROC","VIM","broom","emmeans",'
        '"lavaan","pls","caret","randomForest","ranger","xgboost","ggrepel",'
        '"svglite","ragg","showtext","fdrtool","EValue","limma","edgeR","DESeq2",'
        '"ANCOMBC","phyloseq","microbiome","data.table","dplyr","tidyr","readr"))'
        '{v <- tryCatch(as.character(packageVersion(p)), error=function(e) "NOT INSTALLED");'
        'cat(p, ":", v, "\\n")}'
    )
    try:
        proc = subprocess.run([exe, "-e", probe], capture_output=True, text=True,
                              timeout=180, encoding="utf-8", errors="replace")
        lines = [l for l in proc.stdout.splitlines() if l.strip()]
        version = lines[0].strip() if lines else ""
        packages = {}
        for line in lines[1:]:
            name, _, ver = line.partition(":")
            packages[name.strip()] = ver.strip()
        return dict(available=True, rscript=exe, version=version, packages=packages)
    except Exception as exc:  # pragma: no cover - environment dependent
        return dict(available=False, rscript=exe, version="", packages={},
                    error=f"{type(exc).__name__}: {exc}")


def _find_rscript() -> str | None:
    candidates = [
        r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe",
        r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe",
        "/usr/bin/Rscript", "/usr/local/bin/Rscript",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    from shutil import which
    return which("Rscript")


def git_state() -> dict[str, Any]:
    """Commit / branch / dirty flag for the directory containing this project."""
    def _run(args: Sequence[str], cwd: Path) -> str:
        try:
            return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True,
                                  timeout=30, encoding="utf-8",
                                  errors="replace").stdout.strip()
        except Exception:
            return ""

    for cwd in (ROOT, ROOT.parent):
        commit = _run(["git", "rev-parse", "HEAD"], cwd)
        if commit:
            status = _run(["git", "status", "--porcelain"], cwd)
            return dict(versioned=True, root=str(cwd), commit=commit,
                        branch=_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd),
                        dirty=bool(status), dirty_files=status.splitlines()[:50])
    return dict(versioned=False, root=None, commit=None, branch=None, dirty=None)


def session_info() -> dict[str, Any]:
    """Everything needed to state "analyses were run under ..." in the paper."""
    return dict(
        timestamp=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        python=dict(version=sys.version.split()[0], executable=sys.executable,
                    implementation=platform.python_implementation()),
        platform=dict(system=platform.system(), release=platform.release(),
                      machine=platform.machine(), processor=platform.processor()),
        hostname=platform.node(),
        packages=python_packages(),
        r=r_version(),
        git=git_state(),
        cwd=str(Path.cwd()),
        project_root=str(ROOT),
        environment={k: v for k, v in os.environ.items()
                     if k.startswith(("LIPID", "OMP_", "MKL_", "OPENBLAS_", "NUMEXPR_"))},
    )


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Run tracking
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class RunRecord:
    """Mutable record of one pipeline execution."""

    script: str
    run_id: str
    started: str
    output_dir: Path
    status: str = "running"
    seeds: dict[str, Any] = dataclasses.field(default_factory=dict)
    inputs: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    outputs: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    session: dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str | None = None
    duration_s: float | None = None

    # -- inputs / outputs ---------------------------------------------------
    def add_input(self, path: Path, note: str = "") -> None:
        p = Path(path)
        self.inputs.append(dict(path=rel(p), bytes=p.stat().st_size if p.is_file() else 0,
                                sha256=file_sha256(p) if p.is_file() else "",
                                note=note))

    def add_output(self, path: Path, note: str = "") -> None:
        p = Path(path)
        self.outputs.append(dict(path=rel(p), bytes=p.stat().st_size if p.is_file() else 0,
                                 sha256=file_sha256(p) if p.is_file() else "",
                                 note=note))

    def add_inputs(self, paths: Iterable[Path]) -> None:
        for p in paths:
            self.add_input(p)

    def note(self, text: str) -> None:
        self.notes.append(text)

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"output_dir": rel(self.output_dir)}

    def write(self, index: bool = True) -> Path:
        target = self.output_dir / f"{self.stem()}.json"
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False,
                                     default=str), encoding="utf-8")
        if index:
            _append_index(self, target)
        return target

    def stem(self) -> str:
        name = Path(self.script).stem
        return f"{name}__{self.run_id}"


def _append_index(rec: RunRecord, json_path: Path) -> None:
    index = rec.output_dir / "run_index.tsv"
    header = "\t".join(["run_id", "script", "started", "status", "duration_s",
                        "n_inputs", "n_outputs", "record", "notes"])
    line = "\t".join([
        rec.run_id, rec.script, rec.started, rec.status,
        "" if rec.duration_s is None else f"{rec.duration_s:.1f}",
        str(len(rec.inputs)), str(len(rec.outputs)),
        json_path.name, "; ".join(rec.notes).replace("\t", " ").replace("\n", " "),
    ])
    new = not index.is_file()
    with open(index, "a", encoding="utf-8") as fh:
        if new:
            fh.write(header + "\n")
        fh.write(line + "\n")


_ACTIVE: RunRecord | None = None


def start_run(script: str | None = None, output_dir: Path | None = None,
              seeds: Mapping[str, Any] | None = None,
              note: str | None = None) -> RunRecord:
    """Open a run record, capture the environment, and register cleanup.

    Passing ``SCRIPT`` (usually ``__file__``) is enough; the record's output
    directory defaults to ``outputs/99_repro/<script stem>/``.
    """
    global _ACTIVE
    script = str(script or sys.argv[0])
    stem = Path(script).stem or "session"
    outdir = Path(output_dir) if output_dir else OUTPUT_SUBDIRS["repro"] / stem
    outdir.mkdir(parents=True, exist_ok=True)
    rec = RunRecord(
        script=rel(Path(script)) if Path(script).is_file() else script,
        run_id=_dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
        started=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        output_dir=outdir,
        seeds=dict(seeds or {}),
    )
    rec.session = session_info()
    if note:
        rec.note(note)
    _ACTIVE = rec

    def _flush_on_exit() -> None:
        if _ACTIVE is rec and rec.status == "running":
            rec.status = "interrupted"
            try:
                rec.write()
            except Exception:
                pass

    atexit.register(_flush_on_exit)
    return rec


def current_run() -> RunRecord | None:
    """The run record opened by :func:`start_run`, if any."""
    return _ACTIVE


def finish_run(rec: RunRecord | None = None, status: str = "ok") -> Path:
    """Close the record, stamp duration and status, and write the JSON."""
    global _ACTIVE
    rec = rec or _ACTIVE
    if rec is None:
        raise RuntimeError("finish_run() called without an active run")
    rec.status = status
    try:
        started = _dt.datetime.fromisoformat(rec.started)
        rec.duration_s = (_dt.datetime.now().astimezone() - started).total_seconds()
    except Exception:
        rec.duration_s = None
    path = rec.write()
    if _ACTIVE is rec:
        _ACTIVE = None
    print(f"[repro] run record -> {rel(path)}  (status={status})")
    return path


def fail_run(exc: BaseException, rec: RunRecord | None = None) -> Path:
    """Record a failure with its traceback, then re-raise at the caller's discretion."""
    rec = rec or _ACTIVE
    if rec is None:
        raise RuntimeError("fail_run() called without an active run")
    rec.error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    rec.note("FAILED: " + rec.error.replace("\n", " ")[:400])
    return finish_run(rec, status="failed")


def log_run(script: str, **kwargs) -> RunRecord:
    """Convenience alias for ``start_run`` (readability in pipeline scripts)."""
    return start_run(script, **kwargs)


# --------------------------------------------------------------------------- #
# Managed output paths
# --------------------------------------------------------------------------- #
def output_path(name: str, layer: str = "repro", subdir: str | None = None) -> Path:
    """Path inside a controlled output directory, with parents created.

    Scripts must never write into ``data/`` or an arbitrary folder; use this
    (or :func:`paths.out`) so that every artefact is discoverable.
    """
    base = OUTPUT_SUBDIRS[layer]
    p = base / (Path(subdir) if subdir else Path()) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def register_output(rec: RunRecord, path: Path, note: str = "") -> Path:
    """Record an artefact in the run record and return it unchanged."""
    rec.add_output(path, note=note)
    return path


def save_table(df, name: str, layer: str = "repro", subdir: str | None = None,
               rec: RunRecord | None = None, index: bool = False,
               note: str = "") -> Path:
    """Write a TSV artefact into a controlled directory and log it."""
    import pandas as pd  # local import: repro must stay cheap to import

    assert isinstance(df, pd.DataFrame), "save_table expects a DataFrame"
    path = output_path(name, layer=layer, subdir=subdir)
    df.to_csv(path, sep="\t", index=index)
    if rec is not None:
        rec.add_output(path, note=note or f"table {df.shape[0]}x{df.shape[1]}")
    return path


def save_json(obj: Any, name: str, layer: str = "repro", subdir: str | None = None,
              rec: RunRecord | None = None, note: str = "") -> Path:
    """Write a JSON artefact into a controlled directory and log it."""
    path = output_path(name, layer=layer, subdir=subdir)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    if rec is not None:
        rec.add_output(path, note=note or "json")
    return path


# --------------------------------------------------------------------------- #
# Environment guard
# --------------------------------------------------------------------------- #
def assert_environment(strict: bool = False) -> dict[str, Any]:
    """Fail fast if the interpreter or stack is not the documented one.

    The system ``python`` (3.14, no scientific stack) must never run these
    scripts; running under it produces confusing import errors far from the
    cause. ``strict=True`` additionally requires the documented Python series.
    """
    info = session_info()
    major, minor = sys.version_info[:2]
    problems = []
    if (major, minor) < (3, 10):
        problems.append(f"Python {sys.version.split()[0]} is too old (need >= 3.10)")
    missing = [k for k, v in info["packages"].items() if v == "NOT INSTALLED"
               and k in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
                         "statsmodels", "seaborn")]
    if missing:
        problems.append(f"missing core packages: {missing} (are you using the "
                        f"Anaconda interpreter, not the system python?)")
    if strict and (major, minor) != (3, 11):
        problems.append(f"documented environment is Python 3.11, found "
                        f"{major}.{minor}")
    if problems:
        raise RuntimeError("environment check failed:\n  - " + "\n  - ".join(problems))
    return info


def print_session_summary(info: Mapping[str, Any] | None = None) -> None:
    """Human-readable one-screen summary for the console log."""
    info = info or session_info()
    print(f"[repro] {info['timestamp']}")
    print(f"[repro] python {info['python']['version']}  ({info['python']['executable']})")
    r = info.get("r", {})
    print(f"[repro] R      {r.get('version') or 'not found'}"
          f"  missing pkgs: "
          f"{[k for k, v in r.get('packages', {}).items() if v == 'NOT INSTALLED']}")
    git = info.get("git", {})
    print(f"[repro] git    {git.get('commit') or 'not versioned'}"
          f"{' (dirty)' if git.get('dirty') else ''}")
    print(f"[repro] root   {info['project_root']}")


if __name__ == "__main__":  # pragma: no cover - manual diagnostics
    assert_environment(strict=False)
    print_session_summary()
    print("split seeds:", split_seeds())
    print("derive_seed('demo', 0..2):", [derive_seed("demo", i) for i in range(3)])
