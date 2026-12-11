"""Download → preprocess → train → drop raw. Phase 1 only unless asked."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from franklin_neuro.a1_corpus.catalog import PHASE1_DOWNLOAD_ORDER
from franklin_neuro.a1_corpus.download import download_dataset
from franklin_neuro.a1_corpus.preprocess import preprocess_dataset
from franklin_neuro.a1_corpus.train import train_dataset
from franklin_neuro.a1_corpus.workspace import ensure_layout


def _log(root: Path, line: str) -> None:
    path = root / "logs" / "phase1.log"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip() + "\n")


def already_trained(dsid: str, root: Path) -> bool:
    return (root / "models" / dsid / "summary.json").is_file()


def drop_raw(dsid: str, *, root: Path) -> dict[str, Any]:
    raw = root / "raw" / dsid
    if not raw.exists():
        return {"ok": True, "dropped": False, "dataset": dsid}
    shutil.rmtree(raw)
    return {"ok": True, "dropped": True, "dataset": dsid, "path": str(raw)}


def run_one(dsid: str, *, root: Path | None = None, drop: bool = True) -> dict[str, Any]:
    root = ensure_layout(root)
    _log(root, f"==== {dsid} ====")
    if already_trained(dsid, root) and any((root / "derivatives" / dsid).glob("*.npz")):
        dropped = drop_raw(dsid, root=root) if drop else None
        row = {
            "ok": True,
            "dataset": dsid,
            "skipped": "already trained",
            "drop_raw": dropped,
            "physical_validation": False,
        }
        _log(root, json.dumps(row))
        return row
    down = download_dataset(dsid, root=root)
    _log(root, json.dumps({"download": {k: v for k, v in down.items() if k != "bytes_claimed"}}))
    if not down.get("ok"):
        return {"ok": False, "dataset": dsid, "download": down, "physical_validation": False}
    prep = preprocess_dataset(dsid, root=root)
    _log(root, json.dumps({k: v for k, v in prep.items() if k != "written"}))
    if not prep.get("ok"):
        return {
            "ok": False,
            "dataset": dsid,
            "download": down,
            "preprocess": prep,
            "physical_validation": False,
        }
    fit = train_dataset(dsid, root=root)
    _log(root, json.dumps({k: v for k, v in fit.items() if k != "files"}))
    dropped = None
    if drop and prep.get("n_files"):
        dropped = drop_raw(dsid, root=root)
        _log(root, json.dumps(dropped))
    return {
        "ok": bool(fit.get("ok")),
        "dataset": dsid,
        "download": down,
        "preprocess": {k: v for k, v in prep.items() if k != "written"},
        "train": {k: v for k, v in fit.items() if k != "files"},
        "drop_raw": dropped,
        "physical_validation": False,
    }


def run_phase1(*, root: Path | None = None, drop: bool = True, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    root = ensure_layout(root)
    jobs = []
    for dsid in PHASE1_DOWNLOAD_ORDER:
        if dsid in skip:
            continue
        jobs.append(run_one(dsid, root=root, drop=drop))
    return {
        "ok": all(j.get("ok") for j in jobs) if jobs else False,
        "jobs": jobs,
        "physical_validation": False,
        "notes": [
            "Phase 1 only. Phase 3 EEG/MEG stays off disk.",
            "Ridge encoding is not a recovered A1 PDE.",
        ],
    }
