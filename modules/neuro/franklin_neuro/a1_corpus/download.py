"""OpenNeuro S3 sync. Resumable. Exclude git-annex/datalad trees."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from franklin_neuro.a1_corpus.catalog import DATASETS, S3_FILTERS, phase_ids
from franklin_neuro.a1_corpus.workspace import ensure_layout

_DEFAULT_EXCLUDE = (".datalad/*", ".git/*", "*.git/*")


def _sync_cmd(dsid: str, dest: Path) -> list[str]:
    cmd = [
        "aws",
        "s3",
        "sync",
        f"s3://openneuro.org/{dsid}",
        str(dest),
        "--no-sign-request",
    ]
    spec = S3_FILTERS.get(dsid, {})
    if spec.get("exclude_first"):
        for pat in spec["exclude_first"]:
            cmd.extend(["--exclude", pat])
        for pat in spec.get("include", []):
            cmd.extend(["--include", pat])
        return cmd
    for pat in _DEFAULT_EXCLUDE:
        cmd.extend(["--exclude", pat])
    for pat in spec.get("exclude", []):
        cmd.extend(["--exclude", pat])
    for pat in spec.get("include", []):
        cmd.extend(["--include", pat])
    return cmd


def download_dataset(dsid: str, *, root: Path | None = None) -> dict[str, Any]:
    if dsid not in DATASETS:
        return {"ok": False, "error": f"unknown dataset {dsid}", "physical_validation": False}
    root = ensure_layout(root)
    dest = root / "raw" / dsid
    dest.mkdir(parents=True, exist_ok=True)
    log = root / "logs" / f"download-{dsid}.log"
    cmd = _sync_cmd(dsid, dest)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(" ".join(cmd) + "\n")
        proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=False)
    return {
        "ok": proc.returncode == 0,
        "dataset": dsid,
        "dest": str(dest),
        "log": str(log),
        "returncode": int(proc.returncode),
        "bytes_claimed": DATASETS[dsid].get("bytes"),
        "physical_validation": False,
    }


def download_phase(phase: int = 1, *, root: Path | None = None, stop_after: str | None = None) -> dict[str, Any]:
    rows = []
    for dsid in phase_ids(phase):
        row = download_dataset(dsid, root=root)
        rows.append(row)
        if not row.get("ok"):
            break
        if stop_after and dsid == stop_after:
            break
    return {
        "ok": all(r.get("ok") for r in rows) if rows else False,
        "phase": int(phase),
        "jobs": rows,
        "physical_validation": False,
    }
