"""Phase 1 A1 corpus: download, standardize, train encoding models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from franklin_neuro.a1_corpus.catalog import catalog_payload
from franklin_neuro.a1_corpus.download import download_dataset, download_phase
from franklin_neuro.a1_corpus.joint import train_joint
from franklin_neuro.a1_corpus.pipeline import drop_raw, run_one, run_phase1
from franklin_neuro.a1_corpus.preprocess import preprocess_dataset
from franklin_neuro.a1_corpus.train import train_dataset, train_ready
from franklin_neuro.a1_corpus.workspace import ensure_layout, workspace_root


def run(
    action: str = "catalog",
    *,
    dataset: str | None = None,
    phase: int = 1,
    root: str | Path | None = None,
) -> dict[str, Any]:
    action = str(action).lower().replace("_", "-")
    base = ensure_layout(root)
    if action in {"catalog", "catalogue"}:
        payload = catalog_payload()
        payload["workspace"] = str(base)
        return payload
    if action == "download":
        if dataset:
            return download_dataset(str(dataset), root=base)
        return download_phase(int(phase), root=base)
    if action == "preprocess":
        if not dataset:
            return {"ok": False, "error": "preprocess needs --dataset", "physical_validation": False}
        return preprocess_dataset(str(dataset), root=base)
    if action == "train":
        if dataset:
            return train_dataset(str(dataset), root=base)
        return train_ready(root=base)
    if action in {"joint", "train-joint"}:
        return train_joint(root=base)
    if action in {"phase1", "pipeline"}:
        return run_phase1(root=base, drop=True)
    if action == "one":
        if not dataset:
            return {"ok": False, "error": "one needs --dataset", "physical_validation": False}
        return run_one(str(dataset), root=base, drop=True)
    if action == "drop-raw":
        if not dataset:
            return {"ok": False, "error": "drop-raw needs --dataset", "physical_validation": False}
        return drop_raw(str(dataset), root=base)
    if action == "status":
        raw = sorted(p.name for p in (base / "raw").glob("ds*") if p.is_dir())
        deriv = sorted(p.name for p in (base / "derivatives").glob("ds*") if p.is_dir())
        models = sorted(p.name for p in (base / "models").glob("ds*") if p.is_dir())
        return {
            "ok": True,
            "workspace": str(base),
            "raw": raw,
            "derivatives": deriv,
            "models": models,
            "catalog": catalog_payload(),
            "physical_validation": False,
        }
    return {
        "ok": False,
        "error": f"unknown action {action}",
        "known": ["catalog", "download", "preprocess", "train", "joint", "phase1", "one", "drop-raw", "status"],
        "physical_validation": False,
    }


def default_root() -> Path:
    return workspace_root()
