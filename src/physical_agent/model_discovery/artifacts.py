"""Hashed discovery artifacts."""

from __future__ import annotations

from typing import Any

from physical_agent.core.primitives import content_hash
from physical_agent.model_discovery.spec import SCHEMA_ID, VERSION


def discovery_artifact(payload: dict[str, Any]) -> dict[str, Any]:
    body = {
        "schema_id": SCHEMA_ID,
        "engine_version": VERSION,
        "backend": payload.get("backend"),
        "best": payload.get("best"),
        "n_candidates": payload.get("n_candidates"),
        "dataset": payload.get("dataset"),
        "benchmark": payload.get("benchmark"),
        "physical_validation": False,
    }
    body["digest"] = content_hash(body)
    return body
