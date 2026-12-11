"""Hashed Experiment 0 artifacts. Synthetic recovery is not biological ID."""

from __future__ import annotations

from typing import Any

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.foundation_model.spec import SCHEMA_ID, WORKING_NAME


def experiment_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    body = {
        "experiment": {
            "id": "experiment_0",
            "name": WORKING_NAME,
            "schema_id": SCHEMA_ID,
            "dataset_hash": payload["dataset_hash"],
            "code_hash": payload["code_hash"],
            "config_hash": payload["config_hash"],
            "seed": payload["seed"],
        },
        "geometry": payload["geometry"],
        "state": payload["state"],
        "operator": payload["operator"],
        "equation_discovery": payload["equation_discovery"],
        "results": payload["results"],
        "status": payload["status"],
        "physical_validation": False,
    }
    body["digest"] = sha256_payload(body)
    return body
