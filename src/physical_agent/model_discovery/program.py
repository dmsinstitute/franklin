"""Run discovery on a dataset or the v0.1 benchmark gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from physical_agent.model_discovery.artifacts import discovery_artifact
from physical_agent.model_discovery.benchmarks import BENCHMARKS, V01_GATE
from physical_agent.model_discovery.export import to_executable
from physical_agent.model_discovery.motifs import record_terms
from physical_agent.model_discovery.search import discover
from physical_agent.model_discovery.spec import SCHEMA_ID, VERSION, program_schema
from physical_agent.model_discovery.types import DiscoveryDataset


def recover_terms(model: dict[str, Any], expected: dict[str, tuple[str, ...]]) -> bool:
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in model.get("equations", [])}
    for state, need in expected.items():
        got = eqs.get(state, set())
        if not set(need).issubset(got):
            return False
    return True


def run_dataset(
    ds: DiscoveryDataset,
    *,
    backend: str = "sparse_library",
    seed: int = 0,
) -> dict[str, Any]:
    result = discover(ds, backend=backend, seed=int(seed))
    expected = ds.metadata.get("expected") or {}
    recovered = False
    if result.get("best") and expected:
        recovered = recover_terms(result["best"], expected)
        if recovered and result["best"].get("status") in {
            "HELD_OUT_VALIDATED",
            "SYNTHETICALLY_RECOVERED",
        }:
            result["best"]["status"] = "SYNTHETICALLY_RECOVERED"
        for eq in result["best"].get("equations", []):
            record_terms([t["term"] for t in eq["rhs"]], domain=str(ds.metadata.get("system", "")))
    result["term_recovery"] = recovered
    result["dataset"] = {
        "kind": ds.kind,
        "n_times": ds.n_times,
        "states": ds.state_names(),
        "system": ds.metadata.get("system"),
        "synthetic_ground_truth": bool(ds.metadata.get("synthetic_ground_truth")),
    }
    result["schema_id"] = SCHEMA_ID
    result["engine_version"] = VERSION
    result["artifact"] = discovery_artifact(result)
    if result.get("best"):
        result["physide"] = to_executable(result["best"])
    result["schema"] = program_schema()
    return result


SPECIAL_BENCHMARKS = {
    "failures": "failure-ladder",
    "failure-ladder": "failure-ladder",
    "failure_ladder": "failure-ladder",
    "latent": "latent-gap",
    "latent-gap": "latent-gap",
    "latent_gap": "latent-gap",
}


def run_benchmark(name: str, *, backend: str = "sparse_library", seed: int = 0) -> dict[str, Any]:
    key = str(name)
    special = SPECIAL_BENCHMARKS.get(key)
    if special == "failure-ladder":
        from physical_agent.model_discovery.ladder import run_failure_ladder

        return run_failure_ladder(backend=backend, seed=int(seed))
    if special == "latent-gap":
        from physical_agent.model_discovery.latent import run_latent_program

        return run_latent_program(backend=backend, seed=int(seed))
    if name not in BENCHMARKS:
        return {
            "ok": False,
            "error": f"unknown benchmark {name}",
            "known": sorted(list(BENCHMARKS) + sorted(set(SPECIAL_BENCHMARKS))),
            "physical_validation": False,
        }
    ds = BENCHMARKS[name](seed=int(seed))
    payload = run_dataset(ds, backend=backend, seed=int(seed))
    payload["benchmark"] = name
    payload["passed"] = bool(payload.get("ok") and payload.get("best") and payload.get("term_recovery"))
    if name == "hidden_oscillator":
        payload["passed"] = bool(payload.get("best"))
        payload["notes"] = list(payload.get("notes", [])) + [
            "hidden state y was not observed; term recovery is not required"
        ]
    if name in {
        "smeared_diffusion",
        "a1_driven_unobserved",
        "delay_oscillator",
        "nonlocal_diffusion",
        "hidden_drive_field",
    }:
        payload["notes"] = list(payload.get("notes", [])) + [
            "constructed gap: term recovery is not a solved latent-field law"
        ]
    return payload


def run_suite(*, backend: str = "sparse_library", seed: int = 0) -> dict[str, Any]:
    rows = [run_benchmark(name, backend=backend, seed=int(seed)) for name in V01_GATE]
    passed = all(bool(r.get("passed")) for r in rows)
    return {
        "ok": True,
        "passed": passed,
        "version": "0.1",
        "backend": backend,
        "benchmarks": [
            {
                "name": r.get("benchmark"),
                "passed": bool(r.get("passed")),
                "status": (r.get("best") or {}).get("status"),
                "future_rmse": ((r.get("best") or {}).get("metrics") or {}).get("future_rmse"),
                "equations": (r.get("best") or {}).get("equations"),
            }
            for r in rows
        ],
        "schema": program_schema(),
        "physical_validation": False,
        "notes": [
            "v0.1 gate: ingest, ODE/PDE sparse discovery, held-out rank, explicit equations, artifacts.",
            "Synthetic Euler plants. Not human data. Not mechanistic identification of a brain.",
        ],
    }


def run_continuous(
    *,
    jobs: list[dict[str, Any]] | None = None,
    backend: str = "sparse_library",
    seed: int = 0,
    artifact_dir: str | None = None,
) -> dict[str, Any]:
    """Worker loop: fetch candidate, fit, simulate, score, write artifact."""
    jobs = jobs or [{"benchmark": name, "backend": backend} for name in V01_GATE]
    root = Path(artifact_dir or "artifacts/model_discovery")
    root.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    for i, job in enumerate(jobs):
        name = str(job.get("benchmark") or job.get("name") or "oscillator")
        be = str(job.get("backend") or backend)
        payload = run_benchmark(name, backend=be, seed=int(job.get("seed", seed)))
        digest = ((payload.get("artifact") or {}).get("digest") or f"job{i}")[:16]
        path = root / f"{name}-{be}-{digest}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        written.append(
            {
                "benchmark": name,
                "backend": be,
                "passed": bool(payload.get("passed")),
                "path": str(path),
                "digest": (payload.get("artifact") or {}).get("digest"),
            }
        )
    return {
        "ok": True,
        "continuous": True,
        "n_jobs": len(written),
        "jobs": written,
        "artifact_dir": str(root),
        "physical_validation": False,
        "notes": [
            "Idle-machine worker: one fit/simulate/score cycle per job.",
            "Not a distributed cluster. Artifacts are local JSON.",
        ],
    }
