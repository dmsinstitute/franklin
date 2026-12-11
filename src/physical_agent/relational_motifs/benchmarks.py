"""Synthetic plants that try to falsify the RCD-motif hypothesis."""

from __future__ import annotations

from typing import Any

import numpy as np

from physical_agent.relational_motifs.learn import learn
from physical_agent.relational_motifs.spec import SCHEMA_ID, VERSION, program_schema


def _match(found: list[list[int]], truth: list[list[int]]) -> bool:
    return {frozenset(c) for c in found} == {frozenset(c) for c in truth}


def plant_latent(seed: int = 0, n_times: int = 96) -> tuple[np.ndarray, list[list[int]]]:
    rng = np.random.default_rng(int(seed) + 1)
    t = np.arange(int(n_times), dtype=float)
    blocks = []
    truth_groups = []
    cursor = 0
    for omega in (0.17, 0.41, 0.73):
        base = np.sin(omega * t)
        x1 = base + 0.03 * rng.standard_normal(n_times)
        x2 = 0.85 * base + 0.15 * np.sin(omega * t + 0.12) + 0.03 * rng.standard_normal(n_times)
        blocks.append(np.stack([x1, x2], axis=0))
        truth_groups.append([cursor, cursor + 1])
        cursor += 2
    x = np.concatenate(blocks, axis=0)
    perm = rng.permutation(x.shape[0])
    x = x[perm]
    inv = np.argsort(perm)
    truth = [[int(inv[i]) for i in group] for group in truth_groups]
    return x, truth


def plant_hierarchy(seed: int = 0, n_times: int = 120) -> tuple[np.ndarray, list[list[int]]]:
    rng = np.random.default_rng(int(seed) + 3)
    t = np.arange(int(n_times), dtype=float)
    slow = np.sin(0.08 * t)
    a = np.sin(0.33 * t) + 0.7 * slow
    b = np.sin(0.57 * t) + 0.7 * slow
    rows = []
    for phase in (0.0, 0.2, 0.4):
        rows.append(a + 0.04 * rng.standard_normal(n_times) + 0.15 * np.sin(0.33 * t + phase))
    for phase in (0.0, 0.2, 0.4):
        rows.append(b + 0.04 * rng.standard_normal(n_times) + 0.15 * np.sin(0.57 * t + phase))
    return np.stack(rows, axis=0), [[0, 1, 2], [3, 4, 5]]


def plant_transfer(seed: int = 0, n_times: int = 80) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed) + 5)
    t = np.arange(int(n_times), dtype=float)
    base = np.sin(0.29 * t)
    x1 = base + 0.03 * rng.standard_normal(n_times)
    x2 = 0.85 * base + 0.15 * np.sin(0.29 * t + 0.12) + 0.03 * rng.standard_normal(n_times)
    series = np.stack([x1, x2], axis=0)
    field = 0.05 * rng.standard_normal((8, n_times))
    field[3] = x1
    field[4] = x2
    irregular = series[:, ::2]
    return {"series": series, "field": field, "irregular": irregular}


def run_latent(*, seed: int = 0) -> dict[str, Any]:
    x, truth = plant_latent(seed=seed)
    payload = learn(x, seed=seed, n_bins=7)
    passed = _match(payload["partition"], truth)
    return {
        "benchmark": "latent",
        "passed": passed,
        "truth": truth,
        "partition": payload["partition"],
        "levels": payload["levels"],
        "ok": True,
        "physical_validation": False,
        "schema_id": SCHEMA_ID,
    }


def run_hierarchy(*, seed: int = 0) -> dict[str, Any]:
    x, truth = plant_hierarchy(seed=seed)
    payload = learn(x, seed=seed, n_bins=7, max_levels=4)
    level0 = payload["levels"][0]["clusters"] if payload["levels"] else []
    first = _match(level0, truth)
    later = any(len(c) >= 6 for c in payload["partition"]) or any(
        len(c) >= 6 for level in payload["levels"][1:] for c in level.get("clusters", [])
    )
    return {
        "benchmark": "hierarchy",
        "passed": bool(first and later),
        "first_level_ok": first,
        "objects_of_objects": later,
        "levels": payload["levels"],
        "ok": True,
        "physical_validation": False,
        "schema_id": SCHEMA_ID,
    }


def run_transfer(*, seed: int = 0) -> dict[str, Any]:
    plants = plant_transfer(seed=seed)
    series = learn(plants["series"], seed=seed, n_bins=7)
    field = learn(plants["field"], seed=seed, n_bins=7, connect_leading_axis=True)
    irregular = learn(plants["irregular"], seed=seed, n_bins=7)

    def pair_sizes(result: dict[str, Any]) -> tuple[int, ...]:
        return tuple(sorted(len(c) for c in result["motifs"]))

    sizes = {
        "series": pair_sizes(series),
        "field": pair_sizes(field),
        "irregular": pair_sizes(irregular),
    }
    passed = sizes["series"] == sizes["field"] == sizes["irregular"] and 2 in sizes["series"]
    return {
        "benchmark": "transfer",
        "passed": passed,
        "motif_sizes": sizes,
        "ok": True,
        "physical_validation": False,
        "schema_id": SCHEMA_ID,
    }


def run_benchmark(name: str, *, seed: int = 0) -> dict[str, Any]:
    key = str(name).lower().replace("_", "-")
    if key in {"latent", "latent-decomposition", "test1"}:
        return run_latent(seed=seed)
    if key in {"hierarchy", "objects-of-objects", "test2"}:
        return run_hierarchy(seed=seed)
    if key in {"transfer", "embedding", "test3"}:
        return run_transfer(seed=seed)
    if key in {"all", "suite"}:
        return run_suite(seed=seed)
    return {"ok": False, "error": f"unknown benchmark {name}", "physical_validation": False}


def run_suite(*, seed: int = 0) -> dict[str, Any]:
    jobs = [run_latent(seed=seed), run_hierarchy(seed=seed), run_transfer(seed=seed)]
    return {
        "ok": all(j.get("ok") for j in jobs),
        "passed": all(j.get("passed") for j in jobs),
        "benchmarks": jobs,
        "schema": program_schema(),
        "engine_version": VERSION,
        "physical_validation": False,
        "notes": [
            "Synthetic falsification suite, not physical validation.",
            "Provisional rewrite-trace license is not an axiom.",
        ],
    }
