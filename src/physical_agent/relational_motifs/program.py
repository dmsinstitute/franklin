"""Run the motif learner on a table or the synthetic falsification suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from physical_agent.core.primitives import content_hash
from physical_agent.relational_motifs.benchmarks import run_benchmark, run_suite
from physical_agent.relational_motifs.data import load_numeric
from physical_agent.relational_motifs.learn import learn
from physical_agent.relational_motifs.spec import SCHEMA_ID, VERSION, program_schema


def run(
    benchmark: str = "all",
    *,
    csv: str | Path | None = None,
    seed: int = 0,
    bins: int = 7,
) -> dict[str, Any]:
    if csv is not None:
        values = load_numeric(csv)
        payload = learn(values, seed=int(seed), n_bins=int(bins))
        payload["schema_id"] = SCHEMA_ID
        payload["engine_version"] = VERSION
        payload["schema"] = program_schema()
        payload["artifact"] = {
            "schema_id": SCHEMA_ID,
            "digest": content_hash({"partition": payload.get("partition"), "levels": payload.get("n_levels")}),
            "physical_validation": False,
        }
        return payload
    key = str(benchmark).lower()
    if key in {"all", "suite"}:
        payload = run_suite(seed=int(seed))
    else:
        payload = run_benchmark(str(benchmark), seed=int(seed))
    payload["schema"] = program_schema()
    payload["engine_version"] = VERSION
    payload["artifact"] = {
        "schema_id": SCHEMA_ID,
        "digest": content_hash({"benchmark": key, "passed": payload.get("passed")}),
        "physical_validation": False,
    }
    return payload
