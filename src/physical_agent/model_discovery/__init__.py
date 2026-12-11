"""Franklin Model Discovery Engine.

Data in → ranked executable equations out. Searches model structure
(sparse library, evolutionary term masks, beam, BIC ensemble).
``physical_validation`` stays false on synthetic recovery.
"""

from __future__ import annotations

from physical_agent.model_discovery.program import (
    run_benchmark,
    run_continuous,
    run_dataset,
    run_suite,
)
from physical_agent.model_discovery.search import discover
from physical_agent.model_discovery.spec import SCHEMA_ID, VERSION, program_schema

__all__ = [
    "SCHEMA_ID",
    "VERSION",
    "discover",
    "program_schema",
    "run_benchmark",
    "run_continuous",
    "run_dataset",
    "run_suite",
]
