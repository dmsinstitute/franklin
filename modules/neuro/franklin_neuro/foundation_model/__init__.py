"""Multiscale Brain Foundation Model (MBFM).

Scale hierarchy, coefficient map G, experiments 0–6. Trainable
operators (lstsq / SINDy / SGD) on a synthetic cube.
``physical_validation`` stays false.
"""

from __future__ import annotations

from franklin_neuro.foundation_model.experiment0 import run_experiment0
from franklin_neuro.foundation_model.program import run_experiment, run_program
from franklin_neuro.foundation_model.spec import (
    ABBREV,
    SCHEMA_ID,
    SCALE_LEVELS,
    WORKING_NAME,
    program_schema,
)

__all__ = [
    "ABBREV",
    "SCHEMA_ID",
    "SCALE_LEVELS",
    "WORKING_NAME",
    "program_schema",
    "run_experiment",
    "run_experiment0",
    "run_program",
]
