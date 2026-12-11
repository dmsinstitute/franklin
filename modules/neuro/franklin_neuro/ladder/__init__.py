"""Whole-brain field prediction ladder.

Every stage can produce a useful hashed result. There is no jump to a
complete brain model. Core must not import this package.
"""

from franklin_neuro.ladder.program import (
    PAPER_QUESTION,
    PROGRAM_ARC,
    program_schema,
    refuse_complete_brain,
    run_stage,
    run_through,
)

__all__ = [
    "PAPER_QUESTION",
    "PROGRAM_ARC",
    "program_schema",
    "refuse_complete_brain",
    "run_stage",
    "run_through",
]
