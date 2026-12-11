"""Pure Relational Dynamical Motif Learner (spec v0.1)."""

from physical_agent.relational_motifs.program import run
from physical_agent.relational_motifs.spec import SCHEMA_ID, VERSION, program_schema

__all__ = ["run", "program_schema", "SCHEMA_ID", "VERSION"]
