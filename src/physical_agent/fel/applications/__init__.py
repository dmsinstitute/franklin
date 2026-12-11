"""Application libraries: whole-system models built from ``FEL.*`` parts.

A domain library holds relations. An application library holds a *system* —
components wired together, requirements stated, assumptions declared — for a
problem specific enough that the composition itself is the reusable artefact.

The distinction matters because the hard part of a real design is rarely a
single relation. It is which relations apply together, which assumptions they
share, and which requirement each one is answering. That structure is what an
application library carries.
"""

from __future__ import annotations

__all__ = ["acoustoelectric", "motor_drive"]
