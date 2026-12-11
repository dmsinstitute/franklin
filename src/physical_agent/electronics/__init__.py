"""Electronics design: schematics, simulation, boards, and fabrication output.

Franklin's existing electrical layer answers system questions — is the rail
adequate, will the harness fit through the elbow, is the bus loaded correctly.
This package answers board questions: what is the circuit, does it work, can it
be built, and what does it cost.

The two are meant to meet rather than overlap. A schematic here exports to a FEL
design via :func:`schematic.to_fel_design`, so circuit results land in the same
evidence graph, under the same assurance ladder, as everything else.
"""

from __future__ import annotations

__all__ = ["schematic", "spice", "pcb", "gerber", "signal_integrity", "bom",
           "library"]
