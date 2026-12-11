"""Test-only multi-limb free-standing fab stress fixtures (Part 8).

Production code stays morphology-neutral. This package lives under ``tests/``
and builds large free-standing graphs through the public articulated IR —
trunk + N branch chains — without shipping an anthropometry table or product
template in ``src/``.

The phrase "humanoid-scale" here means DoF / mass / limb-count stress class,
not a walk claim and not a branded body.
"""

from .generator import (
    build_fab_scale_fixture,
    fab_scale_structure_spec,
    instrument_electrical,
    instrument_proximal_drives,
)
from .known_fails import (
    apply_missing_export,
    apply_open_electrical_residual,
    apply_undersized_continuous,
)
from .stress import FabScaleMetrics, run_fab_scale_stress

__all__ = [
    "FabScaleMetrics",
    "apply_missing_export",
    "apply_open_electrical_residual",
    "apply_undersized_continuous",
    "build_fab_scale_fixture",
    "fab_scale_structure_spec",
    "instrument_electrical",
    "instrument_proximal_drives",
    "run_fab_scale_stress",
]
