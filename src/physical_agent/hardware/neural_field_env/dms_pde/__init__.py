"""DMS PDE neural-field learning benchmark.

Closed loop: toy causal environment → spatial input I(x,t) → PDE
(u, m, e) → fixed spatial readout → interventions. No trained neural
network interprets the field or selects actions.

3-D domains, Navier–Stokes, and equation-structure search stay missing.
Energy is estimated. ``physical_validation`` is always false. A positive
ΔI is a measured software result on a synthetic graph, not intelligence
and not a physical experiment.

Live Studio: ``/neural-field`` → DMS PDE ladder. API:
``/api/neural-field/dms-pde``.
"""

from .agent.interface import ClosedLoop
from .environment.generator import (
    chain_world,
    correlation_confound_world,
    random_dag_world,
    switch_door_world,
)
from .experiments.ladder import (
    FIRST_SUCCESS_CRITERIA,
    run_ladder,
    run_milestone,
    run_test,
)
from .metrics.intelligence import intelligence_gain, task_intelligence
from .pde.equations import FAMILY_NAMES, missing_families
from .record import ExperimentRecord

__all__ = [
    "ClosedLoop",
    "ExperimentRecord",
    "FAMILY_NAMES",
    "FIRST_SUCCESS_CRITERIA",
    "chain_world",
    "correlation_confound_world",
    "intelligence_gain",
    "missing_families",
    "random_dag_world",
    "run_ladder",
    "run_milestone",
    "run_test",
    "switch_door_world",
    "task_intelligence",
]
