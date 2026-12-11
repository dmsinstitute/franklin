"""Neural-field research environment: continuous cognition + FEL + learning.

Live UI: ``/neural-field``. Public on the demo profile (physide.org) and when
``FRANKLIN_NEURAL_FIELD_PUBLIC=1``. Workstation with Google stays
operator-gated unless that flag is set.

DMS PDE learning benchmark: ``/api/neural-field/dms-pde`` (Tests 0–6 +
composition milestone). Fixed spatial readout; no trained controller.
3-D and Navier–Stokes stay missing.

This is not the discrete heteroclinic prototype in ``neural_field.py`` and
not Franklin Neuro's cortical-sheet compiler. It is a research harness whose
primary state is a field u(x,t). ``physical_validation`` stays false.
"""

from .access import (
    DEFAULT_OPERATOR_EMAIL,
    evaluate_neural_field_access,
    neural_field_is_public,
    operator_refused_payload,
)
from .environment import (
    SCHEMA_ID,
    NeuralFieldSession,
    env_schema,
    handle_get,
    handle_post,
    run_benchmark,
)
from .page import neural_field_page, operator_refused_page
from .types import FieldEnvError

__all__ = [
    "DEFAULT_OPERATOR_EMAIL",
    "FieldEnvError",
    "NeuralFieldSession",
    "SCHEMA_ID",
    "env_schema",
    "evaluate_neural_field_access",
    "handle_get",
    "handle_post",
    "neural_field_is_public",
    "neural_field_page",
    "operator_refused_page",
    "operator_refused_payload",
    "run_benchmark",
]
