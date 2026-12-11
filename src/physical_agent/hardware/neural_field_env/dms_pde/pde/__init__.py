"""PDE state, boundaries, equation families, and the Euler stepper."""

from .boundaries import Boundary, laplacian, laplacian_of
from .discretization import CartesianLattice, lattice_help, parse_lattice
from .domain import SpatialDomain, domain_help, parse_domain
from .equations import (
    FAMILY_NAMES,
    FastSlowHebbian,
    NonlinearWave,
    ReactionDiffusion,
    make_family,
    missing_families,
    rhs,
)
from .fields import FieldState, zeros_1d, zeros_2d, zeros_3d
from .symbolic import SymbolicFamily, compile_symbolic_pde, language_help
from .solver import estimated_step_joules, init_state, integrate, step_euler

__all__ = [
    "Boundary",
    "CartesianLattice",
    "FAMILY_NAMES",
    "FastSlowHebbian",
    "FieldState",
    "NonlinearWave",
    "ReactionDiffusion",
    "SpatialDomain",
    "SymbolicFamily",
    "compile_symbolic_pde",
    "domain_help",
    "language_help",
    "lattice_help",
    "estimated_step_joules",
    "init_state",
    "integrate",
    "laplacian",
    "laplacian_of",
    "make_family",
    "missing_families",
    "parse_domain",
    "parse_lattice",
    "rhs",
    "step_euler",
    "zeros_1d",
    "zeros_2d",
    "zeros_3d",
]
