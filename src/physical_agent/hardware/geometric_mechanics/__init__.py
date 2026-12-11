"""Geometric mechanics: Lie groups, free rigid bodies, Lagrangian ID.

Extends the existing screw/M(q)/τ_g oracles in ``hardware.mechanics`` with
structure-preserving free-body integration and Christoffel inverse dynamics.
Everything here is an estimated analytic adapter — MuJoCo remains the contact
oracle.
"""

from .dynamics import coriolis_matrix, inverse_dynamics
from .lie import (
    adjoint_se3,
    euler_xyz_from_rotation,
    exp_se3,
    exp_so3,
    log_so3,
    rotation_from_euler_xyz,
    se3_hat,
    se3_vee,
    so3_hat,
    so3_vee,
)
from .rigid_body import RigidBodyState, state_from_euler, step_free_rigid_body

__all__ = [
    "RigidBodyState",
    "adjoint_se3",
    "coriolis_matrix",
    "euler_xyz_from_rotation",
    "exp_se3",
    "exp_so3",
    "inverse_dynamics",
    "log_so3",
    "rotation_from_euler_xyz",
    "se3_hat",
    "se3_vee",
    "so3_hat",
    "so3_vee",
    "state_from_euler",
    "step_free_rigid_body",
]
