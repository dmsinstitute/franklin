"""Structure-preserving free rigid-body integration on SO(3) × ℝ³.

Uses a semi-implicit Lie–Euler step on body angular velocity and the SO(3)
exponential map for attitude. This avoids Euler-angle singularities while
remaining an *estimated* plant model (inertia, drag, and contact are not
validated here).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lie import euler_xyz_from_rotation, exp_so3, rotation_from_euler_xyz


@dataclass
class RigidBodyState:
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    rotation: np.ndarray  # body → world
    omega_body_rad_s: np.ndarray

    def euler_xyz_rad(self) -> np.ndarray:
        return euler_xyz_from_rotation(self.rotation)

    def kinetic_energy_j(self, mass_kg: float, inertia_body: np.ndarray) -> float:
        linear = 0.5 * mass_kg * float(np.dot(self.velocity_m_s, self.velocity_m_s))
        angular = 0.5 * float(self.omega_body_rad_s @ inertia_body @ self.omega_body_rad_s)
        return linear + angular

    def angular_momentum_body(self, inertia_body: np.ndarray) -> np.ndarray:
        return inertia_body @ self.omega_body_rad_s

    def angular_momentum_world(self, inertia_body: np.ndarray) -> np.ndarray:
        return self.rotation @ self.angular_momentum_body(inertia_body)


def step_free_rigid_body(
    state: RigidBodyState,
    *,
    mass_kg: float,
    inertia_body: np.ndarray,
    force_world_n: np.ndarray,
    torque_body_nm: np.ndarray,
    dt_s: float,
    gravity_m_s2: float = 9.80665,
) -> RigidBodyState:
    """One semi-implicit Lie–Euler step for a free rigid body.

    Translation uses world-frame Newton with optional gravity along −Z.
    Rotation uses body-frame Euler equations then ``R ← R exp([ω]̂ dt)``.
    """

    if dt_s <= 0:
        raise ValueError("dt_s must be positive")
    if mass_kg <= 0:
        raise ValueError("mass_kg must be positive")

    inertia = np.asarray(inertia_body, dtype=float)
    inverse_inertia = np.linalg.inv(inertia)
    force = np.asarray(force_world_n, dtype=float)
    torque = np.asarray(torque_body_nm, dtype=float)

    acceleration = force / mass_kg + np.array([0.0, 0.0, -gravity_m_s2])
    velocity = state.velocity_m_s + acceleration * dt_s
    position = state.position_m + velocity * dt_s

    omega = state.omega_body_rad_s
    omega_dot = inverse_inertia @ (torque - np.cross(omega, inertia @ omega))
    omega_next = omega + omega_dot * dt_s
    rotation = state.rotation @ exp_so3(omega_next * dt_s)

    # Re-orthonormalize cheaply (Gram–Schmidt) to contain numerical drift.
    x_axis = rotation[:, 0]
    x_axis = x_axis / (float(np.linalg.norm(x_axis)) or 1.0)
    y_axis = rotation[:, 1] - x_axis * float(np.dot(x_axis, rotation[:, 1]))
    y_axis = y_axis / (float(np.linalg.norm(y_axis)) or 1.0)
    z_axis = np.cross(x_axis, y_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])

    return RigidBodyState(
        position_m=position,
        velocity_m_s=velocity,
        rotation=rotation,
        omega_body_rad_s=omega_next,
    )


def state_from_euler(
    *,
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    euler_xyz_rad: np.ndarray,
    omega_body_rad_s: np.ndarray,
) -> RigidBodyState:
    return RigidBodyState(
        position_m=np.asarray(position_m, dtype=float),
        velocity_m_s=np.asarray(velocity_m_s, dtype=float),
        rotation=rotation_from_euler_xyz(euler_xyz_rad),
        omega_body_rad_s=np.asarray(omega_body_rad_s, dtype=float),
    )


__all__ = [
    "RigidBodyState",
    "state_from_euler",
    "step_free_rigid_body",
]
