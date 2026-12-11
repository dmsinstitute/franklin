"""Geometric mechanics adapters: Lie identities, SO(3) integration, ID."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware.geometric_mechanics import (
    RigidBodyState,
    adjoint_se3,
    coriolis_matrix,
    euler_xyz_from_rotation,
    exp_se3,
    exp_so3,
    inverse_dynamics,
    log_so3,
    rotation_from_euler_xyz,
    so3_hat,
    so3_vee,
    step_free_rigid_body,
)
from physical_agent.hardware.mechanics import build_chain, gravity_torque
from physical_agent.hardware.samples import build_sample


def test_so3_hat_vee_roundtrip() -> None:
    omega = np.array([0.3, -0.7, 1.1])
    assert so3_vee(so3_hat(omega)) == pytest.approx(omega)


def test_exp_so3_is_rotation_and_log_roundtrip() -> None:
    omega = np.array([0.4, -0.2, 0.9])
    rotation = exp_so3(omega)
    assert float(np.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-9)
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-9)
    recovered = log_so3(rotation)
    assert recovered == pytest.approx(omega, abs=1e-9)


def test_euler_xyz_matches_solids_convention() -> None:
    euler = np.array([0.2, -0.35, 0.7])
    rotation = rotation_from_euler_xyz(euler)
    assert euler_xyz_from_rotation(rotation) == pytest.approx(euler, abs=1e-9)


def test_exp_se3_and_adjoint_are_well_formed() -> None:
    twist = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.4])
    pose = exp_se3(twist)
    assert pose.shape == (4, 4)
    assert float(pose[3, 3]) == pytest.approx(1.0)
    adj = adjoint_se3(pose)
    assert adj.shape == (6, 6)
    assert float(np.linalg.det(adj[:3, :3])) == pytest.approx(1.0, abs=1e-9)


def test_torque_free_rigid_body_preserves_energy_and_world_momentum() -> None:
    inertia = np.diag([0.8, 1.2, 1.5])
    state = RigidBodyState(
        position_m=np.zeros(3),
        velocity_m_s=np.zeros(3),
        rotation=np.eye(3),
        omega_body_rad_s=np.array([2.0, 0.3, -0.5]),
    )
    e0 = state.kinetic_energy_j(1.0, inertia)
    h0 = state.angular_momentum_world(inertia)
    dt = 1e-3
    for _ in range(2_000):
        state = step_free_rigid_body(
            state,
            mass_kg=1.0,
            inertia_body=inertia,
            force_world_n=np.zeros(3),
            torque_body_nm=np.zeros(3),
            dt_s=dt,
            gravity_m_s2=0.0,
        )
    e1 = state.kinetic_energy_j(1.0, inertia)
    h1 = state.angular_momentum_world(inertia)
    assert e1 == pytest.approx(e0, rel=2e-3, abs=2e-3)
    assert h1 == pytest.approx(h0, rel=2e-3, abs=2e-3)
    assert float(np.linalg.det(state.rotation)) == pytest.approx(1.0, abs=1e-8)


def test_known_failure_euler_rate_map_blows_up_near_gimbal_lock_so3_does_not() -> None:
    """XYZ Euler kinematics singular near ±90° pitch; SO(3) step stays orthonormal."""

    pitch = math.radians(89.5)
    omega = np.array([0.0, 0.0, 2.0])
    cos_pitch = math.cos(pitch)
    assert abs(cos_pitch) < 0.02
    # Body yaw rate maps to enormous Euler yaw/roll rates near the singularity.
    euler_yaw_rate = omega[2] / cos_pitch
    assert abs(euler_yaw_rate) > 50.0

    state = RigidBodyState(
        position_m=np.zeros(3),
        velocity_m_s=np.zeros(3),
        rotation=rotation_from_euler_xyz(np.array([0.0, pitch, 0.0])),
        omega_body_rad_s=omega,
    )
    next_state = step_free_rigid_body(
        state,
        mass_kg=1.0,
        inertia_body=np.diag([0.2, 0.2, 0.3]),
        force_world_n=np.zeros(3),
        torque_body_nm=np.zeros(3),
        dt_s=0.01,
        gravity_m_s2=0.0,
    )
    assert float(np.linalg.det(next_state.rotation)) == pytest.approx(1.0, abs=1e-8)
    assert next_state.rotation @ next_state.rotation.T == pytest.approx(np.eye(3), abs=1e-8)
    assert np.all(np.isfinite(next_state.omega_body_rad_s))


def test_inverse_dynamics_at_rest_matches_gravity_torque() -> None:
    chain = build_chain(build_sample("robot-arm"), samples=2_000)
    q = {name: 0.15 for name in chain.joint_names}
    zeros = {name: 0.0 for name in chain.joint_names}
    gravity = gravity_torque(chain, q)
    report = inverse_dynamics(chain, q, zeros, zeros)
    assert report["fidelity"] == "estimated"
    assert report["physical_validation"] is False
    for name in chain.joint_names:
        assert report["torques_nm"][name] == pytest.approx(gravity[name], abs=1e-8)


def test_coriolis_skew_symmetry_passivity() -> None:
    """q̇ᵀ (Ṁ − 2C) q̇ ≈ 0 for the Christoffel form of C."""

    chain = build_chain(build_sample("robot-arm"), samples=1_500)
    if chain.dof < 2:
        pytest.skip("need at least two joints for Coriolis check")
    q = {name: 0.2 * (index + 1) for index, name in enumerate(chain.joint_names)}
    qd = np.array([0.4, -0.3] + [0.1] * (chain.dof - 2), dtype=float)[: chain.dof]
    coriolis = coriolis_matrix(chain, q, qd, eps=1e-4)
    from physical_agent.hardware.mechanics import mass_matrix

    eps = 1e-4
    m_dot = np.zeros((chain.dof, chain.dof))
    for k, name in enumerate(chain.joint_names):
        step = dict(q)
        step[name] = q[name] + eps
        m_plus = mass_matrix(chain, step)
        step[name] = q[name] - eps
        m_minus = mass_matrix(chain, step)
        m_dot += qd[k] * (m_plus - m_minus) / (2.0 * eps)
    residual = float(qd @ (m_dot - 2.0 * coriolis) @ qd)
    assert residual == pytest.approx(0.0, abs=5e-3)
