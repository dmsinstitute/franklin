"""Lagrangian inverse dynamics on the configuration manifold.

Builds Coriolis/centrifugal terms from the Christoffel symbols of the
generalised inertia ``M(q)`` already computed by ``hardware.mechanics``.
Contact, friction, and actuator dynamics are intentionally absent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from physical_agent.hardware.mechanics import Chain, gravity_torque, mass_matrix, payload_torque


def _q_vector(chain: Chain, q: dict[str, float] | None) -> np.ndarray:
    pose = dict(q or {})
    return np.array([float(pose.get(name, 0.0)) for name in chain.joint_names], dtype=float)


def _q_dict(chain: Chain, values: np.ndarray) -> dict[str, float]:
    return {
        name: float(values[index])
        for index, name in enumerate(chain.joint_names)
    }


def coriolis_matrix(
    chain: Chain,
    q: dict[str, float] | None,
    qd: dict[str, float] | np.ndarray,
    *,
    eps: float = 1e-5,
) -> np.ndarray:
    """Christoffel form C(q, q̇) such that C q̇ are Coriolis/centrifugal torques.

    Γ_ijk = ½ (∂M_ij/∂q_k + ∂M_ik/∂q_j − ∂M_jk/∂q_i)
    C_ij = Σ_k Γ_ijk q̇_k
    """

    if chain.dof == 0:
        return np.zeros((0, 0))
    q_vec = _q_vector(chain, q)
    if isinstance(qd, dict):
        qd_vec = np.array([float(qd.get(name, 0.0)) for name in chain.joint_names])
    else:
        qd_vec = np.asarray(qd, dtype=float).reshape(chain.dof)

    n = chain.dof
    dM = np.zeros((n, n, n), dtype=float)
    for k in range(n):
        step = np.zeros(n)
        step[k] = eps
        m_plus = mass_matrix(chain, _q_dict(chain, q_vec + step))
        m_minus = mass_matrix(chain, _q_dict(chain, q_vec - step))
        dM[:, :, k] = (m_plus - m_minus) / (2.0 * eps)

    coriolis = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            total = 0.0
            for k in range(n):
                gamma = 0.5 * (dM[i, j, k] + dM[i, k, j] - dM[j, k, i])
                total += gamma * qd_vec[k]
            coriolis[i, j] = total
    return coriolis


def inverse_dynamics(
    chain: Chain,
    q: dict[str, float] | None,
    qd: dict[str, float] | np.ndarray,
    qdd: dict[str, float] | np.ndarray,
    *,
    force_n: tuple[float, float, float] | None = None,
    moment_nm: tuple[float, float, float] | None = None,
    payload_on: str | None = None,
) -> dict[str, Any]:
    """τ = M(q) q̈ + C(q, q̇) q̇ + g(q) [+ Jᵀ W].

    Returns joint torques as both a vector (joint order) and a named map.
    Fidelity: estimated analytic oracle — no contact, no friction.
    """

    if isinstance(qd, dict):
        qd_vec = np.array([float(qd.get(name, 0.0)) for name in chain.joint_names])
    else:
        qd_vec = np.asarray(qd, dtype=float).reshape(chain.dof)
    if isinstance(qdd, dict):
        qdd_vec = np.array([float(qdd.get(name, 0.0)) for name in chain.joint_names])
    else:
        qdd_vec = np.asarray(qdd, dtype=float).reshape(chain.dof)

    mass = mass_matrix(chain, q)
    coriolis = coriolis_matrix(chain, q, qd_vec)
    gravity = gravity_torque(chain, q)
    g_vec = np.array([float(gravity[name]) for name in chain.joint_names], dtype=float)

    tau = mass @ qdd_vec + coriolis @ qd_vec + g_vec
    payload: dict[str, float] | None = None
    if payload_on is not None and (force_n is not None or moment_nm is not None):
        payload = payload_torque(
            chain,
            payload_on,
            force_n=force_n or (0.0, 0.0, 0.0),
            moment_nm=moment_nm or (0.0, 0.0, 0.0),
            q=q,
        )
        tau = tau + np.array([float(payload[name]) for name in chain.joint_names])

    named = {
        name: float(tau[index]) for index, name in enumerate(chain.joint_names)
    }
    return {
        "adapter": "franklin.geometric_mechanics.inverse_dynamics.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "joint_names": list(chain.joint_names),
        "torques_nm": named,
        "torque_vector_nm": [float(v) for v in tau],
        "mass_matrix": mass.tolist(),
        "coriolis_matrix": coriolis.tolist(),
        "gravity_torques_nm": gravity,
        "payload_torques_nm": payload,
        "formulae": {
            "tau": "M(q) qdd + C(q, qd) qd + g(q) + J^T W",
            "christoffel": "Gamma_ijk = 0.5 (dM_ij/dq_k + dM_ik/dq_j - dM_jk/dq_i)",
        },
        "not_included": [
            "contact and friction",
            "actuator dynamics / gear efficiency",
            "flexible modes",
        ],
    }


__all__ = ["coriolis_matrix", "inverse_dynamics"]
