"""Lie-group primitives for SO(3) / SE(3) geometric mechanics.

These are closed-form algebraic identities — not calibrated plant models.
Fidelity remains estimated when used inside Franklin flight/motion adapters.
"""

from __future__ import annotations

import math

import numpy as np

_EPS = 1e-12


def so3_hat(omega: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix so that so3_hat(ω) v = ω × v."""

    wx, wy, wz = (float(omega[0]), float(omega[1]), float(omega[2]))
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=float,
    )


def so3_vee(matrix: np.ndarray) -> np.ndarray:
    """Inverse of ``so3_hat``."""

    return np.array(
        [
            float(matrix[2, 1] - matrix[1, 2]) * 0.5,
            float(matrix[0, 2] - matrix[2, 0]) * 0.5,
            float(matrix[1, 0] - matrix[0, 1]) * 0.5,
        ],
        dtype=float,
    )


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """Rodrigues formula: exp: so(3) → SO(3)."""

    theta = float(np.linalg.norm(omega))
    if theta < _EPS:
        return np.eye(3) + so3_hat(omega)
    axis = omega / theta
    hat = so3_hat(axis)
    return (
        np.eye(3)
        + math.sin(theta) * hat
        + (1.0 - math.cos(theta)) * (hat @ hat)
    )


def log_so3(rotation: np.ndarray) -> np.ndarray:
    """Principal logarithm: SO(3) → so(3) as a 3-vector."""

    trace = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(trace)
    if angle < _EPS:
        return so3_vee(rotation - np.eye(3))
    if angle > math.pi - 1e-7:
        diagonal = np.clip((np.diag(rotation) + 1.0) * 0.5, 0.0, None)
        axis = np.sqrt(diagonal)
        largest = int(np.argmax(axis))
        for index in range(3):
            if index != largest and axis[index] > 1e-9:
                axis[index] = math.copysign(axis[index], rotation[largest, index])
        norm = float(np.linalg.norm(axis)) or 1.0
        return axis / norm * angle
    return so3_vee(rotation) * (angle / math.sin(angle))


def se3_hat(twist: np.ndarray) -> np.ndarray:
    """se(3) hat of a 6-vector twist [v; ω]."""

    v = twist[:3]
    w = twist[3:]
    matrix = np.zeros((4, 4), dtype=float)
    matrix[:3, :3] = so3_hat(w)
    matrix[:3, 3] = v
    return matrix


def se3_vee(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([matrix[:3, 3], so3_vee(matrix[:3, :3])])


def exp_se3(twist: np.ndarray) -> np.ndarray:
    """exp: se(3) → SE(3) for a 6-vector twist [v; ω]."""

    v = np.asarray(twist[:3], dtype=float)
    w = np.asarray(twist[3:], dtype=float)
    theta = float(np.linalg.norm(w))
    rotation = exp_so3(w)
    if theta < _EPS:
        translation = v
    else:
        hat = so3_hat(w / theta)
        translation = (
            np.eye(3) * theta
            + (1.0 - math.cos(theta)) * hat
            + (theta - math.sin(theta)) * (hat @ hat)
        ) @ (v / theta)
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def adjoint_se3(pose: np.ndarray) -> np.ndarray:
    """6×6 Adjoint of an SE(3) element."""

    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    adj = np.zeros((6, 6), dtype=float)
    adj[:3, :3] = rotation
    adj[3:, 3:] = rotation
    adj[:3, 3:] = so3_hat(translation) @ rotation
    return adj


def euler_xyz_from_rotation(rotation: np.ndarray) -> np.ndarray:
    """XYZ intrinsic Euler angles from an SO(3) matrix (for traces / UI)."""

    r = np.asarray(rotation, dtype=float)
    pitch = math.asin(float(np.clip(-r[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # Gimbal singularity: fold into roll, zero yaw.
        roll = math.atan2(float(-r[0, 1]), float(r[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=float)


def rotation_from_euler_xyz(euler_xyz_rad: np.ndarray) -> np.ndarray:
    """Match ``physical_agent.hardware.solids.rotation_matrix`` convention."""

    from physical_agent.hardware.solids import rotation_matrix

    return np.asarray(rotation_matrix(euler_xyz_rad), dtype=float)


__all__ = [
    "adjoint_se3",
    "euler_xyz_from_rotation",
    "exp_se3",
    "exp_so3",
    "log_so3",
    "rotation_from_euler_xyz",
    "se3_hat",
    "se3_vee",
    "so3_hat",
    "so3_vee",
]
