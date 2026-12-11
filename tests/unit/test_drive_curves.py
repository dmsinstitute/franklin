"""Unit checks for declared torque-speed curves and friction fits."""

from __future__ import annotations

import pytest

from physical_agent.hardware.drive_curves import (
    TorqueSpeedPoint,
    declared_torque_speed_curve,
    fit_coulomb_viscous,
)


def test_declared_torque_speed_curve_two_point_interpolation() -> None:
    curve = declared_torque_speed_curve(
        "motor",
        speed_derating=0.5,
        working_motor_rad_s=10.0,
        holding_nm=2.0,
    )
    assert curve.fidelity == "declared"
    assert len(curve.points) == 2
    assert curve.available_at(0.0, 2.0) == pytest.approx(2.0)
    assert curve.available_at(10.0, 2.0) == pytest.approx(1.0)
    assert curve.available_at(5.0, 2.0) == pytest.approx(1.5)

    explicit = declared_torque_speed_curve(
        "motor",
        speed_derating=1.0,
        working_motor_rad_s=1.0,
        holding_nm=4.0,
        explicit=[
            TorqueSpeedPoint(speed_rad_s=0.0, available_nm=4.0),
            TorqueSpeedPoint(speed_rad_s=20.0, available_nm=1.0),
        ],
    )
    assert explicit.available_at(10.0, 4.0) == pytest.approx(2.5)


def test_fit_coulomb_viscous_recovers_fc_and_b() -> None:
    fc, b = 8.0, 15.0
    speeds = [0.0, 0.05, 0.10, 0.15, 0.20]
    efforts = [fc + b * v for v in speeds]
    fitted_fc, fitted_b = fit_coulomb_viscous(speeds, efforts)
    assert fitted_fc == pytest.approx(fc, rel=1e-9)
    assert fitted_b == pytest.approx(b, rel=1e-9)
