"""Thermal capability must be derived, and must match a step response.

Torque sizing says a leg holds a pose. Thermal sizing says for how long, and
for a walking machine that is the binding constraint. The model is held to a
closed form because a lumped RC network has one, and a thermal model that is
merely plausible is how a design passes and then stalls after ninety seconds.
"""

from __future__ import annotations

import math

import pytest

from physical_agent.hardware.actuator_thermal import (
    DutySegment,
    ThermalModel,
    continuous_torque_nm,
    simulate_duty_cycle,
)


def _motor() -> ThermalModel:
    return ThermalModel(
        torque_constant_nm_a=0.10, resistance_ohm=0.5,
        winding_to_housing_k_w=0.8, housing_to_ambient_k_w=1.5,
        winding_capacity_j_k=40.0, housing_capacity_j_k=800.0,
        maximum_winding_c=155.0,
    )


def test_time_constants_are_the_product_of_capacity_and_resistance() -> None:
    fast, slow = _motor().time_constants_s()
    assert fast == pytest.approx(40.0 * 0.8)
    assert slow == pytest.approx(800.0 * 1.5)
    # Two nodes exist precisely because these differ by more than an order of
    # magnitude; one constant could not represent both.
    assert slow > 10.0 * fast


def test_the_winding_follows_an_exponential_step() -> None:
    """After one fast time constant a first-order node reaches 63% of its rise."""

    model = _motor()
    fast, _ = model.time_constants_s()
    power_w = 20.0
    torque = math.sqrt(power_w / model.resistance_ohm) * model.torque_constant_nm_a
    result = simulate_duty_cycle(
        model, [DutySegment(torque_nm=torque, duration_s=fast)],
        ambient_c=25.0, time_step_s=0.005,
    )
    expected_rise = power_w * model.winding_to_housing_k_w * (1 - math.exp(-1.0))
    # Slightly above the pinned-housing form because the housing also warms.
    assert result["final_winding_c"] - 25.0 == pytest.approx(
        expected_rise, rel=0.12
    )


def test_continuous_torque_lands_on_the_insulation_limit() -> None:
    model = _motor()
    result = continuous_torque_nm(model, ambient_c=25.0)
    assert result["evidence"] == "computed"
    assert result["steady_winding_c"] == pytest.approx(
        model.maximum_winding_c, abs=0.5
    )


def test_hot_copper_makes_continuous_torque_lower_than_a_cold_estimate() -> None:
    """Resistance rises ~0.4%/K, so a cold-resistance estimate is optimistic.

    This is the largest nonlinearity in the model and the reason continuous
    torque is bisected rather than solved directly.
    """

    model = _motor()
    derived = continuous_torque_nm(model)["continuous_torque_nm"]
    allowed_rise = model.maximum_winding_c - 25.0
    cold_power = allowed_rise / (
        model.winding_to_housing_k_w + model.housing_to_ambient_k_w
    )
    cold_torque = (
        math.sqrt(cold_power / model.resistance_ohm) * model.torque_constant_nm_a
    )
    assert derived < cold_torque


def test_a_duty_cycle_run_longer_gets_hotter() -> None:
    """One pass over a gait is not steady state; the housing has barely moved."""

    model = _motor()
    gait = [
        DutySegment(name="stance", torque_nm=8.0, speed_rad_s=0.5, duration_s=0.6),
        DutySegment(name="swing", torque_nm=2.0, speed_rad_s=4.0, duration_s=0.4),
    ]
    brief = simulate_duty_cycle(model, gait, cycles=1, time_step_s=0.01)
    sustained = simulate_duty_cycle(model, gait, cycles=400, time_step_s=0.01)
    assert sustained["peak_winding_c"] > brief["peak_winding_c"]
    assert brief["reached_steady_state"] is False


def test_gearbox_losses_land_in_the_same_budget() -> None:
    """Torque below the continuous rating, or both cases just run away.

    At a torque well above continuous both models diverge and clamp to the same
    ceiling, which compares equal and says nothing. The comparison is only
    meaningful where both settle.
    """

    efficient = _motor()
    lossy = _motor().model_copy(update={"gearbox_efficiency": 0.7})
    segment = [DutySegment(torque_nm=0.5, duration_s=120.0)]
    hot = simulate_duty_cycle(lossy, segment, time_step_s=0.05)
    cool = simulate_duty_cycle(efficient, segment, time_step_s=0.05)
    assert not hot["thermal_runaway"] and not cool["thermal_runaway"]
    assert hot["peak_winding_c"] > cool["peak_winding_c"]


def test_thermal_runaway_is_named_rather_than_reported_as_a_number() -> None:
    """Copper's temperature coefficient is positive feedback.

    Far above the continuous rating the winding diverges — genuinely, not
    numerically — and an unbounded integration reports something like 1e31
    degrees. That is arithmetically honest and useless. The failure is real, it
    has a time, and it should be said.
    """

    model = _motor()
    continuous = continuous_torque_nm(model)["continuous_torque_nm"]
    result = simulate_duty_cycle(
        model, [DutySegment(torque_nm=continuous * 10.0, duration_s=600.0)],
        time_step_s=0.01,
    )
    assert result["thermal_runaway"] is True
    assert result["within_limit"] is False
    assert result["runaway_at_s"] is not None and result["runaway_at_s"] > 0.0
    assert result["peak_winding_c"] < 1e4, "the integration must be bounded"


def test_the_report_states_what_it_cannot_see() -> None:
    result = simulate_duty_cycle(
        _motor(), [DutySegment(torque_nm=1.0, duration_s=1.0)]
    )
    assert result["evidence"] == "estimated"
    assert result["physical_validation"] is False
    assert any("airflow" in item for item in result["does_not_know"])
