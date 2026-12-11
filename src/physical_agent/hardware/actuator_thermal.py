"""Actuator temperature over a duty cycle, not torque at an instant.

Franklin sizes actuators by torque: gravity held, inverse-dynamics effort,
peak against a published limit. That is the right first question and it is not
the one that decides whether a walking machine works, because a humanoid's
actuators are thermally limited long before they are torque limited. A leg that
holds a pose indefinitely on paper stalls after ninety seconds when the winding
reaches its insulation limit, and nothing in a torque check sees it coming.

The gap is already visible elsewhere in this repository. The motor records used
for the aerial path carry a peak or 180-second current and **no continuous
rating at all**, and the sizing loop says so in a finding rather than inventing
one. This module is what turns that finding into a number: given a duty cycle
and a thermal model, continuous capability is derived rather than declared.

The model is two lumped nodes — winding and housing — which is the smallest
model that gets the *shape* right. One node cannot: a motor has a fast thermal
mass that heats in tens of seconds and a slow one that heats in tens of minutes,
and a single time constant either misses the short overload it survives or the
long soak it does not. Two nodes reproduce both, and their step response has a
closed form, which is what the tests hold this to.

What it does not model, stated rather than discovered later: forced convection
as a function of actual airflow, temperature-dependent winding resistance
beyond a linear coefficient, magnet demagnetisation, gearbox churn losses at
speed, radiation, and any transient below the electrical time constant. Losses
are copper plus a speed-proportional iron term; that is a preliminary model and
it is labelled ``estimated``.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Copper's resistance rises about 0.393% per kelvin. At a 100 K rise that is a
#: 39% increase in resistance and therefore in loss — the single largest
#: nonlinearity in a motor thermal model, and the reason a linear estimate of
#: continuous torque is optimistic rather than conservative.
COPPER_ALPHA_PER_K = 0.00393

Evidence = Literal["measured", "computed", "estimated", "missing"]


class ThermalModel(BaseModel):
    """Two-node lumped thermal model of one actuator."""

    model_config = ConfigDict(extra="forbid")

    #: Torque constant, N·m per amp of phase current.
    torque_constant_nm_a: float = Field(gt=0.0)
    #: Winding resistance at ambient, phase to phase.
    resistance_ohm: float = Field(gt=0.0)
    #: Winding to housing, and housing to ambient.
    winding_to_housing_k_w: float = Field(gt=0.0)
    housing_to_ambient_k_w: float = Field(gt=0.0)
    #: Heat capacity of each node.
    winding_capacity_j_k: float = Field(gt=0.0)
    housing_capacity_j_k: float = Field(gt=0.0)
    #: Insulation class limit for the winding.
    maximum_winding_c: float = Field(default=155.0, gt=0.0)
    #: Iron and windage loss per rad/s, a linear stand-in for speed-dependent
    #: loss. Zero unless somebody has a curve.
    iron_loss_w_per_rad_s: float = Field(default=0.0, ge=0.0)
    #: Gearbox efficiency, so reflected losses land in the same budget.
    gearbox_efficiency: float = Field(default=1.0, gt=0.0, le=1.0)

    def steady_state_rise_k(self, power_w: float) -> float:
        """Winding rise above ambient once everything has settled."""

        return power_w * (self.winding_to_housing_k_w + self.housing_to_ambient_k_w)

    def time_constants_s(self) -> tuple[float, float]:
        """The fast and slow constants, for reference and for step checks."""

        fast = self.winding_capacity_j_k * self.winding_to_housing_k_w
        slow = self.housing_capacity_j_k * self.housing_to_ambient_k_w
        return (fast, slow)


class DutySegment(BaseModel):
    """One leg of a duty cycle: a torque and speed held for a duration."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    torque_nm: float = 0.0
    speed_rad_s: float = 0.0
    duration_s: float = Field(gt=0.0)


def _losses_w(model: ThermalModel, segment: DutySegment, winding_c: float,
              ambient_c: float) -> float:
    """Copper plus iron loss at the winding's present temperature."""

    # Output torque is what the duty cycle states; the motor must produce it
    # through the gearbox, so its own torque is higher by the efficiency.
    shaft_torque = abs(segment.torque_nm) / model.gearbox_efficiency
    current = shaft_torque / model.torque_constant_nm_a
    hot_resistance = model.resistance_ohm * (
        1.0 + COPPER_ALPHA_PER_K * (winding_c - ambient_c)
    )
    copper = current * current * hot_resistance
    iron = model.iron_loss_w_per_rad_s * abs(segment.speed_rad_s)
    return copper + iron


@gated("actuator_thermal.simulate_duty_cycle")
def simulate_duty_cycle(
    model: ThermalModel,
    segments: list[DutySegment],
    *,
    ambient_c: float = 25.0,
    cycles: int = 1,
    time_step_s: float = 0.05,
) -> dict[str, Any]:
    """Integrate winding and housing temperature through the duty cycle.

    Repeating the cycle matters and is the point of ``cycles``: a gait segment
    that looks survivable once is a different question from the same segment
    run for an hour, because the housing has a time constant in the tens of
    minutes and has barely moved after one pass.
    """

    if not segments:
        raise ValueError("a duty cycle needs at least one segment")
    if cycles < 1:
        raise ValueError("cycles must be at least one")

    winding = ambient_c
    housing = ambient_c
    peak_winding = winding
    peak_at_s = 0.0
    elapsed = 0.0
    energy_j = 0.0
    runaway_at_s: float | None = None
    # Copper's resistance rising with temperature is positive feedback: hotter
    # winding, more loss, hotter winding. Below the continuous rating it settles;
    # far above it, it diverges — genuinely, not numerically. Left unbounded the
    # integration reports something like 1e31 degrees, which is arithmetically
    # honest and useless. Stopping at a ceiling and *naming* the runaway is the
    # answer somebody can act on, because the failure is real and has a time.
    ceiling_c = ambient_c + 4.0 * (model.maximum_winding_c - ambient_c)

    for _ in range(cycles):
        if runaway_at_s is not None:
            break
        for segment in segments:
            steps = max(1, int(math.ceil(segment.duration_s / time_step_s)))
            step = segment.duration_s / steps
            for _ in range(steps):
                power = _losses_w(model, segment, winding, ambient_c)
                # Winding sheds into the housing; the housing sheds to ambient.
                to_housing = (winding - housing) / model.winding_to_housing_k_w
                to_ambient = (housing - ambient_c) / model.housing_to_ambient_k_w
                winding += step * (power - to_housing) / model.winding_capacity_j_k
                housing += step * (to_housing - to_ambient) / model.housing_capacity_j_k
                elapsed += step
                energy_j += power * step
                if winding > peak_winding:
                    peak_winding = winding
                    peak_at_s = elapsed
                if winding > ceiling_c:
                    runaway_at_s = elapsed
                    winding = ceiling_c
                    peak_winding = ceiling_c
                    break
            if runaway_at_s is not None:
                break

    fast, slow = model.time_constants_s()
    total_time = sum(item.duration_s for item in segments) * cycles
    return {
        "schema": "franklin.actuator_thermal.v1",
        "evidence": "estimated",
        "ambient_c": ambient_c,
        "cycles": cycles,
        "duty_duration_s": round(total_time, 4),
        "final_winding_c": round(winding, 3),
        "final_housing_c": round(housing, 3),
        "peak_winding_c": round(peak_winding, 3),
        "peak_at_s": round(peak_at_s, 3),
        "limit_winding_c": model.maximum_winding_c,
        "within_limit": bool(
            peak_winding <= model.maximum_winding_c and runaway_at_s is None
        ),
        "margin_k": round(model.maximum_winding_c - peak_winding, 3),
        "thermal_runaway": runaway_at_s is not None,
        "runaway_at_s": None if runaway_at_s is None else round(runaway_at_s, 3),
        "runaway_note": (
            None if runaway_at_s is None else
            "loss rose faster than the heat path could remove it; the duty "
            "cycle is far above this actuator's continuous capability and the "
            "integration was stopped rather than allowed to diverge"
        ),
        "mean_loss_w": round(energy_j / max(total_time, 1e-9), 3),
        "fast_time_constant_s": round(fast, 3),
        "slow_time_constant_s": round(slow, 3),
        # A single pass over a cycle shorter than the housing constant has not
        # reached anything like steady state, and reporting the end temperature
        # without saying so is how a thermal check passes a design that cooks.
        "reached_steady_state": bool(total_time >= 4.0 * slow),
        "does_not_know": [
            "airflow; convection is a fixed resistance, not a function of speed",
            "magnet demagnetisation and its temperature threshold",
            "gearbox churn and its speed dependence",
            "any transient faster than the electrical time constant",
        ],
        "physical_validation": False,
    }


def continuous_torque_nm(
    model: ThermalModel,
    *,
    ambient_c: float = 25.0,
    speed_rad_s: float = 0.0,
    tolerance_nm: float = 1e-4,
) -> dict[str, Any]:
    """The torque this actuator can hold indefinitely without exceeding class.

    Derived, not declared. This is the number the aerial records did not have
    and the one a walking machine is actually sized by — and because hot copper
    dissipates more than cold copper, it is found by bisection rather than by
    rearranging the steady-state equation.
    """

    def rise_at(torque: float) -> float:
        # Steady state: winding sits where loss equals what the path removes.
        # Resistance depends on that temperature, so iterate to a fixed point.
        winding = ambient_c
        for _ in range(200):
            power = _losses_w(
                model,
                DutySegment(torque_nm=torque, speed_rad_s=speed_rad_s,
                            duration_s=1.0),
                winding, ambient_c,
            )
            updated = ambient_c + model.steady_state_rise_k(power)
            if abs(updated - winding) < 1e-9:
                return updated
            winding = updated
        return winding

    low, high = 0.0, 1.0
    # Grow the bracket until the upper bound genuinely overheats, so a very
    # capable actuator is not silently clipped to an arbitrary ceiling.
    for _ in range(60):
        if rise_at(high) > model.maximum_winding_c:
            break
        low, high = high, high * 2.0
    else:
        return {
            "evidence": "missing",
            "reason": "no torque in range exceeded the winding limit",
        }

    while high - low > tolerance_nm:
        middle = (low + high) / 2.0
        if rise_at(middle) > model.maximum_winding_c:
            high = middle
        else:
            low = middle

    return {
        "schema": "franklin.actuator_continuous_torque.v1",
        "evidence": "computed",
        "continuous_torque_nm": round(low, 4),
        "at_speed_rad_s": speed_rad_s,
        "ambient_c": ambient_c,
        "limit_winding_c": model.maximum_winding_c,
        "steady_winding_c": round(rise_at(low), 3),
        "note": (
            "thermal steady state with temperature-dependent copper loss; not "
            "a torque limit and not a manufacturer continuous rating"
        ),
        "physical_validation": False,
    }


class DutyCycleThermalTracker:
    """Dynamic step-by-step thermal integrator for closed-loop simulation."""

    def __init__(self, model: ThermalModel, ambient_c: float = 25.0, bus_voltage_v: float = 48.0):
        self.model = model
        self.ambient_c = ambient_c
        self.bus_voltage_v = bus_voltage_v
        self.winding_c = ambient_c
        self.housing_c = ambient_c
        self.elapsed_s = 0.0
        self.history: list[dict[str, float]] = []

    def step(self, torque_nm: float, speed_rad_s: float, dt_s: float) -> dict[str, Any]:
        segment = DutySegment(torque_nm=torque_nm, speed_rad_s=speed_rad_s, duration_s=dt_s)
        power = _losses_w(self.model, segment, self.winding_c, self.ambient_c)

        to_housing = (self.winding_c - self.housing_c) / self.model.winding_to_housing_k_w
        to_ambient = (self.housing_c - self.ambient_c) / self.model.housing_to_ambient_k_w

        self.winding_c += dt_s * (power - to_housing) / self.model.winding_capacity_j_k
        self.housing_c += dt_s * (to_housing - to_ambient) / self.model.housing_capacity_j_k
        self.elapsed_s += dt_s

        hot_resistance = self.model.resistance_ohm * (
            1.0 + COPPER_ALPHA_PER_K * (self.winding_c - self.ambient_c)
        )
        max_voltage_current = self.bus_voltage_v / max(hot_resistance, 1e-6)

        entry = {
            "elapsed_s": round(self.elapsed_s, 4),
            "winding_c": round(self.winding_c, 2),
            "housing_c": round(self.housing_c, 2),
            "power_w": round(power, 2),
            "max_voltage_current_a": round(max_voltage_current, 2),
        }
        self.history.append(entry)
        return entry

    def is_overheating(self) -> bool:
        return self.winding_c > self.model.maximum_winding_c
