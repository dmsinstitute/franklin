"""Named evaluations for the search and variation tools.

:mod:`optimise` and :mod:`variation` both take a callable: give them values,
they hand back measurements. Over MCP a callable cannot be passed, so the tools
take a name instead and this maps the name to the physics.

Keeping them here rather than inlining them in the server matters for one
reason. An evaluation is the model, and everything the search or the variation
study concludes is a statement about *it* — so an evaluation has to be
inspectable, named, and reusable between the two tools. A search whose model is
buried in a tool handler is a search nobody can audit.
"""

from __future__ import annotations

import math
from typing import Any, Callable


def _actuator(_session: Any) -> Callable[[dict[str, float]], dict[str, float]]:
    """Magnetics to winding temperature, through the whole coupled chain.

    Variables: ``magnet_m``, ``gap_m``, ``tooth_m``, ``stack_m``, ``current_a``,
    and optionally ``rotor_inner_m``, ``resistance_ohm``, ``thermal_r_k_w``,
    ``airspeed_m_s``.

    Measurements: ``torque_nm``, ``winding_c``, ``outer_radius_m``,
    ``magnet_cm3``, ``kt_nm_a``.
    """

    from .multiphysics import actuator_chain

    def evaluate(values: dict[str, float]) -> dict[str, float]:
        rotor_inner = values.get("rotor_inner_m", 0.013)
        report = actuator_chain(
            rotor_inner_m=rotor_inner,
            magnet_thickness_m=values["magnet_m"],
            air_gap_m=values["gap_m"],
            stator_tooth_depth_m=values["tooth_m"],
            stack_length_m=values["stack_m"],
            current_a=values["current_a"],
            resistance_ohm=values.get("resistance_ohm", 0.085),
            thermal_resistance_k_w=values.get("thermal_r_k_w", 3.2),
            airspeed_m_s=values.get("airspeed_m_s", 0.0),
            outer_diameter_m=values.get("outer_diameter_m", 0.028),
            ambient_c=values.get("ambient_c", 25.0),
            maximum_winding_c=values.get("maximum_winding_c", 200.0),
        )
        constant = report["torque_constant_hot_nm_a"]
        if constant is None:
            # No steady thermal state exists at this current. That is not a
            # bad candidate, it is not a candidate: raising makes the search
            # record it as unbuildable rather than scoring it.
            raise ValueError(
                "thermal runaway: no steady winding temperature exists here"
            )
        outer = rotor_inner + values["magnet_m"] + values["gap_m"] + values["tooth_m"]
        magnet_volume = (
            (rotor_inner + values["magnet_m"] / 2.0)
            * 2.0
            * math.pi
            * values["magnet_m"]
            * values["stack_m"]
        )
        return {
            "torque_nm": constant * values["current_a"],
            "kt_nm_a": constant,
            "winding_c": report["winding_temperature_c"],
            "outer_radius_m": outer,
            "magnet_cm3": magnet_volume * 1e6,
        }

    return evaluate


def _drive_train(_session: Any) -> Callable[[dict[str, float]], dict[str, float]]:
    """A geared drive: torque out, clearance at the bore, stack height.

    Cheap, so it suits a variation study with thousands of samples where the
    coupled chain would take an hour. Inputs are the ones that actually vary on
    a real line: the torque constant, the gearbox efficiency, the fit at the
    output shaft and the two lengths that stack.
    """

    def evaluate(values: dict[str, float]) -> dict[str, float]:
        torque = (
            values.get("kt_nm_a", 0.0235)
            * values.get("current_a", 18.0)
            * values.get("gear_efficiency", 0.88)
            * values.get("gear_ratio", 9.0)
        )
        return {
            "torque_nm": torque,
            "clearance_m": values.get("bore_m", 0.008015)
            - values.get("shaft_m", 0.00799),
            "stack_height_m": values.get("motor_length_m", 0.030)
            + values.get("gearbox_length_m", 0.026),
            "mass_kg": values.get("motor_mass_kg", 0.085)
            + values.get("gearbox_mass_kg", 0.110),
        }

    return evaluate


def _thermal_in_flow(_session: Any) -> Callable[[dict[str, float]], dict[str, float]]:
    """Dissipation and airspeed to a peak temperature, through the coupling.

    Variables: ``power_w``, ``airspeed_m_s``, ``characteristic_m``,
    ``area_m2``, ``ambient_c``. Measurements: ``film_w_m2k``, ``peak_c``,
    ``rise_k``.
    """

    from .multiphysics import convection_from_flow

    def evaluate(values: dict[str, float]) -> dict[str, float]:
        convection = convection_from_flow(
            characteristic_m=values.get("characteristic_m", 0.040),
            velocity_m_s=values.get("airspeed_m_s", 5.0),
        )
        area = values.get("area_m2", 0.0012)
        ambient = values.get("ambient_c", 25.0)
        rise = values.get("power_w", 6.0) / max(
            convection["film_w_m2k"] * area, 1e-9
        )
        return {
            "film_w_m2k": convection["film_w_m2k"],
            "rise_k": rise,
            "peak_c": ambient + rise,
        }

    return evaluate


EVALUATORS: dict[str, Callable[[Any], Callable[[dict[str, float]], dict[str, float]]]] = {
    "actuator": _actuator,
    "drive_train": _drive_train,
    "thermal_in_flow": _thermal_in_flow,
}


def evaluator_named(
    name: str, session: Any
) -> Callable[[dict[str, float]], dict[str, float]]:
    if name not in EVALUATORS:
        raise ValueError(
            f"unknown evaluator {name!r}; known: {sorted(EVALUATORS)}. The "
            "evaluation is the model, so it has to be one somebody can look "
            "at rather than something assembled on the spot"
        )
    return EVALUATORS[name](session)


def describe(name: str) -> str:
    if name not in EVALUATORS:
        raise ValueError(f"unknown evaluator {name!r}")
    return (EVALUATORS[name].__doc__ or "").strip()


__all__ = ["EVALUATORS", "describe", "evaluator_named"]
