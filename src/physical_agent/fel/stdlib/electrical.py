"""``FEL.Electrical`` — networks, machines, power conversion, conductors.

The recurring theme is that a datasheet number is a condition, not a property.
A motor's continuous torque holds at a stated ambient with a stated heatsink; a
capacitor's capacitance holds at a stated bias. Relations here take the
conditions as inputs so that changing them changes the answer, which is the only
way the dependence stays visible.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Electrical"

#: Copper, at 20 °C.
COPPER_RESISTIVITY = 1.68e-8
COPPER_TEMPCO = 0.00393


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _ohm(v):
    return v["voltage_v"] / v["resistance_ohm"]


def _conductor_resistance(v):
    base = COPPER_RESISTIVITY * v["length_m"] / v["area_m2"]
    return base * (1.0 + COPPER_TEMPCO * (v["temperature_c"] - 20.0))


def _joule_heating(v):
    return v["current_a"] ** 2 * v["resistance_ohm"]


def _motor_torque(v):
    return v["torque_constant_nm_a"] * (v["current_a"] - v["no_load_current_a"])


def _motor_back_emf(v):
    return v["speed_rad_s"] / v["velocity_constant_rad_s_v"]


def _kv_to_kt(v):
    # kt [N·m/A] = 60 / (2π · Kv[rpm/V]); the same constant in two costumes.
    return 60.0 / (2.0 * math.pi * v["kv_rpm_per_v"])


def _motor_operating_point(v):
    # Steady state of V = IR + ω/Kv with T = kt·I and load torque given.
    kt = 60.0 / (2.0 * math.pi * v["kv_rpm_per_v"])
    current = v["load_torque_nm"] / kt
    return (v["voltage_v"] - current * v["resistance_ohm"]) * \
        v["kv_rpm_per_v"] * 2.0 * math.pi / 60.0


def _buck_duty(v):
    return v["output_v"] / (v["input_v"] * v["efficiency"])


def _converter_loss(v):
    return v["output_power_w"] * (1.0 / v["efficiency"] - 1.0)


def _battery_runtime(v):
    return (v["capacity_ah"] * v["nominal_v"] * v["usable_fraction"]
            / v["average_power_w"])


def _wire_ampacity_rise(v):
    # Steady rise of a free-air round conductor: I²R balanced by convection.
    perimeter = math.pi * v["diameter_m"]
    resistance = COPPER_RESISTIVITY * 1.0 / (math.pi * (v["diameter_m"] / 2) ** 2)
    return (v["current_a"] ** 2 * resistance) / (
        v["convection_w_m2k"] * perimeter * 1.0)


def _rc_time_constant(v):
    return v["resistance_ohm"] * v["capacitance_f"]


def _trace_width_ipc(v):
    # IPC-2221 external trace, inverted for width from current and rise.
    k, b, c = 0.048, 0.44, 0.725
    area_mils2 = (v["current_a"] / (k * v["temperature_rise_c"] ** b)) ** (1.0 / c)
    thickness_mils = v["copper_thickness_m"] / 2.54e-5
    return (area_mils2 / thickness_mils) * 2.54e-5


LIBRARY = register(Library(
    name=_MODULE,
    summary="Resistive networks, machines, conversion, conductors and traces.",
    relations={
        "ohms_law_current": _relation(
            "ohms_law_current", "Current through a resistance.",
            {"voltage_v": "Voltage", "resistance_ohm": "Resistance"},
            "Current", _ohm,
            [Condition("nonzero", lambda v: v["resistance_ohm"] > 0,
                       "resistance must be positive", severity="error")],
            max_assurance="proved",
        ),
        "conductor_resistance": _relation(
            "conductor_resistance",
            "Copper conductor resistance at temperature.",
            {"length_m": "Length", "area_m2": "Area",
             "temperature_c": "Temperature"},
            "Resistance", _conductor_resistance,
            [Condition("tempco_range",
                       lambda v: -50.0 <= v["temperature_c"] <= 200.0,
                       ("the linear temperature coefficient is fitted between "
                        "-50 and 200 °C and is not valid outside it"),
                       severity="error")],
            reference="ρ_Cu = 1.68e-8 Ω·m, α = 0.00393 /K",
        ),
        "joule_heating": _relation(
            "joule_heating", "Resistive dissipation.",
            {"current_a": "Current", "resistance_ohm": "Resistance"},
            "Power", _joule_heating, max_assurance="proved",
        ),
        "motor_torque_from_current": _relation(
            "motor_torque_from_current",
            "Shaft torque from winding current, less no-load losses.",
            {"torque_constant_nm_a": "TorqueConstant", "current_a": "Current",
             "no_load_current_a": "Current"},
            "Torque", _motor_torque,
            [Condition("above_no_load",
                       lambda v: v["current_a"] > v["no_load_current_a"],
                       ("current is below the no-load current, so the machine "
                        "produces no shaft torque at all"),
                       severity="error"),
             Condition("saturation", lambda v: True,
                       "magnetic saturation is not modelled here",
                       severity="downgrade", to="simulated")],
        ),
        "motor_back_emf": _relation(
            "motor_back_emf", "Back-EMF at a given shaft speed.",
            {"speed_rad_s": "AngularVelocity",
             "velocity_constant_rad_s_v": "VelocityConstant"},
            "Voltage", _motor_back_emf,
        ),
        "kv_to_torque_constant": _relation(
            "kv_to_torque_constant",
            "Torque constant from Kv — the same constant, different units.",
            {"kv_rpm_per_v": "MotorConstant"},
            "TorqueConstant", _kv_to_kt, max_assurance="proved",
            reference="kt = 60/(2π·Kv)",
        ),
        "motor_speed_under_load": _relation(
            "motor_speed_under_load",
            "Steady speed of a DC machine against a torque load.",
            {"voltage_v": "Voltage", "resistance_ohm": "Resistance",
             "kv_rpm_per_v": "MotorConstant", "load_torque_nm": "Torque"},
            "AngularVelocity", _motor_operating_point,
            [Condition("stall",
                       lambda v: (v["load_torque_nm"] * 2 * math.pi
                                  * v["kv_rpm_per_v"] / 60.0)
                       * v["resistance_ohm"] < v["voltage_v"],
                       ("the load torque stalls the machine at this bus "
                        "voltage; there is no running operating point"),
                       severity="error")],
        ),
        "buck_duty_cycle": _relation(
            "buck_duty_cycle", "Duty required of a buck converter.",
            {"output_v": "Voltage", "input_v": "Voltage",
             "efficiency": "Dimensionless"},
            "Dimensionless", _buck_duty,
            [Condition("step_down", lambda v: v["output_v"] < v["input_v"],
                       ("a buck converter cannot raise voltage; this asks for "
                        "a duty above one"),
                       severity="error")],
        ),
        "converter_loss": _relation(
            "converter_loss", "Dissipation implied by a conversion efficiency.",
            {"output_power_w": "Power", "efficiency": "Dimensionless"},
            "Power", _converter_loss,
            [Condition("efficiency_range",
                       lambda v: 0.0 < v["efficiency"] <= 1.0,
                       "efficiency must lie in (0, 1]", severity="error")],
        ),
        "battery_runtime": _relation(
            "battery_runtime", "Runtime from usable pack energy.",
            {"capacity_ah": "Charge", "nominal_v": "Voltage",
             "usable_fraction": "Dimensionless", "average_power_w": "Power"},
            "Time", _battery_runtime,
            [Condition("peukert", lambda v: False,
                       ("nominal capacity is rated at a low discharge rate; at "
                        "higher rates the delivered capacity falls, so this "
                        "overestimates runtime unless the rating matches the "
                        "actual draw"),
                       severity="downgrade", to="assumed")],
        ),
        "wire_temperature_rise": _relation(
            "wire_temperature_rise",
            "Steady rise of a free-air conductor carrying current.",
            {"current_a": "Current", "diameter_m": "Length",
             "convection_w_m2k": "HeatTransferCoefficient"},
            "Temperature", _wire_ampacity_rise,
            [Condition("free_air", lambda v: False,
                       ("assumes free air; bundled or conduit-routed conductors "
                        "run considerably hotter and this understates them"),
                       severity="downgrade", to="assumed")],
        ),
        "rc_time_constant": _relation(
            "rc_time_constant", "First-order RC time constant.",
            {"resistance_ohm": "Resistance", "capacitance_f": "Capacitance"},
            "Time", _rc_time_constant, max_assurance="proved",
        ),
        "trace_width_ipc2221": _relation(
            "trace_width_ipc2221",
            "External PCB trace width for a current and permitted rise.",
            {"current_a": "Current", "temperature_rise_c": "Temperature",
             "copper_thickness_m": "Length"},
            "Length", _trace_width_ipc,
            [Condition("fit_range", lambda v: v["current_a"] <= 35.0,
                       "the IPC-2221 curve fit is valid to 35 A",
                       severity="error")],
            reference="IPC-2221 external conductor",
        ),
    },
    components=[
        Component(
            name="Resistor",
            parameters=[Parameter(name="resistance", quantity="Resistance"),
                        Parameter(name="power_rating", quantity="Power")],
            ports=[Port(name="a", domain="electrical"),
                   Port(name="b", domain="electrical"),
                   Port(name="case", domain="thermal")],
        ),
        Component(
            name="VoltageSource",
            parameters=[Parameter(name="voltage", quantity="Voltage")],
            ports=[Port(name="p", domain="electrical"),
                   Port(name="n", domain="electrical")],
        ),
        Component(
            name="Capacitor",
            parameters=[Parameter(name="capacitance", quantity="Capacitance"),
                        Parameter(name="esr", quantity="Resistance")],
            ports=[Port(name="a", domain="electrical"),
                   Port(name="b", domain="electrical")],
        ),
        Component(
            name="BrushlessMotor",
            parameters=[Parameter(name="kv", quantity="MotorConstant"),
                        Parameter(name="resistance", quantity="Resistance"),
                        Parameter(name="no_load_current", quantity="Current"),
                        Parameter(name="pole_pairs", quantity="Dimensionless")],
            ports=[Port(name="phase", domain="electrical"),
                   Port(name="shaft", domain="mechanical"),
                   Port(name="case", domain="thermal")],
            note="Three ports because a motor is an energy converter with a "
                 "loss path, and leaving the thermal port off is how a motor "
                 "gets specified past its continuous rating.",
        ),
        Component(
            name="BuckConverter",
            parameters=[Parameter(name="output_voltage", quantity="Voltage"),
                        Parameter(name="efficiency", quantity="Dimensionless"),
                        Parameter(name="switching_frequency",
                                  quantity="Frequency")],
            ports=[Port(name="vin", domain="electrical"),
                   Port(name="vout", domain="electrical"),
                   Port(name="case", domain="thermal")],
        ),
        Component(
            name="Battery",
            parameters=[Parameter(name="capacity", quantity="Charge"),
                        Parameter(name="nominal_voltage", quantity="Voltage"),
                        Parameter(name="internal_resistance",
                                  quantity="Resistance")],
            ports=[Port(name="p", domain="electrical"),
                   Port(name="n", domain="electrical"),
                   Port(name="case", domain="thermal")],
        ),
    ],
))
