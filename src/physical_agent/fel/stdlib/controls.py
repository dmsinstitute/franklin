"""``FEL.Controls`` — loop shaping, stability margins, discrete-time effects.

Stability is a property of a loop, not of a controller, and margins computed
from a plant model are only as good as the model. Two things the relations here
insist on: sampling and computational delay are inputs rather than afterthoughts
— they are what turns an adequate margin into an unstable rig — and a margin
computed from a nominal plant is never reported above ``simulated``.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Controls"


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _second_order_natural(v):
    return math.sqrt(v["stiffness_n_m"] / v["mass_kg"])


def _damping_ratio(v):
    return v["damping_ns_m"] / (
        2.0 * math.sqrt(v["stiffness_n_m"] * v["mass_kg"]))


def _overshoot(v):
    zeta = v["damping_ratio"]
    return math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta ** 2))


def _settling_time(v):
    return 4.0 / (v["damping_ratio"] * v["natural_frequency_rad_s"])


def _phase_margin_from_delay(v):
    # Delay eats phase linearly with frequency; this is what it leaves.
    lost = v["delay_s"] * v["crossover_rad_s"]
    return v["undelayed_margin_rad"] - lost


def _delay_margin(v):
    return v["phase_margin_rad"] / v["crossover_rad_s"]


def _nyquist_limit(v):
    return v["sample_rate_hz"] / 2.0


def _zoh_phase_lag(v):
    return math.pi * v["frequency_hz"] / v["sample_rate_hz"]


def _pid_crossover(v):
    return v["proportional_gain"] * v["plant_gain"] / v["plant_time_constant_s"]


def _encoder_resolution(v):
    return 2.0 * math.pi / (v["counts_per_rev"] * v["quadrature_factor"])


def _velocity_quantisation_noise(v):
    return v["position_resolution_rad"] * v["sample_rate_hz"]


def _bandwidth_from_inertia(v):
    return math.sqrt(v["torque_constant_nm_a"] * v["current_limit_a"]
                     / (v["inertia_kgm2"] * v["position_error_rad"]))


LIBRARY = register(Library(
    name=_MODULE,
    summary="Second-order response, margins, sampling and quantisation.",
    relations={
        "natural_frequency": _relation(
            "natural_frequency", "Undamped natural frequency of a mass-spring.",
            {"stiffness_n_m": "Stiffness", "mass_kg": "Mass"},
            "AngularVelocity", _second_order_natural, max_assurance="proved",
        ),
        "damping_ratio": _relation(
            "damping_ratio", "Damping ratio of a mass-spring-damper.",
            {"damping_ns_m": "DampingCoefficient", "stiffness_n_m": "Stiffness",
             "mass_kg": "Mass"},
            "Dimensionless", _damping_ratio, max_assurance="proved",
        ),
        "step_overshoot": _relation(
            "step_overshoot", "Fractional overshoot of a second-order step.",
            {"damping_ratio": "Dimensionless"},
            "Dimensionless", _overshoot,
            [Condition("underdamped",
                       lambda v: 0.0 < v["damping_ratio"] < 1.0,
                       ("an overdamped or critically damped system has no "
                        "overshoot; the formula is not defined there"),
                       severity="error")],
            max_assurance="proved",
        ),
        "settling_time_2pct": _relation(
            "settling_time_2pct", "2% settling time of a second-order system.",
            {"damping_ratio": "Dimensionless",
             "natural_frequency_rad_s": "AngularVelocity"},
            "Time", _settling_time,
            [Condition("underdamped",
                       lambda v: 0.0 < v["damping_ratio"] < 1.0,
                       "the 4/ζωₙ approximation assumes an underdamped system",
                       severity="error")],
        ),
        "phase_margin_after_delay": _relation(
            "phase_margin_after_delay",
            "Phase margin remaining once loop delay is counted.",
            {"undelayed_margin_rad": "Angle", "delay_s": "Time",
             "crossover_rad_s": "AngularVelocity"},
            "Angle", _phase_margin_from_delay,
            [Condition("still_stable",
                       lambda v: (v["undelayed_margin_rad"]
                                  - v["delay_s"] * v["crossover_rad_s"]) > 0.0,
                       ("delay consumes the entire phase margin; the loop is "
                        "unstable as configured, not merely marginal"),
                       severity="error")],
            max_assurance="proved",
        ),
        "delay_margin": _relation(
            "delay_margin", "Additional delay the loop can absorb.",
            {"phase_margin_rad": "Angle", "crossover_rad_s": "AngularVelocity"},
            "Time", _delay_margin, max_assurance="proved",
        ),
        "nyquist_frequency": _relation(
            "nyquist_frequency", "Half the sample rate.",
            {"sample_rate_hz": "Frequency"},
            "Frequency", _nyquist_limit, max_assurance="proved",
        ),
        "zero_order_hold_phase_lag": _relation(
            "zero_order_hold_phase_lag",
            "Phase lag a zero-order hold adds at a frequency.",
            {"frequency_hz": "Frequency", "sample_rate_hz": "Frequency"},
            "Angle", _zoh_phase_lag,
            [Condition("below_nyquist",
                       lambda v: v["frequency_hz"] < v["sample_rate_hz"] / 2.0,
                       ("above Nyquist the signal is aliased, and a phase lag "
                        "for it is meaningless"),
                       severity="error")],
            max_assurance="proved",
            reference="half a sample period of lag",
        ),
        "pid_crossover_estimate": _relation(
            "pid_crossover_estimate",
            "Crossover of a P controller on a first-order plant.",
            {"proportional_gain": "Dimensionless", "plant_gain": "Dimensionless",
             "plant_time_constant_s": "Time"},
            "AngularVelocity", _pid_crossover,
            [Condition("first_order_plant", lambda v: True,
                       ("assumes a first-order plant with no resonance; a "
                        "structural mode near crossover invalidates it "
                        "entirely"),
                       severity="downgrade", to="assumed")],
        ),
        "encoder_resolution": _relation(
            "encoder_resolution", "Angular resolution of a quadrature encoder.",
            {"counts_per_rev": "Dimensionless",
             "quadrature_factor": "Dimensionless"},
            "Angle", _encoder_resolution, max_assurance="proved",
        ),
        "velocity_quantisation_noise": _relation(
            "velocity_quantisation_noise",
            "Velocity noise from differencing a quantised position.",
            {"position_resolution_rad": "Angle", "sample_rate_hz": "Frequency"},
            "AngularVelocity", _velocity_quantisation_noise,
            max_assurance="proved",
            reference="one count per sample is the smallest nonzero velocity",
        ),
        "achievable_bandwidth": _relation(
            "achievable_bandwidth",
            "Bandwidth a torque-limited axis can actually hold.",
            {"torque_constant_nm_a": "TorqueConstant",
             "current_limit_a": "Current", "inertia_kgm2": "Inertia",
             "position_error_rad": "Angle"},
            "AngularVelocity", _bandwidth_from_inertia,
            [Condition("torque_limited", lambda v: True,
                       ("this is the actuator's limit; the achievable "
                        "bandwidth is the lesser of this and what the "
                        "structure's first mode permits"),
                       severity="downgrade", to="assumed")],
        ),
    },
    components=[
        Component(
            name="PIDController",
            parameters=[Parameter(name="kp", quantity="Dimensionless"),
                        Parameter(name="ki", quantity="Frequency"),
                        Parameter(name="kd", quantity="Time"),
                        Parameter(name="sample_rate", quantity="Frequency")],
            ports=[Port(name="setpoint", domain="digital"),
                   Port(name="measurement", domain="digital"),
                   Port(name="command", domain="digital")],
        ),
        Component(
            name="Encoder",
            parameters=[Parameter(name="counts_per_rev",
                                  quantity="Dimensionless"),
                        Parameter(name="latency", quantity="Time")],
            ports=[Port(name="shaft", domain="mechanical"),
                   Port(name="output", domain="digital")],
        ),
        Component(
            name="Plant",
            parameters=[Parameter(name="inertia", quantity="Inertia"),
                        Parameter(name="damping",
                                  quantity="DampingCoefficient"),
                        Parameter(name="stiffness", quantity="Stiffness")],
            ports=[Port(name="input", domain="mechanical"),
                   Port(name="output", domain="mechanical")],
        ),
    ],
))
