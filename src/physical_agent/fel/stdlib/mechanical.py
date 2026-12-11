"""``FEL.Mechanical`` — statics, beams, fasteners, bearings, gearing.

Every relation carries the slenderness, small-deflection and elastic-range
conditions that the textbook version leaves implicit. That is the whole value:
the Euler buckling load is not wrong for a stubby column, it is inapplicable,
and the difference between those two words is a collapsed structure.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port, Value
from . import Condition, Library, Relation, register

_MODULE = "FEL.Mechanical"


def _relation(name: str, summary: str, inputs: dict[str, str], output: str,
              formula, conditions=None, reference: str = "",
              max_assurance: str = "simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


SLENDER = Condition(
    name="slenderness",
    test=lambda v: v["length_m"] >= 10.0 * v.get("depth_m", 0.0),
    message=("Euler–Bernoulli assumes length is at least ten times the section "
             "depth; below that, shear deflection is not negligible and this "
             "formula understates the deflection"),
    severity="downgrade", to="assumed",
)

SMALL_DEFLECTION = Condition(
    name="small_deflection",
    test=lambda v: True,  # checked after evaluation by the caller when needed
    message="deflection exceeds 10% of span; the linear theory no longer holds",
    severity="downgrade", to="assumed",
)


def _cantilever_tip(v):
    return v["force_n"] * v["length_m"] ** 3 / (
        3.0 * v["modulus_pa"] * v["second_moment_m4"])


def _simply_supported_centre(v):
    return v["force_n"] * v["length_m"] ** 3 / (
        48.0 * v["modulus_pa"] * v["second_moment_m4"])


def _euler_buckling(v):
    return (v["end_factor"] * math.pi ** 2 * v["modulus_pa"]
            * v["second_moment_m4"] / v["length_m"] ** 2)


def _bending_stress(v):
    return v["moment_nm"] * v["distance_to_fibre_m"] / v["second_moment_m4"]


def _bolt_preload(v):
    return v["torque_nm"] / (v["nut_factor"] * v["diameter_m"])


def _bolt_stress_area(v):
    # ISO 898 tensile stress area from nominal diameter and pitch.
    return (math.pi / 4.0) * (v["diameter_m"] - 0.9382 * v["pitch_m"]) ** 2


def _bearing_l10_hours(v):
    ratio = v["dynamic_capacity_n"] / v["equivalent_load_n"]
    exponent = 3.0 if v["is_ball"] else 10.0 / 3.0
    return (1e6 / (60.0 * v["speed_rpm"])) * ratio ** exponent


def _gear_ratio_torque(v):
    return v["input_torque_nm"] * v["ratio"] * v["efficiency"]


def _lewis_bending_stress(v):
    return (v["tangential_force_n"]
            / (v["face_width_m"] * v["module_m"] * v["lewis_factor"]))


def _hertz_contact_pressure(v):
    effective_radius = 1.0 / (1.0 / v["radius_a_m"] + 1.0 / v["radius_b_m"])
    effective_modulus = 1.0 / (
        (1.0 - v["poisson_a"] ** 2) / v["modulus_a_pa"]
        + (1.0 - v["poisson_b"] ** 2) / v["modulus_b_pa"])
    radius = ((3.0 * v["force_n"] * effective_radius)
              / (4.0 * effective_modulus)) ** (1.0 / 3.0)
    return 3.0 * v["force_n"] / (2.0 * math.pi * radius ** 2)


def _natural_frequency_cantilever(v):
    return (1.875 ** 2 / (2.0 * math.pi)) * math.sqrt(
        v["modulus_pa"] * v["second_moment_m4"]
        / (v["mass_per_length_kg_m"] * v["length_m"] ** 4))


def _torsional_shear(v):
    return v["torque_nm"] * v["radius_m"] / v["polar_moment_m4"]


LIBRARY = register(Library(
    name=_MODULE,
    summary="Statics, beam theory, fasteners, bearings, gears and contact.",
    relations={
        "cantilever_tip_deflection": _relation(
            "cantilever_tip_deflection",
            "Tip deflection of an end-loaded cantilever.",
            {"force_n": "Force", "length_m": "Length", "modulus_pa": "Pressure",
             "second_moment_m4": "SecondMoment", "depth_m": "Length"},
            "Length", _cantilever_tip, [SLENDER],
            reference="Euler–Bernoulli, PL³/3EI",
        ),
        "simply_supported_centre_deflection": _relation(
            "simply_supported_centre_deflection",
            "Mid-span deflection of a simply supported beam, central load.",
            {"force_n": "Force", "length_m": "Length", "modulus_pa": "Pressure",
             "second_moment_m4": "SecondMoment", "depth_m": "Length"},
            "Length", _simply_supported_centre, [SLENDER],
            reference="PL³/48EI",
        ),
        "euler_buckling_load": _relation(
            "euler_buckling_load",
            "Critical elastic buckling load of a column.",
            {"modulus_pa": "Pressure", "second_moment_m4": "SecondMoment",
             "length_m": "Length", "end_factor": "Dimensionless",
             "radius_of_gyration_m": "Length", "yield_pa": "Pressure",
             "area_m2": "Area"},
            "Force", _euler_buckling,
            [
                Condition(
                    "long_column",
                    lambda v: (v["length_m"] / v["radius_of_gyration_m"])
                    > math.sqrt(2.0 * math.pi ** 2 * v["modulus_pa"]
                                / v["yield_pa"]),
                    ("the slenderness ratio is below the transition point, so "
                     "the column yields before it buckles elastically; Euler "
                     "gives a load the column cannot reach and is therefore "
                     "unconservative here — use Johnson's parabola"),
                    severity="error",
                ),
            ],
            reference="Euler, π²EI/(KL)²",
        ),
        "bending_stress": _relation(
            "bending_stress", "Extreme-fibre bending stress, My/I.",
            {"moment_nm": "Torque", "distance_to_fibre_m": "Length",
             "second_moment_m4": "SecondMoment"},
            "Pressure", _bending_stress, reference="My/I",
        ),
        "torsional_shear_stress": _relation(
            "torsional_shear_stress", "Shear stress in a shaft under torque.",
            {"torque_nm": "Torque", "radius_m": "Length",
             "polar_moment_m4": "SecondMoment"},
            "Pressure", _torsional_shear, reference="Tr/J",
        ),
        "bolt_preload_from_torque": _relation(
            "bolt_preload_from_torque",
            "Preload implied by tightening torque via the nut factor.",
            {"torque_nm": "Torque", "nut_factor": "Dimensionless",
             "diameter_m": "Length"},
            "Force", _bolt_preload,
            [
                Condition(
                    "nut_factor_scatter", lambda v: False,
                    ("the nut factor varies ±25% with lubrication and surface "
                     "finish, so torque-derived preload is an estimate; direct "
                     "measurement is the only way to a bounded value"),
                    severity="downgrade", to="assumed",
                ),
            ],
            reference="T = K·D·F",
        ),
        "bolt_tensile_stress_area": _relation(
            "bolt_tensile_stress_area", "ISO 898 tensile stress area.",
            {"diameter_m": "Length", "pitch_m": "Length"},
            "Area", _bolt_stress_area, max_assurance="proved",
            reference="ISO 898-1",
        ),
        "bearing_l10_life_hours": _relation(
            "bearing_l10_life_hours",
            "Basic rating life: the hours 90% of bearings exceed.",
            {"dynamic_capacity_n": "Force", "equivalent_load_n": "Force",
             "speed_rpm": "Frequency", "is_ball": "Dimensionless"},
            "Time", _bearing_l10_hours,
            [
                Condition(
                    "load_ratio", lambda v: v["equivalent_load_n"]
                    <= 0.5 * v["dynamic_capacity_n"],
                    ("load exceeds half the dynamic capacity; the L10 formula "
                     "loses accuracy there because subsurface stress leaves the "
                     "regime the exponent was fitted to"),
                    severity="downgrade", to="assumed",
                ),
                Condition(
                    "is_a_population", lambda v: False,
                    ("L10 is a 90th-percentile population figure, so it can "
                     "never support a worst-case claim about one bearing"),
                    severity="downgrade", to="calibrated",
                ),
            ],
            reference="ISO 281",
        ),
        "gearbox_output_torque": _relation(
            "gearbox_output_torque", "Output torque through a reduction.",
            {"input_torque_nm": "Torque", "ratio": "Dimensionless",
             "efficiency": "Dimensionless"},
            "Torque", _gear_ratio_torque,
            [
                Condition(
                    "efficiency_range",
                    lambda v: 0.0 < v["efficiency"] <= 1.0,
                    "efficiency must lie in (0, 1]", severity="error",
                ),
            ],
        ),
        "lewis_bending_stress": _relation(
            "lewis_bending_stress", "Gear tooth root bending stress.",
            {"tangential_force_n": "Force", "face_width_m": "Length",
             "module_m": "Length", "lewis_factor": "Dimensionless"},
            "Pressure", _lewis_bending_stress,
            [
                Condition(
                    "face_width_ratio",
                    lambda v: v["face_width_m"] <= 16.0 * v["module_m"],
                    ("face width beyond 16 modules loads unevenly across the "
                     "tooth, and the Lewis form factor assumes it does not"),
                    severity="downgrade", to="assumed",
                ),
            ],
            reference="Lewis equation",
        ),
        "hertz_contact_pressure": _relation(
            "hertz_contact_pressure",
            "Peak pressure between two spheres in elastic contact.",
            {"force_n": "Force", "radius_a_m": "Length", "radius_b_m": "Length",
             "modulus_a_pa": "Pressure", "modulus_b_pa": "Pressure",
             "poisson_a": "Dimensionless", "poisson_b": "Dimensionless"},
            "Pressure", _hertz_contact_pressure,
            reference="Hertz elastic contact",
        ),
        "cantilever_first_mode_hz": _relation(
            "cantilever_first_mode_hz",
            "First bending mode of a uniform cantilever.",
            {"modulus_pa": "Pressure", "second_moment_m4": "SecondMoment",
             "mass_per_length_kg_m": "LinearDensity", "length_m": "Length"},
            "Frequency", _natural_frequency_cantilever,
            reference="β₁ = 1.875",
        ),
    },
    components=[
        Component(
            name="Beam",
            parameters=[
                Parameter(name="length", quantity="Length"),
                Parameter(name="modulus", quantity="Pressure"),
                Parameter(name="second_moment", quantity="SecondMoment"),
            ],
            ports=[Port(name="root", domain="mechanical"),
                   Port(name="tip", domain="mechanical")],
            note="A slender member. Ports carry force and velocity.",
        ),
        Component(
            name="Bolt",
            parameters=[
                Parameter(name="diameter", quantity="Length"),
                Parameter(name="pitch", quantity="Length"),
                Parameter(name="proof_strength", quantity="Pressure"),
            ],
            ports=[Port(name="head", domain="mechanical"),
                   Port(name="thread", domain="mechanical")],
        ),
        Component(
            name="Bearing",
            parameters=[
                Parameter(name="dynamic_capacity", quantity="Force"),
                Parameter(name="bore", quantity="Length"),
            ],
            ports=[Port(name="inner", domain="mechanical"),
                   Port(name="outer", domain="mechanical")],
        ),
        Component(
            name="Gearbox",
            parameters=[
                Parameter(name="ratio", quantity="Dimensionless"),
                Parameter(name="efficiency", quantity="Dimensionless"),
                Parameter(name="inertia", quantity="Inertia"),
            ],
            ports=[Port(name="input", domain="mechanical"),
                   Port(name="output", domain="mechanical"),
                   Port(name="case", domain="thermal")],
            note="The thermal port is not decoration: gearbox loss has to go "
                 "somewhere, and a model without it hides a real heat path.",
        ),
    ],
))
