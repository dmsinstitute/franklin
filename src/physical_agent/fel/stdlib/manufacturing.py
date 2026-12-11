"""``FEL.Manufacturing`` — process capability, tolerances, fits, cost.

Tolerance stacks are where worst-case and statistical reasoning are most often
mixed by accident. Both are provided, and they are named so the mixing cannot
happen silently: :func:`worst_case_stack` is a bound, :func:`rss_stack` is a
population estimate, and the RSS relation declares that it can never support a
conservative claim no matter how many terms it has.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Manufacturing"

#: ISO 286 fundamental tolerance grades, in micrometres, for the 18–30 mm band.
IT_GRADES_UM = {5: 9, 6: 13, 7: 21, 8: 33, 9: 52, 10: 84, 11: 130, 12: 210}


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _cp(v):
    return (v["upper_limit"] - v["lower_limit"]) / (6.0 * v["sigma"])


def _cpk(v):
    return min(v["upper_limit"] - v["mean"], v["mean"] - v["lower_limit"]) / (
        3.0 * v["sigma"])


def _ppm_defective(v):
    # Two-sided, from the worse of the two Cpk half-indices.
    z = 3.0 * v["cpk"]
    return 2.0 * 0.5 * math.erfc(z / math.sqrt(2.0)) * 1e6


def _worst_case_stack(v):
    return v["count"] * v["per_part_tolerance_m"]


def _rss_stack(v):
    return math.sqrt(v["count"]) * v["per_part_tolerance_m"]


def _clearance_fit(v):
    return (v["hole_min_m"] - v["shaft_max_m"])


def _press_fit_pressure(v):
    # Thick-wall interference between a solid shaft and a hub.
    ratio = (v["hub_outer_m"] / v["nominal_m"]) ** 2
    return (v["interference_m"] * v["modulus_pa"]
            / (2.0 * v["nominal_m"])) * (ratio - 1.0) / ratio


def _machining_time(v):
    return v["volume_m3"] / (v["material_removal_rate_m3_s"])


def _print_time(v):
    return v["volume_m3"] / (v["deposition_rate_m3_s"]) + \
        v["layer_count"] * v["per_layer_overhead_s"]


def _minimum_wall(v):
    return max(v["nozzle_m"] * 2.0, v["process_minimum_m"])


def _draft_clearance(v):
    return v["depth_m"] * math.tan(v["draft_angle_rad"])


def _sheet_bend_allowance(v):
    return v["angle_rad"] * (v["inner_radius_m"]
                             + v["k_factor"] * v["thickness_m"])


def _minimum_bend_radius(v):
    return v["thickness_m"] * v["radius_factor"]


LIBRARY = register(Library(
    name=_MODULE,
    summary="Process capability, tolerance stacks, fits, and cycle time.",
    relations={
        "process_capability_cp": _relation(
            "process_capability_cp", "Cp: spread against the tolerance band.",
            {"upper_limit": "Length", "lower_limit": "Length",
             "sigma": "Length"},
            "Dimensionless", _cp,
            [Condition("centred", lambda v: True,
                       ("Cp ignores where the process is centred; a high Cp "
                        "with an off-centre mean still scraps parts — read Cpk"),
                       severity="downgrade", to="calibrated")],
            max_assurance="calibrated",
        ),
        "process_capability_cpk": _relation(
            "process_capability_cpk", "Cpk: capability including centring.",
            {"upper_limit": "Length", "lower_limit": "Length",
             "mean": "Length", "sigma": "Length"},
            "Dimensionless", _cpk,
            [Condition("in_control", lambda v: False,
                       ("capability indices assume a process in statistical "
                        "control; on an uncontrolled process the number "
                        "describes the sample, not the process"),
                       severity="downgrade", to="calibrated")],
            max_assurance="calibrated",
        ),
        "ppm_defective": _relation(
            "ppm_defective", "Expected defects per million from Cpk.",
            {"cpk": "Dimensionless"},
            "Dimensionless", _ppm_defective,
            [Condition("normality", lambda v: False,
                       ("assumes a normal distribution; real processes have "
                        "heavier tails, so the true rate is usually worse"),
                       severity="downgrade", to="calibrated")],
            max_assurance="calibrated",
        ),
        "worst_case_stack": _relation(
            "worst_case_stack", "Arithmetic tolerance stack — a true bound.",
            {"count": "Dimensionless", "per_part_tolerance_m": "Length"},
            "Length", _worst_case_stack, max_assurance="bounded",
            reference="every part at its extreme, simultaneously",
        ),
        "rss_stack": _relation(
            "rss_stack", "Root-sum-square stack — a population estimate.",
            {"count": "Dimensionless", "per_part_tolerance_m": "Length"},
            "Length", _rss_stack,
            [Condition("not_a_bound", lambda v: False,
                       ("RSS is a statistical combination and describes a "
                        "population of assemblies; it can never support a "
                        "worst-case claim about one assembly, however many "
                        "terms it has"),
                       severity="downgrade", to="calibrated")],
            max_assurance="calibrated",
        ),
        "clearance_fit": _relation(
            "clearance_fit", "Minimum clearance of a hole-shaft pair.",
            {"hole_min_m": "Length", "shaft_max_m": "Length"},
            "Length", _clearance_fit,
            [Condition("actually_clearance",
                       lambda v: v["hole_min_m"] > v["shaft_max_m"],
                       ("at the extremes this is an interference, not a "
                        "clearance; the parts will not assemble by hand"),
                       severity="error")],
            max_assurance="bounded", reference="ISO 286",
        ),
        "press_fit_pressure": _relation(
            "press_fit_pressure", "Interface pressure of a shrink fit.",
            {"interference_m": "Length", "modulus_pa": "Pressure",
             "nominal_m": "Length", "hub_outer_m": "Length"},
            "Pressure", _press_fit_pressure,
            [Condition("thick_hub",
                       lambda v: v["hub_outer_m"] > 1.5 * v["nominal_m"],
                       ("a thin hub yields rather than developing this "
                        "pressure; the elastic formula overstates it"),
                       severity="error")],
            reference="Lamé thick-wall",
        ),
        "machining_time": _relation(
            "machining_time", "Cut time from volume and removal rate.",
            {"volume_m3": "Volume",
             "material_removal_rate_m3_s": "VolumeFlow"},
            "Time", _machining_time,
            [Condition("excludes_setup", lambda v: False,
                       ("cut time only; setup, tool changes and inspection "
                        "usually dominate on small batches"),
                       severity="downgrade", to="assumed")],
        ),
        "print_time": _relation(
            "print_time", "FDM print time from volume and layer count.",
            {"volume_m3": "Volume", "deposition_rate_m3_s": "VolumeFlow",
             "layer_count": "Dimensionless", "per_layer_overhead_s": "Time"},
            "Time", _print_time,
        ),
        "minimum_wall_thickness": _relation(
            "minimum_wall_thickness", "Thinnest wall a process can hold.",
            {"nozzle_m": "Length", "process_minimum_m": "Length"},
            "Length", _minimum_wall, max_assurance="bounded",
        ),
        "draft_clearance": _relation(
            "draft_clearance", "Lateral relief a draft angle produces.",
            {"depth_m": "Length", "draft_angle_rad": "Angle"},
            "Length", _draft_clearance, max_assurance="proved",
        ),
        "sheet_bend_allowance": _relation(
            "sheet_bend_allowance", "Flat length consumed by a bend.",
            {"angle_rad": "Angle", "inner_radius_m": "Length",
             "k_factor": "Dimensionless", "thickness_m": "Length"},
            "Length", _sheet_bend_allowance,
            [Condition("k_factor_range",
                       lambda v: 0.3 <= v["k_factor"] <= 0.5,
                       ("the K-factor lies outside the 0.3–0.5 range real "
                        "materials occupy; check it against a bend test rather "
                        "than a handbook"),
                       severity="downgrade", to="assumed")],
        ),
        "minimum_bend_radius": _relation(
            "minimum_bend_radius", "Smallest radius a sheet will take uncracked.",
            {"thickness_m": "Length", "radius_factor": "Dimensionless"},
            "Length", _minimum_bend_radius,
            [Condition("grain_direction", lambda v: False,
                       ("bending across the grain cracks at a larger radius "
                        "than bending along it; a single factor cannot capture "
                        "both"),
                       severity="downgrade", to="assumed")],
        ),
    },
    components=[
        Component(
            name="MachinedPart",
            parameters=[Parameter(name="volume", quantity="Volume"),
                        Parameter(name="tolerance_grade",
                                  quantity="Dimensionless"),
                        Parameter(name="surface_finish", quantity="Length")],
            ports=[Port(name="datum", domain="mechanical")],
        ),
        Component(
            name="PrintedPart",
            parameters=[Parameter(name="volume", quantity="Volume"),
                        Parameter(name="layer_height", quantity="Length"),
                        Parameter(name="wall_thickness", quantity="Length")],
            ports=[Port(name="datum", domain="mechanical")],
        ),
        Component(
            name="SheetMetalPart",
            parameters=[Parameter(name="thickness", quantity="Length"),
                        Parameter(name="bend_count", quantity="Dimensionless")],
            ports=[Port(name="datum", domain="mechanical")],
        ),
    ],
))
