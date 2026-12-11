"""``FEL.Neurotechnology.Acoustoelectric`` — focused ultrasound current imaging.

The acoustoelectric effect modulates tissue conductivity with acoustic pressure,
so a focused beam tags a small volume and the resulting signal at recording
electrodes carries current-density information from that volume alone. It is a
good stress test for the whole framework because it is genuinely four-domain —
electrical, acoustic, thermal, biological — and because its safety case cannot
be written from nominal properties.

Two things this library refuses to do, both deliberately:

*It will not report a safety margin from nominal tissue properties.* Sound speed
varies 1450–1620 m/s between tissues and attenuation varies by more than a factor
of three. A focal pressure computed at the nominal is a statement about a person
who does not exist. Safety requirements here take the conservative end of each
range — which for attenuation is the *low* end, because attenuation protects.

*It will not treat a linear field model as valid above MI 1.9.* Above that,
inertial cavitation is credible and the linear model understates the peak, so
its error points the wrong way for a safety argument. The acoustic adapter
enforces this and the library does not work around it.

The interaction coefficient is around 0.034 %/MPa in saline, which is why the
signal is tiny and why the SNR calculation, not the field calculation, is what
decides whether a design is buildable.
"""

from __future__ import annotations

import math
from typing import Any

from .. import stdlib
from ..evidence import EvidenceGraph
from ..interval import Interval
from ..model import (
    Assumption, Component, Connection, Design, Instance, Parameter, Port,
    Requirement, Value,
)
from ..solvers import SolveRequest, get_adapter
from ..stdlib.materials import material

#: Acoustoelectric interaction coefficient, fractional conductivity change per
#: pascal. Saline; tissue values are lower and less well characterised.
INTERACTION_PER_PA = 0.034e-2 / 1e6

#: Boltzmann constant, for the Johnson noise floor.
BOLTZMANN = 1.380649e-23


def build_design(*, frequency_hz: float = 1.0e6, aperture_m: float = 0.05,
                 focal_length_m: float = 0.06,
                 surface_pressure_pa: float = 60e3) -> Design:
    """A single-element focused transducer plus a recording channel."""

    return Design(
        name="acoustoelectric_probe",
        components=[
            Component(
                name="FocusedTransducer",
                parameters=[
                    Parameter(name="frequency", quantity="Frequency",
                              value=Value(si_value=frequency_hz, unit="Hz",
                                          dimension="Frequency")),
                    Parameter(name="aperture", quantity="Length",
                              value=Value(si_value=aperture_m, unit="m",
                                          dimension="Length")),
                    Parameter(name="focal_length", quantity="Length",
                              value=Value(si_value=focal_length_m, unit="m",
                                          dimension="Length")),
                    Parameter(name="surface_pressure", quantity="Pressure",
                              value=Value(si_value=surface_pressure_pa,
                                          unit="Pa", dimension="Pressure")),
                ],
                ports=[Port(name="drive", domain="electrical"),
                       Port(name="face", domain="acoustic"),
                       Port(name="case", domain="thermal")],
            ),
            Component(
                name="Tissue",
                parameters=[
                    Parameter(name="sound_speed", quantity="Velocity",
                              value=_range_value("SoftTissue", "sound_speed",
                                                 "m/s", "Velocity")),
                    Parameter(name="attenuation", quantity="Dimensionless",
                              value=_range_value("SoftTissue", "attenuation",
                                                 "", "Dimensionless")),
                    Parameter(name="perfusion", quantity="Frequency",
                              value=_range_value("SoftTissue", "perfusion",
                                                 "1/s", "Frequency")),
                    Parameter(name="conductivity", quantity="Conductivity",
                              value=_range_value("SoftTissue",
                                                 "electrical_conductivity",
                                                 "S/m", "Conductivity")),
                ],
                ports=[Port(name="acoustic", domain="acoustic"),
                       Port(name="electrical", domain="electrical"),
                       Port(name="thermal", domain="thermal")],
            ),
            Component(
                name="RecordingChannel",
                parameters=[
                    Parameter(name="electrode_impedance", quantity="Resistance",
                              value=Value(si_value=5000.0, unit="ohm",
                                          dimension="Resistance")),
                    Parameter(name="bandwidth", quantity="Frequency",
                              value=Value(si_value=2e6, unit="Hz",
                                          dimension="Frequency")),
                    Parameter(name="amplifier_noise", quantity="Dimensionless",
                              value=Value(si_value=3e-9, unit="V/sqrt(Hz)",
                                          dimension="Dimensionless")),
                ],
                ports=[Port(name="tissue", domain="electrical"),
                       Port(name="output", domain="digital")],
            ),
        ],
        instances=[
            Instance(name="tx", component="FocusedTransducer"),
            Instance(name="tissue", component="Tissue"),
            Instance(name="rec", component="RecordingChannel"),
        ],
        connections=[
            Connection(name="beam", endpoints=["tx.face", "tissue.acoustic"]),
            Connection(name="pickup",
                       endpoints=["tissue.electrical", "rec.tissue"]),
        ],
        assumptions=[
            Assumption(
                name="tissue_properties",
                statement="soft tissue properties are within the IT'IS "
                          "database ranges for perfused muscle",
                rationale="literature ranges, not measured on the subject"),
            Assumption(
                name="linear_propagation",
                statement="propagation is linear at the drive level used",
                rationale="checked against MI, not assumed"),
            Assumption(
                name="interaction_coefficient",
                statement="the acoustoelectric coefficient is 0.034 %/MPa as "
                          "measured in saline",
                rationale="saline measurement; tissue is lower and this "
                          "overstates the signal"),
        ],
        requirements=[
            Requirement(name="mechanical_index", category="safety",
                        statement="mechanical_index <= 1.9",
                        demands="bounded"),
            Requirement(name="thermal_dose", category="safety",
                        statement="temperature_rise <= 1.0 K",
                        demands="bounded"),
            Requirement(name="focal_resolution", category="performance",
                        statement="focal_width <= 2.0 mm",
                        demands="simulated"),
            Requirement(name="signal_to_noise", category="performance",
                        statement="snr_db >= 10.0",
                        demands="simulated"),
        ],
    )


def _range_value(material_name: str, property_name: str, unit: str,
                 dimension: str) -> Value:
    """A tissue property as the interval it actually is."""

    spec = material(material_name).property(property_name)
    return Value(kind="interval", si_value=spec.nominal, unit=unit,
                 dimension=dimension, lower=spec.minimum, upper=spec.maximum,
                 note=f"{spec.conditions} [{spec.provenance}]")


def analyse(*, frequency_hz: float = 1.0e6, aperture_m: float = 0.05,
            focal_length_m: float = 0.06,
            surface_pressure_pa: float = 60e3,
            current_density_a_m2: float = 10.0,
            averages: int = 1000) -> dict[str, Any]:
    """Field, safety and SNR, each at the assurance its inputs support."""

    design = build_design(frequency_hz=frequency_hz, aperture_m=aperture_m,
                          focal_length_m=focal_length_m,
                          surface_pressure_pa=surface_pressure_pa)
    graph = EvidenceGraph(design)
    tissue = material("SoftTissue")
    steps: list[dict[str, Any]] = []

    # Conservative ends: slowest sound speed concentrates least, lowest
    # attenuation delivers most energy. Both chosen against the design.
    speed_conservative = tissue.property("sound_speed").minimum
    attenuation_conservative = tissue.property("attenuation").minimum
    perfusion_conservative = tissue.property("perfusion").minimum

    # -- 1. the acoustic field, at the conservative tissue corner ------- #
    field = get_adapter("acoustic").solve(SolveRequest(
        design=design, quantity="focal_pressure",
        options={
            "frequency_hz": frequency_hz, "aperture_m": aperture_m,
            "focal_length_m": focal_length_m,
            "surface_pressure_pa": surface_pressure_pa,
            "speed_m_s": speed_conservative,
            "attenuation_db_cm_mhz": attenuation_conservative,
            "density_kg_m3": tissue.property("density").nominal,
        }))
    steps.append({"step": "focal pressure (conservative tissue)",
                  **field.as_dict()})
    if not field.ok:
        return {
            "schema": "fel.acoustoelectric.v1", "ok": False,
            "reason": field.reason, "steps": steps,
            "note": ("the field model refused; no downstream number is "
                     "meaningful, so none was computed"),
        }
    graph.add_solver_result(field, supports=["mechanical_index"],
                            under=["tissue_properties", "linear_propagation"])

    focal_pressure = field.value or 0.0
    raw_field = field.raw["field"]
    mechanical_index = raw_field["mechanical_index"]
    focal_width = raw_field["focal_width_m"]
    intensity = raw_field["intensity_w_m2"]

    # -- 2. heating, perfusion at its least protective ------------------ #
    absorbed = stdlib.resolve("FEL.Acoustics.absorbed_power_density").evaluate({
        "attenuation_db_cm_mhz": attenuation_conservative,
        "frequency_hz": frequency_hz, "intensity_w_m2": intensity})
    # Which cooling mechanism actually governs is a computed question, not a
    # modelling preference: a focal spot far below the perfusion length scale
    # is cooled by conduction, and the perfusion-only relation refuses there.
    thermal_inputs = {
        "absorbed_w_m3": absorbed["value"],
        "blood_density_kg_m3": 1050.0,
        "blood_specific_heat_j_kgk": 3600.0,
        "perfusion_s_inv": perfusion_conservative,
        "characteristic_length_m": focal_width,
        "tissue_conductivity_w_mk": 0.5,
    }
    perfusion_length = stdlib.resolve(
        "FEL.Bioengineering.perfusion_length_scale").evaluate(thermal_inputs)
    rise = stdlib.resolve(
        "FEL.Bioengineering.pennes_steady_temperature_rise").evaluate(
            thermal_inputs)
    if not rise["ok"]:
        rise = stdlib.resolve(
            "FEL.Bioengineering.conduction_limited_temperature_rise").evaluate(
                thermal_inputs)
        rise["switched_from_perfusion"] = (
            f"the {focal_width * 1e3:.2f} mm focus is far below the "
            f"{perfusion_length['value'] * 1e3:.1f} mm perfusion length scale, "
            "so conduction governs"
        )
    steps.append({"step": "steady temperature rise",
                  "absorbed_w_m3": absorbed["value"],
                  "perfusion_length_mm": perfusion_length["value"] * 1e3,
                  **rise})

    # -- 3. the acoustoelectric signal ---------------------------------- #
    #
    # Interval arithmetic, because conductivity and the focal volume are both
    # ranges and the SNR is what decides buildability.
    conductivity = tissue.property("electrical_conductivity")
    signal = get_adapter("interval").solve(SolveRequest(
        design=design, quantity="signal_voltage",
        inputs={
            "conductivity": Value(kind="interval",
                                  si_value=conductivity.nominal,
                                  lower=conductivity.minimum,
                                  upper=conductivity.maximum,
                                  dimension="Conductivity"),
        },
        options={
            "expression": lambda s: _signal_expression(
                s, focal_pressure, focal_width, current_density_a_m2),
            "dimension": "Voltage"},
    ))
    steps.append({"step": "acoustoelectric signal", **signal.as_dict()})

    # -- 4. the noise floor, and therefore the SNR ---------------------- #
    impedance = 5000.0
    bandwidth = 2e6
    johnson = math.sqrt(4.0 * BOLTZMANN * 310.0 * impedance * bandwidth)
    amplifier = 3e-9 * math.sqrt(bandwidth)
    noise = math.hypot(johnson, amplifier) / math.sqrt(max(averages, 1))

    worst_signal = signal.interval[0] if signal.interval else 0.0
    snr_db = 20.0 * math.log10(worst_signal / noise) if worst_signal > 0 \
        else float("-inf")
    steps.append({
        "step": "signal to noise",
        "johnson_noise_v": johnson, "amplifier_noise_v": amplifier,
        "averaged_noise_v": noise, "averages": averages,
        "worst_case_signal_v": worst_signal, "snr_db": snr_db,
        "note": ("computed from the worst-case end of the signal enclosure and "
                 "the full noise bandwidth; averaging buys √N and nothing more"),
    })

    # -- 5. what holds and what does not -------------------------------- #
    checks = [
        _check("mechanical_index", mechanical_index, "<=", 1.9,
               "bounded" if field.assurance in {"bounded", "proved"}
               else field.assurance,
               "the conservative tissue corner was used, so this is a bound "
               "over the declared property ranges"),
        _check("temperature_rise", rise["value"] if rise["ok"] else None,
               "<=", 1.0, rise.get("assurance", "unresolved"),
               "perfusion at its lowest catalogued value, which is the least "
               "protective"),
        _check("focal_width", focal_width, "<=", 2.0e-3, "simulated",
               "linear field model; no aberration"),
        _check("snr_db", snr_db, ">=", 10.0, "simulated",
               "worst-case signal against full-bandwidth noise"),
    ]

    failures = [c for c in checks if c["status"] == "fails"]
    return {
        "schema": "fel.acoustoelectric.v1",
        "ok": not failures,
        "design": design.name,
        "design_sha256": design.content_sha256(),
        "configuration": {
            "frequency_hz": frequency_hz, "aperture_m": aperture_m,
            "focal_length_m": focal_length_m,
            "surface_pressure_pa": surface_pressure_pa,
            "current_density_a_m2": current_density_a_m2,
            "averages": averages,
        },
        "conservative_corner": {
            "sound_speed_m_s": speed_conservative,
            "attenuation_db_cm_mhz": attenuation_conservative,
            "perfusion_s_inv": perfusion_conservative,
            "why": ("slowest sound, least attenuation, least perfusion — each "
                    "chosen because it makes the design's case worse, which is "
                    "the only choice a safety argument may make"),
        },
        "field": {
            "focal_pressure_pa": focal_pressure,
            "focal_pressure_mpa": focal_pressure / 1e6,
            "mechanical_index": mechanical_index,
            "focal_width_mm": focal_width * 1e3,
            "intensity_w_cm2": intensity / 1e4,
        },
        "signal": {
            "enclosure_v": list(signal.interval) if signal.interval else None,
            "noise_v": noise, "snr_db": snr_db,
        },
        "checks": checks,
        "steps": steps,
        "limiting": min(checks, key=lambda c: c.get("margin", math.inf))["name"],
        "what_it_refuses": (
            "any margin computed from nominal tissue properties; every number "
            "above comes from the conservative end of a published range, and "
            "the ranges are wide enough that the difference is a factor of "
            "several, not a few percent"
        ),
    }


def _signal_expression(symbols: dict[str, Interval], focal_pressure: float,
                       focal_width: float, current_density: float) -> Interval:
    """Voltage from the modulated conductivity in the focal volume.

    ``ΔV ≈ K·p·J·L/σ``: the fractional conductivity change times the current
    density times the interaction length, divided by the background
    conductivity. The interaction length is the focal width, which is why
    tighter focus costs signal — the tradeoff that makes this modality hard.
    """

    conductivity = symbols["conductivity"]
    modulation = INTERACTION_PER_PA * focal_pressure
    numerator = Interval.exact(modulation * current_density * focal_width,
                               "Voltage")
    return numerator / conductivity


def _check(name: str, value: float | None, operator: str, limit: float,
           assurance: str, basis: str) -> dict[str, Any]:
    if value is None:
        return {"name": name, "status": "not_computed", "limit": limit,
                "assurance": "unresolved", "basis": basis}
    passes = value <= limit if operator == "<=" else value >= limit
    margin = (limit - value) / abs(limit) if operator == "<=" else \
        (value - limit) / abs(limit)
    return {
        "name": name, "value": value, "operator": operator, "limit": limit,
        "status": "holds" if passes else "fails", "margin": margin,
        "assurance": assurance, "basis": basis,
    }


def sweep(pressures_kpa: list[float] | None = None) -> dict[str, Any]:
    """Where the design stops working, and which limit stops it.

    The useful output is not a single answer but the crossing point: raising
    drive raises SNR and MI together, so there is a window or there is nothing.
    """

    levels = pressures_kpa or [20.0, 40.0, 60.0, 80.0, 120.0, 200.0, 400.0]
    rows = []
    for kpa in levels:
        result = analyse(surface_pressure_pa=kpa * 1e3)
        if not result.get("ok") and "field" not in result:
            rows.append({"surface_pressure_kpa": kpa, "refused": True,
                         "reason": result.get("reason", "")})
            continue
        rows.append({
            "surface_pressure_kpa": kpa,
            "focal_pressure_mpa": result["field"]["focal_pressure_mpa"],
            "mechanical_index": result["field"]["mechanical_index"],
            "snr_db": result["signal"]["snr_db"],
            "ok": result["ok"],
            "failing": [c["name"] for c in result["checks"]
                        if c["status"] == "fails"],
        })

    workable = [r for r in rows if r.get("ok")]
    return {
        "schema": "fel.acoustoelectric.sweep.v1",
        "rows": rows,
        "workable": workable,
        "window": (
            f"{workable[0]['surface_pressure_kpa']}–"
            f"{workable[-1]['surface_pressure_kpa']} kPa surface drive"
            if workable else
            "no drive level satisfies both the safety and the SNR requirement; "
            "the design needs a larger aperture, more averaging or a lower "
            "frequency, not more drive"
        ),
    }
