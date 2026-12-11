"""Derive the component parameters a verifier needs, or say why you cannot.

Franklin's checkers have outrun its data. This session added a two-node motor
thermal model and there is no record in the catalogue carrying a thermal
resistance. The aerial sizing loop reports, correctly, that its motors publish a
peak or 180-second current and no continuous rating. A capability registry
exists and has never been pointed at a real skill. The verifiers are good and
they are starving.

There are three responses to a missing parameter and only one of them is
honest. You can invent it, which is what a plausible default does and is the
thing this repository exists to refuse. You can refuse to run, which is honest
and leaves a whole class of check permanently unavailable. Or you can **derive
it from what is actually published, say exactly how, and carry the uncertainty
forward** — which is what an engineer does with a datasheet that does not list
what they need.

This module is the third option. Every estimator here:

* states the correlation it uses and where that correlation is valid;
* reports a fractional uncertainty, not a bare number;
* refuses when its inputs are outside the range it was fitted for, rather than
  extrapolating quietly;
* stamps ``evidence="estimated"`` and a ``basis`` string, so a value derived
  here can never be mistaken for one a manufacturer published.

The audit half matters as much as the estimators. :func:`audit_for_verifier`
answers "can this check even run on this part", which is the question that was
previously answered by running it and reading a confusing failure — and which
tells an agent whether to go and find data rather than to keep re-planning
against a check that cannot execute.

What is not here: any correlation for which there is no defensible basis.
Motor iron loss as a function of speed and flux, gearbox churn, bearing drag
at temperature, and magnet remanence all remain ``missing`` rather than
receiving a number that would look exactly as authoritative as the ones below.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Evidence = Literal["published", "derived", "estimated", "missing"]


class DataError(ValueError):
    """A parameter that cannot be derived from what is available."""


class Derived(BaseModel):
    """One parameter, its value, and exactly how it was arrived at."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | None = None
    unit: str = ""
    evidence: Evidence = "missing"
    #: The correlation or arithmetic used, stated so it can be argued with.
    basis: str = ""
    #: Fractional 1-sigma uncertainty. A derived value without one is a number
    #: pretending to be a measurement.
    uncertainty_fraction: float = 0.0
    inputs: dict[str, float] = Field(default_factory=dict)
    reason: str = ""

    @property
    def known(self) -> bool:
        return self.value is not None and self.evidence != "missing"


def _missing(name: str, unit: str, reason: str) -> Derived:
    return Derived(name=name, unit=unit, evidence="missing", reason=reason)


# ------------------------------------------------------------------ #
# Motor thermal
# ------------------------------------------------------------------ #

#: Specific heat of a wound motor treated as a copper/steel composite. Copper
#: is 385 and electrical steel about 460 J/kg/K; a wound stator is mostly steel
#: by mass with copper in the slots, so the blend sits near the steel end.
MOTOR_SPECIFIC_HEAT_J_KG_K = 430.0

#: Natural-convection film coefficient for a vertical-ish finned metal case in
#: still air, W/m^2/K. The range in the literature for this geometry is roughly
#: 5 to 25; the low end is chosen deliberately so the derived thermal
#: resistance is pessimistic and a duty cycle that passes has margin.
STILL_AIR_FILM_W_M2_K = 7.5

#: Fraction of a motor's mass that heats quickly — the winding and the tooth
#: iron immediately around it, as against the housing and end bells.
WINDING_MASS_FRACTION = 0.30


def motor_thermal_from_geometry(
    *,
    mass_kg: float,
    diameter_m: float,
    length_m: float,
    published_continuous_w: float | None = None,
    forced_air_m_s: float = 0.0,
) -> dict[str, Derived]:
    """A two-node thermal model from a motor's mass and outline.

    This is the specific gap that made :mod:`actuator_thermal` unusable: every
    grounded motor record carries a mass and a bounding box, and none carries a
    thermal resistance. Mass gives the capacities directly through a specific
    heat. The housing-to-ambient resistance comes from the case area and a
    convection coefficient. The winding-to-housing path is the one genuinely
    weak link and is stated as such.

    Refuses rather than extrapolates outside the outline range these
    correlations are sane for.
    """

    if mass_kg <= 0 or diameter_m <= 0 or length_m <= 0:
        raise DataError("mass, diameter and length must be positive")
    if not (0.01 <= diameter_m <= 0.50) or not (0.005 <= length_m <= 0.60):
        raise DataError(
            f"outline {diameter_m * 1000:.0f}x{length_m * 1000:.0f} mm is "
            "outside the 10-500 mm range these convection correlations were "
            "taken for; refusing rather than extrapolating"
        )

    # Cylinder side plus both ends. Fins, vents and mounting conduction are not
    # counted, which is the pessimistic direction.
    area_m2 = math.pi * diameter_m * length_m + 2 * math.pi * (diameter_m / 2) ** 2

    film = STILL_AIR_FILM_W_M2_K
    basis_film = "still air, natural convection"
    if forced_air_m_s > 0.0:
        # Flat-plate forced convection, h ~ 10.45 - v + 10*sqrt(v), the standard
        # low-speed air correlation. Valid to roughly 20 m/s.
        speed = min(forced_air_m_s, 20.0)
        film = 10.45 - speed + 10.0 * math.sqrt(speed)
        basis_film = f"forced convection at {speed:.1f} m/s"

    housing_to_ambient = 1.0 / (film * area_m2)
    winding_mass = mass_kg * WINDING_MASS_FRACTION

    out = {
        "housing_to_ambient_k_w": Derived(
            name="housing_to_ambient_k_w", value=housing_to_ambient, unit="K/W",
            evidence="estimated",
            basis=f"1/(h*A) with A={area_m2 * 1e4:.1f} cm2, {basis_film}",
            uncertainty_fraction=0.35,
            inputs={"area_m2": area_m2, "film_w_m2_k": film},
        ),
        "winding_capacity_j_k": Derived(
            name="winding_capacity_j_k",
            value=winding_mass * MOTOR_SPECIFIC_HEAT_J_KG_K, unit="J/K",
            evidence="estimated",
            basis=(
                f"{WINDING_MASS_FRACTION:.0%} of mass at "
                f"{MOTOR_SPECIFIC_HEAT_J_KG_K:.0f} J/kg/K"
            ),
            uncertainty_fraction=0.30,
            inputs={"winding_mass_kg": winding_mass},
        ),
        "housing_capacity_j_k": Derived(
            name="housing_capacity_j_k",
            value=mass_kg * (1 - WINDING_MASS_FRACTION)
            * MOTOR_SPECIFIC_HEAT_J_KG_K,
            unit="J/K", evidence="estimated",
            basis=f"remaining mass at {MOTOR_SPECIFIC_HEAT_J_KG_K:.0f} J/kg/K",
            uncertainty_fraction=0.25,
            inputs={"mass_kg": mass_kg},
        ),
    }

    if published_continuous_w and published_continuous_w > 0:
        # The good case. A published continuous dissipation pins the *total*
        # resistance at the rated rise, so the winding path is what is left
        # after subtracting the housing path — a derivation rather than a guess.
        total = 100.0 / published_continuous_w  # 100 K rise at rated loss
        winding_to_housing = max(total - housing_to_ambient, 0.05)
        out["winding_to_housing_k_w"] = Derived(
            name="winding_to_housing_k_w", value=winding_to_housing,
            unit="K/W", evidence="derived",
            basis=(
                "published continuous dissipation at a 100 K rise, minus the "
                "estimated housing path"
            ),
            uncertainty_fraction=0.20,
            inputs={"continuous_w": published_continuous_w},
        )
    else:
        # The weak link, and labelled. Slot-to-tooth conduction depends on fill
        # factor, impregnation and insulation thickness, none of which appear
        # on a datasheet.
        out["winding_to_housing_k_w"] = Derived(
            name="winding_to_housing_k_w",
            value=0.55 / max(area_m2 * 100.0, 0.05), unit="K/W",
            evidence="estimated",
            basis=(
                "slot-to-housing conduction scaled by case area; depends on "
                "fill factor and impregnation, which no datasheet publishes"
            ),
            uncertainty_fraction=0.60,
            inputs={"area_m2": area_m2},
        )
    return out


def continuous_current_from_peak(
    *,
    peak_a: float,
    peak_duration_s: float,
    thermal_time_constant_s: float,
) -> Derived:
    """Continuous current implied by a time-limited peak rating.

    A rating of "31 A for 180 s" is a statement about heat, not about current:
    the winding reaches its limit in that time. Since rise follows
    ``1 - exp(-t/tau)`` and loss goes as current squared, the current that
    holds the same temperature forever is the peak scaled by the square root of
    the fraction of steady state the burst actually reached.

    This is the number the aerial records do not publish and the sizing loop
    reports as missing.
    """

    if peak_a <= 0 or peak_duration_s <= 0 or thermal_time_constant_s <= 0:
        raise DataError("peak, duration and time constant must be positive")
    reached = 1.0 - math.exp(-peak_duration_s / thermal_time_constant_s)
    return Derived(
        name="continuous_current_a", value=peak_a * math.sqrt(reached),
        unit="A", evidence="derived",
        basis=(
            f"peak {peak_a:.1f} A for {peak_duration_s:.0f} s reaches "
            f"{reached:.0%} of steady rise; I_cont = I_peak * sqrt(fraction)"
        ),
        uncertainty_fraction=0.25,
        inputs={"peak_a": peak_a, "peak_duration_s": peak_duration_s,
                "tau_s": thermal_time_constant_s},
    )


# ------------------------------------------------------------------ #
# Audit
# ------------------------------------------------------------------ #

#: What each verifier needs before it can run at all. Named so an agent can ask
#: "can this check execute" without executing it and reading a failure that
#: looks like a design problem but is a data problem.
VERIFIER_REQUIREMENTS: dict[str, list[str]] = {
    "check_actuator_thermal": [
        "torque_constant_nm_a", "resistance_ohm", "winding_to_housing_k_w",
        "housing_to_ambient_k_w", "winding_capacity_j_k", "housing_capacity_j_k",
    ],
    "solve_part_fea": ["youngs_modulus_pa"],
    "solve_part_modal": ["youngs_modulus_pa", "density_kg_m3"],
    "size_actuators": ["torque_constant_nm_a", "peak_current_a"],
    "check_power_architecture": ["voltage_v", "continuous_current_a"],
}


class DataGapReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verifier: str
    subject: str
    can_run: bool
    present: list[str] = Field(default_factory=list)
    derivable: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    note: str = ""


def audit_for_verifier(
    parameters: dict[str, Any], *, verifier: str, subject: str = "",
    derivable_from_geometry: bool = False,
) -> DataGapReport:
    """Whether a verifier can run on this component, and what is short.

    Three buckets rather than two. ``derivable`` is the useful one: a parameter
    absent from the record but reachable from what *is* there, which turns "this
    check cannot run" into "this check can run on estimated inputs, and here is
    which ones".
    """

    required = VERIFIER_REQUIREMENTS.get(verifier)
    if required is None:
        raise DataError(
            f"no requirement list for {verifier!r}; add one rather than "
            "assuming the check can run"
        )
    thermal = {
        "winding_to_housing_k_w", "housing_to_ambient_k_w",
        "winding_capacity_j_k", "housing_capacity_j_k",
    }
    present, derivable, missing = [], [], []
    for name in required:
        value = parameters.get(name)
        if value is not None and float(value) != 0.0:
            present.append(name)
        elif derivable_from_geometry and name in thermal:
            derivable.append(name)
        else:
            missing.append(name)
    return DataGapReport(
        verifier=verifier, subject=subject,
        can_run=not missing, present=present, derivable=derivable,
        missing=missing,
        note=(
            "derivable parameters would be estimated from mass and outline, "
            "and carry a stated uncertainty; missing ones have no defensible "
            "correlation and would have to be measured or found"
        ),
    )


def enrich_motor(record: dict[str, Any]) -> dict[str, Any]:
    """Fill a motor record's derivable thermal parameters, labelling each.

    Returns the original untouched alongside the additions, because a caller
    has to be able to tell which numbers came from a manufacturer and which
    came from this module — and merging them into one flat dict is exactly how
    that distinction gets lost.
    """

    mass = float(record.get("mass_kg") or 0.0)
    outline = record.get("bounding_box_m") or []
    if mass <= 0 or len(outline) < 3:
        return {
            "ok": False,
            "reason": "record has no mass or outline to derive from",
            "published": dict(record),
            "derived": {},
        }
    diameter = float(max(outline[0], outline[1]))
    length = float(outline[2])
    try:
        derived = motor_thermal_from_geometry(
            mass_kg=mass, diameter_m=diameter, length_m=length,
            published_continuous_w=record.get("continuous_dissipation_w"),
        )
    except DataError as exc:
        return {"ok": False, "reason": str(exc), "published": dict(record),
                "derived": {}}

    peak = record.get("peak_current_a")
    duration = record.get("peak_duration_s")
    if peak and duration:
        tau = (
            derived["winding_capacity_j_k"].value
            * derived["winding_to_housing_k_w"].value
        )
        derived["continuous_current_a"] = continuous_current_from_peak(
            peak_a=float(peak), peak_duration_s=float(duration),
            thermal_time_constant_s=tau,
        )

    return {
        "ok": True,
        "published": dict(record),
        "derived": {
            name: item.model_dump(mode="json") for name, item in derived.items()
        },
        "worst_uncertainty_fraction": round(
            max(item.uncertainty_fraction for item in derived.values()), 3
        ),
        "evidence": "estimated",
        "note": (
            "derived values are not manufacturer data and must not be recorded "
            "as measured; each carries the correlation it came from"
        ),
        "physical_validation": False,
    }
