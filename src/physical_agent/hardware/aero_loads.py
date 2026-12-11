"""Aerodynamic loads by drag build-up and momentum theory — not by CFD.

Computational fluid dynamics means solving the Navier-Stokes equations on a
mesh: a solver, a turbulence model, a meshing pipeline, and hours per case. That
is a project in its own right, Franklin does not have one, and nothing in this
module is a substitute for it.

What preliminary design actually uses — and has used for eighty years — is drag
build-up: sum a published drag coefficient times a reference area for every
component, correct for interference, and you have a number good to perhaps
twenty percent. That is enough to size a motor, choose a battery and decide
whether a machine holds station in wind, which are the decisions being made at
this stage. It is not enough to shape a fairing, and this module says so rather
than implying otherwise.

Three things it covers:

**Component drag build-up.** Published ``Cd`` for the shapes a multirotor is
made of, referenced to frontal area, with an interference allowance. Gives the
force and the power to hold position against wind.

**Rotor momentum theory** with a figure of merit. Induced velocity, induced
power and profile power from disc loading. The figure of merit is where the
honesty lives: ideal momentum theory over-predicts thrust per watt by nearly a
factor of two, and this repository has already been caught sizing a machine on
an optimistic efficiency.

**Rotor download.** A multirotor's own wake blows onto its airframe, and the
booms and body sitting in that column cost thrust that never reaches the
aircraft. Routinely five to ten percent and routinely forgotten.

Everything is incompressible, steady, and at low Reynolds number where the
coefficients hold. No separation prediction, no unsteady loads, no interaction
between rotors — the last of which is exactly what a real CFD run would be for.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Sea-level density, kg/m^3.
RHO_SEA_LEVEL = 1.225

#: Drag coefficients referenced to frontal area, for the shapes a multirotor is
#: actually made of. Subsonic, Reynolds numbers of 1e4 to 1e6.
DRAG_COEFFICIENTS: dict[str, float] = {
    "flat_plate_normal": 1.28,
    "circular_cylinder": 1.10,
    "square_section": 2.05,
    "streamlined_strut": 0.10,
    "sphere": 0.47,
    "hemisphere_open": 1.42,
    "faired_body": 0.16,
    "rectangular_box": 1.05,
    "open_frame": 1.60,
}

#: Extra drag from components disturbing each other's flow, as a fraction of
#: the summed component drag. Junctions and corners are where it comes from.
INTERFERENCE_FACTOR = 0.10

#: Figure of merit: real rotor thrust per unit power against the ideal. A good
#: large rotor reaches 0.75-0.80; a small one at low Reynolds number does not.
TYPICAL_FIGURE_OF_MERIT = 0.70


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class DragComponent(BaseModel):
    """One item contributing drag."""

    model_config = ConfigDict(extra="forbid")

    name: str
    shape: str
    frontal_area_m2: float
    count: int = 1

    @property
    def drag_coefficient(self) -> float:
        if self.shape not in DRAG_COEFFICIENTS:
            raise ValueError(
                f"unknown shape {self.shape!r}; known: {sorted(DRAG_COEFFICIENTS)}"
            )
        return DRAG_COEFFICIENTS[self.shape]

    @property
    def drag_area_m2(self) -> float:
        """``Cd * A``, the quantity that actually sums."""

        return self.drag_coefficient * self.frontal_area_m2 * self.count


class DragBuildUp(BaseModel):
    """Total drag, and what each component contributed."""

    model_config = ConfigDict(extra="forbid")

    airspeed_m_s: float
    air_density: float
    components: list[DragComponent] = Field(default_factory=list)
    interference_factor: float = INTERFERENCE_FACTOR

    @property
    def drag_area_m2(self) -> float:
        base = sum(item.drag_area_m2 for item in self.components)
        return base * (1.0 + self.interference_factor)

    @property
    def drag_n(self) -> float:
        return (
            0.5 * self.air_density * self.airspeed_m_s**2 * self.drag_area_m2
        )

    @property
    def dominant(self) -> str:
        if not self.components:
            return ""
        worst = max(self.components, key=lambda item: item.drag_area_m2)
        return worst.name

    def tilt_for_station_keeping_deg(self, weight_n: float) -> float:
        """Tilt needed to hold position in this wind.

        The number that decides whether a machine can work in the conditions:
        past about thirty degrees a multirotor is spending most of its thrust
        sideways and its endurance collapses.
        """

        if weight_n <= 0:
            raise ValueError("weight must be positive")
        return math.degrees(math.atan2(self.drag_n, weight_n))

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "drag_area_m2": self.drag_area_m2,
                "drag_n": self.drag_n,
                "dominant_component": self.dominant,
                "breakdown": [
                    {
                        "name": item.name,
                        "shape": item.shape,
                        "drag_area_m2": item.drag_area_m2,
                        "share": (
                            item.drag_area_m2
                            / max(sum(c.drag_area_m2 for c in self.components), 1e-9)
                        ),
                    }
                    for item in sorted(
                        self.components, key=lambda i: -i.drag_area_m2
                    )
                ],
            }
        )
        payload["not_included"] = [
            "this is drag build-up, not CFD: no flow is solved, nothing is "
            "meshed, and no separation or wake is predicted",
            "rotor-airframe and rotor-rotor interaction",
            "unsteady and gust loads; this is a steady equilibrium",
            "angle of attack: coefficients are for flow normal to the frontal "
            "area, so a tilted machine presents a different one",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def drag_build_up(
    components: list[DragComponent],
    *,
    airspeed_m_s: float,
    air_density: float = RHO_SEA_LEVEL,
    interference_factor: float = INTERFERENCE_FACTOR,
) -> DragBuildUp:
    """Sum component drag areas and get the force at an airspeed."""

    if airspeed_m_s < 0 or air_density <= 0:
        raise ValueError("airspeed must be non-negative and density positive")
    for item in components:
        # Touch the property so an unknown shape fails here, with the name of
        # the component that caused it, rather than deep in a sum.
        _ = item.drag_coefficient
    return DragBuildUp(
        airspeed_m_s=airspeed_m_s,
        air_density=air_density,
        components=list(components),
        interference_factor=interference_factor,
    )


class RotorPerformance(BaseModel):
    """Momentum-theory rotor performance with a figure of merit."""

    model_config = ConfigDict(extra="forbid")

    thrust_n: float
    diameter_m: float
    air_density: float
    figure_of_merit: float
    disc_loading_pa: float
    induced_velocity_m_s: float
    ideal_power_w: float
    actual_power_w: float

    @property
    def thrust_per_watt_g_per_w(self) -> float:
        """Grams of thrust per watt — how the trade is actually quoted."""

        grams = self.thrust_n / 9.80665 * 1000.0
        return grams / max(self.actual_power_w, 1e-9)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["thrust_per_watt_g_per_w"] = self.thrust_per_watt_g_per_w
        payload["not_included"] = [
            "blade element effects: no aerofoil, no twist, no stall",
            "tip losses beyond what the figure of merit absorbs",
            "ground effect, and descent through the machine's own wake",
        ]
        return payload


def rotor_performance(
    *,
    thrust_n: float,
    diameter_m: float,
    air_density: float = RHO_SEA_LEVEL,
    figure_of_merit: float = TYPICAL_FIGURE_OF_MERIT,
) -> RotorPerformance:
    """Induced velocity and power for one rotor.

    Ideal power is ``T * sqrt(T / (2 rho A))``. Dividing by a figure of merit
    is what turns it into a number anybody should size a battery from: ideal
    momentum theory over-predicts thrust per watt by close to a factor of two,
    and taking it at face value is how a design ends up with an endurance it
    cannot achieve.
    """

    if thrust_n < 0 or diameter_m <= 0:
        raise ValueError("thrust must be non-negative and diameter positive")
    if not 0.0 < figure_of_merit <= 1.0:
        raise ValueError("figure of merit is a fraction in (0, 1]")

    area = math.pi * (diameter_m / 2.0) ** 2
    disc_loading = thrust_n / area
    induced = math.sqrt(disc_loading / (2.0 * air_density))
    ideal = thrust_n * induced
    return RotorPerformance(
        thrust_n=thrust_n,
        diameter_m=diameter_m,
        air_density=air_density,
        figure_of_merit=figure_of_merit,
        disc_loading_pa=disc_loading,
        induced_velocity_m_s=induced,
        ideal_power_w=ideal,
        actual_power_w=ideal / figure_of_merit,
    )


def rotor_download(
    *,
    rotor_diameter_m: float,
    blocked_area_m2: float,
    rotor_count: int = 4,
    drag_coefficient: float = 1.10,
) -> dict[str, Any]:
    """Thrust lost to the airframe sitting in the rotor wake.

    A multirotor blows its own downwash onto its booms and body. The wake
    accelerates to twice the induced velocity below the disc, so the dynamic
    pressure there is four times what the disc sees, and a boom that looks
    slender costs real thrust. Five to ten percent is normal and it is normally
    left out of a hover calculation entirely.
    """

    if rotor_diameter_m <= 0 or blocked_area_m2 < 0:
        raise ValueError("diameter must be positive and blocked area non-negative")

    disc_area = math.pi * (rotor_diameter_m / 2.0) ** 2 * max(rotor_count, 1)
    blockage = blocked_area_m2 / max(disc_area, 1e-9)

    # Derived rather than asserted, because asserting it got the factor wrong.
    # Rotor thrust by momentum theory is ``T = 2 rho A v_i^2``. Download on an
    # obstruction in the wake is ``D = Cd * A_b * 0.5 rho v^2``. Their ratio is
    #
    #     D/T = Cd * (A_b / A) * (v / v_i)^2 / 4
    #
    # In the fully developed wake ``v = 2 v_i``, so the bracket is 1 and the
    # fraction is simply ``Cd * blockage``. An earlier form multiplied by two
    # on top of that and reported 21% for an airframe whose real download is
    # about 10% — double the worst case, for a quantity whose whole point is
    # that it is a small correction people forget.
    velocity_ratio = 2.0
    download_fraction = min(
        0.5, drag_coefficient * blockage * velocity_ratio**2 / 4.0
    )

    payload = {
        "rotor_diameter_m": rotor_diameter_m,
        "rotor_count": rotor_count,
        "disc_area_m2": disc_area,
        "blocked_area_m2": blocked_area_m2,
        "blockage_fraction": blockage,
        "download_fraction": download_fraction,
        "wake_velocity_ratio": velocity_ratio,
        "detail": (
            f"{blockage:.1%} of the disc area is blocked, costing about "
            f"{download_fraction:.1%} of thrust to download — thrust the "
            "aircraft pays for and never receives"
        ),
        "not_included": [
            "wake contraction and the real velocity profile",
            "where the airframe sits under the disc, which matters as much as "
            "how much of it there is",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


def cfd_required(question: str) -> dict[str, Any]:
    """Name the questions drag build-up cannot answer.

    Here so that asking for something outside these methods returns a refusal
    with a reason, rather than a plausible number from a model that does not
    apply.
    """

    cases = {
        "fairing_shape": "shaping a fairing needs the pressure distribution",
        "separation": "where flow separates is what a solver is for",
        "rotor_interaction": "rotor-rotor and rotor-airframe wake interaction",
        "cooling_flow": "internal flow and heat transfer through an enclosure",
        "gust_response": "unsteady loads need a time-accurate solution",
    }
    return {
        "ok": False,
        "question": question,
        "detail": cases.get(
            question, "this is outside a drag build-up's reach"
        ),
        "needs": (
            "a Navier-Stokes solver with a mesh and a turbulence model. "
            "Franklin has none; a build-up result extrapolated into this "
            "question would be a confident wrong answer"
        ),
    }


def multirotor_drag_components(
    *,
    body_frontal_m2: float,
    boom_diameter_m: float,
    boom_length_m: float,
    boom_count: int = 4,
    leg_frontal_m2: float = 0.0,
    body_shape: str = "faired_body",
) -> list[DragComponent]:
    """The usual drag items for a multirotor, ready to sum."""

    items = [
        DragComponent(name="body", shape=body_shape, frontal_area_m2=body_frontal_m2),
        DragComponent(
            name="booms",
            shape="circular_cylinder",
            frontal_area_m2=boom_diameter_m * boom_length_m,
            count=boom_count,
        ),
    ]
    if leg_frontal_m2 > 0:
        items.append(
            DragComponent(
                name="landing gear",
                shape="circular_cylinder",
                frontal_area_m2=leg_frontal_m2,
            )
        )
    return items


__all__ = [
    "DRAG_COEFFICIENTS",
    "INTERFERENCE_FACTOR",
    "RHO_SEA_LEVEL",
    "TYPICAL_FIGURE_OF_MERIT",
    "DragBuildUp",
    "DragComponent",
    "RotorPerformance",
    "cfd_required",
    "drag_build_up",
    "multirotor_drag_components",
    "rotor_download",
    "rotor_performance",
]
