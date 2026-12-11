"""Contact and joint non-linearity, by closed form rather than by solver.

"Contact FEA" names a solver: incremental loading, gap elements, friction
iteration, a mesh fine enough to resolve a pressure distribution. Franklin does
not have one and this module does not pretend to be one.

What it does is cover the contact problems a machine of this class actually
has, all of which have exact or well-established closed-form answers that a
nonlinear solver would be used to *confirm* rather than to discover:

**Hertzian contact.** Sphere on flat, sphere on sphere, cylinder on flat. The
pressure and the contact patch are exact for elastic bodies, and they are what
decides whether a ball brinells its race or a cam pits.

**Bolted-joint stiffness and separation.** A preloaded joint is the most common
non-linearity in any machine: it is stiff until the external load overcomes the
preload, then the stiffness collapses and the bolt sees the full alternating
load. The member stiffness follows from the Rötscher pressure cone, and the
separation load follows from the stiffness ratio. Getting this wrong is how
bolts fail in fatigue at a fraction of their static rating.

**Press fits.** Interference between a shaft and a hub is a thick-cylinder
problem with an exact Lamé solution, giving the pressure, the torque capacity
and the assembly force.

Where a solver is genuinely required — a gasket, a snap fit, a crash structure,
anything past yield — these functions say so instead of extrapolating. Every one
is elastic, isothermal, and frictionless unless a friction coefficient is passed
in.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

#: Elastic properties for the contact pairs that come up: modulus in Pa,
#: Poisson's ratio, and an allowable contact pressure before permanent
#: indentation.
CONTACT_MATERIALS: dict[str, tuple[float, float, float]] = {
    "bearing_steel": (207e9, 0.30, 4.2e9),
    "carbon_steel": (200e9, 0.29, 1.5e9),
    "stainless_steel": (193e9, 0.31, 1.1e9),
    "aluminium": (69e9, 0.33, 0.45e9),
    "bronze": (110e9, 0.34, 0.35e9),
    "nylon": (2.8e9, 0.40, 0.09e9),
    "ceramic_si3n4": (310e9, 0.27, 6.0e9),
}

ContactKind = Literal["sphere_flat", "sphere_sphere", "cylinder_flat"]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _effective_modulus(first: str, second: str) -> tuple[float, float]:
    """Reduced modulus for a contact pair, and the lower allowable pressure."""

    for name in (first, second):
        if name not in CONTACT_MATERIALS:
            raise ValueError(
                f"unknown contact material {name!r}; known: "
                f"{sorted(CONTACT_MATERIALS)}"
            )
    e1, v1, p1 = CONTACT_MATERIALS[first]
    e2, v2, p2 = CONTACT_MATERIALS[second]
    reduced = 1.0 / ((1.0 - v1**2) / e1 + (1.0 - v2**2) / e2)
    return reduced, min(p1, p2)


class HertzContact(BaseModel):
    """An elastic contact patch and the pressure in it."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    kind: ContactKind
    load_n: float
    patch_a_m: float
    patch_b_m: float
    max_pressure_pa: float
    approach_m: float
    allowable_pressure_pa: float

    @property
    def passed(self) -> bool:
        return self.max_pressure_pa <= self.allowable_pressure_pa

    @property
    def utilisation(self) -> float:
        return self.max_pressure_pa / max(self.allowable_pressure_pa, 1.0)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update({"passed": self.passed, "utilisation": self.utilisation})
        payload["not_included"] = [
            "friction and traction in the patch",
            "sub-surface shear, which is where rolling contact actually fails",
            "surface finish and lubricant film, which change the real contact",
            "any plasticity: exceeding the allowable means this model no "
            "longer applies, not that the number is the answer",
        ]
        return payload


def hertz_contact(
    *,
    subject: str,
    kind: ContactKind,
    load_n: float,
    radius_a_m: float,
    radius_b_m: float = 0.0,
    length_m: float = 0.0,
    material_a: str = "bearing_steel",
    material_b: str = "bearing_steel",
) -> HertzContact:
    """Contact patch and peak pressure for the standard Hertz geometries.

    ``sphere_flat`` and ``sphere_sphere`` give a circular patch;
    ``cylinder_flat`` gives a line contact and needs ``length_m``.
    """

    if load_n < 0 or radius_a_m <= 0:
        raise ValueError("load must be non-negative and radius positive")
    reduced, allowable = _effective_modulus(material_a, material_b)

    if kind == "sphere_sphere":
        if radius_b_m <= 0:
            raise ValueError("sphere_sphere needs a second positive radius")
        effective_r = 1.0 / (1.0 / radius_a_m + 1.0 / radius_b_m)
    elif kind == "sphere_flat":
        effective_r = radius_a_m
    elif kind == "cylinder_flat":
        if length_m <= 0:
            raise ValueError("cylinder_flat needs a positive contact length")
        effective_r = radius_a_m
    else:
        raise ValueError(f"unknown contact kind {kind!r}")

    if kind == "cylinder_flat":
        # Line contact: half-width b, pressure 2P / (pi b L).
        half_width = math.sqrt(
            2.0 * load_n * effective_r / (math.pi * length_m * reduced)
        )
        pressure = (
            2.0 * load_n / (math.pi * half_width * length_m)
            if half_width > 0
            else 0.0
        )
        return HertzContact(
            subject=subject, kind=kind, load_n=load_n,
            patch_a_m=half_width, patch_b_m=length_m,
            max_pressure_pa=pressure, approach_m=0.0,
            allowable_pressure_pa=allowable,
        )

    # Point contact: radius a = (3 P R / 4 E*)^(1/3), pressure 3P / (2 pi a^2).
    radius = (3.0 * load_n * effective_r / (4.0 * reduced)) ** (1.0 / 3.0)
    pressure = 3.0 * load_n / (2.0 * math.pi * radius**2) if radius > 0 else 0.0
    approach = radius**2 / effective_r
    return HertzContact(
        subject=subject, kind=kind, load_n=load_n,
        patch_a_m=radius, patch_b_m=radius,
        max_pressure_pa=pressure, approach_m=approach,
        allowable_pressure_pa=allowable,
    )


class BoltedJoint(BaseModel):
    """A preloaded joint, and the load at which it stops behaving like one."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    preload_n: float
    external_load_n: float
    bolt_stiffness_n_per_m: float
    member_stiffness_n_per_m: float

    @property
    def stiffness_ratio(self) -> float:
        """Fraction of external load the bolt takes while the joint is closed."""

        total = self.bolt_stiffness_n_per_m + self.member_stiffness_n_per_m
        return self.bolt_stiffness_n_per_m / max(total, 1e-9)

    @property
    def separation_load_n(self) -> float:
        """External load at which the members lift off.

        Past this the joint is no longer a joint: the bolt carries everything,
        its alternating stress jumps by the reciprocal of the stiffness ratio,
        and a bolt that was comfortable becomes a fatigue failure.
        """

        return self.preload_n / max(1.0 - self.stiffness_ratio, 1e-9)

    @property
    def bolt_load_n(self) -> float:
        if self.external_load_n >= self.separation_load_n:
            return self.external_load_n
        return self.preload_n + self.stiffness_ratio * self.external_load_n

    @property
    def separated(self) -> bool:
        return self.external_load_n >= self.separation_load_n

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "stiffness_ratio": self.stiffness_ratio,
                "separation_load_n": self.separation_load_n,
                "bolt_load_n": self.bolt_load_n,
                "separated": self.separated,
                "detail": (
                    "the joint has separated: the bolt now carries the whole "
                    "external load and its alternating stress has jumped by "
                    f"{1.0 / max(self.stiffness_ratio, 1e-9):.1f}x"
                    if self.separated
                    else
                    f"closed; the bolt sees {self.stiffness_ratio:.0%} of the "
                    "external load and separates at "
                    f"{self.separation_load_n:.0f} N"
                ),
            }
        )
        payload["not_included"] = [
            "preload scatter, which is large for torque-controlled assembly",
            "embedding and relaxation, which lose preload over the first cycles",
            "gasket or soft members, which need a solver rather than a cone",
        ]
        return payload


def bolted_joint(
    *,
    subject: str,
    bolt_diameter_m: float,
    grip_length_m: float,
    preload_n: float,
    external_load_n: float,
    bolt_modulus_pa: float = 200e9,
    member_modulus_pa: float = 69e9,
    cone_half_angle_deg: float = 30.0,
) -> BoltedJoint:
    """Bolt and member stiffness by the Rötscher pressure cone.

    The member stiffness is the awkward one and the reason people get joints
    wrong: load spreads into the members through a cone, so a thick grip is
    *less* stiff and takes a larger share of the external load away from the
    bolt. Assuming the members are rigid — which is the intuitive error —
    over-predicts bolt fatigue life by a wide margin.
    """

    if bolt_diameter_m <= 0 or grip_length_m <= 0:
        raise ValueError("bolt diameter and grip length must be positive")
    if preload_n < 0:
        raise ValueError("preload must be non-negative")

    area = math.pi * bolt_diameter_m**2 / 4.0
    bolt_stiffness = bolt_modulus_pa * area / grip_length_m

    # Rötscher cone, standard closed form for a symmetric joint.
    angle = math.radians(cone_half_angle_deg)
    tan_a = math.tan(angle)
    numerator = math.pi * member_modulus_pa * bolt_diameter_m * tan_a
    inner = (2.0 * grip_length_m * tan_a + 1.5 * bolt_diameter_m - bolt_diameter_m)
    outer = (2.0 * grip_length_m * tan_a + 1.5 * bolt_diameter_m + bolt_diameter_m)
    ratio = (inner * (1.5 * bolt_diameter_m + bolt_diameter_m)) / (
        outer * (1.5 * bolt_diameter_m - bolt_diameter_m)
    )
    member_stiffness = numerator / max(math.log(max(ratio, 1.0001)), 1e-6)

    return BoltedJoint(
        subject=subject,
        preload_n=preload_n,
        external_load_n=external_load_n,
        bolt_stiffness_n_per_m=bolt_stiffness,
        member_stiffness_n_per_m=member_stiffness,
    )


def press_fit(
    *,
    subject: str,
    interference_m: float,
    nominal_diameter_m: float,
    hub_outer_diameter_m: float,
    shaft_inner_diameter_m: float = 0.0,
    modulus_pa: float = 200e9,
    poisson: float = 0.29,
    friction: float = 0.15,
    engagement_length_m: float = 0.020,
) -> dict[str, Any]:
    """Interference-fit pressure, torque capacity and assembly force.

    Lamé thick-cylinder solution for like materials. The torque capacity is
    what the fit is usually *for*, and the assembly force is what decides
    whether it can be built without freezing the shaft.
    """

    if interference_m <= 0 or nominal_diameter_m <= 0:
        raise ValueError("interference and nominal diameter must be positive")
    if hub_outer_diameter_m <= nominal_diameter_m:
        raise ValueError("hub outer diameter must exceed the nominal diameter")

    d = nominal_diameter_m
    ratio_hub = (hub_outer_diameter_m / d) ** 2
    ratio_shaft = (shaft_inner_diameter_m / d) ** 2 if shaft_inner_diameter_m else 0.0

    # Pressure for like materials, hollow-or-solid shaft in a hollow hub.
    hub_term = (ratio_hub + 1.0) / (ratio_hub - 1.0) + poisson
    shaft_term = (1.0 + ratio_shaft) / (1.0 - ratio_shaft) - poisson
    pressure = (interference_m * modulus_pa) / (d * (hub_term + shaft_term))

    contact_area = math.pi * d * engagement_length_m
    axial_force = pressure * contact_area * friction
    torque = axial_force * d / 2.0

    payload = {
        "subject": subject,
        "interference_m": interference_m,
        "contact_pressure_pa": pressure,
        "torque_capacity_nm": torque,
        "assembly_force_n": axial_force,
        "hub_hoop_stress_pa": pressure * (ratio_hub + 1.0) / (ratio_hub - 1.0),
        "detail": (
            f"{interference_m * 1e6:.0f} um interference gives "
            f"{pressure / 1e6:.0f} MPa, holding {torque:.1f} N.m and needing "
            f"{axial_force / 1000:.1f} kN to press"
        ),
        "not_included": [
            "surface roughness, which loses a few micrometres of interference",
            "temperature: a fit assembled by heating changes with duty",
            "yielding of the hub, which this elastic solution cannot see",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


def solver_required(problem: str) -> dict[str, Any]:
    """Say plainly when a closed form will not do.

    Kept as a function rather than a comment so a caller asking for something
    outside these methods gets a named answer instead of a plausible number
    from the wrong model.
    """

    cases = {
        "gasket": "a gasket's stiffness is non-linear and load-history dependent",
        "snap_fit": "a snap fit is a large-deflection problem past the elastic range",
        "crash": "energy absorption needs plasticity and rate dependence",
        "thread_engagement": "thread load distribution needs a meshed contact model",
        "press_yield": "a press fit past hub yield is elastic-plastic",
    }
    return {
        "ok": False,
        "problem": problem,
        "detail": cases.get(
            problem, "this problem is outside the closed-form methods here"
        ),
        "needs": (
            "a nonlinear contact solver with incremental loading and friction "
            "iteration; Franklin has none, and extrapolating an elastic result "
            "into this regime would be a confident wrong answer"
        ),
    }


__all__ = [
    "CONTACT_MATERIALS",
    "BoltedJoint",
    "ContactKind",
    "HertzContact",
    "bolted_joint",
    "hertz_contact",
    "press_fit",
    "solver_required",
]
