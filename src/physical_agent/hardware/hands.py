"""Hands: tendon routing, underactuation, and what a grasp can actually hold.

A humanoid is mostly defined by its hands, and they were entirely absent — not
because a finger is a hard part to draw, but because a hand is a different
discipline. It is the one place in a robot where you deliberately have fewer
actuators than joints, where the transmission is a tendon that can only pull,
and where the specification is not a torque but whether an object stays put when
you tilt it.

Four calculations, each the one that decides a hand design:

**Tendon capstan.** A tendon routed around a pulley loses force to friction as
``T_out = T_in·e^(−µθ)``, and the wrap angles add up fast in a finger. Routing a
tendon through three 90° turns at µ=0.2 costs a third of the force before it
reaches the joint, and a hand designed on the actuator's rating alone comes out
a third weak.

**Underactuation.** One motor driving several joints through a differential
means the finger *conforms* to the object rather than being posed. The
distribution of force between phalanges is set by the pulley radii, not by the
controller, and getting that ratio wrong gives a finger that grips with its tip
and never closes, or closes and never grips.

**Grasp quality.** Whether a set of contacts can resist an arbitrary wrench is
the question, and it has a real answer: the grasp matrix's smallest singular
value, with contacts held inside their friction cones. A grasp that cannot
resist gravity in one direction is not a grasp, however tidy it looks.

**Slip.** The pinch force needed to hold an object is ``mg/(2µ)`` for two
opposed fingers, and that is before any acceleration. A hand that is sized for
the weight of the object drops it as soon as the arm moves.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

GRAVITY = 9.80665

#: Coulomb friction between a fingertip material and a typical object. Declared
#: class figures — a real number comes from a pull test on the actual pad.
FINGERTIP_FRICTION: dict[str, float] = {
    "bare_aluminium": 0.35,
    "abs_printed": 0.45,
    "tpu_printed": 0.75,
    "silicone_pad": 1.10,
    "nitrile_pad": 0.90,
    "gecko_adhesive": 1.60,
}


class TendonRoute(BaseModel):
    """A tendon path, as the wraps it makes on the way to the joint."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Wrap angles in radians at each pulley or sheath bend, in order.
    wrap_angles_rad: list[float] = Field(default_factory=list)
    #: Coulomb friction between tendon and pulley or sheath.
    friction: float = 0.2
    #: Moment arm at the joint the tendon drives, metres.
    moment_arm_m: float = 0.008
    #: Tendon breaking strength, newtons.
    breaking_force_n: float = 400.0
    #: Working fraction of breaking strength. Tendons fatigue at bends.
    working_fraction: float = 0.25


def capstan_efficiency(route: TendonRoute | dict[str, Any]) -> dict[str, Any]:
    """Force that survives the routing, by the capstan equation.

    ``T_out = T_in·e^(−µθ)`` compounds over every wrap, which is why a tendon
    hand loses more to routing than designers expect and why sheathed routes are
    so much worse than pulleys.
    """

    resolved = (
        route if isinstance(route, TendonRoute) else TendonRoute.model_validate(route)
    )
    total_wrap = sum(abs(value) for value in resolved.wrap_angles_rad)
    efficiency = math.exp(-resolved.friction * total_wrap)
    working = resolved.breaking_force_n * resolved.working_fraction
    return {
        "route": resolved.id,
        "total_wrap_rad": round(total_wrap, 5),
        "total_wrap_deg": round(math.degrees(total_wrap), 2),
        "friction": resolved.friction,
        "efficiency": round(efficiency, 5),
        "loss_fraction": round(1.0 - efficiency, 5),
        "working_tension_n": round(working, 3),
        "delivered_tension_n": round(working * efficiency, 3),
        "joint_torque_nm": round(working * efficiency * resolved.moment_arm_m, 5),
        "detail": (
            f"{math.degrees(total_wrap):.0f}° of total wrap at µ="
            f"{resolved.friction:g} delivers {efficiency:.0%} of the tension; "
            f"{working:.0f} N in becomes {working * efficiency:.0f} N at the joint"
        ),
        "note": (
            "a tendon only pulls, so an antagonist or a return spring is "
            "required for the other direction and its force subtracts from "
            "the useful output"
        ),
    }


class FingerLinkage(BaseModel):
    """One phalanx in an underactuated finger."""

    model_config = ConfigDict(extra="forbid")

    id: str
    length_m: float
    #: Pulley radius this phalanx's tendon runs on, metres. The *ratio* between
    #: phalanges sets how force distributes when the finger conforms.
    pulley_radius_m: float
    #: Return spring torque that opens this joint, N·m.
    return_spring_nm: float = 0.02


def underactuated_distribution(
    links: list[FingerLinkage] | list[dict[str, Any]], tendon_tension_n: float
) -> dict[str, Any]:
    """How one tendon's pull divides between the phalanges of a finger.

    In a conforming finger the contact force at each phalanx is set by its
    pulley radius, not commanded. A distribution that puts almost everything on
    the distal link gives a finger that pinches with its tip and never wraps;
    one that puts it all proximal gives a finger that wraps and cannot pinch.
    """

    resolved = [
        item if isinstance(item, FingerLinkage) else FingerLinkage.model_validate(item)
        for item in links
    ]
    if not resolved:
        raise ValueError("a finger has at least one phalanx")
    if tendon_tension_n <= 0:
        raise ValueError("tendon tension must be positive; a tendon only pulls")

    rows: list[dict[str, Any]] = []
    for link in resolved:
        torque = tendon_tension_n * link.pulley_radius_m - link.return_spring_nm
        force = torque / link.length_m if link.length_m > 0 else 0.0
        rows.append(
            {
                "link": link.id,
                "pulley_radius_m": link.pulley_radius_m,
                "joint_torque_nm": round(torque, 5),
                "contact_force_n": round(max(force, 0.0), 4),
                "closes": torque > 0.0,
            }
        )
    total = sum(item["contact_force_n"] for item in rows)
    for row in rows:
        row["force_fraction"] = round(row["contact_force_n"] / total, 4) if total else 0.0

    stalled = [item for item in rows if not item["closes"]]
    spread = (
        max(item["force_fraction"] for item in rows)
        - min(item["force_fraction"] for item in rows)
        if rows
        else 0.0
    )
    return {
        "tendon_tension_n": tendon_tension_n,
        "links": rows,
        "total_contact_force_n": round(total, 4),
        "force_spread": round(spread, 4),
        "ok": not stalled,
        "detail": (
            f"{len(rows)} phalanges share {total:.1f} N"
            + (
                f"; {', '.join(item['link'] for item in stalled)} cannot "
                "overcome its return spring at this tension and will not close"
                if stalled
                else ""
            )
        ),
        "note": (
            "an underactuated finger conforms rather than poses: the force "
            "split is a property of the pulley radii and cannot be changed by "
            "the controller"
        ),
    }


class GraspContact(BaseModel):
    """One fingertip on an object."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Contact position relative to the object's centre of mass, metres.
    position_m: tuple[float, float, float]
    #: Inward surface normal at the contact.
    normal: tuple[float, float, float]
    friction: float = 0.75
    #: The largest normal force this finger can apply.
    maximum_normal_force_n: float = 20.0


def grasp_quality(
    contacts: list[GraspContact] | list[dict[str, Any]], *, rays: int = 6
) -> dict[str, Any]:
    """Can this set of contacts resist a wrench from any direction?

    The grasp matrix maps contact forces to the wrench on the object. Its
    smallest singular value is the worst-case direction: how much force the
    fingers must apply to resist a unit wrench pushed the least favourable way.
    Zero means there is a direction the grasp cannot resist at all, and the
    object rotates or slides out however hard the fingers squeeze.

    Forces are parameterised in linearised friction cones, so only grasps that
    stay inside their friction are considered — the usual mistake is to compute
    a quality figure that assumes fingers can pull.
    """

    from .wbc import friction_basis

    resolved = [
        item if isinstance(item, GraspContact) else GraspContact.model_validate(item)
        for item in contacts
    ]
    if len(resolved) < 2:
        return {
            "contact_count": len(resolved),
            "force_closure": False,
            "quality": 0.0,
            "detail": (
                "a single contact cannot resist a wrench in every direction; "
                "at least two opposed contacts are needed for force closure"
            ),
        }

    columns: list[np.ndarray] = []
    for contact in resolved:
        basis = friction_basis(
            np.asarray(contact.normal, dtype=float), contact.friction, rays
        )
        lever = np.asarray(contact.position_m, dtype=float)
        for index in range(basis.shape[1]):
            force = basis[:, index]
            columns.append(np.concatenate([force, np.cross(lever, force)]))
    matrix = np.column_stack(columns)

    singular = np.linalg.svd(matrix, compute_uv=False)
    smallest = float(singular[-1]) if len(singular) >= 6 else 0.0
    largest = float(singular[0])
    # Force closure needs the cone generators to positively span all six
    # dimensions; a rank-deficient grasp matrix is a grasp with a free direction.
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-9))
    closure = rank == 6 and smallest > 1e-9

    return {
        "contact_count": len(resolved),
        "generator_count": matrix.shape[1],
        "rank": rank,
        "force_closure": closure,
        "quality": round(smallest, 6),
        "isotropy": round(smallest / largest, 6) if largest > 0 else 0.0,
        "singular_values": [round(float(value), 6) for value in singular],
        "detail": (
            f"the worst direction needs {1.0 / smallest:.1f}x the force of the "
            f"best; the grasp spans all six wrench dimensions"
            if closure
            else f"rank {rank} of 6: there is a wrench direction this grasp "
            "cannot resist at any finger force, so the object will move"
        ),
        "method": "smallest singular value of the friction-cone grasp matrix",
        "not_included": [
            "rolling and sliding contact kinematics",
            "object deformation and the contact patch it creates",
            "finger joint limits and reachability of these contacts",
        ],
    }


def pinch_force_required(
    *,
    object_mass_kg: float,
    friction: float,
    acceleration_m_s2: float = 0.0,
    safety_factor: float = 2.0,
    contacts: int = 2,
) -> dict[str, Any]:
    """The squeeze needed to hold an object, including while the arm moves.

    ``F = m(g + a)/(nµ)`` times a safety factor. The acceleration term is the
    one that gets left out: a hand sized to hold a mass at rest drops it as soon
    as the arm accelerates, and an arm that does not accelerate is not much of
    an arm.
    """

    if object_mass_kg <= 0 or friction <= 0 or contacts < 1:
        raise ValueError("mass, friction and contact count must be positive")
    load = object_mass_kg * (GRAVITY + acceleration_m_s2)
    required = load / (contacts * friction) * safety_factor
    static = object_mass_kg * GRAVITY / (contacts * friction) * safety_factor
    return {
        "object_mass_kg": object_mass_kg,
        "friction": friction,
        "acceleration_m_s2": acceleration_m_s2,
        "contacts": contacts,
        "safety_factor": safety_factor,
        "required_normal_force_n": round(required, 3),
        "static_only_force_n": round(static, 3),
        "acceleration_penalty": round(required / static, 3) if static > 0 else None,
        "detail": (
            f"{required:.1f} N per fingertip to hold {object_mass_kg:.2f} kg at "
            f"{acceleration_m_s2:.1f} m/s²"
            + (
                f" — {required / static:.1f}x what holding it still would need"
                if acceleration_m_s2 > 0
                else ""
            )
        ),
        "note": (
            "friction is a declared class figure for the pad material; a real "
            "coefficient comes from a pull test against the actual object"
        ),
    }


@gated("hands.analyse_hand")
def analyse_hand(
    *,
    routes: list[TendonRoute] | list[dict[str, Any]],
    finger: list[FingerLinkage] | list[dict[str, Any]],
    contacts: list[GraspContact] | list[dict[str, Any]],
    object_mass_kg: float = 0.5,
    pad: str = "silicone_pad",
    acceleration_m_s2: float = 5.0,
) -> dict[str, Any]:
    """Whether a hand can pick the thing up, end to end."""

    friction = FINGERTIP_FRICTION.get(pad)
    if friction is None:
        raise ValueError(
            f"unknown pad {pad!r}; known: {sorted(FINGERTIP_FRICTION)}"
        )
    capstans = [capstan_efficiency(item) for item in routes]
    delivered = min(
        (item["delivered_tension_n"] for item in capstans), default=0.0
    )
    distribution = underactuated_distribution(finger, max(delivered, 1e-6))
    quality = grasp_quality(contacts)
    needed = pinch_force_required(
        object_mass_kg=object_mass_kg,
        friction=friction,
        acceleration_m_s2=acceleration_m_s2,
    )

    available = distribution["total_contact_force_n"]
    strong_enough = available >= needed["required_normal_force_n"]
    ok = strong_enough and quality["force_closure"] and distribution["ok"]

    payload: dict[str, Any] = {
        "schema": "franklin.hand.v1",
        "ok": ok,
        "pad": pad,
        "fingertip_friction": friction,
        "tendon_routes": capstans,
        "delivered_tension_n": round(delivered, 3),
        "finger_distribution": distribution,
        "grasp": quality,
        "pinch_requirement": needed,
        "available_force_n": round(available, 3),
        "force_margin": (
            round(available / needed["required_normal_force_n"], 3)
            if needed["required_normal_force_n"] > 0
            else None
        ),
        "detail": (
            f"delivers {available:.1f} N against {needed['required_normal_force_n']:.1f} N "
            f"needed to hold {object_mass_kg:.2f} kg at "
            f"{acceleration_m_s2:.0f} m/s²"
            + ("" if strong_enough else " — not enough squeeze")
            + ("" if quality["force_closure"] else "; and the grasp is not force closed")
        ),
        "not_included": [
            "tactile sensing and slip detection, without which the hand cannot "
            "know it is dropping something",
            "finger kinematics and whether these contacts are reachable",
            "tendon fatigue at the pulleys, which is how tendon hands fail",
            "thermal limits of a motor holding a grip for a long time",
        ],
        "scope": (
            "a static grasp analysis with declared friction. It says whether "
            "the hand has the force and the closure to hold an object, not "
            "that it can find or approach one."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "FINGERTIP_FRICTION",
    "GRAVITY",
    "FingerLinkage",
    "GraspContact",
    "TendonRoute",
    "analyse_hand",
    "capstan_efficiency",
    "grasp_quality",
    "pinch_force_required",
    "underactuated_distribution",
]
