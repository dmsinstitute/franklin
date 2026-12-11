"""Bearings as selectable components, sized against the load at their joint.

The catalogue knew a 6001-2RS was 12 mm bore, 28 mm outside, 8 mm wide, and
nothing else. That is enough to draw one and not enough to choose one: the
question a designer actually has is "will this carry my knee", and bore
diameter does not answer it. Every bearing in a Franklin design was therefore
selected by whichever designation the author happened to type.

This module adds the two numbers that decide the answer, and the calculation
that uses them:

``C`` — basic dynamic load rating (N)
    The load at which the bearing reaches one million revolutions of L10 life.
    It is the number that sets *life*, and it only means anything with a duty
    cycle attached.

``C₀`` — basic static load rating (N)
    The load at which a raceway takes a permanent indentation of 1/10000 of the
    rolling-element diameter. It is the number that sets *survival*, and for a
    robot joint that mostly holds position and occasionally gets hit, it is
    usually the binding one.

Loads come from the design, not from the author: :func:`measure_joint_loads`
walks the mate tree, weighs each joint's supported subtree, and resolves the
weight into a radial force, an axial force, and an overturning moment about the
joint's own axis. That moment is the load that kills an undersized bearing in a
legged robot, and it is invisible if you only ever compare bore diameters.

A deep-groove ball bearing has no published moment rating because it is not
meant to take one — a single one on its own is a poor choice for a cantilevered
joint at any size. Rather than silently computing an equivalent load for it,
this says so, and points at the crossed-roller and paired angular-contact
arrangements that do carry moment.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

GRAVITY = 9.80665

BearingKind = Literal[
    "deep_groove_ball", "angular_contact", "crossed_roller", "thrust_ball", "plain"
]


class BearingRating(BaseModel):
    """Load capacity for one bearing designation."""

    model_config = ConfigDict(extra="forbid")

    designation: str
    kind: BearingKind
    bore_m: float
    outer_m: float
    width_m: float
    #: Basic dynamic load rating, N. Sets L10 life.
    dynamic_c_n: float
    #: Basic static load rating, N. Sets permanent-deformation survival.
    static_c0_n: float
    #: Moment capacity, N·m. Present only for arrangements meant to take one.
    moment_c_nm: float | None = None
    limiting_speed_rpm: float = 0.0
    #: Life exponent: 3 for ball, 10/3 for roller (ISO 281).
    life_exponent: float = 3.0
    #: Whether a single unit locates axially in both directions.
    locates_axially: bool = True
    note: str = ""

    @property
    def carries_moment(self) -> bool:
        return self.moment_c_nm is not None


def _b(
    designation: str,
    kind: BearingKind,
    bore_mm: float,
    outer_mm: float,
    width_mm: float,
    c_n: float,
    c0_n: float,
    *,
    moment_nm: float | None = None,
    speed_rpm: float = 0.0,
    exponent: float = 3.0,
    locates: bool = True,
    note: str = "",
) -> BearingRating:
    return BearingRating(
        designation=designation,
        kind=kind,
        bore_m=bore_mm / 1000.0,
        outer_m=outer_mm / 1000.0,
        width_m=width_mm / 1000.0,
        dynamic_c_n=c_n,
        static_c0_n=c0_n,
        moment_c_nm=moment_nm,
        limiting_speed_rpm=speed_rpm,
        life_exponent=exponent,
        locates_axially=locates,
        note=note,
    )


#: Load ratings for the bearings Franklin can place. Values are representative
#: catalogue figures for the standard series; a specific manufacturer's part
#: will differ by a few percent and its datasheet is the authority.
BEARING_RATINGS: dict[str, BearingRating] = {
    item.designation: item
    for item in (
        # -- deep-groove ball, 6000 series ------------------------------- #
        _b("623-2RS", "deep_groove_ball", 3, 10, 4, 590, 180, speed_rpm=60000,
           note="a deep-groove ball bearing alone does not carry moment"),
        _b("625-2RS", "deep_groove_ball", 5, 16, 5, 1330, 500, speed_rpm=40000),
        _b("608-2RS", "deep_groove_ball", 8, 22, 7, 3350, 1370, speed_rpm=32000),
        _b("6000-2RS", "deep_groove_ball", 10, 26, 8, 4550, 1960, speed_rpm=28000),
        _b("6001-2RS", "deep_groove_ball", 12, 28, 8, 5100, 2360, speed_rpm=26000),
        _b("6002-2RS", "deep_groove_ball", 15, 32, 9, 5590, 2800, speed_rpm=24000),
        _b("6003-2RS", "deep_groove_ball", 17, 35, 10, 6050, 3250, speed_rpm=22000),
        _b("6004-2RS", "deep_groove_ball", 20, 42, 12, 9360, 5000, speed_rpm=19000),
        _b("6005-2RS", "deep_groove_ball", 25, 47, 12, 10100, 5850, speed_rpm=17000),
        _b("6006-2RS", "deep_groove_ball", 30, 55, 13, 13300, 8300, speed_rpm=14000),
        _b("6007-2RS", "deep_groove_ball", 35, 62, 14, 16000, 10200, speed_rpm=12000),
        _b("6008-2RS", "deep_groove_ball", 40, 68, 15, 17000, 11600, speed_rpm=11000),
        # -- angular contact, 7200 B series ------------------------------ #
        # Paired back to back, an angular-contact set takes a real overturning
        # moment; the moment figure here is for that pairing at the listed
        # width, not for a single bearing.
        _b("7200B", "angular_contact", 10, 30, 9, 6890, 3400, moment_nm=18.0,
           speed_rpm=22000, note="moment rating assumes a back-to-back pair"),
        _b("7201B", "angular_contact", 12, 32, 10, 7930, 4150, moment_nm=24.0,
           speed_rpm=20000, note="moment rating assumes a back-to-back pair"),
        _b("7202B", "angular_contact", 15, 35, 11, 8580, 4750, moment_nm=31.0,
           speed_rpm=18000, note="moment rating assumes a back-to-back pair"),
        _b("7203B", "angular_contact", 17, 40, 12, 11400, 6300, moment_nm=46.0,
           speed_rpm=16000, note="moment rating assumes a back-to-back pair"),
        _b("7204B", "angular_contact", 20, 47, 14, 14600, 8300, moment_nm=72.0,
           speed_rpm=14000, note="moment rating assumes a back-to-back pair"),
        _b("7205B", "angular_contact", 25, 52, 15, 16800, 10200, moment_nm=98.0,
           speed_rpm=12000, note="moment rating assumes a back-to-back pair"),
        # -- crossed roller ---------------------------------------------- #
        # One bearing that takes radial, axial and moment load at once, which
        # is why it is the standard robot-joint bearing despite the cost.
        _b("CRB3010", "crossed_roller", 30, 55, 10, 9800, 14700, moment_nm=118.0,
           speed_rpm=400, exponent=10.0 / 3.0),
        _b("CRB4010", "crossed_roller", 40, 65, 10, 10800, 17600, moment_nm=186.0,
           speed_rpm=350, exponent=10.0 / 3.0),
        _b("CRB5013", "crossed_roller", 50, 80, 13, 17200, 28400, moment_nm=372.0,
           speed_rpm=300, exponent=10.0 / 3.0),
        _b("CRB7013", "crossed_roller", 70, 100, 13, 19600, 35300, moment_nm=598.0,
           speed_rpm=250, exponent=10.0 / 3.0),
        _b("CRB9016", "crossed_roller", 90, 130, 16, 30400, 55900, moment_nm=1180.0,
           speed_rpm=200, exponent=10.0 / 3.0),
        _b("CRB11020", "crossed_roller", 110, 160, 20, 45100, 84300, moment_nm=2160.0,
           speed_rpm=160, exponent=10.0 / 3.0),
        # -- thrust ------------------------------------------------------- #
        _b("51102", "thrust_ball", 15, 28, 9, 12700, 21200, speed_rpm=4800,
           locates=False, note="axial only; carries no radial load at all"),
        _b("51104", "thrust_ball", 20, 35, 10, 16600, 30000, speed_rpm=3800,
           locates=False, note="axial only; carries no radial load at all"),
    )
}

#: Static safety factor. 2.0 is the usual figure for a joint that is expected
#: to take shock — which every legged robot joint is.
DEFAULT_STATIC_SAFETY = 2.0

#: Target L10 life in millions of revolutions, for a machine expected to run.
DEFAULT_LIFE_MREV = 100.0


class JointBearingLoad(BaseModel):
    """The load one joint's bearing has to carry, measured from the design."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    parent: str
    #: Mass of everything the joint carries, kg.
    supported_mass_kg: float
    #: Distance from the joint axis to the supported centre of mass, m.
    moment_arm_m: float
    #: Weight resolved perpendicular to the joint axis, N.
    radial_force_n: float
    #: Weight resolved along the joint axis, N.
    axial_force_n: float
    #: Overturning moment about the joint's own axis, N·m.
    moment_nm: float
    #: Pose the load was measured at. Static: no acceleration is included.
    pose: dict[str, float] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@gated("bearings.measure_joint_loads")
def measure_joint_loads(
    assembly: Assembly,
    *,
    poses: dict[str, float] | None = None,
    gravity: tuple[float, float, float] = (0.0, 0.0, -GRAVITY),
) -> list[JointBearingLoad]:
    """What each movable joint's bearing carries, from geometry and mass.

    Static only: this is the weight of the supported subtree at one pose, with
    no inertial term. A machine that accelerates hard sees more, and a leg that
    lands sees very much more — which is what the static safety factor in
    :func:`select_bearing` is for, and why the report says so rather than
    implying the number is the whole story.
    """

    placements = assembly.solve(poses)
    children: dict[str, list[str]] = {}
    for mate in assembly.tree_mates():
        children.setdefault(mate.parent, []).append(mate.child)

    def descendants(root: str) -> list[str]:
        out: list[str] = []
        stack = [root]
        seen = {root}
        while stack:
            node = stack.pop()
            out.append(node)
            for child in children.get(node, []):
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return out

    gravity_vector = np.asarray(gravity, dtype=float)
    loads: list[JointBearingLoad] = []
    for mate in assembly.tree_mates():
        if mate.joint == "fixed":
            continue
        members = descendants(mate.child)
        total = 0.0
        weighted = np.zeros(3)
        for member in members:
            instance = assembly.instance(member)
            mass = instance.part.estimated_mass_kg()
            if mass is None:
                continue
            low, high = (
                instance.part.collision_mesh()
                .transformed(placements[member])
                .bounds()
            )
            centre = (np.asarray(low) + np.asarray(high)) / 2.0
            weighted += centre * mass
            total += mass
        if total <= 0.0:
            continue
        centroid = weighted / total

        parent_matrix = placements[mate.parent].matrix
        port = assembly.instance(mate.parent).part.port(mate.parent_port)
        site = parent_matrix @ port.transform.matrix
        origin = site[:3, 3]
        axis = site[:3, 2]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

        force = gravity_vector * total
        axial = float(np.dot(force, axis))
        radial_vector = force - axial * axis
        radial = float(np.linalg.norm(radial_vector))

        offset = centroid - origin
        # Only the component perpendicular to the axis produces an overturning
        # moment about it; the parallel part is carried in pure axial load.
        lever = offset - float(np.dot(offset, axis)) * axis
        moment = float(np.linalg.norm(np.cross(offset, force)))

        loads.append(
            JointBearingLoad(
                joint=mate.child,
                parent=mate.parent,
                supported_mass_kg=round(total, 6),
                moment_arm_m=round(float(np.linalg.norm(lever)), 6),
                radial_force_n=round(radial, 4),
                axial_force_n=round(abs(axial), 4),
                moment_nm=round(moment, 4),
                pose=dict(poses or {}),
            )
        )
    return loads


def equivalent_load_n(radial_n: float, axial_n: float, rating: BearingRating) -> float:
    """Equivalent dynamic load ``P`` for a radial bearing, ISO 281 form.

    ``P = X·Fr + Y·Fa``. The coefficients depend on the axial-to-radial ratio
    against a bearing-specific limit; the conventional deep-groove values are
    used, which are conservative for a first sizing pass.
    """

    radial = max(radial_n, 0.0)
    axial = max(axial_n, 0.0)
    if rating.kind == "thrust_ball":
        return axial
    if radial <= 0.0:
        return axial * 1.5
    ratio = axial / radial
    if rating.kind == "angular_contact":
        return radial if ratio <= 1.14 else 0.35 * radial + 0.57 * axial
    if rating.kind == "crossed_roller":
        # A crossed roller takes both directions on the same raceway set, so
        # the loads add rather than trading off.
        return radial + axial
    return radial if ratio <= 0.5 else 0.56 * radial + 1.2 * axial


def l10_life_mrev(rating: BearingRating, equivalent_n: float) -> float | None:
    """L10 life in millions of revolutions, or ``None`` at zero load."""

    if equivalent_n <= 0.0:
        return None
    return float((rating.dynamic_c_n / equivalent_n) ** rating.life_exponent)


@gated("bearings.select_bearing")
def select_bearing(
    load: JointBearingLoad,
    *,
    static_safety: float = DEFAULT_STATIC_SAFETY,
    life_mrev: float = DEFAULT_LIFE_MREV,
    require_moment_capacity: bool = True,
) -> dict[str, Any]:
    """The smallest bearing that carries this joint's load, or why none does.

    "Smallest" is by bore, because bore is what costs you joint volume. The
    binding constraint is reported explicitly — a bearing chosen for static
    capacity and a bearing chosen for life are different bearings, and knowing
    which one you have is the difference between "run it slower" and "buy a
    bigger one".
    """

    equivalent_static = load.radial_force_n + 2.0 * load.axial_force_n
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rating in sorted(BEARING_RATINGS.values(), key=lambda item: item.bore_m):
        if require_moment_capacity and load.moment_nm > 1e-6 and not rating.carries_moment:
            rejected.append(
                {
                    "designation": rating.designation,
                    "reason": "no_moment_capacity",
                    "detail": (
                        f"a {rating.kind.replace('_', ' ')} does not carry an "
                        "overturning moment on its own"
                    ),
                }
            )
            continue
        if rating.moment_c_nm is not None and load.moment_nm > rating.moment_c_nm:
            rejected.append(
                {
                    "designation": rating.designation,
                    "reason": "moment_exceeded",
                    "measured_nm": load.moment_nm,
                    "rated_nm": rating.moment_c_nm,
                }
            )
            continue
        if equivalent_static * static_safety > rating.static_c0_n:
            rejected.append(
                {
                    "designation": rating.designation,
                    "reason": "static_exceeded",
                    "measured_n": round(equivalent_static * static_safety, 2),
                    "rated_n": rating.static_c0_n,
                }
            )
            continue
        equivalent = equivalent_load_n(
            load.radial_force_n, load.axial_force_n, rating
        )
        life = l10_life_mrev(rating, equivalent)
        if life is not None and life < life_mrev:
            rejected.append(
                {
                    "designation": rating.designation,
                    "reason": "life_short",
                    "measured_mrev": round(life, 2),
                    "required_mrev": life_mrev,
                }
            )
            continue
        binding = (
            "static"
            if equivalent_static * static_safety > 0.7 * rating.static_c0_n
            else "life"
            if life is not None and life < life_mrev * 2
            else "moment"
            if rating.moment_c_nm is not None
            and load.moment_nm > 0.7 * rating.moment_c_nm
            else "none"
        )
        candidates.append(
            {
                "designation": rating.designation,
                "kind": rating.kind,
                "bore_m": rating.bore_m,
                "outer_m": rating.outer_m,
                "width_m": rating.width_m,
                "dynamic_c_n": rating.dynamic_c_n,
                "static_c0_n": rating.static_c0_n,
                "moment_c_nm": rating.moment_c_nm,
                "equivalent_dynamic_load_n": round(equivalent, 2),
                "equivalent_static_load_n": round(equivalent_static, 2),
                "l10_life_mrev": None if life is None else round(life, 1),
                "static_utilisation": round(
                    equivalent_static * static_safety / rating.static_c0_n, 3
                ),
                "moment_utilisation": (
                    None
                    if rating.moment_c_nm is None
                    else round(load.moment_nm / rating.moment_c_nm, 3)
                ),
                "binding_constraint": binding,
                "note": rating.note,
            }
        )

    return {
        "joint": load.joint,
        "load": load.as_dict(),
        "static_safety": static_safety,
        "required_life_mrev": life_mrev,
        "selected": candidates[0] if candidates else None,
        "alternatives": candidates[1:4],
        "rejected_count": len(rejected),
        "rejected": rejected[-4:],
        "detail": (
            f"{candidates[0]['designation']} carries "
            f"{load.radial_force_n:.0f} N radial, {load.axial_force_n:.0f} N "
            f"axial and {load.moment_nm:.1f} N·m at "
            f"{candidates[0]['static_utilisation'] * 100:.0f}% of its static "
            f"rating; binding constraint is {candidates[0]['binding_constraint']}"
            if candidates
            else (
                f"no catalogued bearing carries {load.radial_force_n:.0f} N "
                f"radial with {load.moment_nm:.1f} N·m of overturning moment at "
                f"a static safety factor of {static_safety:g}. Add a second "
                "bearing on a spread centre distance to turn the moment into a "
                "radial couple, or use a larger crossed roller."
            )
        ),
    }


def _joint_bearings(assembly: Assembly, joint: str) -> list[str]:
    """Bearing instances mated into a joint's own stack."""

    children: dict[str, list[str]] = {}
    for mate in assembly.mates:
        children.setdefault(mate.parent, []).append(mate.child)
    seen = {joint}
    stack = [joint]
    found: list[str] = []
    while stack:
        node = stack.pop()
        instance = assembly.instance(node) if node in {
            item.instance_id for item in assembly.instances
        } else None
        if instance is not None and instance.part.category == "bearing":
            found.append(node)
        for child in children.get(node, []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return found


@gated("bearings.check_bearings")
def check_bearings(
    assembly: Assembly,
    *,
    static_safety: float = DEFAULT_STATIC_SAFETY,
    life_mrev: float = DEFAULT_LIFE_MREV,
    poses: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Measure every joint's bearing load and check what is fitted against it."""

    loads = measure_joint_loads(assembly, poses=poses)
    entries: list[dict[str, Any]] = []
    for load in loads:
        selection = select_bearing(
            load, static_safety=static_safety, life_mrev=life_mrev
        )
        fitted = _joint_bearings(assembly, load.joint)
        fitted_ratings = [
            BEARING_RATINGS[assembly.instance(name).part.standard]
            for name in fitted
            if assembly.instance(name).part.standard in BEARING_RATINGS
        ]
        adequate: bool | None = None
        detail = "no bearing is fitted at this joint"
        if fitted and not fitted_ratings:
            adequate = None
            detail = (
                f"{len(fitted)} bearing(s) fitted but none has a load rating in "
                "the table, so capacity cannot be checked"
            )
        elif fitted_ratings:
            equivalent_static = load.radial_force_n + 2.0 * load.axial_force_n
            best = max(fitted_ratings, key=lambda item: item.static_c0_n)
            capacity = best.static_c0_n
            moment_ok = (
                load.moment_nm <= 1e-6
                or (best.moment_c_nm is not None and load.moment_nm <= best.moment_c_nm)
            )
            adequate = (
                equivalent_static * static_safety <= capacity and moment_ok
            )
            detail = (
                f"{best.designation} rated C0={capacity:.0f} N"
                + (
                    f", M={best.moment_c_nm:.0f} N·m"
                    if best.moment_c_nm is not None
                    else " with no moment rating"
                )
                + f" against {equivalent_static:.0f} N static and "
                f"{load.moment_nm:.1f} N·m at safety {static_safety:g}"
            )
        entries.append(
            {
                "joint": load.joint,
                "load": load.as_dict(),
                "fitted": fitted,
                "adequate": adequate,
                "detail": detail,
                "recommendation": selection["selected"],
                "recommendation_detail": selection["detail"],
                "alternatives": selection["alternatives"],
            }
        )

    unmet = [item for item in entries if item["adequate"] is False]
    unbeared = [item for item in entries if not item["fitted"]]
    # A joint with no bearing is not "adequate is False" — it is ``None``, so
    # it never entered ``unmet`` and the verdict came back ok. That let a
    # machine with twelve revolute joints and zero bearings report ok=True:
    # the per-joint data was right the whole time and only the summary lied,
    # which is the worst way to be wrong because every caller reads the summary.
    # A missing bearing is not a milder fault than an undersized one.
    payload: dict[str, Any] = {
        "schema": "franklin.bearing_sizing.v1",
        "assembly_id": assembly.id,
        "ok": not unmet and not unbeared,
        "joint_count": len(entries),
        "undersized_count": len(unmet),
        "unbeared_count": len(unbeared),
        "static_safety": static_safety,
        "required_life_mrev": life_mrev,
        "joints": entries,
        "fidelity": "measured",
        "physical_validation": False,
        "scope": (
            "static gravity load at one pose, resolved into radial, axial and "
            "overturning components at each joint axis. No inertial term, no "
            "landing impact, no preload, no temperature. Ratings are "
            "representative catalogue figures; the chosen manufacturer's "
            "datasheet is the authority."
        ),
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def bearing_index() -> dict[str, Any]:
    """Every rated bearing, for palettes and agents."""

    return {
        "bearings": {
            key: {
                "kind": value.kind,
                "bore_mm": round(value.bore_m * 1000, 1),
                "outer_mm": round(value.outer_m * 1000, 1),
                "dynamic_c_n": value.dynamic_c_n,
                "static_c0_n": value.static_c0_n,
                "moment_c_nm": value.moment_c_nm,
                "carries_moment": value.carries_moment,
            }
            for key, value in BEARING_RATINGS.items()
        },
        "evidence_status": "catalogue",
        "note": (
            "C is the dynamic rating and sets life; C0 is the static rating and "
            "sets survival. For a joint that mostly holds position, C0 usually "
            "binds. Only crossed-roller and paired angular-contact arrangements "
            "carry an overturning moment."
        ),
    }


__all__ = [
    "BEARING_RATINGS",
    "DEFAULT_LIFE_MREV",
    "DEFAULT_STATIC_SAFETY",
    "BearingRating",
    "JointBearingLoad",
    "bearing_index",
    "check_bearings",
    "equivalent_load_n",
    "l10_life_mrev",
    "measure_joint_loads",
    "select_bearing",
]
