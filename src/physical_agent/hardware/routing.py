"""Cable routes with a measured length and a bend radius that is checked.

Harness lengths came from a straight line between two terminals multiplied by
1.25 and a service loop added. That is a reasonable guess and it is a guess: it
does not know the cable goes around a motor, it does not know the joint it
crosses opens 90°, and it cannot tell you that the corner you routed it around
is tighter than the cable will take. All three are ordinary reasons a robot's
wiring has to be redone after it is built.

A route here is a polyline of waypoints, each attached to a *part*. That
attachment is the point: when the joint moves, the waypoints move with it, so
the route's length is a function of pose. The three things that follow are the
three things the guess could not give:

**A measured length.** The polyline is summed, corners are replaced by arcs of
the cable's own bend radius (which shortens the path — a cable does not turn a
square corner), and the result is a number rather than a factor.

**A bend-radius verdict.** At each vertex, the sharpest arc that fits between
the adjacent segments is compared against what the cable will take: about four
diameters for a fixed installation, eight where it flexes, ten for shielded or
continuous-flex. Below that the shield breaks down, the conductors work-harden,
and the failure arrives months later.

**Slack across the range of motion.** The route is re-measured at every sampled
pose of the joints it crosses. The cable has to be cut for the *longest* pose
and must not be slack enough to snag at the shortest — a harness that fits at
rest and tears at full extension is the single most common wiring failure in an
articulated machine, and a rest-pose measurement cannot see it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Minimum bend radius as a multiple of the cable's outside diameter.
BEND_RADIUS_DIAMETERS: dict[str, float] = {
    "fixed": 4.0,
    "flexing": 8.0,
    "continuous_flex": 10.0,
    "shielded": 10.0,
    "coaxial": 10.0,
}

#: Extra length at each end for termination, strain relief and a service loop.
SERVICE_LOOP_M = 0.06

#: Fraction of the longest routed length kept as slack so the cable is never
#: taut at the extreme of travel. A taut cable is a cable being pulled out of
#: its crimp.
SLACK_FRACTION = 0.05


class Waypoint(BaseModel):
    """A point the cable passes through, attached to a part that may move."""

    model_config = ConfigDict(extra="forbid")

    #: Instance the waypoint is fixed to. The route deforms when this moves.
    instance_id: str
    #: Position in that instance's own frame, metres.
    position_m: tuple[float, float, float]
    #: A tie-down, a P-clip, or a pass-through. Free text for the build guide.
    fixing: str = ""


class CableRoute(BaseModel):
    """One cable, and the path it takes through the machine."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Net or harness this route carries.
    net: str = ""
    #: Cable outside diameter, metres. Sets the minimum bend radius.
    outside_diameter_m: float
    #: ``fixed``, ``flexing``, ``continuous_flex``, ``shielded``, ``coaxial``.
    duty: str = "flexing"
    waypoints: list[Waypoint] = Field(min_length=2)

    @property
    def minimum_bend_radius_m(self) -> float:
        multiple = BEND_RADIUS_DIAMETERS.get(
            self.duty, BEND_RADIUS_DIAMETERS["flexing"]
        )
        return multiple * self.outside_diameter_m


class BendCheck(BaseModel):
    """One corner of a route, and whether the cable will take it."""

    model_config = ConfigDict(extra="forbid")

    index: int
    instance_id: str
    #: How far the route turns at this vertex, degrees. 0 is straight on.
    deviation_deg: float
    #: The tightest arc that fits between the adjacent segments.
    achievable_radius_m: float
    required_radius_m: float
    passed: bool
    detail: str = ""


class RouteMeasurement(BaseModel):
    """A route measured at one pose."""

    model_config = ConfigDict(extra="forbid")

    pose_label: str
    polyline_length_m: float
    #: Length once the corners are arcs rather than points.
    routed_length_m: float
    bend_checks: list[BendCheck] = Field(default_factory=list)


class RouteResult(BaseModel):
    """Everything measured about one cable route."""

    model_config = ConfigDict(extra="forbid")

    route_id: str
    net: str
    outside_diameter_m: float
    duty: str
    required_radius_m: float
    minimum_length_m: float
    maximum_length_m: float
    #: What to cut: the longest pose, plus slack, plus service loops.
    cut_length_m: float
    #: How much the route stretches across the range of motion.
    travel_m: float
    measurements: list[RouteMeasurement] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["passed"] = self.passed
        return payload


def _world_points(
    assembly: Assembly, route: CableRoute, poses: dict[str, float] | None
) -> np.ndarray:
    placements = assembly.solve(poses)
    points = []
    for waypoint in route.waypoints:
        matrix = placements[waypoint.instance_id].matrix
        local = np.array([*waypoint.position_m, 1.0])
        points.append((matrix @ local)[:3])
    return np.asarray(points)


def _measure(
    points: np.ndarray, route: CableRoute, label: str, instance_ids: list[str]
) -> RouteMeasurement:
    """Length and corner radii of one polyline."""

    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    polyline = float(lengths.sum())
    required = route.minimum_bend_radius_m

    checks: list[BendCheck] = []
    shortening = 0.0
    for index in range(1, len(points) - 1):
        before = segments[index - 1]
        after = segments[index]
        length_before = float(lengths[index - 1])
        length_after = float(lengths[index])
        if length_before < 1e-9 or length_after < 1e-9:
            continue
        cosine = float(
            np.clip(
                np.dot(before, after) / (length_before * length_after), -1.0, 1.0
            )
        )
        deviation = math.acos(cosine)
        if deviation < 1e-6:
            continue  # Straight through: no corner to check.
        # The arc's tangent length must fit inside both adjacent segments. Half
        # of each is the conservative share, since the neighbouring corners want
        # room too.
        tangent = min(length_before, length_after) / 2.0
        achievable = tangent / math.tan(deviation / 2.0)
        passed = achievable >= required - 1e-12
        radius = min(achievable, required) if passed else achievable
        # Replacing a corner with an arc shortens the path: the two tangents go
        # away and the arc replaces them.
        used_tangent = radius * math.tan(deviation / 2.0)
        shortening += 2.0 * used_tangent - radius * deviation
        checks.append(
            BendCheck(
                index=index,
                instance_id=instance_ids[index],
                deviation_deg=round(math.degrees(deviation), 2),
                achievable_radius_m=round(achievable, 6),
                required_radius_m=required,
                passed=passed,
                detail=(
                    ""
                    if passed
                    else (
                        f"the route turns {math.degrees(deviation):.0f}° with only "
                        f"{achievable * 1000:.1f} mm of radius available; this "
                        f"cable needs {required * 1000:.1f} mm "
                        f"({BEND_RADIUS_DIAMETERS.get(route.duty, 8.0):g}x its "
                        f"{route.outside_diameter_m * 1000:.1f} mm diameter). Move "
                        "the waypoints apart or add an intermediate one."
                    )
                ),
            )
        )

    return RouteMeasurement(
        pose_label=label,
        polyline_length_m=round(polyline, 6),
        routed_length_m=round(max(polyline - shortening, 0.0), 6),
        bend_checks=checks,
    )


def _pose_samples(
    assembly: Assembly, route: CableRoute, samples: int
) -> list[tuple[str, dict[str, float] | None]]:
    """Rest, plus each extreme of every joint the route crosses.

    Only joints between the parts the route touches matter: a cable clipped to
    the torso and the forearm is stretched by the shoulder and the elbow and by
    nothing else, and sweeping the whole machine would bury that in noise.
    """

    touched = {item.instance_id for item in route.waypoints}
    relevant = [
        mate
        for mate in assembly.tree_mates()
        if mate.joint != "fixed" and (mate.child in touched or mate.parent in touched)
    ]
    # A joint anywhere on the chain between two touched parts also moves them
    # relative to each other, so include every movable joint whose subtree
    # contains one of the waypoints but not all of them.
    children: dict[str, list[str]] = {}
    for mate in assembly.tree_mates():
        children.setdefault(mate.parent, []).append(mate.child)

    def subtree(root: str) -> set[str]:
        seen = {root}
        stack = [root]
        while stack:
            node = stack.pop()
            for child in children.get(node, []):
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return seen

    for mate in assembly.tree_mates():
        if mate.joint == "fixed" or mate in relevant:
            continue
        below = subtree(mate.child)
        if touched & below and not touched <= below:
            relevant.append(mate)

    out: list[tuple[str, dict[str, float] | None]] = [("rest", None)]
    for mate in relevant:
        low, high = mate.limits
        if high <= low:
            continue
        count = max(2, samples)
        for step in range(count):
            value = low + (high - low) * step / (count - 1)
            out.append((f"{mate.child}={value:.4g}", {mate.child: value}))
    return out


@gated("routing.check_routes")
def check_routes(
    assembly: Assembly,
    routes: list[CableRoute] | list[dict[str, Any]],
    *,
    samples: int = 3,
) -> dict[str, Any]:
    """Measure every route across the range of motion and check its bends."""

    resolved = [
        item if isinstance(item, CableRoute) else CableRoute.model_validate(item)
        for item in routes
    ]
    results: list[RouteResult] = []
    for route in resolved:
        instance_ids = [item.instance_id for item in route.waypoints]
        for name in instance_ids:
            assembly.instance(name)  # Raises with a useful message if unknown.

        measurements: list[RouteMeasurement] = []
        for label, poses in _pose_samples(assembly, route, samples):
            points = _world_points(assembly, route, poses)
            measurements.append(_measure(points, route, label, instance_ids))

        lengths = [item.routed_length_m for item in measurements]
        shortest, longest = min(lengths), max(lengths)
        problems: list[str] = []
        failed_bends = [
            check
            for item in measurements
            for check in item.bend_checks
            if not check.passed
        ]
        # One message per corner, not one per pose that corner is tight at.
        for index in sorted({item.index for item in failed_bends}):
            worst = min(
                (item for item in failed_bends if item.index == index),
                key=lambda item: item.achievable_radius_m,
            )
            problems.append(f"waypoint {index}: {worst.detail}")

        cut = longest * (1.0 + SLACK_FRACTION) + 2.0 * SERVICE_LOOP_M
        results.append(
            RouteResult(
                route_id=route.id,
                net=route.net,
                outside_diameter_m=route.outside_diameter_m,
                duty=route.duty,
                required_radius_m=route.minimum_bend_radius_m,
                minimum_length_m=round(shortest, 6),
                maximum_length_m=round(longest, 6),
                cut_length_m=round(cut, 6),
                travel_m=round(longest - shortest, 6),
                measurements=measurements,
                problems=problems,
            )
        )

    failed = [item for item in results if not item.passed]
    payload: dict[str, Any] = {
        "schema": "franklin.cable_routing.v1",
        "assembly_id": assembly.id,
        "ok": bool(results) and not failed,
        "route_count": len(results),
        "failed_count": len(failed),
        "total_cut_length_m": round(
            sum(item.cut_length_m for item in results), 4
        ),
        "routes": [item.as_dict() for item in results],
        "slack_fraction": SLACK_FRACTION,
        "service_loop_m": SERVICE_LOOP_M,
        "bend_radius_multiples": BEND_RADIUS_DIAMETERS,
        "scope": (
            "measured polyline length between declared waypoints at sampled "
            "joint poses, with corners as arcs of the cable's own bend radius. "
            "It does not simulate the cable: no catenary sag, no self-collision, "
            "no torsion, and no check that the route clears the structure."
        ),
        "fidelity": "measured",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def check_route_clearance(assembly: Assembly, routes: list[CableRoute]) -> dict[str, Any]:
    """Screen declared cable envelopes against the assembly at the rest pose."""
    from .analysis import _bounds, _modelled_mesh, _placed_solids
    from .massprops import _union_mask, inside_mesh

    placements = assembly.solve()
    parts = []
    for name, solids in _placed_solids(assembly).items():
        instance = assembly.instance(name)
        if instance.part.parameters.get("collision_proxy") == "propeller_swept_disk":
            mesh = instance.part.collision_mesh().transformed(placements[name]).as_arrays()
        else:
            mesh = _modelled_mesh(instance, placements[name])
        if mesh is not None and len(mesh[0]):
            low, high = mesh[0].min(axis=0), mesh[0].max(axis=0)
        elif solids:
            low, high = _bounds(solids)
        else:
            continue
        parts.append((name, solids, mesh, low, high))

    results = []
    for route in routes:
        radius = route.outside_diameter_m / 2.0
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"{route.id}: cable outside diameter must be finite and positive.")
        points = _world_points(assembly, route, None)
        swept_samples = []
        resolution = min(radius, 0.002)
        count = 0
        for start, end in zip(points[:-1], points[1:], strict=True):
            direction = end - start
            length = float(np.linalg.norm(direction))
            if length <= 1e-9:
                continue
            steps = math.ceil(length / resolution)
            count += steps + 1
            if count > 10000:
                raise ValueError(f"{route.id}: clearance screen exceeds 10,000 stations.")
            direction /= length
            reference = np.eye(3)[int(np.argmin(np.abs(direction)))]
            axis_x = np.cross(direction, reference)
            axis_x /= np.linalg.norm(axis_x)
            axis_y = np.cross(direction, axis_x)
            angles = np.arange(12) * (math.tau / 12)
            ring = radius * (
                np.cos(angles)[:, None] * axis_x + np.sin(angles)[:, None] * axis_y
            )
            offsets = np.vstack((np.zeros(3), ring * 0.5, ring))
            centers = np.linspace(start, end, steps + 1)
            swept_samples.append((centers[:, None, :] + offsets).reshape(-1, 3))

        contacts = []
        if swept_samples:
            samples = np.concatenate(swept_samples)
            for name, solids, mesh, low, high in parts:
                candidates = samples[((samples >= low) & (samples <= high)).all(axis=1)]
                if not len(candidates):
                    continue
                occupied = inside_mesh(mesh[0], mesh[1], candidates) if mesh is not None else _union_mask(solids, candidates)
                if np.any(occupied):
                    contacts.append(name)
        results.append({
            "route_id": route.id,
            "status": "unresolved" if not swept_samples else "interference" if contacts else "no_sampled_interference",
            "interfering_instances": contacts,
        })
    return {
        "routes": results,
        "scope": "Sampled straight cable segments at the rest pose, including declared rotor swept disks. Fillets, hardware, and motion clearance are unverified.",
        "physical_validation": False,
    }


def get_routes(assembly: Assembly) -> list[CableRoute]:
    raw = assembly.parameter_records.get("cable_routes") or []
    return [CableRoute.model_validate(item) for item in raw]


@gated("routing.set_routes")
def set_routes(assembly: Assembly, routes: list[CableRoute]) -> None:
    assembly.parameter_records["cable_routes"] = [
        item.model_dump(mode="json") for item in routes
    ]


__all__ = [
    "BEND_RADIUS_DIAMETERS",
    "SERVICE_LOOP_M",
    "SLACK_FRACTION",
    "BendCheck",
    "CableRoute",
    "RouteMeasurement",
    "RouteResult",
    "Waypoint",
    "check_routes",
    "get_routes",
    "set_routes",
]
