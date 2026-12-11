"""Post-compile world transforms, and a check that geometry landed where meant.

Franklin mates two ports by *facing them at each other*: the child's port frame
is anti-aligned with the parent's, so the child's local +Z ends up pointing back
along the parent's +Z. That is the right convention — it is how two physical
faces meet — but it is invisible in the schema. Nothing in ``z_axis: [0, 0, 1]``
tells an author that a site's normal must point *out of* its own link, and an
author who points every site the same way as its parent gets a structure that
compiles, validates, simulates, and is inside out. Every checker said fine.

This module makes the convention checkable in two ways.

**It emits the transforms.** ``world_frames`` reports, for every link and every
site, where the compiler actually put it. A convention you can read off the
output of your first compile is a convention you can learn in one iteration
rather than by having a reviewer notice your robot is folded through itself.

**It checks which side the child landed on.** For each tree mate, the child's
subtree is weighed and its mass centroid projected onto the parent site's
outward normal. A child whose whole limb sits *behind* the face it is bolted to
is not a design choice; it is an inverted frame. Reporting that as a warning
with the measured depth — rather than a pass — is the difference between
catching it in the first compile and catching it in the first render.

The check is deliberately a warning and not a hard failure. Overhung geometry,
a bracket that wraps back around its mount, and a deliberately recessed
counterbored joint are all real designs that put mass behind the face. What is
reported is a measurement and a threshold, so the author decides.
"""

from __future__ import annotations

from ..harness_gate import gated

from collections import defaultdict
from typing import Any

import numpy as np

from .assembly import Assembly
from .solids import Transform

#: Fraction of a child subtree's own depth that may lie behind the face it mates
#: to before the mate is called out. A limb built in the wrong direction is
#: entirely behind the face (1.0); a bracket that wraps back around its mount is
#: partly behind it. 0.6 separates those two without argument.
BEHIND_FRACTION = 0.6

#: Below this the subtree is too shallow along the mate normal for the fraction
#: to mean anything — a flat plate bolted to a flat plate has no depth to split.
MIN_DEPTH_M = 1e-3


def _axes(matrix: np.ndarray) -> dict[str, list[float]]:
    return {
        "x": [float(value) for value in matrix[:3, 0]],
        "y": [float(value) for value in matrix[:3, 1]],
        "z": [float(value) for value in matrix[:3, 2]],
    }


@gated("physical_agent.hardware.mate_convention.world_frames")
def world_frames(
    assembly: Assembly, poses: dict[str, float] | None = None
) -> dict[str, Any]:
    """Where every link and every site actually ended up after compiling.

    This is the answer to "which way round did my frames come out", and it is
    the thing that was missing: the schema describes intent, and only the solved
    transform describes result.
    """

    placements = assembly.solve(poses)
    links: list[dict[str, Any]] = []
    for instance in sorted(assembly.instances, key=lambda item: item.instance_id):
        world = placements[instance.instance_id]
        matrix = world.matrix
        low, high = instance.part.collision_mesh().transformed(world).bounds()
        sites = []
        for port in instance.part.ports:
            site_matrix = matrix @ port.transform.matrix
            sites.append(
                {
                    "site_id": port.id,
                    "kind": port.kind,
                    "position_m": [float(value) for value in site_matrix[:3, 3]],
                    "axes": _axes(site_matrix),
                    "local_position_m": list(port.transform.position_m),
                }
            )
        links.append(
            {
                "link_id": instance.instance_id,
                "part_id": instance.part.id,
                "position_m": list(world.position_m),
                "rotation_euler_xyz_rad": list(world.rotation_euler_xyz_rad),
                "axes": _axes(matrix),
                "bounds_m": {"minimum": list(low), "maximum": list(high)},
                "sites": sites,
            }
        )
    return {
        "convention": (
            "a mate anti-aligns the two port frames: the child's site +Z ends "
            "up antiparallel to the parent's site +Z, so a site's +Z must point "
            "out of its own link, away from the material"
        ),
        "pose": dict(poses or {}),
        "links": links,
    }


def _subtree(assembly: Assembly) -> dict[str, list[str]]:
    children: dict[str, list[str]] = defaultdict(list)
    for mate in assembly.tree_mates():
        children[mate.parent].append(mate.child)
    return children


def _descendants(children: dict[str, list[str]], root: str) -> list[str]:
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


def _subtree_extent(
    assembly: Assembly,
    placements: dict[str, Transform],
    members: list[str],
) -> tuple[np.ndarray, float, list[np.ndarray]]:
    """Mass-weighted centroid of a set of instances, plus their corner points.

    Mass weighting matters for the centroid: an arm whose links are drawn as
    thin tubes and whose actuator is a dense block has a centroid nothing like
    its bounding-box centre, and it is the mass that says which way the limb was
    built. Where no mass is known each member counts once, which still answers
    the directional question.

    The corner points are returned unweighted because the side-of-face test is
    about where the material *is*, not where it is heavy.
    """

    total = 0.0
    weighted = np.zeros(3)
    points: list[np.ndarray] = []
    for member in members:
        instance = assembly.instance(member)
        world = placements[member]
        low, high = instance.part.collision_mesh().transformed(world).bounds()
        low_v, high_v = np.asarray(low), np.asarray(high)
        centre = (low_v + high_v) / 2.0
        for bits in range(8):
            points.append(
                np.array(
                    [
                        high_v[axis] if bits >> axis & 1 else low_v[axis]
                        for axis in range(3)
                    ]
                )
            )
        mass = instance.part.estimated_mass_kg() or 1.0
        weighted += centre * mass
        total += mass
    centroid = weighted / total if total > 0 else np.zeros(3)
    return centroid, total, points


@gated("physical_agent.hardware.mate_convention.audit_mate_convention")
def audit_mate_convention(
    assembly: Assembly, poses: dict[str, float] | None = None
) -> dict[str, Any]:
    """Check every tree mate put its child on the outward side of the parent face.

    Returns one entry per tree mate with the measured projection, so a warning
    can be argued with rather than merely obeyed.
    """

    placements = assembly.solve(poses)
    children = _subtree(assembly)
    entries: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    invariant_failures: list[dict[str, Any]] = []

    for index, mate in enumerate(assembly.tree_mates()):
        parent_matrix = placements[mate.parent].matrix
        parent_port = assembly.instance(mate.parent).part.port(mate.parent_port)
        site = parent_matrix @ parent_port.transform.matrix
        origin = site[:3, 3]
        normal = site[:3, 2]
        norm = float(np.linalg.norm(normal))
        if norm < 1e-12:  # pragma: no cover - from_basis rejects this upstream
            continue
        normal = normal / norm

        child_matrix = placements[mate.child].matrix
        child_port = assembly.instance(mate.child).part.port(mate.child_port)
        child_site = child_matrix @ child_port.transform.matrix
        child_normal = child_site[:3, 2]
        child_normal = child_normal / max(float(np.linalg.norm(child_normal)), 1e-12)

        # The compiler's own invariant: the two site normals must come out
        # antiparallel. If this ever fails the flip convention has changed and
        # every warning below is measuring the wrong thing.
        alignment = float(np.dot(normal, child_normal))
        if alignment > -1.0 + 1e-6:
            invariant_failures.append(
                {
                    "mate_index": index,
                    "parent": f"{mate.parent}.{mate.parent_port}",
                    "child": f"{mate.child}.{mate.child_port}",
                    "site_normal_dot": alignment,
                    "expected": -1.0,
                    "detail": (
                        "mated site normals are not antiparallel; the mate "
                        "convention no longer holds"
                    ),
                }
            )

        members = _descendants(children, mate.child)
        centroid, mass, points = _subtree_extent(assembly, placements, members)
        projection = float(np.dot(centroid - origin, normal))
        along = np.asarray([float(np.dot(point - origin, normal)) for point in points])
        nearest, furthest = float(along.min()), float(along.max())
        depth = furthest - nearest
        behind = max(0.0, -nearest)
        # How much of the child's own depth ends up on the wrong side of the
        # face. A limb built backwards is entirely behind it; a bracket that
        # wraps back around its mount is only partly.
        fraction = behind / depth if depth > MIN_DEPTH_M else None
        inverted = (
            fraction is not None
            and fraction > BEHIND_FRACTION
            and behind > MIN_DEPTH_M
        )

        entry = {
            "mate_index": index,
            "parent": mate.parent,
            "parent_site": mate.parent_port,
            "child": mate.child,
            "child_site": mate.child_port,
            "joint": mate.joint,
            "subtree_link_count": len(members),
            "subtree_mass_kg": round(mass, 6),
            "subtree_depth_m": round(depth, 6),
            "site_position_m": [float(value) for value in origin],
            "site_normal": [float(value) for value in normal],
            "subtree_centroid_m": [float(value) for value in centroid],
            "centroid_along_normal_m": round(projection, 6),
            "nearest_along_normal_m": round(nearest, 6),
            "furthest_along_normal_m": round(furthest, 6),
            "behind_face_m": round(behind, 6),
            "behind_fraction": None if fraction is None else round(fraction, 4),
            "site_normal_dot": round(alignment, 9),
            "on_outward_side": projection >= 0.0,
            "suspected_inverted": inverted,
        }
        entries.append(entry)
        if inverted:
            warnings.append(
                {
                    "code": "child_geometry_behind_parent_site",
                    "mate_index": index,
                    "instances": [mate.parent, mate.child],
                    "measured": {
                        "behind_fraction": entry["behind_fraction"],
                        "behind_face_m": entry["behind_face_m"],
                        "centroid_along_normal_m": entry["centroid_along_normal_m"],
                    },
                    "required": {"behind_fraction": f"<= {BEHIND_FRACTION}"},
                    "residual": round(fraction - BEHIND_FRACTION, 4),
                    "detail": (
                        f"{fraction * 100:.0f}% of the {len(members)}-link subtree "
                        f"under {mate.child!r} sits behind the face it mates to on "
                        f"{mate.parent}.{mate.parent_port}, reaching "
                        f"{behind * 1000:.1f} mm into it. The usual cause is "
                        f"{mate.child}.{mate.child_port}'s z_axis pointing into its "
                        "own material instead of out of it: a mate anti-aligns the "
                        "two frames, so negating that site's z_axis turns the "
                        "subtree around."
                    ),
                    "recovery_options": [
                        f"negate z_axis on site {mate.child}.{mate.child_port}",
                        "call world_frames to see where each site actually points",
                        "keep it if the overhang is deliberate; this is a warning",
                    ],
                }
            )

    return {
        "ok": not invariant_failures,
        "checked_mate_count": len(entries),
        "warning_count": len(warnings),
        "convention": (
            "a mate anti-aligns the two port frames. A site's +Z points out of "
            "its own link; the child's site +Z ends up antiparallel to the "
            "parent's."
        ),
        "threshold": {
            "behind_fraction": BEHIND_FRACTION,
            "rationale": (
                "a limb built in the wrong direction lies entirely behind the "
                "face it mates to; a bracket that wraps back lies partly behind it"
            ),
        },
        "mates": entries,
        "warnings": warnings,
        "invariant_failures": invariant_failures,
        "scope": (
            "geometric side-of-face test on the mate tree at one pose. It does "
            "not check that a design is correct, only that each child landed on "
            "the outward side of the frame it was mated to."
        ),
        "fidelity": "measured",
        "physical_validation": False,
    }


__all__ = [
    "BEHIND_FRACTION",
    "audit_mate_convention",
    "world_frames",
]
