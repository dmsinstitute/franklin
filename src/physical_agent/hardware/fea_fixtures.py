"""Restrain and load a part the way it is actually held.

``solve_part`` takes explicit regions, and the tool above it did not: it fixed
the minimum face and loaded the maximum face. That is a cantilever, and almost
nothing is a cantilever. A hip bracket is held by a bolt pattern and loaded
through a bearing bore; a boom is clamped in a collet and loaded by a thrust
vector at its tip. Fixing an extreme face instead over-constrains the part
across its whole width, which under-predicts stress near the real fixings and
puts the peak in the wrong place — so the answer is not merely approximate, it
points somewhere else.

This module builds the regions from what the part already declares. A bolt
pattern is a set of ports with a hole diameter. A bearing seat is a bore port.
A derived feature written by :mod:`derived_features` carries a ``load_path``
naming which of its ports are held and which are loaded. All of that is in the
model already and none of it was being read.

Three fixture types, matching how parts are really held:

``bolt_pattern``
    A washer-sized annulus at each hole, not the whole face. Bolts restrain a
    part locally, and the material between them flexes — which is where a
    bracket actually yields.

``bearing_bore``
    A band around the bore, loaded radially. A bearing does not push on a face;
    it pushes on the bore wall over its contact arc, and it does not restrain
    axially unless a shoulder does.

``clamp``
    A box region for a collet or a vice, where a face genuinely is held.

What this does not do is contact: a bolt is modelled as a restrained annulus,
not as a preloaded stud with friction. :func:`preload_note` says what that
costs, because a joint that separates behaves nothing like one that does not.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

FixtureKind = Literal["bolt_pattern", "bearing_bore", "clamp", "face"]

#: A bolt restrains roughly a washer's worth of material. Two diameters across
#: is the usual assumption and it matters: restraining the whole face instead
#: makes a bracket look far stiffer than it is.
WASHER_FACTOR = 2.0

#: Arc of a bore over which a bearing actually pushes, radians. A radial load
#: is carried by rather less than half the circumference.
BEARING_CONTACT_ARC = math.pi / 2.0


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Fixture(BaseModel):
    """One way a part is held or loaded, named rather than assumed."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: FixtureKind
    #: Ports this fixture reads. Empty means the whole part.
    port_ids: list[str] = Field(default_factory=list)
    #: Force in global axes, newtons. Zero for a restraint.
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Override the region size the fixture would derive for itself.
    span_m: float = 0.0
    note: str = ""


def _port_position(part: Any, port_id: str) -> np.ndarray:
    port = part.port(port_id)
    return np.asarray(port.transform.position_m, dtype=float)


def _port_diameter(part: Any, port_id: str) -> float:
    port = part.port(port_id)
    parameters = port.parameters or {}
    for key in ("diameter_m", "hole_diameter_m", "bore_m"):
        value = parameters.get(key)
        if value:
            return float(value)
    return 0.0


def bolt_pattern_regions(
    part: Any,
    port_ids: list[str],
    *,
    washer_factor: float = WASHER_FACTOR,
) -> list[dict[str, Any]]:
    """A washer-sized region at each bolt, rather than the whole face.

    Restraining a face is what makes a bracket read as stiffer and stronger
    than it is. The material between bolts is what bends, and it only appears
    in the answer if the restraint is local.
    """

    regions: list[dict[str, Any]] = []
    for port_id in port_ids:
        centre = _port_position(part, port_id)
        diameter = _port_diameter(part, port_id) or 0.004
        half = diameter * washer_factor / 2.0
        regions.append(
            {
                "id": f"bolt:{port_id}",
                "minimum_m": tuple(centre - half),
                "maximum_m": tuple(centre + half),
            }
        )
    if not regions:
        raise ValueError(
            "no bolt ports named; a bolt-pattern fixture with no bolts would "
            "restrain nothing and the solve would be singular"
        )
    return regions


def bearing_bore_regions(
    part: Any,
    port_id: str,
    *,
    load_direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
    arc: float = BEARING_CONTACT_ARC,
) -> list[dict[str, Any]]:
    """A band on the loaded side of a bore.

    A bearing pushes on the bore wall over a contact arc on the side the load
    points, not on a face and not all the way round. Loading the whole bore
    cancels most of the force against itself.
    """

    centre = _port_position(part, port_id)
    diameter = _port_diameter(part, port_id)
    if diameter <= 0:
        raise ValueError(
            f"port {port_id!r} publishes no diameter, so the bore it stands "
            "for has no size and no contact band can be placed on it"
        )
    direction = np.asarray(load_direction, dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError("load direction must be a non-zero vector")
    direction = direction / norm

    radius = diameter / 2.0
    # Box enclosing the loaded arc: offset toward the load, sized by the chord.
    chord = radius * math.sin(arc / 2.0)
    offset = centre + direction * radius * 0.55
    half = np.array([chord, chord, chord]) * 1.05
    # Flatten the box along the load direction so it hugs the wall.
    half = half - np.abs(direction) * chord * 0.55
    return [
        {
            "id": f"bearing:{port_id}",
            "minimum_m": tuple(offset - half),
            "maximum_m": tuple(offset + half),
        }
    ]


@gated("physical_agent.hardware.fea_fixtures.clamp_region")
def clamp_region(
    part: Any, *, axis: int = 0, fraction: float = 0.15, at_minimum: bool = True
) -> list[dict[str, Any]]:
    """A box region for a collet or vice, where a face really is held."""

    mesh = part.collision_mesh()
    low, high = np.asarray(mesh.bounds()[0]), np.asarray(mesh.bounds()[1])
    span = high - low
    minimum = low.copy()
    maximum = high.copy()
    if at_minimum:
        maximum[axis] = low[axis] + span[axis] * fraction
    else:
        minimum[axis] = high[axis] - span[axis] * fraction
    return [{"id": "clamp", "minimum_m": tuple(minimum), "maximum_m": tuple(maximum)}]


def fixtures_from_load_path(part: Any) -> dict[str, Any] | None:
    """Read the load path a derived feature declared about itself.

    :mod:`derived_features` writes which ports hold the part and which take the
    load, because the builder knows and nothing downstream can infer it. Using
    it is the difference between solving the part somebody designed and solving
    its bounding box.
    """

    path = (part.parameters or {}).get("load_path")
    if not isinstance(path, dict):
        return None
    return path


@gated("fea_fixtures.build_regions")
def build_regions(
    part: Any,
    fixtures: list[Fixture],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Turn named fixtures into ``solve_part`` regions and loads.

    Returns ``(fixed, loads, notes)``. Notes carry anything the caller should
    distrust — a fixture that fell back to a face, a bolt whose diameter was
    assumed.
    """

    fixed: list[dict[str, Any]] = []
    loads: list[dict[str, Any]] = []
    notes: list[str] = []

    for fixture in fixtures:
        restrains = not any(abs(value) > 0 for value in fixture.force_n)
        if fixture.kind == "bolt_pattern":
            regions = bolt_pattern_regions(part, fixture.port_ids)
            for region in regions:
                if _port_diameter(part, region["id"].split(":", 1)[1]) <= 0:
                    notes.append(
                        f"{region['id']}: no published hole diameter, assumed "
                        "4 mm — the restrained area is a guess"
                    )
        elif fixture.kind == "bearing_bore":
            if not fixture.port_ids:
                raise ValueError("a bearing fixture needs a bore port")
            direction = (
                fixture.force_n
                if not restrains
                else (0.0, 0.0, -1.0)
            )
            regions = bearing_bore_regions(
                part, fixture.port_ids[0], load_direction=direction
            )
        elif fixture.kind == "clamp":
            regions = clamp_region(part)
            notes.append(
                "clamp fixture restrains a whole face; that is right for a "
                "collet and wrong for anything bolted"
            )
        else:
            centre = _port_position(part, fixture.port_ids[0])
            half = (fixture.span_m or 0.006) / 2.0
            regions = [
                {
                    "id": f"face:{fixture.port_ids[0]}",
                    "minimum_m": tuple(centre - half),
                    "maximum_m": tuple(centre + half),
                }
            ]

        if restrains:
            fixed.extend(regions)
        else:
            for region in regions:
                loads.append(
                    {
                        "region": region["id"],
                        "force_n": list(fixture.force_n),
                        # A loaded region still has to reach the solver as a
                        # region so it can find the nodes; it travels with the
                        # load rather than with the restraints.
                        "_region": region,
                    }
                )

    return fixed, loads, notes


@gated("fea_fixtures.solve_with_fixtures")
def solve_with_fixtures(
    assembly: Any,
    instance_id: str,
    fixtures: list[Fixture],
    *,
    voxel_m: float = 0.004,
    safety_factor: float = 1.5,
) -> dict[str, Any]:
    """Solve a part held by its real fixtures.

    Every region is named after the port it came from, so a stress peak can be
    traced to a bolt rather than to "the minimum face".
    """

    from .fea_solid import solve_part

    part = assembly.instance(instance_id).part
    fixed, load_specs, notes = build_regions(part, fixtures)
    if not fixed:
        raise ValueError(
            "no restraint: every fixture carried a force. A part held by "
            "nothing has a singular stiffness matrix and no solution"
        )

    regions = list(fixed)
    loads: list[dict[str, Any]] = []
    for item in load_specs:
        region = item.pop("_region", None)
        if region is not None:
            regions.append(region)
        loads.append({"region": item["region"], "force_n": item["force_n"]})

    # A region that catches too few nodes leaves the part free to move, and a
    # singular stiffness matrix does not fail loudly — it returns a
    # displacement of 10^12 mm that looks like a number. Count first.
    from .fea_solid import voxel_mesh

    nodes, _elements, _summary = voxel_mesh(list(part.solids), voxel_m=voxel_m)
    points = np.asarray(nodes, dtype=float)
    captured: dict[str, int] = {}
    for region in regions:
        low = np.asarray(region["minimum_m"], dtype=float)
        high = np.asarray(region["maximum_m"], dtype=float)
        inside = np.all((points >= low - 1e-12) & (points <= high + 1e-12), axis=1)
        captured[region["id"]] = int(inside.sum())

    # Connectivity, before anything else. A part whose solids do not actually
    # intersect meshes as two islands; the loaded island is restrained by
    # nothing, flies off, and the solve reports a displacement of 10^10 mm
    # rather than an error. This is a modelling mistake that looks like a
    # solver result, so it is caught here and named.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = []
    for tet in np.asarray(_elements):
        for i in range(4):
            for j in range(i + 1, 4):
                edges.append((tet[i], tet[j]))
    if edges:
        edge_array = np.asarray(edges)
        graph = coo_matrix(
            (
                np.ones(len(edge_array)),
                (edge_array[:, 0], edge_array[:, 1]),
            ),
            shape=(len(points), len(points)),
        )
        island_count, labels = connected_components(graph, directed=False)
        # Ignore stray unmeshed nodes; count only islands with real volume.
        sizes = np.bincount(labels, minlength=island_count)
        real = int((sizes > 3).sum())
        if real > 1:
            raise ValueError(
                f"the part meshes as {real} disconnected islands of "
                f"{sorted(sizes[sizes > 3].tolist(), reverse=True)} nodes. "
                "Solids that do not intersect are separate bodies: whichever "
                "island carries the load is held by nothing, and the solve "
                "returns an enormous displacement instead of failing. Make "
                "the features actually overlap"
            )

    # Thin-wall resolution, before anything else is believed. A voxel mesh
    # carries bending through its thickness, so a wall one element thick has
    # almost no bending stiffness at all: this bracket's 4 mm web meshed at
    # 4 mm returned 49 mm of deflection where a beam calculation gives 0.44 —
    # a hundred and eleven times too soft, with a plausible-looking stress
    # beside it. Three elements through the thinnest wall is the usual floor.
    thinnest = min(
        (
            float(min(item.size_m))
            for item in (part.solids or [])
            if getattr(item, "size_m", None) and not item.subtractive
        ),
        default=0.0,
    )
    if thinnest > 0:
        through = thinnest / voxel_m
        if through < 3.0:
            raise ValueError(
                f"the thinnest wall is {thinnest * 1000:.1f} mm and the voxel "
                f"is {voxel_m * 1000:.1f} mm, so bending is carried by "
                f"{through:.1f} element(s) through the thickness. A voxel mesh "
                "needs at least three and returns a part far too soft below "
                "that — not approximately soft, wrong by two orders. Either "
                f"refine to {thinnest / 3.0 * 1000:.2f} mm, or use "
                "solve_frame_fea, which is the right element for a thin-walled "
                "part and does not care how thin the wall is"
            )

    starved = [name for name, count in captured.items() if count < 3]
    if starved:
        raise ValueError(
            f"region(s) {starved} capture fewer than three mesh nodes at a "
            f"{voxel_m * 1000:.1f} mm voxel: {captured}. A restraint that "
            "holds one node does not stop the part rotating, and the solve "
            "returns a huge displacement rather than an error. Refine the "
            "voxel, widen the fixture span, or name more ports"
        )

    result = solve_part(
        assembly,
        instance_id,
        voxel_m=voxel_m,
        fixed=fixed,
        loads=loads,
        regions=regions,
        safety_factor=safety_factor,
    )
    result["region_node_counts"] = captured
    result["fixtures"] = [item.model_dump(mode="json") for item in fixtures]
    result["fixture_notes"] = notes

    # Plausibility, against the part's own size. A voxel solve can return a
    # displacement far larger than the part without failing — from a restraint
    # that leaves a rotational freedom, a mesh too coarse to connect a thin
    # web, or a load region straddling a void. None of those raise, and all of
    # them produce a number somebody may believe. Comparing the answer to the
    # bounding box is crude and catches every one of them.
    span = float(np.max(points.max(axis=0) - points.min(axis=0)))
    displacement = float(result.get("max_displacement_m") or 0.0)
    if span > 0 and displacement > span * 0.1:
        result["plausibility"] = "implausible"
        result["plausibility_detail"] = (
            f"peak displacement {displacement * 1000:.1f} mm is more than a "
            f"tenth of the part's {span * 1000:.0f} mm extent. A linear "
            "elastic solve is only meaningful for small displacement, so this "
            "result should not be used: check that the restraint removes all "
            "six rigid-body freedoms, that the mesh resolves the thinnest "
            "wall, and that the loaded region sits on material"
        )
        notes.append(result["plausibility_detail"])
    else:
        result["plausibility"] = "small_displacement"
    result["not_included"] = [
        *(result.get("not_included") or []),
        "no contact: a bolt is a restrained annulus, not a preloaded stud "
        "with friction, so nothing here can separate or slip",
        "no preload: the bolt tension that keeps a joint closed is absent, "
        "and a joint that separates behaves nothing like one that does not",
        "no fatigue: this is one static load case, and a joint fails by "
        "cycles rather than by a single application",
    ]
    result["artifact_sha256"] = _sha256(result)
    return result


def preload_note(
    *,
    bolt_diameter_m: float,
    grip_length_m: float,
    preload_n: float,
    external_load_n: float,
) -> dict[str, Any]:
    """What the missing preload would have changed.

    A static solve with restrained annuli cannot see joint separation, and
    separation is how bolted brackets actually fail. This runs the closed-form
    joint from :mod:`contact` alongside the FEA so the gap is quantified rather
    than merely disclaimed.
    """

    from .contact import bolted_joint

    joint = bolted_joint(
        subject="fea_fixture",
        bolt_diameter_m=bolt_diameter_m,
        grip_length_m=grip_length_m,
        preload_n=preload_n,
        external_load_n=external_load_n,
    )
    payload = joint.as_dict()
    payload["fea_gap"] = (
        "the solve treats this bolt as a rigid restraint. In reality it "
        f"carries {joint.stiffness_ratio:.0%} of the external load while the "
        f"joint stays closed, and everything past {joint.separation_load_n:.0f} N"
        if not joint.separated
        else "the joint has separated, and the static solve cannot represent that"
    )
    return payload


__all__ = [
    "BEARING_CONTACT_ARC",
    "WASHER_FACTOR",
    "Fixture",
    "FixtureKind",
    "bearing_bore_regions",
    "bolt_pattern_regions",
    "build_regions",
    "clamp_region",
    "fixtures_from_load_path",
    "preload_note",
    "solve_with_fixtures",
]
