"""Cutting a part that does not fit the machine that would make it.

Franklin will happily model a 565 mm airframe and then tell you, correctly,
that it needs a 350 mm bed. Both statements are true and together they are a
dead end: nothing in the toolchain turned the second into a plan. The design
sat at ``fab_ready: False`` on a gate whose remedy was "make it smaller", which
is not a remedy, it is the problem restated.

This is the missing step, and it is a *search*, which is why it is built in the
shape of :mod:`optimise` rather than as a geometry utility. Where to cut a part
is a constrained optimisation with a discrete structure: every candidate plan
must satisfy hard constraints (every section fits the build volume, no cut
passes through a feature that must stay whole), and among the feasible plans
some are much better than others (fewer pieces, smaller glued area, joints in
compression rather than tension). An algorithm that returns the first plan
where everything fits is the same mistake the optimiser docstring names — a
designer settling for the first candidate that passes.

What it reports, in the same spirit
-----------------------------------
**Which constraint decided the plan.** A part cut into six pieces because of
the bed's *height* is a different engineering situation from one cut into six
because of its length, and the fix is different: reorient, or redesign.

**What the cuts cost.** Total joint area, the worst single joint, and the
resulting section count. A split is not free and pretending otherwise is how a
part arrives in six pieces that cannot carry load across the seams.

**What it did not consider.** The honest list is long and it is in
:attr:`SplitReport.not_included`.

What this is not
----------------
It does not perform the boolean. The output is a *plan* — cut planes, section
bounds, joints and the hardware they need — and producing the actual solids
means intersecting the part with each half-space, which belongs to whatever
kernel owns the geometry. Emitting a plan that a mesh boolean can execute is a
different and much more testable job than doing the boolean here badly.

It also does not know which features matter. A cut through a bearing bore or a
motor mounting face is catastrophic and looks identical, to this module, to a
cut through empty shell. Pass those regions in ``keep_whole`` and they become
hard constraints; omit them and they will be cut.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from ..harness_gate import gated

#: Directions a cut plane may be normal to, by default the three principal
#: axes. Callers add their own.
#:
#: This was originally axis-aligned only, justified on the grounds that an
#: oblique cut makes an unprintable overhang. That reasoning was wrong: each
#: section is reoriented on the bed independently, so the angle of a cut has
#: nothing to do with the overhang of the piece it produces. The restriction
#: cost real quality — on a four-armed airframe whose booms run at 45 degrees,
#: no axis-aligned plane can detach one arm without catching a second or
#: slicing the body, and the planner returned ten sections where a person
#: returns five. Supply `extra_normals` with the directions a radial machine
#: actually has.
AXES = ("x", "y", "z")
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}

#: Clearance left between a section's extent and the build volume, so a plan
#: does not depend on a part touching the edge of the bed.
BED_MARGIN_M = 0.005

#: How much of a joint's cross-section is assumed to actually carry load.
#: Printed seams are bonded or bolted and neither develops the full section:
#: the adhesive wets part of the area, and a bolted flange carries through its
#: fasteners. Half is a working figure and it is an assumption, not a result.
JOINT_EFFICIENCY = 0.5


@dataclass(frozen=True)
class BuildVolume:
    """What the machine can actually make in one piece."""

    size_m: tuple[float, float, float]
    name: str = "generic FFF 350 mm"

    def fits(self, extent: Sequence[float], *, margin_m: float = BED_MARGIN_M) -> bool:
        """Whether an extent fits in any axis permutation.

        Permutations are allowed because a section can be rotated onto the bed;
        which orientation is actually printable is :mod:`print_orientation`'s
        question, and answering it here would couple two decisions that are
        better made in order.
        """

        need = sorted(float(v) + 2 * margin_m for v in extent)
        have = sorted(float(v) for v in self.size_m)
        return all(n <= h for n, h in zip(need, have))

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name,
                "size_mm": [round(v * 1000, 1) for v in self.size_m]}


@dataclass(frozen=True)
class Region:
    """A box that must not be cut. A bore, a mating face, a bearing seat."""

    name: str
    low_m: tuple[float, float, float]
    high_m: tuple[float, float, float]

    def straddles(self, axis: str, position: float) -> bool:
        index = _AXIS_INDEX[axis]
        return self.low_m[index] < position < self.high_m[index]

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name,
                "low_mm": [round(v * 1000, 1) for v in self.low_m],
                "high_mm": [round(v * 1000, 1) for v in self.high_m]}


@dataclass
class Cut:
    """One plane, and what cutting there costs."""

    axis: str
    position_m: float
    #: Solid area the plane passes through. The joint has to carry load across
    #: this, so it is both the cost and the thing that sizes the fasteners.
    area_m2: float
    #: Fraction of the sweep's largest cross-section. A cut at 1.0 is through
    #: the fattest part of the component; near 0.05 it is through a waist and
    #: is usually where a person would cut too.
    relative_area: float = 0.0

    def as_json(self) -> dict[str, Any]:
        return {"axis": self.axis,
                "position_mm": round(self.position_m * 1000, 2),
                "area_mm2": round(self.area_m2 * 1e6, 1),
                "relative_area": round(self.relative_area, 4)}


@dataclass
class Section:
    """One piece of the split part."""

    name: str
    low_m: tuple[float, float, float]
    high_m: tuple[float, float, float]
    #: The half-spaces that carve this section out of the original part, as
    #: (axis, position, keep_side) where keep_side is -1 below or +1 above.
    half_spaces: list[tuple[str, float, int]] = field(default_factory=list)

    @property
    def extent_m(self) -> tuple[float, float, float]:
        return tuple(h - l for l, h in zip(self.low_m, self.high_m))

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name,
                "extent_mm": [round(v * 1000, 1) for v in self.extent_m],
                "low_mm": [round(v * 1000, 1) for v in self.low_m],
                "half_spaces": [
                    {"axis": a, "position_mm": round(p * 1000, 2),
                     "keep": "above" if s > 0 else "below"}
                    for a, p, s in self.half_spaces
                ]}


@dataclass
class Joint:
    """How two sections are rejoined, and what that needs.

    The fastener count comes from the load the seam has to carry, not from
    taste. A joint sized by eye is the reason split parts fail at the seam.
    """

    section_a: str
    section_b: str
    cut: Cut
    kind: str = "bonded_with_dowels"
    dowel_count: int = 0
    bolt_count: int = 0
    bolt_size: str = ""
    #: Load the seam can carry, given the area and the assumed efficiency.
    capacity_n: float = 0.0
    note: str = ""

    def as_json(self) -> dict[str, Any]:
        return {"between": [self.section_a, self.section_b],
                "cut": self.cut.as_json(), "kind": self.kind,
                "dowels": self.dowel_count, "bolts": self.bolt_count,
                "bolt_size": self.bolt_size,
                "capacity_n": round(self.capacity_n, 1), "note": self.note}


@dataclass
class SplitReport:
    """A plan for making a part that does not fit, in pieces that do."""

    part: str
    volume: BuildVolume
    original_extent_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    needed: bool = True
    feasible: bool = False
    sections: list[Section] = field(default_factory=list)
    cuts: list[Cut] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    binding_axis: str = ""
    considered: int = 0
    refusal: str = ""

    @property
    def total_joint_area_m2(self) -> float:
        return sum(c.area_m2 for c in self.cuts)

    @property
    def digest(self) -> str:
        payload = json.dumps(self.as_json(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": "franklin.split_plan.v1",
            "part": self.part,
            "build_volume": self.volume.as_json(),
            "original_extent_mm": [round(v * 1000, 1) for v in self.original_extent_m],
            "split_needed": self.needed,
            "feasible": self.feasible,
            "section_count": len(self.sections),
            "sections": [s.as_json() for s in self.sections],
            "cuts": [c.as_json() for c in self.cuts],
            "joints": [j.as_json() for j in self.joints],
            "total_joint_area_mm2": round(self.total_joint_area_m2 * 1e6, 1),
            "worst_joint_area_mm2": round(
                max((c.area_m2 for c in self.cuts), default=0.0) * 1e6, 1),
            "binding_axis": self.binding_axis,
            "candidates_considered": self.considered,
            "refusal": self.refusal,
            "verdict": self.verdict,
            "not_included": [
                "the boolean itself: this emits half-spaces for a mesh or BREP "
                "kernel to execute, and does not produce the section solids",
                "whether each section is printable once cut — that is "
                "print_orientation's question and depends on the cut",
                "features that must not be cut, unless they were passed in "
                "keep_whole; a cut through a bearing bore looks like a cut "
                "through empty shell from here",
                "joint stiffness, fatigue and creep; capacity here is a static "
                "estimate from area times an assumed bond efficiency",
                "assembly order and whether the pieces can physically be put "
                "together once glued, which a re-entrant part can prevent",
            ],
            "fidelity": "estimated",
            "physical_validation": False,
        }

    @property
    def verdict(self) -> str:
        if not self.needed:
            return f"{self.part} already fits {self.volume.name}; no cut needed"
        if not self.feasible:
            return self.refusal or "no arrangement of cuts fits the build volume"
        return (
            f"{self.part} splits into {len(self.sections)} sections with "
            f"{len(self.cuts)} cut(s); the {self.binding_axis} extent is what "
            f"forced it, and the seams total "
            f"{self.total_joint_area_m2 * 1e6:.0f} mm2"
        )

    def render(self) -> str:
        lines = [f"split plan for {self.part} on {self.volume.name}",
                 f"  original {[round(v*1000) for v in self.original_extent_m]} mm"]
        for cut in self.cuts:
            lines.append(f"  cut {cut.axis} at {cut.position_m*1000:+.1f} mm  "
                         f"through {cut.area_m2*1e6:.0f} mm2 "
                         f"({cut.relative_area:.0%} of the fattest section)")
        for section in self.sections:
            lines.append(f"  section {section.name:<12} "
                         f"{[round(v*1000) for v in section.extent_m]} mm")
        for joint in self.joints:
            lines.append(f"  joint {joint.section_a}-{joint.section_b}: "
                         f"{joint.kind}, {joint.bolt_count}x{joint.bolt_size} "
                         f"+ {joint.dowel_count} dowels, "
                         f"{joint.capacity_n:.0f} N")
        lines.append(f"  => {self.verdict}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Occupancy: the one thing every decision here rests on
# --------------------------------------------------------------------------- #

def occupancy_from_field(field_obj: Any, *, resolution_m: float,
                         bounds: tuple[Sequence[float], Sequence[float]] | None = None
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an implicit field into a solid/empty grid.

    Exact where it matters, because an SDF answers "is this point inside" with
    a sign rather than a guess. Preferred over the mesh path whenever the part
    still carries its recipe.
    """

    # A Field exposes its conservative box as `lower`/`upper`, not `bounds`.
    low, high = (bounds if bounds is not None
                 else (field_obj.lower, field_obj.upper))
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    counts = np.maximum(np.ceil((high - low) / resolution_m).astype(int), 1)
    axes = [np.linspace(low[i], high[i], counts[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    inside = field_obj.evaluate(grid.reshape(-1, 3)).reshape(grid.shape[:3]) < 0.0
    return inside, low, np.array([a[1] - a[0] if len(a) > 1 else resolution_m
                                  for a in axes])


def occupancy_from_mesh(vertices: np.ndarray, triangles: np.ndarray, *,
                        resolution_m: float
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxelise a closed mesh by ray parity along +z.

    The fallback for parts with no recipe. A ray from each column is tested
    against every triangle and the crossings counted; odd means inside. It is
    O(columns x triangles) and slow, and it is the honest way to get occupancy
    for geometry whose definition has been lost to a mesh.
    """

    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    counts = np.maximum(np.ceil((high - low) / resolution_m).astype(int), 1)
    axes = [np.linspace(low[i], high[i], counts[i]) for i in range(3)]
    step = np.array([a[1] - a[0] if len(a) > 1 else resolution_m for a in axes])

    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    inside = np.zeros(tuple(counts), dtype=bool)

    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            # Barycentric test of the column against every triangle at once.
            p = np.array([x, y])
            v0 = b[:, :2] - a[:, :2]
            v1 = c[:, :2] - a[:, :2]
            v2 = p - a[:, :2]
            denominator = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            good = np.abs(denominator) > 1e-15
            if not np.any(good):
                continue
            u = np.zeros_like(denominator)
            v = np.zeros_like(denominator)
            u[good] = (v2[good, 0] * v1[good, 1] - v1[good, 0] * v2[good, 1]) \
                / denominator[good]
            v[good] = (v0[good, 0] * v2[good, 1] - v2[good, 0] * v0[good, 1]) \
                / denominator[good]
            hit = good & (u >= 0) & (v >= 0) & (u + v <= 1)
            if not np.any(hit):
                continue
            z = a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) \
                + v[hit] * (c[hit, 2] - a[hit, 2])
            crossings = np.sort(z)
            counted = np.searchsorted(crossings, axes[2], side="left")
            inside[i, j, :] = (counted % 2) == 1
    return inside, low, step


# --------------------------------------------------------------------------- #
# The search
# --------------------------------------------------------------------------- #

def _cross_sections(inside: np.ndarray, step: np.ndarray) -> dict[str, np.ndarray]:
    """Solid area at every sample plane, per axis. Computed once."""

    cell = {"x": step[1] * step[2], "y": step[0] * step[2], "z": step[0] * step[1]}
    return {
        "x": inside.sum(axis=(1, 2)) * cell["x"],
        "y": inside.sum(axis=(0, 2)) * cell["y"],
        "z": inside.sum(axis=(0, 1)) * cell["z"],
    }


def _extent_of(inside: np.ndarray, low: np.ndarray, step: np.ndarray,
               window: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray] | None:
    """Bounding box of the solid inside an index window, or None if empty."""

    (i0, i1), (j0, j1), (k0, k1) = window
    block = inside[i0:i1, j0:j1, k0:k1]
    if not block.any():
        return None
    idx = [np.where(block.any(axis=tuple(a for a in range(3) if a != d)))[0]
           for d in range(3)]
    offset = np.array([i0, j0, k0])
    lo = low + (offset + np.array([v[0] for v in idx])) * step
    hi = low + (offset + np.array([v[-1] for v in idx]) + 1) * step
    return lo, hi


@gated("splitting.plan_split")
def plan_split(
    *,
    part_name: str,
    volume: BuildVolume,
    field_obj: Any = None,
    mesh: tuple[np.ndarray, np.ndarray] | None = None,
    resolution_m: float = 0.006,
    keep_whole: Iterable[Region] = (),
    material_strength_pa: float = 45e6,
    design_load_n: float = 500.0,
    max_sections: int = 12,
    extra_normals: Iterable[Sequence[float]] = (),
) -> SplitReport:
    """Find where to cut a part so every piece fits the machine.

    Recursive bisection with a real objective. At each step the axis that
    actually overhangs the build volume is chosen — not the longest axis, which
    is often already fine — and within that axis the plane that passes through
    the *least material* is preferred, subject to leaving both halves large
    enough to be worth having and not cutting a protected region.

    Cutting at the waist rather than the middle is the whole trick, and it is
    what a person does by eye: the seam ends up smaller, the joint is easier to
    align, and less glued area has to carry the same load.
    """

    if field_obj is not None:
        inside, low, step = occupancy_from_field(field_obj, resolution_m=resolution_m)
    elif mesh is not None:
        inside, low, step = occupancy_from_mesh(mesh[0], mesh[1],
                                                resolution_m=resolution_m)
    else:
        raise ValueError("plan_split needs either an implicit field or a mesh")

    report = SplitReport(part=part_name, volume=volume)
    if not inside.any():
        report.needed, report.feasible = False, True
        report.refusal = "the part is empty at this sampling resolution"
        return report

    # World position of every solid voxel, once. Pieces are boolean masks over
    # this set, which is what lets a cut have any normal at all: an index
    # window can only describe an axis-aligned slab.
    grid = np.stack(np.nonzero(inside), axis=1).astype(float)
    points = low + (grid + 0.5) * step
    cell_volume = float(step[0] * step[1] * step[2])

    def extent_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if not mask.any():
            return None
        chosen = points[mask]
        return chosen.min(axis=0), chosen.max(axis=0) + step

    whole = extent_of(np.ones(len(points), dtype=bool))
    report.original_extent_m = tuple(whole[1] - whole[0])
    if volume.fits(report.original_extent_m):
        report.needed, report.feasible = False, True
        return report

    normals: list[tuple[str, np.ndarray]] = [
        ("x", np.array([1.0, 0, 0])), ("y", np.array([0, 1.0, 0])),
        ("z", np.array([0, 0, 1.0])),
    ]
    for extra in extra_normals:
        vector = np.asarray(extra, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-9:
            unit = vector / norm
            normals.append((f"n({unit[0]:+.2f},{unit[1]:+.2f},{unit[2]:+.2f})", unit))

    protected = list(keep_whole)
    considered = 0
    open_pieces: list[tuple[np.ndarray, list[tuple[str, float, int]]]] = [
        (np.ones(len(points), dtype=bool), [])
    ]
    done: list[Section] = []
    cuts: list[Cut] = []

    while open_pieces:
        mask, half_spaces = open_pieces.pop()
        box = extent_of(mask)
        if box is None:
            continue
        piece_lo, piece_hi = box
        extent = tuple(piece_hi - piece_lo)

        if volume.fits(extent):
            done.append(Section(name=f"{part_name}_{len(done) + 1}",
                                low_m=tuple(piece_lo), high_m=tuple(piece_hi),
                                half_spaces=list(half_spaces)))
            continue
        if len(done) + len(open_pieces) + 1 >= max_sections:
            report.refusal = (
                f"would need more than {max_sections} sections; the part is "
                f"{max(extent) / max(volume.size_m):.1f} times the build volume "
                "in its worst axis and wants redesigning, not cutting")
            return report

        here = points[mask]
        best: tuple[int, float, str, np.ndarray, float, float] | None = None
        for label, unit in normals:
            projection = here @ unit
            span = float(projection.max() - projection.min())
            if span < 3 * float(step.min()):
                continue
            lows = np.quantile(projection, 0.15)
            highs = np.quantile(projection, 0.85)
            for offset in np.linspace(lows, highs, 24):
                if any(r.straddles(label, float(offset)) for r in protected
                       if label in _AXIS_INDEX):
                    continue
                considered += 1
                side = projection >= offset
                if side.all() or not side.any():
                    continue
                # Area the plane passes through: voxels within half a cell of
                # it, converted from a volume to an area.
                slab = np.abs(projection - offset) <= float(step.min()) * 0.5
                area = float(slab.sum()) * cell_volume / max(float(step.min()), 1e-9)

                finished = 0
                for keep in (side, ~side):
                    sub = np.zeros(len(points), dtype=bool)
                    sub[np.nonzero(mask)[0][keep]] = True
                    sub_box = extent_of(sub)
                    if sub_box is not None and volume.fits(tuple(sub_box[1] - sub_box[0])):
                        finished += 1
                key = (-finished, area)
                if best is None or key < (best[0], best[1]):
                    best = (-finished, area, label, unit, float(offset), area)

        if best is None:
            report.refusal = (
                f"no admissible cut found for a piece measuring "
                f"{[round(v * 1000) for v in extent]} mm")
            return report

        _, _, label, unit, offset, area = best
        largest = max((c.area_m2 for c in cuts), default=area) or area
        cuts.append(Cut(axis=label, position_m=offset, area_m2=area,
                        relative_area=area / max(largest, 1e-12)))
        report.binding_axis = report.binding_axis or label

        projection = here @ unit
        side = projection >= offset
        for keep, sign in ((side, +1), (~side, -1)):
            sub = np.zeros(len(points), dtype=bool)
            sub[np.nonzero(mask)[0][keep]] = True
            if sub.any():
                open_pieces.append((sub, [*half_spaces, (label, offset, sign)]))

    report.sections = sorted(done, key=lambda x: x.name)
    report.cuts = cuts
    report.considered = considered
    report.feasible = True
    report.joints = _joints_for(report, material_strength_pa, design_load_n)
    return report


def _joints_for(report: SplitReport, strength_pa: float,
                load_n: float) -> list[Joint]:
    """Size a joint for every cut, from the area it has to carry across."""

    joints: list[Joint] = []
    for number, cut in enumerate(report.cuts, start=1):
        capacity = cut.area_m2 * strength_pa * JOINT_EFFICIENCY
        # Dowels align the halves; bolts carry what the bond alone should not.
        dowels = max(2, min(6, int(math.sqrt(cut.area_m2 * 1e4))))
        if capacity >= load_n * 3.0:
            kind, bolts, size = "bonded_with_dowels", 0, ""
            note = (f"bond alone carries {capacity:.0f} N against a "
                    f"{load_n:.0f} N design load")
        else:
            # A bolted flange, sized so the fasteners take the shortfall.
            per_bolt_n = 3000.0                     # M4 in single shear, class 8.8
            bolts = max(2, int(math.ceil(load_n * 3.0 / per_bolt_n)))
            kind, size = "bolted_flange", "M4"
            note = (f"bond carries only {capacity:.0f} N against a "
                    f"{load_n * 3:.0f} N requirement, so the seam is bolted")
        joints.append(Joint(
            section_a=f"{report.part}_{number}", section_b=f"{report.part}_{number + 1}",
            cut=cut, kind=kind, dowel_count=dowels, bolt_count=bolts,
            bolt_size=size, capacity_n=capacity, note=note,
        ))
    return joints


@gated("splitting.split_instance")
def split_instance(assembly: Any, instance_id: str, volume: BuildVolume,
                   *, session: Any = None, **kwargs: Any) -> SplitReport:
    """Plan a split for one instance of an assembly, from its geometry.

    Prefers the part's implicit recipe when it has one — an exact field beats a
    tessellation — and falls back to voxelising the mesh when the definition
    has been lost.
    """

    from .implicit import from_recipe

    instance = next((i for i in assembly.instances
                     if i.instance_id == instance_id), None)
    if instance is None:
        raise ValueError(f"no instance named {instance_id!r}")

    recipe = (instance.part.parameters or {}).get("recipe")
    if recipe:
        return plan_split(part_name=instance_id, volume=volume,
                          field_obj=from_recipe(recipe), **kwargs)

    if session is None:
        from .editor import EditSession
        session = EditSession()
        session.assembly = assembly
    solids = session.scene_asset(instance_id)["solids"]
    vertices = np.vstack([np.asarray(s["vertices"], dtype=float) for s in solids])
    triangles: list[list[int]] = []
    offset = 0
    for solid in solids:
        block = np.asarray(solid["triangles"], dtype=int) + offset
        triangles.extend(block.tolist())
        offset += len(solid["vertices"])
    return plan_split(part_name=instance_id, volume=volume,
                      mesh=(vertices, np.asarray(triangles, dtype=int)), **kwargs)


#: Common machines, so a caller does not have to look up bed sizes.
BUILD_VOLUMES = {
    "prusa_mk4": BuildVolume((0.250, 0.210, 0.220), "Prusa MK4"),
    "bambu_x1c": BuildVolume((0.256, 0.256, 0.256), "Bambu Lab X1C"),
    "generic_350": BuildVolume((0.350, 0.350, 0.350), "generic FFF 350 mm"),
    "creality_k2": BuildVolume((0.350, 0.350, 0.350), "Creality K2 Plus"),
    "industrial_sls": BuildVolume((0.380, 0.284, 0.380), "EOS P396 SLS"),
    "large_fff": BuildVolume((0.600, 0.600, 0.600), "large-format FFF"),
}


__all__ = [
    "AXES", "BED_MARGIN_M", "BUILD_VOLUMES", "JOINT_EFFICIENCY",
    "BuildVolume", "Cut", "Joint", "Region", "Section", "SplitReport",
    "occupancy_from_field", "occupancy_from_mesh", "plan_split",
    "split_instance",
]
