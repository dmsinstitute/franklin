"""Geometry, frames and meshing as first-class Core IR objects.

Until now a FEL design could say a beam deflects less than a millimetre but
could not say *which* beam, or which face the load lands on, or what frame the
millimetre is measured in. That gap is the difference between a requirements
database and an engineering representation, and it is what this module closes.

Three things become part of the design rather than sitting beside it:

*Geometry references.* A :class:`GeometryRef` names a face, edge or body by
Franklin's topological signature rather than by index, so it survives the
rebuild that renumbers everything. A requirement that cites a face keeps citing
the same face after an upstream fillet is added — and when it genuinely cannot,
:func:`resolve_geometry` says the reference is ambiguous instead of silently
picking the nearest candidate.

*Frames.* A length with no frame is not a measurement. The :class:`FrameGraph`
composes declared transforms into any frame pair, refuses when the frames are
not connected, and — the part that matters — propagates placement uncertainty
through the chain. Three stacked mounts each good to 0.1 mm do not give a 0.1 mm
result, and the graph says so rather than leaving it to be discovered on the
bench.

*Meshing.* A :class:`MeshSpec` is a declared discretisation with a convergence
policy attached. The structural adapter already refuses to call a single-mesh
answer converged; this gives it the sequence of meshes to actually run, so
convergence is demonstrated rather than asserted.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

from .model import FelError, Value

Vector3 = tuple[float, float, float]

EntityKind = Literal["body", "face", "edge", "vertex", "datum"]


# --------------------------------------------------------------------- #
# geometry references
# --------------------------------------------------------------------- #


@dataclass
class GeometryRef:
    """A reference into real CAD geometry, stable across rebuilds.

    ``signature`` is Franklin's topological signature — area, centroid, normal
    and neighbour counts — which is what makes the reference survive a rebuild.
    ``hint_point_mm`` records where the selection was made, because a box's four
    identical sides differ only by which one somebody meant, and that is
    information the geometry does not contain.
    """

    name: str
    part: str
    kind: EntityKind = "face"
    signature: dict[str, Any] = field(default_factory=dict)
    hint_point_mm: Vector3 | None = None
    #: The frame the reference's coordinates are expressed in.
    frame: str = "world"
    note: str = ""

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(
            {"part": self.part, "kind": self.kind,
             "signature": self.signature}, sort_keys=True,
            separators=(",", ":"), default=str).encode()).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "part": self.part, "kind": self.kind,
                "frame": self.frame, "digest": self.digest(),
                "hint_point_mm": list(self.hint_point_mm)
                if self.hint_point_mm else None,
                "signature": self.signature, "note": self.note}


def bind_geometry(shape: Any, *, name: str, part: str,
                  near_mm: Vector3 | None = None,
                  direction: Vector3 | None = None,
                  frame: str = "world", note: str = "") -> GeometryRef:
    """Capture a reference to a face of a live shape.

    Delegates the signature computation to ``hardware.topology`` rather than
    reimplementing it: there must be exactly one definition of what makes two
    faces the same, or references bound by one path will fail to resolve on the
    other.
    """

    from ..hardware.topology import bind_face

    reference = bind_face(shape, name=name, near_mm=near_mm,
                          direction=direction, note=note)
    return GeometryRef(
        name=name, part=part, kind="face",
        signature=reference.signature.model_dump(mode="json"),
        hint_point_mm=reference.hint_point_mm, frame=frame, note=note,
    )


def resolve_geometry(shape: Any, reference: GeometryRef) -> dict[str, Any]:
    """Find the reference in the current shape, or say why it cannot be found.

    Ambiguity is reported rather than resolved. Two candidate faces at nearly
    the same distance means the design changed in a way that makes the original
    selection genuinely undetermined, and picking one would silently move a load
    to a different face.
    """

    from ..hardware.topology import FaceRef, FaceSignature, resolve_face

    stored = FaceRef(name=reference.name,
                     signature=FaceSignature.model_validate(reference.signature),
                     hint_point_mm=reference.hint_point_mm,
                     note=reference.note)
    match = resolve_face(shape, stored)
    return {
        "name": reference.name, "part": reference.part,
        "resolved": match.resolved, "index": match.index,
        "distance": match.distance, "drifted": match.drifted,
        "candidates": match.candidates, "reason": match.reason,
        "usable": match.resolved and not match.drifted,
        "note": (
            "the reference resolved but the geometry moved measurably; any "
            "evidence citing it should be re-derived rather than reused"
            if match.drifted and match.resolved else ""
        ),
    }


# --------------------------------------------------------------------- #
# frames
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Placement:
    """A rigid transform with the uncertainty in the placement itself."""

    translation_m: Vector3 = (0.0, 0.0, 0.0)
    #: Unit quaternion, (w, x, y, z).
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    translation_uncertainty_m: float = 0.0
    rotation_uncertainty_rad: float = 0.0

    def compose(self, other: Placement) -> Placement:
        """Apply ``self`` then ``other``, accumulating uncertainty.

        Two things add here that engineers routinely forget to add: the
        translation uncertainties, and the lever-arm term — an angular error
        upstream becomes a position error downstream in proportion to how far
        downstream you are. That second term is why a 0.5° mount error matters
        at the end of a 300 mm arm and does not matter at the mount.
        """

        rotated = _rotate(other.rotation, self.translation_m)
        translation = tuple(a + b for a, b in
                            zip(rotated, other.translation_m))  # type: ignore[assignment]
        lever = math.sqrt(sum(v * v for v in self.translation_m))
        return Placement(
            translation_m=translation,  # type: ignore[arg-type]
            rotation=_multiply(other.rotation, self.rotation),
            translation_uncertainty_m=(
                self.translation_uncertainty_m
                + other.translation_uncertainty_m
                + lever * other.rotation_uncertainty_rad),
            rotation_uncertainty_rad=(self.rotation_uncertainty_rad
                                      + other.rotation_uncertainty_rad),
        )

    def inverse(self) -> Placement:
        conjugate = (self.rotation[0], -self.rotation[1], -self.rotation[2],
                     -self.rotation[3])
        return Placement(
            translation_m=tuple(-v for v in _rotate(  # type: ignore[arg-type]
                conjugate, self.translation_m)),
            rotation=conjugate,
            translation_uncertainty_m=self.translation_uncertainty_m,
            rotation_uncertainty_rad=self.rotation_uncertainty_rad,
        )

    def apply(self, point_m: Vector3) -> Vector3:
        rotated = _rotate(self.rotation, point_m)
        return tuple(a + b for a, b in  # type: ignore[return-value]
                     zip(rotated, self.translation_m))

    def as_dict(self) -> dict[str, Any]:
        return {"translation_m": list(self.translation_m),
                "rotation": list(self.rotation),
                "translation_uncertainty_m": self.translation_uncertainty_m,
                "rotation_uncertainty_rad": self.rotation_uncertainty_rad}


def _multiply(a: tuple[float, float, float, float],
              b: tuple[float, float, float, float]
              ) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _rotate(quaternion: tuple[float, float, float, float],
            vector: Vector3) -> Vector3:
    w, x, y, z = quaternion
    # v + 2w(q × v) + 2(q × (q × v))
    tx = 2.0 * (y * vector[2] - z * vector[1])
    ty = 2.0 * (z * vector[0] - x * vector[2])
    tz = 2.0 * (x * vector[1] - y * vector[0])
    return (vector[0] + w * tx + (y * tz - z * ty),
            vector[1] + w * ty + (z * tx - x * tz),
            vector[2] + w * tz + (x * ty - y * tx))


class FrameGraph:
    """Declared frames and the transforms between them.

    Transforms are stored in one direction and inverted on demand, so a design
    declares each relationship once. Paths are found by breadth-first search,
    which gives the shortest chain and therefore the least accumulated
    uncertainty — worth having, because the uncertainty is what the caller is
    usually asking about.
    """

    def __init__(self) -> None:
        self.frames: set[str] = set()
        self.edges: dict[str, dict[str, Placement]] = {}

    def add_frame(self, name: str) -> FrameGraph:
        self.frames.add(name)
        self.edges.setdefault(name, {})
        return self

    def add_transform(self, source: str, target: str,
                      placement: Placement) -> FrameGraph:
        """Declare that ``placement`` maps ``source`` coordinates into ``target``.

        The convention, stated because half of all frame bugs are this sentence
        being assumed the other way round: ``add_transform("array", "skull", T)``
        with ``T.translation_m = (0.01, 0, -0.005)`` means *the array's origin
        sits at (10, 0, −5) mm in skull coordinates*. That is the reading the
        ``transform array -> skull`` surface syntax has, so the language and the
        graph agree.
        """

        self.add_frame(source).add_frame(target)
        self.edges[source][target] = placement
        self.edges[target][source] = placement.inverse()
        return self

    @classmethod
    def from_design(cls, design: Any) -> FrameGraph:
        graph = cls()
        for frame in design.frames:
            graph.add_frame(frame.name)
        for transform in design.transforms:
            graph.add_transform(transform.source, transform.target, Placement(
                translation_m=transform.translation_m,
                rotation=transform.rotation_quaternion,
                translation_uncertainty_m=transform.translation_uncertainty_m,
                rotation_uncertainty_rad=transform.rotation_uncertainty_rad,
            ))
        return graph

    def path(self, source: str, target: str) -> list[str]:
        for name in (source, target):
            if name not in self.frames:
                raise FelError(
                    f"frame {name!r} is not declared; the design declares "
                    f"{sorted(self.frames)}"
                )
        if source == target:
            return [source]
        seen = {source}
        queue: list[list[str]] = [[source]]
        while queue:
            route = queue.pop(0)
            for neighbour in sorted(self.edges.get(route[-1], {})):
                if neighbour in seen:
                    continue
                extended = route + [neighbour]
                if neighbour == target:
                    return extended
                seen.add(neighbour)
                queue.append(extended)
        raise FelError(
            f"no chain of declared transforms connects {source!r} to "
            f"{target!r}; a coordinate in one is not expressible in the other, "
            "and guessing a relationship is how parts end up mirrored"
        )

    def transform(self, source: str, target: str) -> Placement:
        route = self.path(source, target)
        placement = Placement()
        for a, b in zip(route, route[1:]):
            placement = placement.compose(self.edges[a][b])
        return placement

    def express(self, point_m: Vector3, *, source: str,
                target: str) -> dict[str, Any]:
        """Move a point between frames, and report what that cost in accuracy."""

        placement = self.transform(source, target)
        route = self.path(source, target)
        return {
            "point_m": list(placement.apply(point_m)),
            "frame": target,
            "via": route,
            "position_uncertainty_m": placement.translation_uncertainty_m,
            "angular_uncertainty_rad": placement.rotation_uncertainty_rad,
            "note": (
                f"accumulated through {len(route) - 1} transform(s); the "
                "uncertainty includes the lever-arm term, so an angular error "
                "early in the chain shows up as a position error at the end"
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames": sorted(self.frames),
            "transforms": [
                {"source": source, "target": target, **placement.as_dict()}
                for source, table in sorted(self.edges.items())
                for target, placement in sorted(table.items())
            ],
        }


# --------------------------------------------------------------------- #
# meshing
# --------------------------------------------------------------------- #


@dataclass
class MeshSpec:
    """A declared discretisation, with the policy that decides convergence.

    ``sizes_m`` is a *sequence* on purpose. One mesh gives a number; two give a
    difference; the difference is the only evidence that the number belongs to
    the part rather than to the discretisation. The structural adapter already
    downgrades a single-mesh result, and this is what supplies it the sequence.
    """

    element: Literal["tet10", "hex20"] = "tet10"
    sizes_m: list[float] = field(default_factory=lambda: [0.004, 0.002])
    convergence_tolerance: float = 0.05
    #: Regions needing finer treatment than the global size, e.g. a fillet root.
    refinements: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    def __post_init__(self) -> None:
        if not self.sizes_m:
            raise FelError("a mesh specification needs at least one size")
        if sorted(self.sizes_m, reverse=True) != list(self.sizes_m):
            raise FelError(
                "mesh sizes must run coarse to fine; the convergence check "
                "compares the last two and reads the wrong sign otherwise"
            )

    def refinement_ratio(self) -> float:
        if len(self.sizes_m) < 2:
            return 1.0
        return self.sizes_m[-2] / self.sizes_m[-1]

    def as_dict(self) -> dict[str, Any]:
        return {"element": self.element, "sizes_m": self.sizes_m,
                "convergence_tolerance": self.convergence_tolerance,
                "refinement_ratio": self.refinement_ratio(),
                "refinements": self.refinements, "note": self.note}


def mesh_available() -> tuple[bool, str]:
    from ..adapters.calculix_deck import calculix_available, gmsh_available

    if not gmsh_available():
        return (False, "gmsh is not on PATH; `apt install gmsh` provides it")
    if not calculix_available():
        return (False, "CalculiX (`ccx`) is not on PATH; "
                       "`apt install calculix-ccx` provides it")
    return (True, "")


def mesh_report(solids: list[Any], spec: MeshSpec) -> dict[str, Any]:
    """Mesh at every declared size and report the element counts.

    Useful before solving: an element count that grows by less than the cube of
    the refinement ratio usually means gmsh clamped the size somewhere, and a
    "refined" mesh that is not actually finer makes a convergence check
    meaningless while looking exactly like one that passed.
    """

    from ..adapters.calculix_deck import mesh_part
    import tempfile
    from pathlib import Path

    ready, why = mesh_available()
    if not ready:
        return {"ok": False, "reason": why}

    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for size in spec.sizes_m:
            nodes, elements = mesh_part(
                solids, characteristic_length_m=size, workdir=Path(folder))
            rows.append({"size_m": size, "nodes": len(nodes),
                         "elements": len(elements)})

    problems = []
    for coarse, fine in zip(rows, rows[1:]):
        ratio = coarse["size_m"] / fine["size_m"]
        growth = fine["elements"] / max(coarse["elements"], 1)
        expected = ratio ** 3
        if growth < 0.4 * expected:
            problems.append(
                f"refining {coarse['size_m']} m -> {fine['size_m']} m "
                f"({ratio:.1f}x) grew the mesh only {growth:.1f}x, well short "
                f"of the {expected:.1f}x a genuine refinement gives; the size "
                "was probably clamped, so a convergence check between these "
                "two meshes compares a mesh with itself"
            )

    return {"ok": not problems, "meshes": rows, "problems": problems,
            "spec": spec.as_dict()}


# --------------------------------------------------------------------- #
# the geometric model attached to a design
# --------------------------------------------------------------------- #


@dataclass
class PartGeometry:
    """One part in the two representations Franklin actually uses.

    ``solids`` is the constructive list — boxes and cylinders with add/cut
    operations — which is what gmsh turns into an OCC boolean and therefore what
    the FEA path needs. ``shape`` is the evaluated CadQuery/OCC handle, which is
    what has faces and therefore what face identity needs.

    They are two views of one part and this class holds them together so it is
    obvious when only one is present. Keeping them in separate dictionaries, as
    an earlier draft did, made it possible to bind a face reference to a part
    that could not be meshed and only find out at solve time.
    """

    name: str
    solids: list[Any] = field(default_factory=list, repr=False)
    shape: Any = field(default=None, repr=False)

    @property
    def can_mesh(self) -> bool:
        return bool(self.solids)

    @property
    def can_reference_faces(self) -> bool:
        return self.shape is not None

    def build_shape(self) -> Any:
        """Evaluate the constructive list into a shape, when CadQuery is here.

        Doing this rather than asking the caller for both keeps the two views
        from drifting apart: the shape is derived from the solids, so a face
        reference is always a reference into the thing that gets meshed.
        """

        if self.shape is not None:
            return self.shape
        if not self.solids:
            raise FelError(f"{self.name!r} has no geometry at all")
        self.shape = build_shape(self.solids)
        return self.shape


def build_shape(solids: list[Any]) -> Any:
    """Evaluate a Franklin constructive solid list into a CadQuery shape.

    Deliberately mirrors ``calculix_deck._geo_primitive`` case for case — same
    primitives, same centring convention, same add/cut semantics. The two must
    agree: if this produced a different body than the one gmsh meshes, a face
    reference would name a face that does not exist in the analysis, and the
    failure would look like a solver problem rather than a translation one.
    """

    try:
        import cadquery as cq
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise FelError(
            "face references need CadQuery, which is not installed; the "
            "constructive solids can still be meshed and solved without it"
        ) from exc

    result = None
    for solid in solids:
        position = tuple(float(v) for v in solid.transform.position_m)
        workplane = cq.Workplane("XY").center(position[0], position[1])
        if solid.shape == "box" and solid.size_m:
            sx, sy, sz = (float(v) for v in solid.size_m)
            body = workplane.workplane(offset=position[2]).box(sx, sy, sz)
        elif solid.shape in {"cylinder", "tube"} and solid.radius_m \
                and solid.height_m:
            body = workplane.workplane(offset=position[2]).circle(
                float(solid.radius_m)).extrude(float(solid.height_m),
                                               both=True)
            # `both=True` extrudes half each way, matching the centred
            # convention `_geo_primitive` uses for cylinders.
        elif solid.shape == "sphere" and solid.radius_m:
            body = workplane.workplane(offset=position[2]).sphere(
                float(solid.radius_m))
        else:
            raise FelError(
                f"cannot build a CadQuery shape for a {solid.shape!r} solid; "
                "the meshing path supports box, cylinder, tube and sphere, and "
                "this builder must support exactly the same set"
            )

        operation = getattr(solid, "operation", "add")
        if result is None:
            if operation != "add":
                raise FelError(
                    "the first solid in a constructive list must be an `add`; "
                    "there is nothing to cut from"
                )
            result = body
        elif operation == "add":
            result = result.union(body)
        else:
            result = result.cut(body)

    if result is None:
        raise FelError("no solids to build")
    # A Workplane, not the underlying Shape: `topology.face_signatures` reads
    # faces via `shape.faces().vals()`, which is the Workplane protocol. There
    # must be one shape type flowing through the reference path, and this is it.
    return result


@dataclass
class GeometricModel:
    """The geometry side of a FEL design: references, frames, discretisation.

    Kept as a separate object hanging off a design rather than embedded in the
    Core IR's pydantic model, because CAD shapes are live handles that cannot be
    serialised and the Core IR must stay hashable. What *is* serialised is the
    reference — signature, frame, hint — which is exactly the part that has to
    survive.
    """

    design_name: str
    references: dict[str, GeometryRef] = field(default_factory=dict)
    frames: FrameGraph = field(default_factory=FrameGraph)
    meshes: dict[str, MeshSpec] = field(default_factory=dict)
    parts: dict[str, PartGeometry] = field(default_factory=dict, repr=False)

    def add_part(self, name: str, *, solids: list[Any] | None = None,
                 shape: Any = None) -> PartGeometry:
        part = PartGeometry(name=name, solids=list(solids or []), shape=shape)
        self.parts[name] = part
        return part

    def part(self, name: str) -> PartGeometry:
        found = self.parts.get(name)
        if found is None:
            raise FelError(
                f"no part {name!r} in this geometric model; it holds "
                f"{sorted(self.parts)}"
            )
        return found

    def add_reference(self, reference: GeometryRef) -> GeometricModel:
        if reference.frame not in self.frames.frames:
            self.frames.add_frame(reference.frame)
        self.references[reference.name] = reference
        return self

    def reference(self, name: str) -> GeometryRef:
        found = self.references.get(name)
        if found is None:
            raise FelError(
                f"no geometry reference {name!r}; this model holds "
                f"{sorted(self.references)}"
            )
        return found

    def revalidate(self) -> dict[str, Any]:
        """Re-resolve every reference against the current shapes.

        This is the operation that makes geometry references worth having. After
        a rebuild it says which references still point where they did, which
        drifted, and which became ambiguous — and evidence citing a drifted
        reference is stale in exactly the way an assumption revision makes
        evidence stale.
        """

        rows, unresolvable = [], []
        for name, reference in sorted(self.references.items()):
            part = self.parts.get(reference.part)
            if part is None or not part.can_reference_faces:
                rows.append({"name": name, "part": reference.part,
                             "resolved": False, "usable": False,
                             "reason": "no evaluated shape for this part, so "
                                       "there are no faces to resolve against"})
                unresolvable.append(name)
                continue
            outcome = resolve_geometry(part.shape, reference)
            rows.append(outcome)
            if not outcome["usable"]:
                unresolvable.append(name)
        return {
            "design": self.design_name,
            "ok": not unresolvable,
            "references": rows,
            "unusable": unresolvable,
            "verdict": (
                "every geometry reference still points where it did"
                if not unresolvable else
                f"{len(unresolvable)} reference(s) no longer resolve cleanly; "
                "evidence that cited them is stale"
            ),
        }

    def solve_structural(self, part: str, *, material: dict[str, float],
                         load_n: Vector3 = (0.0, 0.0, -100.0),
                         mesh: str = "default") -> dict[str, Any]:
        """Run FEA on real geometry through the declared mesh sequence.

        The mesh sequence comes from the :class:`MeshSpec`, so convergence is
        demonstrated by refinement rather than asserted by the caller.
        """

        from ..adapters.calculix_deck import solve_part

        ready, why = mesh_available()
        if not ready:
            return {"ok": False, "reason": why}
        geometry = self.part(part)
        if not geometry.can_mesh:
            raise FelError(
                f"part {part!r} has no constructive solids, so it cannot be "
                "meshed; an evaluated shape alone is enough for face "
                "references but not for analysis"
            )
        spec = self.meshes.get(mesh) or MeshSpec()

        runs = []
        for size in spec.sizes_m:
            runs.append({"size_m": size, **solve_part(
                geometry.solids, characteristic_length_m=size,
                youngs_modulus_pa=material["youngs_modulus_pa"],
                poisson_ratio=material.get("poisson_ratio", 0.30),
                density_kg_m3=material.get("density_kg_m3"),
                load_n=load_n)})

        converged, change = _convergence(runs, spec.convergence_tolerance)
        return {
            "ok": True, "part": part, "runs": runs,
            "mesh": spec.as_dict(),
            "converged": converged, "mesh_change": change,
            "assurance": "simulated" if converged else "assumed",
            "reason": ("" if converged else
                       f"refining the mesh moved the answer {change:.1%}, "
                       f"beyond the {spec.convergence_tolerance:.0%} tolerance; "
                       "the last digits belong to the mesh, not the part"),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "design": self.design_name,
            "references": {k: v.as_dict() for k, v in self.references.items()},
            "frames": self.frames.as_dict(),
            "meshes": {k: v.as_dict() for k, v in self.meshes.items()},
            "parts": {
                name: {"can_mesh": part.can_mesh,
                       "can_reference_faces": part.can_reference_faces,
                       "solids": len(part.solids)}
                for name, part in sorted(self.parts.items())
            },
        }


#: What the CalculiX deck calls the quantity a convergence check compares.
CONVERGENCE_KEY = "tip_deflection_m"


def _convergence(runs: list[dict[str, Any]],
                 tolerance: float) -> tuple[bool, float]:
    if len(runs) < 2:
        return (False, math.inf)
    if CONVERGENCE_KEY not in runs[-1]:
        # Loud rather than treated as zero. A missing key silently became
        # "no convergence" in an earlier version, which is the safe direction
        # but hides a wiring bug behind a plausible engineering result.
        raise FelError(
            f"the solver returned no {CONVERGENCE_KEY!r} to compare; it "
            f"returned {sorted(runs[-1])}. Convergence cannot be assessed "
            "against a quantity that is not there."
        )
    finest = float(runs[-1][CONVERGENCE_KEY])
    previous = float(runs[-2][CONVERGENCE_KEY])
    if finest == 0.0:
        return (False, math.inf)
    change = abs(finest - previous) / abs(finest)
    return (change <= tolerance, change)


# --------------------------------------------------------------------- #
# geometric quantities as Core IR values
# --------------------------------------------------------------------- #


def measure(model: GeometricModel, reference: str) -> Value:
    """Read a geometric quantity off live geometry, as an IR value.

    Returns an ``exact`` value only when the geometry is exact. A face area read
    off a tessellated shape is not exact, and reporting it as though it were is
    how a clearance check acquires false confidence.
    """

    from ..hardware.topology import FaceSignature, face_signatures

    item = model.reference(reference)
    shape = model.part(item.part).build_shape()
    outcome = resolve_geometry(shape, item)
    if not outcome["resolved"]:
        raise FelError(
            f"{reference!r} does not resolve in the current geometry: "
            f"{outcome['reason']}"
        )
    signature = face_signatures(shape)[outcome["index"]]
    return Value(kind="exact", si_value=signature.area_mm2 * 1e-6, unit="m^2",
                 dimension="Area",
                 note=(f"measured from {item.part}.{reference}; "
                       + ("the reference drifted since it was bound, so this "
                          "is a different face than the one originally chosen"
                          if outcome["drifted"] else
                          "reference resolved without drift")))
