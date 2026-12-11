"""Naming a face so it survives a rebuild — and refusing when it cannot.

This is the topological naming problem, and it is the reason every reference in
:mod:`physical_agent.hardware.associativity` resolves to a box, a circle or a
frame rather than to a face. An index into a kernel's face list is not a name.
Insert a fillet upstream and face 7 becomes face 9; the reference still
resolves, still returns a face, and now points somewhere else. It fails
silently, which is the worst way for a reference to fail — a shell opening
migrates to a different wall and the part still builds.

Every CAD system has this problem and none has solved it outright. What can be
done, and what this does, is give up on identity-by-position and use
**identity-by-signature**: describe a face by properties it carries itself —
surface type, area, outward normal, centroid, how many loops bound it — and
find it again by matching. Those properties are invariant under edits that do
not touch that face, which is exactly the condition under which a reference
should survive.

The important half is the failure behaviour, because signature matching has two
ways to go wrong and both must be caught:

**Ambiguity.** :func:`resolve_face` refuses when the best two candidates sit
within :data:`AMBIGUITY_MARGIN` of each other. In practice this fires rarely,
and it is worth being accurate about why: the signature includes the centroid,
so two otherwise identical faces at different places already separate. A box's
four sides are distinguished by their normals, and two identical bosses by their
positions. Ambiguity is a backstop for the genuinely degenerate case, not the
main guard — that job belongs to drift, below.

**Drift**, which does the real work. A face whose area changed by 2% is
probably the same face after an upstream edit; one whose area changed by 400%
is probably a different face wearing similar numbers. Matching reports a
distance, and a match beyond :data:`MAXIMUM_DRIFT` is refused rather than
accepted with a shrug.

Measured behaviour on a plate carrying two identical bosses, with a reference
bound to the left one: as that boss is moved toward the right one the reference
tracks it, distance climbing from 0.09 to 0.55, and then **refuses** rather
than rebinding to its twin. Tracking-then-refusing is the property that
matters. A reference that silently hops to the nearest survivor is worse than
one that breaks, because breaking is visible.

Disambiguation, when the geometry alone is symmetric, comes from the caller
supplying a hint — an approximate point or direction — which is recorded with
the reference. That is not cheating: it is the same information a human uses
when they click a face rather than typing its area.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Two candidates closer together than this in match distance are a tie, and a
#: tie is refused. Set generously: a wrong-but-confident binding costs far more
#: than an explicit "tell me which one".
AMBIGUITY_MARGIN = 0.15

#: Beyond this normalised distance the best candidate is not believed to be the
#: same face at all.
MAXIMUM_DRIFT = 0.55

#: Quantisation for hashing, in millimetres and square millimetres. Rebuilds
#: move a face by float noise; a signature that changed because of rounding
#: would make every reference stale on every rebuild.
LENGTH_QUANTUM_MM = 0.001
AREA_QUANTUM_MM2 = 0.01


class TopologyError(ValueError):
    """A face reference that cannot be resolved honestly."""


class FaceSignature(BaseModel):
    """What a face is, described so it can be recognised again."""

    model_config = ConfigDict(extra="forbid")

    surface_type: str = "PLANE"
    area_mm2: float = 0.0
    centroid_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    #: Loops bounding the face. A face with a hole in it has two, and that
    #: distinguishes a bored boss top from a plain one of the same outline.
    loops: int = 1

    def digest(self) -> str:
        payload = {
            "type": self.surface_type,
            "area": round(self.area_mm2 / AREA_QUANTUM_MM2),
            "centroid": [round(v / LENGTH_QUANTUM_MM) for v in self.centroid_mm],
            "normal": [round(v * 1000) for v in self.normal],
            "loops": self.loops,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]

    def distance(self, other: FaceSignature) -> float:
        """Normalised dissimilarity. Zero is identical.

        Weighted so that *what kind of surface* and *which way it points*
        dominate: a plane cannot become a cylinder through an edit, and a face
        that has turned to point the other way is a different face however
        similar its area.
        """

        if self.surface_type != other.surface_type:
            return 10.0
        # Normals are unit vectors, so 1 - dot is 0 for identical and 2 for
        # opposed.
        alignment = sum(a * b for a, b in zip(self.normal, other.normal, strict=True))
        orientation = (1.0 - alignment) * 1.5

        larger = max(self.area_mm2, other.area_mm2, 1e-9)
        area = abs(self.area_mm2 - other.area_mm2) / larger

        span = max(
            math.dist(self.centroid_mm, (0.0, 0.0, 0.0)),
            math.dist(other.centroid_mm, (0.0, 0.0, 0.0)),
            1.0,
        )
        position = math.dist(self.centroid_mm, other.centroid_mm) / span

        loops = 0.0 if self.loops == other.loops else 0.4
        return orientation + area * 0.8 + position * 0.6 + loops


class FaceRef(BaseModel):
    """A stored reference to a face, by signature rather than by index."""

    model_config = ConfigDict(extra="forbid")

    name: str
    signature: FaceSignature
    #: Recorded at bind time to break symmetry the geometry cannot. A box's
    #: four sides are identical; which one you meant is information that only
    #: exists at the moment you chose it.
    hint_point_mm: tuple[float, float, float] | None = None
    note: str = ""

    def digest(self) -> str:
        return self.signature.digest()


class FaceMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    resolved: bool
    index: int | None = None
    distance: float = 0.0
    runner_up_distance: float | None = None
    candidates: int = 0
    reason: str = ""
    drifted: bool = False


# ------------------------------------------------------------------ #
# Reading faces
# ------------------------------------------------------------------ #


def face_signatures(shape: Any) -> list[FaceSignature]:
    """Signatures for every face of a CadQuery shape or workplane, in order.

    Order is the kernel's and is explicitly *not* meaningful — it is returned
    only so a resolved match can name an index for the caller to act on in the
    same breath. Storing that index is the mistake this module exists to stop.
    """

    faces = shape.faces().vals() if hasattr(shape, "faces") else list(shape)
    out: list[FaceSignature] = []
    for face in faces:
        try:
            normal = face.normalAt().toTuple()
        except Exception:  # pragma: no cover - non-planar without a normal
            normal = (0.0, 0.0, 0.0)
        length = math.sqrt(sum(v * v for v in normal)) or 1.0
        out.append(FaceSignature(
            surface_type=str(face.geomType()),
            area_mm2=float(face.Area()),
            centroid_mm=tuple(float(v) for v in face.Center().toTuple()),
            normal=tuple(float(v) / length for v in normal),
            loops=len(face.Wires()),
        ))
    return out


@gated("physical_agent.hardware.topology.bind_face")
def bind_face(
    shape: Any, *, name: str, near_mm: tuple[float, float, float] | None = None,
    direction: tuple[float, float, float] | None = None, note: str = "",
) -> FaceRef:
    """Capture a reference to one face of the shape as it stands now.

    Selection at bind time is by proximity and/or direction, which is what a
    person does when they click. What is *stored* is the signature, not the
    click — so the reference survives a rebuild that the click would not.
    """

    signatures = face_signatures(shape)
    if not signatures:
        raise TopologyError("shape has no faces to bind")

    scored: list[tuple[float, int]] = []
    for index, signature in enumerate(signatures):
        score = 0.0
        if direction is not None:
            length = math.sqrt(sum(v * v for v in direction)) or 1.0
            unit = tuple(v / length for v in direction)
            alignment = sum(
                a * b for a, b in zip(signature.normal, unit, strict=True)
            )
            score += (1.0 - alignment) * 2.0
        if near_mm is not None:
            score += math.dist(signature.centroid_mm, near_mm) / 100.0
        scored.append((score, index))
    scored.sort()
    chosen = scored[0][1]

    if len(scored) > 1 and direction is None and near_mm is None:
        raise TopologyError(
            "binding a face needs a hint: give near_mm or direction, or the "
            "reference is to whichever face the kernel happened to list first"
        )
    return FaceRef(
        name=name, signature=signatures[chosen],
        hint_point_mm=(near_mm if near_mm is not None
                       else signatures[chosen].centroid_mm),
        note=note,
    )


@gated("physical_agent.hardware.topology.resolve_face")
def resolve_face(
    shape: Any, ref: FaceRef, *,
    ambiguity_margin: float = AMBIGUITY_MARGIN,
    maximum_drift: float = MAXIMUM_DRIFT,
) -> FaceMatch:
    """Find the face this reference names in a possibly-rebuilt shape.

    Returns a match rather than raising, because "this reference no longer
    resolves" is information a caller frequently wants to act on rather than an
    exception. A resolved match carries its distance so a caller can see how
    much the face moved even when it was still recognised.
    """

    signatures = face_signatures(shape)
    if not signatures:
        return FaceMatch(name=ref.name, resolved=False,
                         reason="shape has no faces")

    scored = sorted(
        ((ref.signature.distance(signature), index)
         for index, signature in enumerate(signatures)),
        key=lambda row: row[0],
    )
    best_distance, best_index = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else None

    if best_distance > maximum_drift:
        return FaceMatch(
            name=ref.name, resolved=False, distance=round(best_distance, 4),
            runner_up_distance=None if runner_up is None else round(runner_up, 4),
            candidates=len(signatures), drifted=True,
            reason=(
                f"closest face is {best_distance:.3f} away, past the "
                f"{maximum_drift} drift limit; the face this named is probably "
                "gone rather than moved"
            ),
        )

    if runner_up is not None and (runner_up - best_distance) < ambiguity_margin:
        tied = sum(
            1 for distance, _ in scored
            if distance - best_distance < ambiguity_margin
        )
        # Symmetry the signature cannot break. Fall back to the hint, which is
        # the information the caller had when they chose.
        if ref.hint_point_mm is not None:
            by_hint = sorted(
                ((math.dist(signatures[index].centroid_mm, ref.hint_point_mm), index)
                 for distance, index in scored
                 if distance - best_distance < ambiguity_margin),
                key=lambda row: row[0],
            )
            if len(by_hint) > 1 and (by_hint[1][0] - by_hint[0][0]) > 1e-6:
                return FaceMatch(
                    name=ref.name, resolved=True, index=by_hint[0][1],
                    distance=round(best_distance, 4),
                    runner_up_distance=round(runner_up, 4),
                    candidates=len(signatures),
                    reason=f"{tied} faces tied on signature; hint chose one",
                )
        return FaceMatch(
            name=ref.name, resolved=False, distance=round(best_distance, 4),
            runner_up_distance=round(runner_up, 4), candidates=len(signatures),
            reason=(
                f"{tied} faces match equally well; this reference is ambiguous "
                "and binding it would pick one at random"
            ),
        )

    return FaceMatch(
        name=ref.name, resolved=True, index=best_index,
        distance=round(best_distance, 4),
        runner_up_distance=None if runner_up is None else round(runner_up, 4),
        candidates=len(signatures),
        reason="unique match",
    )


def rebind_all(shape: Any, refs: list[FaceRef]) -> dict[str, Any]:
    """Re-resolve every reference after a rebuild and report what happened.

    The report a designer actually needs after changing something upstream:
    which references still point where they did, which moved but were still
    recognised, and which no longer resolve at all.
    """

    matches = [resolve_face(shape, ref) for ref in refs]
    stable = [m.name for m in matches if m.resolved and m.distance < 0.01]
    moved = [
        {"name": m.name, "distance": m.distance}
        for m in matches if m.resolved and m.distance >= 0.01
    ]
    lost = [
        {"name": m.name, "reason": m.reason}
        for m in matches if not m.resolved
    ]
    return {
        "schema": "franklin.face_rebind.v1",
        "references": len(refs),
        "stable": stable,
        "moved": moved,
        "unresolved": lost,
        "ok": not lost,
        "note": (
            "a reference that no longer resolves is reported rather than "
            "rebound to the nearest candidate; silently rebinding is how a "
            "feature migrates to a different face"
        ),
    }


# ------------------------------------------------------------------ #
# STEP round-trip that survives a revision
# ------------------------------------------------------------------ #


class StepManifest(BaseModel):
    """Face signatures recorded alongside an exported STEP file.

    STEP carries geometry and no notion of which face a Franklin reference
    meant. Exporting the signatures beside it is what lets a reference bound
    before the export still resolve after the re-import — and, more usefully,
    lets two revisions of the same part be compared face by face instead of
    only by content hash.
    """

    model_config = ConfigDict(extra="forbid")

    part_id: str
    revision: int = 1
    step_sha256: str = ""
    signatures: list[FaceSignature] = Field(default_factory=list)
    refs: list[FaceRef] = Field(default_factory=list)

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       separators=(",", ":")).encode()
        ).hexdigest()


@gated("topology.export_with_manifest")
def export_with_manifest(
    shape: Any, path: Any, *, part_id: str, revision: int = 1,
    refs: list[FaceRef] | None = None,
) -> StepManifest:
    """Write STEP and the signature manifest that makes it re-bindable."""

    from pathlib import Path

    import cadquery as cq

    target = Path(path)
    cq.exporters.export(shape, str(target))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = StepManifest(
        part_id=part_id, revision=revision, step_sha256=digest,
        signatures=face_signatures(shape), refs=list(refs or []),
    )
    target.with_suffix(".faces.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2)
    )
    return manifest


@gated("physical_agent.hardware.topology.import_with_manifest")
def import_with_manifest(path: Any) -> dict[str, Any]:
    """Re-import a STEP and re-resolve every reference its manifest carried.

    This is the round-trip surviving a revision. Without the manifest, an
    imported STEP is an anonymous solid and every reference into it was lost at
    export; with it, references are re-matched by signature and the ones that
    did not survive are named.
    """

    from pathlib import Path

    import cadquery as cq

    source = Path(path)
    shape = cq.importers.importStep(str(source))
    sidecar = source.with_suffix(".faces.json")
    if not sidecar.is_file():
        return {
            "ok": False,
            "reason": (
                f"no manifest beside {source.name}; the geometry imported but "
                "every face reference into it was lost at export"
            ),
            "faces": len(face_signatures(shape)),
        }
    manifest = StepManifest.model_validate(json.loads(sidecar.read_text()))
    rebind = rebind_all(shape, manifest.refs) if manifest.refs else {
        "references": 0, "stable": [], "moved": [], "unresolved": [], "ok": True
    }
    current = face_signatures(shape)
    return {
        "ok": True,
        "schema": "franklin.step_round_trip.v1",
        "part_id": manifest.part_id,
        "revision": manifest.revision,
        "faces_exported": len(manifest.signatures),
        "faces_imported": len(current),
        "faces_preserved": len(manifest.signatures) == len(current),
        "rebind": rebind,
        "shape": shape,
    }


def diff_revisions(
    before: StepManifest, after: StepManifest, *,
    maximum_drift: float = MAXIMUM_DRIFT,
) -> dict[str, Any]:
    """Compare two revisions of a part face by face.

    A content hash says two revisions differ. This says *how*: which faces
    survived unchanged, which moved and by how much, which are new and which
    are gone — which is the difference between "the part changed" and "the
    mounting face moved 2 mm and the bore is new".
    """

    remaining = list(enumerate(after.signatures))
    survived: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    removed: list[int] = []

    for index, signature in enumerate(before.signatures):
        if not remaining:
            removed.append(index)
            continue
        best = min(
            remaining, key=lambda row: signature.distance(row[1])
        )
        distance = signature.distance(best[1])
        if distance > maximum_drift:
            removed.append(index)
            continue
        remaining.remove(best)
        record = {
            "before_index": index, "after_index": best[0],
            "distance": round(distance, 4),
            "area_before_mm2": round(signature.area_mm2, 3),
            "area_after_mm2": round(best[1].area_mm2, 3),
        }
        (survived if distance < 0.01 else changed).append(record)

    return {
        "schema": "franklin.revision_diff.v1",
        "part_id": after.part_id,
        "from_revision": before.revision,
        "to_revision": after.revision,
        "identical_faces": len(survived),
        "moved_faces": changed,
        "removed_faces": removed,
        "added_faces": [index for index, _ in remaining],
        "geometry_changed": before.step_sha256 != after.step_sha256,
        "note": (
            "faces are matched by signature, so 'moved' means recognisably the "
            "same face in a new place, not merely a face at the same index"
        ),
    }
