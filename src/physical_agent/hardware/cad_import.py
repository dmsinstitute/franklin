"""Turn a CAD-backend import into a catalogue part the editor can place.

The adapter measures and tessellates a real STEP file. This module wraps that
as a ``CatalogPart`` whose collision solids are either a single AABB fit or
per-solid AABBs when the kernel enumerates multiple children (always
estimated) and whose ``display_mesh`` is the OpenCascade tessellation for
high-resolution viewing.
"""

from __future__ import annotations

from ..harness_gate import gated

from pathlib import Path

import numpy as np

from physical_agent.adapters.cad import CadQueryAdapter, ImportedCadGeometry

from .assembly import Assembly
from .catalogue import CatalogPart
from .solids import Mesh, Solid, Transform, Vector3

IMPORTED_COLOR = "#7EB6FF"


#: Faces meeting at more than this dihedral are a CAD crease: normals must
#: not be averaged across it, or a pad corner softens into a plastic blob.
CREASE_ANGLE_DEG = 35.0


def _face_normals(
    points: np.ndarray, triangles: list[tuple[int, int, int]]
) -> np.ndarray:
    normals = np.zeros((len(triangles), 3), dtype=float)
    for index, (a, b, c) in enumerate(triangles):
        normals[index] = np.cross(points[b] - points[a], points[c] - points[a])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths < 1e-18] = 1.0
    return normals / lengths[:, None]


def _averaged_vertex_normals(
    vertices: list[Vector3],
    triangles: list[tuple[int, int, int]],
) -> list[Vector3]:
    """Area-weighted average of face normals at each vertex (no crease split)."""

    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    accum = np.zeros_like(points)
    for a, b, c in triangles:
        edge_ab = points[b] - points[a]
        edge_ac = points[c] - points[a]
        normal = np.cross(edge_ab, edge_ac)
        accum[a] += normal
        accum[b] += normal
        accum[c] += normal
    lengths = np.linalg.norm(accum, axis=1)
    lengths[lengths < 1e-18] = 1.0
    unit = accum / lengths[:, None]
    return [tuple(float(v) for v in row) for row in unit]


def crease_split_mesh(
    vertices: list[Vector3],
    triangles: list[tuple[int, int, int]],
    *,
    crease_deg: float = CREASE_ANGLE_DEG,
) -> Mesh:
    """Tessellation with CAD crease normals: hard edges stay hard.

    Welded OCCT meshes average every incident face into one normal, which
    rounds every pad corner. This emits one vertex per triangle corner and
    averages only faces that meet below the crease angle — the same rule
    Fusion/Onshape shaded views use for feature readability.
    """

    if not triangles:
        return Mesh()
    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    face_n = _face_normals(points, triangles)
    cos_crease = float(np.cos(np.deg2rad(crease_deg)))

    incident: dict[int, list[int]] = {}
    for face_i, (a, b, c) in enumerate(triangles):
        for vertex in (a, b, c):
            incident.setdefault(vertex, []).append(face_i)

    out_vertices: list[Vector3] = []
    out_normals: list[Vector3] = []
    out_triangles: list[tuple[int, int, int]] = []
    for face_i, (a, b, c) in enumerate(triangles):
        base = len(out_vertices)
        ref = face_n[face_i]
        for vertex in (a, b, c):
            accum = np.zeros(3, dtype=float)
            for other in incident.get(vertex, ()):
                candidate = face_n[other]
                if float(np.dot(ref, candidate)) >= cos_crease:
                    accum += candidate
            length = float(np.linalg.norm(accum))
            if length < 1e-18:
                accum = ref
                length = 1.0
            unit = accum / length
            out_vertices.append(tuple(float(v) for v in points[vertex]))
            out_normals.append(tuple(float(v) for v in unit))
        out_triangles.append((base, base + 1, base + 2))
    return Mesh(vertices=out_vertices, triangles=out_triangles, normals=out_normals)


def mesh_from_imported(geometry: ImportedCadGeometry) -> Mesh:
    """Build a Franklin display mesh from CadQuery tessellation arrays."""

    if not geometry.display_vertices_m or not geometry.display_triangles:
        raise ValueError(
            f"imported geometry {geometry.part_id!r} has no display tessellation"
        )
    vertices = [tuple(float(v) for v in row) for row in geometry.display_vertices_m]
    triangles = [
        (int(a), int(b), int(c)) for a, b, c in geometry.display_triangles
    ]
    return crease_split_mesh(vertices, triangles)


def part_from_imported(geometry: ImportedCadGeometry) -> CatalogPart:
    """Build a placeable part from CadQuery-measured STEP geometry."""

    display = mesh_from_imported(geometry)
    if geometry.solid_aabbs_m:
        solids = [
            Solid(
                shape="box",
                size_m=size_m,
                transform=Transform(position_m=centre_m),
                color_hex=IMPORTED_COLOR,
                material="unspecified",
            )
            for size_m, centre_m in geometry.solid_aabbs_m
        ]
        collision_kind = "solid_aabbs"
        collision_note = (
            f"{len(solids)} per-solid AABB fits from STEP (estimated)"
        )
    else:
        solids = [
            Solid(
                shape="box",
                size_m=geometry.size_m,
                transform=Transform(position_m=geometry.centre_m),
                color_hex=IMPORTED_COLOR,
                material="unspecified",
            )
        ]
        collision_kind = "aabb"
        collision_note = "MuJoCo collision uses the STEP AABB fit"
    return CatalogPart(
        id=geometry.part_id,
        name=f"Imported {geometry.part_id}",
        category="imported",
        standard="step_import",
        material="unspecified",
        solids=solids,
        display_mesh=display,
        parameters={
            "source_path": geometry.source_path,
            "source_sha256": geometry.source_sha256,
            "source_unit": geometry.source_unit,
            "backend": geometry.backend,
            "kernel_version": geometry.kernel_version,
            "collision_status": "estimated",
            "collision_kind": collision_kind,
            "collision_note": collision_note,
            "collision_box_count": len(solids),
            "display_status": "tessellated",
            "display_triangle_count": display.triangle_count,
            "display_linear_deflection_mm": geometry.display_linear_deflection_mm,
            "display_angular_deflection_rad": geometry.display_angular_deflection_rad,
            "manifest": dict(geometry.manifest),
        },
    )


@gated("physical_agent.hardware.cad_import.import_step_part")
def import_step_part(
    path: str | Path,
    *,
    part_id: str | None = None,
    adapter: CadQueryAdapter | None = None,
) -> CatalogPart:
    """Load a STEP file through CadQuery and return a catalogue part."""

    cad = adapter or CadQueryAdapter()
    return part_from_imported(cad.import_step(path, part_id=part_id))


@gated("physical_agent.hardware.cad_import.rehydrate_display_meshes")
def rehydrate_display_meshes(assembly: Assembly) -> int:
    """Re-tessellate imported parts whose display mesh was not serialised.

    Returns the number of parts refreshed. Missing or hash-mismatched source
    files are left on their AABB solids; nothing is invented.
    """

    refreshed = 0
    for instance in assembly.instances:
        part = instance.part
        if part.display_mesh is not None and part.display_mesh.triangles:
            continue
        # Two conventions reach this point and both are legitimate. A STEP
        # *import* is a part whose whole identity is the file, and carries
        # ``source_path``. An *attached* CAD is a catalogue part that kept its
        # own identity and had a vendor or synthetic outline hung on it for
        # display, and carries ``cad_source_path``.
        #
        # Only the first was rehydrated, so every catalogue part with attached
        # CAD came back from a document as its bounding box while still
        # claiming ``display_status: synthetic_cad`` — the label asserted a
        # shape the geometry no longer had.
        if part.standard == "step_import":
            source = part.parameters.get("source_path")
            expected_key = "source_sha256"
        else:
            source = part.parameters.get("cad_source_path")
            expected_key = "cad_source_sha256"
        if not source:
            continue
        path = Path(str(source))
        if not path.is_file():
            continue
        expected = part.parameters.get(expected_key)
        if expected:
            import hashlib

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                continue
        try:
            rebuilt = import_step_part(path, part_id=part.id)
        except Exception:
            continue
        instance.part = part.model_copy(
            update={
                "display_mesh": rebuilt.display_mesh,
                "parameters": {
                    **part.parameters,
                    "display_status": "tessellated",
                    "display_triangle_count": (
                        rebuilt.display_mesh.triangle_count
                        if rebuilt.display_mesh is not None
                        else 0
                    ),
                    "manifest": rebuilt.parameters.get(
                        "manifest", part.parameters.get("manifest")
                    ),
                },
            }
        )
        refreshed += 1
    return refreshed


__all__ = [
    "IMPORTED_COLOR",
    "import_step_part",
    "mesh_from_imported",
    "part_from_imported",
    "rehydrate_display_meshes",
]
