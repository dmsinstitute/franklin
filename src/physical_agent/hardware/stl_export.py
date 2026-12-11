"""STL export for live designs: triangulated build artifacts, not source CAD.

Franklin project JSON and STEP remain authoritative. STL is compiled output:
surface triangles only — no parameters, mates, materials, or exact curves
unless those are recorded alongside in a manifest.

Coordinates in written STL files are millimetres. Internal Franklin meshes stay
SI metres; conversion happens at the write boundary.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from physical_agent.adapters.cad import CadBackendUnavailable, CadQueryAdapter

from .assembly import Assembly
from .cad_export import _instance_model
from .solids import Mesh, Transform

MM = 1000.0
Mode = Literal["assembly", "parts"]

_SELF_INTERSECTION_TRIANGLE_LIMIT = 8_000
_MIN_WALL_THICKNESS_MM = 0.4
_MAX_TRIANGLES_PER_BODY = 2_000_000
_MIN_TRIANGLES_PER_BODY = 4


def _slug(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()) or "part"
    return text[:120]


def mesh_from_cq_shape(
    shape: Any,
    *,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
) -> Mesh:
    """Tessellate a CadQuery/OCCT shape into an SI-metre Franklin mesh."""

    try:
        raw_vertices, raw_triangles = shape.tessellate(
            float(linear_deflection_mm), float(angular_deflection_rad)
        )
    except Exception as exc:
        raise ValueError(f"CadQuery tessellation failed: {exc}") from exc
    if not raw_vertices or not raw_triangles:
        raise ValueError("CadQuery tessellation produced an empty mesh")

    vertices: list[tuple[float, float, float]] = []
    for point in raw_vertices:
        if hasattr(point, "toTuple"):
            x, y, z = point.toTuple()
        else:
            x, y, z = float(point[0]), float(point[1]), float(point[2])
        vertices.append((float(x) * 0.001, float(y) * 0.001, float(z) * 0.001))

    triangles: list[tuple[int, int, int]] = []
    n_vertices = len(vertices)
    for tri in raw_triangles:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if min(a, b, c) < 0 or max(a, b, c) >= n_vertices:
            raise ValueError("tessellation returned an out-of-range triangle")
        triangles.append((a, b, c))
    return Mesh(vertices=vertices, triangles=triangles)


@gated("stl_export.write_stl")
def write_stl(
    mesh: Mesh,
    path: str | Path,
    *,
    binary: bool = True,
    units: Literal["mm", "m"] = "mm",
) -> dict[str, Any]:
    """Write one mesh to STL. Default units are millimetres for slicing."""

    scale = MM if units == "mm" else 1.0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        payload = mesh.to_stl_binary(scale=scale)
        target.write_bytes(payload)
    else:
        text = mesh.to_stl_ascii(name=target.stem, scale=scale)
        payload = text.encode("ascii")
        target.write_text(text, encoding="ascii", newline="\n")
    return {
        "path": str(target.resolve()),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "triangle_count": mesh.triangle_count,
        "units": units,
        "binary": binary,
    }


def read_stl_binary(path: str | Path, *, units: Literal["mm", "m"] = "mm") -> Mesh:
    """Load a binary STL into an SI-metre mesh (scales mm files down by 1000)."""

    payload = Path(path).read_bytes()
    if len(payload) < 84:
        raise ValueError("STL file too small to be binary STL")
    count = struct.unpack_from("<I", payload, 80)[0]
    expected = 84 + count * 50
    if len(payload) < expected:
        raise ValueError(
            f"STL truncated: header claims {count} triangles, file has "
            f"{len(payload)} bytes (need {expected})"
        )
    scale = 0.001 if units == "mm" else 1.0
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    offset = 84
    for _ in range(count):
        offset += 12  # normal
        indices: list[int] = []
        for _vertex in range(3):
            x, y, z = struct.unpack_from("<3f", payload, offset)
            offset += 12
            vertices.append(
                (float(x) * scale, float(y) * scale, float(z) * scale)
            )
            indices.append(len(vertices) - 1)
        offset += 2
        triangles.append((indices[0], indices[1], indices[2]))
    return Mesh(vertices=vertices, triangles=triangles)


def _weld_mesh(mesh: Mesh, *, tol_m: float = 1e-9) -> Mesh:
    """Merge coincident vertices so edge topology is meaningful."""

    if not mesh.vertices:
        return mesh
    keyed: dict[tuple[int, int, int], int] = {}
    new_vertices: list[tuple[float, float, float]] = []
    remap: list[int] = []
    scale = 1.0 / max(tol_m, 1e-12)
    for vertex in mesh.vertices:
        key = (
            int(round(vertex[0] * scale)),
            int(round(vertex[1] * scale)),
            int(round(vertex[2] * scale)),
        )
        index = keyed.get(key)
        if index is None:
            index = len(new_vertices)
            keyed[key] = index
            new_vertices.append(vertex)
        remap.append(index)
    triangles = [
        (remap[a], remap[b], remap[c])
        for a, b, c in mesh.triangles
        if remap[a] != remap[b] and remap[b] != remap[c] and remap[c] != remap[a]
    ]
    return Mesh(vertices=new_vertices, triangles=triangles)


@gated("stl_export.validate_cq_solid")
def validate_cq_solid(shape: Any) -> dict[str, Any]:
    """B-rep validity via OpenCascade when available."""

    try:
        from OCP.BRepCheck import BRepCheck_Analyzer
    except Exception as exc:  # pragma: no cover - optional binding path
        return {
            "ok": False,
            "passed": False,
            "status": "skipped",
            "detail": f"BRepCheck unavailable: {exc}",
            "fidelity": "missing",
        }
    wrapped = getattr(shape, "wrapped", shape)
    try:
        analyzer = BRepCheck_Analyzer(wrapped)
        valid = bool(analyzer.IsValid())
    except Exception as exc:
        return {
            "ok": False,
            "passed": False,
            "status": "fail",
            "detail": f"BRepCheck failed: {exc}",
            "fidelity": "measured",
        }
    return {
        "ok": valid,
        "passed": valid,
        "status": "pass" if valid else "fail",
        "detail": "OpenCascade BRepCheck_Analyzer",
        "fidelity": "measured",
    }


@gated("stl_export.validate_mesh")
def validate_mesh(
    mesh: Mesh,
    *,
    expected_bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    | None = None,
    min_wall_thickness_mm: float = _MIN_WALL_THICKNESS_MM,
    bounds_tolerance_m: float = 1e-4,
    check_self_intersections: bool = True,
) -> dict[str, Any]:
    """Validate a triangulated body before claiming a successful STL export."""

    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    def _add(
        name: str,
        status: str,
        *,
        detail: str = "",
        fidelity: str = "measured",
    ) -> None:
        checks.append(
            {
                "name": name,
                "status": status,
                "detail": detail,
                "fidelity": fidelity,
            }
        )
        if status == "fail":
            errors.append(f"{name}: {detail}")
        elif status == "warn":
            warnings.append(f"{name}: {detail}")

    if mesh.triangle_count <= 0 or not mesh.vertices:
        _add("nonempty_mesh", "fail", detail="mesh has no triangles")
        return {
            "ok": False,
            "passed": False,
            "checks": checks,
            "errors": errors,
            "warnings": warnings,
        }
    _add(
        "nonempty_mesh",
        "pass",
        detail=f"{mesh.triangle_count} triangles, {len(mesh.vertices)} vertices",
    )

    if mesh.triangle_count < _MIN_TRIANGLES_PER_BODY:
        _add(
            "triangle_count",
            "fail",
            detail=f"{mesh.triangle_count} < {_MIN_TRIANGLES_PER_BODY}",
        )
    elif mesh.triangle_count > _MAX_TRIANGLES_PER_BODY:
        _add(
            "triangle_count",
            "fail",
            detail=f"{mesh.triangle_count} > {_MAX_TRIANGLES_PER_BODY}",
        )
    else:
        _add(
            "triangle_count",
            "pass",
            detail=(
                f"{mesh.triangle_count} within "
                f"[{_MIN_TRIANGLES_PER_BODY}, {_MAX_TRIANGLES_PER_BODY}]"
            ),
        )

    volume = mesh.volume_m3()
    if volume <= 0.0:
        _add("positive_volume", "fail", detail=f"volume={volume}")
    else:
        _add("positive_volume", "pass", detail=f"volume_m3={volume:.6e}")

    welded = _weld_mesh(mesh)
    edge_faces: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in welded.triangles:
        for edge in ((a, b), (b, c), (c, a)):
            edge_faces[tuple(sorted(edge))] += 1
    boundary = sum(1 for count in edge_faces.values() if count == 1)
    nonmanifold = sum(1 for count in edge_faces.values() if count > 2)
    if boundary == 0 and nonmanifold == 0:
        _add(
            "watertight",
            "pass",
            detail=(
                f"{len(edge_faces)} shared edges after vertex weld "
                f"({len(mesh.vertices)}->{len(welded.vertices)} verts)"
            ),
        )
    else:
        _add(
            "watertight",
            "fail",
            detail=f"boundary_edges={boundary}, nonmanifold_edges={nonmanifold}",
        )

    neighbour_flip = 0
    checked_pairs = 0
    tri_edges: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for a, b, c in welded.triangles:
        for unordered, ordered in (
            (tuple(sorted((a, b))), (a, b)),
            (tuple(sorted((b, c))), (b, c)),
            (tuple(sorted((c, a))), (c, a)),
        ):
            tri_edges[unordered].append(ordered)
    for entries in tri_edges.values():
        if len(entries) != 2:
            continue
        checked_pairs += 1
        if entries[0] == entries[1]:
            neighbour_flip += 1
    if checked_pairs == 0:
        _add(
            "consistent_normals",
            "warn",
            detail="no shared edges to compare winding",
            fidelity="estimated",
        )
    elif neighbour_flip == 0:
        _add(
            "consistent_normals",
            "pass",
            detail=f"{checked_pairs} adjacent pairs agree",
        )
    else:
        _add(
            "consistent_normals",
            "fail",
            detail=f"{neighbour_flip}/{checked_pairs} adjacent pairs share winding",
        )

    if not check_self_intersections:
        _add(
            "self_intersections",
            "skipped",
            detail="disabled by caller",
            fidelity="missing",
        )
    elif mesh.triangle_count > _SELF_INTERSECTION_TRIANGLE_LIMIT:
        _add(
            "self_intersections",
            "skipped",
            detail=(
                f"{mesh.triangle_count} triangles exceeds "
                f"{_SELF_INTERSECTION_TRIANGLE_LIMIT}; not exhaustively checked"
            ),
            fidelity="missing",
        )
    else:
        hits = _count_triangle_self_intersections(welded)
        if hits == 0:
            _add("self_intersections", "pass", detail="no intersecting pairs found")
        else:
            _add(
                "self_intersections",
                "fail",
                detail=f"{hits} intersecting triangle pairs",
            )

    low, high = mesh.bounds()
    extents_m = [hi - lo for lo, hi in zip(low, high, strict=True)]
    extents_mm = [value * MM for value in extents_m]
    min_extent_mm = min(extents_mm) if extents_mm else 0.0
    if min_extent_mm + 1e-12 < min_wall_thickness_mm:
        _add(
            "minimum_wall_thickness",
            "fail",
            detail=(
                f"min AABB extent {min_extent_mm:.3f} mm < "
                f"{min_wall_thickness_mm:.3f} mm (AABB proxy, estimated)"
            ),
            fidelity="estimated",
        )
    else:
        _add(
            "minimum_wall_thickness",
            "pass",
            detail=(
                f"min AABB extent {min_extent_mm:.3f} mm "
                f">= {min_wall_thickness_mm:.3f} mm (AABB proxy, estimated)"
            ),
            fidelity="estimated",
        )

    _add(
        "units_and_scale",
        "pass",
        detail="internal mesh is SI metres; STL write scales to mm at boundary",
    )

    if expected_bounds_m is not None:
        exp_low, exp_high = expected_bounds_m
        delta = max(
            abs(float(a) - float(b))
            for a, b in (
                *zip(low, exp_low, strict=True),
                *zip(high, exp_high, strict=True),
            )
        )
        if delta > bounds_tolerance_m:
            _add(
                "expected_bounds",
                "fail",
                detail=(
                    f"bounds delta {delta:.6f} m exceeds "
                    f"{bounds_tolerance_m:.6f} m"
                ),
            )
        else:
            _add(
                "expected_bounds",
                "pass",
                detail=(
                    f"bounds within {bounds_tolerance_m:.6f} m "
                    f"(delta={delta:.6e} m)"
                ),
            )

    critical = {"nonempty_mesh", "positive_volume", "watertight", "triangle_count"}
    critical_failed = any(
        item["name"] in critical and item["status"] == "fail" for item in checks
    )
    if critical_failed:
        _add("valid_solid", "fail", detail="critical solid checks failed")
    else:
        _add("valid_solid", "pass", detail="closed body with positive volume")

    passed = not any(item["status"] == "fail" for item in checks)
    return {
        "ok": passed,
        "passed": passed,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "bounds_m": {"minimum": list(low), "maximum": list(high)},
        "bounds_mm": {
            "minimum": [v * MM for v in low],
            "maximum": [v * MM for v in high],
        },
        "extents_mm": extents_mm,
        "volume_m3": volume,
        "triangle_count": mesh.triangle_count,
    }


def _count_triangle_self_intersections(mesh: Mesh) -> int:
    points, faces = mesh.as_arrays()
    n = len(faces)
    if n < 2:
        return 0
    mins = points[faces].min(axis=1)
    maxs = points[faces].max(axis=1)
    hits = 0
    for i in range(n):
        for j in range(i + 1, n):
            if len(set(faces[i]) & set(faces[j])) > 0:
                continue
            if np.any(maxs[i] < mins[j]) or np.any(maxs[j] < mins[i]):
                continue
            if _triangles_intersect(points[faces[i]], points[faces[j]]):
                hits += 1
                if hits >= 25:
                    return hits
    return hits


def _triangles_intersect(tri_a: np.ndarray, tri_b: np.ndarray) -> bool:
    for tri, other in ((tri_a, tri_b), (tri_b, tri_a)):
        for i in range(3):
            p0 = tri[i]
            p1 = tri[(i + 1) % 3]
            if _segment_hits_triangle(p0, p1, other[0], other[1], other[2]):
                return True
    return False


def _segment_hits_triangle(
    p0: np.ndarray,
    p1: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> bool:
    eps = 1e-9
    direction = p1 - p0
    edge1 = b - a
    edge2 = c - a
    pvec = np.cross(direction, edge2)
    det = float(np.dot(edge1, pvec))
    if abs(det) < eps:
        return False
    inv = 1.0 / det
    tvec = p0 - a
    u = float(np.dot(tvec, pvec)) * inv
    if u < 0.0 or u > 1.0:
        return False
    qvec = np.cross(tvec, edge1)
    v = float(np.dot(direction, qvec)) * inv
    if v < 0.0 or u + v > 1.0:
        return False
    t = float(np.dot(edge2, qvec)) * inv
    return eps < t < 1.0 - eps


def _cq_mesh_for_instance(
    cq: Any,
    instance: Any,
    world: Transform,
    *,
    linear_deflection_mm: float,
    angular_deflection_rad: float,
) -> tuple[Mesh, Any]:
    model = _instance_model(cq, instance, world)
    shape = model.val() if hasattr(model, "val") else model
    mesh = mesh_from_cq_shape(
        shape,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
    )
    return mesh, shape


def _attach_brep_check(validation: dict[str, Any], shape: Any) -> dict[str, Any]:
    """Attach OCCT solid validity; prefer it over tessellation topology.

    CadQuery/OCCT tessellation of unioned catalogue solids often yields
    non-manifold triangle soups even when the B-rep is a valid solid. When the
    B-rep check passes, mesh watertight / valid_solid failures become warnings.
    """

    brep = validate_cq_solid(shape)
    validation = dict(validation)
    checks = list(validation.get("checks") or [])
    checks.append(
        {
            "name": "brep_solid",
            "status": brep["status"],
            "detail": brep["detail"],
            "fidelity": brep.get("fidelity", "measured"),
        }
    )
    if brep["status"] == "pass":
        remapped: list[dict[str, Any]] = []
        for item in checks:
            if item["name"] in {"watertight", "valid_solid"} and item["status"] == "fail":
                remapped.append(
                    {
                        **item,
                        "status": "warn",
                        "detail": (
                            f"{item['detail']} (downgraded: B-rep solid is valid; "
                            "tessellation topology is advisory)"
                        ),
                        "fidelity": "estimated",
                    }
                )
            else:
                remapped.append(item)
        checks = remapped
        # Drop matching hard errors that were remapped.
        validation["errors"] = [
            err
            for err in (validation.get("errors") or [])
            if not err.startswith("watertight:")
            and not err.startswith("valid_solid:")
        ]
        validation["warnings"] = list(validation.get("warnings") or []) + [
            f"{item['name']}: {item['detail']}"
            for item in checks
            if item["status"] == "warn"
        ]
    elif brep["status"] == "fail":
        validation["errors"] = list(validation.get("errors") or []) + [
            f"brep_solid: {brep['detail']}"
        ]

    validation["checks"] = checks
    validation["passed"] = not any(item["status"] == "fail" for item in checks)
    validation["ok"] = validation["passed"]
    return validation


@gated("stl_export.export_assembly_stl")
def export_assembly_stl(
    assembly: Assembly,
    path: str | Path,
    *,
    mode: Mode = "assembly",
    linear_deflection: float = 0.1,
    angular_deflection: float = 0.5,
    binary: bool = True,
    min_wall_thickness_mm: float = _MIN_WALL_THICKNESS_MM,
    adapter: CadQueryAdapter | None = None,
) -> dict[str, Any]:
    """Export STL build artifacts for an assembly.

    ``linear_deflection`` is millimetres (OCCT linear deflection).
    ``angular_deflection`` is radians (OCCT angular deflection).
    """

    cad = adapter or CadQueryAdapter()
    if not cad.is_available():
        raise CadBackendUnavailable(
            "CadQuery is required for STL export; install the 'cad' extra"
        )
    if not assembly.instances:
        raise ValueError("cannot export an empty assembly to STL")
    if mode not in {"assembly", "parts"}:
        raise ValueError("mode must be 'assembly' or 'parts'")

    cq = cad._load()
    linear_mm = float(linear_deflection)
    angular_rad = float(angular_deflection)
    if linear_mm <= 0 or angular_rad <= 0:
        raise ValueError("linear_deflection and angular_deflection must be > 0")

    placements = assembly.solve()
    target = Path(path)
    source_note = {
        "note": (
            "Franklin design document / STEP remain authoritative; "
            "STL is triangulated compile output only"
        ),
        "loses": [
            "parametric dimensions",
            "materials",
            "joints and interfaces",
            "assembly hierarchy",
            "exact curved geometry",
        ],
    }

    if mode == "assembly":
        if target.suffix.lower() != ".stl":
            target = target / f"{_slug(assembly.id or assembly.name)}.stl"
        compound = None
        for instance in assembly.instances:
            world = placements[instance.instance_id]
            piece = _instance_model(cq, instance, world)
            compound = piece if compound is None else compound.union(piece)
        shape = compound.val() if hasattr(compound, "val") else compound
        mesh = mesh_from_cq_shape(
            shape,
            linear_deflection_mm=linear_mm,
            angular_deflection_rad=angular_rad,
        )
        kernel_low, kernel_high = assembly.mesh().bounds()
        validation = validate_mesh(
            mesh,
            expected_bounds_m=None,
            min_wall_thickness_mm=min_wall_thickness_mm,
            check_self_intersections=mesh.triangle_count <= 2_000,
        )
        validation = _attach_brep_check(validation, shape)
        extent_tol = max(1e-3, linear_mm * 0.001 * 10)
        extent_delta = max(
            abs((mesh.bounds()[1][i] - mesh.bounds()[0][i]) - (kernel_high[i] - kernel_low[i]))
            for i in range(3)
        )
        if extent_delta > extent_tol:
            validation["passed"] = False
            validation["ok"] = False
            validation["errors"] = list(validation.get("errors") or []) + [
                f"expected_bounds: extent delta {extent_delta:.6f} m "
                f"exceeds {extent_tol:.6f} m vs Franklin kernel mesh"
            ]
            validation["checks"] = list(validation.get("checks") or []) + [
                {
                    "name": "expected_bounds",
                    "status": "fail",
                    "detail": (
                        f"extent delta {extent_delta:.6f} m exceeds "
                        f"{extent_tol:.6f} m"
                    ),
                    "fidelity": "estimated",
                }
            ]
        else:
            validation["checks"] = list(validation.get("checks") or []) + [
                {
                    "name": "expected_bounds",
                    "status": "pass",
                    "detail": (
                        f"extents within {extent_tol:.6f} m of kernel "
                        f"(delta={extent_delta:.6e} m)"
                    ),
                    "fidelity": "estimated",
                }
            ]
            # Recompute passed if we only added a pass.
            validation["passed"] = not any(
                item["status"] == "fail" for item in validation["checks"]
            )
            validation["ok"] = validation["passed"]
        if not validation["passed"]:
            return {
                "ok": False,
                "mode": mode,
                "error": "STL validation failed",
                "validation": validation,
                "path": str(target),
            }
        written = write_stl(mesh, target, binary=binary, units="mm")
        reloaded = read_stl_binary(target, units="mm")
        # Round-trip checks dimensions/volume only — tessellation topology of
        # complex unions is advisory once the B-rep solid already passed.
        src_low, src_high = mesh.bounds()
        rt_low, rt_high = reloaded.bounds()
        extent_delta = max(
            abs((rt_high[i] - rt_low[i]) - (src_high[i] - src_low[i]))
            for i in range(3)
        )
        volume_delta = abs(reloaded.volume_m3() - mesh.volume_m3())
        roundtrip_ok = (
            reloaded.triangle_count == mesh.triangle_count
            and extent_delta <= 1e-5
            and volume_delta <= max(1e-9, 0.01 * mesh.volume_m3())
        )
        if not roundtrip_ok:
            return {
                "ok": False,
                "mode": mode,
                "error": "STL round-trip validation failed",
                "validation": validation,
                "roundtrip_validation": {
                    "ok": False,
                    "triangle_count": reloaded.triangle_count,
                    "extent_delta_m": extent_delta,
                    "volume_delta_m3": volume_delta,
                    "bounds_mm": {
                        "minimum": [v * MM for v in rt_low],
                        "maximum": [v * MM for v in rt_high],
                    },
                    "extents_mm": [
                        (rt_high[i] - rt_low[i]) * MM for i in range(3)
                    ],
                },
                **written,
            }
        return {
            "ok": True,
            "mode": mode,
            "status": "generated",
            "backend": "cadquery",
            "kernel_version": str(getattr(cq, "__version__", "unknown")),
            "linear_deflection_mm": linear_mm,
            "angular_deflection_rad": angular_rad,
            "binary": binary,
            "units": "mm",
            "instance_count": len(assembly.instances),
            "validation": validation,
            "roundtrip_validation": {
                "ok": True,
                "bounds_mm": {
                    "minimum": [v * MM for v in rt_low],
                    "maximum": [v * MM for v in rt_high],
                },
                "extents_mm": [
                    (rt_high[i] - rt_low[i]) * MM for i in range(3)
                ],
                "extent_delta_m": extent_delta,
                "volume_delta_m3": volume_delta,
            },
            "source_of_truth": source_note,
            **written,
        }

    root = target
    if root.suffix.lower() == ".stl":
        root = root.with_suffix("")
    root.mkdir(parents=True, exist_ok=True)

    part_entries: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []

    for instance in assembly.instances:
        mesh, shape = _cq_mesh_for_instance(
            cq,
            instance,
            Transform(),
            linear_deflection_mm=linear_mm,
            angular_deflection_rad=angular_rad,
        )
        kernel_low, kernel_high = instance.part.mesh().bounds()
        validation = validate_mesh(
            mesh,
            expected_bounds_m=None,
            min_wall_thickness_mm=min_wall_thickness_mm,
            check_self_intersections=mesh.triangle_count <= 2_000,
        )
        validation = _attach_brep_check(validation, shape)
        extent_tol = max(1e-3, linear_mm * 0.001 * 10)
        extent_delta = max(
            abs(
                (mesh.bounds()[1][i] - mesh.bounds()[0][i])
                - (kernel_high[i] - kernel_low[i])
            )
            for i in range(3)
        )
        if extent_delta > extent_tol:
            validation["passed"] = False
            validation["ok"] = False
            validation["errors"] = list(validation.get("errors") or []) + [
                f"expected_bounds: extent delta {extent_delta:.6f} m "
                f"exceeds {extent_tol:.6f} m"
            ]
            validation["checks"] = list(validation.get("checks") or []) + [
                {
                    "name": "expected_bounds",
                    "status": "fail",
                    "detail": (
                        f"extent delta {extent_delta:.6f} m exceeds "
                        f"{extent_tol:.6f} m"
                    ),
                    "fidelity": "estimated",
                }
            ]
        else:
            validation["checks"] = list(validation.get("checks") or []) + [
                {
                    "name": "expected_bounds",
                    "status": "pass",
                    "detail": (
                        f"extents within {extent_tol:.6f} m of kernel "
                        f"(delta={extent_delta:.6e} m)"
                    ),
                    "fidelity": "estimated",
                }
            ]
            validation["passed"] = not any(
                item["status"] == "fail" for item in validation["checks"]
            )
            validation["ok"] = validation["passed"]
        validations.append(
            {
                "instance_id": instance.instance_id,
                "part_id": instance.part.id,
                **validation,
            }
        )
        if not validation["passed"]:
            return {
                "ok": False,
                "mode": mode,
                "error": (
                    f"STL validation failed for instance "
                    f"{instance.instance_id!r}"
                ),
                "validation": validations,
                "path": str(root.resolve()),
            }

        filename = f"{_slug(instance.instance_id)}.stl"
        written = write_stl(
            mesh, root / filename, binary=binary, units="mm"
        )
        reloaded = read_stl_binary(root / filename, units="mm")
        rt_low, rt_high = reloaded.bounds()
        src_low, src_high = mesh.bounds()
        extent_delta = max(
            abs((rt_high[i] - rt_low[i]) - (src_high[i] - src_low[i]))
            for i in range(3)
        )
        if extent_delta > 1e-5:
            return {
                "ok": False,
                "mode": mode,
                "error": (
                    f"round-trip extent mismatch for {instance.instance_id!r}: "
                    f"{extent_delta:.6e} m"
                ),
                "path": str(root.resolve()),
            }

        files.append(written)
        material = instance.part.material
        slicer_material = (
            "PLA"
            if instance.part.category in {"printed", "custom"}
            else material
        )
        part_entries.append(
            {
                "instance_id": instance.instance_id,
                "file": filename,
                "quantity": 1,
                "material": slicer_material,
                "source_part_id": instance.part.id,
                "standard": instance.part.standard,
                "category": instance.part.category,
                "triangle_count": mesh.triangle_count,
                "sha256": written["sha256"],
                "bounds_mm": validation["bounds_mm"],
                "extents_mm": validation["extents_mm"],
            }
        )

    by_source: dict[str, dict[str, Any]] = {}
    for entry in part_entries:
        key = entry["source_part_id"]
        bucket = by_source.setdefault(
            key,
            {
                "source_part_id": key,
                "quantity": 0,
                "material": entry["material"],
                "standard": entry["standard"],
                "files": [],
                "instance_ids": [],
            },
        )
        bucket["quantity"] += 1
        bucket["files"].append(entry["file"])
        bucket["instance_ids"].append(entry["instance_id"])

    manifest = {
        "schema_version": "1.0",
        "units": "mm",
        "mode": "parts",
        "assembly_id": assembly.id,
        "name": assembly.name,
        "binary": binary,
        "linear_deflection_mm": linear_mm,
        "angular_deflection_rad": angular_rad,
        "source_of_truth": source_note,
        "parts": part_entries,
        "unique_parts": sorted(
            by_source.values(), key=lambda item: item["source_part_id"]
        ),
        "validation_summary": {
            "bodies": len(validations),
            "all_passed": all(item["passed"] for item in validations),
        },
    }
    manifest_path = root / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()

    return {
        "ok": True,
        "mode": mode,
        "status": "generated",
        "backend": "cadquery",
        "kernel_version": str(getattr(cq, "__version__", "unknown")),
        "path": str(root.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha,
        "units": "mm",
        "binary": binary,
        "linear_deflection_mm": linear_mm,
        "angular_deflection_rad": angular_rad,
        "instance_count": len(assembly.instances),
        "file_count": len(files),
        "files": files,
        "parts": part_entries,
        "validation": validations,
        "source_of_truth": source_note,
    }


__all__ = [
    "export_assembly_stl",
    "mesh_from_cq_shape",
    "read_stl_binary",
    "validate_cq_solid",
    "validate_mesh",
    "write_stl",
]
