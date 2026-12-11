"""Deterministic, bounded CAD adapters.

The analytic adapter has no third-party dependency and emits a canonical
dimension manifest plus valid ASCII STL.  ``CadQueryAdapter`` performs a lazy
import only when generation is requested; importing this package therefore does
not require OpenCascade/CadQuery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

from .types import Vector3


PartKind = Literal["frame", "rail", "carriage", "bracket"]
BackendName = Literal["analytic", "cadquery"]
_SAFE_PART_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class CadBackendUnavailable(RuntimeError):
    """Raised when an explicitly requested optional CAD backend is unavailable."""


@dataclass(frozen=True)
class BoxPrimitive:
    origin_m: Vector3
    size_m: Vector3

    def __post_init__(self) -> None:
        if self.size_m.x <= 0 or self.size_m.y <= 0 or self.size_m.z <= 0:
            raise ValueError("box primitive dimensions must all be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": "box",
            "origin_m": self.origin_m.as_list(),
            "size_m": self.size_m.as_list(),
        }


@dataclass(frozen=True)
class CadPartRequest:
    part_id: str
    part_kind: PartKind
    dimensions_m: Vector3
    seed: int = 0
    source_revision: str = "benchmark-printer-axis-v1"
    parameters: Mapping[str, float | int | str] | None = None

    def __post_init__(self) -> None:
        if not _SAFE_PART_ID.fullmatch(self.part_id):
            raise ValueError(
                "part_id must contain only letters, numbers, '.', '_' or '-'"
            )
        if self.part_kind not in {"frame", "rail", "carriage", "bracket"}:
            raise ValueError(f"unsupported part kind: {self.part_kind}")
        if (
            self.dimensions_m.x <= 0
            or self.dimensions_m.y <= 0
            or self.dimensions_m.z <= 0
        ):
            raise ValueError("part dimensions must all be positive")


@dataclass(frozen=True)
class CadArtifact:
    request: CadPartRequest
    backend: BackendName
    primitives: tuple[BoxPrimitive, ...]
    stl_ascii: str
    manifest: Mapping[str, Any]

    @property
    def mesh_sha256(self) -> str:
        return str(self.manifest["hashes"]["mesh_sha256"])

    def manifest_json(self) -> str:
        return json.dumps(self.manifest, indent=2, sort_keys=True) + "\n"

    def write_to(self, output_root: str | Path) -> tuple[Path, Path]:
        """Write only the two allowlisted files beneath ``output_root``."""

        root = Path(output_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        stl_path = (root / f"{self.request.part_id}.stl").resolve()
        manifest_path = (root / f"{self.request.part_id}.dimensions.json").resolve()
        if root not in stl_path.parents or root not in manifest_path.parents:
            raise ValueError("generated artifact path escapes output_root")
        stl_path.write_text(self.stl_ascii, encoding="ascii", newline="\n")
        manifest_path.write_text(self.manifest_json(), encoding="utf-8", newline="\n")
        return stl_path, manifest_path


@dataclass(frozen=True)
class ImportedCadGeometry:
    """A real CAD file measured through an optional kernel, in SI metres.

    The source file stays authoritative. ``size_m`` / ``centre_m`` are the
    axis-aligned bounds of the imported B-rep after converting the kernel's
    millimetre frame to metres. When the kernel enumerates multiple solid
    children, ``solid_aabbs_m`` carries per-solid size/centre pairs for denser
    collision; a single-solid import keeps the envelope AABB labeled estimated.
    """

    part_id: str
    source_path: str
    source_sha256: str
    source_unit: str
    size_m: tuple[float, float, float]
    centre_m: tuple[float, float, float]
    backend: BackendName
    kernel_version: str
    manifest: Mapping[str, Any]
    display_vertices_m: tuple[tuple[float, float, float], ...] = ()
    display_triangles: tuple[tuple[int, int, int], ...] = ()
    display_linear_deflection_mm: float = 0.05
    display_angular_deflection_rad: float = 0.1
    #: Per-solid AABB fits as ``(size_m, centre_m)`` when multiple solids exist.
    solid_aabbs_m: tuple[
        tuple[tuple[float, float, float], tuple[float, float, float]], ...
    ] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_unit": self.source_unit,
            "size_m": list(self.size_m),
            "centre_m": list(self.centre_m),
            "backend": self.backend,
            "kernel_version": self.kernel_version,
            "display_triangle_count": len(self.display_triangles),
            "display_linear_deflection_mm": self.display_linear_deflection_mm,
            "display_angular_deflection_rad": self.display_angular_deflection_rad,
            "solid_aabb_count": len(self.solid_aabbs_m),
            "manifest": dict(self.manifest),
        }


@runtime_checkable
class CadAdapter(Protocol):
    backend_name: BackendName

    def generate(self, request: CadPartRequest) -> CadArtifact: ...


STANDARD_DIMENSIONS_M: Mapping[PartKind, Vector3] = {
    "frame": Vector3(0.45, 0.020, 0.020),
    "rail": Vector3(0.40, 0.012, 0.008),
    "carriage": Vector3(0.045, 0.027, 0.010),
    "bracket": Vector3(0.050, 0.050, 0.050),
}


def standard_part_request(
    part_kind: PartKind,
    *,
    part_id: str | None = None,
    seed: int = 42017,
) -> CadPartRequest:
    """Return the benchmark's canonical request for a generated part."""

    return CadPartRequest(
        part_id=part_id or f"printer_axis_{part_kind}",
        part_kind=part_kind,
        dimensions_m=STANDARD_DIMENSIONS_M[part_kind],
        seed=seed,
    )


def _primitives_for(request: CadPartRequest) -> tuple[BoxPrimitive, ...]:
    size = request.dimensions_m
    if request.part_kind != "bracket":
        return (BoxPrimitive(Vector3(0.0, 0.0, 0.0), size),)

    # Two boxes form an L-bracket.  Thickness is explicit and bounded so the
    # fallback remains deterministic for arbitrary positive dimensions.
    parameter_thickness = (
        None if request.parameters is None else request.parameters.get("thickness_m")
    )
    thickness = (
        float(parameter_thickness)
        if parameter_thickness is not None
        else min(size.x, size.z, 0.005)
    )
    if not 0 < thickness <= min(size.x, size.z):
        raise ValueError("bracket thickness_m must fit within its bounding box")
    return (
        BoxPrimitive(Vector3(0.0, 0.0, 0.0), Vector3(size.x, size.y, thickness)),
        BoxPrimitive(
            Vector3(0.0, 0.0, thickness),
            Vector3(thickness, size.y, size.z - thickness),
        ),
    )


def _normal(a: Vector3, b: Vector3, c: Vector3) -> Vector3:
    ab = b - a
    ac = c - a
    cross = Vector3(
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x,
    )
    length = cross.norm
    if math.isclose(length, 0.0, abs_tol=1e-18):
        raise ValueError("degenerate triangle in analytic STL")
    return cross.scaled(1.0 / length)


def _format_number(value: float) -> str:
    normalized = 0.0 if abs(value) < 0.5e-9 else value
    return f"{normalized:.9f}"


def _box_triangles(box: BoxPrimitive) -> tuple[tuple[Vector3, Vector3, Vector3], ...]:
    x0, y0, z0 = box.origin_m.as_list()
    x1 = x0 + box.size_m.x
    y1 = y0 + box.size_m.y
    z1 = z0 + box.size_m.z
    vertices = (
        Vector3(x0, y0, z0),
        Vector3(x1, y0, z0),
        Vector3(x1, y1, z0),
        Vector3(x0, y1, z0),
        Vector3(x0, y0, z1),
        Vector3(x1, y0, z1),
        Vector3(x1, y1, z1),
        Vector3(x0, y1, z1),
    )
    indices = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (3, 7, 6),
        (3, 6, 2),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    )
    return tuple(
        (vertices[first], vertices[second], vertices[third])
        for first, second, third in indices
    )


def boxes_to_ascii_stl(part_id: str, boxes: Sequence[BoxPrimitive]) -> str:
    """Serialize boxes as a valid, canonical ASCII STL solid."""

    if not _SAFE_PART_ID.fullmatch(part_id):
        raise ValueError("unsafe STL solid identifier")
    if not boxes:
        raise ValueError("at least one primitive is required")
    lines = [f"solid {part_id}"]
    for box in boxes:
        for a, b, c in _box_triangles(box):
            normal = _normal(a, b, c)
            lines.append(
                "  facet normal "
                + " ".join(
                    _format_number(item) for item in (normal.x, normal.y, normal.z)
                )
            )
            lines.append("    outer loop")
            for vertex in (a, b, c):
                lines.append(
                    "      vertex "
                    + " ".join(
                        _format_number(item)
                        for item in (vertex.x, vertex.y, vertex.z)
                    )
                )
            lines.append("    endloop")
            lines.append("  endfacet")
    lines.append(f"endsolid {part_id}")
    return "\n".join(lines) + "\n"


def _manifest(
    request: CadPartRequest,
    *,
    backend: BackendName,
    primitives: tuple[BoxPrimitive, ...],
    stl_ascii: str,
) -> dict[str, Any]:
    request_payload = {
        "part_id": request.part_id,
        "part_kind": request.part_kind,
        "dimensions_m": request.dimensions_m.as_list(),
        "seed": int(request.seed),
        "source_revision": request.source_revision,
        "parameters": (
            None
            if request.parameters is None
            else dict(sorted(request.parameters.items()))
        ),
    }
    source_sha256 = hashlib.sha256(
        json.dumps(request_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    mesh_sha256 = hashlib.sha256(stl_ascii.encode("ascii")).hexdigest()
    return {
        "schema_version": "1.0",
        "artifact_type": "cad_dimension_manifest",
        "adapter": "physical_agent.adapters.cad",
        "backend": backend,
        "part_id": request.part_id,
        "part_kind": request.part_kind,
        "seed": int(request.seed),
        "source_revision": request.source_revision,
        "units": {"internal_length": "m", "mesh_length": "m"},
        "dimensions_m": {
            "x": request.dimensions_m.as_list()[0],
            "y": request.dimensions_m.as_list()[1],
            "z": request.dimensions_m.as_list()[2],
        },
        "bounding_box_m": {
            "minimum": [0.0, 0.0, 0.0],
            "maximum": request.dimensions_m.as_list(),
        },
        "primitives": [primitive.as_dict() for primitive in primitives],
        "hashes": {
            "request_sha256": source_sha256,
            "mesh_sha256": mesh_sha256,
        },
    }


class AnalyticCadAdapter:
    """Pure-Python box CAD used as the deterministic baseline and fallback."""

    backend_name: BackendName = "analytic"

    def generate(self, request: CadPartRequest) -> CadArtifact:
        primitives = _primitives_for(request)
        stl_ascii = boxes_to_ascii_stl(request.part_id, primitives)
        manifest = _manifest(
            request,
            backend=self.backend_name,
            primitives=primitives,
            stl_ascii=stl_ascii,
        )
        return CadArtifact(
            request=request,
            backend=self.backend_name,
            primitives=primitives,
            stl_ascii=stl_ascii,
            manifest=manifest,
        )


#: Display tessellation for imported STEP (OpenCascade linear deflection, mm).
IMPORT_DISPLAY_LINEAR_MM = 0.05
#: Angular deflection in radians for the same tessellation.
IMPORT_DISPLAY_ANGULAR_RAD = 0.1


def _solid_aabbs_si(
    shape: Any,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """Per-solid AABB fits in SI metres; empty when the kernel cannot enumerate."""

    solids = []
    try:
        candidates = shape.Solids() if hasattr(shape, "Solids") else []
    except Exception:
        return ()
    for solid in candidates or []:
        try:
            bbox = solid.BoundingBox()
        except Exception:
            continue
        size_mm = (float(bbox.xlen), float(bbox.ylen), float(bbox.zlen))
        if min(size_mm) <= 0:
            continue
        centre_mm = (
            float(bbox.xmin + bbox.xmax) / 2.0,
            float(bbox.ymin + bbox.ymax) / 2.0,
            float(bbox.zmin + bbox.zmax) / 2.0,
        )
        solids.append(
            (
                tuple(value * 0.001 for value in size_mm),
                tuple(value * 0.001 for value in centre_mm),
            )
        )
    return tuple(solids)


def _tessellate_shape_si(
    shape: Any,
    *,
    linear_mm: float = IMPORT_DISPLAY_LINEAR_MM,
    angular_rad: float = IMPORT_DISPLAY_ANGULAR_RAD,
) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, int, int], ...]]:
    """Tessellate a CadQuery/OCCT shape; return SI-metre vertices and triangles."""

    try:
        raw_vertices, raw_triangles = shape.tessellate(linear_mm, angular_rad)
    except Exception as exc:
        raise ValueError(f"CadQuery failed to tessellate imported solid: {exc}") from exc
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
        a, b, c = (int(tri[0]), int(tri[1]), int(tri[2]))
        if min(a, b, c) < 0 or max(a, b, c) >= n_vertices:
            raise ValueError("CadQuery tessellation returned an out-of-range triangle")
        triangles.append((a, b, c))
    return tuple(vertices), tuple(triangles)


class CadQueryAdapter:
    """Optional CadQuery geometry construction with deterministic STL output.

    CadQuery/OpenCascade tessellation can vary across versions.  The adapter
    therefore constructs and validates the exact solid with CadQuery while the
    portable artifact is emitted by the canonical box tessellator above.  This
    keeps golden hashes stable and still gives callers a real CadQuery model via
    :meth:`build_model`.
    """

    backend_name: BackendName = "cadquery"

    def __init__(self, module_name: str = "cadquery") -> None:
        self._module_name = module_name
        self._cadquery: Any | None = None

    def _load(self) -> Any:
        if self._cadquery is None:
            try:
                self._cadquery = importlib.import_module(self._module_name)
            except ImportError as exc:
                raise CadBackendUnavailable(
                    "CadQuery is optional; install the 'cad' extra or select the "
                    "analytic backend"
                ) from exc
        return self._cadquery

    def is_available(self) -> bool:
        try:
            self._load()
        except CadBackendUnavailable:
            return False
        return True

    def build_model(self, request: CadPartRequest) -> Any:
        cq = self._load()
        primitives = _primitives_for(request)
        result: Any | None = None
        for primitive in primitives:
            size = primitive.size_m
            origin = primitive.origin_m
            solid = (
                cq.Workplane("XY")
                .box(size.x, size.y, size.z, centered=(False, False, False))
                .translate((origin.x, origin.y, origin.z))
            )
            result = solid if result is None else result.union(solid)
        return result

    def generate(self, request: CadPartRequest) -> CadArtifact:
        model = self.build_model(request)
        if model is None:
            raise RuntimeError("CadQuery returned no model")
        baseline = AnalyticCadAdapter().generate(request)
        manifest = dict(baseline.manifest)
        manifest["backend"] = self.backend_name
        manifest["geometry_kernel"] = "CadQuery/OpenCascade"
        return replace(baseline, backend=self.backend_name, manifest=manifest)

    def import_step(
        self,
        path: str | Path,
        *,
        part_id: str | None = None,
        display_linear_mm: float = IMPORT_DISPLAY_LINEAR_MM,
        display_angular_rad: float = IMPORT_DISPLAY_ANGULAR_RAD,
    ) -> ImportedCadGeometry:
        """Load a real STEP file through CadQuery/OpenCascade.

        The B-rep is measured in the kernel's millimetre frame and converted to
        SI metres at this boundary. Collision geometry downstream uses a
        conservative axis-aligned bounding box fit — that fit is estimated, not
        a claim of exact contact surfaces. Display geometry is an OpenCascade
        tessellation of the same solid.
        """

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"STEP file not found: {source}")
        payload = source.read_bytes()
        if not payload:
            raise ValueError(f"STEP file is empty: {source}")

        cq = self._load()
        try:
            workplane = cq.importers.importStep(str(source.resolve()))
        except Exception as exc:  # CadQuery raises assorted kernel errors
            raise ValueError(f"CadQuery failed to import STEP {source}: {exc}") from exc
        shape = workplane.val() if hasattr(workplane, "val") else workplane
        if shape is None:
            raise ValueError(f"CadQuery imported no solid from {source}")
        try:
            bbox = shape.BoundingBox()
        except Exception as exc:
            raise ValueError(f"CadQuery could not bound STEP {source}: {exc}") from exc

        size_mm = (float(bbox.xlen), float(bbox.ylen), float(bbox.zlen))
        if min(size_mm) <= 0:
            raise ValueError(
                f"STEP {source} has a non-positive bounding box {size_mm}"
            )
        centre_mm = (
            float(bbox.xmin + bbox.xmax) / 2.0,
            float(bbox.ymin + bbox.ymax) / 2.0,
            float(bbox.zmin + bbox.zmax) / 2.0,
        )
        # OpenCascade / CadQuery STEP is millimetres; Franklin is SI.
        size_m = tuple(value * 0.001 for value in size_mm)
        centre_m = tuple(value * 0.001 for value in centre_mm)

        stem = source.stem
        resolved_id = part_id or stem
        if not _SAFE_PART_ID.fullmatch(resolved_id):
            raise ValueError(
                "part_id must contain only letters, numbers, '.', '_' or '-'"
            )

        vertices_m, triangles = _tessellate_shape_si(
            shape,
            linear_mm=float(display_linear_mm),
            angular_rad=float(display_angular_rad),
        )

        solid_aabbs = _solid_aabbs_si(shape)
        # Only advertise multi-solid AABBs when they improve on the envelope.
        if len(solid_aabbs) <= 1:
            solid_aabbs = ()
            collision_kind = "aabb"
            collision_note = (
                "MuJoCo collision uses the STEP AABB fit, not exact B-rep contact"
            )
        else:
            collision_kind = "solid_aabbs"
            collision_note = (
                f"MuJoCo collision uses {len(solid_aabbs)} per-solid AABB fits "
                "(still estimated; not exact B-rep contact)"
            )

        kernel_version = getattr(cq, "__version__", "unknown")
        source_sha = hashlib.sha256(payload).hexdigest()
        return ImportedCadGeometry(
            part_id=resolved_id,
            source_path=str(source.resolve()),
            source_sha256=source_sha,
            source_unit="mm",
            size_m=(float(size_m[0]), float(size_m[1]), float(size_m[2])),
            centre_m=(float(centre_m[0]), float(centre_m[1]), float(centre_m[2])),
            backend=self.backend_name,
            kernel_version=str(kernel_version),
            display_vertices_m=vertices_m,
            display_triangles=triangles,
            display_linear_deflection_mm=float(display_linear_mm),
            display_angular_deflection_rad=float(display_angular_rad),
            solid_aabbs_m=solid_aabbs,
            manifest={
                "geometry": {
                    "status": "imported",
                    "backend": self.backend_name,
                    "kernel": "CadQuery/OpenCascade",
                    "kernel_version": str(kernel_version),
                    "source_path": str(source.resolve()),
                    "source_sha256": source_sha,
                    "source_unit": "mm",
                    "size_m": list(size_m),
                    "centre_m": list(centre_m),
                    "collision": {
                        "status": "estimated",
                        "kind": collision_kind,
                        "solid_count": len(solid_aabbs) or 1,
                        "note": collision_note,
                    },
                    "display": {
                        "status": "tessellated",
                        "kind": "occt_tessellation",
                        "linear_deflection_mm": float(display_linear_mm),
                        "angular_deflection_rad": float(display_angular_rad),
                        "triangle_count": len(triangles),
                        "vertex_count": len(vertices_m),
                        "note": (
                            "Display mesh is OpenCascade tessellation of the "
                            "imported B-rep; not used for collision"
                        ),
                    },
                }
            },
        )


def select_cad_adapter(
    *,
    prefer_cadquery: bool = True,
    require_cadquery: bool = False,
) -> CadAdapter:
    """Select the optional kernel or the deterministic pure-Python fallback."""

    if prefer_cadquery or require_cadquery:
        adapter = CadQueryAdapter()
        if adapter.is_available():
            return adapter
        if require_cadquery:
            raise CadBackendUnavailable("CadQuery was explicitly required")
    return AnalyticCadAdapter()

