"""STL files as placeable parts.

STEP import already existed; STL did not, which left the most common exchange
format in hobby and additive manufacturing outside the tool. An STL is also a
different kind of thing from a STEP file and the difference matters:

* A STEP file is a B-rep. It has faces, edges and exact surfaces, so a hole is
  a cylinder you can measure and mate to.
* An STL is a triangle soup. It has no features at all, and — critically — no
  guarantee of being closed. An unclosed mesh has no interior, so it has no
  volume, no mass and no centre of mass. Software that reports one anyway is
  making it up.

So the first thing this module does with a mesh is ask whether it is closed,
by welding coincident vertices and counting how many triangles share each edge.
A closed, consistently oriented mesh gets an exact volume from the divergence
theorem and a mass from its material. An open one is reported as open, keeps
its envelope, and is refused a volume rather than given a plausible number.

Collision stays an axis-aligned fit, as it does for STEP: a concave mesh needs
convex decomposition before an engine can use it directly, and pretending
otherwise would make a C-shaped bracket collide as a filled block without
saying so.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from .catalogue import DENSITY_KG_M3, CatalogPart, Port
from .solids import Mesh, Solid, Transform

#: Colour for geometry that came from a file rather than a builder.
IMPORTED_COLOR = "#7FA6C9"

Units = Literal["mm", "m"]


class MeshTopology(BaseModel):
    """What a triangle soup turns out to be, once its edges are counted."""

    model_config = ConfigDict(extra="forbid")

    triangle_count: int
    vertex_count: int
    #: Edges used by exactly two triangles, as every edge of a closed surface is.
    shared_edges: int = 0
    #: Edges used by one triangle: the mesh has a hole in it.
    boundary_edges: int = 0
    #: Edges used by three or more: the mesh self-intersects or is layered.
    non_manifold_edges: int = 0
    #: True when every edge is shared by exactly two triangles.
    closed: bool = False
    #: True when each shared edge is traversed once in each direction, which is
    #: what makes the divergence-theorem volume signed consistently.
    consistently_oriented: bool = False
    #: Only meaningful when ``closed``; ``None`` otherwise, deliberately.
    volume_m3: float | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _weld(mesh: Mesh, *, tol_m: float = 1e-9) -> Mesh:
    """Merge coincident vertices so edge topology means something.

    STL stores every triangle's three vertices independently, so a cube arrives
    as 36 unrelated points. Without welding, every edge looks like a boundary
    edge and every mesh looks open.
    """

    if not mesh.vertices:
        return mesh
    scale = 1.0 / max(tol_m, 1e-12)
    keyed: dict[tuple[int, int, int], int] = {}
    vertices: list[tuple[float, float, float]] = []
    remap: list[int] = []
    for vertex in mesh.vertices:
        key = (
            int(round(vertex[0] * scale)),
            int(round(vertex[1] * scale)),
            int(round(vertex[2] * scale)),
        )
        index = keyed.get(key)
        if index is None:
            index = len(vertices)
            keyed[key] = index
            vertices.append((float(vertex[0]), float(vertex[1]), float(vertex[2])))
        remap.append(index)
    triangles = []
    for a, b, c in mesh.triangles:
        tri = (remap[a], remap[b], remap[c])
        # Drop degenerate triangles: they carry no area and would show up as
        # spurious boundary edges.
        if len({*tri}) == 3:
            triangles.append(tri)
    return Mesh(vertices=vertices, triangles=triangles)


@gated("physical_agent.hardware.stl_import.inspect_mesh")
def inspect_mesh(mesh: Mesh, *, tol_m: float = 1e-9) -> MeshTopology:
    """Count edges to decide whether this mesh bounds a solid."""

    welded = _weld(mesh, tol_m=tol_m)
    report = MeshTopology(
        triangle_count=welded.triangle_count,
        vertex_count=len(welded.vertices),
    )
    if not welded.triangles:
        report.detail = "no triangles"
        return report

    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    for a, b, c in welded.triangles:
        for start, end in ((a, b), (b, c), (c, a)):
            directed[(start, end)] = directed.get((start, end), 0) + 1
            key = (start, end) if start < end else (end, start)
            undirected[key] = undirected.get(key, 0) + 1

    for count in undirected.values():
        if count == 2:
            report.shared_edges += 1
        elif count == 1:
            report.boundary_edges += 1
        else:
            report.non_manifold_edges += 1

    report.closed = (
        report.boundary_edges == 0 and report.non_manifold_edges == 0
    )
    report.consistently_oriented = all(
        count == 1 for count in directed.values()
    )
    if report.closed and report.consistently_oriented:
        report.volume_m3 = float(welded.volume_m3())
        report.detail = "closed and consistently oriented"
    elif report.closed:
        report.detail = (
            "closed but not consistently oriented: some triangles wind the "
            "opposite way, so the signed volume does not sum"
        )
    else:
        parts = []
        if report.boundary_edges:
            parts.append(f"{report.boundary_edges} boundary edges (holes)")
        if report.non_manifold_edges:
            parts.append(f"{report.non_manifold_edges} non-manifold edges")
        report.detail = (
            "open mesh: " + ", ".join(parts) + "; no volume can be claimed"
        )
    return report


def read_stl(path: str | Path, *, units: Units = "mm") -> Mesh:
    """Load an STL, binary or ASCII, into an SI-metre mesh."""

    data = Path(path).read_bytes()
    if len(data) < 15:
        raise ValueError(f"{path} is too small to be an STL file")
    # An ASCII STL starts with "solid", but so do some binary files written by
    # careless exporters. The reliable test is whether the binary triangle
    # count matches the file length.
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + count * 50:
            return _read_binary(data, units)
    lowered = data[:80].lstrip().lower()
    if lowered.startswith(b"solid"):
        return _read_ascii(data.decode("utf-8", errors="replace"), units)
    if len(data) >= 84:
        return _read_binary(data, units)
    raise ValueError(f"{path} is neither a readable binary nor ASCII STL")


def _read_binary(data: bytes, units: Units) -> Mesh:
    count = struct.unpack_from("<I", data, 80)[0]
    needed = 84 + count * 50
    if len(data) < needed:
        raise ValueError(
            f"STL truncated: header claims {count} triangles, which needs "
            f"{needed} bytes but the file has {len(data)}"
        )
    scale = 0.001 if units == "mm" else 1.0
    raw = np.frombuffer(data, dtype=np.uint8, count=count * 50, offset=84)
    raw = raw.reshape(count, 50)
    # Bytes 12..48 of each 50-byte record are the three vertices.
    points = raw[:, 12:48].copy().view(np.float32).reshape(count * 3, 3)
    vertices = (points.astype(np.float64) * scale).tolist()
    triangles = np.arange(count * 3, dtype=int).reshape(count, 3).tolist()
    return Mesh(
        vertices=[tuple(v) for v in vertices],
        triangles=[tuple(t) for t in triangles],
    )


def _read_ascii(text: str, units: Units) -> Mesh:
    scale = 0.001 if units == "mm" else 1.0
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    pending: list[int] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.lower().startswith("vertex"):
            continue
        parts = stripped.split()
        if len(parts) < 4:
            raise ValueError(f"malformed STL vertex line: {stripped!r}")
        vertices.append(
            (
                float(parts[1]) * scale,
                float(parts[2]) * scale,
                float(parts[3]) * scale,
            )
        )
        pending.append(len(vertices) - 1)
        if len(pending) == 3:
            triangles.append((pending[0], pending[1], pending[2]))
            pending = []
    if pending:
        raise ValueError("ASCII STL ended mid-facet")
    return Mesh(vertices=vertices, triangles=triangles)


@gated("physical_agent.hardware.stl_import.part_from_stl")
def part_from_stl(
    path: str | Path,
    *,
    part_id: str | None = None,
    units: Units = "mm",
    material: str = "PLA",
    name: str | None = None,
) -> tuple[CatalogPart, MeshTopology]:
    """Build a placeable part from an STL file, and say what the mesh is.

    Returns the part and the topology report together, so a caller cannot use
    the geometry without having been told whether it is closed.
    """

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"no STL file at {source}")
    if material not in DENSITY_KG_M3:
        raise ValueError(
            f"unknown material {material!r}; expected one of "
            f"{sorted(DENSITY_KG_M3)}"
        )

    mesh = _weld(read_stl(source, units=units))
    if not mesh.triangles:
        raise ValueError(f"{source} contains no triangles")
    topology = inspect_mesh(mesh)

    low, high = mesh.bounds()
    size = tuple(max(float(high[i] - low[i]), 1e-6) for i in range(3))
    centre = tuple(float((high[i] + low[i]) / 2.0) for i in range(3))
    identifier = part_id or source.stem.replace(" ", "_")

    mass: float | None = None
    if topology.volume_m3 is not None:
        mass = float(topology.volume_m3 * DENSITY_KG_M3[material])

    return (
        CatalogPart(
            id=identifier,
            name=name or f"Imported {source.name}",
            category="imported",
            standard="stl_import",
            material=material,
            # Collision envelope, exactly as for STEP: an axis-aligned box.
            # The display mesh below is the real shape.
            solids=[
                Solid(
                    shape="box", size_m=size,
                    transform=Transform(position_m=centre),
                    color_hex=IMPORTED_COLOR, material=material,
                )
            ],
            # A mesh part has no features, so no ports are invented. One face
            # port at the envelope base is offered because something has to be
            # mateable for the part to be placed against anything.
            ports=[
                Port(
                    id="base", kind="face",
                    transform=Transform(
                        position_m=(centre[0], centre[1], low[2]),
                        rotation_euler_xyz_rad=(np.pi, 0.0, 0.0),
                    ),
                    designation="envelope base",
                )
            ],
            mass_kg=mass,
            display_mesh=mesh,
            parameters={
                "source_path": str(source.resolve()),
                "source_sha256": hashlib.sha256(
                    source.read_bytes()
                ).hexdigest(),
                "source_unit": units,
                "backend": "stl",
                "display_status": "mesh",
                "display_triangle_count": mesh.triangle_count,
                "collision_status": "estimated",
                "collision_kind": "aabb",
                "mesh_closed": topology.closed,
                "mesh_volume_m3": topology.volume_m3,
                "mesh_detail": topology.detail,
            },
        ),
        topology,
    )


@gated("physical_agent.hardware.stl_import.import_stl_part")
def import_stl_part(
    path: str | Path,
    *,
    part_id: str | None = None,
    units: Units = "mm",
    material: str = "PLA",
    require_closed: bool = False,
) -> CatalogPart:
    """Load an STL as a part. Set ``require_closed`` to refuse an open mesh."""

    part, topology = part_from_stl(
        path, part_id=part_id, units=units, material=material
    )
    if require_closed and not topology.closed:
        raise ValueError(
            f"{Path(path).name} is not a closed mesh, so it has no volume or "
            f"mass: {topology.detail}"
        )
    return part


def rehydrate_stl_meshes(assembly: Any) -> int:
    """Re-read STL display meshes that were not serialised into a document.

    Mirrors ``cad_import.rehydrate_display_meshes``. A missing or changed
    source file leaves the part on its envelope box rather than inventing
    geometry, and the hash is what decides.
    """

    refreshed = 0
    for instance in assembly.instances:
        part = instance.part
        if part.display_mesh is not None and part.display_mesh.triangles:
            continue
        if part.standard != "stl_import":
            continue
        source = part.parameters.get("source_path")
        if not source:
            continue
        path = Path(str(source))
        if not path.is_file():
            continue
        expected = part.parameters.get("source_sha256")
        if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            continue
        units = part.parameters.get("source_unit", "mm")
        part.display_mesh = _weld(read_stl(path, units=units))
        refreshed += 1
    return refreshed


__all__ = [
    "IMPORTED_COLOR",
    "MeshTopology",
    "import_stl_part",
    "inspect_mesh",
    "part_from_stl",
    "read_stl",
    "rehydrate_stl_meshes",
]


# ------------------------------------------------------------------ #
# Mesh-backed catalogue parts
# ------------------------------------------------------------------ #

#: Where mesh overrides for catalogue builders live, relative to a workspace.
MESH_LIBRARY_DIRNAME = Path("components") / "meshes"


def mesh_library_root(workspace: str | Path = ".") -> Path:
    return Path(workspace) / MESH_LIBRARY_DIRNAME


def mesh_candidates(part: CatalogPart) -> list[str]:
    """File stems that would supply this part's geometry, best match first.

    A catalogue part is composed from primitives, which is why a bearing
    compiles to a solid puck. Dropping ``ball_bearing/608-2RS.stl`` into the
    mesh library replaces what is *drawn* with the real shape while leaving the
    primitives as the collision proxy — a tessellation is not something an
    engine can collide against without convex decomposition, so the two stay
    separate and the part says which is which.
    """

    names: list[str] = []
    designation = part.parameters.get("designation")
    builder = part.parameters.get("builder") or part.id.split("_")[0]
    if designation:
        names.append(f"{builder}/{designation}")
        names.append(str(designation))
    names.append(part.id)
    names.append(builder)
    return names


@gated("stl_import.find_part_mesh")
def find_part_mesh(
    part: CatalogPart, *, workspace: str | Path = "."
) -> Path | None:
    root = mesh_library_root(workspace)
    if not root.is_dir():
        return None
    for stem in mesh_candidates(part):
        candidate = root / f"{stem}.stl"
        if candidate.is_file():
            return candidate
    return None


@gated("physical_agent.hardware.stl_import.attach_part_mesh")
def attach_part_mesh(
    part: CatalogPart,
    *,
    workspace: str | Path = ".",
    units: Units = "mm",
) -> bool:
    """Give a catalogue part real geometry from the mesh library, if any exists.

    Returns whether a mesh was attached. The part's ``solids`` are untouched:
    they remain the collision and mass model, and ``mesh_source`` records that
    what you see is no longer what is simulated.
    """

    found = find_part_mesh(part, workspace=workspace)
    if found is None:
        return False
    mesh = _weld(read_stl(found, units=units))
    if not mesh.triangles:
        return False
    part.display_mesh = mesh
    topology = inspect_mesh(mesh)
    part.parameters["mesh_source"] = str(found)
    part.parameters["mesh_closed"] = topology.closed
    part.parameters["mesh_triangle_count"] = mesh.triangle_count
    part.parameters["display_status"] = "mesh_library"
    # The primitives still carry collision and inertia; say so, because the
    # rendered shape and the simulated shape have just stopped matching.
    part.parameters["collision_kind"] = "primitives"
    part.parameters["collision_status"] = "estimated"
    return True
