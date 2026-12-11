"""STL files as parts, and the question an STL cannot answer by itself.

A triangle soup only bounds a solid if it is closed. The tests that matter here
are the ones where the answer is "no volume", because that is the case software
usually gets wrong: it welds, sums signed tetrahedra anyway, and prints a
number for a mesh with a hole in it.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from physical_agent.hardware.catalogue import build
from physical_agent.hardware.solids import Mesh
from physical_agent.hardware.stl_export import write_stl
from physical_agent.hardware.stl_import import (
    import_stl_part,
    inspect_mesh,
    part_from_stl,
    read_stl,
    rehydrate_stl_meshes,
)

PLATE_MM = (100.0, 60.0, 8.0)
PLATE_CM3 = 48.0


@pytest.fixture
def plate_stl(tmp_path: Path) -> Path:
    part = build("panel", width_m=0.10, depth_m=0.06, thickness_m=0.008)
    target = tmp_path / "plate.stl"
    write_stl(part.mesh(), target)
    return target


# --- geometry survives the round trip exactly ------------------------------- #


def test_a_written_stl_reads_back_at_the_same_volume(plate_stl: Path) -> None:
    topology = inspect_mesh(read_stl(plate_stl, units="mm"))
    assert topology.closed
    assert topology.consistently_oriented
    assert topology.volume_m3 * 1e6 == pytest.approx(PLATE_CM3, rel=1e-9)


def test_an_ascii_stl_reads_the_same_as_a_binary_one(tmp_path: Path) -> None:
    mesh = build("panel", width_m=0.10, depth_m=0.06, thickness_m=0.008).mesh()
    binary = tmp_path / "b.stl"
    write_stl(mesh, binary)

    # Hand-written ASCII of the same triangles.
    lines = ["solid plate"]
    points, faces = mesh.as_arrays()
    for a, b, c in faces:
        lines.append("facet normal 0 0 0")
        lines.append("  outer loop")
        for index in (a, b, c):
            x, y, z = points[index] * 1000.0
            lines.append(f"    vertex {x:.6f} {y:.6f} {z:.6f}")
        lines.append("  endloop")
        lines.append("endfacet")
    lines.append("endsolid plate")
    ascii_path = tmp_path / "a.stl"
    ascii_path.write_text("\n".join(lines), encoding="utf-8")

    from_binary = inspect_mesh(read_stl(binary, units="mm"))
    from_ascii = inspect_mesh(read_stl(ascii_path, units="mm"))
    assert from_ascii.closed and from_binary.closed
    assert from_ascii.volume_m3 == pytest.approx(from_binary.volume_m3, rel=1e-6)


def test_units_are_honoured(plate_stl: Path) -> None:
    """The same file read as metres is a thousand times bigger per axis."""

    as_mm = inspect_mesh(read_stl(plate_stl, units="mm"))
    as_m = inspect_mesh(read_stl(plate_stl, units="m"))
    assert as_m.volume_m3 == pytest.approx(as_mm.volume_m3 * 1e9, rel=1e-6)


# --- the mesh has to be closed before anything is claimed ------------------- #


def test_an_open_mesh_is_refused_a_volume(tmp_path: Path) -> None:
    """The failure this module exists for."""

    mesh = build("panel", width_m=0.10, depth_m=0.06, thickness_m=0.008).mesh()
    points, faces = mesh.as_arrays()
    # Delete one triangle: the box now has a hole in it.
    holed = Mesh(
        vertices=[tuple(float(v) for v in row) for row in points],
        triangles=[tuple(int(i) for i in row) for row in faces[:-1]],
    )
    topology = inspect_mesh(holed)

    assert not topology.closed
    assert topology.boundary_edges == 3
    assert topology.volume_m3 is None, (
        "an open mesh has no interior; reporting a volume for one is the bug"
    )
    assert "no volume can be claimed" in topology.detail


def test_a_part_from_an_open_mesh_carries_no_mass(tmp_path: Path) -> None:
    mesh = build("panel", width_m=0.10, depth_m=0.06, thickness_m=0.008).mesh()
    points, faces = mesh.as_arrays()
    target = tmp_path / "open.stl"
    write_stl(
        Mesh(
            vertices=[tuple(float(v) for v in row) for row in points],
            triangles=[tuple(int(i) for i in row) for row in faces[:-2]],
        ),
        target,
    )
    part, topology = part_from_stl(target, units="mm", material="PLA")

    assert not topology.closed
    assert part.mass_kg is None
    assert part.parameters["mesh_closed"] is False
    # And it still places: the envelope is real even when the volume is not.
    assert part.mesh().triangle_count > 0

    with pytest.raises(ValueError, match="not a closed mesh"):
        import_stl_part(target, units="mm", require_closed=True)


def test_welding_is_what_makes_the_topology_readable(plate_stl: Path) -> None:
    """STL stores 3 loose vertices per triangle; unwelded, everything is open."""

    raw = read_stl(plate_stl, units="mm")
    # 12 triangles of a box, stored as 36 independent vertices.
    assert len(raw.vertices) == raw.triangle_count * 3
    assert inspect_mesh(raw).closed, "inspect_mesh must weld before counting"


# --- as a part -------------------------------------------------------------- #


def test_mass_comes_from_the_mesh_and_its_material(plate_stl: Path) -> None:
    from physical_agent.hardware.catalogue import DENSITY_KG_M3

    for material in ("PLA", "6061-T6 aluminium"):
        part = import_stl_part(plate_stl, units="mm", material=material)
        assert part.mass_kg == pytest.approx(
            PLATE_CM3 * 1e-6 * DENSITY_KG_M3[material], rel=1e-6
        )


def test_an_unknown_material_is_refused(plate_stl: Path) -> None:
    with pytest.raises(ValueError, match="unknown material"):
        part_from_stl(plate_stl, material="unobtainium")


def test_collision_is_declared_estimated(plate_stl: Path) -> None:
    """A concave mesh colliding as its box must say so, not imply exactness."""

    part = import_stl_part(plate_stl, units="mm")
    assert part.parameters["collision_status"] == "estimated"
    assert part.parameters["collision_kind"] == "aabb"
    assert len(part.solids) == 1 and part.solids[0].shape == "box"


def test_a_truncated_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "bad.stl"
    target.write_bytes(b"\0" * 80 + struct.pack("<I", 500) + b"\0" * 40)
    with pytest.raises(ValueError, match="truncated"):
        read_stl(target)


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        part_from_stl(tmp_path / "nope.stl")


# --- documents -------------------------------------------------------------- #


def test_the_mesh_is_rebuilt_after_a_document_round_trip(
    plate_stl: Path, tmp_path: Path
) -> None:
    from physical_agent.hardware.document import (
        load_document,
        new_document,
        save_document,
    )
    from physical_agent.hardware.editor import EditSession

    session = EditSession()
    part = import_stl_part(plate_stl, units="mm", part_id="plate")
    before = part.mesh().triangle_count
    session.add_imported(part, position_m=(0.0, 0.0, 0.0))

    path = save_document(new_document(session.assembly, document_id="d"), tmp_path)
    restored = load_document(path).assembly

    # The mesh is deliberately not serialised; load_document re-reads it from
    # the source file, so it is already back by the time we look.
    assert restored.instances[0].part.display_mesh is not None
    assert restored.instances[0].part.mesh().triangle_count == before
    # And a second pass has nothing left to do.
    assert rehydrate_stl_meshes(restored) == 0


def test_a_changed_source_file_is_not_silently_rehydrated(
    plate_stl: Path, tmp_path: Path
) -> None:
    """The hash is the guard: different file, no mesh, rather than wrong mesh."""

    from physical_agent.hardware.editor import EditSession

    session = EditSession()
    part = import_stl_part(plate_stl, units="mm", part_id="plate")
    session.add_imported(part, position_m=(0.0, 0.0, 0.0))
    session.assembly.instances[0].part.display_mesh = None

    write_stl(
        build("panel", width_m=0.20, depth_m=0.06, thickness_m=0.008).mesh(),
        plate_stl,
    )
    assert rehydrate_stl_meshes(session.assembly) == 0


# --- mesh-backed catalogue parts -------------------------------------------- #


def test_a_catalogue_part_picks_up_a_mesh_from_the_library(
    tmp_path: Path,
) -> None:
    """Real geometry for a builder whose primitives are an approximation."""

    from physical_agent.hardware.catalogue import build as catalogue_build
    from physical_agent.hardware.stl_import import mesh_library_root

    plain = catalogue_build("ball_bearing", designation="608-2RS")
    baseline = plain.mesh().triangle_count

    # A distinctly different mesh, so "did it load" is not a guess.
    library = mesh_library_root(tmp_path) / "ball_bearing"
    library.mkdir(parents=True)
    stand_in = build("panel", width_m=0.022, depth_m=0.022, thickness_m=0.007)
    write_stl(stand_in.mesh(), library / "608-2RS.stl")

    backed = catalogue_build(
        "ball_bearing", designation="608-2RS", workspace=tmp_path
    )
    assert backed.parameters["display_status"] == "mesh_library"
    assert backed.mesh().triangle_count == 12 != baseline
    assert backed.parameters["mesh_closed"] is True
    # Collision and mass still come from the primitives, and the part says so.
    assert backed.parameters["collision_kind"] == "primitives"
    assert len(backed.solids) == len(plain.solids)


def test_a_part_with_no_library_mesh_is_unchanged(tmp_path: Path) -> None:
    from physical_agent.hardware.catalogue import build as catalogue_build

    part = catalogue_build(
        "ball_bearing", designation="608-2RS", workspace=tmp_path
    )
    assert "mesh_source" not in part.parameters
    assert part.mesh().triangle_count > 0


# --- exact mass properties from a closed mesh -------------------------------- #


def test_a_closed_mesh_gives_exact_mass_properties() -> None:
    """Closed form, not sampling: a box must come back to machine precision."""

    import numpy as np

    from physical_agent.hardware.massprops import mesh_mass_properties
    from physical_agent.hardware.solids import Solid

    density = 2700.0
    box = Solid(shape="box", size_m=(0.10, 0.06, 0.008))
    got = mesh_mass_properties(box.mesh(), density_kg_m3=density)

    volume = 0.10 * 0.06 * 0.008
    mass = volume * density
    assert got.volume_m3 == pytest.approx(volume, rel=1e-12)
    assert got.sample_count == 0, "a closed form has no samples"
    assert got.relative_standard_error == 0.0
    inertia = np.array(got.inertia_kg_m2)
    for index, (u, v) in enumerate(((0.06, 0.008), (0.10, 0.008), (0.10, 0.06))):
        assert inertia[index, index] == pytest.approx(
            mass * (u**2 + v**2) / 12.0, rel=1e-12
        )
    assert np.abs(inertia - np.diag(np.diag(inertia))).max() < 1e-18


def test_the_parallel_axis_shift_is_applied() -> None:
    """Inertia is about the centre of mass, wherever the mesh happens to sit."""

    import numpy as np

    from physical_agent.hardware.massprops import mesh_mass_properties
    from physical_agent.hardware.solids import Solid, Transform

    size = (0.04, 0.03, 0.02)
    at_origin = mesh_mass_properties(
        Solid(shape="box", size_m=size).mesh(), density_kg_m3=2700.0
    )
    moved = mesh_mass_properties(
        Solid(
            shape="box", size_m=size,
            transform=Transform(position_m=(0.5, -0.3, 0.2)),
        ).mesh(),
        density_kg_m3=2700.0,
    )
    assert moved.centre_of_mass_m == pytest.approx((0.5, -0.3, 0.2), abs=1e-12)
    assert np.allclose(
        np.array(moved.inertia_kg_m2), np.array(at_origin.inertia_kg_m2), atol=1e-15
    ), "translating a body must not change its inertia about its own centre"


def test_an_imported_part_stops_weighing_its_bounding_box(tmp_path) -> None:
    """The defect this fixes: imports had the mass and inertia of an envelope.

    ``solids`` for an import is a single AABB, and every gravity torque and
    mass-matrix entry downstream read from the same sampler.
    """

    from physical_agent.hardware.massprops import (
        compute_mass_properties,
        part_mass_properties,
    )

    source = build("ball_bearing", designation="6001-2RS")
    target = tmp_path / "bearing.stl"
    write_stl(source.mesh(), target)
    part = import_stl_part(target, units="mm", material="bearing steel")

    envelope = compute_mass_properties(
        part.solids, fallback_material=part.material, samples=200_000
    )
    actual = part_mass_properties(part)

    assert actual.sample_count == 0, "a closed import must use the closed form"
    assert actual.mass_kg < envelope.mass_kg / 1.5, (
        "a bored bearing must not weigh what its bounding box would"
    )
    assert actual.volume_m3 == pytest.approx(
        part.parameters["mesh_volume_m3"], rel=1e-9
    )


def test_an_open_mesh_still_falls_back_to_its_solids(tmp_path) -> None:
    """No volume means no closed form; sampling the envelope is the honest floor."""

    from physical_agent.hardware.massprops import part_mass_properties

    mesh = build("panel", width_m=0.10, depth_m=0.06, thickness_m=0.008).mesh()
    points, faces = mesh.as_arrays()
    target = tmp_path / "open.stl"
    write_stl(
        Mesh(
            vertices=[tuple(float(v) for v in row) for row in points],
            triangles=[tuple(int(i) for i in row) for row in faces[:-1]],
        ),
        target,
    )
    part = import_stl_part(target, units="mm", material="PLA")
    assert part.parameters["mesh_closed"] is False
    assert part_mass_properties(part).sample_count > 0
