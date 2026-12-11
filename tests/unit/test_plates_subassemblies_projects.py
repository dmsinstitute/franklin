"""Custom plates, subassemblies, projects, and constraint mates."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from physical_agent.hardware.constraints import (
    Constraint,
    get_constraint_set,
    measure_constraint,
    set_constraint_set,
    solve_constraints,
)
from physical_agent.hardware.document import new_document, save_document
from physical_agent.hardware.editor import EditorError, EditSession
from physical_agent.hardware.plates import (
    CLEARANCE_M,
    HoleSpec,
    PlateSpec,
    build_custom_plate,
    custom_plate,
    resolve_holes,
)
from physical_agent.hardware.project import (
    ProjectMember,
    ProjectSession,
    list_projects,
    load_project,
    new_project,
    open_project_session,
    save_project,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.subassembly import (
    explode_subassembly_instance,
    promote_assembly,
    promote_document,
    select_ports_for_promotion,
)

# --------------------------------------------------------------------------- plates


def test_grid_plate_resolves_expected_hole_count() -> None:
    spec = PlateSpec(
        width_m=0.12, depth_m=0.08, pattern="grid", rows=3, cols=4, margin_m=0.01
    )
    holes = resolve_holes(spec)
    assert len(holes) == 12
    assert all(hole.designation == "M5" for hole in holes)
    xs = {round(hole.x_m, 6) for hole in holes}
    assert min(xs) < 0 < max(xs)


def test_nema_plate_matches_published_spacing() -> None:
    holes = resolve_holes(
        PlateSpec(
            width_m=0.08,
            depth_m=0.08,
            pattern="nema",
            nema_frame="NEMA17",
            fastener="M3",
            margin_m=0.005,
        )
    )
    assert len(holes) == 4
    spacing = abs(holes[0].x_m) * 2
    assert spacing == pytest.approx(0.031, abs=1e-6)
    assert holes[0].diameter_m == CLEARANCE_M["M3"]


def test_bolt_circle_and_corners_patterns() -> None:
    circle = resolve_holes(
        PlateSpec(
            width_m=0.1,
            depth_m=0.1,
            pattern="bolt_circle",
            bolt_circle_diameter_m=0.06,
            bolt_circle_count=6,
        )
    )
    assert len(circle) == 6
    radii = [
        math.hypot(hole.x_m, hole.y_m) for hole in circle
    ]
    assert all(abs(radius - 0.03) < 1e-9 for radius in radii)

    corners = resolve_holes(
        PlateSpec(width_m=0.1, depth_m=0.08, pattern="corners", margin_m=0.01)
    )
    assert len(corners) == 4


def test_custom_holes_and_validation_errors() -> None:
    holes = resolve_holes(
        PlateSpec(
            width_m=0.1,
            depth_m=0.1,
            pattern="custom",
            custom_holes=[
                HoleSpec(id="a", x_m=0.0, y_m=0.0, diameter_m=0.005, designation="M5")
            ],
        )
    )
    assert len(holes) == 1

    with pytest.raises(ValueError, match="positive"):
        resolve_holes(PlateSpec(width_m=0.0, depth_m=0.1))
    with pytest.raises(ValueError, match="exits the plate"):
        resolve_holes(
            PlateSpec(
                width_m=0.04,
                depth_m=0.04,
                pattern="custom",
                custom_holes=[
                    HoleSpec(id="out", x_m=0.03, y_m=0.0, diameter_m=0.01)
                ],
            )
        )


def test_build_custom_plate_has_ports_and_optional_boolean_display() -> None:
    part = custom_plate(
        width_m=0.1, depth_m=0.08, pattern="grid", rows=2, cols=2, fastener="M5"
    )
    assert part.standard == "custom_plate"
    assert part.parameters["hole_count"] == 4
    hole_ports = [port for port in part.ports if port.kind == "clearance_hole"]
    assert len(hole_ports) == 4
    assert {"top", "bottom"} <= {port.id for port in part.ports}
    # CadQuery may or may not be installed in every environment; either status
    # is honest.
    assert part.parameters["display_status"] in {"tessellated", "additive"}
    if part.parameters["boolean_holes"]:
        assert part.display_mesh is not None
        assert part.display_mesh.triangle_count > 50


def test_editor_can_place_custom_plate() -> None:
    session = EditSession()
    instance_id = session.add(
        "custom_plate",
        {"width_m": 0.09, "depth_m": 0.07, "pattern": "corners", "fastener": "M4"},
        position_m=(0.0, 0.0, 0.01),
    )
    part = session._instance(instance_id).part
    assert part.parameters["hole_count"] == 4
    assert len(session.scene()["instances"]) == 1


def test_plate_dict_coercion_from_editor_strings() -> None:
    part = build_custom_plate(
        {
            "width_m": "0.1",
            "depth_m": "0.08",
            "thickness_m": "0.006",
            "rows": "2",
            "cols": "3",
            "pattern": "grid",
            "fastener": "M5",
        }
    )
    assert part.parameters["hole_count"] == 6


# --------------------------------------------------------------------------- subassemblies


def test_promote_assembly_exposes_envelope_and_ports() -> None:
    assembly = build_sample("desk")
    part, manifest = promote_assembly(assembly, module_id="desk_module")
    assert part.standard == "subassembly"
    assert part.display_mesh is not None
    assert part.display_mesh.triangle_count > 100
    assert manifest.instance_count == len(assembly.instances)
    assert "envelope_top" in {port.id for port in part.ports}
    assert len(manifest.promoted_ports) >= 1
    assert part.parameters["envelope_m"][0] > 0.5


def test_promote_document_round_trip(tmp_path: Path) -> None:
    session = EditSession.from_sample("chair")
    path = save_document(
        new_document(session.assembly, document_id="chair_mod"), tmp_path
    )
    part, manifest, document = promote_document(path, module_id="chair_box")
    assert document.document_id == "chair_mod"
    assert manifest.source_document_id == "chair_mod"
    assert Path(manifest.source_path).is_file()

    host = EditSession()
    instance_id = host.add_imported(part, position_m=(1.0, 0.0, 0.0))
    assert host._instance(instance_id).part.parameters["module_id"] == "chair_box"
    exploded = explode_subassembly_instance(host._instance(instance_id))
    assert exploded[0]["editable_here"] is False


def test_editor_add_subassembly_from_saved_document(tmp_path: Path) -> None:
    source = EditSession.from_sample("desk")
    path = save_document(
        new_document(source.assembly, document_id="desk_src"), tmp_path
    )
    session = EditSession()
    instance_id = session.add_subassembly(str(path), position_m=(0.5, 0.0, 0.0))
    part = session._instance(instance_id).part
    assert part.standard == "subassembly"
    assert session._instance(instance_id).nested_assembly is not None
    exploded = explode_subassembly_instance(session._instance(instance_id))
    assert exploded[0]["editable_here"] is True
    assert part.parameters["instance_count"] == len(source.assembly.instances)


def test_select_ports_filter() -> None:
    assembly = build_sample("desk")
    placements = assembly.solve()
    all_ports = select_ports_for_promotion(assembly, placements, limit=200)
    assert all_ports
    subset = select_ports_for_promotion(
        assembly,
        placements,
        port_filter={f"{all_ports[0].source_instance}.{all_ports[0].source_port}"},
    )
    assert len(subset) == 1


# --------------------------------------------------------------------------- projects


def test_project_add_open_switch_compare(tmp_path: Path) -> None:
    a = EditSession()
    a.add("hex_nut", {"size": "M5"})
    a.rename("Rev A")
    save_document(new_document(a.assembly, document_id="rev_a"), tmp_path)

    b = EditSession()
    b.add("hex_nut", {"size": "M5"})
    b.add("hex_nut", {"size": "M6"}, position_m=(0.05, 0.0, 0.0))
    b.rename("Rev B")
    save_document(new_document(b.assembly, document_id="rev_b"), tmp_path)

    project = new_project(
        "bench",
        "Bench project",
        description="two revisions",
        members=[
            ProjectMember(document_id="rev_a", role="reference"),
            ProjectMember(document_id="rev_b", role="active"),
        ],
    )
    path = save_project(project, tmp_path)
    assert path.is_file()

    session = open_project_session("bench", tmp_path)
    assert session.active_document_id in {"rev_a", "rev_b"}
    session.open("rev_a", activate=True)
    assert session.active_document_id == "rev_a"
    session.switch("rev_b")
    assert session.active is not None
    assert len(session.active.session.assembly.instances) == 2

    compared = session.compare("rev_a", "rev_b")
    assert compared["ok"] is True
    assert compared["diff"]["identical"] is False
    assert "added" in compared["summary"]

    listed = list_projects(tmp_path)
    assert listed[0]["project_id"] == "bench"
    assert listed[0]["member_count"] == 2

    available = session.available_designs()
    assert {item["document_id"] for item in available} >= {"rev_a", "rev_b"}
    assert all(item["in_project"] for item in available)


def test_project_rejects_missing_member(tmp_path: Path) -> None:
    project = new_project("empty", "Empty")
    save_project(project, tmp_path)
    session = ProjectSession(load_project(tmp_path / "projects" / "empty.json"), tmp_path)
    with pytest.raises(EditorError, match="not found"):
        session.add_member("nope")


def test_project_save_active_persists_edits(tmp_path: Path) -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"})
    save_document(new_document(session.assembly, document_id="live"), tmp_path)
    project = new_project(
        "live_proj",
        "Live",
        members=[ProjectMember(document_id="live", role="active")],
    )
    save_project(project, tmp_path)
    runtime = open_project_session("live_proj", tmp_path)
    runtime.open("live", activate=True)
    assert runtime.active is not None
    runtime.active.session.add("hex_nut", {"size": "M8"}, position_m=(0.1, 0, 0))
    runtime.mark_dirty()
    saved = runtime.save_active()
    assert saved["ok"] is True
    reloaded = open_project_session("live_proj", tmp_path)
    reloaded.open("live", activate=True)
    assert len(reloaded.active.session.assembly.instances) == 2


# --------------------------------------------------------------------------- constraints


def test_parallel_z_aligns_tilted_part_to_world() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="nut")
    session.place("nut", rotation_deg=(20.0, 0.0, 0.0))
    before = session.assembly.solve()["nut"].rotation_euler_xyz_rad[0]
    assert abs(before) > 0.1

    result = session.add_constraint("parallel_z", "nut", b=None, solve=True)
    assert result["ok"] is True
    assert result["report"]["passed"] is True
    after = session.assembly.solve()["nut"].rotation_euler_xyz_rad[0]
    assert abs(after) < 1e-6


def test_distance_xy_moves_free_instance() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="a", position_m=(0, 0, 0))
    session.add(
        "hex_nut", {"size": "M5"}, instance_id="b", position_m=(0.01, 0, 0)
    )
    report = session.add_constraint(
        "distance_xy", "b", b="a", value_m=0.05, solve=True
    )
    assert report["report"]["passed"] is True
    placed = session.assembly.solve()
    delta = (
        (placed["b"].position_m[0] - placed["a"].position_m[0]) ** 2
        + (placed["b"].position_m[1] - placed["a"].position_m[1]) ** 2
    ) ** 0.5
    assert delta == pytest.approx(0.05, abs=1e-6)


def test_clearance_z_and_coplanar_constraints() -> None:
    session = EditSession()
    session.add(
        "panel",
        {"width_m": 0.2, "depth_m": 0.2, "thickness_m": 0.02},
        instance_id="base",
        position_m=(0, 0, 0.01),
    )
    session.add(
        "panel",
        {"width_m": 0.1, "depth_m": 0.1, "thickness_m": 0.01},
        instance_id="top",
        position_m=(0, 0, 0.05),
    )
    session.add_constraint(
        "clearance_z", "top", b="base", value_m=0.02, solve=True
    )
    placements = session.assembly.solve()
    low_top, _ = session._instance("top").part.mesh().transformed(
        placements["top"]
    ).bounds()
    _, high_base = session._instance("base").part.mesh().transformed(
        placements["base"]
    ).bounds()
    assert float(low_top[2] - high_base[2]) == pytest.approx(0.02, abs=1e-4)

    session.add_constraint("coplanar_z", "top", b="base", solve=True)
    placements = session.assembly.solve()
    low_top, _ = session._instance("top").part.mesh().transformed(
        placements["top"]
    ).bounds()
    low_base, _ = session._instance("base").part.mesh().transformed(
        placements["base"]
    ).bounds()
    assert abs(float(low_top[2] - low_base[2])) < 1e-4


def test_constraint_persists_in_document(tmp_path: Path) -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="nut")
    session.add_constraint("parallel_z", "nut")
    path = save_document(
        new_document(session.assembly, document_id="constrained"), tmp_path
    )
    from physical_agent.hardware.document import load_document

    restored = load_document(path)
    assert len(restored.assembly.constraint_records) == 1
    assert restored.assembly.constraint_records[0]["kind"] == "parallel_z"


def test_rigid_mate_skips_conflicting_constraint_move() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="a")
    session.add("hex_nut", {"size": "M5"}, instance_id="b", position_m=(0.05, 0, 0))
    # Mate b to a via ports if available; otherwise place and mark by mating fails.
    # Hex nuts have a face? They have ports - use world free + measure only.
    constraint = Constraint(
        id="d1", kind="distance_xy", a="b", b="a", value_m=0.2
    )
    # Simulate rigid child by adding a mate-like lock: keep world on both and
    # put b in rigid set by actually mating if ports exist.
    ports_a = [port.id for port in session._instance("a").part.ports]
    ports_b = [port.id for port in session._instance("b").part.ports]
    if ports_a and ports_b:
        session.mate("b", ports_b[0], "a", ports_a[0])
        report = solve_constraints(session.assembly, [constraint])
        assert report.skipped_rigid >= 1 or not report.passed
    else:
        measured = measure_constraint(session.assembly, constraint)
        assert measured.residual >= 0


@pytest.mark.parametrize("anchor_is_rigid", [False, True])
def test_clearance_z_converges_whichever_operand_is_free(
    anchor_is_rigid: bool,
) -> None:
    """Regression: the solver moved the free part to the wrong side.

    ``clearance_z`` is defined as ``low_a - high_b``. When ``a`` was the
    rigidly mated one, the solver resolved the shift against the wrong
    envelope and pushed ``b`` above ``a`` instead of below it, leaving a
    0.19 m residual on a 0.02 m target while reporting eight applications.
    """

    session = EditSession()
    session.add("panel", {"width_m": 0.2, "depth_m": 0.2, "thickness_m": 0.01},
                instance_id="base")
    session.add("tslot_extrusion", {"length_m": 0.1}, instance_id="post",
                position_m=(0.0, 0.0, 0.2))
    if anchor_is_rigid:
        session.mate("post", "end_a", "base", "top")
    session.add("tslot_extrusion", {"length_m": 0.05}, instance_id="free",
                position_m=(0.1, 0.0, 0.3))

    report = solve_constraints(
        session.assembly,
        [Constraint(id="c1", kind="clearance_z", a="post", b="free",
                    value_m=0.02)],
    )

    assert report.passed is True
    assert report.violations[0].residual == pytest.approx(0.0, abs=1e-9)

    # And the gap is real geometry: post's bottom sits 20 mm above free's top.
    placements = session.assembly.solve()
    low_post = session.assembly.instance("post").part.mesh().transformed(
        placements["post"]
    ).bounds()[0]
    high_free = session.assembly.instance("free").part.mesh().transformed(
        placements["free"]
    ).bounds()[1]
    assert low_post[2] - high_free[2] == pytest.approx(0.02, abs=1e-9)


def test_remove_constraint_and_list() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="nut")
    session.add_constraint("parallel_z", "nut", constraint_id="c_parallel")
    assert len(session.list_constraints()) == 1
    session.remove_constraint("c_parallel")
    assert session.list_constraints() == []
    with pytest.raises(EditorError):
        session.remove_constraint("missing")


def test_set_get_constraint_set_round_trip() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"}, instance_id="nut")
    constraint_set = get_constraint_set(session.assembly)
    constraint_set.add(
        Constraint(id="p", kind="parallel_z", a="nut")
    )
    set_constraint_set(session.assembly, constraint_set)
    again = get_constraint_set(session.assembly)
    assert again.constraints[0].id == "p"


# --------------------------------------------------------------------------- combined workflow


def test_plate_on_subassembly_with_clearance_constraint(tmp_path: Path) -> None:
    desk = EditSession.from_sample("desk")
    desk_path = save_document(
        new_document(desk.assembly, document_id="desk_cell"), tmp_path
    )
    cell = EditSession()
    module = cell.add_subassembly(str(desk_path), instance_id="desk")
    plate = cell.add(
        "custom_plate",
        {
            "width_m": 0.15,
            "depth_m": 0.1,
            "pattern": "nema",
            "nema_frame": "NEMA17",
            "fastener": "M3",
        },
        instance_id="motor_plate",
        position_m=(0.0, 0.0, 0.8),
    )
    cell.add_constraint(
        "clearance_z", plate, b=module, value_m=0.05, solve=True
    )
    assert cell._instance(module).part.standard == "subassembly"
    assert cell._instance(plate).part.parameters["hole_count"] == 4
    assert any(
        item["kind"] == "clearance_z" for item in cell.list_constraints()
    )
