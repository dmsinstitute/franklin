"""Closed linkages (loop closure) and nested editable subassemblies."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build, linkage_bar
from physical_agent.hardware.document import new_document, save_document
from physical_agent.hardware.editor import EditSession, EditorError
from physical_agent.hardware.loop_closure import closure_residuals, solve_closures
from physical_agent.hardware.samples import (
    build_sample,
    four_bar,
    four_bar_inconsistent,
)
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.subassembly import (
    explode_subassembly_instance,
    flatten_assembly,
    promote_assembly,
    rebase_nested_to_local,
)


def test_closure_mate_allows_second_parent_without_tree_error() -> None:
    assembly = Assembly(id="loop", name="Loop")
    assembly.add(
        "ground", linkage_bar(0.1), world_transform=Transform()
    )
    assembly.add("crank", linkage_bar(0.04))
    assembly.add("other", linkage_bar(0.04), world_transform=Transform(position_m=(1.0, 0.0, 0.0)))
    assembly.mate(
        "crank", "pivot_a", "ground", "pivot_a",
        joint="revolute", limits=(-math.pi, math.pi),
    )
    assembly.mate(
        "crank", "pivot_b", "other", "pivot_a",
        joint="revolute", limits=(-math.pi, math.pi),
        role="closure",
    )
    placements = assembly.solve()
    assert "crank" in placements
    assert len(assembly.closure_mates()) == 1
    assert assembly.contact_is_allowed("crank", "other")


def test_two_tree_parents_still_rejected() -> None:
    assembly = Assembly(id="two", name="Two")
    assembly.add("a", build("tslot_extrusion", length_m=0.1), world_transform=Transform())
    assembly.add("b", build("tslot_extrusion", length_m=0.1), world_transform=Transform(position_m=(1.0, 0.0, 0.0)))
    assembly.add("cap", build("tslot_extrusion", length_m=0.1))
    assembly.mate("cap", "end_a", "a", "end_b")
    assembly.mate("cap", "end_b", "b", "end_a")
    with pytest.raises(ValueError, match="role='closure'"):
        assembly.solve()


def test_four_bar_closes_under_driven_crank() -> None:
    assembly = four_bar(crank_pose_rad=0.4)
    before = max(item.residual_m for item in closure_residuals(assembly))
    assert before > 1e-3
    report = solve_closures(
        assembly,
        driven={"crank": 0.4},
        free_joints=["coupler", "rocker"],
        iterations=60,
        tolerance_m=5e-5,
    )
    assert report.passed is True
    assert report.status == "closed"
    assert report.residual_m <= 5e-5
    assert report.fidelity == "estimated"


def test_four_bar_sample_builds_and_has_one_closure() -> None:
    assembly = build_sample("four-bar")
    assert len(assembly.tree_mates()) == 3
    assert len(assembly.closure_mates()) == 1
    assembly.solve()  # tree alone always solves


def test_inconsistent_four_bar_fails_honestly() -> None:
    assembly = four_bar_inconsistent()
    report = solve_closures(
        assembly,
        driven={"crank": 0.0},
        free_joints=["coupler", "rocker"],
        iterations=40,
        tolerance_m=1e-4,
    )
    assert report.passed is False
    assert report.status == "failed"
    assert report.residual_m > 1e-3


def test_nested_subassembly_is_editable_and_flattens(tmp_path: Path) -> None:
    inner = Assembly(id="inner", name="Inner")
    inner.add(
        "leg",
        build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(),
    )
    inner.add("cap", build("tslot_extrusion", length_m=0.05))
    inner.mate("cap", "end_a", "leg", "end_b")
    path = save_document(new_document(inner, document_id="inner_mod"), tmp_path)

    host = EditSession()
    name = host.add_subassembly(str(path), position_m=(0.5, 0.0, 0.0))
    instance = host._instance(name)
    assert instance.nested_assembly is not None
    info = explode_subassembly_instance(instance)[0]
    assert info["editable_here"] is True

    report = flatten_assembly(host.assembly)
    assert name in report.expanded_instances
    assert any(
        item.instance_id.startswith(f"{name}__")
        for item in report.assembly.instances
    )
    # Flat tree must solve.
    report.assembly.solve()

    entered = host.enter_subassembly(name)
    assert entered["nest_depth"] == 1
    assert len(host.assembly.instances) == 2
    host.assembly.name = "Inner revised"
    exited = host.exit_subassembly()
    assert exited["nest_depth"] == 0
    assert host._instance(name).nested_assembly is not None
    assert host._instance(name).nested_assembly.name == "Inner revised"


def test_enter_without_nested_rejects() -> None:
    session = EditSession()
    session.add("hex_nut", {"size": "M5"})
    with pytest.raises(EditorError, match="nested_assembly"):
        session.enter_subassembly(session.assembly.instances[0].instance_id)


def test_promote_then_attach_nested_manually() -> None:
    desk = build_sample("desk")
    part, _manifest = promote_assembly(desk, module_id="desk_mod")
    host = Assembly(id="cell", name="Cell")
    host.add(
        "mod",
        part,
        world_transform=Transform(),
    )
    host.instance("mod").nested_assembly = rebase_nested_to_local(desk)
    flat = flatten_assembly(host)
    assert "mod" in flat.expanded_instances
    assert len(flat.assembly.instances) == len(desk.instances)
