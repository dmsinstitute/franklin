"""General free-base unlock: physics hold, drive stack, assembly build package."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.articulated import simulate_free_base_hold
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.assembly_build import (
    assembly_bill_of_materials,
    write_assembly_build_package,
)
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.drive_stack import (
    add_rotary_drive_stack,
    bind_rotary_drive_stack,
)
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform


def _pitching_boom(pose: float, *, base_m: float = 0.16) -> Assembly:
    assembly = Assembly(id="boom", name="pitching boom", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=base_m,
            depth_m=base_m,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base_plate",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=0.15, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    assembly.add("turret", build("tslot_extrusion", length_m=0.05, profile="2020"))
    assembly.mate("turret", "end_a", "post", "end_b", joint="fixed")
    assembly.add("boom", build("tslot_extrusion", length_m=0.55, profile="2020"))
    assembly.mate(
        "boom",
        "slot_yn",
        "turret",
        "slot_yp",
        joint="revolute",
        limits=(-1.5, 1.5),
        pose=pose,
    )
    assembly.add(
        "tip",
        build(
            "panel",
            width_m=0.06,
            depth_m=0.06,
            thickness_m=0.10,
            material="carbon steel",
            part_id="tip_mass",
        ),
    )
    assembly.mate("tip", "bottom", "boom", "end_b")
    return assembly


def test_simulate_free_base_hold_passes_on_chair() -> None:
    result = simulate_free_base_hold(build_sample("chair"), duration_s=1.0, samples=2500)
    assert result["float_base"] is True
    assert result["ok"] is True
    assert result["motion_balance"]["held"] is True
    assert result["failure_evidence"]["passed"] is True
    assert result["failure_evidence"]["causes"] == []


def test_known_failure_pitched_boom_free_base_hold() -> None:
    result = simulate_free_base_hold(
        _pitching_boom(1.2), duration_s=1.2, samples=2500
    )
    assert result["ok"] is False
    causes = set(result["failure_evidence"]["causes"])
    assert causes & {"tilt_exceeded", "negative_support_margin", "no_ground_contact"}


def test_session_hold_and_judge_free_base(tmp_path: Path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("chair")
    hold = session.hold_configuration(duration_s=0.8, samples=2000)
    assert hold["ok"] is True
    judge = session.judge_free_base()
    assert judge["passed"] is True
    assert judge["evaluated"] is True


def test_session_judge_without_hold_is_unevaluated(tmp_path: Path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("chair")
    judge = session.judge_free_base()
    assert judge["passed"] is False
    assert judge["evaluated"] is False


def test_bolted_linear_axis_rejects_hold_configuration(tmp_path: Path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("linear-axis")
    with pytest.raises(Exception, match="free-standing"):
        session.hold_configuration()


def test_rotary_drive_stack_mounts_and_binds() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=True)
    assert build.mounted
    assert build.built
    assert build.capability_status == "estimated"
    binding = bind_rotary_drive_stack(build)
    assert binding.complete
    assert "forearm" in binding.bound


def test_known_failure_unmounted_drive_stack_refuses_binding() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=False)
    assert not build.built
    assert build.capability_status == "missing"
    binding = bind_rotary_drive_stack(build)
    assert not binding.complete
    assert binding.refused


def test_assembly_build_package_hashes(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    hold = simulate_free_base_hold(assembly, duration_s=0.8, samples=2000)
    bom = assembly_bill_of_materials(assembly, balance=hold["motion_balance"])
    assert bom["schema"] == "franklin.assembly.bom.v1"
    assert "artifact_sha256" in bom
    out = write_assembly_build_package(
        assembly,
        tmp_path / "pkg",
        balance=hold["motion_balance"],
    )
    assert Path(out["manifest"]["files"] and tmp_path / "pkg" / "manifest.json").is_file()
    assert out["manifest"]["artifact_sha256"]
    assert (tmp_path / "pkg" / "bill_of_materials.json").is_file()


def test_production_modules_forbid_humanoid_substring() -> None:
    root = Path("src/physical_agent/hardware")
    banned = ("humanoid", "biped", "anthropometr")
    offenders: list[str] = []
    for path in [
        root / "articulated.py",
        root / "motion_balance.py",
        root / "drive_stack.py",
        root / "assembly_build.py",
        root / "morphology.py",
    ]:
        text = path.read_text(encoding="utf-8").lower()
        for word in banned:
            if word in text:
                offenders.append(f"{path}:{word}")
    assert offenders == []


def test_session_export_assembly_build_package(tmp_path: Path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("chair")
    session.hold_configuration(duration_s=0.6, samples=1500)
    result = session.export_assembly_build_package(str(tmp_path / "shop"))
    assert result["ok"] is True
    assert result["bom"]["schema"] == "franklin.assembly.bom.v1"
