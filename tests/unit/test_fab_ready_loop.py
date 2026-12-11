"""Task-shaped fab_ready loop: judge → revise causes → re-judge."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fab_ready_loop import run_fab_ready_loop
from physical_agent.hardware.fabrication_readiness import evaluate_fabrication_readiness
from physical_agent.hardware.joint_packaging import package_all_movable_joints
from tests.fixtures.fab_scale import build_fab_scale_fixture


def test_run_fab_ready_loop_records_attempts_and_never_validates(
    tmp_path: Path,
) -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=2, segments_per_limb=1, with_drives=True, with_electrical=False
    )
    session = DesignSession(
        session_id="fab-ready-loop",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    package_all_movable_joints(session.editor, clear_interference=True)
    report = run_fab_ready_loop(
        session,
        max_revisions=2,
        output_dir=tmp_path,
        seed_close=True,
        write_fabrication=True,
    )
    assert report["schema"] == "franklin.fab_ready_loop.v1"
    assert report["physical_validation"] is False
    assert report["fidelity"] == "estimated"
    assert report["attempts"]
    assert report["status"] in {
        "success",
        "recovered",
        "shop_only",
        "blocked",
        "failed",
    }
    stamped = session.editor.assembly.parameter_records.get("fab_ready_loop") or {}
    assert stamped.get("physical_validation") is False
    assert (tmp_path / "fabrication" / "fabrication.json").is_file() or (
        tmp_path / "fabrication"
    ).exists()
    # Loop result matches a fresh judge on the final assembly.
    final = evaluate_fabrication_readiness(session.editor.assembly)
    assert bool(final.fab_ready) == bool(report["fab_ready"])
    assert final.physical_validation is False


def test_session_run_fab_ready_loop_tool(tmp_path: Path) -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=1, segments_per_limb=1, with_drives=True, with_electrical=False
    )
    session = DesignSession(
        session_id="fab-ready-session",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    package_all_movable_joints(session.editor, clear_interference=True)
    report = session.run_fab_ready_loop(
        max_revisions=1,
        output_dir=str(tmp_path),
        seed_close=True,
    )
    assert report["session_id"] == "fab-ready-session"
    assert report["physical_validation"] is False
    assert "attempts" in report


def test_run_fab_ready_loop_stops_when_causes_stable(tmp_path: Path) -> None:
    """Budget + no-progress: do not spin forever on unfixable causes."""

    assembly, _ = build_fab_scale_fixture(
        limb_count=1, segments_per_limb=1, with_drives=False, with_electrical=False
    )
    session = DesignSession(
        session_id="fab-ready-stable",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    report = run_fab_ready_loop(
        session,
        max_revisions=3,
        output_dir=tmp_path,
        seed_close=True,
        write_fabrication=False,
    )
    assert report["physical_validation"] is False
    assert len(report["attempts"]) <= 4
    if report["status"] in {"blocked", "shop_only", "failed"}:
        # Either budget exhausted or causes stopped changing.
        assert report["fab_ready"] is False or report["status"] == "shop_only"
