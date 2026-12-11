"""The inside-out robot: a tree that compiles, validates, and is backwards.

A mate anti-aligns the two port frames, so a site's ``z_axis`` must point out of
its own link. Nothing in the schema says so. The known failure here is a
structure whose child site normal points into its own material: it passes
topology validation, interface checks, and simulation, and every link is on the
wrong side of the joint it hangs from.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.articulated_structure import (
    compile_articulated_structure,
)
from physical_agent.hardware.mate_convention import (
    audit_mate_convention,
    world_frames,
)


def _two_link(child_z: tuple[float, float, float]) -> dict:
    return {
        "id": "demo",
        "name": "Demo",
        "root_link": "base",
        "free_standing": False,
        "root_transform": {
            "position_m": [0, 0, 0],
            "rotation_euler_xyz_rad": [0, 0, 0],
        },
        "links": [
            {
                "id": "base",
                "name": "Base",
                "material": "6061-T6 aluminium",
                "solids": [
                    {
                        "shape": "box", "size_m": [0.1, 0.1, 0.01],
                        "position_m": [0, 0, 0],
                        "rotation_euler_xyz_rad": [0, 0, 0],
                    }
                ],
                "sites": [
                    {
                        "id": "top", "position_m": [0, 0, 0.005],
                        "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                    }
                ],
            },
            {
                "id": "arm",
                "name": "Arm",
                "material": "6061-T6 aluminium",
                "solids": [
                    {
                        "shape": "box", "size_m": [0.02, 0.02, 0.3],
                        "position_m": [0, 0, 0.15],
                        "rotation_euler_xyz_rad": [0, 0, 0],
                    }
                ],
                "sites": [
                    {
                        "id": "root", "position_m": [0, 0, 0],
                        "x_axis": [1, 0, 0], "z_axis": list(child_z),
                    }
                ],
            },
        ],
        "joints": [
            {
                "id": "j1", "parent": "base", "parent_site": "top",
                "child": "arm", "child_site": "root",
                "kind": "revolute", "limits": [-1.5, 1.5], "pose": 0.0,
            }
        ],
    }


#: The child site's +Z points out of the arm's own base, away from its material.
CORRECT = (0.0, 0.0, -1.0)
#: The child site's +Z points up into the arm. Every checker says fine.
INVERTED = (0.0, 0.0, 1.0)


def test_the_inverted_tree_compiles_and_passes_every_other_check() -> None:
    """This is the failure. It must be reproduced before it can be caught."""

    assembly, report = compile_articulated_structure(_two_link(INVERTED))
    assert report["status"] == "pass"
    assert report["interfaces"]["passed"]
    assert not report["topology_errors"]


def test_the_convention_audit_catches_what_nothing_else_does() -> None:
    assembly, _ = compile_articulated_structure(_two_link(INVERTED))
    audit = audit_mate_convention(assembly)
    entry = audit["mates"][0]
    assert entry["suspected_inverted"] is True
    assert entry["behind_fraction"] == pytest.approx(1.0, abs=0.01)
    assert audit["warning_count"] == 1
    warning = audit["warnings"][0]
    assert warning["code"] == "child_geometry_behind_parent_site"
    # The remedy has to name the site, or it is not actionable.
    assert "arm.root" in warning["detail"]
    assert any("z_axis" in item for item in warning["recovery_options"])


def test_the_correct_tree_is_quiet() -> None:
    assembly, _ = compile_articulated_structure(_two_link(CORRECT))
    audit = audit_mate_convention(assembly)
    assert audit["warning_count"] == 0
    assert audit["mates"][0]["behind_fraction"] == pytest.approx(0.0, abs=0.01)


def test_the_compilers_own_frame_invariant_is_checked() -> None:
    """Mated site normals must come out antiparallel, whichever way round."""

    for child_z in (CORRECT, INVERTED):
        assembly, _ = compile_articulated_structure(_two_link(child_z))
        audit = audit_mate_convention(assembly)
        assert audit["ok"] is True
        assert not audit["invariant_failures"]
        assert audit["mates"][0]["site_normal_dot"] == pytest.approx(-1.0, abs=1e-6)


def test_world_frames_reports_where_every_site_actually_points() -> None:
    """The convention has to be readable off the first compile."""

    assembly, _ = compile_articulated_structure(_two_link(CORRECT))
    frames = world_frames(assembly)
    by_id = {item["link_id"]: item for item in frames["links"]}
    arm_site = by_id["arm"]["sites"][0]
    base_site = by_id["base"]["sites"][0]
    assert arm_site["axes"]["z"] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    assert base_site["axes"]["z"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert "out of its own link" in frames["convention"]


def test_the_verifier_raises_the_fault() -> None:
    from physical_agent.hardware.faults import verify

    assembly, _ = compile_articulated_structure(_two_link(INVERTED))
    report = verify(assembly, include_motion=False)
    codes = {fault.code for fault in report.faults}
    assert "geometry_behind_mate_face" in codes
    fault = next(
        item for item in report.faults if item.code == "geometry_behind_mate_face"
    )
    # A warning, not an error: overhung geometry is a real design.
    assert fault.severity == "warning"
    assert "mate_convention" in report.checks_run
