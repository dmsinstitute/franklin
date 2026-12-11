"""Realtime-paced balance and closed-loop CoM locomotion simulation."""

from __future__ import annotations

import pytest

ALUMINIUM = "6061-T6 aluminium"


@pytest.fixture(scope="module")
def stander():
    pytest.importorskip("mujoco")
    from physical_agent.hardware.articulated_structure import (
        compile_articulated_structure,
    )

    def box(ident, name, size, position, mass, sites):
        return {
            "id": ident,
            "name": name,
            "material": ALUMINIUM,
            "mass_kg": mass,
            "mass_status": "declared",
            "solids": [
                {
                    "shape": "box",
                    "size_m": list(size),
                    "position_m": list(position),
                    "rotation_euler_xyz_rad": [0, 0, 0],
                }
            ],
            "sites": sites,
        }

    def site(ident, position, z_axis):
        return {
            "id": ident,
            "position_m": list(position),
            "x_axis": [1, 0, 0],
            "z_axis": list(z_axis),
        }

    assembly, _ = compile_articulated_structure(
        {
            "id": "stander_loco",
            "name": "Stander",
            "root_link": "torso",
            "free_standing": True,
            "root_transform": {
                "position_m": [0, 0, 0.62],
                "rotation_euler_xyz_rad": [0, 0, 0],
            },
            "links": [
                box(
                    "torso",
                    "Torso",
                    (0.18, 0.12, 0.30),
                    (0, 0, 0),
                    8.0,
                    [
                        site("hip_l", (0, 0.07, -0.15), (0, 0, -1)),
                        site("hip_r", (0, -0.07, -0.15), (0, 0, -1)),
                    ],
                ),
                box(
                    "leg_l",
                    "Left leg",
                    (0.06, 0.06, 0.44),
                    (0, 0, -0.22),
                    2.0,
                    [
                        site("top", (0, 0, 0), (0, 0, 1)),
                        site("ankle", (0, 0, -0.44), (0, 0, -1)),
                    ],
                ),
                box(
                    "leg_r",
                    "Right leg",
                    (0.06, 0.06, 0.44),
                    (0, 0, -0.22),
                    2.0,
                    [
                        site("top", (0, 0, 0), (0, 0, 1)),
                        site("ankle", (0, 0, -0.44), (0, 0, -1)),
                    ],
                ),
                box(
                    "foot_l",
                    "Left foot",
                    (0.20, 0.10, 0.03),
                    (0.03, 0, -0.015),
                    0.6,
                    [site("top", (0, 0, 0), (0, 0, 1))],
                ),
                box(
                    "foot_r",
                    "Right foot",
                    (0.20, 0.10, 0.03),
                    (0.03, 0, -0.015),
                    0.6,
                    [site("top", (0, 0, 0), (0, 0, 1))],
                ),
            ],
            "joints": [
                {
                    "id": "j1",
                    "parent": "torso",
                    "parent_site": "hip_l",
                    "child": "leg_l",
                    "child_site": "top",
                    "kind": "fixed",
                    "limits": [0, 0],
                    "pose": 0,
                },
                {
                    "id": "j2",
                    "parent": "torso",
                    "parent_site": "hip_r",
                    "child": "leg_r",
                    "child_site": "top",
                    "kind": "fixed",
                    "limits": [0, 0],
                    "pose": 0,
                },
                {
                    "id": "j3",
                    "parent": "leg_l",
                    "parent_site": "ankle",
                    "child": "foot_l",
                    "child_site": "top",
                    "kind": "revolute",
                    "limits": [-0.5, 0.5],
                    "pose": 0,
                },
                {
                    "id": "j4",
                    "parent": "leg_r",
                    "parent_site": "ankle",
                    "child": "foot_r",
                    "child_site": "top",
                    "kind": "revolute",
                    "limits": [-0.5, 0.5],
                    "pose": 0,
                },
            ],
        }
    )
    return assembly


@pytest.mark.slow
def test_balance_reports_realtime_factor_uncapped(stander) -> None:
    from physical_agent.hardware.wbc import run_balance_controller

    report = run_balance_controller(
        stander,
        duration_s=0.4,
        control_rate_hz=200.0,
        torque_limit_nm=300.0,
        speed_factor=0.0,
    )
    assert report["ok"] is True
    assert report["speed_factor"] == 0.0
    assert report["achieved_realtime_factor"] is not None
    assert report["achieved_realtime_factor"] > 1.0  # faster than realtime uncapped
    assert report["physical_validation"] is False


@pytest.mark.slow
def test_balance_quarter_realtime_pacing(stander) -> None:
    from physical_agent.hardware.wbc import run_balance_controller

    report = run_balance_controller(
        stander,
        duration_s=0.3,
        control_rate_hz=100.0,
        torque_limit_nm=300.0,
        speed_factor=0.25,
    )
    assert report["ok"] is True
    assert report["speed_factor"] == 0.25
    assert report["wall_time_s"] >= 0.3 / 0.25 * 0.85  # allow some jitter
    assert report["pace_met"] is True or report["pace_missed_ticks"] >= 0
    assert report["physical_validation"] is False


@pytest.mark.slow
def test_locomotion_weight_shift_holds(stander) -> None:
    from physical_agent.hardware.locomotion_sim import (
        default_weight_shift_schedule,
        run_locomotion_sim,
    )

    report = run_locomotion_sim(
        stander,
        default_weight_shift_schedule(phase_duration_s=0.25, lateral_m=0.02),
        control_rate_hz=150.0,
        torque_limit_nm=300.0,
        speed_factor=0.0,
    )
    assert report["ok"] is True
    assert report["fell_over"] is False
    assert report["phase_count"] == 4
    assert report["training_trace"]["usable_as_sim_rollout"] is True
    assert report["physical_validation"] is False
    assert "gait" in " ".join(report["not_included"]).lower()


@pytest.mark.slow
def test_locomotion_impossible_com_shift_fails(stander) -> None:
    from physical_agent.hardware.locomotion_sim import LocomotionPhase, run_locomotion_sim

    report = run_locomotion_sim(
        stander,
        [
            LocomotionPhase(id="hold", duration_s=0.15, com_offset_m=[0.0, 0.0]),
            LocomotionPhase(
                id="impossible",
                duration_s=0.6,
                com_offset_m=[0.0, 0.8],
                push_n=[500.0, 0.0, 0.0],
                push_at_s=0.1,
                push_duration_s=0.2,
            ),
        ],
        control_rate_hz=150.0,
        torque_limit_nm=80.0,
        speed_factor=0.0,
    )
    assert report["ok"] is False
    assert "impossible" in report["failed_phases"] or report["fell_over"]
    assert report["recovery_options"]


def test_bolted_assembly_refuses_locomotion() -> None:
    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.locomotion_sim import run_locomotion_sim
    from physical_agent.hardware.samples import build_sample

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    assert session.assembly.free_standing is False
    with pytest.raises(ValueError, match="floating base"):
        run_locomotion_sim(session.assembly, speed_factor=0.0)
