"""General contact, MPC, manufacturing-CAD, and HIL adapter contracts."""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware import build_sample
from physical_agent.hardware.contact_dynamics import run_contact_dynamics
from physical_agent.hardware.gait_mpc import run_gait_mpc
from physical_agent.hardware.hil import ReplayHILAdapter, run_hil_session
from physical_agent.hardware.manufacturing_cad import generate_manufacturing_cad_package


def test_contact_dynamics_records_solver_contacts_without_physical_validation() -> None:
    assembly = build_sample("robot-arm")
    result = run_contact_dynamics(assembly, {"duration_s": 0.01, "frame_rate_hz": 50})

    assert result["status"] == "simulated"
    assert result["solver"]["iterations"] > 0
    assert result["frame_count"] >= 1
    assert result["physical_validation"] is False


def test_centroidal_mpc_is_a_real_bounded_plan_and_accepts_general_phases() -> None:
    result = run_gait_mpc(
        [
            {
                "id": "support_a",
                "duration_s": 0.1,
                "support_polygon_m": [[-1, -1], [1, -1], [1, 1], [-1, 1]],
                "target_com_xy_m": [0.1, 0.0],
            }
        ],
        {"dt_s": 0.02, "horizon_steps": 5},
        validate_rollout=False,
    )

    assert result["status"] == "planned"
    assert len(result["steps"]) == 5
    assert result["max_acceleration_m_s2"] <= 8.0
    assert result["physical_validation"] is False


def test_hil_stop_on_limit_and_trace_hash() -> None:
    adapter = ReplayHILAdapter([{"t_s": 0.0, "values": {"axis": 0.0}}])
    result = run_hil_session(
        adapter,
        [{"t_s": 0.0, "values": {"axis": 2.0}}],
        {"command_limits": {"axis": [-1.0, 1.0]}},
    )

    assert result["status"] == "failed"
    assert result["emergency_stop_called"] is True
    assert result["limit_violations"]
    assert len(result["artifact_sha256"]) == 64
    assert result["physical_validation"] is False


def test_manufacturing_package_keeps_missing_process_and_inspection_blocking(tmp_path) -> None:
    assembly = build_sample("robot-arm")
    result = generate_manufacturing_cad_package(
        assembly,
        {"output_dir": str(tmp_path), "export_step": False},
    )

    assert result["status"] == "blocked"
    assert result["passed"] is False
    assert result["parts"]
    assert (tmp_path / "manufacturing_cad_manifest.json").is_file()
    assert all(item["status"] == "missing" for item in result["parts"])
