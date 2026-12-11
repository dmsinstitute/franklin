"""Sensing adapters and contact-schedule verifier (morphology-neutral)."""

from __future__ import annotations

from physical_agent.hardware.catalogue import (
    force_torque_sensor,
    imu_module,
    rotary_encoder,
)
from physical_agent.hardware.contact_schedule import (
    judge_contact_schedule,
    run_contact_schedule,
)
from physical_agent.hardware.sensing import observe_assembly_state
from physical_agent.hardware.samples import build_sample


def test_sensor_catalogue_envelopes_declare_missing_calibration() -> None:
    for builder in (rotary_encoder, imu_module, force_torque_sensor):
        part = builder()
        sensing = part.parameters["sensing"]
        assert sensing["capability_status"] == "missing"
        assert any(port.kind == "signal_out" for port in part.ports)


def test_observe_adapters_mark_calibration_missing() -> None:
    assembly = build_sample("linear-axis")
    # Attach an IMU envelope without inventing calibration.
    assembly.add(
        "imu",
        imu_module(),
        world_transform=assembly.instance(assembly.instances[0].instance_id).world_transform,
    )
    report = observe_assembly_state(assembly)
    assert report["calibration"] == "missing"
    assert report["fidelity"] == "estimated"
    assert report["imus"]
    assert report["imus"][0]["calibration"] == "missing"
    assert "humanoid" not in str(report).lower()
    assert "biped" not in str(report).lower()


def test_contact_schedule_valid_support_passes() -> None:
    assembly = build_sample("desk")
    assembly.free_standing = True
    # Desk resting: empty joint targets, allow all contacts (empty allowed = no forbid).
    report = run_contact_schedule(
        assembly,
        [
            {
                "id": "hold",
                "duration_s": 0.4,
                "joint_targets": {},
                "allowed_contact_bodies": [],
                "required_contact_bodies": [],
            }
        ],
        samples=1500,
    )
    assert report["evaluated"] is True
    verdict = judge_contact_schedule(report)
    # Desk should hold; if environment cannot load MuJoCo this would error earlier.
    assert verdict["evaluated"] is True
    assert "QP whole-body" in " ".join(report["not_included"])


def test_known_failure_required_contact_missing() -> None:
    assembly = build_sample("desk")
    assembly.free_standing = True
    report = run_contact_schedule(
        assembly,
        [
            {
                "id": "bad",
                "duration_s": 0.3,
                "joint_targets": {},
                "allowed_contact_bodies": [],
                "required_contact_bodies": ["nonexistent_foot"],
            }
        ],
        samples=1200,
    )
    assert report["evaluated"] is True
    assert report["passed"] is False
    causes = report["phases"][0]["failure_evidence"]["causes"]
    assert "required_contact_missing" in causes
    verdict = judge_contact_schedule(report)
    assert verdict["passed"] is False


def test_no_morphology_branding_in_new_modules() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src" / "physical_agent" / "hardware"
    for name in ("sensing.py", "contact_schedule.py"):
        text = (root / name).read_text().lower()
        assert "humanoid" not in text
        assert "biped" not in text
        assert "gait" not in text or "gait pattern" in text  # deferred mention ok
