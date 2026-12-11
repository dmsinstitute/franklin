"""Physical Language runtime gap closures."""

from __future__ import annotations

import pytest

from physical_agent.hardware.physical_language import (
    PhysicalProperty,
    PhysicalRelation,
    PhysicalState,
    example_grasp_state,
)
from physical_agent.hardware.physical_language_runtime import (
    PhysicalEvidenceRecord,
    close_curriculum_with_evidence,
    decode_physical_tokens,
    encode_physical_state,
    inverse_plan,
    predict_transition_with_plant,
    reconcile_sim_to_real,
    train_physical_codebook,
)


def test_encode_decode_round_trip() -> None:
    state = example_grasp_state()
    book = train_physical_codebook([state, state], codebook_id="t1", seed=2)
    encoded = encode_physical_state(state, codebook=book)
    assert encoded["physical_validation"] is False
    assert len(encoded["embedding"]) == book.token_dim
    decoded = decode_physical_tokens(
        encoded["embedding"], codebook=book, template_state=state
    )
    assert decoded["ok"] is True
    assert decoded["reconstruction_error"] is not None
    assert decoded["physical_validation"] is False


def test_inverse_plan_finds_grasp() -> None:
    state = example_grasp_state()
    # Start without grasp effects applied — actions are available as macros.
    plan = inverse_plan(state, goal_id="hold_cup", max_depth=4, max_nodes=100)
    assert plan["found"] is True
    assert plan["depth"] >= 1
    assert plan["physical_validation"] is False
    kinds = [step["kind"] for step in plan["plan"]]
    assert "contact" in kinds
    assert "constrain_relative" in kinds


def test_analytic_finger_plant_transition() -> None:
    state = example_grasp_state()
    action = {
        "id": "press",
        "kind": "contact",
        "actors": ["hand"],
        "patients": ["table"],
        "effects": [],
        "status": "estimated",
    }
    report = predict_transition_with_plant(
        state, action, backend="analytic_finger", seed=0, steps=20
    )
    assert report["backend"] == "analytic_finger"
    assert report["physical_validation"] is False
    assert report["fidelity"] == "estimated_analytic_plant"


@pytest.mark.parametrize("backend", ["mujoco_finger"])
def test_mujoco_finger_plant_transition(backend: str) -> None:
    pytest.importorskip("mujoco")
    state = example_grasp_state()
    action = {
        "id": "press",
        "kind": "actuate",
        "actors": ["hand"],
        "patients": ["table"],
        "effects": [],
        "status": "estimated",
    }
    report = predict_transition_with_plant(
        state, action, backend=backend, seed=0, steps=10  # type: ignore[arg-type]
    )
    assert report["backend"] == backend
    assert report["physical_validation"] is False


def test_sim_to_real_refuses_without_measured_evidence() -> None:
    pred = example_grasp_state()
    obs = pred.model_copy(deep=True)
    obs.state_id = "obs"
    obs.properties[0].value = 0.25
    report = reconcile_sim_to_real(pred, obs, evidence=[], stage="grasping")
    assert report.physically_closed is False
    assert report.physical_validation is False
    assert "no_measured_evidence" in report.causes


def test_sim_to_real_seals_with_measured_evidence() -> None:
    pred = example_grasp_state()
    obs = pred.model_copy(deep=True)
    obs.state_id = "obs"
    # Match predicted facts so residuals are empty; still require measured evidence.
    evidence = [
        PhysicalEvidenceRecord(
            id="mass_bench",
            targets=["cup_mass", "hand_force", "cup_on_table", "cup_clear"],
            status="measured",
            provenance="bench scale SN-1 2026-08-08",
            value=0.2,
            physical_test_id="PT-mass-001",
        )
    ]
    closed = close_curriculum_with_evidence(
        stage="grasping",
        predicted=pred,
        observed=obs,
        evidence=evidence,
        robot_id="hand",
    )
    assert closed["ok"] is True
    assert closed["physical_validation"] is True
    sealed = PhysicalState.model_validate(closed["report"]["sealed_state"])
    assert sealed.physical_validation is True
    assert sealed.fidelity == "measured"
    assert all(p.status == "measured" for p in sealed.properties)
