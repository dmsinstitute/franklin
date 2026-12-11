"""The gauntlet harness: escalating typed challenges with preserved constraints."""

from __future__ import annotations

import pytest

from physical_agent.hardware.engineering_harness import EngineeringCheckSpec
from physical_agent.hardware.gauntlet import (
    GAUNTLETS,
    GauntletContract,
    GauntletStage,
    quadcopter_survival_gauntlet,
    run_gauntlet_campaign,
)


def test_built_in_gauntlets_validate() -> None:
    assert "quadcopter_survival" in GAUNTLETS
    assert "linear_axis_survival" in GAUNTLETS
    for contract in GAUNTLETS.values():
        GauntletContract.model_validate(contract.as_dict())


def test_contract_refuses_physical_validation() -> None:
    payload = quadcopter_survival_gauntlet().as_dict()
    payload["physical_validation"] = True
    with pytest.raises(ValueError, match="physical_validation"):
        GauntletContract.model_validate(payload)


def test_stage_rejects_unknown_repair_kind() -> None:
    with pytest.raises(ValueError, match="unsupported repair kind"):
        GauntletStage(
            id="bad",
            name="Bad repair",
            checks=[EngineeringCheckSpec(id="diagnose", kind="diagnose")],
            repair={"kind": "teleport_instances"},
        )


def test_stage_ids_must_be_unique() -> None:
    payload = quadcopter_survival_gauntlet().as_dict()
    payload["stages"].append(dict(payload["stages"][0]))
    with pytest.raises(ValueError, match="unique"):
        GauntletContract.model_validate(payload)


def test_linear_axis_gauntlet_runs_against_the_sample(tmp_path) -> None:
    report = run_gauntlet_campaign(
        contract=GAUNTLETS["linear_axis_survival"],
        workspace=tmp_path,
        save_transcript=True,
        write_checkpoint=True,
    )
    assert report["schema"] == "franklin.gauntlet_report.v1"
    assert report["stage_count"] == len(GAUNTLETS["linear_axis_survival"].stages)
    assert len(report["artifact_sha256"]) == 64
    assert report["physical_validation"] is False
    assert len(report["stage_reports"]) == report["stage_count"]


def test_report_artifact_hash_is_stable_after_rewrite(tmp_path) -> None:
    from physical_agent.hardware.gauntlet import load_gauntlet_report

    report = run_gauntlet_campaign(
        contract=GAUNTLETS["linear_axis_survival"],
        workspace=tmp_path,
        save_transcript=True,
        write_checkpoint=True,
    )
    loaded = load_gauntlet_report(report["artifact_path"])
    assert loaded["artifact_sha256"] == report["artifact_sha256"]
    assert loaded["ok"] == report["ok"]


def test_gauntlet_artifacts_are_written_under_runs(tmp_path) -> None:
    report = run_gauntlet_campaign(
        contract=GAUNTLETS["linear_axis_survival"],
        workspace=tmp_path,
    )
    root = tmp_path / "runs" / "gauntlet_campaigns"
    assert root.is_dir()
    assert report["checkpoint_path"] is not None
    checkpoint = tmp_path / report["checkpoint_path"]
    assert checkpoint.is_file()
    artifact = tmp_path / report["artifact_path"]
    assert artifact.is_file()
