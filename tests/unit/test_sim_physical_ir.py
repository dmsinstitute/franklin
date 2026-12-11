from __future__ import annotations

import copy
import math

import pytest
from pydantic import ValidationError

from physical_agent.sim import (
    BlockMoveScene,
    MeasuredObservation,
    PhysicalSystemContract,
    PoseSpec,
    SIQuantity,
    TaskPlanAction,
    block_move_contract,
    physical_action_schema,
)


def test_contract_rejects_nonfinite_pose_values() -> None:
    with pytest.raises(ValidationError, match="finite"):
        PoseSpec(position_m=(math.nan, 0.0, 0.0))


def test_scenario_seed_is_strictly_integer() -> None:
    payload = block_move_contract(BlockMoveScene()).model_dump(mode="json")
    payload["scenario"]["seed"] = True

    with pytest.raises(ValidationError, match="integer"):
        PhysicalSystemContract.model_validate(payload)


def test_contract_rejects_extra_fields() -> None:
    payload = block_move_contract(BlockMoveScene()).model_dump(mode="json")
    payload["unexpected"] = True

    with pytest.raises(ValidationError, match="extra"):
        PhysicalSystemContract.model_validate(payload)


def test_contract_rejects_duplicate_and_unknown_references() -> None:
    duplicate = block_move_contract(BlockMoveScene()).model_dump(mode="json")
    duplicate["entities"].append(copy.deepcopy(duplicate["entities"][0]))
    with pytest.raises(ValidationError, match="duplicate entity"):
        PhysicalSystemContract.model_validate(duplicate)

    unknown = block_move_contract(BlockMoveScene()).model_dump(mode="json")
    unknown["actuators"][0]["joint_id"] = "missing_joint"
    with pytest.raises(ValidationError, match="unknown joint"):
        PhysicalSystemContract.model_validate(unknown)


def test_source_units_provenance_and_contract_digest_are_deterministic() -> None:
    first = block_move_contract(BlockMoveScene(), seed=12)
    second = block_move_contract(BlockMoveScene(), seed=12)

    assert first.content_sha256 == second.content_sha256
    assert first.source_units["length"] == "m"
    assert first.entities[2].mass is not None
    assert first.entities[2].mass.provenance is not None
    assert first.entities[2].mass.provenance.source == "simulator_contract"
    assert len(first.content_sha256) == 64


def test_typed_action_and_observation_digest_are_stable() -> None:
    action = TaskPlanAction(
        action_id="plan",
        operations=[
            {
                "kind": "move_tcp",
                "operation_id": "move",
                "x_m": 0.2,
                "y_m": 0.0,
                "z_m": 0.2,
            }
        ],
    )
    observation = MeasuredObservation(
        index=0,
        sim_time_s=0.0,
        quantities={"speed": SIQuantity(value_si=0.0, si_unit="m/s", dimension="velocity")},
        domain_payload={"measured": True},
    )

    assert action.kind == "task_plan"
    assert observation.state_sha256 == observation.state_sha256
    assert len(observation.state_sha256) == 64
    assert "oneOf" in physical_action_schema()
