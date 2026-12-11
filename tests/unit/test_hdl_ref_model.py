"""SystemVerilog control co-model + HDL tree lint."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hdl.export_vectors import export_vectors
from physical_agent.hdl.lint_sources import lint_tree
from physical_agent.hdl.ref_model import (
    DEFAULT_CONTAINER,
    FailCode,
    Observation,
    Operation,
    OpKind,
    TaskLoopRef,
    TaskState,
    judge_objective,
    m_to_um,
    validate_plan,
)

HDL_ROOT = Path(__file__).resolve().parents[2] / "hdl" / "franklin_ctrl"


def test_hdl_tree_lints_clean() -> None:
    errors = lint_tree(HDL_ROOT)
    assert errors == [], errors


def test_success_episode_passes_objective() -> None:
    model = TaskLoopRef()
    model.plan = [
        Operation(OpKind.GRASP_BLOCK),
        Operation(OpKind.PLACE_BLOCK, 250_000, 0, 40_000),
    ]
    result = model.run_until_done(
        observe=Observation(
            block_x_um=100_000, block_y_um=0, block_z_um=40_000, valid=True
        ),
        final_observe=Observation(
            block_x_um=250_000, block_y_um=0, block_z_um=40_000, valid=True
        ),
    )
    assert result["state"] == "DONE"
    assert result["passed"] is True
    assert result["fail_code"] == "NONE"
    assert result["ops_fired"] >= 2


def test_unreachable_plan_faults_before_execute() -> None:
    model = TaskLoopRef()
    model.step(start=True)
    model.observation = Observation(valid=True)
    model.step(observe_ack=True)
    model.plan = [Operation(OpKind.MOVE_TCP, 900_000, 0, 40_000)]
    model.step()
    assert model.state == TaskState.FAULT
    assert model.fail_code == FailCode.UNREACHABLE


def test_empty_plan_is_preflight_fail() -> None:
    ok, code = validate_plan([])
    assert ok is False and code == FailCode.PREFLIGHT

    model = TaskLoopRef()
    model.plan = []
    model.step(start=True)
    model.observation = Observation(valid=True)
    model.step(observe_ack=True)
    model.step()
    assert model.state == TaskState.FAULT
    assert model.fail_code == FailCode.PREFLIGHT


def test_objective_requires_inside_rest_released() -> None:
    inside = Observation(
        block_x_um=250_000, block_y_um=0, block_z_um=40_000, valid=True
    )
    report = judge_objective(inside, DEFAULT_CONTAINER)
    assert report["passed"] is True

    holding = Observation(
        block_x_um=250_000,
        block_y_um=0,
        block_z_um=40_000,
        valid=True,
        gripper_holding=True,
    )
    assert judge_objective(holding)["passed"] is False

    moving = Observation(
        block_x_um=250_000,
        block_y_um=0,
        block_z_um=40_000,
        valid=True,
        block_vx_ums=50_000,
    )
    assert judge_objective(moving)["passed"] is False


def test_holding_fails_judge() -> None:
    model = TaskLoopRef()
    model.plan = [Operation(OpKind.PLACE_BLOCK, 250_000, 0, 40_000)]
    result = model.run_until_done(
        observe=Observation(valid=True),
        final_observe=Observation(
            block_x_um=250_000,
            block_y_um=0,
            block_z_um=40_000,
            valid=True,
            gripper_holding=True,
        ),
    )
    assert result["state"] == "FAULT"
    assert result["fail_code"] == "OBJECTIVE"
    assert result["passed"] is False


def test_estop_is_sticky_without_authorization() -> None:
    model = TaskLoopRef()
    model.plan = [Operation(OpKind.GRASP_BLOCK)]
    model.step(start=True)
    model.observation = Observation(valid=True)
    model.step(observe_ack=True)
    model.step()  # VALIDATE → EXECUTE
    assert model.state == TaskState.EXECUTE
    model.pulse_estop()
    model.step()
    assert model.fail_code == FailCode.ESTOP
    assert model.safety.estop is True
    model.safety.authorized = False
    model.clear_estop()
    assert model.safety.estop is True
    model.safety.authorized = True
    model.clear_estop()
    assert model.safety.estop is False


def test_joint_command_clamps_and_freezes_on_estop() -> None:
    model = TaskLoopRef()
    assert model.command_joint(0, 800_000) is True
    assert model.joints[0].measured_um == 500_000  # clamped to hi
    model.pulse_estop()
    assert model.command_joint(0, 0) is False


def test_unauthorized_start_faults() -> None:
    model = TaskLoopRef()
    model.safety.authorized = False
    model.step(start=True)
    assert model.state == TaskState.FAULT
    assert model.fail_code == FailCode.UNAUTHORIZED


def test_sequencer_fires_one_op_per_handshake() -> None:
    model = TaskLoopRef()
    model.plan = [
        Operation(OpKind.MOVE_TCP, 0, 0, 40_000),
        Operation(OpKind.GRASP_BLOCK),
    ]
    model.step(start=True)
    model.observation = Observation(valid=True)
    model.step(observe_ack=True)
    model.step()  # → EXECUTE
    assert model.state == TaskState.EXECUTE
    # IDLE→FIRE on first exec cycle (no fire yet while entering).
    fired = 0
    for _ in range(16):
        if model.state in {TaskState.JUDGE, TaskState.DONE, TaskState.FAULT}:
            break
        before = model.ops_fired
        model.step()
        if model.ops_fired > before:
            fired += 1
    assert fired == 2
    assert model.ops_fired == 2


def test_actuation_fault_via_op_fault() -> None:
    model = TaskLoopRef(auto_complete_ops=False)
    model.plan = [Operation(OpKind.MOVE_TCP, 0, 0, 40_000)]
    model.step(start=True)
    model.observation = Observation(valid=True)
    model.step(observe_ack=True)
    model.step()  # VALIDATE → EXECUTE
    # Enter FIRE, then WAIT with fault.
    for _ in range(8):
        if model.seq.state.name == "WAIT":
            model.step(op_done=False, op_fault=True)
            break
        model.step(op_done=False)
    for _ in range(4):
        if model.state in {TaskState.FAULT, TaskState.DONE}:
            break
        model.step(op_done=False)
    assert model.state == TaskState.FAULT
    assert model.fail_code == FailCode.ACTUATION


def test_si_boundary_micrometres() -> None:
    assert m_to_um(0.25) == 250_000


def test_export_vectors_writes_json_and_mem(tmp_path: Path) -> None:
    result = export_vectors(tmp_path / "vectors")
    assert Path(result["json"]).is_file()
    assert Path(result["mem"]).is_file()
    payload = (tmp_path / "vectors" / "task_loop_vectors.json").read_text(
        encoding="utf-8"
    )
    assert "success" in payload
    assert '"physical_validation": false' in payload
    assert "DONE" in payload
