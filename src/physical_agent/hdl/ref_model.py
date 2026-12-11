"""Cycle-accurate co-model of franklin_ctrl RTL (FSM + sequencer + safety).

Mirrors registered FSM/sequencer handshakes: both blocks sample each other's
*registered* outputs, then update together — same as simultaneous always_ff.
Fidelity: estimated. Not silicon-validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class TaskState(IntEnum):
    IDLE = 0
    OBSERVE = 1
    VALIDATE = 2
    EXECUTE = 3
    JUDGE = 4
    DONE = 5
    FAULT = 6


class OpKind(IntEnum):
    NOP = 0
    MOVE_TCP = 1
    SET_GRIPPER = 2
    GRASP_BLOCK = 3
    PLACE_BLOCK = 4


class FailCode(IntEnum):
    NONE = 0
    PREFLIGHT = 1
    UNREACHABLE = 2
    PRECONDITION = 3
    ACTUATION = 4
    OBJECTIVE = 5
    ESTOP = 6
    TORQUE_LIMIT = 7
    COLLISION_STOP = 8
    UNAUTHORIZED = 9


@dataclass(frozen=True)
class AabbUm:
    x_min: int
    x_max: int
    y_min: int
    y_max: int
    z_min: int
    z_max: int

    def contains(self, x: int, y: int, z: int) -> bool:
        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
            and self.z_min <= z <= self.z_max
        )


DEFAULT_CONTAINER = AabbUm(150_000, 350_000, -100_000, 100_000, 5_000, 80_000)
DEFAULT_WORKSPACE = AabbUm(-500_000, 500_000, -500_000, 500_000, 0, 500_000)
DEFAULT_REST_LIM = 10_000


@dataclass
class Operation:
    kind: OpKind
    x_um: int = 0
    y_um: int = 0
    z_um: int = 0


@dataclass
class Observation:
    block_x_um: int = 0
    block_y_um: int = 0
    block_z_um: int = 0
    block_vx_ums: int = 0
    block_vy_ums: int = 0
    block_vz_ums: int = 0
    gripper_holding: bool = False
    valid: bool = False


@dataclass
class JointStatus:
    target_um: int = 0
    measured_um: int = 0
    limit_lo_um: int = -500_000
    limit_hi_um: int = 500_000
    tracked: bool = True
    settled: bool = True
    commanded: bool = False
    commit: bool = False


@dataclass
class SafetyState:
    estop: bool = False
    torque_limit_hit: bool = False
    collision_stop: bool = False
    authorized: bool = True

    @property
    def freeze(self) -> bool:
        return (
            self.estop
            or self.torque_limit_hit
            or self.collision_stop
            or not self.authorized
        )


def m_to_um(metres: float) -> int:
    return int(round(metres * 1_000_000.0))


def um_to_m(um: int) -> float:
    return um / 1_000_000.0


def validate_plan(
    plan: list[Operation],
    workspace: AabbUm = DEFAULT_WORKSPACE,
) -> tuple[bool, FailCode]:
    if not plan:
        return False, FailCode.PREFLIGHT
    for op in plan:
        if op.kind == OpKind.NOP:
            return False, FailCode.PREFLIGHT
        if op.kind in {OpKind.MOVE_TCP, OpKind.PLACE_BLOCK} and not workspace.contains(
            op.x_um, op.y_um, op.z_um
        ):
            return False, FailCode.UNREACHABLE
    return True, FailCode.NONE


def judge_objective(
    obs: Observation,
    container: AabbUm = DEFAULT_CONTAINER,
    rest_lim: int = DEFAULT_REST_LIM,
) -> dict[str, bool]:
    inside = obs.valid and container.contains(
        obs.block_x_um, obs.block_y_um, obs.block_z_um
    )
    rest = (
        obs.valid
        and max(abs(obs.block_vx_ums), abs(obs.block_vy_ums), abs(obs.block_vz_ums))
        <= rest_lim
    )
    released = obs.valid and not obs.gripper_holding
    return {
        "inside": inside,
        "rest": rest,
        "released": released,
        "passed": inside and rest and released,
    }


class SeqState(IntEnum):
    IDLE = 0
    FIRE = 1
    WAIT = 2
    DONE = 3


@dataclass
class Sequencer:
    """Registered sequencer; ``fire`` mirrors RTL combinational ``state_q==FIRE``."""

    state: SeqState = SeqState.IDLE
    index: int = 0
    done: bool = False
    fault: bool = False

    @property
    def fire(self) -> bool:
        return self.state == SeqState.FIRE

    def next_state(
        self,
        *,
        enable: bool,
        abort: bool,
        plan_len: int,
        op_done: bool,
        op_fault: bool,
    ) -> tuple[SeqState, int, bool, bool]:
        state, index, done, fault = self.state, self.index, self.done, self.fault
        if state == SeqState.IDLE:
            done, fault = False, False
            if enable and plan_len > 0:
                index = 0
                state = SeqState.FIRE
        elif state == SeqState.FIRE:
            if abort:
                state, fault = SeqState.DONE, True
            else:
                state = SeqState.WAIT
        elif state == SeqState.WAIT:
            if abort or op_fault:
                state, fault = SeqState.DONE, True
            elif op_done:
                if index + 1 >= plan_len:
                    state, done = SeqState.DONE, True
                else:
                    index += 1
                    state = SeqState.FIRE
        elif state == SeqState.DONE:
            if not enable:
                state = SeqState.IDLE
        return state, index, done, fault

    def apply(self, nxt: tuple[SeqState, int, bool, bool]) -> None:
        self.state, self.index, self.done, self.fault = nxt


@dataclass
class TaskLoopRef:
    """Cycle co-model matching RTL: FSM + operation_sequencer + safety."""

    state: TaskState = TaskState.IDLE
    fail_code: FailCode = FailCode.NONE
    passed: bool = False
    safety: SafetyState = field(default_factory=SafetyState)
    observation: Observation = field(default_factory=Observation)
    plan: list[Operation] = field(default_factory=list)
    plan_valid: bool = True
    workspace: AabbUm = DEFAULT_WORKSPACE
    container: AabbUm = DEFAULT_CONTAINER
    joints: list[JointStatus] = field(
        default_factory=lambda: [JointStatus() for _ in range(8)]
    )
    seq: Sequencer = field(default_factory=Sequencer)
    auto_complete_ops: bool = True
    op_done_pulse: bool = False
    op_fault_pulse: bool = False
    ops_fired: int = 0

    def pulse_estop(self) -> None:
        self.safety.estop = True

    def clear_estop(self, *, authorized: bool | None = None) -> None:
        auth = self.safety.authorized if authorized is None else authorized
        if auth:
            self.safety.estop = False

    def command_joint(
        self, joint_id: int, target_um: int, *, commit: bool = False
    ) -> bool:
        if self.safety.freeze:
            return False
        joint = self.joints[joint_id]
        clamped = min(max(target_um, joint.limit_lo_um), joint.limit_hi_um)
        joint.target_um = clamped
        joint.measured_um = clamped
        joint.commanded = True
        joint.tracked = True
        joint.settled = True
        joint.commit = commit
        return True

    def _fsm_next(
        self,
        *,
        start: bool,
        observe_ack: bool,
        plan_ok: bool,
        plan_fail: FailCode,
        obj_pass: bool,
        seq_done: bool,
        seq_fault: bool,
    ) -> tuple[TaskState, FailCode, bool]:
        state, fail, passed = self.state, self.fail_code, self.passed
        if state == TaskState.IDLE and start:
            if not self.safety.authorized:
                return TaskState.FAULT, FailCode.UNAUTHORIZED, passed
            if self.safety.estop:
                return TaskState.FAULT, FailCode.ESTOP, passed
            return TaskState.OBSERVE, FailCode.NONE, False

        if state == TaskState.OBSERVE:
            if self.safety.estop or self.safety.collision_stop:
                code = (
                    FailCode.ESTOP if self.safety.estop else FailCode.COLLISION_STOP
                )
                return TaskState.FAULT, code, passed
            if observe_ack and self.observation.valid:
                return TaskState.VALIDATE, fail, passed

        if state == TaskState.VALIDATE:
            if not self.plan_valid or len(self.plan) == 0:
                return TaskState.FAULT, FailCode.PREFLIGHT, passed
            if not plan_ok:
                return TaskState.FAULT, plan_fail, passed
            return TaskState.EXECUTE, fail, passed

        if state == TaskState.EXECUTE:
            if self.safety.estop:
                return TaskState.FAULT, FailCode.ESTOP, passed
            if self.safety.torque_limit_hit:
                return TaskState.FAULT, FailCode.TORQUE_LIMIT, passed
            if self.safety.collision_stop:
                return TaskState.FAULT, FailCode.COLLISION_STOP, passed
            if seq_fault:
                return TaskState.FAULT, FailCode.ACTUATION, passed
            if seq_done:
                return TaskState.JUDGE, fail, passed

        if state == TaskState.JUDGE:
            if obj_pass:
                return TaskState.DONE, FailCode.NONE, True
            return TaskState.FAULT, FailCode.OBJECTIVE, False

        return state, fail, passed

    def step(
        self,
        *,
        start: bool = False,
        observe_ack: bool = False,
        op_done: bool | None = None,
        op_fault: bool = False,
    ) -> dict[str, Any]:
        """One clock edge: sample → next-state → register (RTL NBA order)."""

        plan_ok, plan_fail = validate_plan(self.plan, self.workspace)
        if not self.plan_valid:
            plan_ok, plan_fail = False, FailCode.PREFLIGHT
        obj = judge_objective(self.observation, self.container)

        # Registered outputs sampled this cycle (op_fire is comb from seq.state).
        seq_done = self.seq.done
        seq_fault = self.seq.fault
        firing = self.seq.fire

        plant_done = self.op_done_pulse if op_done is None else op_done
        plant_fault = self.op_fault_pulse or op_fault

        exec_go = self.state == TaskState.EXECUTE
        abort = (
            self.safety.estop
            or self.safety.torque_limit_hit
            or self.safety.collision_stop
        )
        seq_nxt = self.seq.next_state(
            enable=exec_go,
            abort=abort,
            plan_len=len(self.plan),
            op_done=bool(plant_done),
            op_fault=bool(plant_fault),
        )
        fsm_nxt = self._fsm_next(
            start=start,
            observe_ack=observe_ack,
            plan_ok=plan_ok,
            plan_fail=plan_fail,
            obj_pass=obj["passed"],
            seq_done=seq_done,
            seq_fault=seq_fault,
        )

        # Plant registers done pulse from current fire (next cycle).
        if self.auto_complete_ops and op_done is None:
            self.op_done_pulse = firing and not self.safety.estop
        elif op_done is not None:
            self.op_done_pulse = False
        self.op_fault_pulse = False

        if firing and not abort:
            self.ops_fired += 1

        self.seq.apply(seq_nxt)
        self.state, self.fail_code, self.passed = fsm_nxt
        return self.as_dict()

    def run_until_done(
        self,
        *,
        max_cycles: int = 64,
        observe: Observation | None = None,
        final_observe: Observation | None = None,
    ) -> dict[str, Any]:
        """Start → observe → validate → execute → judge helper."""

        self.ops_fired = 0
        self.step(start=True)
        if observe is not None:
            self.observation = observe
        self.step(observe_ack=True)
        for _ in range(max_cycles):
            if self.state in {TaskState.DONE, TaskState.FAULT}:
                break
            # Present success pose before JUDGE samples (RTL uses comb pass).
            if self.state == TaskState.EXECUTE and self.seq.done and final_observe is not None:
                self.observation = final_observe
            if self.state == TaskState.JUDGE and final_observe is not None:
                self.observation = final_observe
            self.step()
        return self.as_dict()

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.name,
            "fail_code": self.fail_code.name,
            "passed": self.passed,
            "busy": self.state
            not in {TaskState.IDLE, TaskState.DONE, TaskState.FAULT},
            "done": self.state in {TaskState.DONE, TaskState.FAULT},
            "estop": self.safety.estop,
            "freeze": self.safety.freeze,
            "ops_fired": self.ops_fired,
            "op_index": self.seq.index,
            "op_fire": self.seq.fire,
            "seq_done": self.seq.done,
            "seq_state": self.seq.state.name,
            "fidelity": "estimated",
            "physical_validation": False,
        }


__all__ = [
    "AabbUm",
    "DEFAULT_CONTAINER",
    "DEFAULT_REST_LIM",
    "DEFAULT_WORKSPACE",
    "FailCode",
    "JointStatus",
    "Observation",
    "OpKind",
    "Operation",
    "SafetyState",
    "SeqState",
    "Sequencer",
    "TaskLoopRef",
    "TaskState",
    "judge_objective",
    "m_to_um",
    "um_to_m",
    "validate_plan",
]
