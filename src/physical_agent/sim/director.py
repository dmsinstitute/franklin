"""Deterministic orchestration above the shared MuJoCo runtime.

The director owns contract validation, adapter selection, action recording, and
replay. The two adapters in this module deliberately delegate plant creation,
stepping, observations, and judging to the existing task and authored-design
implementations. Their native payloads are retained in the generic episode
instead of being reduced to a fake universal observation schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .episode import SimulationAction, SimulationEpisode, SimulationObservation
from .physical_ir import (
    AssemblyMotionAction,
    AuthoredAssemblySource,
    BlockMoveSource,
    ContractValidation,
    FailureRecord,
    LiveAssemblySource,
    MeasuredEntity,
    MeasuredObservation,
    ObjectiveCheck,
    ObjectiveSpec,
    PhysicalAction,
    PhysicalSystemContract,
    PoseSpec,
    RecoveryOption,
    SetActuatorAction,
    TaskPlanAction,
    action_from_payload,
    canonical_sha256,
)


class SimulationDirectorError(ValueError):
    """A deterministic director rejection with typed recovery evidence."""

    def __init__(self, failure: FailureRecord) -> None:
        super().__init__(f"{failure.code}: {failure.detail}")
        self.failure = failure


class AdapterFailure(RuntimeError):
    """Internal adapter error converted to a typed director failure."""

    def __init__(self, failure: FailureRecord) -> None:
        super().__init__(failure.detail)
        self.failure = failure


def _recovery(
    option_id: str,
    description: str,
    *,
    action_kind: str | None = None,
    parameters: dict[str, Any] | None = None,
    preconditions: tuple[str, ...] = (),
) -> RecoveryOption:
    return RecoveryOption(
        id=option_id,
        description=description,
        action_kind=action_kind,
        parameters=parameters or {},
        preconditions=preconditions,
    )


def _failure(
    code: str,
    phase: str,
    detail: str,
    *,
    evidence: dict[str, Any] | None = None,
    recovery_options: list[RecoveryOption] | None = None,
    recoverable: bool = True,
) -> FailureRecord:
    return FailureRecord(
        code=code,
        phase=phase,  # type: ignore[arg-type]
        detail=detail,
        evidence=evidence or {},
        recovery_options=recovery_options or [],
        recoverable=recoverable,
    )


def _validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Make Pydantic error context safe to persist as JSON evidence."""

    import json

    return json.loads(json.dumps(exc.errors(), default=str))


def _quantity(value: float, unit: str, dimension: str) -> dict[str, Any]:
    return {
        "value_si": value,
        "si_unit": unit,
        "dimension": dimension,
        "provenance": {"source": "simulator_contract", "evidence": "declared"},
    }


def _pose_from_euler(
    position: tuple[float, float, float], euler: tuple[float, float, float]
) -> PoseSpec:
    """Convert the authored structure's XYZ Euler pose to a unit quaternion."""

    import math

    rx, ry, rz = (float(value) for value in euler)
    cx, sx = math.cos(rx / 2.0), math.sin(rx / 2.0)
    cy, sy = math.cos(ry / 2.0), math.sin(ry / 2.0)
    cz, sz = math.cos(rz / 2.0), math.sin(rz / 2.0)
    return PoseSpec(
        position_m=position,
        quaternion_wxyz=(
            cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
        ),
    )


def block_move_contract(
    scene: Any,
    *,
    seed: int = 7,
    objective: ObjectiveSpec | None = None,
    block_position_jitter_m: float = 0.0,
) -> PhysicalSystemContract:
    """Build the generic contract for a real :class:`MuJoCoEngine` scene."""

    from .scene import BlockMoveScene

    typed_scene = (
        scene if isinstance(scene, BlockMoveScene) else BlockMoveScene.model_validate(scene)
    )
    entities = [
        {"id": "table", "kind": "fixture"},
        {"id": "container", "kind": "fixture"},
        {
            "id": "block",
            "kind": "object",
            "mass": _quantity(typed_scene.block_mass_kg, "kg", "mass"),
        },
        {"id": "gantry", "kind": "link"},
        {"id": "tool", "kind": "tool", "parent_id": "gantry"},
        {"id": "gripper", "kind": "tool", "parent_id": "tool"},
    ]
    if typed_scene.barrier_enabled:
        entities.append({"id": "barrier", "kind": "fixture"})
    if typed_scene.obstacle_enabled:
        entities.append({"id": "obstacle", "kind": "fixture"})

    joints = [
        {
            "id": "slide_x",
            "parent_entity_id": "gantry",
            "child_entity_id": "tool",
            "kind": "prismatic",
            "axis": (1.0, 0.0, 0.0),
            "limits": {
                "low_si": typed_scene.slide_x_range_m.low,
                "high_si": typed_scene.slide_x_range_m.high,
                "si_unit": "m",
            },
            "position": _quantity(typed_scene.block_start_xy_m[0], "m", "length"),
        },
        {
            "id": "slide_y",
            "parent_entity_id": "gantry",
            "child_entity_id": "tool",
            "kind": "prismatic",
            "axis": (0.0, 1.0, 0.0),
            "limits": {
                "low_si": typed_scene.slide_y_range_m.low,
                "high_si": typed_scene.slide_y_range_m.high,
                "si_unit": "m",
            },
            "position": _quantity(typed_scene.block_start_xy_m[1], "m", "length"),
        },
        {
            "id": "slide_z",
            "parent_entity_id": "gantry",
            "child_entity_id": "tool",
            "kind": "prismatic",
            "axis": (0.0, 0.0, 1.0),
            "limits": {
                "low_si": typed_scene.slide_z_range_m.low,
                "high_si": typed_scene.slide_z_range_m.high,
                "si_unit": "m",
            },
            "position": _quantity(typed_scene.transit_tcp_z_m, "m", "length"),
        },
        {
            "id": "finger_left_slide",
            "parent_entity_id": "tool",
            "child_entity_id": "gripper",
            "kind": "prismatic",
            "axis": (0.0, 1.0, 0.0),
            "limits": {
                "low_si": 0.0,
                "high_si": typed_scene.finger_open_m / 2.0,
                "si_unit": "m",
            },
            "position": _quantity(typed_scene.finger_open_m / 2.0, "m", "length"),
        },
        {
            "id": "finger_right_slide",
            "parent_entity_id": "tool",
            "child_entity_id": "gripper",
            "kind": "prismatic",
            "axis": (0.0, -1.0, 0.0),
            "limits": {
                "low_si": 0.0,
                "high_si": typed_scene.finger_open_m / 2.0,
                "si_unit": "m",
            },
            "position": _quantity(typed_scene.finger_open_m / 2.0, "m", "length"),
        },
    ]
    actuators = [
        {
            "id": actuator_id,
            "joint_id": joint_id,
            "kind": "position",
            "command_unit": "m",
            "provenance": {
                "source": "physical_agent.sim.scene.to_mjcf",
                "evidence": "declared",
            },
        }
        for actuator_id, joint_id in (
            ("act_x", "slide_x"),
            ("act_y", "slide_y"),
            ("act_z", "slide_z"),
            ("act_finger_left", "finger_left_slide"),
            ("act_finger_right", "finger_right_slide"),
        )
    ]
    sensors = [
        {
            "id": "block_pose",
            "kind": "pose",
            "quantity": "pose",
            "unit": "m,1",
            "entity_id": "block",
        },
        {
            "id": "tool_pose",
            "kind": "pose",
            "quantity": "pose",
            "unit": "m,1",
            "entity_id": "tool",
        },
        {
            "id": "contact_state",
            "kind": "contact",
            "quantity": "contact",
            "unit": "1",
            "entity_id": "gripper",
        },
    ]
    resolved_objective = objective or ObjectiveSpec(
        id="move_block_into_container_v1",
        kind="block_move_container",
        description="Move the measured block into the measured container and release it.",
        checks=[
            {"id": name, "description": name.replace("_", " ")}
            for name in (
                "block_inside_container_x",
                "block_inside_container_y",
                "block_inside_container_z",
                "block_at_rest",
                "block_released",
            )
        ],
    )
    return PhysicalSystemContract(
        system_id=typed_scene.scene_id,
        name="MuJoCo block-move scene",
        adapter_id="mujoco_blockmove_v1",
        entities=entities,
        joints=joints,
        actuators=actuators,
        sensors=sensors,
        scenario={
            "seed": seed,
            "configuration": {"block_position_jitter_m": block_position_jitter_m},
            "source_units": {"length": "m", "angle": "rad", "mass": "kg", "time": "s"},
        },
        objective=resolved_objective,
        source={
            "kind": "block_move_scene",
            "scene": typed_scene.model_dump(mode="json"),
            "block_position_jitter_m": block_position_jitter_m,
        },
        source_units={"length": "m", "angle": "rad", "mass": "kg", "time": "s"},
        provenance={
            "source": "physical_agent.sim.scene.BlockMoveScene",
            "evidence": "declared",
        },
    )


def authored_assembly_contract(
    specification: Any,
    *,
    seed: int = 0,
    objective: ObjectiveSpec | None = None,
) -> PhysicalSystemContract:
    """Build a contract from the existing agent-authored articulated IR."""

    from ..hardware.articulated_structure import ArticulatedStructureSpec

    spec = (
        specification
        if isinstance(specification, ArticulatedStructureSpec)
        else ArticulatedStructureSpec.model_validate(specification)
    )
    tree_parent = {joint.child: joint.parent for joint in spec.joints if joint.role == "tree"}
    links = {link.id: link for link in spec.links}
    entities = []
    for link in spec.links:
        pose = (
            _pose_from_euler(
                spec.root_transform.position_m,
                spec.root_transform.rotation_euler_xyz_rad,
            )
            if link.id == spec.root_link
            else PoseSpec(position_m=(0.0, 0.0, 0.0))
        )
        entities.append(
            {
                "id": link.id,
                "kind": "link",
                "pose": pose,
                "parent_id": tree_parent.get(link.id),
                "provenance": {
                    "source": f"articulated_structure.link:{link.id}",
                    "evidence": "declared",
                    "source_units": spec.source_units,
                },
            }
        )

    joints = []
    actuators = []
    sensors = []
    for joint in spec.joints:
        parent_site = next(
            site for site in links[joint.parent].sites if site.id == joint.parent_site
        )
        unit = "1" if joint.kind == "fixed" else "rad" if joint.kind == "revolute" else "m"
        dimension = "dimensionless" if unit == "1" else "angle" if unit == "rad" else "length"
        joints.append(
            {
                "id": joint.id,
                "parent_entity_id": joint.parent,
                "child_entity_id": joint.child,
                "kind": joint.kind,
                "axis": parent_site.z_axis,
                "limits": {"low_si": joint.limits[0], "high_si": joint.limits[1], "si_unit": unit},
                "position": _quantity(joint.pose, unit, dimension),
                "provenance": {
                    "source": f"articulated_structure.joint:{joint.id}",
                    "evidence": "declared",
                    "source_units": spec.source_units,
                },
            }
        )
        sensors.append(
            {
                "id": f"sensor_{joint.id}",
                "kind": "joint_position",
                "quantity": "joint_position",
                "unit": unit,
                "joint_id": joint.id,
            }
        )
        if joint.kind != "fixed":
            actuators.append(
                {
                    "id": f"act_{joint.id}",
                    "joint_id": joint.id,
                    "kind": "position",
                    "command_unit": unit,
                    "provenance": {
                        "source": "physical_agent.hardware.articulated position actuator",
                        "evidence": "declared",
                    },
                }
            )
    for link in spec.links:
        sensors.append(
            {
                "id": f"pose_{link.id}",
                "kind": "pose",
                "quantity": "pose",
                "unit": "m,1",
                "entity_id": link.id,
            }
        )
    resolved_objective = objective or ObjectiveSpec(
        id="track_authored_joint_targets_v1",
        kind="authored_motion",
        description="Drive requested authored joints and observe the resulting trajectory.",
        checks=[
            {"id": "tracked", "description": "commanded joints were reached"},
            {"id": "settled", "description": "the plant settled at the end of the run"},
            {"id": "self_collisions", "description": "no self-collision was observed"},
        ],
        configuration={"require_settled": True, "reject_self_collisions": True},
    )
    return PhysicalSystemContract(
        system_id=spec.id,
        name=spec.name,
        adapter_id="mujoco_authored_assembly_v1",
        entities=entities,
        joints=joints,
        actuators=actuators,
        sensors=sensors,
        scenario={
            "seed": seed,
            "configuration": {},
            "source_units": spec.source_units,
        },
        objective=resolved_objective,
        source={
            "kind": "authored_articulated_structure",
            "specification": spec.model_dump(mode="json"),
        },
        source_units=spec.source_units,
        provenance={
            "source": "physical_agent.hardware.articulated_structure.ArticulatedStructureSpec",
            "evidence": "declared",
            "source_units": spec.source_units,
        },
    )


def live_assembly_contract(
    assembly: Any,
    *,
    system_id: str | None = None,
    name: str | None = None,
    seed: int = 0,
    scene_sha256: str = "",
    design_sha256: str = "",
    objective: ObjectiveSpec | None = None,
) -> PhysicalSystemContract:
    """Project the current editable assembly into the simulator IR.

    This is the bridge that makes the CAD editor a PhysIDE source rather than a
    separate front end. Instance IDs and tree-mate child IDs remain the public
    action identifiers; no intermediate product-specific topology is invented.
    """

    from ..hardware.assembly import Assembly

    typed = assembly if isinstance(assembly, Assembly) else Assembly.model_validate(assembly)
    if not typed.instances:
        raise ValueError("a live assembly contract requires at least one instance")
    placements = typed.solve()
    parent_by_child = {mate.child: mate.parent for mate in typed.tree_mates()}
    entities = []
    for instance in typed.instances:
        world = placements[instance.instance_id]
        entities.append(
            {
                "id": instance.instance_id,
                "kind": "link",
                "pose": _pose_from_euler(
                    world.position_m,
                    world.rotation_euler_xyz_rad,
                ),
                "parent_id": parent_by_child.get(instance.instance_id),
                "mass": (
                    _quantity(instance.part.mass_kg, "kg", "mass")
                    if instance.part.mass_kg is not None
                    else None
                ),
                "provenance": {
                    "source": f"live_assembly.instance:{instance.instance_id}",
                    "evidence": "declared",
                },
                "metadata": {
                    "part_id": instance.part.id,
                    "category": instance.part.category,
                    "standard": instance.part.standard,
                },
            }
        )

    axis_vectors = {
        "x": (1.0, 0.0, 0.0),
        "y": (0.0, 1.0, 0.0),
        "z": (0.0, 0.0, 1.0),
    }
    joints = []
    actuators = []
    sensors = []
    for mate in typed.tree_mates():
        unit = "1" if mate.joint == "fixed" else "rad" if mate.joint == "revolute" else "m"
        dimension = "dimensionless" if unit == "1" else "angle" if unit == "rad" else "length"
        joints.append(
            {
                "id": mate.child,
                "parent_entity_id": mate.parent,
                "child_entity_id": mate.child,
                "kind": mate.joint,
                "axis": axis_vectors[mate.joint_axis],
                "limits": {
                    "low_si": mate.limits[0],
                    "high_si": mate.limits[1],
                    "si_unit": unit,
                },
                "position": _quantity(mate.pose, unit, dimension),
                "provenance": {
                    "source": f"live_assembly.mate:{mate.child}",
                    "evidence": "declared",
                },
                "metadata": {
                    "parent_port": mate.parent_port,
                    "child_port": mate.child_port,
                    "role": mate.role,
                },
            }
        )
        sensors.append(
            {
                "id": f"pose_{mate.child}",
                "kind": "joint_position",
                "quantity": "joint_position",
                "unit": unit,
                "joint_id": mate.child,
            }
        )
        if mate.joint != "fixed":
            actuators.append(
                {
                    "id": f"act_{mate.child}",
                    "joint_id": mate.child,
                    "kind": "position",
                    "command_unit": unit,
                    "provenance": {
                        "source": f"live_assembly.mate:{mate.child}",
                        "evidence": "declared",
                    },
                }
            )
    for instance in typed.instances:
        sensors.append(
            {
                "id": f"pose_{instance.instance_id}",
                "kind": "pose",
                "quantity": "pose",
                "unit": "m,1",
                "entity_id": instance.instance_id,
            }
        )
    resolved_objective = objective or ObjectiveSpec(
        id="track_live_assembly_motion_v1",
        kind="authored_motion",
        description="Drive requested live-assembly joints and observe the resulting trajectory.",
        checks=[
            {"id": "tracked", "description": "commanded joints were reached"},
            {"id": "settled", "description": "the plant settled at the end of the run"},
            {"id": "self_collisions", "description": "no self-collision was observed"},
        ],
        configuration={"require_settled": True, "reject_self_collisions": True},
    )
    return PhysicalSystemContract(
        system_id=system_id or typed.id,
        name=name or typed.name,
        adapter_id="mujoco_live_assembly_v1",
        entities=entities,
        joints=joints,
        actuators=actuators,
        sensors=sensors,
        scenario={
            "seed": seed,
            "configuration": {"free_standing": typed.free_standing},
            "source_units": {"length": "m", "angle": "rad", "mass": "kg", "time": "s"},
        },
        objective=resolved_objective,
        source={
            "kind": "live_assembly",
            "assembly": typed.model_dump(mode="json"),
            "scene_sha256": scene_sha256,
            "design_sha256": design_sha256,
        },
        source_units={"length": "m", "angle": "rad", "mass": "kg", "time": "s"},
        provenance={
            "source": "physical_agent.hardware.design_session.DesignSession",
            "evidence": "declared",
        },
    )


def _pose_from_payload(payload: dict[str, Any]) -> PoseSpec | None:
    if "position_m" in payload and "quaternion_wxyz" in payload:
        return PoseSpec(
            position_m=tuple(payload["position_m"]),
            quaternion_wxyz=tuple(payload["quaternion_wxyz"]),
        )
    return None


def _measured_projection(observation: SimulationObservation) -> MeasuredObservation:
    """Project a native observation without deleting its original payload."""

    payload = observation.payload
    entities: list[MeasuredEntity] = []
    bodies = payload.get("bodies", {})
    if isinstance(bodies, dict):
        for entity_id, body in sorted(bodies.items()):
            if not isinstance(body, dict):
                continue
            pose_payload = body.get("pose", {})
            pose = _pose_from_payload(pose_payload) if isinstance(pose_payload, dict) else None
            entities.append(MeasuredEntity(entity_id=entity_id, pose=pose, state=dict(body)))
    poses = payload.get("poses", {})
    if isinstance(poses, dict):
        for entity_id, values in sorted(poses.items()):
            if not isinstance(values, list) or len(values) != 7:
                continue
            entities.append(
                MeasuredEntity(
                    entity_id=entity_id,
                    pose=PoseSpec(
                        position_m=tuple(values[:3]),
                        quaternion_wxyz=tuple(values[3:]),
                    ),
                )
            )
    return MeasuredObservation(
        index=observation.index,
        sim_time_s=observation.sim_time_s,
        entities=entities,
        domain_payload=payload,
    )


def _objective_checks(report: Any) -> list[ObjectiveCheck]:
    checks = getattr(report, "checks", [])
    return [
        ObjectiveCheck(
            check_id=item.name,
            passed=item.passed,
            measured=item.measured,
            expected=item.expected,
            detail=item.detail,
        )
        for item in checks
    ]


def _reindex_observations(
    observations: list[SimulationObservation],
) -> list[SimulationObservation]:
    """Give a multi-action episode one monotonic observation index stream."""

    return [item.model_copy(update={"index": index}) for index, item in enumerate(observations)]


@dataclass
class _AdapterExecution:
    domain: str
    trace: Any
    observations: list[SimulationObservation]
    objective_checks: list[ObjectiveCheck]
    passed: bool
    failure: FailureRecord | None
    recovery_options: list[RecoveryOption]
    native_payload: dict[str, Any]
    actions: list[SimulationAction]
    measured_observations: list[MeasuredObservation] = field(default_factory=list)


class _Plant(Protocol):
    def reset(self, seed: int) -> None: ...

    def apply(self, action: PhysicalAction) -> None: ...

    def finish(self) -> _AdapterExecution: ...


class _Adapter(Protocol):
    adapter_id: str

    def validate_contract(self, contract: PhysicalSystemContract) -> list[FailureRecord]: ...

    def compile(self, contract: PhysicalSystemContract) -> _Plant: ...


class _BlockMovePlant:
    def __init__(self, contract: PhysicalSystemContract, scene: Any) -> None:
        from ..task.executor import TaskExecutor
        from ..task.objective import BlockInContainerObjective
        from ..task.objective_place import BlockAtTargetObjective
        from .engine import MuJoCoEngine

        self.contract = contract
        self.scene = scene
        objective_configuration = dict(contract.objective.configuration)
        objective_configuration.setdefault("objective_id", contract.objective.id)
        if contract.objective.kind == "block_move_target":
            self.objective = BlockAtTargetObjective.model_validate(objective_configuration)
        else:
            self.objective = BlockInContainerObjective.model_validate(objective_configuration)
        self.engine = MuJoCoEngine(scene)
        self.executor_type = TaskExecutor
        self.traces: list[Any] = []
        self.actions: list[SimulationAction] = []
        self.seed = 0

    def reset(self, seed: int) -> None:
        self.seed = seed
        jitter = self.contract.source.block_position_jitter_m  # type: ignore[union-attr]
        self.engine.reset(seed=seed, block_position_jitter_m=jitter)

    def apply(self, action: PhysicalAction) -> None:
        if not isinstance(action, TaskPlanAction):
            raise AdapterFailure(
                _failure(
                    "unsupported_action_kind",
                    "action",
                    "block-move adapter accepts task_plan actions only",
                    evidence={"kind": getattr(action, "kind", None)},
                    recovery_options=[
                        _recovery(
                            "submit_task_plan",
                            "Submit one typed task_plan action containing existing task "
                            "operations.",
                            action_kind="task_plan",
                        )
                    ],
                )
            )
        from ..task.operations import build_operation

        try:
            operations = [
                build_operation(
                    {
                        "kind": item.kind,
                        "operation_id": item.operation_id,
                        **item.parameters,
                    }
                )
                for item in action.operations
            ]
        except (TypeError, ValueError, ValidationError) as exc:
            raise AdapterFailure(
                _failure(
                    "invalid_task_operation",
                    "action",
                    f"task operation validation failed: {exc}",
                    evidence={"action_id": action.action_id, "operations": action.operations},
                    recovery_options=[
                        _recovery(
                            "repair_task_operation",
                            "Correct the operation kind, operation_id, and operation parameters.",
                            action_kind="task_plan",
                        )
                    ],
                )
            ) from exc

        trace = self.executor_type(self.scene, self.objective).run(
            operations,
            seed=self.seed,
            engine=self.engine,
        )
        self.traces.append(trace)
        failed = next((item for item in trace.operations if item.status == "fail"), None)
        self.actions.append(
            SimulationAction(
                index=len(self.actions),
                kind=action.kind,
                arguments=action.model_dump(mode="json"),
                status="failed" if failed is not None else "completed",
                actuated=any(item.actuated for item in trace.operations),
                failure_code=None if failed is None else failed.failure_code,
            )
        )

    def finish(self) -> _AdapterExecution:
        from .episode import SimulationEpisode
        from .episode import SimulationObservation as EnvelopeObservation

        if not self.traces:
            observed = self.engine.observe().as_dict()
            observations = [
                EnvelopeObservation(
                    index=0,
                    sim_time_s=float(observed["sim_time_s"]),
                    state_sha256=canonical_sha256(observed),
                    payload=observed,
                )
            ]
        else:
            observations = []
            for trace in self.traces:
                observations.extend(SimulationEpisode.from_task_trace(trace).observations)
            observations = _reindex_observations(observations)
        final = self.engine.observe()
        report = self.objective.evaluate(self.scene, final)
        failed_record = next(
            (
                record
                for trace in reversed(self.traces)
                for record in reversed(trace.operations)
                if record.status == "fail"
            ),
            None,
        )
        failure: FailureRecord | None = None
        recovery_options: list[RecoveryOption] = []
        if failed_record is not None and failed_record.failure_code:
            evidence = (
                failed_record.failure_evidence
                if isinstance(failed_record.failure_evidence, dict)
                else {"failure_evidence": failed_record.failure_evidence}
            )
            recovery_options = [
                _recovery(
                    "replay_with_measured_state",
                    "Re-observe the measured state and submit a revised task plan.",
                    action_kind="task_plan",
                )
            ]
            failure = _failure(
                failed_record.failure_code,
                "action",
                failed_record.failure_detail or "task operation failed",
                evidence=evidence,
                recovery_options=recovery_options,
            )
        elif not report.passed:
            failure = _failure(
                "objective_not_satisfied",
                "objective",
                "the block-move objective was not satisfied by measured state",
                evidence=report.as_dict(),
                recovery_options=[
                    _recovery(
                        "revise_task_plan",
                        "Use the objective check evidence to revise the task plan.",
                        action_kind="task_plan",
                    )
                ],
            )
        native_payload = {
            "attempts": [
                trace.model_dump(mode="json", exclude={"simulation_episode"})
                for trace in self.traces
            ],
            "objective": report.as_dict(),
            "final_observation": final.as_dict(),
        }
        trace = self.traces[-1].simulation_trace if self.traces else self.engine.simulation_trace()
        if trace is None:
            raise AdapterFailure(
                _failure(
                    "runtime_trace_missing",
                    "objective",
                    "block-move plant did not produce a shared runtime trace",
                    recoverable=False,
                )
            )
        measured = [_measured_projection(item) for item in observations]
        return _AdapterExecution(
            domain="task",
            trace=trace,
            observations=observations,
            objective_checks=_objective_checks(report),
            passed=report.passed,
            failure=None if report.passed else failure,
            recovery_options=recovery_options,
            native_payload=native_payload,
            actions=self.actions,
            measured_observations=measured,
        )


class BlockMoveAdapter:
    """Compile and execute a contract against the existing block-move engine."""

    adapter_id = "mujoco_blockmove_v1"

    def validate_contract(self, contract: PhysicalSystemContract) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        if not isinstance(contract.source, BlockMoveSource):
            return [
                _failure(
                    "source_adapter_mismatch",
                    "contract",
                    "block-move adapter requires a block_move_scene source",
                    recoverable=False,
                )
            ]
        if contract.source.block_position_jitter_m < 0.0:
            failures.append(
                _failure(
                    "negative_reset_jitter",
                    "contract",
                    "block_position_jitter_m must be non-negative",
                    evidence={"value_m": contract.source.block_position_jitter_m},
                    recovery_options=[
                        _recovery(
                            "set_nonnegative_jitter",
                            "Set reset jitter to zero or a positive SI length.",
                        )
                    ],
                )
            )
        try:
            from .scene import BlockMoveScene

            BlockMoveScene.model_validate(contract.source.scene)
        except ValidationError as exc:
            failures.append(
                _failure(
                    "invalid_block_move_scene",
                    "contract",
                    "block-move scene source failed validation",
                    evidence={"errors": _validation_errors(exc)},
                    recovery_options=[
                        _recovery(
                            "repair_scene_source", "Repair the scene parameters and validate again."
                        )
                    ],
                )
            )
        if contract.objective.kind not in {"block_move_container", "block_move_target"}:
            failures.append(
                _failure(
                    "unsupported_block_move_objective",
                    "contract",
                    f"unsupported block-move objective kind {contract.objective.kind!r}",
                    evidence={"objective_kind": contract.objective.kind},
                    recoverable=False,
                )
            )
        required_entities = {"table", "container", "block", "gantry", "tool", "gripper"}
        missing_entities = sorted(required_entities - {item.id for item in contract.entities})
        if missing_entities:
            failures.append(
                _failure(
                    "block_move_contract_incomplete",
                    "contract",
                    "block-move contract is missing entities required by the native scene",
                    evidence={"missing_entity_ids": missing_entities},
                    recovery_options=[
                        _recovery(
                            "regenerate_block_move_contract",
                            "Build the contract with block_move_contract from the scene source.",
                        )
                    ],
                )
            )
        required_actuators = {
            "act_x",
            "act_y",
            "act_z",
            "act_finger_left",
            "act_finger_right",
        }
        missing_actuators = sorted(required_actuators - {item.id for item in contract.actuators})
        if missing_actuators:
            failures.append(
                _failure(
                    "block_move_actuation_incomplete",
                    "contract",
                    "block-move contract is missing an actuator exposed by the native scene",
                    evidence={"missing_actuator_ids": missing_actuators},
                    recovery_options=[
                        _recovery(
                            "declare_block_move_actuators",
                            "Declare the five native position actuators in the contract.",
                        )
                    ],
                )
            )
        return failures

    def compile(self, contract: PhysicalSystemContract) -> _Plant:
        if not isinstance(contract.source, BlockMoveSource):
            raise AdapterFailure(
                _failure(
                    "source_adapter_mismatch",
                    "compile",
                    "block-move adapter cannot compile this source",
                    recoverable=False,
                )
            )
        from .scene import BlockMoveScene

        return _BlockMovePlant(
            contract,
            BlockMoveScene.model_validate(contract.source.scene),
        )


class _AuthoredAssemblyPlant:
    def __init__(self, contract: PhysicalSystemContract, spec: Any, assembly: Any) -> None:
        self.contract = contract
        self.spec = spec
        self.assembly = assembly
        self.seed = 0
        self.results: list[Any] = []
        self.actions: list[SimulationAction] = []
        self.joint_to_child = {joint.id: joint.child for joint in spec.joints}
        self.movable = {joint.id for joint in spec.joints if joint.kind != "fixed"}

    def reset(self, seed: int) -> None:
        self.seed = seed

    def apply(self, action: PhysicalAction) -> None:
        if not isinstance(action, AssemblyMotionAction):
            raise AdapterFailure(
                _failure(
                    "unsupported_action_kind",
                    "action",
                    "authored-assembly adapter accepts assembly_motion actions only",
                    evidence={"kind": getattr(action, "kind", None)},
                    recovery_options=[
                        _recovery(
                            "submit_assembly_motion",
                            "Submit a typed assembly_motion action with authored joint IDs.",
                            action_kind="assembly_motion",
                        )
                    ],
                )
            )
        unknown = sorted(set(action.targets) - self.movable)
        if unknown:
            raise AdapterFailure(
                _failure(
                    "unknown_motion_joint",
                    "action",
                    "assembly_motion contains an unknown or fixed joint ID",
                    evidence={
                        "unknown_joint_ids": unknown,
                        "known_joint_ids": sorted(self.movable),
                    },
                    recovery_options=[
                        _recovery(
                            "choose_movable_joint",
                            "Choose a joint ID present in the authored contract.",
                        )
                    ],
                )
            )
        targets = {
            self.joint_to_child[joint_id]: value for joint_id, value in action.targets.items()
        }
        try:
            from ..hardware.articulated import simulate_motion

            result = simulate_motion(
                self.assembly,
                targets,
                duration_s=action.duration_s,
                frame_rate=action.frame_rate,
                tracking_tolerance=action.tracking_tolerance,
                profile=action.profile,
                samples=3_000,
                seed=self.seed,
            )
        except Exception as exc:  # noqa: BLE001 - convert kernel/runtime faults to typed evidence
            raise AdapterFailure(
                _failure(
                    "authored_motion_execution_failed",
                    "action",
                    f"articulated compiler/runtime rejected the motion: {exc}",
                    evidence={"action": action.model_dump(mode="json")},
                    recovery_options=[
                        _recovery(
                            "reduce_motion_target",
                            "Choose a target within the authored joint limits and retry.",
                            action_kind="assembly_motion",
                        )
                    ],
                )
            ) from exc
        self.results.append(result)
        for _joint_id, child in self.joint_to_child.items():
            if child not in result.reached:
                continue
            mate = next((item for item in self.assembly.mates if item.child == child), None)
            if mate is not None:
                mate.pose = result.reached[child]
        failure_code = None
        if not result.tracked:
            failure_code = "joint_tracking_failed"
        elif result.self_collisions:
            failure_code = "self_collision_observed"
        elif not result.settled:
            failure_code = "motion_not_settled"
        self.actions.append(
            SimulationAction(
                index=len(self.actions),
                kind=action.kind,
                arguments=action.model_dump(mode="json"),
                status="failed" if failure_code else "completed",
                actuated=True,
                failure_code=failure_code,
            )
        )

    def finish(self) -> _AdapterExecution:
        from .episode import SimulationEpisode

        if not self.results:
            raise AdapterFailure(
                _failure(
                    "no_motion_action",
                    "action",
                    "authored-assembly episode requires at least one motion action",
                    recovery_options=[
                        _recovery(
                            "submit_assembly_motion",
                            "Submit a non-empty assembly_motion action.",
                            action_kind="assembly_motion",
                        )
                    ],
                )
            )
        latest = self.results[-1]
        episodes = [SimulationEpisode.from_motion_simulation(item) for item in self.results]
        observations = [observation for item in episodes for observation in item.observations]
        observations = _reindex_observations(observations)
        config = self.contract.objective.configuration
        checks = [
            ObjectiveCheck(
                check_id="tracked",
                passed=latest.tracked,
                measured={"max_error": latest.max_error, "tracking_error": latest.tracking_error},
                expected={"max_error": self._tracking_tolerance()},
                detail="measured joint positions reached the commanded targets",
            ),
            ObjectiveCheck(
                check_id="settled",
                passed=latest.settled or not config.get("require_settled", True),
                measured={"settled": latest.settled},
                expected={"settled": True},
                detail="measured plant speed is below the authored settle threshold",
            ),
            ObjectiveCheck(
                check_id="self_collisions",
                passed=latest.self_collisions == 0
                or not config.get("reject_self_collisions", True),
                measured={"self_collisions": latest.self_collisions},
                expected={"self_collisions": 0},
                detail="the native articulated trajectory reported no collision contacts",
            ),
        ]
        passed = all(item.passed for item in checks)
        failure: FailureRecord | None = None
        recovery_options: list[RecoveryOption] = []
        if not passed:
            failed = next(item for item in checks if not item.passed)
            code = {
                "tracked": "joint_tracking_failed",
                "settled": "motion_not_settled",
                "self_collisions": "self_collision_observed",
            }[failed.check_id]
            recovery_options = [
                _recovery(
                    "revise_authored_motion",
                    "Revise the authored target, duration, or profile using the "
                    "measured trajectory.",
                    action_kind="assembly_motion",
                )
            ]
            failure = _failure(
                code,
                "objective",
                failed.detail,
                evidence={
                    "check": failed.as_dict(),
                    "simulation": latest.as_dict(include_trajectory=False),
                },
                recovery_options=recovery_options,
            )
        trace = latest.simulation_trace
        if trace is None:
            raise AdapterFailure(
                _failure(
                    "runtime_trace_missing",
                    "objective",
                    "authored motion did not produce a shared runtime trace",
                    recoverable=False,
                )
            )
        native_payload = {
            "simulations": [item.as_dict(include_trajectory=False) for item in self.results],
            "objective": {
                "passed": passed,
                "checks": [item.as_dict() for item in checks],
            },
        }
        return _AdapterExecution(
            domain="authored_design",
            trace=trace,
            observations=observations,
            objective_checks=checks,
            passed=passed,
            failure=failure,
            recovery_options=recovery_options,
            native_payload=native_payload,
            actions=self.actions,
            measured_observations=[_measured_projection(item) for item in observations],
        )

    def _tracking_tolerance(self) -> float:
        return min(
            (
                float(action.arguments["tracking_tolerance"])
                for action in self.actions
                if "tracking_tolerance" in action.arguments
            ),
            default=1e-3,
        )


class AuthoredAssemblyAdapter:
    """Compile an authored structure through the existing articulated adapter."""

    adapter_id = "mujoco_authored_assembly_v1"

    def validate_contract(self, contract: PhysicalSystemContract) -> list[FailureRecord]:
        if not isinstance(contract.source, AuthoredAssemblySource):
            return [
                _failure(
                    "source_adapter_mismatch",
                    "contract",
                    "authored adapter requires an authored_articulated_structure source",
                    recoverable=False,
                )
            ]
        failures: list[FailureRecord] = []
        try:
            from ..hardware.articulated_structure import ArticulatedStructureSpec

            spec = ArticulatedStructureSpec.model_validate(contract.source.specification)
        except ValidationError as exc:
            return [
                _failure(
                    "invalid_articulated_source",
                    "contract",
                    "authored source failed articulated-structure validation",
                    evidence={"errors": _validation_errors(exc)},
                    recovery_options=[
                        _recovery(
                            "repair_articulated_source",
                            "Repair the authored structure and validate again.",
                        )
                    ],
                )
            ]
        source_joint_ids = {item.id for item in spec.joints}
        contract_joint_ids = {item.id for item in contract.joints}
        if source_joint_ids != contract_joint_ids:
            failures.append(
                _failure(
                    "contract_source_joint_mismatch",
                    "contract",
                    "contract joint IDs must match authored source joint IDs exactly",
                    evidence={
                        "missing_in_contract": sorted(source_joint_ids - contract_joint_ids),
                        "unknown_in_contract": sorted(contract_joint_ids - source_joint_ids),
                    },
                    recovery_options=[
                        _recovery(
                            "regenerate_contract_projection",
                            "Regenerate the IR projection from the authored source.",
                        )
                    ],
                )
            )
        source_link_ids = {item.id for item in spec.links}
        contract_entity_ids = {item.id for item in contract.entities}
        if source_link_ids != contract_entity_ids:
            failures.append(
                _failure(
                    "contract_source_entity_mismatch",
                    "contract",
                    "contract entity IDs must match authored source link IDs exactly",
                    evidence={
                        "missing_in_contract": sorted(source_link_ids - contract_entity_ids),
                        "unknown_in_contract": sorted(contract_entity_ids - source_link_ids),
                    },
                    recovery_options=[
                        _recovery(
                            "regenerate_contract_projection",
                            "Regenerate entity records from the authored source links.",
                        )
                    ],
                )
            )
        if contract.objective.kind != "authored_motion":
            failures.append(
                _failure(
                    "unsupported_authored_objective",
                    "contract",
                    f"unsupported authored objective kind {contract.objective.kind!r}",
                    evidence={"objective_kind": contract.objective.kind},
                    recoverable=False,
                )
            )
        movable = {item.id for item in spec.joints if item.kind != "fixed"}
        actuator_joints = {item.joint_id for item in contract.actuators}
        missing_actuators = sorted(movable - actuator_joints)
        if missing_actuators:
            failures.append(
                _failure(
                    "actuator_contract_incomplete",
                    "contract",
                    "every movable authored joint needs a declared simulation actuator",
                    evidence={"missing_joint_ids": missing_actuators},
                    recovery_options=[
                        _recovery(
                            "declare_joint_actuators",
                            "Declare one position actuator for every movable joint.",
                        )
                    ],
                )
            )
        return failures

    def compile(self, contract: PhysicalSystemContract) -> _Plant:
        if not isinstance(contract.source, AuthoredAssemblySource):
            raise AdapterFailure(
                _failure(
                    "source_adapter_mismatch",
                    "compile",
                    "authored adapter cannot compile this source",
                    recoverable=False,
                )
            )
        from ..hardware.articulated import compile_articulated
        from ..hardware.articulated_structure import (
            ArticulatedStructureSpec,
            compile_articulated_structure,
        )

        spec = ArticulatedStructureSpec.model_validate(contract.source.specification)
        try:
            assembly, _report = compile_articulated_structure(spec)
            # Compile the actual MJCF here so a director never reports a valid
            # contract before the selected plant can load in MuJoCo.
            compile_articulated(assembly, samples=3_000)
        except Exception as exc:  # noqa: BLE001 - expose compiler diagnostics as typed failure
            raise AdapterFailure(
                _failure(
                    "authored_compile_failed",
                    "compile",
                    f"articulated source did not compile to a plant: {exc}",
                    evidence={"system_id": contract.system_id},
                    recovery_options=[
                        _recovery(
                            "repair_articulated_structure",
                            "Repair the source topology, interfaces, or geometry.",
                        )
                    ],
                )
            ) from exc
        return _AuthoredAssemblyPlant(contract, spec, assembly)


class _LiveAssemblyPlant(_AuthoredAssemblyPlant):
    """Use the authored-motion plant with live assembly child IDs as joints."""

    def __init__(self, contract: PhysicalSystemContract, assembly: Any) -> None:
        self.contract = contract
        self.spec = None
        self.assembly = assembly
        self.seed = 0
        self.results: list[Any] = []
        self.joint_to_child = {
            mate.child: mate.child for mate in assembly.tree_mates()
        }
        self.movable = {
            mate.child for mate in assembly.tree_mates() if mate.joint != "fixed"
        }


class LiveAssemblyAdapter:
    """Compile the current editable Assembly through articulated MuJoCo."""

    adapter_id = "mujoco_live_assembly_v1"

    def validate_contract(self, contract: PhysicalSystemContract) -> list[FailureRecord]:
        if not isinstance(contract.source, LiveAssemblySource):
            return [
                _failure(
                    "source_adapter_mismatch",
                    "contract",
                    "live-assembly adapter requires a live_assembly source",
                    recoverable=False,
                )
            ]
        try:
            from ..hardware.assembly import Assembly

            assembly = Assembly.model_validate(contract.source.assembly)
        except ValidationError as exc:
            return [
                _failure(
                    "invalid_live_assembly",
                    "contract",
                    "live assembly source failed validation",
                    evidence={"errors": _validation_errors(exc)},
                    recovery_options=[
                        _recovery(
                            "recompile_live_assembly",
                            "Regenerate the simulator contract from the live design session.",
                        )
                    ],
                )
            ]
        source_entities = {item.instance_id for item in assembly.instances}
        contract_entities = {item.id for item in contract.entities}
        source_joints = {mate.child for mate in assembly.tree_mates()}
        contract_joints = {item.id for item in contract.joints}
        failures: list[FailureRecord] = []
        if source_entities != contract_entities:
            failures.append(
                _failure(
                    "live_contract_entity_mismatch",
                    "contract",
                    "live contract entities must match the editable assembly instances",
                    evidence={
                        "missing_in_contract": sorted(source_entities - contract_entities),
                        "unknown_in_contract": sorted(contract_entities - source_entities),
                    },
                    recovery_options=[
                        _recovery(
                            "recompile_live_contract",
                            "Recompile the contract after the design session changes.",
                        )
                    ],
                )
            )
        if source_joints != contract_joints:
            failures.append(
                _failure(
                    "live_contract_joint_mismatch",
                    "contract",
                    "live contract joints must match editable tree-mate child IDs",
                    evidence={
                        "missing_in_contract": sorted(source_joints - contract_joints),
                        "unknown_in_contract": sorted(contract_joints - source_joints),
                    },
                    recovery_options=[
                        _recovery(
                            "recompile_live_contract",
                            "Recompile the contract after mating or un mating parts.",
                        )
                    ],
                )
            )
        movable = {
            mate.child for mate in assembly.tree_mates() if mate.joint != "fixed"
        }
        covered = {item.joint_id for item in contract.actuators}
        missing = sorted(movable - covered)
        if missing:
            failures.append(
                _failure(
                    "live_actuator_contract_incomplete",
                    "contract",
                    "every live movable mate needs a declared simulator actuator",
                    evidence={"missing_joint_ids": missing},
                    recovery_options=[
                        _recovery(
                            "recompile_live_contract",
                            "Recompile the contract so current movable mates are covered.",
                        )
                    ],
                )
            )
        return failures

    def compile(self, contract: PhysicalSystemContract) -> _Plant:
        if not isinstance(contract.source, LiveAssemblySource):
            raise AdapterFailure(
                _failure(
                    "source_adapter_mismatch",
                    "compile",
                    "live-assembly adapter cannot compile this source",
                    recoverable=False,
                )
            )
        from ..hardware.assembly import Assembly
        from ..hardware.articulated import compile_articulated

        assembly = Assembly.model_validate(contract.source.assembly)
        try:
            compile_articulated(assembly, samples=3_000)
        except Exception as exc:  # noqa: BLE001 - expose compiler diagnostics
            raise AdapterFailure(
                _failure(
                    "live_assembly_compile_failed",
                    "compile",
                    f"live assembly did not compile to an articulated plant: {exc}",
                    evidence={"system_id": contract.system_id},
                    recovery_options=[
                        _recovery(
                            "repair_live_assembly",
                            "Repair the editable assembly's anchors, mates, or geometry.",
                        )
                    ],
                )
            ) from exc
        return _LiveAssemblyPlant(contract, assembly)


class ReplayMismatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    recorded: Any = None
    replayed: Any = None


class ReplayReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.simulation_replay.v1"
    identical: bool
    recorded_episode_sha256: str
    replayed_episode_sha256: str | None = None
    mismatches: list[ReplayMismatch] = Field(default_factory=list)
    replayed_episode: SimulationEpisode | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class SimulationDirector:
    """Validate, compile, execute, judge, and replay typed simulation episodes."""

    def __init__(self, adapters: list[_Adapter] | None = None) -> None:
        configured = adapters or [
            BlockMoveAdapter(),
            AuthoredAssemblyAdapter(),
            LiveAssemblyAdapter(),
        ]
        self._adapters = {adapter.adapter_id: adapter for adapter in configured}

    @property
    def adapter_ids(self) -> tuple[str, ...]:
        """Registered adapter IDs in canonical order for capability discovery."""

        return tuple(sorted(self._adapters))

    def validate_contract(
        self, contract: PhysicalSystemContract | dict[str, Any]
    ) -> ContractValidation:
        try:
            typed = (
                contract
                if isinstance(contract, PhysicalSystemContract)
                else PhysicalSystemContract.model_validate(contract)
            )
        except ValidationError as exc:
            return ContractValidation(
                passed=False,
                failures=[
                    _failure(
                        "invalid_system_contract",
                        "contract",
                        "physical-system IR validation failed",
                        evidence={"errors": _validation_errors(exc)},
                        recovery_options=[
                            _recovery(
                                "repair_system_contract",
                                "Repair the reported IR fields and validate again.",
                            )
                        ],
                    )
                ],
            )
        adapter = self._adapters.get(typed.adapter_id)
        if adapter is None:
            return ContractValidation(
                passed=False,
                contract_sha256=typed.content_sha256,
                failures=[
                    _failure(
                        "unknown_plant_adapter",
                        "contract",
                        f"no deterministic plant adapter is registered for {typed.adapter_id!r}",
                        evidence={
                            "adapter_id": typed.adapter_id,
                            "known_adapters": sorted(self._adapters),
                        },
                        recovery_options=[
                            _recovery(
                                "select_supported_adapter",
                                "Select one of the registered deterministic adapters.",
                            )
                        ],
                        recoverable=False,
                    )
                ],
            )
        failures = adapter.validate_contract(typed)
        return ContractValidation(
            passed=not failures,
            contract_sha256=typed.content_sha256,
            failures=failures,
        )

    def run(
        self,
        contract: PhysicalSystemContract | dict[str, Any],
        actions: list[PhysicalAction | dict[str, Any]],
        *,
        seed: int | None = None,
    ) -> SimulationEpisode:
        typed_contract = self._typed_contract(contract)
        validation = self.validate_contract(typed_contract)
        if not validation.passed:
            raise SimulationDirectorError(validation.failures[0])
        if not actions:
            raise SimulationDirectorError(
                _failure(
                    "no_actions",
                    "action",
                    "a simulation episode requires at least one typed action",
                    recovery_options=[
                        _recovery(
                            "submit_typed_action", "Submit an adapter-supported typed action."
                        )
                    ],
                )
            )
        typed_actions: list[PhysicalAction] = []
        for index, action in enumerate(actions):
            try:
                typed_action = action_from_payload(action)
            except (TypeError, ValueError, ValidationError) as exc:
                raise SimulationDirectorError(
                    _failure(
                        "invalid_physical_action",
                        "action",
                        f"action {index} failed typed validation: {exc}",
                        evidence={"index": index, "action": action},
                        recovery_options=[
                            _recovery(
                                "repair_physical_action",
                                "Repair the action kind and fields, then replay.",
                            ),
                        ],
                    )
                ) from exc
            typed_actions.append(typed_action)
        action_ids = [item.action_id for item in typed_actions]
        if len(set(action_ids)) != len(action_ids):
            raise SimulationDirectorError(
                _failure(
                    "duplicate_action_id",
                    "action",
                    "an episode cannot contain duplicate typed action IDs",
                    evidence={"action_ids": action_ids},
                    recovery_options=[
                        _recovery("rename_action_ids", "Give each recorded action a unique ID.")
                    ],
                )
            )

        adapter = self._adapters[typed_contract.adapter_id]
        joints_by_id = {joint.id: joint for joint in typed_contract.joints}
        actuators_by_id = {actuator.id: actuator for actuator in typed_contract.actuators}
        for action in typed_actions:
            if isinstance(action, AssemblyMotionAction):
                unknown = sorted(set(action.targets) - set(joints_by_id))
                if unknown:
                    raise SimulationDirectorError(
                        _failure(
                            "unknown_action_joint",
                            "action",
                            "typed action references a joint absent from the system contract",
                            evidence={"unknown_joint_ids": unknown},
                            recovery_options=[
                                _recovery(
                                    "use_contract_joint_id",
                                    "Use a joint ID declared by the contract.",
                                )
                            ],
                        )
                    )
                out_of_range = {
                    joint_id: value
                    for joint_id, value in action.targets.items()
                    if not (
                        joints_by_id[joint_id].limits.low_si
                        <= value
                        <= joints_by_id[joint_id].limits.high_si
                    )
                }
                if out_of_range:
                    raise SimulationDirectorError(
                        _failure(
                            "action_target_out_of_range",
                            "action",
                            "typed action target is outside the declared joint limits",
                            evidence={"targets": out_of_range},
                            recovery_options=[
                                _recovery(
                                    "choose_in_range_target",
                                    "Choose targets inside the SI limits declared by the contract.",
                                )
                            ],
                        )
                    )
            if isinstance(action, SetActuatorAction) and action.actuator_id not in {
                item.id for item in typed_contract.actuators
            }:
                raise SimulationDirectorError(
                    _failure(
                        "unknown_action_actuator",
                        "action",
                        "typed action references an actuator absent from the system contract",
                        evidence={"actuator_id": action.actuator_id},
                        recovery_options=[
                            _recovery(
                                "use_contract_actuator_id",
                                "Use an actuator ID declared by the contract.",
                            )
                        ],
                    )
                )
            if isinstance(action, SetActuatorAction):
                actuator = actuators_by_id[action.actuator_id]
                if action.value.si_unit != actuator.command_unit:
                    raise SimulationDirectorError(
                        _failure(
                            "action_unit_mismatch",
                            "action",
                            "typed actuator value unit does not match the contract command unit",
                            evidence={
                                "actuator_id": action.actuator_id,
                                "value_unit": action.value.si_unit,
                                "command_unit": actuator.command_unit,
                            },
                            recovery_options=[
                                _recovery(
                                    "use_contract_command_unit",
                                    "Express the actuator command in the declared SI unit.",
                                )
                            ],
                        )
                    )
                if actuator.limits is not None and not (
                    actuator.limits.low_si <= action.value.value_si <= actuator.limits.high_si
                ):
                    raise SimulationDirectorError(
                        _failure(
                            "action_actuator_limit",
                            "action",
                            "typed actuator value is outside the declared actuator limits",
                            evidence={"actuator_id": action.actuator_id},
                            recovery_options=[
                                _recovery(
                                    "choose_in_range_actuator_value",
                                    "Choose an actuator value inside its declared SI limits.",
                                )
                            ],
                        )
                    )

        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise SimulationDirectorError(
                _failure(
                    "invalid_seed",
                    "contract",
                    "episode seed must be an integer",
                    evidence={"seed": seed},
                    recovery_options=[
                        _recovery("supply_integer_seed", "Supply a deterministic integer seed.")
                    ],
                )
            )
        resolved_seed = typed_contract.scenario.seed if seed is None else seed
        try:
            plant = adapter.compile(typed_contract)
            plant.reset(resolved_seed)
            for action in typed_actions:
                plant.apply(action)
            execution = plant.finish()
        except AdapterFailure as exc:
            raise SimulationDirectorError(exc.failure) from exc
        except Exception as exc:  # noqa: BLE001 - no untyped simulator error crosses the API
            raise SimulationDirectorError(
                _failure(
                    "plant_execution_failed",
                    "action",
                    f"selected plant adapter failed: {exc}",
                    evidence={"adapter_id": typed_contract.adapter_id},
                    recovery_options=[
                        _recovery(
                            "inspect_plant_failure", "Inspect the adapter evidence before retrying."
                        ),
                    ],
                )
            ) from exc

        episode_id = (
            "episode-"
            + canonical_sha256(
                {
                    "contract": typed_contract.content_sha256,
                    "actions": [item.model_dump(mode="json") for item in typed_actions],
                    "seed": resolved_seed,
                }
            )[:16]
        )
        return SimulationEpisode(
            episode_id=episode_id,
            domain=execution.domain,
            system_id=typed_contract.system_id,
            seed=resolved_seed,
            status="success" if execution.passed else "failure",
            objective_id=typed_contract.objective.id,
            failure_code=None if execution.failure is None else execution.failure.code,
            actions=execution.actions,
            observations=execution.observations,
            simulation_trace=execution.trace,
            system_contract_sha256=typed_contract.content_sha256,
            measured_observations=execution.measured_observations,
            objective_checks=execution.objective_checks,
            failure=execution.failure,
            recovery_options=execution.recovery_options,
            domain_payload=execution.native_payload,
        )

    def replay(
        self,
        recorded: SimulationEpisode | dict[str, Any],
        contract: PhysicalSystemContract | dict[str, Any],
    ) -> ReplayReport:
        """Replay serialized typed actions through a fresh deterministic plant."""

        episode = (
            recorded
            if isinstance(recorded, SimulationEpisode)
            else SimulationEpisode.model_validate(recorded)
        )
        typed_contract = self._typed_contract(contract)
        mismatches: list[ReplayMismatch] = []
        if episode.system_contract_sha256 != typed_contract.content_sha256:
            mismatches.append(
                ReplayMismatch(
                    field="system_contract_sha256",
                    recorded=episode.system_contract_sha256,
                    replayed=typed_contract.content_sha256,
                )
            )
        try:
            actions = [action_from_payload(item.arguments) for item in episode.actions]
            replayed = self.run(typed_contract, actions, seed=episode.seed)
        except (SimulationDirectorError, ValidationError, ValueError) as exc:
            mismatches.append(
                ReplayMismatch(field="replay_error", recorded=None, replayed=str(exc))
            )
            return ReplayReport(
                identical=False,
                recorded_episode_sha256=episode.artifact_sha256,
                mismatches=mismatches,
            )
        if episode.artifact_sha256 != replayed.artifact_sha256:
            mismatches.append(
                ReplayMismatch(
                    field="artifact_sha256",
                    recorded=episode.artifact_sha256,
                    replayed=replayed.artifact_sha256,
                )
            )
        if episode.simulation_trace is None or replayed.simulation_trace is None:
            mismatches.append(
                ReplayMismatch(
                    field="simulation_trace",
                    recorded=episode.simulation_trace is not None,
                    replayed=replayed.simulation_trace is not None,
                )
            )
        elif episode.simulation_trace.trace_sha256 != replayed.simulation_trace.trace_sha256:
            mismatches.append(
                ReplayMismatch(
                    field="simulation_trace.trace_sha256",
                    recorded=episode.simulation_trace.trace_sha256,
                    replayed=replayed.simulation_trace.trace_sha256,
                )
            )
        return ReplayReport(
            identical=not mismatches,
            recorded_episode_sha256=episode.artifact_sha256,
            replayed_episode_sha256=replayed.artifact_sha256,
            mismatches=mismatches,
            replayed_episode=replayed,
        )

    @staticmethod
    def _typed_contract(
        contract: PhysicalSystemContract | dict[str, Any],
    ) -> PhysicalSystemContract:
        try:
            return (
                contract
                if isinstance(contract, PhysicalSystemContract)
                else PhysicalSystemContract.model_validate(contract)
            )
        except ValidationError as exc:
            raise SimulationDirectorError(
                _failure(
                    "invalid_system_contract",
                    "contract",
                    "physical-system IR validation failed",
                    evidence={"errors": _validation_errors(exc)},
                    recovery_options=[
                        _recovery(
                            "repair_system_contract",
                            "Repair the reported IR fields and validate again.",
                        )
                    ],
                )
            ) from exc


def run_physical_episode(
    contract: PhysicalSystemContract | dict[str, Any],
    actions: list[PhysicalAction | dict[str, Any]],
    *,
    seed: int | None = None,
) -> SimulationEpisode:
    """Convenience API for the default deterministic director."""

    return SimulationDirector().run(contract, actions, seed=seed)


def replay_physical_episode(
    recorded: SimulationEpisode | dict[str, Any],
    contract: PhysicalSystemContract | dict[str, Any],
) -> ReplayReport:
    """Convenience API for replaying a serialized episode without an agent."""

    return SimulationDirector().replay(recorded, contract)


__all__ = [
    "AuthoredAssemblyAdapter",
    "BlockMoveAdapter",
    "LiveAssemblyAdapter",
    "ReplayMismatch",
    "ReplayReport",
    "SimulationDirector",
    "SimulationDirectorError",
    "authored_assembly_contract",
    "block_move_contract",
    "live_assembly_contract",
    "replay_physical_episode",
    "run_physical_episode",
]
