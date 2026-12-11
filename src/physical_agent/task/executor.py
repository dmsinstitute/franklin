"""Validate → actuate → observe → judge.

The executor is the only component that decides whether an operation passed. It
does so by measuring simulator state before and after, never by trusting the
operation, the plan, or an agent's narration.

A precondition failure rejects the operation *before* actuation, so an invalid
plan cannot disturb the world.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from physical_agent.sim.engine import MuJoCoEngine, SimulationError
from physical_agent.sim.scene import BlockMoveScene

from .objective import BlockInContainerObjective
from .objective_place import TaskObjective
from .operations import (
    ExecutionContext,
    Operation,
    OperationFailure,
    build_operation,
)
from .trace import ExecutionTrace, OperationRecord, canonical_sha256


class TaskExecutor:
    """Run a typed plan against a pinned simulator and judge the result."""

    def __init__(
        self,
        scene: BlockMoveScene,
        # Typed to the protocol, not the class. Gate 2 found this seam: the
        # operations generalised to a second task and the executor did not,
        # because it named one concrete objective and built one by default.
        objective: TaskObjective | None = None,
    ) -> None:
        self.scene = scene
        self.objective = objective or BlockInContainerObjective()
        #: Engine used by the most recent run, so a caller can resume on it.
        self.last_engine: MuJoCoEngine | None = None

    def run(
        self,
        plan: Sequence[Operation | dict[str, Any]],
        *,
        seed: int,
        block_position_jitter_m: float = 0.0,
        trace_id: str | None = None,
        interrupt_after: int | None = None,
        engine: MuJoCoEngine | None = None,
    ) -> ExecutionTrace:
        """Execute ``plan``.

        Passing ``engine`` resumes on a live simulator instead of resetting, so
        an interrupted run can continue from the world state it actually left
        behind rather than from a fresh scene.
        """

        operations = [
            item if isinstance(item, Operation) else build_operation(dict(item))
            for item in plan
        ]
        plan_payload = [item.model_dump(mode="json") for item in operations]

        resumed = engine is not None
        if engine is None:
            engine = MuJoCoEngine(self.scene)
            initial = engine.reset(
                seed=seed, block_position_jitter_m=block_position_jitter_m
            )
        else:
            initial = engine.observe()
        self.last_engine = engine
        engine.mark_initial_state()
        context = ExecutionContext(engine=engine, scene=self.scene)

        records: list[OperationRecord] = []
        failure_code: str | None = None

        # Preflight: reject a plan whose scene-static assumptions cannot hold,
        # before a single actuator is commanded.
        preflight = [
            (index, operation, check)
            for index, operation in enumerate(operations)
            for check in operation.static_preconditions(self.scene)
            if not check.passed
        ]
        if preflight:
            index, operation, _ = preflight[0]
            failure_code = "plan_rejected_preflight"
            records.append(
                OperationRecord(
                    index=index,
                    operation_id=operation.operation_id,
                    kind=operation.kind,
                    parameters=operation.model_dump(mode="json"),
                    status="fail",
                    failure_code=failure_code,
                    failure_detail=(
                        "plan rejected before actuation; unsatisfiable static "
                        "preconditions: "
                        + ", ".join(sorted({item[2].name for item in preflight}))
                    ),
                    failure_evidence=[item[2].as_dict() for item in preflight],
                    actuated=False,
                    precondition_results=[item[2] for item in preflight],
                    observation_before=initial,
                    observation_after=None,
                )
            )
            operations = []

        for index, operation in enumerate(operations):
            before = engine.observe()
            preconditions = operation.preconditions(context, before)
            unmet = [item for item in preconditions if not item.passed]
            if unmet:
                failure_code = "precondition_rejected"
                records.append(
                    OperationRecord(
                        index=index,
                        operation_id=operation.operation_id,
                        kind=operation.kind,
                        parameters=operation.model_dump(mode="json"),
                        status="fail",
                        failure_code=failure_code,
                        failure_detail=(
                            "unmet preconditions: "
                            + ", ".join(item.name for item in unmet)
                        ),
                        failure_evidence=[item.as_dict() for item in unmet],
                        actuated=False,
                        precondition_results=preconditions,
                        observation_before=before,
                        observation_after=None,
                    )
                )
                break

            try:
                operation.execute(context)
            except OperationFailure as failure:
                after = engine.observe()
                failure_code = failure.code
                records.append(
                    OperationRecord(
                        index=index,
                        operation_id=operation.operation_id,
                        kind=operation.kind,
                        parameters=operation.model_dump(mode="json"),
                        status="fail",
                        failure_code=failure.code,
                        failure_detail=failure.detail,
                        failure_evidence=failure.evidence,
                        actuated=True,
                        precondition_results=preconditions,
                        observation_before=before,
                        observation_after=after,
                    )
                )
                break
            except SimulationError as exc:
                after = engine.observe()
                failure_code = "simulator_rejected_command"
                records.append(
                    OperationRecord(
                        index=index,
                        operation_id=operation.operation_id,
                        kind=operation.kind,
                        parameters=operation.model_dump(mode="json"),
                        status="fail",
                        failure_code=failure_code,
                        failure_detail=str(exc),
                        actuated=True,
                        precondition_results=preconditions,
                        observation_before=before,
                        observation_after=after,
                    )
                )
                break

            after = engine.observe()
            checks = operation.postchecks(context, before, after)
            failed = [item for item in checks if not item.passed]
            status = "fail" if failed else "pass"
            if failed:
                failure_code = f"{operation.kind}_check_failed"
            records.append(
                OperationRecord(
                    index=index,
                    operation_id=operation.operation_id,
                    kind=operation.kind,
                    parameters=operation.model_dump(mode="json"),
                    status=status,
                    failure_code=failure_code if failed else None,
                    failure_detail=(
                        "failed checks: " + ", ".join(item.name for item in failed)
                        if failed
                        else None
                    ),
                    failure_evidence=[item.as_dict() for item in failed] or None,
                    actuated=True,
                    precondition_results=preconditions,
                    check_results=checks,
                    observation_before=before,
                    observation_after=after,
                )
            )
            if failed:
                break

            if interrupt_after is not None and len(records) >= interrupt_after:
                # A controlled halt part-way through the plan. The world keeps
                # whatever state the completed operations produced.
                failure_code = "execution_interrupted"
                break

        final = engine.observe()
        success = self.objective.evaluate(self.scene, final)
        status = "success" if success.passed else "failure"
        if not success.passed and failure_code is None:
            failure_code = "objective_not_satisfied"

        resolved_trace_id = trace_id or "trace-" + canonical_sha256(
            {
                "scene": self.scene.content_sha256,
                "plan": plan_payload,
                "seed": seed,
                "objective": self.objective.objective_id,
            }
        )[:16]

        trace = ExecutionTrace(
            trace_id=resolved_trace_id,
            objective_id=self.objective.objective_id,
            seed=seed,
            status=status,
            failure_code=None if success.passed else failure_code,
            scene_manifest=self.scene.as_manifest(),
            backend=engine.backend_report(),
            plan=plan_payload,
            operations=records,
            success_report=success,
            initial_observation=initial,
            final_observation=final,
            resumed=resumed,
            simulation_trace=engine.simulation_trace(),
        )
        from physical_agent.sim.episode import SimulationEpisode

        return trace.model_copy(
            update={"simulation_episode": SimulationEpisode.from_task_trace(trace)}
        )


__all__ = ["TaskExecutor"]
