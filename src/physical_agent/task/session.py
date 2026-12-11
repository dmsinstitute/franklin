"""The closed loop: plan → execute → judge → revise → re-execute.

A session runs at most ``max_revisions + 1`` executions.  Each execution is a
full, independently replayable trace.  Revision is driven by the structured
failure code of the previous trace and by the state observed when it failed.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from physical_agent.sim.engine import MuJoCoEngine
from physical_agent.sim.scene import BlockMoveScene

from .executor import TaskExecutor
from .objective import BlockInContainerObjective
from .planner import plan_block_move, revise
from .trace import ExecutionTrace, canonical_sha256


class SessionAttempt(BaseModel):
    """One planned execution inside a session."""

    model_config = ConfigDict(extra="forbid")

    attempt: int
    strategy: str | None
    trace: ExecutionTrace

    @property
    def passed(self) -> bool:
        return self.trace.status == "success"


class TaskSession(BaseModel):
    """A complete attempt-and-recovery record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    session_id: str
    objective_id: str
    seed: int
    status: str  # "success" | "recovered" | "failed" | "blocked"
    attempts: list[SessionAttempt] = Field(default_factory=list)

    @property
    def revision_count(self) -> int:
        return max(0, len(self.attempts) - 1)

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "objective_id": self.objective_id,
            "seed": self.seed,
            "status": self.status,
            "revision_count": self.revision_count,
            "attempts": [
                {
                    "attempt": item.attempt,
                    "strategy": item.strategy,
                    "status": item.trace.status,
                    "failure_code": item.trace.failure_code,
                    "observation_sha256": item.trace.observation_sha256,
                }
                for item in self.attempts
            ],
        }


def run_task_session(
    scene: BlockMoveScene,
    *,
    seed: int,
    objective: Any | None = None,
    max_revisions: int = 2,
    block_position_jitter_m: float = 0.0,
    initial_plan: list[Any] | None = None,
    interrupt_after: int | None = None,
) -> TaskSession:
    """Run the objective, recovering from structured failures if possible."""

    resolved_objective = objective or BlockInContainerObjective()
    executor = TaskExecutor(scene, resolved_objective)

    # Read the starting state from the simulator so the first plan is built
    # from measurement rather than from the scene's authored constants.
    probe = MuJoCoEngine(scene)
    observed = probe.reset(
        seed=seed, block_position_jitter_m=block_position_jitter_m
    )

    plan = initial_plan if initial_plan is not None else plan_block_move(scene, observed)
    strategy: str | None = None
    attempts: list[SessionAttempt] = []
    status = "failed"

    resume_engine = None
    for attempt_index in range(max_revisions + 1):
        trace = executor.run(
            plan,
            seed=seed,
            block_position_jitter_m=block_position_jitter_m,
            trace_id=None,
            interrupt_after=interrupt_after if attempt_index == 0 else None,
            engine=resume_engine,
        )
        resume_engine = None
        attempts.append(
            SessionAttempt(attempt=attempt_index, strategy=strategy, trace=trace)
        )
        if trace.status == "success":
            status = "success" if attempt_index == 0 else "recovered"
            break
        if attempt_index >= max_revisions:
            status = "failed"
            break
        revision = revise(scene, trace)
        if revision is None:
            status = "blocked"
            break
        plan, strategy = revision
        if trace.failure_code == "execution_interrupted":
            # Resume on the live simulator: recovery must proceed from the
            # world the interrupted run actually left behind.
            resume_engine = executor.last_engine

    session_id = "session-" + canonical_sha256(
        {
            "scene": scene.content_sha256,
            "seed": seed,
            "objective": resolved_objective.objective_id,
        }
    )[:16]

    return TaskSession(
        session_id=session_id,
        objective_id=resolved_objective.objective_id,
        seed=seed,
        status=status,
        attempts=attempts,
    )


__all__ = ["SessionAttempt", "TaskSession", "run_task_session"]
