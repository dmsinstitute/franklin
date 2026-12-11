"""Stateful sessions for an external agent driving the loop through tools.

This is the layer an MCP server (or any other transport) binds to.  It holds a
live simulator per session so an agent can observe, act, observe again, and
revise — instead of each call resetting the world.

Two properties matter and are enforced here rather than in the transport:

* The agent may only submit operations from the typed catalogue, and every
  submission is validated before anything is actuated.
* Every call the agent makes is recorded.  A model is non-deterministic, but
  its recorded decisions are not, so :func:`replay_transcript` can re-execute a
  captured session as a deterministic regression test with no model present.
"""

from __future__ import annotations

import time
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from physical_agent.sim.engine import MuJoCoEngine
from physical_agent.sim.scene import BlockMoveScene

from .capabilities import observation_digest, scene_capabilities, validate_plan
from .executor import TaskExecutor
from .objective import BlockInContainerObjective
from .trace import ExecutionTrace, canonical_sha256


class ToolCall(BaseModel):
    """One recorded agent action.  Replaying these reproduces the session."""

    model_config = ConfigDict(extra="forbid")

    index: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    error: str | None = None
    #: Digest of the world state after the call, for replay comparison.
    observation_sha256: str | None = None


class SessionTranscript(BaseModel):
    """A complete agent-driven episode, replayable without the agent."""

    model_config = ConfigDict(extra="forbid")

    _DERIVED_KEYS: ClassVar[frozenset[str]] = frozenset({"transcript_sha256"})

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: item
                for key, item in value.items()
                if key not in cls._DERIVED_KEYS
            }
        return value

    schema_version: str = "1.0"
    session_id: str
    fixture: str | None
    objective_id: str
    #: Who produced this call sequence. "model" means an external agent chose
    #: the actions; "scripted" means deterministic code did. The distinction
    #: matters: only a model-recorded episode is evidence about a model.
    recorded_by: str = "unspecified"
    seed: int
    #: Reset randomisation. Recorded because replay must reproduce the initial
    #: world, not just the calls made against it.
    block_position_jitter_m: float = 0.0
    scene_parameters_sha256: str
    calls: list[ToolCall] = Field(default_factory=list)
    traces: list[ExecutionTrace] = Field(default_factory=list)
    final_status: str

    @property
    def transcript_sha256(self) -> str:
        return canonical_sha256(
            [
                {"tool": item.tool, "arguments": item.arguments}
                for item in self.calls
            ]
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["transcript_sha256"] = self.transcript_sha256
        return payload


class AgentSession:
    """A live simulator plus the bounded tool surface an agent may drive."""

    def __init__(
        self,
        scene: BlockMoveScene,
        *,
        seed: int,
        session_id: str,
        objective: BlockInContainerObjective | None = None,
        block_position_jitter_m: float = 0.0,
        fixture: str | None = None,
    ) -> None:
        self.scene = scene
        self.seed = seed
        self.session_id = session_id
        self.fixture = fixture
        self.objective = objective or BlockInContainerObjective()
        self._jitter = block_position_jitter_m
        self._executor = TaskExecutor(scene, self.objective)
        self._engine = MuJoCoEngine(scene)
        self._engine.reset(seed=seed, block_position_jitter_m=block_position_jitter_m)
        self.calls: list[ToolCall] = []
        self.traces: list[ExecutionTrace] = []
        self.created_at = time.time()

    # -- recording ------------------------------------------------------ #

    def _record(
        self, tool: str, arguments: dict[str, Any], *, ok: bool, error: str | None
    ) -> None:
        self.calls.append(
            ToolCall(
                index=len(self.calls),
                tool=tool,
                arguments=arguments,
                ok=ok,
                error=error,
                observation_sha256=canonical_sha256(
                    self._engine.observe().as_dict()
                ),
            )
        )

    # -- tools ---------------------------------------------------------- #

    def describe(self) -> dict[str, Any]:
        """Static limits and the objective an agent must satisfy."""

        result = {
            "session_id": self.session_id,
            "objective": {
                "id": self.objective.objective_id,
                "description": self.objective.description,
                "success_condition": (
                    "The block's centre lies inside the container interior, the "
                    "block is at rest, and the gripper has released it. Judged "
                    "from simulator state, not from your report."
                ),
            },
            "scene": scene_capabilities(self.scene),
            "backend": self._engine.backend_report(),
        }
        self._record("describe", {}, ok=True, error=None)
        return result

    def state(self) -> Any:
        """Typed measured state, for in-process drivers.

        Not a tool and deliberately not recorded: replay reproduces recorded
        calls, so introspection must not appear in the transcript.
        """

        return self._engine.observe()

    def observe(self) -> dict[str, Any]:
        """Measured world state.  This is the only source of truth."""

        digest = observation_digest(self._engine.observe())
        self._record("observe", {}, ok=True, error=None)
        return digest

    def execute(self, plan: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate and run a typed plan on this session's live simulator.

        The world is *not* reset first: an agent is expected to observe, act,
        and continue from whatever state its previous actions produced.
        """

        arguments = {"plan": plan}
        try:
            validated = validate_plan(plan)
        except Exception as exc:
            self._record("execute", arguments, ok=False, error=str(exc))
            return {
                "ok": False,
                "rejected": True,
                "error": str(exc),
                "hint": "Only operations from the capability catalogue are accepted.",
            }

        trace = self._executor.run(
            validated,
            seed=self.seed,
            block_position_jitter_m=self._jitter,
            engine=self._engine,
        )
        self.traces.append(trace)

        failed = next(
            (item for item in trace.operations if item.status == "fail"), None
        )
        # "The plan ran" and "the task is done" are different questions. A
        # correct intermediate step (a grasp) must not look like a failure just
        # because the objective is not satisfied yet.
        operations_passed = failed is None
        objective_complete = (
            trace.success_report is not None and trace.success_report.passed
        )
        self._record("execute", arguments, ok=operations_passed, error=None)

        return {
            "ok": operations_passed,
            "objective_complete": objective_complete,
            "status": trace.status,
            "failure_code": None if operations_passed else trace.failure_code,
            "failure_detail": None if failed is None else failed.failure_detail,
            "failure_evidence": None if failed is None else failed.failure_evidence,
            "recovery_options": (
                []
                if failed is None
                else list(
                    next(
                        (
                            operation.recovery_options
                            for operation in validated_operations(validated)
                            if operation.operation_id == failed.operation_id
                        ),
                        (),
                    )
                )
            ),
            "operations": [
                {
                    "operation_id": item.operation_id,
                    "kind": item.kind,
                    "status": item.status,
                    "actuated": item.actuated,
                    "failed_checks": [
                        check.name
                        for check in (item.precondition_results + item.check_results)
                        if not check.passed
                    ],
                }
                for item in trace.operations
            ],
            "objective": None
            if trace.success_report is None
            else {
                "passed": trace.success_report.passed,
                "failed_checks": [
                    item.name
                    for item in trace.success_report.checks
                    if not item.passed
                ],
            },
            "observation": observation_digest(trace.final_observation),
        }

    def reset(self) -> dict[str, Any]:
        """Return the world to its seeded initial state."""

        self._engine.reset(
            seed=self.seed, block_position_jitter_m=self._jitter
        )
        self._record("reset", {}, ok=True, error=None)
        return observation_digest(self._engine.observe())

    def judge(self) -> dict[str, Any]:
        """Evaluate the objective against current measured state."""

        report = self.objective.evaluate(self.scene, self._engine.observe())
        self._record("judge", {}, ok=report.passed, error=None)
        return report.as_dict()

    # -- output --------------------------------------------------------- #

    @property
    def status(self) -> str:
        report = self.objective.evaluate(self.scene, self._engine.observe())
        return "success" if report.passed else "incomplete"

    def transcript(self, *, recorded_by: str = "unspecified") -> SessionTranscript:
        return SessionTranscript(
            session_id=self.session_id,
            fixture=self.fixture,
            recorded_by=recorded_by,
            objective_id=self.objective.objective_id,
            seed=self.seed,
            block_position_jitter_m=self._jitter,
            scene_parameters_sha256=self.scene.content_sha256,
            calls=list(self.calls),
            traces=list(self.traces),
            final_status=self.status,
        )


def validated_operations(payloads: list[dict[str, Any]]):
    from .operations import build_operation

    return [build_operation(dict(item)) for item in payloads]


class SessionRegistry:
    """Holds live sessions for a transport that serves many at once."""

    def __init__(self, *, max_sessions: int = 8) -> None:
        self._sessions: dict[str, AgentSession] = {}
        self._max_sessions = max_sessions

    def create(
        self,
        scene: BlockMoveScene,
        *,
        seed: int,
        fixture: str | None = None,
        block_position_jitter_m: float = 0.0,
    ) -> AgentSession:
        if len(self._sessions) >= self._max_sessions:
            oldest = min(self._sessions.values(), key=lambda item: item.created_at)
            self.close(oldest.session_id)
        session_id = "agent-" + canonical_sha256(
            {
                "scene": scene.content_sha256,
                "seed": seed,
                "fixture": fixture,
                "nonce": len(self._sessions),
                "created": time.time(),
            }
        )[:16]
        session = AgentSession(
            scene,
            seed=seed,
            session_id=session_id,
            block_position_jitter_m=block_position_jitter_m,
            fixture=fixture,
        )
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> AgentSession:
        if session_id not in self._sessions:
            raise KeyError(
                f"unknown session {session_id!r}; call start_session first"
            )
        return self._sessions[session_id]

    def close(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def __len__(self) -> int:
        return len(self._sessions)


def replay_transcript(
    transcript: SessionTranscript | dict[str, Any],
    scene: BlockMoveScene,
) -> dict[str, Any]:
    """Re-execute a captured agent session without the agent.

    Replays the recorded tool calls against a fresh simulator and reports
    whether every post-call world state matched. This is what turns a
    model-driven episode into a deterministic regression test.
    """

    typed = (
        transcript
        if isinstance(transcript, SessionTranscript)
        else SessionTranscript.model_validate(transcript)
    )
    if typed.scene_parameters_sha256 != scene.content_sha256:
        raise ValueError(
            "transcript was recorded against different scene parameters"
        )

    session = AgentSession(
        scene,
        seed=typed.seed,
        session_id=f"{typed.session_id}-replay",
        block_position_jitter_m=typed.block_position_jitter_m,
        fixture=typed.fixture,
    )
    dispatch = {
        "describe": lambda _: session.describe(),
        "observe": lambda _: session.observe(),
        "judge": lambda _: session.judge(),
        "reset": lambda _: session.reset(),
        "execute": lambda arguments: session.execute(arguments.get("plan", [])),
    }

    mismatches: list[dict[str, Any]] = []
    for original in typed.calls:
        handler = dispatch.get(original.tool)
        if handler is None:
            raise ValueError(f"transcript contains unknown tool {original.tool!r}")
        handler(original.arguments)
        replayed = session.calls[-1]
        if replayed.observation_sha256 != original.observation_sha256:
            mismatches.append(
                {
                    "index": original.index,
                    "tool": original.tool,
                    "recorded_sha256": original.observation_sha256,
                    "replayed_sha256": replayed.observation_sha256,
                }
            )

    return {
        "identical": not mismatches,
        "call_count": len(typed.calls),
        "mismatches": mismatches,
        "recorded_status": typed.final_status,
        "replayed_status": session.status,
        "status_matches": typed.final_status == session.status,
    }


__all__ = [
    "AgentSession",
    "SessionRegistry",
    "SessionTranscript",
    "ToolCall",
    "replay_transcript",
]
