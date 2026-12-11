"""General, replayable requirements-to-test engineering episodes.

The named design campaigns in :mod:`design_campaign` are useful for a few
known starting points, but they are not a general engineering loop.  This
module supplies the missing layer without introducing a humanoid template:
an agent supplies one or more complete co-design programs, Franklin compiles
each program into the real assembly IR, runs selected deterministic verifiers,
keeps the best candidate, and records the failure trace that should drive the
next proposal.

The harness deliberately does not synthesize a design from prose and it does
not silently mutate a failed candidate.  Candidate architectures and their
revisions remain agent-authored.  Franklin supplies the common compiler,
MuJoCo checks, fabrication/release gates, stable hashes, and a resumable
artifact.  This is what makes the loop morphology-neutral while keeping the
engineering decisions explicit and auditable.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .codesign import CoDesignSpec
from .design_session import DesignSession, DesignSessionRegistry
from .editor import EditSession
from .requirements import Requirement, get_requirements


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


EngineeringCheckKind = Literal[
    "compile",
    "requirements",
    "diagnose",
    "motion",
    "simulate",
    "dynamics",
    "terrain",
    "fabrication_readiness",
    "release_detail",
    "maturity",
]


class EngineeringCheckSpec(BaseModel):
    """One deterministic verifier requested by an episode contract.

    ``options`` are passed only to the named adapter.  Unknown adapters are
    refused at contract validation time rather than becoming arbitrary code
    execution at the agent boundary.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: EngineeringCheckKind
    required: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


class EngineeringCandidateSpec(BaseModel):
    """An agent-authored, complete co-design program.

    ``source`` is intentionally the same morphology-neutral ``CoDesignSpec``
    accepted by ``compile_codesign``.  It may contain functional morphology,
    an explicit articulated tree, or an architecture intent; no body plan is
    implied here.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    source: dict[str, Any]
    revision_of: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _validate_source(self) -> EngineeringCandidateSpec:
        if not self.id.strip():
            raise ValueError("candidate id must be non-empty")
        # Validate now so a malformed candidate cannot make an episode look
        # like a physical failure later.  The source remains a JSON object for
        # stable hashing and transport through MCP.
        CoDesignSpec.model_validate(self.source)
        if self.revision_of == self.id:
            raise ValueError("candidate cannot revise itself")
        return self


class EngineeringEpisodeContract(BaseModel):
    """Morphology-neutral requirements → candidates → tests contract."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.engineering_episode_contract.v1"
    id: str
    name: str
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    candidates: list[EngineeringCandidateSpec] = Field(min_length=1)
    checks: list[EngineeringCheckSpec] = Field(default_factory=list)
    save_document_id: str | None = None
    seed: int = 0
    max_candidates: int | None = None
    note: str = (
        "Agent-authored candidates are compiled and tested by deterministic "
        "Franklin adapters. Missing evidence remains missing."
    )
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate_contract(self) -> EngineeringEpisodeContract:
        if self.physical_validation:
            raise ValueError(
                "engineering episode contracts cannot claim physical_validation=True"
            )
        if not self.id.strip():
            raise ValueError("episode id must be non-empty")
        if self.max_candidates is not None and self.max_candidates < 1:
            raise ValueError("max_candidates must be positive when supplied")
        # Validate all requirement records at the contract boundary.  This
        # prevents an LLM from turning a malformed requirement into a skipped
        # check and preserves the existing requirement-kind allowlist.
        for item in self.requirements:
            Requirement.model_validate(item)
        ids = [item.id for item in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")
        known = set(ids)
        for candidate in self.candidates:
            if candidate.revision_of is not None and candidate.revision_of not in known:
                raise ValueError(
                    f"candidate {candidate.id!r} revises unknown candidate "
                    f"{candidate.revision_of!r}"
                )
        if not self.checks:
            default = [EngineeringCheckSpec(id="compile", kind="compile")]
            if self.requirements:
                default.append(
                    EngineeringCheckSpec(id="requirements", kind="requirements")
                )
            self.checks = default
        check_ids = [item.id for item in self.checks]
        if len(set(check_ids)) != len(check_ids):
            raise ValueError("engineering check ids must be unique")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


class EngineeringEpisodeCheckpoint(BaseModel):
    """Small resumable pointer to a full episode artifact."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.engineering_episode_checkpoint.v1"
    episode_id: str
    artifact_path: str
    artifact_sha256: str
    status: str
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


def engineering_episode_playbook() -> dict[str, Any]:
    """Expose the fixed director stages for agent planning and Studio."""

    return {
        "schema": "franklin.engineering_episode_playbook.v1",
        "id": "engineering_episode_v1",
        "name": "General engineering episode",
        "stages": [
            {
                "name": "declare_requirements",
                "purpose": "Validate and carry explicit requirements into each candidate",
                "allowed_tools": ["set_requirements", "check_requirements"],
                "auto_execute": ["set_requirements"],
            },
            {
                "name": "compile_candidates",
                "purpose": "Compile agent-authored morphology-neutral candidate programs",
                "allowed_tools": ["compile_codesign"],
                "auto_execute": ["compile_codesign"],
            },
            {
                "name": "test_and_trace",
                "purpose": "Run requested deterministic checks and preserve typed failures",
                "allowed_tools": [
                    "check_requirements",
                    "diagnose_design",
                    "check_motion",
                    "simulate_session",
                    "check_fabrication_readiness",
                    "check_release_detail",
                ],
                "auto_execute": ["check_requirements", "diagnose_design"],
            },
            {
                "name": "revise_or_select",
                "purpose": "Compare candidates; revisions remain explicit agent proposals",
                "allowed_tools": ["run_engineering_episode"],
                "auto_execute": ["run_engineering_episode"],
            },
            {
                "name": "persist",
                "purpose": "Save the selected assembly, trace, and hashes",
                "allowed_tools": ["save_design", "save_design_transcript"],
                "auto_execute": ["save_design", "save_design_transcript"],
            },
        ],
        "physical_validation": False,
        "note": (
            "This is a deterministic director over existing adapters, not a "
            "humanoid or product template."
        ),
    }


def _merge_requirements(assembly: Assembly, authored: list[dict[str, Any]]) -> list[Requirement]:
    """Overlay episode requirements without deleting source morphology contracts."""

    by_id = {item.id: item for item in get_requirements(assembly)}
    for raw in authored:
        item = Requirement.model_validate(raw)
        by_id[item.id] = item
    return list(by_id.values())


def _failure_causes(payload: dict[str, Any]) -> list[str]:
    causes = [str(item) for item in payload.get("causes") or []]
    for row in payload.get("results") or []:
        if isinstance(row, dict) and not row.get("passed", False):
            causes.append(
                f"{row.get('id', 'check')}: {row.get('detail') or 'failed'}"
            )
    if payload.get("error"):
        causes.append(str(payload["error"]))
    return list(dict.fromkeys(causes))


def _check_result(
    *,
    check: EngineeringCheckSpec,
    payload: dict[str, Any],
    passed: bool,
    evaluated: bool = True,
    skipped: bool = False,
    detail: str = "",
) -> dict[str, Any]:
    row = {
        "id": check.id,
        "kind": check.kind,
        "required": check.required,
        "passed": bool(passed),
        "ok": bool(passed),
        "evaluated": bool(evaluated),
        "skipped": bool(skipped),
        "detail": detail,
        "causes": _failure_causes(payload) if not passed else [],
        "recovery_options": list(payload.get("recovery_options") or []),
        "physical_validation": False,
        "result": payload,
    }
    return row


def _run_check(
    session: DesignSession,
    check: EngineeringCheckSpec,
    compile_report: dict[str, Any],
) -> dict[str, Any]:
    """Run one whitelisted adapter against the candidate session."""

    options = dict(check.options)
    if check.kind == "compile":
        return _check_result(
            check=check,
            payload=compile_report,
            passed=bool(compile_report.get("passed")),
            detail="co-design compiler verdict",
        )
    if check.kind == "requirements":
        payload = session.check_requirements(fast=bool(options.get("fast", True)))
        if int(payload.get("total") or 0) == 0:
            payload = {
                **payload,
                "recovery_options": [
                    "add at least one explicit requirement to the episode contract"
                ],
            }
            return _check_result(
                check=check,
                payload=payload,
                passed=False,
                evaluated=False,
                skipped=True,
                detail="requirements check requested but no requirements were declared",
            )
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("passed")),
            detail="requirements evaluated against the compiled assembly",
        )
    if check.kind == "diagnose":
        payload = session.diagnose_design(fast=bool(options.get("fast", True)))
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("ok")),
            detail="system graph diagnosis",
        )
    if check.kind == "motion":
        payload = session.check_motion(samples=int(options.get("samples", 5)))
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("ok")),
            detail="joint-range motion clearance sweep",
        )
    if check.kind == "simulate":
        payload = session.simulate(
            lateral_push_n=float(options.get("lateral_push_n", 0.0)),
            payload_kg=float(options.get("payload_kg", 0.0)),
            duration_s=float(options.get("duration_s", 2.0)),
        )
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("ok")),
            detail="MJCF/MuJoCo assembly simulation",
        )
    if check.kind == "dynamics":
        payload = compile_report.get("dynamics") or {
            "requested": False,
            "evaluated": False,
            "passed": False,
            "detail": "candidate did not request dynamics_validation",
            "recovery_options": [
                "add an explicit dynamics_validation experiment to the candidate"
            ],
        }
        requested = bool(payload.get("requested"))
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("passed")) if requested else False,
            evaluated=bool(payload.get("evaluated")),
            detail=str(payload.get("detail") or "dynamics adapter result"),
        )
    if check.kind == "terrain":
        # Can this machine be PUT on this ground and stay there. Deliberately
        # uncontrolled: it separates a terrain problem from a controller
        # problem, and a machine that cannot be stood on a surface will not be
        # walked across it by a better controller.
        from .world import evaluate as evaluate_world, generate_world, sweep

        kind = str(options.get("world") or "flat")
        difficulty = float(options.get("difficulty", 0.5))
        seeds = options.get("seeds")
        duration = float(options.get("duration_s", 2.0))
        try:
            if seeds:
                payload = sweep(session.assembly, kind, seeds=[int(v) for v in seeds],
                                difficulty=difficulty, duration_s=duration)
                passed = payload["pass_rate"] >= float(
                    options.get("required_pass_rate", 1.0))
                detail = payload["detail"]
            else:
                world = generate_world(kind, seed=int(options.get("seed", 0)),
                                       difficulty=difficulty)
                payload = evaluate_world(session.assembly, world, duration_s=duration)
                passed = bool(payload["ok"])
                detail = payload["detail"]
        except Exception as exc:  # a refused world kind is a contract error
            return _check_result(
                check=check, payload={"error": str(exc)}, passed=False,
                evaluated=False,
                detail=f"terrain check could not run: {type(exc).__name__}: {exc}")
        return _check_result(
            check=check, payload=payload, passed=passed, evaluated=True,
            detail=detail)
    if check.kind == "fabrication_readiness":
        contract = options.get("contract")
        payload = session.check_fabrication_readiness(
            subsystem=str(options.get("subsystem") or ""),
            contract=dict(contract) if isinstance(contract, dict) else None,
        )
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("fab_ready")),
            detail="fabrication-readiness gates",
        )
    if check.kind == "release_detail":
        records = options.get("records")
        if records is not None:
            session.set_release_detail_records([dict(item) for item in records])
        payload = session.check_release_detail()
        release = payload.get("release_detail") or {}
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(release.get("passed")),
            detail="detailed-CAD release evidence",
        )
    if check.kind == "maturity":
        stage = str(options.get("stage") or "concept")
        payload = session.check_maturity(stage=stage)
        return _check_result(
            check=check,
            payload=payload,
            passed=bool(payload.get("passed")),
            detail=f"maturity stage {stage}",
        )
    # Pydantic makes this unreachable, but retaining a refusal keeps the
    # adapter boundary safe if the type is widened in a future version.
    raise ValueError(f"unsupported engineering check {check.kind!r}")


def _candidate_score(report: dict[str, Any]) -> tuple[int, int, int, int]:
    checks = report.get("checks") or []
    required = [item for item in checks if item.get("required")]
    optional = [item for item in checks if not item.get("required")]
    return (
        sum(bool(item.get("passed")) for item in required),
        sum(bool(item.get("passed")) for item in optional),
        int(bool(report.get("compile", {}).get("passed"))),
        -int(report.get("candidate_index", 0)),
    )


def _episode_dir(workspace: Path) -> Path:
    target = workspace / "runs" / "engineering_episodes"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@gated("engineering_harness.run_engineering_episode")
def run_engineering_episode(
    *,
    contract: EngineeringEpisodeContract | dict[str, Any],
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run one general requirements-to-release engineering episode.

    Every candidate is compiled in an isolated temporary session.  The best
    candidate is then compiled once into the caller's session, even when it
    remains blocked, so an agent can inspect and revise the actual failed
    assembly.  No candidate is silently altered and no physical-validation
    claim is made.
    """

    resolved = (
        contract
        if isinstance(contract, EngineeringEpisodeContract)
        else EngineeringEpisodeContract.model_validate(contract)
    )
    workspace_path = Path(workspace)
    reg = registry or DesignSessionRegistry(workspace_path)
    candidates = list(resolved.candidates)
    if resolved.max_candidates is not None:
        candidates = candidates[: resolved.max_candidates]
    if not candidates:
        raise ValueError("episode has no candidates after max_candidates")

    episode_id = f"episode-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []

    for index, candidate in enumerate(candidates):
        candidate_session = reg.create(editor=EditSession())
        source_hash = _sha256(candidate.source)
        event = {
            "kind": "candidate_proposed",
            "candidate_id": candidate.id,
            "candidate_index": index,
            "revision_of": candidate.revision_of,
            "source_sha256": source_hash,
        }
        events.append(event)
        row: dict[str, Any] = {
            "candidate_id": candidate.id,
            "candidate_index": index,
            "revision_of": candidate.revision_of,
            "source_sha256": source_hash,
            "note": candidate.note,
            "status": "failed",
            "checks": [],
            "failure_trace": [],
            "next_actions": [],
            "physical_validation": False,
        }
        try:
            compile_report = candidate_session.compile_codesign(candidate.source)
            row["compile"] = compile_report
            authored = _merge_requirements(candidate_session.assembly, resolved.requirements)
            if authored:
                candidate_session.set_requirements([item.as_dict() for item in authored])
            row["requirements_declared"] = [item.as_dict() for item in authored]

            # The candidate's compiler output is itself a check even if the
            # caller omitted an explicit compile check.  Avoid duplicating it
            # when compile is requested in the contract.
            checks = list(resolved.checks)
            if not any(item.kind == "compile" for item in checks):
                checks.insert(0, EngineeringCheckSpec(id="compile", kind="compile"))
            for check in checks:
                try:
                    result = _run_check(candidate_session, check, compile_report)
                except Exception as exc:  # preserve the check-level refusal
                    error = f"{type(exc).__name__}: {exc}"
                    result = _check_result(
                        check=check,
                        payload={
                            "error": error,
                            "recovery_options": [
                                "repair the candidate inputs for this adapter and rerun"
                            ],
                        },
                        passed=False,
                        evaluated=False,
                        detail=f"adapter refused to run: {error}",
                    )
                row["checks"].append(result)
                events.append(
                    {
                        "kind": "candidate_check",
                        "candidate_id": candidate.id,
                        "check_id": check.id,
                        "check_kind": check.kind,
                        "passed": result["passed"],
                        "evaluated": result["evaluated"],
                    }
                )
            required = [item for item in row["checks"] if item["required"]]
            row["required_passed"] = all(item["passed"] for item in required)
            row["status"] = "passed" if row["required_passed"] else "blocked"
            row["failure_trace"] = [
                {
                    "check_id": item["id"],
                    "kind": item["kind"],
                    "causes": item["causes"],
                    "recovery_options": item["recovery_options"],
                }
                for item in row["checks"]
                if not item["passed"]
            ]
            row["next_actions"] = list(
                dict.fromkeys(
                    option
                    for item in row["checks"]
                    if not item["passed"]
                    for option in item["recovery_options"]
                )
            )
            if not row["required_passed"]:
                row["next_actions"].append(
                    "propose a revised candidate that addresses the typed failure trace; "
                    "do not weaken the episode requirements"
                )
        except Exception as exc:  # a candidate failure must not hide later revisions
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["failure_trace"] = [
                {
                    "check_id": "compile",
                    "kind": "compile",
                    "causes": [row["error"]],
                    "recovery_options": [
                        "repair the candidate's co-design source and submit it as a revision"
                    ],
                }
            ]
            row["next_actions"] = [
                "repair the candidate's co-design source and submit it as a revision"
            ]
        row["design_sha256"] = candidate_session.design_sha256()
        row["scene_sha256"] = candidate_session.scene_sha256()
        row["candidate_score"] = list(_candidate_score(row))
        reports.append(row)

    # Choose the highest deterministic score; ties retain the agent's order.
    best = max(reports, key=_candidate_score)
    selected = next(item for item in candidates if item.id == best["candidate_id"])
    live = session or reg.create()
    selected_compile: dict[str, Any] | None = None
    selected_requirements: list[Requirement] = []
    selected_error: str | None = None
    try:
        selected_compile = live.compile_codesign(selected.source)
        selected_requirements = _merge_requirements(live.assembly, resolved.requirements)
        if selected_requirements:
            live.set_requirements([item.as_dict() for item in selected_requirements])
        if resolved.save_document_id and best["required_passed"]:
            saved = live.save(resolved.save_document_id, author="engineering_episode")
            best["saved_document"] = saved
        if save_transcript:
            transcript = live.save_transcript(
                _episode_dir(workspace_path) / f"{episode_id}-transcript.json",
                recorded_by="engineering_episode",
            )
        else:
            transcript = None
        best["selected_compile"] = selected_compile
        best["selected_requirements"] = [item.as_dict() for item in selected_requirements]
        best["transcript"] = transcript
    except Exception as exc:  # preserve the candidate report and typed adoption error
        selected_error = f"{type(exc).__name__}: {exc}"
        best.setdefault("failure_trace", []).append(
            {
                "check_id": "adopt",
                "kind": "compile",
                "causes": [selected_error],
                "recovery_options": ["repair the selected candidate and rerun the episode"],
            }
        )
        best["next_actions"] = list(
            dict.fromkeys(
                [
                    *best.get("next_actions", []),
                    "repair the selected candidate and rerun the episode",
                ]
            )
        )

    passed = bool(best.get("required_passed")) and selected_error is None
    status = "passed" if passed else "blocked"
    if not passed:
        events.append(
            {
                "kind": "revision_requested",
                "candidate_id": best["candidate_id"],
                "failure_count": len(best.get("failure_trace") or []),
            }
        )
    else:
        events.append({"kind": "candidate_selected", "candidate_id": best["candidate_id"]})

    report: dict[str, Any] = {
        "schema": "franklin.engineering_episode_report.v1",
        "episode_id": episode_id,
        "contract": resolved.as_dict(),
        "status": status,
        "ok": passed,
        "selected_candidate_id": best["candidate_id"],
        "selected_candidate_passed": bool(best.get("required_passed")),
        "candidate_reports": reports,
        "events": events,
        "session_id": live.session_id,
        "scene_sha256": live.scene_sha256(),
        "design_sha256": live.design_sha256(),
        "next_actions": list(
            dict.fromkeys(
                [
                    *best.get("next_actions", []),
                    *([] if passed else [
                        "submit an explicit revised candidate through run_engineering_episode"
                    ]),
                ]
            )
        ),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Candidate geometry and all checks are model/simulation evidence. "
            "A passed episode is not physical validation or a manufacturing release "
            "unless the corresponding evidence gates also pass."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    artifact_path = _episode_dir(workspace_path) / f"{episode_id}.json"
    _write_json(artifact_path, report)
    checkpoint_path: Path | None = None
    if write_checkpoint:
        checkpoint = EngineeringEpisodeCheckpoint(
            episode_id=episode_id,
            artifact_path=str(artifact_path),
            artifact_sha256=report["artifact_sha256"],
            status=status,
        )
        checkpoint_path = _episode_dir(workspace_path) / f"{episode_id}-checkpoint.json"
        _write_json(checkpoint_path, checkpoint.as_dict())
    report["artifact_path"] = str(artifact_path)
    report["checkpoint_path"] = str(checkpoint_path) if checkpoint_path else None
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    # Rewrite once with final paths and final digest.  The artifact is the
    # source of truth for resume; the checkpoint points to its original digest
    # and therefore deliberately receives the final report digest below.
    _write_json(artifact_path, report)
    if checkpoint_path:
        checkpoint = EngineeringEpisodeCheckpoint(
            episode_id=episode_id,
            artifact_path=str(artifact_path),
            artifact_sha256=report["artifact_sha256"],
            status=status,
        )
        _write_json(checkpoint_path, checkpoint.as_dict())
    return report


def load_engineering_episode(path: str | Path) -> dict[str, Any]:
    """Load an episode artifact without trusting its stored verdict."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    stored = payload.get("artifact_sha256")
    expected = _sha256({key: value for key, value in payload.items() if key != "artifact_sha256"})
    if stored != expected:
        raise ValueError("engineering episode artifact hash mismatch")
    return payload


@gated("physical_agent.hardware.engineering_harness.resume_engineering_episode")
def resume_engineering_episode(
    artifact_path: str | Path,
    *,
    additional_candidates: list[dict[str, Any]] | None = None,
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
) -> dict[str, Any]:
    """Resume by appending explicit agent revisions to a prior artifact."""

    prior = load_engineering_episode(artifact_path)
    raw = dict(prior["contract"])
    raw.pop("schema", None)
    raw["schema_id"] = "franklin.engineering_episode_contract.v1"
    if additional_candidates:
        raw["candidates"] = [
            *raw.get("candidates", []),
            *additional_candidates,
        ]
    report = run_engineering_episode(
        contract=raw,
        workspace=workspace,
        registry=registry,
        session=session,
        save_transcript=save_transcript,
        write_checkpoint=write_checkpoint,
    )
    report["resumed_from"] = str(Path(artifact_path).resolve())
    report["prior_episode_id"] = prior.get("episode_id")
    report["prior_status"] = prior.get("status")
    return report


# Campaign is the older Studio vocabulary; keep a discoverable synonym while
# making the episode contract the canonical API.
run_engineering_campaign = run_engineering_episode


__all__ = [
    "EngineeringCandidateSpec",
    "EngineeringCheckSpec",
    "EngineeringEpisodeCheckpoint",
    "EngineeringEpisodeContract",
    "engineering_episode_playbook",
    "load_engineering_episode",
    "resume_engineering_episode",
    "run_engineering_campaign",
    "run_engineering_episode",
]
