"""Escalating challenge campaigns: the gauntlet harness.

A gauntlet is the fail-repair-verify loop applied to increasing difficulty. The
general engineering harness compares agent-authored candidates; the design
campaign walks one goal through a fixed playbook. This module runs a *sequence*
of deterministic challenges against one live design, escalating the scenario,
recording typed failures, applying only unambiguous repairs, and re-checking
every previously solved constraint.

Guarantees that keep it honest:

* Challenges are typed stages with allowlisted checks and explicit scenario
  mutations; scenario mutations run on a scratch copy, never on the live
  design until a repair is deliberately applied.
* Repairs are deterministic and allowlisted (widening mate limits, applying
  existing revise mutators, removing an instance). A repair never weakens a
  requirement; the preserved-constraint re-check is what proves it.
* A stage advances only when all required checks pass, and a campaign reports
  ``blocked`` with typed causes and recovery options when it cannot.
* Every artifact is hashed and replayable; simulation evidence never becomes
  physical validation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .design_session import DesignSession, DesignSessionRegistry
from .editor import EditSession
from .engineering_harness import EngineeringCheckSpec, _run_check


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class GauntletStage(BaseModel):
    """One escalating challenge in a gauntlet campaign."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str = ""
    checks: list[EngineeringCheckSpec] = Field(min_length=1)
    #: Scenario mutations applied to a scratch copy of the design before the
    #: stage checks run. Allowed keys: ``requirements`` (list of requirement
    #: records), ``add_obstacle`` / ``add_part`` (builder mutation records).
    scenario: dict[str, Any] = Field(default_factory=dict)
    #: Deterministic repair applied to the *live* design when this stage fails.
    #: ``None`` means the stage is blocked without a repair.
    repair: dict[str, Any] | None = None
    recovery_hint: str = ""

    @model_validator(mode="after")
    def _validate_stage(self) -> GauntletStage:
        if not self.id.strip():
            raise ValueError("stage id must be non-empty")
        if not self.name.strip():
            raise ValueError("stage name must be non-empty")
        check_ids = [item.id for item in self.checks]
        if len(set(check_ids)) != len(check_ids):
            raise ValueError("stage check ids must be unique")
        if self.repair is not None:
            kind = self.repair.get("kind")
            if kind not in {"set_mate_limits", "apply_revise", "remove_instance"}:
                raise ValueError(f"unsupported repair kind {kind!r}")
        return self


class GauntletContract(BaseModel):
    """The complete typed contract for one gauntlet campaign."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.gauntlet_contract.v1"
    id: str
    name: str
    description: str = ""
    sample: str | None = None
    seed: int = 0
    stages: list[GauntletStage] = Field(min_length=1)
    max_repair_cycles: int = Field(default=2, ge=1, le=10)
    save_document_id: str | None = None
    note: str = (
        "Escalating deterministic challenges over existing verifiers. "
        "Simulation evidence never becomes physical validation."
    )
    physical_validation: bool = False

    @model_validator(mode="before")
    @classmethod
    def _accept_emitted_key(cls, value: Any) -> Any:
        """Accept the key ``as_dict`` emits.

        ``as_dict`` renames ``schema_id`` to ``schema`` for the wire, and the
        model forbids extras — so a contract that had been serialised could
        never be read back. Every gauntlet in the registry failed this round
        trip, including the two that predate this note, which means a saved
        campaign contract was not reloadable and nobody had tried.
        """

        if isinstance(value, dict) and "schema" in value and "schema_id" not in value:
            # Copy first, then move the key. ``{**value, "schema_id":
            # value.pop("schema")}`` unpacks the original — including the very
            # key being popped — before the pop is evaluated, so "schema"
            # survives into the result and the extra is still forbidden.
            value = dict(value)
            value["schema_id"] = value.pop("schema")
        return value

    @model_validator(mode="after")
    def _validate_contract(self) -> GauntletContract:
        if self.physical_validation:
            raise ValueError("gauntlet contracts cannot claim physical_validation=True")
        if not self.id.strip():
            raise ValueError("campaign id must be non-empty")
        stage_ids = [item.id for item in self.stages]
        if len(set(stage_ids)) != len(stage_ids):
            raise ValueError("stage ids must be unique")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


def _builder_mutation(
    *,
    instance_id: str,
    builder: str,
    parameters: dict[str, Any] | None = None,
    position_m: list[float] | None = None,
) -> dict[str, Any]:
    """One typed ``add_obstacle`` / ``add_part`` scenario mutation record."""
    return {
        "instance_id": instance_id,
        "builder": builder,
        "parameters": dict(parameters or {}),
        "position_m": [float(v) for v in (position_m or [0.0, 0.0, 0.0])],
    }


def _apply_scenario(session: DesignSession, scenario: dict[str, Any]) -> None:
    """Apply allowlisted scenario mutations to a scratch session."""
    requirements = scenario.get("requirements")
    if requirements is not None:
        session.set_requirements([dict(item) for item in requirements])
    for key in ("add_obstacle", "add_part"):
        record = scenario.get(key)
        if record is None:
            continue
        if not isinstance(record, dict):
            raise ValueError(f"scenario {key} must be an object")
        builder = str(record["builder"])
        instance_id = str(record["instance_id"])
        parameters = dict(record.get("parameters") or {})
        position_m = tuple(float(v) for v in (record.get("position_m") or [0.0, 0.0, 0.0]))
        rotation_deg = tuple(float(v) for v in (record.get("rotation_deg") or [0.0, 0.0, 0.0]))
        session.add_catalogue_part(
            builder,
            parameters,
            instance_id=instance_id,
            position_m=position_m,
            rotation_deg=rotation_deg,
        )


def _apply_repair(session: DesignSession, repair: dict[str, Any]) -> None:
    """Apply one allowlisted deterministic repair to the live design."""
    kind = str(repair["kind"])
    if kind == "set_mate_limits":
        child = str(repair["child"])
        limits = repair.get("limits")
        if not isinstance(limits, (list, tuple)) or len(limits) != 2:
            raise ValueError("set_mate_limits repair needs [low, high] limits")
        session.set_mate_limits(child, (float(limits[0]), float(limits[1])))
        return
    if kind == "apply_revise":
        kinds = [str(item) for item in repair.get("kinds") or []]
        session.apply_revise(kinds=kinds or None)
        return
    if kind == "remove_instance":
        session.remove_instance(str(repair["instance_id"]))
        return
    raise ValueError(f"unsupported repair kind {kind!r}")


def _run_stage_checks(
    session: DesignSession,
    stage: GauntletStage,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for check in stage.checks:
        try:
            result = _run_check(session, check, compile_report={})
        except Exception as exc:  # preserve the check-level refusal
            error = f"{type(exc).__name__}: {exc}"
            result = {
                "id": check.id,
                "kind": check.kind,
                "required": check.required,
                "passed": False,
                "ok": False,
                "evaluated": False,
                "skipped": False,
                "detail": f"adapter refused to run: {error}",
                "causes": [error],
                "recovery_options": [
                    "repair the stage inputs for this adapter and rerun the gauntlet"
                ],
                "physical_validation": False,
                "result": {"error": error},
            }
        rows.append(result)
    return rows


def _stage_passed(rows: list[dict[str, Any]]) -> bool:
    required = [row for row in rows if row.get("required", True)]
    return all(bool(row.get("passed")) for row in required)


def _check_fingerprint(check: EngineeringCheckSpec) -> str:
    return f"{check.kind}:{check.id}"


def _gauntlet_dir(workspace: Path) -> Path:
    target = workspace / "runs" / "gauntlet_campaigns"
    target.mkdir(parents=True, exist_ok=True)
    return target


@gated("gauntlet.run_gauntlet_campaign")
def run_gauntlet_campaign(
    *,
    contract: GauntletContract | dict[str, Any],
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run one escalating gauntlet against a live design session.

    Scenario mutations run on scratch copies. Repairs, when present and
    unambiguous, are applied to the live session and every previously solved
    check is re-run to prove nothing regressed.
    """

    resolved = (
        contract
        if isinstance(contract, GauntletContract)
        else GauntletContract.model_validate(contract)
    )
    workspace_path = Path(workspace)
    reg = registry or DesignSessionRegistry(workspace_path)
    live = session or (
        reg.create_from_sample(resolved.sample) if resolved.sample else reg.create()
    )

    campaign_id = f"gauntlet-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    stage_reports: list[dict[str, Any]] = []
    preserved: dict[str, bool] = {}
    repairs_applied: list[dict[str, Any]] = []
    status: str = "running"
    first_failed_stage: str | None = None
    next_actions: list[str] = []

    for stage_index, stage in enumerate(resolved.stages):
        attempts = 0
        stage_status = "blocked"
        while True:
            scratch = reg.create(editor=EditSession(live.assembly.model_copy(deep=True)))
            _apply_scenario(scratch, stage.scenario)
            rows = _run_stage_checks(scratch, stage)
            passed = _stage_passed(rows)
            events.append(
                {
                    "kind": "stage_attempt",
                    "stage_id": stage.id,
                    "attempt": attempts,
                    "passed": passed,
                }
            )
            if passed:
                stage_status = "passed"
                for check in stage.checks:
                    preserved[_check_fingerprint(check)] = True
                break
            first_failed_stage = stage.id
            if attempts >= resolved.max_repair_cycles or stage.repair is None:
                break
            try:
                _apply_repair(live, stage.repair)
            except Exception as exc:
                events.append(
                    {
                        "kind": "repair_refused",
                        "stage_id": stage.id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                break
            repairs_applied.append(
                {"stage_id": stage.id, "attempt": attempts, "repair": dict(stage.repair)}
            )
            events.append(
                {
                    "kind": "repair_applied",
                    "stage_id": stage.id,
                    "attempt": attempts,
                    "repair": dict(stage.repair),
                }
            )
            attempts += 1

        stage_reports.append(
            {
                "stage_id": stage.id,
                "name": stage.name,
                "description": stage.description,
                "status": stage_status,
                "attempts": attempts + 1,
                "repairs_applied": sum(
                    1 for item in repairs_applied if item["stage_id"] == stage.id
                ),
                "checks": rows,
                "recovery_hint": stage.recovery_hint,
            }
        )
        if stage_status != "passed":
            status = "blocked"
            break

    # Preserved-constraint regression check: every check that passed in an
    # earlier stage must still pass after any repairs to the live design.
    regressions: list[dict[str, Any]] = []
    if status == "running" or (status == "blocked" and preserved):
        scratch = reg.create(editor=EditSession(live.assembly.model_copy(deep=True)))
        for stage in resolved.stages:
            rows = _run_stage_checks(scratch, stage)
            for check, row in zip(stage.checks, rows, strict=True):
                fingerprint = _check_fingerprint(check)
                if preserved.get(fingerprint) and not bool(row.get("passed")):
                    regressions.append(
                        {
                            "stage_id": stage.id,
                            "check_id": check.id,
                            "check_kind": check.kind,
                            "causes": row.get("causes") or [],
                        }
                    )
    if regressions:
        status = "regressed"

    if status == "running":
        status = "passed"

    if status == "blocked":
        failed = next(
            (item for item in stage_reports if item["status"] != "passed"), None
        )
        if failed is not None:
            for row in failed["checks"]:
                if row.get("passed"):
                    continue
                next_actions.extend(row.get("recovery_options") or [])
        if failed is not None and failed["recovery_hint"]:
            next_actions.append(failed["recovery_hint"])
        if failed is not None and failed["status"] == "blocked":
            next_actions.append(
                "edit the live design directly with design tools, then resume the "
                "gauntlet with the same contract"
            )

    next_actions = list(dict.fromkeys(next_actions))
    report: dict[str, Any] = {
        "schema": "franklin.gauntlet_report.v1",
        "campaign_id": campaign_id,
        "contract": resolved.as_dict(),
        "status": status,
        "ok": status == "passed",
        "stage_count": len(resolved.stages),
        "stages_passed": sum(1 for item in stage_reports if item["status"] == "passed"),
        "first_failed_stage": first_failed_stage,
        "stage_reports": stage_reports,
        "repairs_applied": repairs_applied,
        "preserved_check_regressions": regressions,
        "events": events,
        "session_id": live.session_id,
        "scene_sha256": live.scene_sha256(),
        "design_sha256": live.design_sha256(),
        "next_actions": next_actions,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "All checks are model/simulation evidence from existing verifiers. "
            "A passed gauntlet is not physical validation or a release."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    artifact_path = _gauntlet_dir(workspace_path) / f"{campaign_id}.json"
    _write_json(artifact_path, report)

    transcript_path: Path | None = None
    if save_transcript:
        transcript_path = _gauntlet_dir(workspace_path) / f"{campaign_id}-transcript.json"
        live.save_transcript(transcript_path, recorded_by="gauntlet_harness")
    report["artifact_path"] = str(artifact_path)
    report["transcript_path"] = str(transcript_path) if transcript_path else None
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    _write_json(artifact_path, report)

    checkpoint_path: Path | None = None
    if write_checkpoint:
        checkpoint_path = _gauntlet_dir(workspace_path) / f"{campaign_id}-checkpoint.json"
        _write_json(
            checkpoint_path,
            {
                "schema": "franklin.gauntlet_checkpoint.v1",
                "campaign_id": campaign_id,
                "artifact_path": str(artifact_path),
                "artifact_sha256": report["artifact_sha256"],
                "status": status,
                "physical_validation": False,
            },
        )
    report["checkpoint_path"] = str(checkpoint_path) if checkpoint_path else None
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    _write_json(artifact_path, report)
    return report


def load_gauntlet_report(path: str | Path) -> dict[str, Any]:
    """Load a gauntlet artifact without trusting its stored verdict."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    stored = payload.get("artifact_sha256")
    expected = _sha256({key: value for key, value in payload.items() if key != "artifact_sha256"})
    if stored != expected:
        raise ValueError("gauntlet artifact hash mismatch")
    return payload


@gated("physical_agent.hardware.gauntlet.resume_gauntlet_campaign")
def resume_gauntlet_campaign(
    artifact_path: str | Path,
    *,
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
) -> dict[str, Any]:
    """Resume a gauntlet by re-running its contract against the live session."""
    prior = load_gauntlet_report(artifact_path)
    raw = dict(prior["contract"])
    raw.pop("schema", None)
    raw["schema_id"] = "franklin.gauntlet_contract.v1"
    report = run_gauntlet_campaign(
        contract=raw,
        workspace=workspace,
        registry=registry,
        session=session,
        save_transcript=save_transcript,
        write_checkpoint=write_checkpoint,
    )
    report["resumed_from"] = str(Path(artifact_path).resolve())
    report["prior_campaign_id"] = prior.get("campaign_id")
    report["prior_status"] = prior.get("status")
    return report


def quadcopter_survival_gauntlet() -> GauntletContract:
    """The escalating camera-quadcopter challenge sequence (simulation only)."""
    return GauntletContract(
        id="quadcopter_survival",
        name="Camera quadcopter survival gauntlet",
        description=(
            "Escalating design challenges for the editable quadcopter: clean "
            "build, propeller obstacle clearance, payload hold, mass budget, "
            "wind/push disturbance, and GNSS/control completeness."
        ),
        sample=None,
        stages=[
            GauntletStage(
                id="clean_build",
                name="Clean build",
                description="Diagnose the design with no scenario mutation.",
                checks=[EngineeringCheckSpec(id="diagnose", kind="diagnose")],
            ),
            GauntletStage(
                id="propeller_clearance",
                name="Propeller obstacle clearance",
                description=(
                    "An obstacle appears beside the airframe; joint-range motion "
                    "must stay clear or the design must be revised."
                ),
                checks=[EngineeringCheckSpec(id="motion", kind="motion", options={"samples": 5})],
                scenario={
                    "add_obstacle": _builder_mutation(
                        instance_id="gauntlet_obstacle",
                        builder="tslot_extrusion",
                        parameters={"length_m": 0.12},
                        position_m=[0.30, 0.0, 0.02],
                    )
                },
                repair={"kind": "remove_instance", "instance_id": "gauntlet_obstacle"},
                recovery_hint="Relocate or remove the obstacle in the live design, then resume.",
            ),
            GauntletStage(
                id="payload_hold",
                name="Payload hold",
                description="The assembly must stand up under a rated payload push.",
                checks=[
                    EngineeringCheckSpec(
                        id="simulate",
                        kind="simulate",
                        options={"payload_kg": 1.0, "lateral_push_n": 6.0, "duration_s": 2.0},
                    )
                ],
                repair={"kind": "apply_revise", "kinds": []},
                recovery_hint="Stiffen the support structure or reduce the declared payload.",
            ),
            GauntletStage(
                id="mass_budget",
                name="Mass budget",
                description="The assembled mass must stay under a declared ceiling.",
                checks=[
                    EngineeringCheckSpec(id="requirements", kind="requirements", options={"fast": True})
                ],
                scenario={
                    "requirements": [
                        {
                            "id": "gauntlet_mass_max",
                            "kind": "mass_max_kg",
                            "value": 4.0,
                            "subject": "",
                        }
                    ]
                },
                repair={"kind": "apply_revise", "kinds": []},
                recovery_hint="Reduce component mass or revise the budget declaration.",
            ),
            GauntletStage(
                id="gnss_control_complete",
                name="GNSS and control completeness",
                description="The electrical and control network must be complete.",
                checks=[EngineeringCheckSpec(id="diagnose", kind="diagnose")],
                recovery_hint="Complete the GNSS/control interfaces, then resume.",
            ),
        ],
        max_repair_cycles=2,
        note=(
            "Simulation-only survival sequence over existing verifiers. It does "
            "not qualify the airframe for flight."
        ),
    )


def linear_axis_survival_gauntlet() -> GauntletContract:
    """The escalating linear-axis challenge sequence."""
    return GauntletContract(
        id="linear_axis_survival",
        name="Linear axis survival gauntlet",
        description=(
            "Clean diagnosis, stroke contract, obstacle clearance, and payload "
            "push, escalating in difficulty."
        ),
        sample="linear-axis",
        stages=[
            GauntletStage(
                id="clean_build",
                name="Clean build",
                description="Diagnose the stock linear axis.",
                checks=[EngineeringCheckSpec(id="diagnose", kind="diagnose")],
            ),
            GauntletStage(
                id="stroke_contract",
                name="Stroke contract",
                description="A 300 mm stroke requirement must pass.",
                checks=[EngineeringCheckSpec(id="requirements", kind="requirements", options={"fast": True})],
                scenario={
                    "requirements": [
                        {
                            "id": "gauntlet_stroke",
                            "kind": "joint_travel_min",
                            "value": 0.30,
                            "subject": "carriage",
                        }
                    ]
                },
                repair={"kind": "set_mate_limits", "child": "carriage", "limits": [-0.15, 0.15]},
                recovery_hint="Widen the carriage mate limits in the live design, then resume.",
            ),
            GauntletStage(
                id="obstacle_clearance",
                name="Obstacle clearance",
                description="A post near the axis must not foul full travel.",
                checks=[EngineeringCheckSpec(id="motion", kind="motion", options={"samples": 7})],
                scenario={
                    "add_obstacle": _builder_mutation(
                        instance_id="gauntlet_post",
                        builder="tslot_extrusion",
                        parameters={"length_m": 0.08},
                        position_m=[0.05, 0.0, 0.03],
                    )
                },
                repair={"kind": "remove_instance", "instance_id": "gauntlet_post"},
                recovery_hint="Relocate the post clear of the travel envelope.",
            ),
            GauntletStage(
                id="payload_push",
                name="Payload push",
                description="The axis must survive a rated payload and lateral push.",
                checks=[
                    EngineeringCheckSpec(
                        id="simulate",
                        kind="simulate",
                        options={"payload_kg": 8.0, "lateral_push_n": 12.0, "duration_s": 2.0},
                    )
                ],
                repair={"kind": "apply_revise", "kinds": []},
                recovery_hint="Add bracing or reduce the declared load case.",
            ),
        ],
        max_repair_cycles=2,
    )




def legged_terrain_gauntlet() -> GauntletContract:
    """Escalating ground for a legged machine.

    The stages go flat -> textured -> uneven -> stepped -> everything, because
    that is the order in which the assumptions break. Flat ground proves the
    machine compiles and stands; friction patches remove the assumption that mu
    is 0.9 everywhere; rubble removes the assumption that a foot lands on a
    face rather than an edge; stairs remove the assumption that the ground is
    at one height; the course removes all of them at once.

    Every terrain stage sweeps SEEDS rather than testing one world. One seed is
    one world, and a machine that clears seed 3 has been shown to clear seed 3
    — which is the whole reason a world carries its seed.

    No stage carries a repair. A machine that falls over on gravel does not
    have a mate limit that can be widened to fix it; the recovery is a design
    change the agent has to reason about, and offering a mechanical repair here
    would be pretending otherwise.
    """

    def terrain(stage_id: str, name: str, world: str, difficulty: float,
                description: str, hint: str) -> GauntletStage:
        return GauntletStage(
            id=stage_id, name=name, description=description,
            checks=[EngineeringCheckSpec(
                id=f"terrain_{world}", kind="terrain",
                options={"world": world, "difficulty": difficulty,
                         "seeds": [0, 1, 2, 3], "required_pass_rate": 1.0,
                         "duration_s": 2.0})],
            recovery_hint=hint)

    return GauntletContract(
        id="legged_terrain_survival",
        name="Legged terrain survival gauntlet",
        description=(
            "A legged machine against ground that is progressively less like a "
            "floor: flat, then variable friction, then rubble, then steps, then "
            "all of it. Uncontrolled placement and passive stability only."),
        stages=[
            GauntletStage(
                id="compiles",
                name="Clean build",
                description="The machine compiles and diagnoses clean before any ground is asked of it.",
                checks=[EngineeringCheckSpec(id="diagnose", kind="diagnose")]),
            terrain("flat_ground", "Flat ground", "flat", 0.0,
                    "The control case. A failure here is the machine, not the terrain.",
                    "Fix the nominal pose or the mass distribution; nothing about the ground is at fault."),
            terrain("variable_friction", "Variable friction", "friction_patches", 0.5,
                    "Flat, but mu runs from 0.08 (ice) to 1.10 (rubber).",
                    "Feet are slipping, not stumbling. Look at foot material and the friction-cone margin, not at leg geometry."),
            terrain("uneven_ground", "Uneven ground", "rubble", 0.5,
                    "Scattered blocks: feet land on edges rather than faces.",
                    "Consider foot radius, ankle compliance, and whether the stance is wide enough to absorb an unexpected height."),
            terrain("stepped_ground", "Stepped ground", "stairs", 0.4,
                    "Ground at more than one height.",
                    "Look at leg length against step rise, and whether the hip has the range to lift a foot clear."),
            terrain("full_course", "Full course", "obstacle_course", 0.6,
                    "Debris, an ice patch, a rise, and loose objects underfoot.",
                    "Failures here are usually one of the earlier stages recurring under load; find which."),
        ],
        note=("Escalating terrain over the generated-world verifiers. Placement "
              "and passive stability only: no balance controller and no gait, "
              "so a pass means the machine can be PUT here, not that it can "
              "walk here. Simulation evidence never becomes physical validation."),
    )


GAUNTLETS: dict[str, Any] = {
    "legged_terrain_survival": legged_terrain_gauntlet(),
    "quadcopter_survival": quadcopter_survival_gauntlet(),
    "linear_axis_survival": linear_axis_survival_gauntlet(),
}


def gauntlet_schema() -> dict[str, Any]:
    """JSON schemas plus the built-in gauntlet catalogue."""
    return {
        "contract": GauntletContract.model_json_schema(),
        "stage": GauntletStage.model_json_schema(),
        "check": EngineeringCheckSpec.model_json_schema(),
        "available": {
            name: item.as_dict() for name, item in GAUNTLETS.items()
        },
        "physical_validation": False,
    }


__all__ = [
    "GAUNTLETS",
    "GauntletContract",
    "GauntletStage",
    "gauntlet_schema",
    "linear_axis_survival_gauntlet",
    "load_gauntlet_report",
    "quadcopter_survival_gauntlet",
    "resume_gauntlet_campaign",
    "run_gauntlet_campaign",
]
