"""Design-campaign agent harness: goals, staged playbooks, budgeted revise.

Franklin already has tools and verifiers. This module is the director: a named
goal contract, hard stages with tool allowlists, checkpoint/resume, and a
budgeted fail→revise loop. Agents still propose; verifiers decide. Requirements
are never weakened. ``physical_validation`` stays false.

MVP auto-executes only unambiguous steps (open sample, set requirements,
diagnose, ``apply_revise`` for ``joint_travel_min``, re-verify, checkpoint).
Freeform place/mate/remove stays plan-only for the agent.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .design_session import DesignSession, DesignSessionRegistry
from .requirements import Requirement, get_requirements

CampaignStatus = Literal[
    "passed",
    "failed",
    "blocked",
    "budget_exhausted",
    "running",
]

VerifierName = Literal[
    "diagnose_design",
    "check_requirements",
    "check_motion",
    "plan_revise",
    "inspect_system_graph",
    "aerial_design",
    "check_electrical",
    "check_interference",
    "check_part_citations",
    "check_fabrication_readiness",
]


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


def _get_path(payload: Any, path: str) -> Any:
    """Resolve a dotted path; ``a.b`` walks dicts."""

    current: Any = payload
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(current, dict):
            current = current.get(part)
        else:
            return None
    return current


def _compare(actual: Any, comparator: str, expected: Any) -> bool:
    if comparator == "==":
        return actual == expected
    if comparator == "!=":
        return actual != expected
    if comparator == "is_true":
        return bool(actual) is True
    if comparator == "is_false":
        return bool(actual) is False
    if comparator == "empty":
        return not actual
    if comparator == "contains":
        return expected in (actual or [])
    try:
        left = float(actual)
        right = float(expected)
    except (TypeError, ValueError):
        return False
    if comparator == "<":
        return left < right
    if comparator == "<=":
        return left <= right
    if comparator == ">":
        return left > right
    if comparator == ">=":
        return left >= right
    raise ValueError(f"unknown comparator {comparator!r}")


class GoalPredicate(BaseModel):
    """One success/stop check against a verifier payload."""

    model_config = ConfigDict(extra="forbid")

    id: str
    verifier: VerifierName
    path: str = "ok"
    comparator: str = "is_true"
    expected: Any = True
    required: bool = True

    @gated("physical_agent.hardware.design_campaign.GoalPredicate.evaluate")
    def evaluate(self, results: dict[str, Any]) -> dict[str, Any]:
        payload = results.get(self.verifier)
        if payload is None:
            return {
                "id": self.id,
                "passed": False,
                "detail": f"verifier {self.verifier!r} not run",
                "required": self.required,
            }
        actual = _get_path(payload, self.path)
        passed = _compare(actual, self.comparator, self.expected)
        return {
            "id": self.id,
            "passed": passed,
            "required": self.required,
            "verifier": self.verifier,
            "path": self.path,
            "actual": actual,
            "expected": self.expected,
            "comparator": self.comparator,
        }


class GoalContract(BaseModel):
    """Named campaign outcome. Compiles to ``set_requirements`` + predicates."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.design_goal_contract.v1"
    id: str
    name: str
    seed: int = 0
    sample: str | None = None
    #: Builder path: stroke revise, aerial compile, or citation-gated guidelines.
    builder: Literal[
        "stroke_revise", "aerial_multirotor", "engineering_guidelines"
    ] = "stroke_revise"
    #: AerialRequirement fields when builder=aerial_multirotor.
    aerial_requirement: dict[str, Any] = Field(default_factory=dict)
    #: Persist the finished assembly under designs/<id>.json when set.
    save_document_id: str | None = None
    #: Write a local shop zip under the campaign workspace.
    emit_shop_package: bool = False
    #: Explicit requirement records (preferred when known).
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    #: Or derive a joint_travel_min from live geometry at open time.
    stroke_subject: str | None = None
    stroke_delta: float | None = None
    stroke_absolute: float | None = None
    success_predicates: list[GoalPredicate] = Field(default_factory=list)
    #: Evidence stage the finished design must reach. ``None`` grades nothing.
    #: A campaign that verifies a design's *behaviour* without asking what its
    #: numbers rest on can pass on estimates end to end, which is the failure
    #: the maturity ladder exists to name.
    maturity_stage: Literal["concept", "detailed", "release"] | None = None
    max_revise_cycles: int = 3
    include_motion: bool = True
    note: str = (
        "Goal contract for the design campaign harness. Verifiers decide; "
        "requirements are never weakened."
    )
    physical_validation: bool = False

    @model_validator(mode="after")
    def _check_policy(self) -> GoalContract:
        if self.physical_validation:
            raise ValueError("goal contracts cannot claim physical_validation=True")
        if self.max_revise_cycles < 0:
            raise ValueError("max_revise_cycles must be non-negative")
        if self.stroke_delta is not None and self.stroke_delta <= 0:
            raise ValueError("stroke_delta must be positive")
        if self.stroke_absolute is not None and self.stroke_absolute <= 0:
            raise ValueError("stroke_absolute must be positive")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


class CampaignStage(BaseModel):
    """One hard stage with tool allowlists."""

    model_config = ConfigDict(extra="forbid")

    name: str
    purpose: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    auto_execute: list[str] = Field(default_factory=list)
    plan_only_tools: list[str] = Field(default_factory=list)
    max_iterations: int = 1
    stop_on_ok: bool = True


class StagePlaybook(BaseModel):
    """Ordered stages for a campaign."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.design_stage_playbook.v1"
    id: str
    name: str = ""
    stages: list[CampaignStage] = Field(default_factory=list)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


#: Tools the MVP may auto-run. Everything else is plan-only for the agent.
AUTO_TOOLS = frozenset(
    {
        "set_requirements",
        "check_requirements",
        "diagnose_design",
        "plan_revise",
        "apply_revise",
        "check_motion",
        "inspect_system_graph",
        "save_design_transcript",
        "design_aerial_vehicle",
        "build_aerial_assembly",
        "check_electrical",
        "check_interference",
        "save_design",
        "seed_citations_from_catalogue",
        "attach_part_citation",
        "check_part_citations",
        "list_engineering_guidelines",
        "export_assembly_build_package",
    }
)

PLAN_ONLY_TOOLS = frozenset(
    {
        "add_part",
        "place_instance",
        "mate_parts",
        "remove_instance",
        "unmate_part",
        "import_geometry",
        "set_structural_waiver",
    }
)


def stroke_revise_playbook(*, max_revise_cycles: int = 3) -> StagePlaybook:
    """Default fail→revise playbook for joint_travel contracts."""

    return StagePlaybook(
        id="stroke_revise_v1",
        name="Stroke revise (diagnose → apply_revise → verify)",
        stages=[
            CampaignStage(
                name="declare_contract",
                purpose="Stamp the goal requirements (never weaken later)",
                allowed_tools=["set_requirements"],
                auto_execute=["set_requirements"],
            ),
            CampaignStage(
                name="diagnose",
                purpose="Measure open failures before editing",
                allowed_tools=[
                    "check_requirements",
                    "diagnose_design",
                    "plan_revise",
                    "inspect_system_graph",
                ],
                auto_execute=[
                    "check_requirements",
                    "diagnose_design",
                    "plan_revise",
                ],
            ),
            CampaignStage(
                name="safe_revise",
                purpose="Budgeted apply_revise for unambiguous travel / reach / length",
                allowed_tools=["apply_revise", "set_mate_limits", "diagnose_design"],
                auto_execute=["apply_revise"],
                plan_only_tools=sorted(PLAN_ONLY_TOOLS),
                max_iterations=max_revise_cycles,
                stop_on_ok=True,
            ),
            CampaignStage(
                name="verify",
                purpose="Re-check contract; motion when requested",
                allowed_tools=[
                    "diagnose_design",
                    "check_requirements",
                    "check_motion",
                    "inspect_system_graph",
                ],
                auto_execute=[
                    "diagnose_design",
                    "check_requirements",
                    "check_motion",
                ],
            ),
            CampaignStage(
                name="persist",
                purpose="Checkpoint + optional transcript under allowlisted roots",
                allowed_tools=["save_design_transcript"],
                auto_execute=["save_design_transcript"],
            ),
        ],
        note=(
            "Auto-executes only unambiguous revise (joint travel, prismatic "
            "reach, free length_m). Place/mate/remove remain plan-only — the "
            "agent must edit, then resume."
        ),
    )


def engineering_guidelines_playbook() -> StagePlaybook:
    """General harness: seed real sources → citation gate → verify.

    Agents must attach datasheet/standard/journal cites for any gap. Journal
    DOIs require a retrieved content hash — inventing locators fails the gate.
    """

    return StagePlaybook(
        id="engineering_guidelines_v1",
        name="Engineering guidelines (cite sources → verify)",
        stages=[
            CampaignStage(
                name="seed_citations",
                purpose="Stamp cites from grounded source_urls / PartSpec.standard",
                allowed_tools=[
                    "seed_citations_from_catalogue",
                    "list_engineering_guidelines",
                ],
                auto_execute=["seed_citations_from_catalogue"],
            ),
            CampaignStage(
                name="citation_gate",
                purpose="Every procured part must have an acceptable published cite",
                allowed_tools=[
                    "check_part_citations",
                    "attach_part_citation",
                    "seed_citations_from_catalogue",
                ],
                auto_execute=["check_part_citations"],
                plan_only_tools=["attach_part_citation"],
                max_iterations=1,
                stop_on_ok=True,
            ),
            CampaignStage(
                name="verify",
                purpose="Re-check citations; diagnose when the sample has contracts",
                allowed_tools=[
                    "check_part_citations",
                    "diagnose_design",
                    "check_requirements",
                ],
                auto_execute=["check_part_citations", "diagnose_design"],
            ),
            CampaignStage(
                name="persist",
                purpose="Checkpoint + optional transcript / document save",
                allowed_tools=["save_design", "save_design_transcript"],
                auto_execute=["save_design_transcript"],
            ),
        ],
        note=(
            "General engineering-guidelines director. Auto-seeds only grounded "
            "URLs and published standard strings. attach_part_citation is "
            "plan-only for the agent when gaps remain — never invent DOIs."
        ),
    )


def aerial_multirotor_playbook() -> StagePlaybook:
    """Compile a grounded multirotor (frame, propulsion, avionics, nets)."""

    return StagePlaybook(
        id="aerial_multirotor_v1",
        name="Aerial multirotor (size → build → electrical → verify → save)",
        stages=[
            CampaignStage(
                name="size_and_build",
                purpose="Grounded catalogue sizing + assembly build with avionics nets",
                allowed_tools=["design_aerial_vehicle", "build_aerial_assembly"],
                auto_execute=["design_aerial_vehicle", "build_aerial_assembly"],
            ),
            CampaignStage(
                name="declare_contract",
                purpose="Stamp Franklin requirements derived from the sizing report",
                allowed_tools=["set_requirements"],
                auto_execute=["set_requirements"],
            ),
            CampaignStage(
                name="verify",
                purpose="Electrical, interference, diagnose, requirements",
                allowed_tools=[
                    "check_electrical",
                    "check_interference",
                    "diagnose_design",
                    "check_requirements",
                ],
                auto_execute=[
                    "check_electrical",
                    "check_interference",
                    "diagnose_design",
                    "check_requirements",
                ],
            ),
            CampaignStage(
                name="citation_gate",
                purpose="Seed grounded source_urls; every procured SKU must be cited",
                allowed_tools=[
                    "seed_citations_from_catalogue",
                    "check_part_citations",
                    "attach_part_citation",
                ],
                auto_execute=[
                    "seed_citations_from_catalogue",
                    "check_part_citations",
                ],
                plan_only_tools=["attach_part_citation"],
            ),
            CampaignStage(
                name="persist",
                purpose="Save design document + campaign checkpoint",
                allowed_tools=["save_design", "save_design_transcript"],
                auto_execute=["save_design", "save_design_transcript"],
            ),
        ],
        note=(
            "Preliminary aerial design + engineering citation gate. "
            "Qualification stays provisional; physical_validation stays false. "
            "No airworthiness claim. Procured SKUs must cite grounded URLs."
        ),
    )


def builtin_goal_contracts() -> dict[str, GoalContract]:
    """Named goals an agent can invoke without inventing a contract."""

    return {
        "engineering_cited_design": GoalContract(
            id="engineering_cited_design",
            name="Cited engineering design (guidelines gate)",
            builder="engineering_guidelines",
            sample="linear-axis",
            max_revise_cycles=0,
            include_motion=False,
            success_predicates=[
                GoalPredicate(
                    id="citations_ok",
                    verifier="check_part_citations",
                    path="ok",
                ),
            ],
            note=(
                "General engineering-guidelines campaign. Seeds citations from "
                "grounded source_urls and PartSpec.standard, then fails closed "
                "if any procured part lacks an acceptable cite. Journal DOIs "
                "require retrieved content_sha256 — never invent locators."
            ),
        ),
        "aerial_quadcopter_provisional": GoalContract(
            id="aerial_quadcopter_provisional",
            name="Cited provisional quadcopter (guidelines + grounded sources)",
            builder="aerial_multirotor",
            save_document_id="quadcopter_provisional",
            aerial_requirement={
                "payload_kg": 0.75,
                "endurance_s": 720.0,
                "max_wind_speed_m_s": 10.0,
                "rotor_count": 4,
                "minimum_thrust_to_weight": 2.0,
                "target_altitude_m": 2.0,
            },
            # Non-zero now that the proposer and the verifiers share a load
            # case. With `max_revise_cycles=0` the loop could not converge —
            # the sizer optimised hover current while the electrical gate
            # refused against rated peak, so iterating changed nothing.
            max_revise_cycles=3,
            include_motion=False,
            success_predicates=[
                GoalPredicate(id="aerial_ok", verifier="aerial_design"),
                # The finish line moved here. Sizing and verification produce a
                # design; this asks whether anyone could build it.
                GoalPredicate(
                    id="fab_ready",
                    verifier="check_fabrication_readiness",
                    path="fab_ready",
                ),
                GoalPredicate(
                    id="electrical_ok",
                    verifier="check_electrical",
                    path="passed",
                ),
                GoalPredicate(
                    id="interference_ok",
                    verifier="check_interference",
                    path="passed",
                ),
                GoalPredicate(id="diagnosis_ok", verifier="diagnose_design"),
                GoalPredicate(
                    id="requirements_passed",
                    verifier="check_requirements",
                    path="passed",
                ),
                GoalPredicate(
                    id="citations_ok",
                    verifier="check_part_citations",
                    path="ok",
                ),
            ],
            note=(
                "Sizes a 4-rotor craft from the grounded aerial catalogue, builds "
                "the assembly, verifies electrical/interference, seeds "
                "manufacturer source_urls onto every procured SKU via the "
                "engineering-citations gate, and saves "
                "designs/quadcopter_provisional.json. Provisional only — not "
                "airworthy. Fabricate frame/wiring are excluded from the cite "
                "gate; grounded motors/ESCs/props/battery/avionics are not."
            ),
        ),
        "stroke_revise_robot_arm": GoalContract(
            id="stroke_revise_robot_arm",
            name="Robot-arm joint travel revise",
            sample="robot-arm",
            stroke_delta=1.0,
            max_revise_cycles=3,
            include_motion=False,
            success_predicates=[
                GoalPredicate(id="diagnosis_ok", verifier="diagnose_design"),
                GoalPredicate(
                    id="requirements_passed",
                    verifier="check_requirements",
                    path="passed",
                ),
            ],
            note=(
                "Opens robot-arm, demands current revolute travel + 1.0 rad, "
                "apply_revise widens limits, then re-verifies. Motion check "
                "omitted: widened ROM can foul mid-travel and is plan-only."
            ),
        ),
        "stroke_revise_linear_axis": GoalContract(
            id="stroke_revise_linear_axis",
            name="Linear-axis stroke revise",
            sample="linear-axis",
            stroke_subject="carriage",
            stroke_delta=0.02,
            max_revise_cycles=3,
            include_motion=True,
            success_predicates=[
                GoalPredicate(id="diagnosis_ok", verifier="diagnose_design"),
                GoalPredicate(
                    id="requirements_passed",
                    verifier="check_requirements",
                    path="passed",
                ),
                GoalPredicate(
                    id="motion_ok",
                    verifier="check_motion",
                    required=False,
                ),
            ],
            note=(
                "Opens linear-axis, demands carriage travel + 20 mm, "
                "apply_revise widens prismatic limits and rebuilds the travel "
                "parameter so rail/beam follow, then re-verifies. "
                "Motion is advisory (required=False) in this MVP."
            ),
        ),
        "shop_kit_linear_axis": GoalContract(
            id="shop_kit_linear_axis",
            name="Linear-axis stroke revise + local shop kit",
            sample="linear-axis",
            stroke_subject="carriage",
            stroke_delta=0.02,
            max_revise_cycles=3,
            include_motion=True,
            emit_shop_package=True,
            success_predicates=[
                GoalPredicate(id="diagnosis_ok", verifier="diagnose_design"),
                GoalPredicate(
                    id="requirements_passed",
                    verifier="check_requirements",
                    path="passed",
                ),
                GoalPredicate(
                    id="motion_ok",
                    verifier="check_motion",
                    required=False,
                ),
            ],
            note=(
                "Same contract as stroke_revise_linear_axis, then writes a "
                "shop zip under the campaign workspace. physical_validation stays false."
            ),
        ),
    }


def list_design_goals() -> list[dict[str, Any]]:
    return [item.as_dict() for item in builtin_goal_contracts().values()]


def list_design_playbooks() -> list[dict[str, Any]]:
    from .engineering_harness import engineering_episode_playbook

    return [
        stroke_revise_playbook().as_dict(),
        engineering_guidelines_playbook().as_dict(),
        aerial_multirotor_playbook().as_dict(),
        engineering_episode_playbook(),
    ]


@gated("physical_agent.hardware.design_campaign.resolve_goal_contract")
def resolve_goal_contract(
    goal_id: str | None = None,
    contract: GoalContract | dict[str, Any] | None = None,
) -> GoalContract:
    if contract is not None:
        return (
            contract
            if isinstance(contract, GoalContract)
            else GoalContract.model_validate(contract)
        )
    if not goal_id:
        raise ValueError("provide goal_id or contract")
    goals = builtin_goal_contracts()
    if goal_id not in goals:
        raise ValueError(
            f"unknown goal {goal_id!r}; known: {sorted(goals)} "
            "or pass an explicit contract"
        )
    return goals[goal_id]


def _pick_stroke_subject(session: DesignSession, preferred: str | None) -> str:
    if preferred:
        return preferred
    for mate in session.assembly.tree_mates():
        if mate.joint == "revolute":
            return mate.child
    for mate in session.assembly.tree_mates():
        if mate.joint == "prismatic":
            return mate.child
    raise ValueError("no prismatic/revolute mate to build a stroke requirement")


def _resolve_requirements(
    session: DesignSession, contract: GoalContract
) -> list[Requirement]:
    if contract.requirements:
        return [Requirement.model_validate(item) for item in contract.requirements]

    if contract.builder == "aerial_multirotor":
        # Stamped after sizing once takeoff mass is known.
        return []
    if contract.builder == "engineering_guidelines":
        # Citation gate is the contract; Franklin Requirements optional.
        return []

    if contract.stroke_delta is None and contract.stroke_absolute is None:
        existing = get_requirements(session.assembly)
        if existing:
            return existing
        raise ValueError(
            "goal has no requirements and no stroke_delta/stroke_absolute"
        )

    subject = _pick_stroke_subject(session, contract.stroke_subject)
    mate = next(m for m in session.assembly.mates if m.child == subject)
    current = float(mate.travel)
    if contract.stroke_absolute is not None:
        target = float(contract.stroke_absolute)
    else:
        target = current + float(contract.stroke_delta or 0.0)
    return [
        Requirement(
            id="campaign_stroke",
            kind="joint_travel_min",
            value=target,
            subject=subject,
            note=(
                f"campaign harness: demand travel {target:g} "
                f"(was {current:g}); do not weaken"
            ),
        )
    ]


@gated("design_campaign.evaluate_goal_predicates")
def evaluate_goal_predicates(
    contract: GoalContract, results: dict[str, Any]
) -> dict[str, Any]:
    rows = [item.evaluate(results) for item in contract.success_predicates]
    required_fail = [row for row in rows if row["required"] and not row["passed"]]
    return {
        "ok": not required_fail,
        "results": rows,
        "failed_ids": [row["id"] for row in required_fail],
    }


class CampaignCheckpoint(BaseModel):
    """Resumable campaign state (hashed). Prefer replay over trusting a live PID."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.design_campaign_checkpoint.v1"
    campaign_id: str
    contract: dict[str, Any] = Field(default_factory=dict)
    playbook_id: str
    session_id: str
    sample: str | None = None
    stage_index: int = 0
    stage_name: str = ""
    iteration: int = 0
    revise_cycles: int = 0
    status: CampaignStatus = "running"
    scene_sha256: str = ""
    design_sha256: str = ""
    graph_sha256: str = ""
    last_diagnosis: dict[str, Any] = Field(default_factory=dict)
    last_plan: dict[str, Any] = Field(default_factory=dict)
    next_actions: list[str] = Field(default_factory=list)
    verifier_results: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    artifact_sha256: str = ""
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        self.artifact_sha256 = payload["artifact_sha256"]
        return payload


def _checkpoint_dir(workspace: Path) -> Path:
    target = workspace / "runs" / "design_campaigns"
    target.mkdir(parents=True, exist_ok=True)
    return target


@gated("design_campaign.write_campaign_checkpoint")
def write_campaign_checkpoint(
    checkpoint: CampaignCheckpoint, workspace: Path
) -> Path:
    payload = checkpoint.as_dict()
    path = _checkpoint_dir(workspace) / f"{checkpoint.campaign_id}.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def load_campaign_checkpoint(path: str | Path) -> CampaignCheckpoint:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw.pop("schema", None)
    if "schema_id" not in raw:
        raw["schema_id"] = "franklin.design_campaign_checkpoint.v1"
    return CampaignCheckpoint.model_validate(raw)


def _blocked_next_actions(plan: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    for step in plan.get("steps") or []:
        if step.get("auto_applicable"):
            continue
        kind = step.get("requirement_kind")
        subject = step.get("subject") or ""
        actions.append(
            f"plan-only: fix {kind} on {subject or 'assembly'} via design tools "
            f"(not apply_revise); then resume_design_campaign"
        )
        for hint in step.get("actions") or []:
            actions.append(str(hint))
    if not actions:
        actions.append(
            "read plan_revise / diagnose_design recovery_options; "
            "edit design without weakening requirements; resume"
        )
    seen: set[str] = set()
    out: list[str] = []
    for item in actions:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _compact_verifier_results(results: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    keep = (
        "ok",
        "passed",
        "needs_revise",
        "closed",
        "failed_count",
        "skipped",
        "path",
        "ids",
        "count",
    )
    for key, value in results.items():
        if not isinstance(value, dict):
            compact[key] = value
            continue
        compact[key] = {k: value[k] for k in keep if k in value}
        if "open_failures" in value and isinstance(value["open_failures"], list):
            compact[key]["open_failure_ids"] = [
                row.get("id") for row in value["open_failures"] if isinstance(row, dict)
            ]
    return compact


def _run_aerial_multirotor_campaign(
    *,
    live: DesignSession,
    resolved: GoalContract,
    book: StagePlaybook,
    workspace_path: Path,
    save_transcript: bool,
    write_checkpoint: bool,
) -> dict[str, Any]:
    """Size, build, verify, and optionally save a grounded multirotor."""

    from physical_agent.hardware.aerial import (
        AerialRequirement,
        build_aerial_assembly,
        design_multirotor,
    )
    from physical_agent.hardware.analysis import check_interference
    from physical_agent.hardware.electrical import analyse_electrical
    from physical_agent.sim.aerial import (
        FlightScenario,
        analytical_wind_tunnel,
        simulate_multirotor_6dof,
    )

    campaign_id = f"campaign-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    verifier_results: dict[str, Any] = {}
    status: CampaignStatus = "running"
    next_actions: list[str] = []
    stage_name = "size_and_build"
    stage_index = 0
    document_path: str | None = None

    def _event(kind: str, **payload: Any) -> None:
        events.append({"kind": kind, **payload})

    aerial_kwargs = dict(resolved.aerial_requirement or {})
    requirement = AerialRequirement.model_validate(aerial_kwargs)
    design = design_multirotor(requirement, workspace=workspace_path)
    sizing = design.report
    assembly = build_aerial_assembly(sizing)
    live.editor.replace_assembly(assembly)
    live.sample = None
    live.document_id = resolved.save_document_id or live.document_id

    tunnel = analytical_wind_tunnel(sizing)
    flight = simulate_multirotor_6dof(
        sizing,
        scenario=FlightScenario(
            duration_s=12.0,
            target_altitude_m=float(requirement.target_altitude_m),
            mean_wind_m_s=(float(requirement.max_wind_speed_m_s), 0.0, 0.0),
            gust_standard_deviation_m_s=0.8,
            seed=int(resolved.seed or 42),
        ),
    )
    aerial_ok = bool(
        design.status == "pass"
        and sizing.selection.avionics_complete()
        and tunnel.passed
        and flight.passed
    )
    verifier_results["aerial_design"] = {
        "ok": aerial_ok,
        "status": design.status,
        "qualification": sizing.qualification,
        "avionics_complete": sizing.selection.avionics_complete(),
        "selection": {
            "battery": sizing.selection.battery.part_number,
            "motor": sizing.selection.motor.part_number,
            "esc": sizing.selection.esc.part_number,
            "propeller": sizing.selection.propeller.part_number,
            "flight_controller": (
                sizing.selection.flight_controller.part_number
                if sizing.selection.flight_controller
                else None
            ),
            "radio_receiver": (
                sizing.selection.radio_receiver.part_number
                if sizing.selection.radio_receiver
                else None
            ),
            "gnss_module": (
                sizing.selection.gnss_module.part_number
                if sizing.selection.gnss_module
                else None
            ),
            "power_module": (
                sizing.selection.power_module.part_number
                if sizing.selection.power_module
                else None
            ),
        },
        "takeoff_mass_kg": sizing.mass.takeoff_mass_kg,
        "wind_tunnel_passed": tunnel.passed,
        "flight_sim_passed": flight.passed,
        "missing_evidence": [
            item.code for item in sizing.findings if item.status == "missing"
        ],
        "airworthiness_status": "not_assessed",
    }
    _event(
        "size_and_build",
        ok=aerial_ok,
        instance_count=len(assembly.instances),
        mate_count=len(assembly.mates),
        takeoff_mass_kg=sizing.mass.takeoff_mass_kg,
    )

    # Stamp Franklin requirements from geometry checks. Mass is already
    # constrained by the aerial sizing report; do not re-bind mass_max_kg to
    # display-solid estimates that disagree with declared mass_kg.
    stage_name = "declare_contract"
    stage_index = 1
    requirements = [
        Requirement(
            id="aerial_no_interference",
            kind="no_interference",
            value=True,
            subject="assembly",
        ),
    ]
    set_result = live.set_requirements([item.as_dict() for item in requirements])
    verifier_results["set_requirements"] = {
        "ok": bool(set_result.get("ok")),
        "ids": set_result.get("ids"),
        "count": set_result.get("count"),
    }
    resolved = resolved.model_copy(
        update={"requirements": [item.as_dict() for item in requirements]}
    )
    _event(
        "declare_contract",
        requirement_ids=[item.id for item in requirements],
        values=[item.value for item in requirements],
    )

    stage_name = "verify"
    stage_index = 2
    electrical = analyse_electrical(live.editor.assembly)
    interference = check_interference(live.editor.assembly)
    verifier_results["check_electrical"] = electrical.as_dict()
    verifier_results["check_interference"] = interference.as_dict()
    diagnosis = live.diagnose_design(fast=True)
    verifier_results["diagnose_design"] = diagnosis
    req_report = live.check_requirements(fast=True)
    verifier_results["check_requirements"] = req_report
    verifier_results["check_motion"] = {
        "ok": True,
        "skipped": True,
        "detail": "aerial builder skips joint motion",
    }
    if resolved.maturity_stage:
        maturity = live.check_maturity(stage=resolved.maturity_stage)
        verifier_results["check_maturity"] = maturity
        _event(
            "maturity",
            stage=resolved.maturity_stage,
            passed=bool(maturity.get("passed")),
            gaps=int(maturity.get("gap_count") or 0),
        )
    _event(
        "verify",
        electrical=bool(electrical.passed),
        interference=bool(interference.passed),
        diagnose=bool(diagnosis.get("ok")),
        requirements=bool(req_report.get("passed")),
    )

    # Close-out. The gates below do not ask for cleverness — they ask for work
    # that was never attempted, because the campaign's finish line used to sit
    # before them. Sizing and verification produce a design; a *buildable* one
    # additionally needs its interfaces closed, geometry exported, a process
    # record, a harness, sourcing and a manufacturability screen.
    #
    # Each step is best-effort and records what it did. A step that cannot run
    # leaves its gate failing with a typed cause, which is the correct outcome:
    # the revise loop then has something specific to close, rather than the
    # campaign declaring success upstream of the question.
    stage_name = "close_out"
    stage_index = 3
    close_out: dict[str, Any] = {}
    workspace_dir = Path(workspace_path)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    def _step(name: str, fn: Any) -> None:
        try:
            result = fn()
            close_out[name] = {
                "ok": True,
                "detail": (
                    result if isinstance(result, (str, int, float, bool))
                    else "recorded"
                ),
            }
        except Exception as exc:  # noqa: BLE001 - the gate reports the gap
            close_out[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    _step("seed_citations", live.seed_citations_from_catalogue)
    _step("supply", live.check_supply)
    _step(
        "harness",
        lambda: live.write_harness_package(str(workspace_dir / "harness")),
    )
    _step(
        "traveler",
        lambda: live.write_traveler_package(str(workspace_dir / "traveler")),
    )

    fab = live.check_fabrication_readiness()
    verifier_results["check_fabrication_readiness"] = fab
    close_out["fab_ready"] = bool(fab.get("fab_ready"))
    close_out["blocking_gates"] = [
        item.get("id")
        for item in (fab.get("gates") or [])
        if not item.get("passed")
    ]
    close_out["vacuous_gates"] = list(fab.get("vacuous_gates") or [])
    _event("close_out", **{k: v for k, v in close_out.items() if k != "detail"})

    stage_name = "citation_gate"
    stage_index = 4
    from physical_agent.hardware.engineering_citations import (
        check_part_citations,
        seed_citations_from_catalogue,
    )

    seed = seed_citations_from_catalogue(
        live.editor.assembly, asserted_by="design_campaign.aerial"
    )
    verifier_results["seed_citations_from_catalogue"] = seed
    citations = check_part_citations(live.editor.assembly)
    verifier_results["check_part_citations"] = citations
    _event(
        "citation_gate",
        ok=bool(citations.get("ok")),
        seeded=seed.get("seeded"),
        missing_count=citations.get("missing_count"),
    )
    if not citations.get("ok"):
        status = "blocked"
        next_actions = [
            "attach_part_citation for each missing procured SKU with a real "
            "manufacturer URL or standard text — never invent DOIs",
            "then resume_design_campaign",
        ]
        for item in citations.get("missing") or []:
            next_actions.append(
                f"missing cite: {item.get('instance_id')} ({item.get('part_name')})"
            )

    if status == "running":
        goal_eval = evaluate_goal_predicates(resolved, verifier_results)
        _event(
            "goal_eval",
            goal_ok=goal_eval["ok"],
            failed_ids=goal_eval["failed_ids"],
        )
        if goal_eval["ok"]:
            status = "passed"
        else:
            status = "failed"
            next_actions = [
                f"goal predicate failed: {item}" for item in goal_eval["failed_ids"]
            ]

    stage_name = "persist"
    stage_index = 5
    if status == "passed" and resolved.save_document_id:
        saved_doc = live.save(
            resolved.save_document_id,
            author="design_campaign",
        )
        document_path = saved_doc.get("path")
        verifier_results["save_design"] = saved_doc
        _event("persist_design", path=document_path, document_id=saved_doc.get("document_id"))

    transcript_path = None
    if save_transcript:
        saved = live.save_transcript(
            _checkpoint_dir(workspace_path) / f"{campaign_id}-transcript.json",
            recorded_by="design_campaign",
        )
        transcript_path = saved.get("path")
        verifier_results["save_design_transcript"] = saved
        _event("persist_transcript", path=transcript_path)

    graph_sha = str(
        (verifier_results.get("diagnose_design") or {}).get("graph_sha256") or ""
    )
    checkpoint = CampaignCheckpoint(
        campaign_id=campaign_id,
        contract=resolved.as_dict(),
        playbook_id=book.id,
        session_id=live.session_id,
        sample=resolved.sample or live.sample,
        stage_index=stage_index,
        stage_name=stage_name,
        iteration=0,
        revise_cycles=0,
        status=status,
        scene_sha256=live.scene_sha256(),
        design_sha256=live.design_sha256(),
        graph_sha256=graph_sha,
        last_diagnosis={
            "ok": (verifier_results.get("diagnose_design") or {}).get("ok"),
            "open_failure_ids": [
                row.get("id")
                for row in (
                    (verifier_results.get("diagnose_design") or {}).get(
                        "open_failures"
                    )
                    or []
                )
            ],
            "graph_sha256": graph_sha,
        },
        last_plan={"needs_revise": False, "step_count": 0},
        next_actions=next_actions,
        verifier_results=_compact_verifier_results(verifier_results),
        seed=resolved.seed,
    )
    checkpoint_path = None
    if write_checkpoint:
        checkpoint_path = str(write_campaign_checkpoint(checkpoint, workspace_path))

    live.editor.assembly.parameter_records["design_campaign"] = {
        "campaign_id": campaign_id,
        "status": status,
        "goal_id": resolved.id,
        "revise_cycles": 0,
        "checkpoint_path": checkpoint_path,
        "document_path": document_path,
        "artifact_sha256": checkpoint.as_dict()["artifact_sha256"],
    }
    if document_path and status == "passed":
        # Re-save so parameter_records include the campaign stamp.
        live.save(resolved.save_document_id or live.document_id, author="design_campaign")

    goal_eval = evaluate_goal_predicates(resolved, verifier_results)
    report = {
        "schema": "franklin.design_campaign_report.v1",
        "campaign_id": campaign_id,
        "goal_id": resolved.id,
        "playbook_id": book.id,
        "status": status,
        "ok": status == "passed",
        "session_id": live.session_id,
        "stage": stage_name,
        "stage_index": stage_index,
        "iteration": 0,
        "revise_cycles": 0,
        "max_revise_cycles": resolved.max_revise_cycles,
        "goal_results": goal_eval,
        "events": events,
        "next_actions": next_actions,
        "checkpoint_path": checkpoint_path,
        "transcript_path": transcript_path,
        "document_path": document_path,
        "document_id": resolved.save_document_id,
        "scene_sha256": live.scene_sha256(),
        "design_sha256": live.design_sha256(),
        "graph_sha256": graph_sha,
        "playbook": book.as_dict(),
        "contract": resolved.as_dict(),
        "aerial": verifier_results.get("aerial_design"),
        "citations": verifier_results.get("check_part_citations"),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Aerial multirotor campaign with engineering citation gate. "
            "Grounded catalogue sizing + assembly build + sourced SKU cites. "
            "Provisional / estimated only — not airworthy and not physically "
            "validated."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


def _run_engineering_guidelines_campaign(
    *,
    live: DesignSession,
    resolved: GoalContract,
    book: StagePlaybook,
    workspace_path: Path,
    save_transcript: bool,
    write_checkpoint: bool,
) -> dict[str, Any]:
    """Seed real part sources, gate on citations, then verify."""

    from physical_agent.hardware.engineering_citations import (
        check_part_citations,
        list_engineering_guidelines,
        seed_citations_from_catalogue,
    )

    campaign_id = f"campaign-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    verifier_results: dict[str, Any] = {}
    status: CampaignStatus = "running"
    next_actions: list[str] = []
    stage_name = "seed_citations"
    stage_index = 0
    document_path: str | None = None

    def _event(kind: str, **payload: Any) -> None:
        events.append({"kind": kind, **payload})

    seed = seed_citations_from_catalogue(
        live.editor.assembly, asserted_by="design_campaign"
    )
    verifier_results["seed_citations_from_catalogue"] = seed
    verifier_results["list_engineering_guidelines"] = {
        "ok": True,
        "guidelines": list_engineering_guidelines(),
    }
    _event(
        "seed_citations",
        seeded=seed.get("seeded"),
        skipped=seed.get("skipped"),
    )

    stage_name = "citation_gate"
    stage_index = 1
    citations = check_part_citations(live.editor.assembly)
    verifier_results["check_part_citations"] = citations
    _event(
        "citation_gate",
        ok=bool(citations.get("ok")),
        missing_count=citations.get("missing_count"),
    )
    if not citations.get("ok"):
        status = "blocked"
        next_actions = [
            "attach_part_citation for each missing instance with a real "
            "standard designation, manufacturer datasheet URL, or journal "
            "DOI/URL plus content_sha256 of a retrieved snapshot",
            "do not invent DOIs or datasheet URLs",
            "then resume_design_campaign",
        ]
        for item in citations.get("missing") or []:
            next_actions.append(
                f"missing cite: {item.get('instance_id')} "
                f"({item.get('part_name')})"
            )

    if status == "running":
        stage_name = "verify"
        stage_index = 2
        citations = check_part_citations(live.editor.assembly)
        verifier_results["check_part_citations"] = citations
        try:
            diagnosis = live.diagnose_design(fast=True)
        except Exception as exc:  # noqa: BLE001 — aerial-style req pollution etc.
            diagnosis = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "skipped": True,
            }
        verifier_results["diagnose_design"] = diagnosis
        # Citation gate is the contract; diagnosis is advisory unless the
        # goal predicates demand it.
        goal_eval = evaluate_goal_predicates(resolved, verifier_results)
        if resolved.maturity_stage:
            maturity = live.check_maturity(stage=resolved.maturity_stage)
            verifier_results["check_maturity"] = maturity
            _event(
                "maturity",
                stage=resolved.maturity_stage,
                passed=bool(maturity.get("passed")),
                gaps=int(maturity.get("gap_count") or 0),
            )
        _event(
            "verify",
            citations=bool(citations.get("ok")),
            goal_ok=goal_eval["ok"],
            failed_ids=goal_eval["failed_ids"],
        )
        if goal_eval["ok"]:
            status = "passed"
        else:
            status = "failed"
            next_actions = [
                f"goal predicate failed: {item}" for item in goal_eval["failed_ids"]
            ]

    stage_name = "persist"
    stage_index = 3
    if status == "passed" and resolved.save_document_id:
        saved_doc = live.save(
            resolved.save_document_id, author="design_campaign"
        )
        document_path = saved_doc.get("path")
        verifier_results["save_design"] = saved_doc
        _event("persist_design", path=document_path)

    transcript_path = None
    if save_transcript:
        saved = live.save_transcript(
            _checkpoint_dir(workspace_path) / f"{campaign_id}-transcript.json",
            recorded_by="design_campaign",
        )
        transcript_path = saved.get("path")
        verifier_results["save_design_transcript"] = saved
        _event("persist_transcript", path=transcript_path)

    graph_sha = str(
        (verifier_results.get("diagnose_design") or {}).get("graph_sha256") or ""
    )
    checkpoint = CampaignCheckpoint(
        campaign_id=campaign_id,
        contract=resolved.as_dict(),
        playbook_id=book.id,
        session_id=live.session_id,
        sample=resolved.sample or live.sample,
        stage_index=stage_index,
        stage_name=stage_name,
        iteration=0,
        revise_cycles=0,
        status=status,
        scene_sha256=live.scene_sha256(),
        design_sha256=live.design_sha256(),
        graph_sha256=graph_sha,
        last_diagnosis={
            "ok": (verifier_results.get("diagnose_design") or {}).get("ok"),
            "open_failure_ids": [],
            "graph_sha256": graph_sha,
        },
        last_plan={"needs_revise": status == "blocked", "step_count": 0},
        next_actions=next_actions,
        verifier_results=_compact_verifier_results(verifier_results),
        seed=resolved.seed,
    )
    checkpoint_path = None
    if write_checkpoint:
        checkpoint_path = str(write_campaign_checkpoint(checkpoint, workspace_path))

    live.editor.assembly.parameter_records["design_campaign"] = {
        "campaign_id": campaign_id,
        "status": status,
        "goal_id": resolved.id,
        "builder": "engineering_guidelines",
        "checkpoint_path": checkpoint_path,
        "artifact_sha256": checkpoint.as_dict()["artifact_sha256"],
    }

    goal_eval = evaluate_goal_predicates(resolved, verifier_results)
    report = {
        "schema": "franklin.design_campaign_report.v1",
        "campaign_id": campaign_id,
        "goal_id": resolved.id,
        "playbook_id": book.id,
        "status": status,
        "ok": status == "passed",
        "session_id": live.session_id,
        "stage": stage_name,
        "stage_index": stage_index,
        "iteration": 0,
        "revise_cycles": 0,
        "max_revise_cycles": resolved.max_revise_cycles,
        "goal_results": goal_eval,
        "events": events,
        "next_actions": next_actions,
        "checkpoint_path": checkpoint_path,
        "transcript_path": transcript_path,
        "document_path": document_path,
        "document_id": resolved.save_document_id,
        "scene_sha256": live.scene_sha256(),
        "design_sha256": live.design_sha256(),
        "graph_sha256": graph_sha,
        "playbook": book.as_dict(),
        "contract": resolved.as_dict(),
        "citations": verifier_results.get("check_part_citations"),
        "guidelines": list_engineering_guidelines(),
        "fidelity": "declared",
        "physical_validation": False,
        "note": (
            "Engineering-guidelines campaign. Parts pass only with real "
            "standard designations, grounded manufacturer URLs, or journal "
            "locators backed by retrieved content hashes. No invented DOIs."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


@gated("design_campaign.run_design_campaign")
def run_design_campaign(
    *,
    goal_id: str | None = None,
    contract: GoalContract | dict[str, Any] | None = None,
    playbook: StagePlaybook | dict[str, Any] | None = None,
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    session_id: str | None = None,
    max_revise_cycles: int | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run the staged harness to pass / block / exhaust budget.

    Preconditions: a known ``goal_id`` or explicit ``contract``; workspace
    writable under ``runs/``. Effects: mutates a design session (limits via
    ``apply_revise`` only in MVP), writes checkpoint JSON. Checks: goal
    predicates on verifier outputs. Failure: blocked (needs agent edit) or
    budget_exhausted. Recovery: follow ``next_actions``, then
    ``resume_design_campaign``.
    """

    workspace_path = Path(workspace)
    resolved = resolve_goal_contract(goal_id, contract)
    if seed is not None:
        resolved = resolved.model_copy(update={"seed": int(seed)})
    if max_revise_cycles is not None:
        resolved = resolved.model_copy(
            update={"max_revise_cycles": int(max_revise_cycles)}
        )

    if playbook is None:
        if resolved.builder == "aerial_multirotor":
            book = aerial_multirotor_playbook()
        elif resolved.builder == "engineering_guidelines":
            book = engineering_guidelines_playbook()
        else:
            book = stroke_revise_playbook(max_revise_cycles=resolved.max_revise_cycles)
    elif isinstance(playbook, StagePlaybook):
        book = playbook
    else:
        book = StagePlaybook.model_validate(playbook)

    reg = registry or DesignSessionRegistry(workspace_path)
    if session is not None:
        live = session
        reg.register(live)
    elif session_id is not None:
        live = reg.get(session_id)
    elif resolved.sample:
        live = reg.create_from_sample(resolved.sample)
    else:
        live = reg.create()

    if resolved.builder == "aerial_multirotor":
        return _run_aerial_multirotor_campaign(
            live=live,
            resolved=resolved,
            book=book,
            workspace_path=workspace_path,
            save_transcript=save_transcript,
            write_checkpoint=write_checkpoint,
        )
    if resolved.builder == "engineering_guidelines":
        return _run_engineering_guidelines_campaign(
            live=live,
            resolved=resolved,
            book=book,
            workspace_path=workspace_path,
            save_transcript=save_transcript,
            write_checkpoint=write_checkpoint,
        )

    campaign_id = f"campaign-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    verifier_results: dict[str, Any] = {}
    revise_cycles = 0
    status: CampaignStatus = "running"
    next_actions: list[str] = []
    stage_name = "declare_contract"
    stage_index = 0
    iteration = 0
    requirements = _resolve_requirements(live, resolved)
    # Freeze absolute requirements into the contract so resume does not
    # re-apply stroke_delta on already-widened travel.
    resolved = resolved.model_copy(
        update={
            "requirements": [item.as_dict() for item in requirements],
            "stroke_delta": None,
            "stroke_absolute": None,
            "stroke_subject": None,
        }
    )

    def _event(kind: str, **payload: Any) -> None:
        events.append({"kind": kind, **payload})

    # --- declare_contract ---
    set_result = live.set_requirements([item.as_dict() for item in requirements])
    verifier_results["set_requirements"] = {
        "ok": bool(set_result.get("ok")),
        "ids": set_result.get("ids"),
        "count": set_result.get("count"),
    }
    _event(
        "declare_contract",
        requirement_ids=[item.id for item in requirements],
        values=[item.value for item in requirements],
    )

    # --- diagnose ---
    stage_name = "diagnose"
    stage_index = 1
    req_report = live.check_requirements(fast=True)
    verifier_results["check_requirements"] = req_report
    diagnosis = live.diagnose_design(fast=True)
    verifier_results["diagnose_design"] = diagnosis
    plan = live.plan_revise(fast=True)
    verifier_results["plan_revise"] = plan
    _event(
        "diagnose",
        ok=bool(diagnosis.get("ok")),
        open_failures=len(diagnosis.get("open_failures") or []),
        needs_revise=bool(plan.get("needs_revise")),
    )

    # --- safe_revise (budgeted) ---
    stage_name = "safe_revise"
    stage_index = 2
    while (
        not bool(diagnosis.get("ok"))
        and revise_cycles < resolved.max_revise_cycles
        and status == "running"
    ):
        iteration = revise_cycles + 1
        auto_steps = [
            step
            for step in (plan.get("steps") or [])
            if step.get("auto_applicable")
        ]
        if not auto_steps:
            status = "blocked"
            next_actions = _blocked_next_actions(plan)
            _event(
                "blocked",
                reason="no_auto_applicable_steps",
                revise_cycles=revise_cycles,
            )
            break

        applied = live.apply_revise(fast=True, record_cycle=True)
        revise_cycles += 1
        verifier_results["apply_revise"] = applied
        _event(
            "apply_revise",
            cycle=revise_cycles,
            closed=bool(applied.get("closed")),
            actions=applied.get("actions"),
            skipped=applied.get("skipped"),
        )
        diagnosis = live.diagnose_design(fast=True)
        verifier_results["diagnose_design"] = diagnosis
        plan = live.plan_revise(fast=True)
        verifier_results["plan_revise"] = plan
        req_report = live.check_requirements(fast=True)
        verifier_results["check_requirements"] = req_report
        if bool(diagnosis.get("ok")):
            break
        if not any(
            step.get("auto_applicable") for step in (plan.get("steps") or [])
        ):
            status = "blocked"
            next_actions = _blocked_next_actions(plan)
            _event("blocked", reason="remaining_failures_plan_only")
            break
    else:
        if status == "running" and not bool(diagnosis.get("ok")) and (
            revise_cycles >= resolved.max_revise_cycles
        ):
                status = "budget_exhausted"
                next_actions = [
                    "budget exhausted: raise max_revise_cycles, or edit design "
                    "manually and resume_design_campaign",
                    *_blocked_next_actions(plan),
                ]
                _event("budget_exhausted", revise_cycles=revise_cycles)

    # --- verify ---
    if status == "running":
        stage_name = "verify"
        stage_index = 3
        diagnosis = live.diagnose_design(fast=True)
        verifier_results["diagnose_design"] = diagnosis
        req_report = live.check_requirements(fast=True)
        verifier_results["check_requirements"] = req_report
        if resolved.include_motion:
            motion = live.check_motion(samples=5)
            verifier_results["check_motion"] = motion
        else:
            verifier_results["check_motion"] = {
                "ok": True,
                "skipped": True,
                "detail": "include_motion=false",
            }
        goal_eval = evaluate_goal_predicates(resolved, verifier_results)
        if resolved.maturity_stage:
            maturity = live.check_maturity(stage=resolved.maturity_stage)
            verifier_results["check_maturity"] = maturity
            _event(
                "maturity",
                stage=resolved.maturity_stage,
                passed=bool(maturity.get("passed")),
                gaps=int(maturity.get("gap_count") or 0),
            )
        _event(
            "verify",
            goal_ok=goal_eval["ok"],
            failed_ids=goal_eval["failed_ids"],
        )
        if goal_eval["ok"]:
            status = "passed"
        else:
            status = "failed"
            next_actions = [
                f"goal predicate failed: {item}" for item in goal_eval["failed_ids"]
            ] or ["re-diagnose and revise without weakening requirements"]

    # --- persist ---
    if status == "passed":
        stage_name = "persist"
        stage_index = 4
    transcript_path = None
    if save_transcript:
        saved = live.save_transcript(
            _checkpoint_dir(workspace_path) / f"{campaign_id}-transcript.json",
            recorded_by="design_campaign",
        )
        transcript_path = saved.get("path")
        verifier_results["save_design_transcript"] = saved
        _event("persist_transcript", path=transcript_path)

    shop_package = None
    if resolved.emit_shop_package:
        from .shop_package import write_and_zip_shop_package

        pkg_dir = _checkpoint_dir(workspace_path) / f"{campaign_id}-shop"
        requirements_payload = verifier_results.get("check_requirements")
        shop_package = write_and_zip_shop_package(
            live.editor.assembly,
            pkg_dir,
            design_sha256=live.design_sha256(),
            requirements=(
                requirements_payload
                if isinstance(requirements_payload, dict)
                else None
            ),
        )
        verifier_results["export_assembly_build_package"] = shop_package
        _event(
            "emit_shop_package",
            ok=bool(shop_package.get("ok")),
            path=shop_package.get("path"),
            bytes=shop_package.get("bytes"),
            storage="local_disk",
        )

    graph_sha = str(
        (verifier_results.get("diagnose_design") or {}).get("graph_sha256") or ""
    )
    checkpoint = CampaignCheckpoint(
        campaign_id=campaign_id,
        contract=resolved.as_dict(),
        playbook_id=book.id,
        session_id=live.session_id,
        sample=resolved.sample or live.sample,
        stage_index=stage_index,
        stage_name=stage_name,
        iteration=iteration,
        revise_cycles=revise_cycles,
        status=status,
        scene_sha256=live.scene_sha256(),
        design_sha256=live.design_sha256(),
        graph_sha256=graph_sha,
        last_diagnosis={
            "ok": (verifier_results.get("diagnose_design") or {}).get("ok"),
            "open_failure_ids": [
                row.get("id")
                for row in (
                    (verifier_results.get("diagnose_design") or {}).get(
                        "open_failures"
                    )
                    or []
                )
            ],
            "graph_sha256": graph_sha,
        },
        last_plan={
            "needs_revise": (verifier_results.get("plan_revise") or {}).get(
                "needs_revise"
            ),
            "step_count": len(
                (verifier_results.get("plan_revise") or {}).get("steps") or []
            ),
        },
        next_actions=next_actions,
        verifier_results=_compact_verifier_results(verifier_results),
        seed=resolved.seed,
    )
    checkpoint_path = None
    if write_checkpoint:
        checkpoint_path = str(write_campaign_checkpoint(checkpoint, workspace_path))

    live.editor.assembly.parameter_records["design_campaign"] = {
        "campaign_id": campaign_id,
        "status": status,
        "goal_id": resolved.id,
        "revise_cycles": revise_cycles,
        "checkpoint_path": checkpoint_path,
        "artifact_sha256": checkpoint.as_dict()["artifact_sha256"],
    }

    goal_eval = evaluate_goal_predicates(resolved, verifier_results)
    report = {
        "schema": "franklin.design_campaign_report.v1",
        "campaign_id": campaign_id,
        "goal_id": resolved.id,
        "playbook_id": book.id,
        "status": status,
        "ok": status == "passed",
        "session_id": live.session_id,
        "stage": stage_name,
        "stage_index": stage_index,
        "iteration": iteration,
        "revise_cycles": revise_cycles,
        "max_revise_cycles": resolved.max_revise_cycles,
        "goal_results": goal_eval,
        "events": events,
        "next_actions": next_actions,
        "checkpoint_path": checkpoint_path,
        "transcript_path": transcript_path,
        "shop_package": shop_package,
        "scene_sha256": live.scene_sha256(),
        "design_sha256": live.design_sha256(),
        "graph_sha256": graph_sha,
        "playbook": book.as_dict(),
        "contract": resolved.as_dict(),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Campaign harness director. Auto-applied unambiguous revise "
            "(joint travel, prismatic reach, free length_m). Place/mate remain "
            "plan-only. Shop zip is local disk when emit_shop_package. "
            "Verifiers decide pass/fail."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


@gated("physical_agent.hardware.design_campaign.resume_design_campaign")
def resume_design_campaign(
    checkpoint_path: str | Path,
    *,
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
    session: DesignSession | None = None,
    save_transcript: bool = True,
    write_checkpoint: bool = True,
) -> dict[str, Any]:
    """Continue a blocked/budget-exhausted campaign after agent edits.

    Reuses the live session when ``session`` / checkpoint ``session_id`` is
    still registered; otherwise re-opens the sample and re-declares the
    frozen contract requirements from the checkpoint (never re-applies a
    stroke_delta on already-widened travel).
    """

    workspace_path = Path(workspace)
    checkpoint = load_campaign_checkpoint(checkpoint_path)
    raw_contract = dict(checkpoint.contract)
    raw_contract.pop("schema", None)
    if "schema_id" not in raw_contract:
        raw_contract["schema_id"] = "franklin.design_goal_contract.v1"
    # Prefer frozen absolute requirements from the prior run.
    raw_contract["stroke_delta"] = None
    raw_contract["stroke_absolute"] = None
    raw_contract["stroke_subject"] = None
    contract = GoalContract.model_validate(raw_contract)

    reg = registry or DesignSessionRegistry(workspace_path)
    live = session
    if live is None:
        try:
            live = reg.get(checkpoint.session_id)
        except KeyError:
            live = None
    if live is None:
        live = (
            reg.create_from_sample(checkpoint.sample)
            if checkpoint.sample
            else reg.create()
        )

    # Resume reuses the frozen absolute contract. Keep the original revise
    # budget so a zero-budget diagnose→verify pass can still succeed after
    # plan-only edits (while-loop simply does not run when already ok).
    resumed = run_design_campaign(
        contract=contract,
        workspace=workspace_path,
        registry=reg,
        session=live,
        save_transcript=save_transcript,
        write_checkpoint=write_checkpoint,
        seed=checkpoint.seed,
    )
    resumed["resumed_from"] = str(Path(checkpoint_path).resolve())
    resumed["prior_campaign_id"] = checkpoint.campaign_id
    resumed["prior_status"] = checkpoint.status
    return resumed


__all__ = [
    "AUTO_TOOLS",
    "CampaignCheckpoint",
    "CampaignStage",
    "CampaignStatus",
    "GoalContract",
    "GoalPredicate",
    "PLAN_ONLY_TOOLS",
    "StagePlaybook",
    "aerial_multirotor_playbook",
    "builtin_goal_contracts",
    "engineering_guidelines_playbook",
    "evaluate_goal_predicates",
    "list_design_goals",
    "list_design_playbooks",
    "load_campaign_checkpoint",
    "resolve_goal_contract",
    "resume_design_campaign",
    "run_design_campaign",
    "stroke_revise_playbook",
    "write_campaign_checkpoint",
]

# The general episode director lives in its own adapter module so it can be
# imported without pulling in the legacy sample-specific campaign runner.  It
# is re-exported here because ``design_campaign`` is the public harness module.
from .engineering_harness import (  # noqa: E402  (intentional public re-export)
    EngineeringCandidateSpec,
    EngineeringCheckSpec,
    EngineeringEpisodeCheckpoint,
    EngineeringEpisodeContract,
    engineering_episode_playbook,
    load_engineering_episode,
    resume_engineering_episode,
    run_engineering_campaign,
    run_engineering_episode,
)

__all__ += [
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
