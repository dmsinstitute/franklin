"""Autonomous designer: open-ended goal → FEL Core IR episode → report.

Franklin's engineering harness and aerial adapter are **backends**. The brain
of autonomy is FEL: components, relations, requirements, assumptions, and
assurance assessment. Domain projections (codesign compile, multirotor sizing)
may run when the FEL program asks for them; they never invent manufacturer SKUs
or set ``physical_validation``.

Flow
----
1. Seed a FEL ``Design`` from the goal brief (parameters + requirements +
   assumptions; optional compiler program / aerial projection hints), or
   **resume** the latest ``DesignStore`` revision for the same durable name.
2. ``elaborate`` → ``assess`` (and optional requirement binding).
3. Optionally project: ``compile_program`` for mechanism codesign, or
   ``design_multirotor`` + wind/flight for aerial — attaching only honest
   ``EvidenceRef`` levels (estimated / assumed / unresolved).
4. On unmet requirements, revise the FEL design (parameter bumps, explicit
   missing-control assumptions) and repeat within ``max_revisions``.
5. Persist compounding artifacts: ``DesignStore.save``, creative-graph ingest,
   archive blocked/provisional patterns, and promote edges only with real
   validation artifacts.
6. Optionally emit a provisional kit package (shopping list, build guide,
   STLs, aerial BOM) when a projection produced an assembly.

Keyword hints ("drone", "arm", "humanoid", "biped") only seed which FEL parts
and projections to try. They are not a closed catalogue of what can be designed.
Free-standing multi-limb goals seed via body_plan → functional_morphology.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from physical_agent.fel.checking import bind_requirement
from physical_agent.fel.model import (
    Assumption,
    CompilerProgram,
    Component,
    Design,
    EvidenceRef,
    Instance,
    Parameter,
    Port,
    Requirement,
    Value,
    assess,
    elaborate,
)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


def _slug(text: str, *, limit: int = 40) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (cleaned or "goal")[:limit]


DomainHint = Literal["aerial", "mechanism", "generic"]


class AutonomousDesignBrief(BaseModel):
    """Open-ended brief. Domain fields are optional seeds, not a template ceiling."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    domain_hint: DomainHint | None = None
    #: Optional legacy template name; treated as a soft hint only.
    template: str | None = None
    dof_min: int | None = None
    reach_m: float | None = None
    section_m: tuple[float, float] | None = None
    free_standing: bool | None = None
    #: None → domain default (True for free-standing multi-limb, False for arms).
    require_grounded_components: bool | None = None
    acceleration_rad_s2: float = 2.0
    maximum_iterations: int = 2
    #: Free-standing multi-limb seed height (body_plan); None → infer / 1.60 m.
    height_m: float | None = None
    #: Optional body_plan plan name: humanoid | biped_no_arms.
    body_plan: Literal["humanoid", "biped_no_arms"] | None = None
    # Aerial projection seeds
    payload_kg: float | None = None
    endurance_min: float | None = None
    rotor_count: Literal[1, 4, 6, 8] | None = None
    wind_m_s: float | None = None
    minimum_thrust_to_weight: float | None = None
    target_altitude_m: float | None = None
    # Loop controls
    seed: int = 0
    project_backends: bool = True
    run_simulate: bool = False
    simulate_duration_s: float = 0.2
    flight_duration_s: float = 8.0
    auto_revise: bool = True
    max_revisions: int = 1
    #: Write FEL DesignStore + creative-graph compounding artifacts after a run.
    persist_fel: bool = True
    #: Load the latest saved FEL revision for this goal/domain when present.
    resume_prior: bool = True
    #: Emit shopping list, build guide, and STL kit when an assembly exists.
    emit_kit_package: bool = True
    #: When true (default), walk claims invoke ``walk.execute_plan`` (bounded).
    #: Set false for seed/CI paths that only need morphology + hold.
    run_walk_check: bool = True

    @model_validator(mode="after")
    def _validate(self) -> AutonomousDesignBrief:
        if not self.goal.strip():
            raise ValueError("goal must be non-empty")
        if self.dof_min is not None and self.dof_min < 0:
            raise ValueError("dof_min must be non-negative")
        if self.reach_m is not None and self.reach_m <= 0:
            raise ValueError("reach_m must be positive")
        if self.height_m is not None and self.height_m <= 0.2:
            raise ValueError("height_m must be greater than 0.2 m")
        if self.max_revisions < 0:
            raise ValueError("max_revisions must be non-negative")
        if self.payload_kg is not None and self.payload_kg < 0:
            raise ValueError("payload_kg must be non-negative")
        return self


def _infer_domain(brief: AutonomousDesignBrief) -> DomainHint:
    if brief.domain_hint is not None:
        return brief.domain_hint
    text = brief.goal.lower()
    template = (brief.template or "").lower()
    if template in {"aerial", "aerial_vehicle", "drone", "multirotor"}:
        return "aerial"
    if template in {
        "serial_revolute_arm",
        "prismatic_linear_axis",
        "free_standing_stub",
        "mechanism",
        "robot",
        "humanoid",
        "biped",
        "biped_no_arms",
        "legged",
        "wheeled_base",
        "differential_drive",
        "mobile_base",
        "rotary_table",
        "indexing_table",
        "quadruped",
    }:
        return "mechanism"
    # Legged / wheeled / manipulator language wins over bare aerial substrings
    # ("quad" must not steal "quadruped").
    if _wants_free_standing_multi_limb(brief) or _wants_wheeled_base(brief) or _wants_quadruped(
        brief
    ):
        return "mechanism"
    aerial_tokens = (
        "drone",
        "quadcopter",
        "quadrotor",
        "hexacopter",
        "octocopter",
        "multirotor",
        "rotor",
        "prop",
        "aerial",
        "uav",
        "flight",
        "hover",
    )
    if any(token in text for token in aerial_tokens) or re.search(
        r"\bquad\b", text
    ):
        return "aerial"
    mechanism_tokens = (
        "arm",
        "axis",
        "gantry",
        "slide",
        "prismatic",
        "revolute",
        "manipulator",
        "joint",
        "dof",
        "mechanism",
        "robot",
        "biped",
        "quadruped",
        "legged",
        "walker",
        "humanoid",
        "android",
        "free-standing",
        "free standing",
        "freestanding",
        "multi-limb",
        "multilimb",
        "multi limb",
        "wheel",
        "wheeled",
        "mobile",
        "rover",
        "chassis",
        "diff drive",
        "differential drive",
        "diff-drive",
        "rotary",
        "indexing",
        "turntable",
        "indexer",
        "hand",
        "finger",
        "dextrous",
        "dexterous",
        "gripper",
        "grasp",
    )
    if any(token in text for token in mechanism_tokens):
        return "mechanism"
    # Default to mechanism rather than generic: any physical design goal is
    # better served by a mechanism component with DOF/reach/codesign than by
    # a stub that refuses to generate geometry.
    return "mechanism"


_WHEELED_BASE_TOKENS = (
    "wheel",
    "wheeled",
    "mobile base",
    "mobile robot",
    "rover",
    "chassis",
    "diff drive",
    "differential drive",
    "diff-drive",
    "differential-drive",
)


def _wants_arm_with_hand(brief: AutonomousDesignBrief) -> bool:
    """True when the brief asks for a branched hand on an arm (not body_plan)."""

    from physical_agent.hardware.morphology_brief import wants_arm_with_hand

    return wants_arm_with_hand(brief.goal, template=brief.template)


def _wants_wheeled_base(brief: AutonomousDesignBrief) -> bool:
    text = brief.goal.lower()
    template = (brief.template or "").lower()
    if template in {"wheeled_base", "differential_drive", "mobile_base"}:
        return True
    return any(token in text for token in _WHEELED_BASE_TOKENS)


_ROTARY_TABLE_TOKENS = (
    "rotary table",
    "indexing table",
    "turntable",
    "rotary indexer",
    "dial table",
    "indexing dial",
)


def _wants_rotary_table(brief: AutonomousDesignBrief) -> bool:
    text = brief.goal.lower()
    template = (brief.template or "").lower()
    if template in {"rotary_table", "indexing_table", "turntable"}:
        return True
    if "rotary" in text and any(t in text for t in ("index", "table", "dial")):
        return True
    return any(token in text for token in _ROTARY_TABLE_TOKENS)


_QUADRUPED_TOKENS = ("quadruped", "four-legged", "four legged", "4-legged", "4 legged")


def _wants_quadruped(brief: AutonomousDesignBrief) -> bool:
    text = brief.goal.lower()
    template = (brief.template or "").lower()
    if template == "quadruped":
        return True
    return any(token in text for token in _QUADRUPED_TOKENS)


_FREE_STANDING_MULTI_LIMB_TOKENS = (
    "biped",
    "quadruped",
    "legged",
    "walker",
    "humanoid",
    "android",
    "free-standing",
    "free standing",
    "freestanding",
    "multi-limb",
    "multilimb",
    "multi limb",
)


def _require_grounded(brief: AutonomousDesignBrief, *, free_standing: bool) -> bool:
    """Catalogue-grounded drives: default on for free-standing shop kits."""

    if brief.require_grounded_components is not None:
        return bool(brief.require_grounded_components)
    return bool(free_standing)


def _wants_free_standing_multi_limb(brief: AutonomousDesignBrief) -> bool:
    """True when the brief asks for a free-standing multi-limb machine seed."""

    if brief.free_standing is False:
        return False
    # Quadrupeds use a dedicated 4-leg architecture_intent, not anthropometric
    # humanoid/biped body_plan.
    if _wants_quadruped(brief):
        return False
    if brief.body_plan is not None:
        return True
    template = (brief.template or "").lower()
    if template in {"humanoid", "biped", "biped_no_arms", "legged", "free_standing_stub"}:
        return True
    text = brief.goal.lower()
    if any(token in text for token in _FREE_STANDING_MULTI_LIMB_TOKENS):
        # "quadruped" is in the token list for domain inference; skip here.
        if _wants_quadruped(brief):
            return False
        return True
    return bool(brief.free_standing)


def _infer_body_plan(brief: AutonomousDesignBrief) -> Literal["humanoid", "biped_no_arms"]:
    if brief.body_plan is not None:
        return brief.body_plan
    template = (brief.template or "").lower()
    if template == "biped_no_arms":
        return "biped_no_arms"
    text = brief.goal.lower()
    if any(
        token in text
        for token in ("no arms", "without arms", "legs only", "biped_no_arms", "legless arms")
    ):
        return "biped_no_arms"
    if "biped" in text and "arm" not in text and "humanoid" not in text:
        return "biped_no_arms"
    return "humanoid"


def _height_m(brief: AutonomousDesignBrief) -> float:
    if brief.height_m is not None:
        return float(brief.height_m)
    match = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)\b", brief.goal.lower())
    if match:
        value = float(match.group(1))
        unit = match.group(2)
        if unit == "mm":
            value = value / 1000.0
        elif unit == "cm":
            value = value / 100.0
        if value > 0.2:
            return value
    return 1.60


def _payload_kg(brief: AutonomousDesignBrief) -> float:
    """Declared payload: brief field, else mass token in the goal (e.g. carry 2 kg)."""

    if brief.payload_kg is not None:
        return float(brief.payload_kg)
    return float(_parse_mass_kg(brief.goal) or 0.0)


_WALK_TOKENS = (
    "walk",
    "walking",
    "walker",
    "gait",
    "locomotion",
    "can walk",
)


def _wants_walk(brief: AutonomousDesignBrief) -> bool:
    text = brief.goal.lower()
    return any(token in text for token in _WALK_TOKENS)


def _infer_rotor_count(brief: AutonomousDesignBrief) -> int:
    if brief.rotor_count is not None:
        return int(brief.rotor_count)
    text = brief.goal.lower()
    if any(token in text for token in ("single prop", "single-prop", "one prop", "1 prop", "monocopter")):
        return 1
    if "octo" in text or "8 rotor" in text or "8-rotor" in text:
        return 8
    if "hexa" in text or "6 rotor" in text or "6-rotor" in text:
        return 6
    if "tri" in text and "rotor" in text:
        # Tricopter is not in the grounded aerial Literal set; stay on FEL and
        # project as nearest supported layout only when explicitly demanded.
        return 4
    if any(token in text for token in ("quad", "4 rotor", "4-rotor", "multirotor")):
        return 4
    return 4


def _parse_mass_kg(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*kg\b", text.lower())
    return float(match.group(1)) if match else None


def _parse_minutes(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*min", text.lower())
    return float(match.group(1)) if match else None


def _reach_m(brief: AutonomousDesignBrief) -> float:
    if brief.reach_m is not None:
        return float(brief.reach_m)
    match = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)\b", brief.goal.lower())
    if match:
        value = float(match.group(1))
        unit = match.group(2)
        if unit == "mm":
            return value / 1000.0
        if unit == "cm":
            return value / 100.0
        return value
    # Default span must leave usable link length after joint clearances.
    # A fixed 0.20 m reach collapses at 6 DoF (~33 mm/link).
    dof = _dof(brief)
    return max(0.20, 0.12 * max(dof, 1))


def _dof(brief: AutonomousDesignBrief) -> int:
    if brief.dof_min is not None:
        return max(0, brief.dof_min)
    match = re.search(r"(\d+)\s*[- ]?\s*(dof|degree)", brief.goal.lower())
    if match:
        return max(0, int(match.group(1)))
    if _wants_arm_with_hand(brief):
        from physical_agent.hardware.morphology_brief import parse_morphology_brief

        morph = parse_morphology_brief(
            brief.goal,
            template=brief.template,
            reach_m=brief.reach_m,
            free_standing=brief.free_standing,
        )
        return max(1, morph.total_dof_hint)
    return 1


def _exact(quantity: str, si_value: float, unit: str, dimension: str) -> Value:
    return Value(kind="exact", si_value=si_value, unit=unit, dimension=dimension)


def _param(name: str, quantity: str, value: Value | None = None, note: str = "") -> Parameter:
    return Parameter(name=name, quantity=quantity, value=value, note=note)


def _durable_design_name(brief: AutonomousDesignBrief, domain: DomainHint) -> str:
    """Stable DesignStore name so revisions compound under one history."""

    return f"auto_{domain}_{_slug(brief.goal)}"


def _fel_store(workspace: Path) -> Any:
    from physical_agent.fel.store import DesignStore

    return DesignStore(root=workspace / "designs" / "fel" / "store")


def _set_param_value(design: Design, component: str, name: str, value: Value) -> None:
    item = design.component(component)
    if item is None:
        return
    for parameter in item.parameters:
        if parameter.name == name:
            parameter.value = value
            return


def _ensure_assumption(design: Design, assumption: Assumption) -> None:
    if design.assumption(assumption.name) is None:
        design.assumptions.append(assumption)


def _apply_brief_parameters(
    design: Design, brief: AutonomousDesignBrief, domain: DomainHint
) -> Design:
    """Re-apply explicit brief fields onto a resumed design without weakening reqs."""

    updated = Design.model_validate(design.model_dump(mode="json"))
    updated.name = _durable_design_name(brief, domain)
    if domain == "aerial" and updated.component("vehicle") is not None:
        rotor_count = _infer_rotor_count(brief)
        payload = (
            brief.payload_kg
            if brief.payload_kg is not None
            else (_parse_mass_kg(brief.goal) or 0.25)
        )
        endurance_min = (
            brief.endurance_min
            if brief.endurance_min is not None
            else (_parse_minutes(brief.goal) or 8.0)
        )
        tw = brief.minimum_thrust_to_weight or 2.0
        _set_param_value(
            updated,
            "vehicle",
            "rotor_count",
            _exact("Dimensionless", float(rotor_count), "1", "1"),
        )
        _set_param_value(updated, "vehicle", "payload_kg", Value.parse(f"{payload} kg"))
        _set_param_value(
            updated,
            "vehicle",
            "endurance_s",
            Value.parse(f"{endurance_min * 60.0} s"),
        )
        _set_param_value(
            updated,
            "vehicle",
            "thrust_to_weight_min",
            _exact("Dimensionless", float(tw), "1", "1"),
        )
        _set_param_value(
            updated,
            "vehicle",
            "attitude_authority",
            _exact("Dimensionless", 0.0 if rotor_count == 1 else 1.0, "1", "1"),
        )
    elif domain == "mechanism" and updated.component("mechanism") is not None:
        dof = _dof(brief)
        reach = _reach_m(brief)
        _set_param_value(
            updated,
            "mechanism",
            "dof_count",
            _exact("Dimensionless", float(max(dof, 0)), "1", "1"),
        )
        _set_param_value(updated, "mechanism", "reach_m", Value.parse(f"{reach} m"))
    return updated


def _prior_unmet_assumptions(design: Design) -> list[Assumption]:
    """Record previously unresolved requirements as assumptions — never weaken them."""

    rows: list[Assumption] = []
    for requirement in design.requirements:
        # Only track requirements that demand more than a declared assumption.
        if requirement.demands not in {"bounded", "measured", "simulated", "certified"}:
            continue
        evidence = requirement.evidence
        met = (
            evidence is not None
            and evidence.assurance
            in {"bounded", "measured", "simulated", "certified"}
        )
        if met:
            continue
        rows.append(
            Assumption(
                name=f"prior_unmet_{requirement.name}",
                statement=(
                    f"prior autonomous run left requirement {requirement.name!r} "
                    f"unmet or below demanded assurance ({requirement.demands}); "
                    "requirement text and demands are unchanged"
                ),
                rationale="compounding memory from DesignStore / prior assessment",
            )
        )
    return rows


def _load_prior_design(
    brief: AutonomousDesignBrief,
    *,
    domain: DomainHint,
    workspace: Path,
) -> tuple[Design | None, dict[str, Any]]:
    """Load latest durable FEL revision when resume_prior is set."""

    meta: dict[str, Any] = {"resumed": False, "prior_sha256": None, "name": None}
    if not brief.resume_prior:
        return None, meta
    name = _durable_design_name(brief, domain)
    meta["name"] = name
    store = _fel_store(workspace)
    if name not in store.list_names():
        return None, meta
    from physical_agent.fel.model import FelError

    try:
        prior = store.load(name)
    except FelError:
        return None, meta
    continued = _apply_brief_parameters(prior, brief, domain)
    for assumption in _prior_unmet_assumptions(continued):
        _ensure_assumption(continued, assumption)
    # Graph priors: known blocked requirement nodes become assumptions too.
    try:
        from physical_agent.creative_connections import CreativeGraphStore

        graph_store = CreativeGraphStore(workspace)
        design_node = f"design:{_slug(continued.name)}"
        for edge in graph_store.graph.edges:
            if edge.target != design_node and edge.source != design_node:
                continue
            for node_id in (edge.source, edge.target):
                if ":requirement:" not in node_id:
                    continue
                req_name = node_id.rsplit(":requirement:", 1)[-1]
                _ensure_assumption(
                    continued,
                    Assumption(
                        name=f"graph_prior_{req_name}",
                        statement=(
                            f"creative graph recalls FEL requirement {req_name!r} "
                            "from a prior autonomous ingest; demands unchanged"
                        ),
                        rationale="CreativeGraphStore compounding",
                    ),
                )
    except Exception:  # noqa: BLE001 — graph optional on first run / corrupt skip
        pass
    _ensure_assumption(
        continued,
        Assumption(
            name="resumed_from_store",
            statement=(
                f"resumed FEL design {name!r} sha256={prior.content_sha256()[:16]} "
                "from DesignStore; brief parameters re-applied"
            ),
            rationale="autonomous_designer.resume_prior",
        ),
    )
    meta["resumed"] = True
    meta["prior_sha256"] = prior.content_sha256()
    return continued, meta


def _block_archive_hypothesis(
    *,
    goal: str,
    domain: DomainHint,
    status: str,
    unmet: list[str],
    fel_sha256: str,
) -> dict[str, Any]:
    from physical_agent.creative_connections import (
        ConnectionPath,
        CreativeHypothesis,
        CreativeScore,
    )

    unmet_codes = unmet or ["unspecified"]
    novelty = min(0.9, 0.35 + 0.08 * len(unmet_codes))
    hypothesis = CreativeHypothesis(
        id=f"auto_{status}_{_slug(goal)}_{fel_sha256[:10]}",
        source_problem=goal,
        remote_concept="autonomous_fel_block_pattern",
        remote_domain="formal_engineering",
        connection_path=ConnectionPath(
            shared_structure="unmet FEL requirements from autonomous designer",
            transfer_mechanism="archive blocked patterns for later avoidance/resume",
            domain_distance=0.2,
            structural_similarity=0.7,
        ),
        proposed_transfer=(
            f"Remember that a {domain} goal left unmet: {', '.join(unmet_codes)}"
        ),
        design_hypothesis=(
            "Prior autonomous FEL episode was blocked or provisional; "
            "requirements were not weakened."
        ),
        required_assumptions=["prior episode evidence is estimated, not physical"],
        predicted_advantages=["avoids repeating the same unresolved gap blindly"],
        likely_failure_modes=["treating an archive cell as verification"],
        minimum_test="re-run autonomous designer and confirm unmet codes still reported",
        implementation_complexity=0.4,
        manufacturability=0.5,
        speculativeness=0.55,
        score=CreativeScore(
            novelty=novelty,
            estimated_utility=0.55,
            testability=0.7,
            evidence_strength=0.2,
            total=round(0.4 * novelty + 0.35 * 0.55 + 0.25 * 0.7, 4),
        ),
        status="proposed",
        note=f"autonomous:{status}",
        evidence=[f"fel:{fel_sha256}"],
    )
    return hypothesis.model_dump(mode="json")


def _persist_compounding(
    design: Design,
    *,
    brief: AutonomousDesignBrief,
    domain: DomainHint,
    workspace: Path,
    status: str,
    assessment: dict[str, Any],
    projections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write DesignStore + creative graph compounding artifacts."""

    from physical_agent.creative_connections import (
        CreativeGraphStore,
        archive_candidate,
    )

    durable = _durable_design_name(brief, domain)
    persisted = Design.model_validate(design.model_dump(mode="json"))
    persisted.name = durable

    store = _fel_store(workspace)
    saved = store.save(
        persisted,
        note=f"autonomous:{status}:{brief.goal.strip()[:120]}",
    )

    graph_store = CreativeGraphStore(workspace)
    ingested = graph_store.ingest_fel_design(persisted)

    archive_result: dict[str, Any] | None = None
    if status in {"blocked", "provisional"}:
        archive_result = archive_candidate(
            _block_archive_hypothesis(
                goal=brief.goal,
                domain=domain,
                status=status,
                unmet=list(assessment.get("unmet") or []),
                fel_sha256=persisted.content_sha256(),
            ),
            workspace=workspace,
        )

    promotions: list[dict[str, Any]] = []
    # Requirements that received projection-backed evidence may promote graph edges.
    promotable: dict[str, str] = {}
    for projection in projections:
        artifact = (
            projection.get("sizing_artifact_sha256")
            or projection.get("output_fel_sha256")
            or ""
        )
        if not artifact:
            continue
        if projection.get("backend") == "aerial.design_multirotor" and projection.get(
            "sizing_passed"
        ):
            # Sizing pass may promote thrust_to_weight only — never attitude authority.
            promotable["thrust_to_weight"] = str(artifact)
        if projection.get("backend") == "fel.compile_program" and projection.get(
            "compiler_passed"
        ):
            promotable["dof_min"] = str(artifact)

    design_node_id = f"design:{_slug(persisted.name)}"
    for requirement_name, artifact in promotable.items():
        if requirement_name == "attitude_control_authority":
            continue
        req_node = (
            f"fel:{_slug(persisted.name)}:requirement:{_slug(requirement_name)}"
        )
        # ingest_fel_design uses edge id edge:{design}:derived:{req} with
        # source=req, target=design.
        edge_id = f"edge:{design_node_id}:derived:{req_node}"
        edge = graph_store.edge(edge_id)
        if edge is None or edge.status != "hypothesized":
            continue
        try:
            promoted = graph_store.promote_edge(
                edge_id,
                evidence=[
                    f"fel:{persisted.content_sha256()}",
                    f"projection:{requirement_name}",
                ],
                validation={"passed": True, "artifact_sha256": artifact},
            )
            promotions.append(
                {
                    "edge_id": promoted.id,
                    "requirement": requirement_name,
                    "artifact_sha256": artifact,
                }
            )
        except ValueError as exc:
            promotions.append(
                {
                    "edge_id": edge_id,
                    "requirement": requirement_name,
                    "skipped": str(exc),
                }
            )
    if promotions:
        graph_store.save()

    return {
        "design_store": saved,
        "creative_ingest": ingested,
        "archive": archive_result,
        "promotions": promotions,
        "durable_name": durable,
        "fel_sha256": persisted.content_sha256(),
        "physical_validation": False,
    }


@gated("physical_agent.hardware.autonomous_designer.seed_fel_design")
def seed_fel_design(brief: AutonomousDesignBrief | dict[str, Any]) -> Design:
    """Build a FEL Core IR design from an open-ended goal brief."""

    resolved = (
        brief
        if isinstance(brief, AutonomousDesignBrief)
        else AutonomousDesignBrief.model_validate(brief)
    )
    domain = _infer_domain(resolved)
    name = _durable_design_name(resolved, domain)
    assumptions = [
        Assumption(
            name="goal_brief",
            statement=f"autonomous designer seeded from goal: {resolved.goal.strip()}",
            rationale="declared brief; not measured evidence",
        ),
        Assumption(
            name="no_silent_skus",
            statement=(
                "manufacturer part numbers are never invented; grounded catalogue "
                "bindings come only from projection adapters that already own them"
            ),
        ),
    ]
    components: list[Component] = []
    instances: list[Instance] = []
    requirements: list[Requirement] = [
        Requirement(
            name="goal_stated",
            statement="goal_coverage >= 1",
            category="functional",
            demands="assumed",
            note=resolved.goal.strip(),
            evidence=EvidenceRef(
                assurance="assumed",
                source="autonomous_designer.seed",
                under={"goal_brief": 1},
                detail="goal text captured on the FEL design",
            ),
        ),
    ]
    compiler_programs: list[CompilerProgram] = []

    # System shell every design gets — novel goals stay expressible here.
    system = Component(
        name="system",
        parameters=[
            _param(
                "goal_coverage",
                "Dimensionless",
                _exact("Dimensionless", 1.0, "1", "1"),
                note="seed marker that the brief was captured",
            ),
        ],
        ports=[Port(name="world", domain="mechanical")],
        note=resolved.goal.strip(),
    )
    components.append(system)
    instances.append(Instance(name="sys", component="system"))

    if domain == "aerial":
        rotor_count = _infer_rotor_count(resolved)
        payload = (
            resolved.payload_kg
            if resolved.payload_kg is not None
            else (_parse_mass_kg(resolved.goal) or 0.25)
        )
        endurance_min = (
            resolved.endurance_min
            if resolved.endurance_min is not None
            else (_parse_minutes(resolved.goal) or 8.0)
        )
        tw = resolved.minimum_thrust_to_weight or 2.0
        vehicle = Component(
            name="vehicle",
            parameters=[
                _param(
                    "rotor_count",
                    "Dimensionless",
                    _exact("Dimensionless", float(rotor_count), "1", "1"),
                ),
                _param("payload_kg", "Mass", Value.parse(f"{payload} kg")),
                _param(
                    "endurance_s",
                    "Time",
                    Value.parse(f"{endurance_min * 60.0} s"),
                ),
                _param(
                    "thrust_to_weight_min",
                    "Dimensionless",
                    _exact("Dimensionless", float(tw), "1", "1"),
                ),
                _param(
                    "attitude_authority",
                    "Dimensionless",
                    _exact(
                        "Dimensionless",
                        0.0 if rotor_count == 1 else 1.0,
                        "1",
                        "1",
                    ),
                    note=(
                        "0 until projection attaches estimated vane/reaction "
                        "bounds or a multirotor differential-thrust plan; "
                        "never promoted from thrust sizing alone"
                        if rotor_count == 1
                        else "1 means a multirotor differential-thrust plan is assumed"
                    ),
                ),
                _param("takeoff_mass_kg", "Mass", note="filled by aerial projection when run"),
                _param(
                    "available_thrust_n",
                    "Force",
                    note="filled by aerial projection when run",
                ),
            ],
            ports=[
                Port(name="lift", domain="mechanical"),
                Port(name="power", domain="electrical"),
            ],
            note="Aerial vehicle shell — catalogue bindings come from projection only",
        )
        components.append(vehicle)
        instances.append(Instance(name="craft", component="vehicle"))
        assumptions.append(
            Assumption(
                name="preliminary_aero",
                statement=(
                    "hover efficiency and drag used by aerial projection are "
                    "preliminary estimates until dyno/tunnel/flight evidence exists"
                ),
            )
        )
        requirements.extend(
            [
                Requirement(
                    name="rotor_count_match",
                    statement=f"craft.rotor_count == {rotor_count}",
                    category="functional",
                    demands="assumed",
                    evidence=EvidenceRef(
                        assurance="assumed",
                        source="autonomous_designer.seed",
                        under={"goal_brief": 1},
                        detail=f"seeded rotor_count={rotor_count} from brief",
                    ),
                ),
                Requirement(
                    name="thrust_to_weight",
                    statement="craft.available_thrust_n >= craft.takeoff_mass_kg * 9.80665 * craft.thrust_to_weight_min",
                    category="performance",
                    demands="simulated",
                    note="satisfied only after an aerial projection attaches simulated evidence",
                ),
                Requirement(
                    name="attitude_control_authority",
                    statement="craft.attitude_authority >= 1",
                    category="safety",
                    demands="bounded",
                    note=(
                        "Single-prop craft starts at attitude_authority=0; "
                        "projection may attach estimated control_vanes / "
                        "reaction_torque bounds (bounded, not measured) — "
                        "never from thrust sizing alone"
                    ),
                ),
            ]
        )
    elif domain == "mechanism":
        free_standing_seed = _wants_free_standing_multi_limb(resolved)
        if free_standing_seed:
            plan = _infer_body_plan(resolved)
            height = _height_m(resolved)
            payload = _payload_kg(resolved)
            wants_walk = _wants_walk(resolved)
            source = _free_standing_codesign_source(resolved, plan=plan, height_m=height)
            morphology = source.get("functional_morphology") or {}
            segments = list(morphology.get("segments") or [])
            revolute_count = sum(
                1
                for segment in segments
                if str(segment.get("joint_kind") or "") == "revolute"
            )
            dof = max(_dof(resolved), revolute_count, 1)
            reach = _reach_m(resolved)
            mechanism = Component(
                name="mechanism",
                parameters=[
                    _param(
                        "dof_count",
                        "Dimensionless",
                        _exact("Dimensionless", float(dof), "1", "1"),
                    ),
                    _param("reach_m", "Length", Value.parse(f"{reach} m")),
                    _param(
                        "free_standing",
                        "Dimensionless",
                        _exact("Dimensionless", 1.0, "1", "1"),
                        note="1 when free-standing multi-limb seed; hold/gait still missing",
                    ),
                    _param(
                        "height_m",
                        "Length",
                        Value.parse(f"{height} m"),
                        note="body_plan proposal height; anthropometric seed only",
                    ),
                    _param(
                        "body_plan",
                        "Dimensionless",
                        _exact(
                            "Dimensionless",
                            1.0 if plan == "humanoid" else 0.0,
                            "1",
                            "1",
                        ),
                        note=f"body_plan={plan}; segment components below are the morphology",
                    ),
                    _param(
                        "payload_kg",
                        "Mass",
                        Value.parse(f"{payload} kg"),
                        note="from brief or goal mass token; not a carry certificate",
                    ),
                    _param(
                        "segment_count",
                        "Dimensionless",
                        _exact("Dimensionless", float(len(segments)), "1", "1"),
                    ),
                ],
                ports=[Port(name="base", domain="mechanical")],
                note=(
                    f"Free-standing multi-limb shell ({plan}) via body_plan → "
                    "functional_morphology; not a walking certificate"
                ),
            )
            components.append(mechanism)
            instances.append(Instance(name="mech", component="mechanism"))
            # Surface body_plan segments on the FEL design so "humanoid" is not
            # an invisible codesign-only detail behind system+mechanism.
            for segment in segments:
                seg_id = str(segment.get("id") or "").strip()
                if not seg_id:
                    continue
                span = segment.get("span_m") or [0.0, 0.0, 0.0]
                length = float(
                    segment.get("length_m")
                    or (
                        abs(float(span[0]))
                        + abs(float(span[1]))
                        + abs(float(span[2]))
                    )
                )
                mass = float(segment.get("mass_kg") or 0.0)
                joint_kind = str(segment.get("joint_kind") or "fixed")
                parent = segment.get("parent")
                component_name = f"seg_{seg_id}"
                components.append(
                    Component(
                        name=component_name,
                        parameters=[
                            _param(
                                "length_m",
                                "Length",
                                Value.parse(f"{length} m"),
                            ),
                            _param(
                                "mass_kg",
                                "Mass",
                                Value.parse(f"{mass} kg"),
                                note="estimated anthropometry from body_plan",
                            ),
                            _param(
                                "joint_kind",
                                "Dimensionless",
                                _exact(
                                    "Dimensionless",
                                    1.0 if joint_kind == "revolute" else 0.0,
                                    "1",
                                    "1",
                                ),
                                note=f"joint_kind={joint_kind}",
                            ),
                        ],
                        ports=[
                            Port(name="proximal", domain="mechanical"),
                            Port(name="distal", domain="mechanical"),
                        ],
                        note=(
                            f"body_plan segment {seg_id}"
                            + (f" parent={parent}" if parent else " (root)")
                        ),
                    )
                )
                instances.append(Instance(name=seg_id, component=component_name))
            requirements.extend(
                [
                    Requirement(
                        name="dof_min",
                        statement=f"mech.dof_count >= {dof}",
                        category="functional",
                        demands="simulated",
                        note="bound when codesign morphology compiles",
                    ),
                    Requirement(
                        name="free_standing_declared",
                        statement="mech.free_standing >= 1",
                        category="functional",
                        demands="assumed",
                        note=(
                            "declares free-standing morphology; not balance, gait, "
                            "or physical validation"
                        ),
                    ),
                    Requirement(
                        name="morphology_from_body_plan",
                        statement=f"mech.segment_count >= {max(len(segments), 1)}",
                        category="geometric",
                        demands="assumed",
                        note=(
                            f"body_plan={plan} projected {len(segments)} segment "
                            "component(s) onto the FEL design"
                        ),
                        evidence=EvidenceRef(
                            assurance="assumed",
                            source="body_plan.propose",
                            under={"body_plan_seed": 1},
                            detail=(
                                f"plan={plan}; height_m={height}; "
                                f"segments={[s.get('id') for s in segments]}"
                            ),
                        ),
                    ),
                    Requirement(
                        name="locomotion_hold",
                        statement="mech.free_standing >= 1",
                        category="functional",
                        demands="simulated",
                        note=(
                            "satisfied only after simulate_free_base_hold passes; "
                            "not gait, not physical validation"
                        ),
                    ),
                ]
            )
            if wants_walk:
                requirements.append(
                    Requirement(
                        name="locomotion_walk",
                        statement="mech.free_standing >= 1",
                        category="functional",
                        demands="simulated",
                        note=(
                            "satisfied only after walk.execute_plan reports steps "
                            "without falling; walk.verify is the FH-1 benchmark, "
                            "not this kit"
                        ),
                    )
                )
            if payload > 0.0:
                requirements.append(
                    Requirement(
                        name="payload_capacity",
                        statement=f"mech.payload_kg >= {payload}",
                        category="performance",
                        demands="simulated",
                        note=(
                            "body_plan sizes for payload_kg; satisfied only after a "
                            "hold/structural check with that tip load — not assumed "
                            "from the goal text"
                        ),
                    )
                )
            assumptions.append(
                Assumption(
                    name="body_plan_seed",
                    statement=(
                        "free-standing multi-limb geometry is proposed from "
                        "anthropometric body_plan proportions with declared robot "
                        "corrections; mass/torque remain estimated until measured"
                    ),
                )
            )
        else:
            dof = _dof(resolved)
            reach = _reach_m(resolved)
            section = (
                (float(resolved.section_m[0]), float(resolved.section_m[1]))
                if resolved.section_m is not None
                else (0.04, 0.04)
            )
            mechanism = Component(
                name="mechanism",
                parameters=[
                    _param(
                        "dof_count",
                        "Dimensionless",
                        _exact("Dimensionless", float(max(dof, 0)), "1", "1"),
                    ),
                    _param("reach_m", "Length", Value.parse(f"{reach} m")),
                    _param(
                        "free_standing",
                        "Dimensionless",
                        _exact(
                            "Dimensionless",
                            1.0
                            if (
                                resolved.free_standing is True
                            )
                            else 0.0,
                            "1",
                            "1",
                        ),
                    ),
                ],
                ports=[Port(name="base", domain="mechanical")],
                note="Mechanism shell for codesign projection",
            )
            components.append(mechanism)
            instances.append(Instance(name="mech", component="mechanism"))
            requirements.append(
                Requirement(
                    name="dof_min",
                    statement=f"mech.dof_count >= {max(dof, 0)}",
                    category="functional",
                    demands="simulated",
                    note="bound to codesign morphology when a compiler program is projected",
                )
            )
            source = _mechanism_codesign_source(
                resolved,
                dof=max(dof, 1) if dof > 0 else 1,
                reach_m=reach,
                section=section,
            )
        compiler_programs.append(
            CompilerProgram(
                identifier="auto_mechanism",
                compiler="franklin.codesign.v1",
                specification=source,
                # Do not bind to invented morph_* requirement names — projected
                # assemblies only carry Franklin requirement_records. Evidence for
                # dof_min is attached after a successful compile.
                requirement_bindings={},
                note="Optional physical projection; FEL remains authoritative",
            )
        )
    else:
        # Generic / novel: express the goal as unresolved performance claims.
        novel = Component(
            name="artifact",
            parameters=[
                _param(
                    "realized",
                    "Dimensionless",
                    _exact("Dimensionless", 0.0, "1", "1"),
                    note="0 until a projection or evidence closes the goal",
                ),
            ],
            ports=[Port(name="interface", domain="mechanical")],
            note="Generic artifact shell for novel goals without a domain backend",
        )
        components.append(novel)
        instances.append(Instance(name="item", component="artifact"))
        requirements.append(
            Requirement(
                name="goal_realized",
                statement="item.realized >= 1",
                category="functional",
                demands="simulated",
                note="stays unmet until a projection or explicit evidence closes it",
            )
        )
        assumptions.append(
            Assumption(
                name="novel_goal",
                statement=(
                    "no domain backend was selected; FEL captures the goal and "
                    "leaves realization unresolved rather than inventing geometry"
                ),
            )
        )

    return Design(
        name=name,
        components=components,
        instances=instances,
        assumptions=assumptions,
        requirements=requirements,
        compiler_programs=compiler_programs,
    )


def _free_standing_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    plan: Literal["humanoid", "biped_no_arms"],
    height_m: float,
) -> dict[str, Any]:
    """Seed codesign from body_plan → functional_morphology (no humanoid domain)."""

    from physical_agent.hardware import body_plan as bp

    payload_kg = _payload_kg(brief)
    proposal = bp.propose(
        height_m=height_m,
        plan=plan,
        payload_kg=payload_kg,
        apply_robot_corrections=True,
    )
    morphology = bp.to_functional_spec(
        proposal,
        identifier=f"auto_fs_{brief.seed}",
        name=f"Autonomous free-standing ({plan})",
    )
    morphology["random_seed"] = brief.seed
    morphology["free_standing"] = True
    morphology["description"] = brief.goal.strip() or morphology.get("description", "")
    return {
        "id": f"auto_free_standing_{brief.seed}",
        "name": f"Autonomous free-standing ({plan})",
        "functional_morphology": morphology,
        "drive_policy": {
            "require_grounded_components": _require_grounded(brief, free_standing=True),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        # Surface packaging gaps honestly for free-standing machines.
        "require_packaging_pass": True,
        "random_seed": brief.seed,
        "note": (
            "body_plan proposal → functional_morphology; estimated anthropometry; "
            "not gait/HIL/physical_validation"
        ),
    }


def _wheeled_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    track_m: float = 0.30,
    wheelbase_m: float = 0.28,
    section: tuple[float, float] = (0.06, 0.04),
) -> dict[str, Any]:
    """Differential-drive chassis: two driven revolute hubs on a free-standing base.

    Uses morphology segments (not withdrawn catalogue wheel SKUs). Rotary drive
    packaging can stamp catalogue/manufacturer continuous on the hubs. Not
    locomotion-validated; physical_validation stays false.
    """

    half_track = track_m / 2.0
    return {
        "id": f"auto_wheeled_{brief.seed}",
        "name": "Autonomous differential-drive base",
        "architecture_intent": {
            "id": "auto_wheeled",
            "name": "Autonomous differential-drive base",
            "description": brief.goal.strip(),
            "root_transform": {
                "position_m": [0.0, 0.0, 0.05],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": True,
            "root": {
                "id": "chassis",
                "span_m": [wheelbase_m, 0.0, 0.0],
                "section": {"method": "explicit", "section_m": list(section)},
            },
            "chains": [
                {
                    "id": "left_hub",
                    "parent": "chassis",
                    "parent_attachment_m": [wheelbase_m * 0.5, half_track, 0.0],
                    "end_offset_m": [0.0, 0.04, 0.0],
                    "joints": [
                        {
                            "kind": "revolute",
                            "axis_in_parent": [0.0, 1.0, 0.0],
                            "limits": [-3.1416, 3.1416],
                        }
                    ],
                    "section": {
                        "method": "explicit",
                        "section_m": [section[0] * 0.7, section[1] * 0.7],
                    },
                },
                {
                    "id": "right_hub",
                    "parent": "chassis",
                    "parent_attachment_m": [wheelbase_m * 0.5, -half_track, 0.0],
                    "end_offset_m": [0.0, -0.04, 0.0],
                    "joints": [
                        {
                            "kind": "revolute",
                            "axis_in_parent": [0.0, 1.0, 0.0],
                            "limits": [-3.1416, 3.1416],
                        }
                    ],
                    "section": {
                        "method": "explicit",
                        "section_m": [section[0] * 0.7, section[1] * 0.7],
                    },
                },
            ],
            "random_seed": brief.seed,
        },
        "drive_policy": {
            "require_grounded_components": _require_grounded(
                brief, free_standing=True
            ),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        "require_packaging_pass": False,
        "note": (
            "differential-drive morphology seed; catalogue wheel/caster SKUs "
            "remain withdrawn — hubs are fabricated segments; not locomotion "
            "or physical_validation"
        ),
    }


def _rotary_table_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    section: tuple[float, float],
) -> dict[str, Any]:
    """Single vertical-axis revolute indexer on a fixed base."""

    return {
        "id": f"auto_rotary_{brief.seed}",
        "name": "Autonomous rotary indexing table",
        "architecture_intent": {
            "id": "auto_rotary",
            "name": "Autonomous rotary indexing table",
            "description": brief.goal.strip(),
            "root_transform": {
                "position_m": [0.0, 0.0, 0.0],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": False,
            "root": {
                "id": "base",
                "span_m": [0.0, 0.0, 0.08],
                "section": {"method": "explicit", "section_m": list(section)},
            },
            "chains": [
                {
                    "id": "platter",
                    "parent": "base",
                    "parent_attachment_m": [0.0, 0.0, 0.08],
                    "end_offset_m": [0.0, 0.0, 0.04],
                    "joints": [
                        {
                            "kind": "revolute",
                            "axis_in_parent": [0.0, 0.0, 1.0],
                            "limits": [-3.1416, 3.1416],
                        }
                    ],
                    "section": {
                        "method": "explicit",
                        "section_m": [section[0] * 1.2, section[1] * 1.2],
                    },
                }
            ],
            "random_seed": brief.seed,
        },
        "drive_policy": {
            "require_grounded_components": _require_grounded(
                brief, free_standing=False
            ),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        "require_packaging_pass": False,
    }


def _quadruped_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    height_m: float,
    section: tuple[float, float],
) -> dict[str, Any]:
    """Four-leg free-standing chassis: hip+knee revolute per leg.

    Morphology-neutral seed (not anthropometric body_plan). Not gait-validated;
    physical_validation stays false.
    """

    half_length = max(0.12, height_m * 0.35)
    half_width = max(0.08, height_m * 0.25)
    thigh = max(0.08, height_m * 0.35)
    shin = max(0.08, height_m * 0.35)
    legs = [
        ("fl", half_length, half_width),
        ("fr", half_length, -half_width),
        ("rl", -half_length, half_width),
        ("rr", -half_length, -half_width),
    ]
    chains = []
    for leg_id, x, y in legs:
        chains.append(
            {
                "id": f"{leg_id}_thigh",
                "parent": "torso",
                "parent_attachment_m": [x, y, 0.0],
                "end_offset_m": [0.0, 0.0, -thigh],
                "joints": [
                    {
                        "kind": "revolute",
                        "axis_in_parent": [0.0, 1.0, 0.0],
                        "limits": [-1.0, 1.2],
                    }
                ],
                "section": {
                    "method": "explicit",
                    "section_m": [section[0] * 0.7, section[1] * 0.7],
                },
            }
        )
        chains.append(
            {
                "id": f"{leg_id}_shin",
                "parent": f"{leg_id}_thigh",
                "parent_attachment_m": [0.0, 0.0, -thigh],
                "end_offset_m": [0.0, 0.0, -shin],
                "joints": [
                    {
                        "kind": "revolute",
                        "axis_in_parent": [0.0, 1.0, 0.0],
                        "limits": [-0.2, 2.0],
                    }
                ],
                "section": {
                    "method": "explicit",
                    "section_m": [section[0] * 0.6, section[1] * 0.6],
                },
            }
        )
    return {
        "id": f"auto_quadruped_{brief.seed}",
        "name": "Autonomous quadruped",
        "architecture_intent": {
            "id": "auto_quadruped",
            "name": "Autonomous quadruped",
            "description": brief.goal.strip(),
            "root_transform": {
                "position_m": [0.0, 0.0, height_m],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": True,
            "root": {
                "id": "torso",
                "span_m": [half_length * 2.0, 0.0, 0.0],
                "section": {"method": "explicit", "section_m": list(section)},
            },
            "chains": chains,
            "random_seed": brief.seed,
        },
        "drive_policy": {
            "require_grounded_components": _require_grounded(
                brief, free_standing=True
            ),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        "require_packaging_pass": False,
        "note": (
            "four-leg hip+knee seed; not gait/HIL/physical_validation"
        ),
    }


def _mechanism_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    dof: int,
    reach_m: float,
    section: tuple[float, float],
) -> dict[str, Any]:
    text = brief.goal.lower()
    template = (brief.template or "").lower()
    if _wants_arm_with_hand(brief) or template in {
        "arm_with_hand",
        "dextrous_hand",
        "robot_hand",
        "hand_arm",
    }:
        return _arm_with_hand_codesign_source(
            brief,
            reach_m=reach_m,
            section=section,
        )
    if _wants_quadruped(brief) or template == "quadruped":
        return _quadruped_codesign_source(
            brief,
            height_m=_height_m(brief) if brief.height_m is not None else 0.40,
            section=section,
        )
    if _wants_wheeled_base(brief) or template in {
        "wheeled_base",
        "differential_drive",
        "mobile_base",
    }:
        return _wheeled_codesign_source(brief, section=section)
    if _wants_rotary_table(brief) or template in {
        "rotary_table",
        "indexing_table",
        "turntable",
    }:
        return _rotary_table_codesign_source(brief, section=section)
    if "linear" in text or "prismatic" in text or "gantry" in text or template == "prismatic_linear_axis":
        return {
            "id": f"auto_linear_{brief.seed}",
            "name": "Autonomous linear axis",
            "architecture_intent": {
                "id": "auto_linear",
                "name": "Autonomous linear axis",
                "description": brief.goal.strip(),
                "root_transform": {
                    "position_m": [0.0, 0.0, 0.0],
                    "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                },
                "free_standing": False,
                "root": {
                    "id": "root",
                    "span_m": [0.10, 0.0, 0.0],
                    "section": {"method": "explicit", "section_m": list(section)},
                },
                "chains": [
                    {
                        "id": "carriage",
                        "parent": "root",
                        "parent_attachment_m": [0.10, 0.0, 0.0],
                        "end_offset_m": [reach_m, 0.0, 0.0],
                        "joints": [
                            {
                                "kind": "prismatic",
                                "axis_in_parent": [1.0, 0.0, 0.0],
                                "limits": [0.0, reach_m],
                            }
                        ],
                        "section": {
                            "method": "explicit",
                            "section_m": [section[0] * 0.8, section[1] * 0.8],
                        },
                    }
                ],
                "random_seed": brief.seed,
            },
            "drive_policy": {
                "require_grounded_components": _require_grounded(
                    brief, free_standing=False
                ),
                "default_acceleration_rad_s2": brief.acceleration_rad_s2,
            },
            "maximum_iterations": brief.maximum_iterations,
            "require_packaging_pass": False,
        }
    joint_count = max(1, dof)
    # Table-top serial arm: yaw at the pedestal, then pitch along reach.
    # Alternating Z/Y/Z folded each joint onto a different world axis and
    # read as a parts pile even when the mate graph was connected.
    joints = [
        {
            "kind": "revolute",
            "axis_in_parent": [0.0, 0.0, 1.0] if index == 0 else [0.0, 1.0, 0.0],
            "limits": [-3.1416, 3.1416] if index == 0 else [-1.2, 1.2],
        }
        for index in range(joint_count)
    ]
    segment = reach_m / joint_count
    # Keep section from collapsing relative to short high-DoF links.
    arm_section = (
        max(section[0], min(0.06, segment * 0.45)),
        max(section[1], min(0.06, segment * 0.45)),
    )
    pedestal_m = min(0.16, max(0.08, reach_m * 0.25))
    pedestal_section = (
        max(arm_section[0] * 1.7, 0.07),
        max(arm_section[1] * 1.7, 0.07),
    )
    return {
        "id": f"auto_serial_{brief.seed}",
        "name": f"Autonomous serial arm ({joint_count} DoF)",
        "architecture_intent": {
            "id": "auto_arm",
            "name": "Autonomous serial arm",
            "description": brief.goal.strip(),
            "root_transform": {
                "position_m": [0.0, 0.0, 0.0],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": bool(brief.free_standing)
            if brief.free_standing is not None
            else False,
            "root": {
                "id": "root",
                "span_m": [0.0, 0.0, pedestal_m],
                "section": {"method": "explicit", "section_m": list(pedestal_section)},
            },
            "chains": [
                {
                    "id": "arm",
                    "parent": "root",
                    "parent_attachment_m": [0.0, 0.0, pedestal_m],
                    "end_offset_m": [reach_m, 0.0, 0.0],
                    "joints": joints,
                    "section": {
                        "method": "explicit",
                        "section_m": [arm_section[0] * 0.75, arm_section[1] * 0.75],
                    },
                }
            ],
            "random_seed": brief.seed,
        },
        "drive_policy": {
            "require_grounded_components": _require_grounded(brief, free_standing=False),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        "require_packaging_pass": False,
    }


def _arm_with_hand_codesign_source(
    brief: AutonomousDesignBrief,
    *,
    reach_m: float,
    section: tuple[float, float],
) -> dict[str, Any]:
    """Branched arm+palm+fingers via architecture_intent — not body_plan stubs."""

    from physical_agent.hardware.morphology_brief import (
        arm_with_hand_architecture_intent,
        parse_capability_brief,
        parse_morphology_brief,
    )

    morph = parse_morphology_brief(
        brief.goal,
        template=brief.template,
        reach_m=brief.reach_m or reach_m,
        free_standing=brief.free_standing,
    )
    if morph.reach_m is None:
        morph = morph.model_copy(update={"reach_m": reach_m})
    intent = arm_with_hand_architecture_intent(
        morph,
        seed=brief.seed,
        section_m=section,
        description=brief.goal.strip(),
    )
    capability = parse_capability_brief(
        brief.goal,
        morph,
        payload_kg=brief.payload_kg,
        reach_m=morph.reach_m,
        dof_min=brief.dof_min,
    )
    morphology_contract: dict[str, Any] = {
        "note": "capability contract from MorphologyBrief/CapabilityBrief",
    }
    if capability.dof_count_min is not None:
        morphology_contract["dof_count_min"] = int(capability.dof_count_min)
    if capability.payload_kg is not None and capability.payload_kg > 0.0:
        morphology_contract["payload_kg"] = float(capability.payload_kg)
    free_standing = morph.base == "free_standing"
    return {
        "id": f"auto_arm_hand_{brief.seed}",
        "name": "Autonomous arm with dextrous hand",
        "architecture_intent": intent,
        "morphology_contract": morphology_contract,
        "drive_policy": {
            "require_grounded_components": _require_grounded(
                brief, free_standing=free_standing
            ),
            "default_acceleration_rad_s2": brief.acceleration_rad_s2,
        },
        "maximum_iterations": brief.maximum_iterations,
        "require_packaging_pass": False,
        "note": (
            "branched architecture_intent (arm+palm+fingers); not body_plan; "
            "fingertip force remains missing until evidence exists"
        ),
    }


def _set_param(design: Design, component: str, name: str, value: Value) -> None:
    item = design.component(component)
    if item is None:
        return
    for parameter in item.parameters:
        if parameter.name == name:
            parameter.value = value
            return


def _attach_evidence(
    design: Design,
    requirement_name: str,
    *,
    assurance: str,
    source: str,
    detail: str,
    under: dict[str, int] | None = None,
) -> None:
    for requirement in design.requirements:
        if requirement.name == requirement_name:
            requirement.evidence = EvidenceRef(
                assurance=assurance,  # type: ignore[arg-type]
                source=source,
                under=under or {},
                detail=detail,
            )
            return


def _project_aerial(
    design: Design,
    brief: AutonomousDesignBrief,
    *,
    workspace: Path,
) -> dict[str, Any]:
    from physical_agent.hardware.aerial import (
        AerialRequirement,
        build_aerial_assembly,
        design_multirotor,
    )
    from physical_agent.hardware.analysis import check_interference
    from physical_agent.sim.aerial import (
        FlightScenario,
        analytical_wind_tunnel,
        simulate_multirotor_6dof,
    )

    vehicle = design.component("vehicle")
    if vehicle is None:
        return {"ok": False, "error": "no vehicle component on FEL design"}

    def _si(name: str, default: float) -> float:
        parameter = next((item for item in vehicle.parameters if item.name == name), None)
        if parameter is None or parameter.value is None:
            return default
        return float(parameter.value.si_value)

    rotor_count = int(_si("rotor_count", 4))
    if rotor_count not in {1, 4, 6, 8}:
        rotor_count = 4
    requirement = AerialRequirement(
        payload_kg=_si("payload_kg", 0.25),
        endurance_s=_si("endurance_s", 480.0),
        max_wind_speed_m_s=float(brief.wind_m_s if brief.wind_m_s is not None else 6.0),
        rotor_count=rotor_count,  # type: ignore[arg-type]
        # Single-prop autonomy defaults to estimated control vanes so FEL can
        # attach bounded attitude evidence without inventing differential thrust.
        attitude_actuation="control_vanes" if rotor_count == 1 else "none",
        minimum_thrust_to_weight=_si("thrust_to_weight_min", 2.0),
        target_altitude_m=float(
            brief.target_altitude_m if brief.target_altitude_m is not None else 2.0
        ),
    )
    design_result = design_multirotor(requirement, workspace=workspace)
    sizing = design_result.report
    assembly = build_aerial_assembly(sizing)
    interference = check_interference(assembly)
    tunnel = analytical_wind_tunnel(sizing)
    flight = simulate_multirotor_6dof(
        sizing,
        scenario=FlightScenario(
            duration_s=brief.flight_duration_s,
            target_altitude_m=requirement.target_altitude_m,
            mean_wind_m_s=(requirement.max_wind_speed_m_s, 0.0, 0.0),
            seed=brief.seed,
        ),
    )

    _set_param(
        design,
        "vehicle",
        "takeoff_mass_kg",
        Value.parse(f"{sizing.mass.takeoff_mass_kg} kg"),
    )
    _set_param(
        design,
        "vehicle",
        "available_thrust_n",
        Value.parse(f"{sizing.available_thrust_n} N"),
    )
    # Never promote attitude from thrust sizing alone. Estimated vanes/reaction
    # on the AerialRequirement may raise attitude_authority with bounded
    # (estimated) evidence; physical_validation stays false.
    attitude_finding = next(
        (
            item
            for item in sizing.findings
            if item.code == "differential_thrust_attitude_authority"
        ),
        None,
    )
    estimated_attitude_ok = bool(
        rotor_count == 1
        and requirement.attitude_actuation != "none"
        and attitude_finding is not None
        and attitude_finding.passed
        and attitude_finding.evidence == "estimated"
    )
    if rotor_count == 1 and estimated_attitude_ok:
        _set_param(
            design,
            "vehicle",
            "attitude_authority",
            _exact("Dimensionless", 1.0, "1", "1"),
        )
        _attach_evidence(
            design,
            "attitude_control_authority",
            assurance="bounded",
            source="aerial.projection.estimated_attitude_actuation",
            detail=(
                f"estimated {requirement.attitude_actuation} torque bounds attached; "
                "not measured aero/dyno, not airworthy, physical_validation=false"
            ),
            under={"preliminary_aero": 1},
        )
    elif rotor_count == 1:
        _set_param(
            design,
            "vehicle",
            "attitude_authority",
            _exact("Dimensionless", 0.0, "1", "1"),
        )
        _attach_evidence(
            design,
            "attitude_control_authority",
            assurance="unresolved",
            source="aerial.projection",
            detail=(
                "aerial projection confirmed missing differential-thrust attitude "
                "authority; cyclic/vanes/reaction evidence still required"
            ),
            under={"preliminary_aero": 1},
        )
    else:
        _attach_evidence(
            design,
            "attitude_control_authority",
            assurance="assumed",
            source="aerial.projection",
            detail="multirotor differential-thrust plan assumed — not flight-qualified",
            under={"preliminary_aero": 1},
        )

    if sizing.thrust_to_weight >= requirement.minimum_thrust_to_weight:
        _attach_evidence(
            design,
            "thrust_to_weight",
            assurance="simulated",
            source="aerial.design_multirotor",
            detail=(
                f"estimated T/W {sizing.thrust_to_weight:.3f} vs "
                f"required {requirement.minimum_thrust_to_weight:.3f}; "
                f"qualification={sizing.qualification}"
            ),
            under={"preliminary_aero": 1},
        )

    return {
        "ok": bool(design_result.status == "pass"),
        "backend": "aerial.design_multirotor",
        "qualification": sizing.qualification,
        "sizing_passed": sizing.passed,
        "wind_tunnel_passed": tunnel.passed,
        "flight_passed": flight.passed,
        "interference_passed": interference.passed,
        "rotor_count": rotor_count,
        "attitude_actuation": requirement.attitude_actuation,
        "takeoff_mass_kg": sizing.mass.takeoff_mass_kg,
        "thrust_to_weight": sizing.thrust_to_weight,
        "missing_findings": [
            item.code for item in sizing.findings if item.status == "missing"
        ],
        "estimated_findings": [
            item.code for item in sizing.findings if item.status == "estimated_pass"
        ],
        "flight_termination": flight.termination_reason,
        "flight_fidelity": flight.fidelity,
        "assembly_id": assembly.id,
        "physical_validation": False,
        "sizing_artifact_sha256": sizing.artifact_sha256,
        "flight_artifact_sha256": flight.artifact_sha256,
        "wind_tunnel": tunnel.as_dict(),
        "flight_simulation": {
            key: value
            for key, value in flight.as_dict().items()
            if key != "trace"
        },
        "interference": interference.as_dict(),
        # Private handles for kit emission — stripped before JSON reports.
        "_assembly": assembly,
        "_sizing": sizing,
    }


def _project_codesign(
    design: Design,
    brief: AutonomousDesignBrief | None = None,
) -> dict[str, Any]:
    from physical_agent.fel.codesign import compile_program

    if not design.compiler_programs:
        return {"ok": False, "error": "no compiler program on FEL design"}
    try:
        assembly, result, _graph = compile_program(design)
    except Exception as exc:  # noqa: BLE001 — typed into report
        return {
            "ok": False,
            "backend": "fel.compile_program",
            "error": f"{type(exc).__name__}: {exc}",
            "physical_validation": False,
        }
    free_standing = bool(getattr(assembly, "free_standing", False))
    if free_standing:
        _set_param(
            design,
            "mechanism",
            "free_standing",
            _exact("Dimensionless", 1.0, "1", "1"),
        )
        _attach_evidence(
            design,
            "free_standing_declared",
            assurance="assumed",
            source="fel.compile_program",
            detail=(
                "compiled assembly is free_standing; hold/gait/HIL evidence still "
                "missing; physical_validation=false"
            ),
            under={"body_plan_seed": 1},
        )
    if result.get("compiler_passed"):
        _attach_evidence(
            design,
            "dof_min",
            assurance="simulated",
            source="fel.compile_program",
            detail="codesign morphology compiled; FEL releasable still gated by assurance",
            under={"goal_brief": 1} if not free_standing else {"body_plan_seed": 1},
        )
        # Mark mechanism dof from morphology when available.
        dof = None
        for row in (result.get("coverage") or {}).get("rows") or []:
            if row.get("requirement") == "dof_min":
                dof = row
        _ = dof
    elif free_standing and assembly.instances:
        # Morphology compiled enough for a kit even when packaging/drives fail.
        _attach_evidence(
            design,
            "dof_min",
            assurance="simulated",
            source="fel.compile_program",
            detail=(
                "free-standing morphology produced an assembly; packaging/drive "
                "gates may still fail — not fab-ready, physical_validation=false"
            ),
            under={"body_plan_seed": 1},
        )
    claim_evidence: dict[str, Any] = {}
    if brief is not None and assembly.instances:
        claim_evidence = _attach_functional_claim_evidence(
            design, assembly, brief=brief
        )
    capability_report: dict[str, Any] | None = None
    if brief is not None and assembly.instances and _wants_arm_with_hand(brief):
        capability_report = _stamp_capability_from_brief(assembly, brief)
    return {
        "ok": bool(result.get("compiler_passed")) or (free_standing and bool(assembly.instances)),
        "backend": "fel.compile_program",
        "compiler_passed": result.get("compiler_passed"),
        "fel_releasable": result.get("fel_releasable"),
        "instance_count": len(assembly.instances),
        "free_standing": free_standing,
        "physical_validation": False,
        "output_fel_sha256": result.get("output_fel_sha256"),
        "assembly_id": assembly.id,
        "functional_claims": claim_evidence,
        "capability_requirements": capability_report,
        "_assembly": assembly,
    }


def _stamp_capability_from_brief(
    assembly: Any,
    brief: AutonomousDesignBrief,
) -> dict[str, Any]:
    """Stamp CapabilityBrief requirements after codesign; check honestly."""

    from physical_agent.hardware.morphology_brief import (
        capability_gate_passed,
        parse_capability_brief,
        parse_morphology_brief,
        stamp_capability_requirements,
    )
    from physical_agent.hardware.requirements import check_requirements

    morph = parse_morphology_brief(
        brief.goal,
        template=brief.template,
        reach_m=brief.reach_m,
        free_standing=brief.free_standing,
    )
    capability = parse_capability_brief(
        brief.goal,
        morph,
        payload_kg=brief.payload_kg,
        reach_m=brief.reach_m or morph.reach_m,
        dof_min=brief.dof_min,
    )
    stamped = stamp_capability_requirements(assembly, capability)
    report = check_requirements(assembly, fast=True)
    payload = report.as_dict()
    payload["assumptions"] = list(capability.assumptions)
    payload["capability_gate_passed"] = capability_gate_passed(payload)
    payload["stamped"] = stamped
    payload["physical_validation"] = False
    assembly.parameter_records["capability_brief"] = {
        "schema": "franklin.capability_brief.v1",
        "grasp_dof_min": capability.grasp_dof_min,
        "fingertip_force_min_n": capability.fingertip_force_min_n,
        "reach_span_min_m": capability.reach_span_min_m,
        "payload_kg": capability.payload_kg,
        "dof_count_min": capability.dof_count_min,
        "assumptions": list(capability.assumptions),
        "capability_gate_passed": payload["capability_gate_passed"],
        "physical_validation": False,
    }
    return payload


def _attach_functional_claim_evidence(
    design: Design,
    assembly: Any,
    *,
    brief: AutonomousDesignBrief,
) -> dict[str, Any]:
    """Run hold / optional walk against the compiled assembly; never assume pass."""

    report: dict[str, Any] = {
        "locomotion_hold": None,
        "locomotion_walk": None,
        "payload_capacity": None,
        "physical_validation": False,
    }
    req_names = {item.name for item in design.requirements}
    free_standing = bool(getattr(assembly, "free_standing", False))
    if "locomotion_hold" in req_names and free_standing:
        try:
            from physical_agent.hardware.articulated import simulate_free_base_hold

            targets: dict[str, float] = {}
            for mate in assembly.mates:
                if mate.joint == "fixed":
                    continue
                limits = mate.limits or (0.0, 0.0)
                if limits[0] is None or limits[1] is None:
                    continue
                lo, hi = float(limits[0]), float(limits[1])
                if lo < 0.0 < hi:
                    targets[mate.child] = 0.0
                elif hi <= 0.0:
                    targets[mate.child] = max(lo, min(0.0, hi))
                else:
                    targets[mate.child] = min(hi, max(0.0, lo))
            hold = simulate_free_base_hold(
                assembly,
                targets or None,
                duration_s=0.5,
                samples=3_000,
                tip_tilt_deg=35.0,
            )
            evidence = hold.get("failure_evidence") or {}
            balance = hold.get("motion_balance") or {}
            passed = bool(evidence.get("passed", hold.get("ok")))
            detail = (
                f"free_base_hold passed={passed}; tipped={balance.get('tipped')}; "
                f"max_tilt_deg={balance.get('max_tilt_deg')}; "
                "estimated — not gait, not physical_validation"
            )
            report["locomotion_hold"] = {
                "passed": passed,
                "detail": detail,
                "physical_validation": False,
            }
            if passed:
                _attach_evidence(
                    design,
                    "locomotion_hold",
                    assurance="simulated",
                    source="articulated.simulate_free_base_hold",
                    detail=detail,
                    under={"body_plan_seed": 1},
                )
            else:
                _attach_evidence(
                    design,
                    "locomotion_hold",
                    assurance="unresolved",
                    source="articulated.simulate_free_base_hold",
                    detail=detail,
                    under={"body_plan_seed": 1},
                )
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            report["locomotion_hold"] = {
                "passed": False,
                "error": detail,
                "physical_validation": False,
            }
            _attach_evidence(
                design,
                "locomotion_hold",
                assurance="unresolved",
                source="articulated.simulate_free_base_hold",
                detail=detail,
                under={"body_plan_seed": 1},
            )

    payload = _payload_kg(brief)
    if "payload_capacity" in req_names and payload > 0.0:
        try:
            from physical_agent.hardware.mjcf import simulate_assembly

            simulation = simulate_assembly(
                assembly,
                duration_s=1.0,
                payload_kg=payload,
                samples=8_000,
            )
            passed = bool(simulation.upright and simulation.settled)
            detail = (
                f"tip payload_kg={payload}; upright={simulation.upright}; "
                f"settled={simulation.settled}; tilt_deg={simulation.tilt_deg}; "
                "welded-joint MuJoCo tip load (stands_with_payload path) — "
                "estimated, not physical_validation"
            )
            report["payload_capacity"] = {
                "passed": passed,
                "payload_kg": payload,
                "tilt_deg": simulation.tilt_deg,
                "detail": detail,
                "physical_validation": False,
            }
            _attach_evidence(
                design,
                "payload_capacity",
                assurance="simulated" if passed else "unresolved",
                source="mjcf.simulate_assembly",
                detail=detail,
                under={"goal_brief": 1},
            )
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            report["payload_capacity"] = {
                "passed": False,
                "payload_kg": payload,
                "error": detail,
                "physical_validation": False,
            }
            _attach_evidence(
                design,
                "payload_capacity",
                assurance="unresolved",
                source="mjcf.simulate_assembly",
                detail=detail,
                under={"goal_brief": 1},
            )

    if "locomotion_walk" in req_names:
        if not brief.run_walk_check:
            detail = (
                "walk claim present; run_walk_check=false skipped "
                "walk.execute_plan (walk.verify is FH-1 only)"
            )
            report["locomotion_walk"] = {
                "passed": False,
                "skipped": True,
                "detail": detail,
                "physical_validation": False,
            }
            _attach_evidence(
                design,
                "locomotion_walk",
                assurance="unresolved",
                source="autonomous_designer.walk_claim",
                detail=detail,
                under={"goal_brief": 1},
            )
        else:
            try:
                from physical_agent.hardware.footstep import LegGeometry, plan_footsteps
                from physical_agent.hardware.walk import execute_plan
                from physical_agent.hardware.world import generate_world

                foot_names = tuple(
                    name
                    for name in ("l_foot", "r_foot")
                    if assembly.instance(name) is not None
                )
                if len(foot_names) < 2:
                    detail = (
                        f"walk.execute_plan needs l_foot/r_foot; found {foot_names}"
                    )
                    report["locomotion_walk"] = {
                        "passed": False,
                        "detail": detail,
                        "physical_validation": False,
                    }
                    _attach_evidence(
                        design,
                        "locomotion_walk",
                        assurance="unresolved",
                        source="walk.execute_plan",
                        detail=detail,
                        under={"body_plan_seed": 1},
                    )
                else:
                    plan = plan_footsteps(
                        generate_world("flat", seed=brief.seed),
                        leg=LegGeometry(max_step_length_m=0.20, max_step_rise_m=0.10),
                        goal_m=(0.4, 0.0),
                        max_steps=2,
                    )
                    outcome = execute_plan(
                        assembly,
                        plan,
                        generate_world("flat", seed=brief.seed),
                        foot_bodies=foot_names,
                    )
                    passed = (
                        int(outcome.steps_taken) >= 1 and not bool(outcome.fell_over)
                    )
                    detail = (
                        f"steps_taken={outcome.steps_taken}; "
                        f"distance_m={outcome.distance_travelled_m}; "
                        f"fell_over={outcome.fell_over}; "
                        f"max_tilt_deg={outcome.maximum_tilt_deg}; "
                        "estimated — not physical_validation"
                    )
                    report["locomotion_walk"] = {
                        "passed": passed,
                        "steps_taken": outcome.steps_taken,
                        "fell_over": outcome.fell_over,
                        "detail": detail,
                        "physical_validation": False,
                    }
                    _attach_evidence(
                        design,
                        "locomotion_walk",
                        assurance="simulated" if passed else "unresolved",
                        source="walk.execute_plan",
                        detail=detail,
                        under={"body_plan_seed": 1},
                    )
            except Exception as exc:  # noqa: BLE001
                detail = f"{type(exc).__name__}: {exc}"
                report["locomotion_walk"] = {
                    "passed": False,
                    "error": detail,
                    "physical_validation": False,
                }
                _attach_evidence(
                    design,
                    "locomotion_walk",
                    assurance="unresolved",
                    source="walk.execute_plan",
                    detail=detail,
                    under={"body_plan_seed": 1},
                )
    return report


def _public_projections(projections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop private assembly/sizing handles before JSON serialization."""

    return [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in projections
    ]


def _pick_kit_assembly(
    projections: list[dict[str, Any]],
) -> tuple[Any | None, dict[str, Any] | None]:
    """Prefer aerial assembly+sizing; otherwise first codesign assembly."""

    aerial = next(
        (
            item
            for item in projections
            if item.get("backend") == "aerial.design_multirotor" and item.get("_assembly") is not None
        ),
        None,
    )
    if aerial is not None:
        return aerial.get("_assembly"), aerial
    mechanism = next(
        (
            item
            for item in projections
            if item.get("backend") == "fel.compile_program"
            and item.get("_assembly") is not None
        ),
        None,
    )
    if mechanism is not None:
        return mechanism.get("_assembly"), mechanism
    return None, None


def _apply_capability_fab_gate(
    assembly: Any,
    fab_loop: dict[str, Any],
    *,
    kit_dir: Path,
) -> dict[str, Any] | None:
    """Re-check goal capability requirements; block fab_ready when unmet/missing."""

    from physical_agent.hardware.morphology_brief import (
        CAPABILITY_GATE_KINDS,
        capability_gate_passed,
    )
    from physical_agent.hardware.requirements import check_requirements, get_requirements

    records = get_requirements(assembly)
    cap_ids = {
        item.id
        for item in records
        if item.kind in CAPABILITY_GATE_KINDS
        and (item.id.startswith("cap_") or item.id.startswith("morph_"))
    }
    if not cap_ids and "capability_brief" not in (assembly.parameter_records or {}):
        return None
    report = check_requirements(assembly, fast=True)
    report_payload = report.as_dict()
    gate_ok = capability_gate_passed(report_payload)
    (kit_dir / "capability_requirements.json").write_text(
        json.dumps(report_payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    updated = dict(fab_loop)
    updated["capability_requirements"] = report_payload
    updated["capability_gate_passed"] = gate_ok
    if not gate_ok:
        causes = list(updated.get("causes") or [])
        for row in report.results:
            if row.id not in cap_ids and not str(row.id).startswith("cap_"):
                continue
            if row.passed and row.evaluated:
                continue
            code = f"capability:{row.kind}"
            if code not in causes:
                causes.append(code)
        updated["causes"] = causes
        updated["fab_ready"] = False
        if updated.get("status") == "success":
            updated["status"] = "blocked"
        updated["detail"] = (
            str(updated.get("detail") or "")
            + "; capability requirements unmet or missing evidence"
        ).strip("; ")
        updated["note"] = (
            "Part-0 fab gates may pass, but goal capability requirements "
            "(grasp DoF / fingertip force / reach / payload) did not — "
            "physical_validation remains false"
        )
    return {
        "fab_loop": updated,
        "capability_report": report_payload,
        "capability_gate_passed": gate_ok,
    }


def _emit_kit_package(
    assembly: Any,
    *,
    workspace: Path,
    durable_name: str,
    status: str,
    unmet: list[str],
    aerial_projection: dict[str, Any] | None = None,
    max_fab_revisions: int = 3,
) -> dict[str, Any]:
    """Adopt assembly into a session and write shopping/build/STL kit artifacts.

    For non-aerial kits, seeds fabrication exports/process, closes remaining
    Part-0 fab gates when possible (spacers/harness/power/traveler/structural
    waiver), then runs the task-shaped fab_ready loop (judge → revise causes →
    re-judge). Never claims physical_validation, gait, or HIL.
    """

    from physical_agent.adapters.cad import CadBackendUnavailable
    from physical_agent.hardware.design_session import DesignSession
    from physical_agent.hardware.editor import EditSession

    kit_dir = workspace / "artifacts" / "kits" / durable_name
    kit_dir.mkdir(parents=True, exist_ok=True)
    stl_dir = kit_dir / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)

    session = DesignSession(
        session_id=f"kit-{uuid.uuid4().hex[:12]}",
        workspace=workspace,
        editor=EditSession(assembly.model_copy(deep=True)),
    )
    session.editor.replace_assembly(session.editor.assembly)
    live = session.editor.assembly

    fab_close_report: dict[str, Any] | None = None
    if (aerial_projection or {}).get("_sizing") is None:
        try:
            fab_close_report = session.close_fab_readiness(
                output_dir=str(kit_dir), evaluate=False
            )
            live = session.editor.assembly
        except Exception as exc:  # noqa: BLE001
            fab_close_report = {
                "ok": False,
                "fab_ready": False,
                "physical_validation": False,
                "detail": f"{type(exc).__name__}: {exc}",
            }

    stl_results: dict[str, Any] = {}
    stl_errors: list[str] = []
    try:
        stl_results["assembly"] = session.export_stl(
            path=stl_dir / f"{_slug(live.id or live.name or 'assembly')}.stl",
            mode="assembly",
        )
    except (CadBackendUnavailable, Exception) as exc:  # noqa: BLE001
        stl_errors.append(f"assembly STL: {type(exc).__name__}: {exc}")
        try:
            mesh = live.mesh()
            fallback = stl_dir / f"{_slug(live.id or live.name or 'assembly')}_kernel.stl"
            fallback.write_bytes(mesh.to_stl_binary())
            stl_results["assembly_kernel_fallback"] = {
                "ok": True,
                "path": str(fallback),
                "fidelity": "estimated",
                "note": "CadQuery STL failed; wrote native mesh triangulation",
            }
        except Exception as fallback_exc:  # noqa: BLE001
            stl_errors.append(
                f"kernel STL fallback: {type(fallback_exc).__name__}: {fallback_exc}"
            )
    try:
        stl_results["parts"] = session.export_stl(path=stl_dir / "parts", mode="parts")
    except (CadBackendUnavailable, Exception) as exc:  # noqa: BLE001
        stl_errors.append(f"parts STL: {type(exc).__name__}: {exc}")

    fabrication_pkg: dict[str, Any] | None = None
    if (aerial_projection or {}).get("_sizing") is None:
        try:
            from physical_agent.hardware.fabrication import write_fabrication_package

            fabrication_pkg = write_fabrication_package(live, kit_dir / "fabrication")
        except Exception as exc:  # noqa: BLE001
            stl_errors.append(f"fabrication package: {type(exc).__name__}: {exc}")

    shopping = session.shopping_list()
    guide = session.build_guide()
    (kit_dir / "shopping_list.md").write_text(
        str(shopping.get("markdown") or ""), encoding="utf-8"
    )
    (kit_dir / "shopping_list.json").write_text(
        json.dumps(
            {key: value for key, value in shopping.items() if key != "markdown"},
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    (kit_dir / "build_guide.md").write_text(
        str(guide.get("markdown") or ""), encoding="utf-8"
    )
    (kit_dir / "build_plan.json").write_text(
        json.dumps(guide.get("build_plan") or {}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (kit_dir / "assembly.json").write_text(
        json.dumps(live.model_dump(mode="json"), indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    try:
        from physical_agent.hardware.fabrication_readiness import _fabricate_instances

        fabricate_ids = set(_fabricate_instances(live))
        order_ids = [
            inst.instance_id
            for inst in live.instances
            if inst.instance_id not in fabricate_ids
        ]
        stl_role_manifest = {
            "schema": "franklin.kit.stl_roles.v1",
            "fidelity": "estimated",
            "physical_validation": False,
            "fabricate_instances": sorted(fabricate_ids),
            "order_instances": sorted(order_ids),
            "note": (
                "fabricate instances are custom geometry (frame/print); "
                "order instances are catalogue designations — no prices/checkout"
            ),
        }
        (stl_dir / "fabricate_vs_order.json").write_text(
            json.dumps(stl_role_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        stl_results["fabricate_vs_order"] = stl_role_manifest
    except Exception as exc:  # noqa: BLE001
        stl_errors.append(f"stl roles: {type(exc).__name__}: {exc}")

    aerial_pkg: dict[str, Any] | None = None
    assembly_pkg: dict[str, Any] | None = None
    shop_readiness: dict[str, Any] | None = None
    fab_readiness: dict[str, Any] | None = None
    fab_loop: dict[str, Any] | None = None
    shop_buildable = False
    sizing = (aerial_projection or {}).get("_sizing")
    if sizing is not None:
        from physical_agent.hardware.aerial_build import write_aerial_build_package

        aerial_dir = kit_dir / "aerial_build"
        aerial_pkg = write_aerial_build_package(
            sizing,
            live,
            aerial_dir,
            wind=(aerial_projection or {}).get("wind_tunnel"),
            flight=(aerial_projection or {}).get("flight_simulation"),
            interference=(aerial_projection or {}).get("interference"),
        )
        shop_buildable = bool(
            shopping.get("complete") and (aerial_pkg.get("bom") or {}).get("build_ready")
        )
    else:
        from physical_agent.hardware.assembly_build import write_assembly_build_package

        assembly_dir = kit_dir / "assembly_build"
        assembly_pkg = write_assembly_build_package(live, assembly_dir)
        # Task-shaped fab loop (judge → revise typed causes → re-judge).
        # close_fab_readiness already ran with evaluate=False above.
        from physical_agent.hardware.fab_ready_loop import run_fab_ready_loop

        fab_loop = run_fab_ready_loop(
            session,
            max_revisions=max_fab_revisions,
            output_dir=kit_dir,
            seed_close=False,
            write_fabrication=True,
        )
        live = session.editor.assembly
        if fab_close_report is not None:
            fab_close_report = dict(fab_close_report)
            fab_close_report["fab_ready_loop"] = fab_loop
        shop_buildable = bool(fab_loop.get("shop_buildable")) and bool(
            shopping.get("complete")
        )
        shop_readiness = {
            "fab_ready": bool(fab_loop.get("shop_buildable")),
            "shop_buildable": bool(fab_loop.get("shop_buildable")),
            "physical_validation": False,
            "source": "fab_ready_loop",
        }
        last_attempt = (fab_loop.get("attempts") or [{}])[-1]
        fab_readiness = last_attempt.get("readiness") or {
            "fab_ready": bool(fab_loop.get("fab_ready")),
            "causes": list(fab_loop.get("causes") or []),
            "physical_validation": False,
        }
        (kit_dir / "shop_readiness.json").write_text(
            json.dumps(shop_readiness, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        (kit_dir / "fab_readiness.json").write_text(
            json.dumps(fab_readiness, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        (kit_dir / "fab_ready_loop.json").write_text(
            json.dumps(fab_loop, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        # Capability gates from goal-derived requirements (hand+arm briefs).
        # Unmet / missing fingertip force must not fab-green a wrong morphology.
        capability_gate = _apply_capability_fab_gate(live, fab_loop, kit_dir=kit_dir)
        if capability_gate is not None:
            fab_loop = capability_gate["fab_loop"]
            if fab_close_report is not None:
                fab_close_report = dict(fab_close_report)
                fab_close_report["capability_requirements"] = capability_gate.get(
                    "capability_report"
                )
                fab_close_report["fab_ready"] = bool(fab_loop.get("fab_ready"))
            shop_buildable = bool(fab_loop.get("shop_buildable")) and bool(
                shopping.get("complete")
            )
            shop_readiness = {
                "fab_ready": bool(fab_loop.get("shop_buildable")),
                "shop_buildable": bool(fab_loop.get("shop_buildable")),
                "physical_validation": False,
                "source": "fab_ready_loop",
                "capability_gate_passed": capability_gate.get("capability_gate_passed"),
            }
            last_attempt = (fab_loop.get("attempts") or [{}])[-1]
            fab_readiness = last_attempt.get("readiness") or {
                "fab_ready": bool(fab_loop.get("fab_ready")),
                "causes": list(fab_loop.get("causes") or []),
                "physical_validation": False,
            }
            (kit_dir / "shop_readiness.json").write_text(
                json.dumps(shop_readiness, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            (kit_dir / "fab_readiness.json").write_text(
                json.dumps(fab_readiness, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            (kit_dir / "fab_ready_loop.json").write_text(
                json.dumps(fab_loop, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        # Refresh assembly build after loop revisions.
        assembly_pkg = write_assembly_build_package(live, assembly_dir)
        if fab_close_report is not None:
            fab_close_report = dict(fab_close_report)
            fab_close_report["fab_ready"] = bool(fab_loop.get("fab_ready"))
            fab_close_report["ok"] = bool(fab_loop.get("fab_ready"))
            fab_close_report["causes"] = list(fab_loop.get("causes") or [])
            fab_close_report["fabrication_readiness"] = fab_readiness
            (kit_dir / "fab_close.json").write_text(
                json.dumps(fab_close_report, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

    unmet_list = unmet or []
    free_standing = bool(getattr(live, "free_standing", False))
    not_flight_ready = status != "passed" or bool(unmet_list)
    if aerial_pkg is not None:
        not_flight_ready = True
    not_fab_ready = True
    if assembly_pkg is not None:
        not_fab_ready = not bool((assembly_pkg.get("bom") or {}).get("fab_ready"))
    elif aerial_pkg is not None:
        not_fab_ready = True

    order_lines: list[str] = []
    fabricate_lines: list[str] = []
    unresolved_lines: list[str] = []

    def _append_shop_row(
        bucket: list[str], line: dict[str, Any], *, role: str | None = None
    ) -> None:
        designation = (
            line.get("order_as")
            or line.get("type_this")
            or line.get("designation")
            or line.get("part_number")
            or line.get("name")
            or line.get("part_id")
            or "?"
        )
        qty = line.get("quantity", 1)
        row = f"- qty {qty}: `{designation}`"
        if role:
            row = f"{row} ({role})"
        if row not in bucket:
            bucket.append(row)

    for line in shopping.get("order") or []:
        _append_shop_row(order_lines, line if isinstance(line, dict) else {})
    for line in shopping.get("fabricate") or []:
        _append_shop_row(fabricate_lines, line if isinstance(line, dict) else {})
    for line in shopping.get("unresolved") or []:
        _append_shop_row(unresolved_lines, line if isinstance(line, dict) else {})

    for line in shopping.get("lines") or []:
        if not isinstance(line, dict):
            continue
        resolution = str(line.get("resolution") or "")
        if resolution == "fabricate":
            _append_shop_row(fabricate_lines, line)
        elif resolution in {"order", "designation"}:
            _append_shop_row(order_lines, line)

    aerial_bom_lines = ((aerial_pkg or {}).get("bom") or {}).get("lines") or []
    for line in aerial_bom_lines:
        if not isinstance(line, dict):
            continue
        resolution = str(line.get("resolution") or "")
        role = str(line.get("role") or "part")
        if resolution == "fabricate":
            _append_shop_row(fabricate_lines, line, role=role)
        elif resolution == "order":
            _append_shop_row(order_lines, line, role=role)

    assembly_bom_lines = ((assembly_pkg or {}).get("bom") or {}).get("lines") or []
    for line in assembly_bom_lines:
        if not isinstance(line, dict):
            continue
        resolution = str(line.get("resolution") or "")
        role = str(line.get("role") or "part")
        if resolution == "fabricate":
            _append_shop_row(fabricate_lines, line, role=role)
        elif resolution in {"order", "designation"}:
            _append_shop_row(order_lines, line, role=role)

    stl_fabricate_note = ""
    roles = stl_results.get("fabricate_vs_order") or {}
    if isinstance(roles, dict) and roles.get("fabricate_instances"):
        stl_fabricate_note = (
            "Parts STL fabricate instances: "
            + ", ".join(f"`{item}`" for item in roles["fabricate_instances"])
        )
    else:
        parts_stl = stl_results.get("parts") or {}
        if isinstance(parts_stl, dict):
            fabricated_instances = parts_stl.get("fabricate_instances") or parts_stl.get(
                "custom_instances"
            )
            if fabricated_instances:
                stl_fabricate_note = (
                    "Parts STL fabricate instances: "
                    + ", ".join(f"`{item}`" for item in fabricated_instances)
                )

    warnings_block = [
        "- This package does **not** claim airworthiness, full fab_ready release,",
        "  locomotion, or physical validation.",
        "- Shopping lists name catalogue designations when grounded; they do not",
        "  invent prices, checkout, or missing fastener vendor SKUs (ISO",
        "  designations only when the fastener schedule is populated).",
    ]
    if shop_buildable:
        warnings_block.append(
            "- **Shop-buildable:** buy/make BOM, mechanical interfaces, exports, "
            "and fab process closed under the shop gate set."
        )
    else:
        warnings_block.append(
            "- **Not shop-buildable yet:** see `shop_readiness.json` for open "
            "shop gates (mates, exports, or process)."
        )
    if aerial_pkg is not None:
        warnings_block.extend(
            [
                "- Single-prop layouts may use **estimated** control vanes / reaction",
                "  torque for attitude — still not measured aero and not flight-ready.",
                (
                    "- **Not flight-ready:** episode status is blocked or provisional."
                    if not_flight_ready
                    else "- Episode assessed releasable under FEL demands — still not physical validation."
                ),
            ]
        )
    if free_standing:
        hold = ((fab_close_report or {}).get("steps") or {}).get("free_base_hold") or {}
        hold_passed = bool(hold.get("passed"))
        if hold_passed:
            hold_line = (
                "- Part-0 **fab_ready** closed via fab_close (spacers/harness/power/"
                "structural waiver/traveler). Free-base hold **passed** (estimated) — "
                "still not gait, not physical validation, not walkable."
            )
        elif hold:
            hold_line = (
                "- Part-0 **fab_ready** closed via fab_close (spacers/harness/power/"
                "structural waiver/traveler). Free-base hold tip/balance **failed** and "
                "was recorded — not physical validation, not walkable."
            )
        else:
            hold_line = (
                "- Part-0 **fab_ready** closed via fab_close (spacers/harness/power/"
                "structural waiver/traveler). Free-base hold not recorded — "
                "not physical validation, not walkable."
            )
        warnings_block.extend(
            [
                "- Free-standing multi-limb kits are **not locomotion-validated** and",
                "  are **not walkable** claims; gait/HIL remain open.",
                (
                    "- Full **fab_ready** (harness/power/traveler/structural) remains open."
                    if not_fab_ready
                    else hold_line
                ),
            ]
        )
    elif assembly_pkg is not None:
        warnings_block.append(
            "- **Not fab-ready** unless Part-0 fabrication gates pass (see assembly_build/)."
            if not_fab_ready
            else "- assembly_build reports fab_ready for Part-0 gates only — not physical validation."
        )

    readme = "\n".join(
        [
            f"# Provisional kit package — `{durable_name}`",
            "",
            f"Autonomous status: **{status}**",
            "",
            f"Shop-buildable: **{str(shop_buildable).lower()}**",
            "",
            f"Full fab_ready: **{str(not not_fab_ready).lower()}**",
            "",
            "`physical_validation`: **false**",
            "",
            "STLs are triangulated **compile output**. STEP/JSON (and the FEL",
            "design) remain the source of truth.",
            "",
            "## ORDER (catalogue designations)",
            "",
            "Grounded designations to type into a supplier search. No prices,",
            "carts, or invented McMaster/MISUMI SKUs.",
            "",
            *(order_lines if order_lines else ["- (none listed — see shopping_list.md)"]),
            "",
            "## FABRICATE / PRINT (custom geometry)",
            "",
            "Custom frame and other fabricate parts. Print or machine from the",
            "STL/STEP compile output; the frame is not a catalogue order line.",
            "",
            *(
                fabricate_lines
                if fabricate_lines
                else ["- (none listed — custom STLs under `stl/` when present)"]
            ),
            "",
            *(
                [
                    "## Unresolved",
                    "",
                    *unresolved_lines,
                    "",
                ]
                if unresolved_lines
                else []
            ),
            *([stl_fabricate_note, ""] if stl_fabricate_note else []),
            "## Unmet / open requirements",
            "",
            *(
                [f"- `{code}`" for code in unmet_list]
                if unmet_list
                else ["- (none listed on final assessment)"]
            ),
            "",
            "## Warnings",
            "",
            *warnings_block,
            "",
        ]
    )
    (kit_dir / "README.md").write_text(readme, encoding="utf-8")

    written = sorted(str(path) for path in kit_dir.rglob("*") if path.is_file())
    if aerial_pkg is not None:
        build_ready = (aerial_pkg.get("bom") or {}).get("build_ready")
    elif assembly_pkg is not None:
        build_ready = (assembly_pkg.get("bom") or {}).get("build_ready")
    else:
        build_ready = shopping.get("complete")
    payload = {
        "ok": True,
        "kit_dir": str(kit_dir.resolve()),
        "session_id": session.session_id,
        "status": status,
        "shopping_complete": bool(shopping.get("complete")),
        "build_guide_ok": bool(guide.get("ok")),
        "build_ready": build_ready,
        "shop_buildable": shop_buildable,
        "shop_readiness": {
            "passed": shop_buildable,
            "gates": [
                {
                    "id": gate.get("id"),
                    "passed": gate.get("passed"),
                    "detail": gate.get("detail"),
                }
                for gate in (shop_readiness or {}).get("gates") or []
            ],
            "causes": (shop_readiness or {}).get("causes") or [],
        }
        if shop_readiness is not None
        else None,
        "fab_ready": (
            bool((fab_loop or {}).get("fab_ready"))
            if fab_loop is not None
            else (
                False
                if assembly_pkg is None
                else bool((assembly_pkg.get("bom") or {}).get("fab_ready"))
            )
        ),
        "fab_ready_loop": fab_loop,
        "fab_close": fab_close_report,
        "fab_readiness": fab_readiness,
        "aerial_build_package": aerial_pkg,
        "assembly_build_package": assembly_pkg,
        "fabrication_package": {
            "ok": True,
            "output_dir": (fabrication_pkg or {}).get("output_dir"),
            "written_files": (fabrication_pkg or {}).get("written_files"),
        }
        if fabrication_pkg is not None
        else None,
        "stl": stl_results,
        "stl_errors": stl_errors,
        "written_files": written,
        "unmet": unmet_list,
        "not_flight_ready": not_flight_ready if aerial_pkg is not None else None,
        "not_fab_ready": not_fab_ready,
        "free_standing": free_standing,
        "order_vs_fabricate": {
            "order_line_count": len(order_lines),
            "fabricate_line_count": len(fabricate_lines),
            "unresolved_line_count": len(unresolved_lines),
        },
        "fidelity": "estimated",
        "physical_validation": False,
        "warnings": [
            "Provisional kit package — not physical validation.",
            "STLs are compile output; STEP/JSON remain authoritative.",
            "ORDER vs FABRICATE/PRINT sections are designations only — no checkout.",
        ],
    }
    if shop_buildable:
        payload["warnings"].append(
            "Shop-buildable under the shop gate set; full fab_ready and "
            "physical_validation remain separate."
        )
    else:
        payload["warnings"].append(
            "Not shop-buildable — open shop gates listed in shop_readiness."
        )
    if aerial_pkg is not None and not_flight_ready:
        payload["warnings"].append(
            "Episode blocked or provisional; do not treat this kit as flight-ready."
        )
    if free_standing:
        payload["warnings"].append(
            "Free-standing kit is not locomotion-validated and not a walkable claim."
        )
    if not_fab_ready:
        payload["warnings"].append(
            "Not fab_ready — Part-0 fabrication gates remain open."
        )
    elif assembly_pkg is not None:
        payload["warnings"].append(
            "Part-0 fab_ready closed via fab_close — still not physical validation, "
            "gait, or HIL."
        )
    payload["artifact_sha256"] = _sha256(
        {
            "kit_dir": payload["kit_dir"],
            "status": status,
            "written": written,
            "unmet": unmet_list,
            "stl_errors": stl_errors,
            "shop_buildable": shop_buildable,
        }
    )
    return payload

def _revise_fel(design: Design, *, revision: int, domain: DomainHint) -> Design:
    """Deterministic FEL revision — never weakens requirement demands."""

    revised = Design.model_validate(design.model_dump(mode="json"))
    # Keep durable DesignStore name stable so history compounds under one folder.
    revised.assumptions.append(
        Assumption(
            name=f"revision_{revision}",
            statement=(
                f"autonomous revision {revision}: bump declared loads/sections; "
                "requirements and demanded assurance are unchanged"
            ),
        )
    )
    if domain == "aerial":
        vehicle = revised.component("vehicle")
        if vehicle is not None:
            for parameter in vehicle.parameters:
                if parameter.name == "payload_kg" and parameter.value is not None:
                    # Slightly reduce payload demand only as a declared trial —
                    # actually don't weaken requirements. Instead increase T/W demand.
                    pass
                if parameter.name == "thrust_to_weight_min" and parameter.value is not None:
                    # Keep T/W; bump endurance down is weakening. Instead leave and
                    # add an explicit missing-control assumption for single-prop.
                    pass
        attitude_req = next(
            (
                item
                for item in revised.requirements
                if item.name == "attitude_control_authority"
            ),
            None,
        )
        if attitude_req is not None and (
            attitude_req.evidence is None
            or attitude_req.evidence.assurance == "unresolved"
        ):
            revised.assumptions.append(
                Assumption(
                    name=f"control_gap_r{revision}",
                    statement=(
                        "attitude_control_authority remains unmet until estimated "
                        "control_vanes / reaction_torque bounds or measured "
                        "actuation evidence is attached"
                    ),
                )
            )
    elif domain == "mechanism" and revised.compiler_programs:
        program = revised.compiler_programs[0]
        spec = json.loads(json.dumps(program.specification))
        morphology = spec.get("functional_morphology")
        if isinstance(morphology, dict) and morphology.get("segments"):
            for segment in morphology["segments"]:
                section = list(segment.get("section_m") or [0.03, 0.03])
                segment["section_m"] = [
                    float(section[0]) * (1.0 + 0.05 * revision),
                    float(section[1]) * (1.0 + 0.05 * revision),
                ]
                wall = segment.get("wall_thickness_m")
                if wall is not None:
                    segment["wall_thickness_m"] = float(wall) * (1.0 + 0.05 * revision)
            program.specification = spec
            program.identifier = f"{program.identifier}_r{revision}"
        else:
            intent = spec.get("architecture_intent") or {}
            for chain in intent.get("chains") or []:
                end = list(chain.get("end_offset_m") or [0.2, 0.0, 0.0])
                end[0] = float(end[0]) * (1.0 + 0.1 * revision)
                chain["end_offset_m"] = end
                section = ((chain.get("section") or {}).get("section_m")) or [0.03, 0.03]
                chain["section"] = {
                    "method": "explicit",
                    "section_m": [float(section[0]) * 1.1, float(section[1]) * 1.1],
                }
            program.specification = spec
            program.identifier = f"{program.identifier}_r{revision}"
    else:
        artifact = revised.component("artifact")
        if artifact is not None:
            revised.assumptions.append(
                Assumption(
                    name=f"still_unrealized_r{revision}",
                    statement=(
                        "generic goal remains unrealized; add a domain projection "
                        "or attach evidence rather than inventing geometry"
                    ),
                )
            )
    return revised


@gated("autonomous_designer.run_fel_episode")
def run_fel_episode(
    design: Design,
    brief: AutonomousDesignBrief,
    *,
    workspace: Path,
    domain: DomainHint,
) -> dict[str, Any]:
    """One FEL elaborate/assess (+ optional backend projection) cycle."""

    elaboration = elaborate(design)
    bindings = [bind_requirement(design, item) for item in design.requirements]
    projections: list[dict[str, Any]] = []
    if brief.project_backends:
        if domain == "aerial" and design.component("vehicle") is not None:
            projections.append(_project_aerial(design, brief, workspace=workspace))
        if domain == "mechanism" and design.compiler_programs:
            projections.append(_project_codesign(design, brief=brief))
    assessment = assess(design)
    return {
        "elaboration": {
            "ok": not any(
                item.get("severity") == "error"
                for item in (elaboration.get("diagnostics") or [])
            ),
            "diagnostics": elaboration.get("diagnostics") or [],
            "determinacy": elaboration.get("determinacy"),
            "content_sha256": elaboration.get("content_sha256"),
        },
        "bindings": bindings,
        "projections": projections,
        "assessment": assessment,
        "fel_sha256": design.content_sha256(),
        "physical_validation": False,
    }


@gated("autonomous_designer.propose_fel_design")
def propose_fel_design(brief: AutonomousDesignBrief | dict[str, Any]) -> dict[str, Any]:
    """Seed a FEL design without running the episode (inspectable proposal)."""

    resolved = (
        brief
        if isinstance(brief, AutonomousDesignBrief)
        else AutonomousDesignBrief.model_validate(brief)
    )
    domain = _infer_domain(resolved)
    design = seed_fel_design(resolved)
    payload = {
        "schema": "franklin.autonomous_designer.fel_proposal.v1",
        "goal": resolved.goal,
        "domain": domain,
        "fel_design": design.model_dump(mode="json"),
        "fel_sha256": design.content_sha256(),
        "fidelity": "declared_fel_seed",
        "physical_validation": False,
        "warnings": [
            "FEL seed is declared structure from the brief, not measured evidence.",
            "Domain backends are optional projections; unmet requirements stay unmet.",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


# Back-compat alias used by older MCP/docs wording.
@gated("autonomous_designer.propose_codesign_sources")
def propose_codesign_sources(brief: AutonomousDesignBrief | dict[str, Any]) -> dict[str, Any]:
    """Propose FEL (and optional codesign program) candidates for a goal."""

    return propose_fel_design(brief)


def _decompose_goal_to_submodules(
    goal: str, domain: DomainHint,
) -> list[dict[str, Any]]:
    """Decompose a goal into independently buildable sub-modules.

    Every machine decomposes into functional sub-modules: structure, actuation,
    electronics, power. The specific sub-modules depend on the domain. This is
    the required first step — no design should be built monolithically.
    """

    from physical_agent.hardware.studio_decompose import decompose_goal

    decomposition = decompose_goal(goal)
    if len(decomposition.subcomponents) >= 2:
        return [
            {
                "id": s.id,
                "title": s.title,
                "goal": s.goal,
                "depends_on": list(s.depends_on),
            }
            for s in decomposition.subcomponents
        ]

    if domain == "aerial":
        return [
            {"id": "airframe", "title": "Airframe", "goal": f"structural frame for: {goal}",
             "depends_on": []},
            {"id": "propulsion", "title": "Propulsion", "goal": f"motors and propellers for: {goal}",
             "depends_on": ["airframe"]},
            {"id": "power", "title": "Power system", "goal": f"battery and power distribution for: {goal}",
             "depends_on": ["airframe"]},
            {"id": "avionics", "title": "Avionics", "goal": f"flight controller and sensors for: {goal}",
             "depends_on": ["airframe", "propulsion", "power"]},
        ]

    return [
        {"id": "frame", "title": "Structural frame", "goal": f"base frame and structure for: {goal}",
         "depends_on": []},
        {"id": "actuation", "title": "Joints and drive", "goal": f"joints, motors, and transmissions for: {goal}",
         "depends_on": ["frame"]},
        {"id": "electronics", "title": "Electronics", "goal": f"controllers, drivers, and wiring for: {goal}",
         "depends_on": ["frame", "actuation"]},
        {"id": "power", "title": "Power supply", "goal": f"power supply or battery for: {goal}",
         "depends_on": ["frame"]},
    ]


@gated("autonomous_designer.run_autonomous_designer")
def run_autonomous_designer(
    brief: AutonomousDesignBrief | dict[str, Any],
    *,
    workspace: Path | str | None = None,
    save_transcript: bool = True,
) -> dict[str, Any]:
    """Run a FEL-first autonomous design episode with sub-module decomposition.

    Every goal is first decomposed into independently buildable sub-modules.
    Each sub-module's requirements are tracked separately so that a failure
    in one module does not destroy work on others. Backend projections
    (aerial sizing / codesign compile) run per sub-module when applicable.

    When ``persist_fel`` / ``resume_prior`` are enabled (defaults), the episode
    compounds through FEL ``DesignStore`` and the creative graph.
    """

    resolved = (
        brief
        if isinstance(brief, AutonomousDesignBrief)
        else AutonomousDesignBrief.model_validate(brief)
    )
    domain = _infer_domain(resolved)
    root = Path(workspace) if workspace is not None else Path("runs") / "autonomous_designer"
    root.mkdir(parents=True, exist_ok=True)

    submodules = _decompose_goal_to_submodules(resolved.goal, domain)

    prior, resume_meta = _load_prior_design(resolved, domain=domain, workspace=root)
    if prior is not None:
        design = prior
    else:
        design = seed_fel_design(resolved)
        design.name = _durable_design_name(resolved, domain)

    cycles: list[dict[str, Any]] = []
    current = run_fel_episode(design, resolved, workspace=root, domain=domain)
    cycles.append({"revision": 0, **current, "design_name": design.name})

    revision = 0
    while (
        resolved.auto_revise
        and not (current.get("assessment") or {}).get("releasable")
        and revision < resolved.max_revisions
    ):
        revision += 1
        design = _revise_fel(design, revision=revision, domain=domain)
        current = run_fel_episode(design, resolved, workspace=root, domain=domain)
        cycles.append({"revision": revision, **current, "design_name": design.name})

    assessment = current.get("assessment") or {}
    releasable = bool(assessment.get("releasable"))
    # Aerial may be provisional when sizing/flight run with estimated attitude
    # actuators; physical_validation stays false either way.
    projections = current.get("projections") or []
    aerial_ok = any(
        item.get("backend") == "aerial.design_multirotor" and item.get("sizing_passed")
        for item in projections
    )
    mechanism_ok = any(
        item.get("backend") == "fel.compile_program" and item.get("compiler_passed")
        for item in projections
    )
    status = "passed" if releasable else "blocked"
    if not releasable and (aerial_ok or mechanism_ok):
        status = "provisional"

    compounding: dict[str, Any] | None = None
    if resolved.persist_fel:
        compounding = _persist_compounding(
            design,
            brief=resolved,
            domain=domain,
            workspace=root,
            status=status,
            assessment=assessment,
            projections=projections,
        )
        if compounding.get("fel_sha256"):
            # Keep report design aligned with the durable saved revision name.
            design = Design.model_validate(design.model_dump(mode="json"))
            design.name = compounding["durable_name"]

    kit_package: dict[str, Any] | None = None
    if resolved.emit_kit_package:
        assembly, source_projection = _pick_kit_assembly(projections)
        if assembly is not None:
            aerial_proj = (
                source_projection
                if (source_projection or {}).get("backend") == "aerial.design_multirotor"
                else None
            )
            try:
                kit_package = _emit_kit_package(
                    assembly,
                    workspace=root,
                    durable_name=_durable_design_name(resolved, domain),
                    status=status,
                    unmet=list(assessment.get("unmet") or []),
                    aerial_projection=aerial_proj,
                )
            except Exception as exc:  # noqa: BLE001 — typed into report
                kit_package = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "physical_validation": False,
                }

    public_projections = _public_projections(projections)
    report = {
        "schema": "franklin.autonomous_designer.report.v1",
        "ok": releasable,
        "status": status,
        "goal": resolved.goal,
        "domain": domain,
        "durable_name": _durable_design_name(resolved, domain),
        "resume": resume_meta,
        "submodules": submodules,
        "fel_design": design.model_dump(mode="json"),
        "fel_sha256": design.content_sha256(),
        "cycles": [
            {
                **{key: value for key, value in cycle.items() if key != "projections"},
                "projections": _public_projections(cycle.get("projections") or []),
            }
            for cycle in cycles
        ],
        "assessment": assessment,
        "projections": public_projections,
        "compounding": compounding,
        "kit_package": kit_package,
        "fidelity": "estimated",
        "physical_validation": False,
        "warnings": [
            "Autonomous designer decomposes goals into sub-modules; build each separately.",
            "Unmet requirements and missing evidence are findings, not failures to hide.",
            "physical_validation remains false until hardware closes the loop.",
            "Compounding uses DesignStore + creative graph; stdlib is not runtime-learned.",
            "Kit packages are provisional compile/shop artifacts, not airworthiness.",
        ],
    }
    report["artifact_sha256"] = _sha256(
        {
            "goal": report["goal"],
            "domain": report["domain"],
            "ok": report["ok"],
            "status": report["status"],
            "fel_sha256": report["fel_sha256"],
            "unmet": assessment.get("unmet"),
            "projection_backends": [item.get("backend") for item in public_projections],
            "resumed": resume_meta.get("resumed"),
            "compounding_sha256": (compounding or {}).get("fel_sha256"),
            "kit_dir": (kit_package or {}).get("kit_dir"),
        }
    )
    if save_transcript:
        path = root / f"{report['artifact_sha256'][:16]}_autonomous_designer.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        report["artifact_path"] = str(path)
    return report


def autonomous_designer_schema() -> dict[str, Any]:
    return AutonomousDesignBrief.model_json_schema()


__all__ = [
    "AutonomousDesignBrief",
    "autonomous_designer_schema",
    "propose_codesign_sources",
    "propose_fel_design",
    "run_autonomous_designer",
    "seed_fel_design",
]
