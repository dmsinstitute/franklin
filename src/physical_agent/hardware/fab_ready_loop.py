"""Task-shaped fab_ready loop — the design analogue of ``run_task_session``.

The block-move task loop is:

    observe → plan → execute → judge → revise → re-execute

This module is the same shape for fabrication readiness:

    propose/close → judge(fab_ready) → revise(typed causes) → re-judge

until pass or budget. Gate zoo (packaging, harness, spacers, waivers) stays
inside ``close_fab_readiness`` / ``apply_fab_gate_revisions`` — the agent-facing
surface is one loop with one acceptance contract.

Does not invent continuous torque, distributor stock, gait, or
``physical_validation``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..harness_gate import gated


FabReadyStatus = Literal["success", "recovered", "failed", "blocked", "shop_only"]


class FabReadyAttempt(BaseModel):
    """One judge (and optional revise) cycle."""

    model_config = ConfigDict(extra="forbid")

    attempt: int
    fab_ready: bool = False
    shop_buildable: bool = False
    causes: list[str] = Field(default_factory=list)
    revise: dict[str, Any] | None = None
    readiness: dict[str, Any] | None = None


class FabReadyLoopReport(BaseModel):
    """Complete attempt-and-recovery record for Part-0 fab_ready."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.fab_ready_loop.v1"
    status: FabReadyStatus = "failed"
    fab_ready: bool = False
    shop_buildable: bool = False
    max_revisions: int = 0
    revision_count: int = 0
    attempts: list[FabReadyAttempt] = Field(default_factory=list)
    close_report: dict[str, Any] | None = None
    causes: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    note: str = (
        "fab_ready loop judges Part-0 fabrication gates only. "
        "Not locomotion, not HIL, not physical_validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


def _cause_fingerprint(causes: list[str]) -> tuple[str, ...]:
    return tuple(sorted(str(item) for item in causes))


@gated("physical_agent.hardware.fab_ready_loop.run_fab_ready_loop")
def run_fab_ready_loop(
    session: Any,
    *,
    max_revisions: int = 3,
    output_dir: str | Path | None = None,
    seed_close: bool = True,
    write_fabrication: bool = True,
) -> dict[str, Any]:
    """Judge fab_ready; revise on typed causes; re-judge until pass or budget.

    Mirrors ``run_task_session``: at most ``max_revisions + 1`` judge cycles.
    Stops early when causes stop changing (no progress) or fab_ready passes.
    """

    from .fab_close import (
        apply_fab_gate_revisions,
        close_fab_readiness,
        stamp_dfm_screens,
        stamp_supply_reviews,
    )
    from .fabrication import write_fabrication_package
    from .fabrication_readiness import (
        evaluate_fabrication_readiness,
        shop_buildable_contract,
    )

    if max_revisions < 0:
        raise ValueError("max_revisions must be non-negative")

    root = Path(output_dir) if output_dir is not None else None
    close_report: dict[str, Any] | None = None
    if seed_close:
        close_report = close_fab_readiness(
            session,
            output_dir=root,
            evaluate=False,
        )

    assembly = session.editor.assembly
    if write_fabrication and root is not None:
        write_fabrication_package(assembly, root / "fabrication")

    attempts: list[FabReadyAttempt] = []
    status: FabReadyStatus = "failed"
    prior_fingerprint: tuple[str, ...] | None = None

    for attempt_index in range(max_revisions + 1):
        assembly = session.editor.assembly
        full = evaluate_fabrication_readiness(assembly)
        shop = evaluate_fabrication_readiness(
            assembly, contract=shop_buildable_contract()
        )
        causes = list(full.causes)
        attempt = FabReadyAttempt(
            attempt=attempt_index,
            fab_ready=bool(full.fab_ready),
            shop_buildable=bool(shop.fab_ready),
            causes=causes,
            readiness=full.as_dict(),
        )
        attempts.append(attempt)

        if full.fab_ready:
            status = "success" if attempt_index == 0 else "recovered"
            break

        fingerprint = _cause_fingerprint(causes)
        if prior_fingerprint is not None and fingerprint == prior_fingerprint:
            status = "shop_only" if shop.fab_ready else "blocked"
            break
        prior_fingerprint = fingerprint

        if attempt_index >= max_revisions:
            status = "shop_only" if shop.fab_ready else "failed"
            break

        revise = apply_fab_gate_revisions(session, causes)
        attempt.revise = revise
        assembly = session.editor.assembly
        stamp_supply_reviews(assembly)
        stamp_dfm_screens(assembly)
        if write_fabrication and root is not None:
            write_fabrication_package(assembly, root / "fabrication")
        if not revise.get("ok"):
            status = "shop_only" if shop.fab_ready else "blocked"
            break

    last = attempts[-1] if attempts else None
    report = FabReadyLoopReport(
        status=status,
        fab_ready=bool(last.fab_ready) if last else False,
        shop_buildable=bool(last.shop_buildable) if last else False,
        max_revisions=max_revisions,
        revision_count=max(0, len(attempts) - 1),
        attempts=attempts,
        close_report=close_report,
        causes=list(last.causes) if last else [],
    )
    payload = report.as_dict()
    assembly = session.editor.assembly
    assembly.parameter_records["fab_ready_loop"] = {
        "status": report.status,
        "fab_ready": report.fab_ready,
        "shop_buildable": report.shop_buildable,
        "revision_count": report.revision_count,
        "causes": list(report.causes),
        "physical_validation": False,
    }
    return payload


@gated("physical_agent.hardware.fab_ready_loop.run_prompt_to_fab_ready")
def run_prompt_to_fab_ready(
    brief: dict[str, Any] | Any,
    *,
    workspace: Path | str | None = None,
    max_fab_revisions: int = 3,
    save_transcript: bool = False,
) -> dict[str, Any]:
    """Goal → propose (FEL/codesign) → fab_ready loop → kit.

    The agent-facing one-shot for robotics fabrication readiness — same product
    shape as ``run_task_session`` for the block-move task. Never sets
    ``physical_validation``.
    """

    from .autonomous_designer import (
        AutonomousDesignBrief,
        _durable_design_name,
        _emit_kit_package,
        _infer_domain,
        _pick_kit_assembly,
        _revise_fel,
        run_fel_episode,
        seed_fel_design,
    )

    resolved = (
        brief
        if isinstance(brief, AutonomousDesignBrief)
        else AutonomousDesignBrief.model_validate(brief)
    )
    domain = _infer_domain(resolved)
    root = Path(workspace) if workspace is not None else Path("runs") / "fab_ready_loop"
    root.mkdir(parents=True, exist_ok=True)

    design = seed_fel_design(resolved)
    design.name = _durable_design_name(resolved, domain)
    cycles: list[dict[str, Any]] = []
    current = run_fel_episode(design, resolved, workspace=root, domain=domain)
    cycles.append({"revision": 0, **current})

    revision = 0
    while (
        resolved.auto_revise
        and not (current.get("assessment") or {}).get("releasable")
        and revision < resolved.max_revisions
    ):
        revision += 1
        design = _revise_fel(design, revision=revision, domain=domain)
        current = run_fel_episode(design, resolved, workspace=root, domain=domain)
        cycles.append({"revision": revision, **current})

    assessment = current.get("assessment") or {}
    projections = current.get("projections") or []
    assembly, source_projection = _pick_kit_assembly(projections)
    if assembly is None:
        return {
            "schema": "franklin.prompt_to_fab_ready.v1",
            "ok": False,
            "status": "blocked",
            "fab_ready": False,
            "shop_buildable": False,
            "goal": resolved.goal,
            "domain": domain,
            "designer": {
                "status": "blocked",
                "cycles": len(cycles),
                "assessment": assessment,
                "physical_validation": False,
            },
            "fab_loop": None,
            "kit_package": None,
            "detail": "designer produced no assembly to judge",
            "physical_validation": False,
            "recovery_options": [
                "widen the goal or keep project_backends=True",
                "inspect cycle projections for compiler failures",
            ],
        }

    designer_status = "passed" if assessment.get("releasable") else "provisional"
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
            status=designer_status,
            unmet=list(assessment.get("unmet") or []),
            aerial_projection=aerial_proj,
            max_fab_revisions=max_fab_revisions,
        )
    except Exception as exc:  # noqa: BLE001
        kit_package = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "physical_validation": False,
        }

    fab_loop = (kit_package or {}).get("fab_ready_loop")
    if fab_loop is None and (kit_package or {}).get("ok"):
        # Aerial kits skip the Part-0 loop; synthesize a judge snapshot.
        fab_loop = {
            "schema": "franklin.fab_ready_loop.v1",
            "status": "shop_only" if kit_package.get("shop_buildable") else "blocked",
            "fab_ready": bool(kit_package.get("fab_ready")),
            "shop_buildable": bool(kit_package.get("shop_buildable")),
            "physical_validation": False,
            "note": "aerial kit path does not run the Part-0 fab_ready loop",
        }

    if save_transcript:
        transcript = root / "prompt_to_fab_ready_transcript.json"
        import json

        transcript.write_text(
            json.dumps(
                {
                    "goal": resolved.goal,
                    "domain": domain,
                    "fab_loop_status": (fab_loop or {}).get("status"),
                    "fab_ready": (fab_loop or {}).get("fab_ready")
                    or kit_package.get("fab_ready"),
                    "physical_validation": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    fab_ready = bool(
        (fab_loop or {}).get("fab_ready") or (kit_package or {}).get("fab_ready")
    )
    shop_buildable = bool(
        (fab_loop or {}).get("shop_buildable")
        or (kit_package or {}).get("shop_buildable")
    )
    return {
        "schema": "franklin.prompt_to_fab_ready.v1",
        "ok": fab_ready,
        "status": (fab_loop or {}).get("status")
        or ("success" if fab_ready else "failed"),
        "fab_ready": fab_ready,
        "shop_buildable": shop_buildable,
        "goal": resolved.goal,
        "domain": domain,
        "designer": {
            "status": designer_status,
            "cycles": len(cycles),
            "fel_sha256": design.content_sha256(),
            "physical_validation": False,
        },
        "fab_loop": fab_loop,
        "kit_package": kit_package,
        "physical_validation": False,
        "note": (
            "Task-shaped prompt→fab_ready: designer proposes, fab loop judges "
            "and revises. Not locomotion / HIL / physical_validation."
        ),
    }


__all__ = [
    "FabReadyAttempt",
    "FabReadyLoopReport",
    "run_fab_ready_loop",
    "run_prompt_to_fab_ready",
]
