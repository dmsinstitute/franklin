"""Design Studio binder for prompt → Part-0 fab_ready.

Runs an inventory + LLM design-tree attempt first when configured. A
configured model that fails the tree is an honest failure — it does not
substitute the canned Part-0 serial-arm boxes. Offline (LLM unset) still
falls back to ``run_prompt_to_fab_ready``. Stages a digest-gated
``PendingProposal``. Never sets ``physical_validation``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..harness_gate import gated
from .autonomous_designer import AutonomousDesignBrief
from .document import diff, new_document
from .editor import EditSession
from .fab_ready_loop import run_prompt_to_fab_ready
from .proposal_apply import PendingProposal, live_digests
from .requirements import check_requirements
from .studio_ai_mode import try_llm_harness_proposal
from .studio_progress import ProgressTrail

# Part-0 is the offline morphology path. Any other harness reason means the
# model was reached (or claimed configured) and did not fill a design tree.
_OFFLINE_HARNESS_STATUSES = frozenset({"unavailable", "unconfigured"})


def _load_kit_assembly(kit_package: dict[str, Any] | None) -> Any | None:
    if not kit_package or not kit_package.get("ok"):
        return None
    kit_dir = kit_package.get("kit_dir")
    if not kit_dir:
        return None
    assembly_path = Path(kit_dir) / "assembly.json"
    if not assembly_path.is_file():
        return None
    from .assembly import Assembly

    payload = json.loads(assembly_path.read_text(encoding="utf-8"))
    return Assembly.model_validate(payload)


def _capability_gaps(assembly: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split requirement rows into unmet (evaluated fail) vs missing."""

    unmet: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    try:
        report = check_requirements(assembly, fast=True)
    except Exception:  # noqa: BLE001
        return unmet, missing
    for row in report.results:
        item = {
            "id": row.id,
            "kind": row.kind,
            "passed": row.passed,
            "evaluated": row.evaluated,
            "detail": row.detail,
            "note": row.note,
        }
        if not row.evaluated:
            missing.append(item)
        elif not row.passed:
            unmet.append(item)
    return unmet, missing


def _stage_assembly_proposal(
    editor: EditSession,
    after_assembly: Any,
    *,
    workspace: Path | str,
    transcript_name: str,
    note: str,
    provenance: str = "prompt_to_fab_ready",
    applied_source: str = "run_prompt_to_fab_ready",
) -> tuple[dict[str, Any], PendingProposal | None]:
    digests = live_digests(editor, workspace)
    before = editor.assembly.model_copy(deep=True)
    after = after_assembly.model_copy(deep=True)
    document_diff = diff(new_document(before), new_document(after))
    after_digests = live_digests(EditSession(after.model_copy(deep=True)), workspace)
    import uuid

    pending = PendingProposal(
        proposal_id=uuid.uuid4().hex,
        transcript_name=transcript_name,
        recorded_by="studio_prompt_fab",
        before_assembly=before,
        after_assembly=after,
        document_diff=document_diff,
        before_scene_sha256=digests["scene_sha256"],
        after_scene_sha256=after_digests["scene_sha256"],
        before_design_sha256=digests["design_sha256"],
        after_design_sha256=after_digests["design_sha256"],
        applied_calls=[
            {
                "index": 0,
                "tool": "replace_assembly",
                "ok": True,
                "source": applied_source,
            }
        ],
        skipped_calls=[],
        provenance=provenance,
        note=note,
    )
    preview = {
        "ok": True,
        "proposal_id": pending.proposal_id,
        "transcript_name": transcript_name,
        "recorded_by": pending.recorded_by,
        "provenance": pending.provenance,
        "diff": document_diff.model_dump(mode="json"),
        "diff_summary": document_diff.summary(),
        "applied_calls": pending.applied_calls,
        "skipped_calls": [],
        "before_scene_sha256": pending.before_scene_sha256,
        "after_scene_sha256": pending.after_scene_sha256,
        "before_design_sha256": pending.before_design_sha256,
        "after_design_sha256": pending.after_design_sha256,
        "physical_validation": False,
        "note": pending.note,
    }
    return preview, pending


def _payload_from_harness(
    editor: EditSession,
    goal: str,
    harness: dict[str, Any],
    *,
    trail: ProgressTrail,
    workspace: Path | str,
) -> dict[str, Any]:
    """Build the Studio Build response from a successful harness dry-run."""

    pending = harness.get("_pending")
    after = pending.after_assembly if pending is not None else None
    capability_unmet: list[dict[str, Any]] = []
    capability_missing: list[dict[str, Any]] = []
    if after is not None:
        trail.begin("capability_check", "Checking capability requirements…")
        capability_unmet, capability_missing = _capability_gaps(after)
        trail.complete(
            "capability_check",
            detail=(
                f"unmet={len(capability_unmet)}; missing={len(capability_missing)}"
            ),
        )
        trail.begin("staging", "Staging harness digest-gated proposal…")
        trail.complete(
            "staging",
            detail=(
                f"proposal_id={pending.proposal_id[:10]}…"
                if pending is not None
                else "no pending"
            ),
        )
    else:
        trail.skip("capability_check", "Capability check skipped")
        trail.skip("staging", "Staging skipped")

    # Harness path never claims Part-0 fab_ready — that gate is Part-0 only.
    progress_payload = trail.finish(ok=True)
    payload: dict[str, Any] = {
        "ok": True,
        "schema": "franklin.prompt_to_fab_ready.v1",
        "goal": goal,
        "path": "harness",
        "domain": "studio_ai_harness",
        "fab_ready": False,
        "shop_buildable": False,
        "status": "harness_proposal",
        "causes": [
            "harness_staged_without_part0_fab_gates",
        ],
        "capability_unmet": capability_unmet,
        "capability_missing": capability_missing,
        "fab_loop": None,
        "designer": None,
        "kit_package": None,
        "pending": pending is not None,
        "preview": harness.get("preview"),
        "proposal": harness.get("proposal"),
        "llm": harness.get("llm"),
        "context_pack": harness.get("context_pack"),
        "digests": live_digests(editor, workspace),
        "progress": progress_payload,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": harness.get("note")
        or (
            "Staged from LLM batch_design_tools. fab_ready / physical_validation "
            "are not claimed from the harness alone."
        ),
    }
    if pending is not None:
        payload["_pending"] = pending
        payload["proposal_id"] = pending.proposal_id
    return payload


def _allow_part0_after_harness(harness: dict[str, Any] | None) -> bool:
    """Part-0 is the offline path, not a substitute for a failed LLM tree."""

    if not harness:
        return True
    reason = str(harness.get("reason") or "")
    llm = harness.get("llm") or {}
    status = str(llm.get("status") or reason)
    return status in _OFFLINE_HARNESS_STATUSES or reason in _OFFLINE_HARNESS_STATUSES


def _payload_from_failed_harness(
    editor: EditSession,
    goal: str,
    harness: dict[str, Any],
    *,
    trail: ProgressTrail,
    workspace: Path | str,
) -> dict[str, Any]:
    """Honest failure when a configured LLM does not stage a design tree."""

    reason = str(harness.get("reason") or harness.get("error") or "harness_failed")
    llm = harness.get("llm") or {}
    faults = list(llm.get("tree_faults") or [])
    fault_bits = []
    for row in faults[:8]:
        if isinstance(row, dict):
            bit = str(row.get("code") or row.get("detail") or "").strip()
        else:
            bit = str(row).strip()
        if bit:
            fault_bits.append(bit)
    fault_text = "; ".join(fault_bits)
    detail = str(llm.get("text") or harness.get("error") or reason)
    trail.fail(
        "harness_fallback",
        detail=f"{reason}; not substituting Part-0 boxes",
        label="LLM tree did not stage",
    )
    error = (
        "The model did not fill a design tree"
        + (f" ({reason})" if reason else "")
        + ". Not substituting the generic Part-0 arm boxes."
    )
    if fault_text:
        error = f"{error} Faults: {fault_text}"
    elif detail and detail != reason:
        error = f"{error} {detail}"
    progress_payload = trail.finish(ok=False, detail=error)
    causes = [reason]
    if fault_text:
        causes.append(fault_text)
    return {
        "ok": False,
        "schema": "franklin.prompt_to_fab_ready.v1",
        "goal": goal,
        "path": "harness",
        "fab_ready": False,
        "shop_buildable": False,
        "status": "harness_failed",
        "error": error,
        "causes": causes,
        "capability_unmet": [],
        "capability_missing": [],
        "pending": False,
        "preview": None,
        "llm": llm,
        "harness_attempt": {
            "ok": False,
            "reason": reason,
            "llm_status": llm.get("status"),
            "physical_validation": False,
        },
        "digests": live_digests(editor, workspace),
        "progress": progress_payload,
        "fidelity": "estimated",
        "physical_validation": False,
        "recovery_options": [
            "Retry Propose so the model fills kinds → catalogue parts → placements",
            "Use only builders listed in the catalogue context pack",
            "Without an LLM key, Build from goal still uses the offline Part-0 path",
        ],
        "note": (
            "Honest harness failure. Part-0 serial-arm boxes are not staged "
            "when a configured LLM fails the design tree."
        ),
    }


@gated("physical_agent.hardware.studio_prompt_fab.run_studio_prompt_to_fab_ready")
def run_studio_prompt_to_fab_ready(
    editor: EditSession,
    goal: str,
    *,
    workspace: Path | str,
    seed: int = 0,
    max_fab_revisions: int = 3,
    max_revisions: int = 1,
    progress: ProgressTrail | None = None,
    prefer_llm_harness: bool = True,
) -> dict[str, Any]:
    """Goal → optional LLM harness → else ``run_prompt_to_fab_ready`` → stage.

    Does not mutate ``editor`` until the caller commits ``_pending``.
    """

    trail = progress or ProgressTrail("build_from_goal")
    text = (goal or "").strip()
    if not text:
        trail.fail("parse_goal", detail="goal must be non-empty", label="Parse goal")
        trail.finish(ok=False, detail="goal must be non-empty")
        return {
            "ok": False,
            "error": "goal must be non-empty",
            "fab_ready": False,
            "shop_buildable": False,
            "progress": trail.as_dict(),
            "physical_validation": False,
            "recovery_options": ["enter a prose machine goal"],
        }

    trail.begin("parse_goal", "Parsing goal…")
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=True)
    trail.complete("parse_goal", detail="goal accepted")

    harness_result: dict[str, Any] | None = None
    if prefer_llm_harness:
        harness_result = try_llm_harness_proposal(
            editor,
            text,
            workspace=root,
            seed=seed,
            progress=trail,
        )
        if harness_result.get("ok") and harness_result.get("_pending") is not None:
            return _payload_from_harness(
                editor,
                text,
                harness_result,
                trail=trail,
                workspace=root,
            )
        if not _allow_part0_after_harness(harness_result):
            return _payload_from_failed_harness(
                editor,
                text,
                harness_result,
                trail=trail,
                workspace=root,
            )
        trail.begin(
            "harness_fallback",
            "LLM unset — falling back to Part-0…",
            detail=str(
                (harness_result or {}).get("reason")
                or (harness_result or {}).get("error")
                or "harness_unavailable"
            ),
        )
        trail.complete(
            "harness_fallback",
            detail="using run_prompt_to_fab_ready",
        )
    else:
        trail.skip(
            "harness_attempt",
            "LLM harness skipped",
            detail="prefer_llm_harness=false",
        )

    trail.begin("seed_brief", "Seeding autonomous design brief…")
    brief = AutonomousDesignBrief(
        goal=text,
        seed=int(seed),
        maximum_iterations=1,
        max_revisions=int(max_revisions),
        auto_revise=True,
        persist_fel=False,
        resume_prior=False,
        emit_kit_package=True,
        require_grounded_components=False,
    )
    trail.complete("seed_brief", detail=f"seed={int(seed)}")

    trail.begin(
        "fab_ready_loop",
        "Running prompt→fab_ready (designer + Part-0 gates)…",
        detail=f"max_fab_revisions={int(max_fab_revisions)}",
    )
    report = run_prompt_to_fab_ready(
        brief,
        workspace=root,
        max_fab_revisions=int(max_fab_revisions),
        save_transcript=True,
    )
    fab_loop = report.get("fab_loop") or {}
    kit_package = report.get("kit_package") or {}
    causes = list(fab_loop.get("causes") or [])
    if not causes and isinstance(kit_package.get("fab_readiness"), dict):
        causes = list((kit_package.get("fab_readiness") or {}).get("causes") or [])
    trail.complete(
        "fab_ready_loop",
        detail=(
            f"status={report.get('status')}; fab_ready={bool(report.get('fab_ready'))}; "
            f"shop_buildable={bool(report.get('shop_buildable'))}"
        ),
    )

    trail.begin("load_kit", "Loading kit assembly…")
    assembly = _load_kit_assembly(kit_package if isinstance(kit_package, dict) else None)
    capability_unmet: list[dict[str, Any]] = []
    capability_missing: list[dict[str, Any]] = []
    preview: dict[str, Any] | None = None
    pending: PendingProposal | None = None

    if assembly is None:
        trail.complete("load_kit", detail="no assembly produced")
        trail.skip("capability_check", "Capability check skipped")
        trail.skip("staging", "Staging skipped")
    else:
        trail.complete(
            "load_kit",
            detail=f"instances={len(getattr(assembly, 'instances', []) or [])}",
        )
        trail.begin("capability_check", "Checking capability requirements…")
        capability_unmet, capability_missing = _capability_gaps(assembly)
        trail.complete(
            "capability_check",
            detail=(
                f"unmet={len(capability_unmet)}; missing={len(capability_missing)}"
            ),
        )
        trail.begin("staging", "Staging digest-gated Apply proposal…")
        preview, pending = _stage_assembly_proposal(
            editor,
            assembly,
            workspace=root,
            transcript_name="prompt-to-fab-ready",
            note=(
                "Staged from run_prompt_to_fab_ready (Part-0 fallback after "
                "harness). Apply is one undoable replace_assembly. fab_ready "
                "is Part-0 gates only — not physical_validation."
            ),
            provenance="prompt_to_fab_ready",
            applied_source="run_prompt_to_fab_ready",
        )
        trail.complete(
            "staging",
            detail=(
                f"proposal_id={pending.proposal_id[:10]}…"
                if pending is not None
                else "no pending"
            ),
        )

    # Capability gaps that block honest fab_ready must surface even if the
    # loop previously stamped true (kit emission already re-checks; mirror here).
    fab_ready = bool(report.get("fab_ready"))
    if capability_unmet or capability_missing:
        fab_ready = False

    status = report.get("status") or ("success" if fab_ready else "failed")
    if capability_missing and status in {"success", "recovered"}:
        status = "blocked"

    ok = True
    if assembly is None:
        ok = bool(report.get("ok"))
    progress_payload = trail.finish(ok=ok)

    payload: dict[str, Any] = {
        "ok": True,
        "schema": "franklin.prompt_to_fab_ready.v1",
        "goal": text,
        "path": "part0",
        "domain": report.get("domain"),
        "fab_ready": fab_ready,
        "shop_buildable": bool(report.get("shop_buildable")),
        "status": status,
        "causes": causes,
        "capability_unmet": capability_unmet,
        "capability_missing": capability_missing,
        "fab_loop": fab_loop,
        "designer": report.get("designer"),
        "kit_package": {
            "ok": bool(kit_package.get("ok")),
            "kit_dir": kit_package.get("kit_dir"),
            "written_files": kit_package.get("written_files"),
            "not_fab_ready": kit_package.get("not_fab_ready"),
            "warnings": kit_package.get("warnings"),
        }
        if isinstance(kit_package, dict)
        else None,
        "pending": pending is not None,
        "preview": preview,
        "digests": live_digests(editor, root),
        "progress": progress_payload,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": report.get("note")
        or (
            "Part-0 fabrication gates only. Not locomotion, HIL, or "
            "physical_validation — and not a claim that a robot was built."
        ),
    }
    if harness_result is not None:
        payload["harness_attempt"] = {
            "ok": bool(harness_result.get("ok")),
            "reason": harness_result.get("reason") or harness_result.get("error"),
            "llm_status": (harness_result.get("llm") or {}).get("status"),
            "physical_validation": False,
        }
    if pending is not None:
        payload["_pending"] = pending
        payload["proposal_id"] = pending.proposal_id
    if assembly is None:
        payload["ok"] = bool(report.get("ok"))
        payload["detail"] = report.get("detail") or "no assembly produced to stage"
        payload["recovery_options"] = report.get("recovery_options") or [
            "widen the goal",
            "retry with a different seed",
        ]
    return payload


__all__ = ["run_studio_prompt_to_fab_ready"]
