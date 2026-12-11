"""Proposal preview / Apply / Reject for Design Studio (post-1A).

Studio keeps mutating through :class:`~physical_agent.hardware.editor.EditSession`.
A Studio-owned :class:`~physical_agent.hardware.design_session.DesignSession`
wraps that same editor for digests and for dry-running MCP transcript calls.

Apply is a single undoable ``replace_assembly`` of a scratch replay — not a
silent merge with a remote MCP process registry.
"""

from __future__ import annotations

from ..harness_gate import gated

import uuid
from dataclasses import dataclass, field
from typing import Any

from .design_session import (
    DesignSession,
    DesignToolCall,
    DesignTranscript,
    _dispatch_design_call,
)
from .document import DocumentDiff, diff, new_document
from .editor import EditSession

#: Tools that change the live assembly when applied. Everything else is
#: re-run for digest fidelity during full replay but is skipped on Apply so
#: Studio does not write files or undo mid-batch.
APPLY_MUTATORS: frozenset[str] = frozenset(
    {
        "add_part",
        "place_instance",
        "mate_parts",
        "unmate_part",
        "remove_instance",
        "import_geometry",
        "declare_drive",
        "add_revolute_joint",
        "attach_to_joint",
        "add_motor_drive",
        "add_motor_mount",
        "add_linear_axis",
        "design_aerial_vehicle",
        "design_brain_interface",
        "add_wrist",
        "set_joint",
        "place_part_at",
        "set_requirements",
        "apply_morphology_contract",
        "compile_articulated_structure",
        "compile_codesign",
        "compile_actuation_program",
        "add_rotary_drive_stack",
        "add_joint_module",
        "set_pin_map",
        "set_structural_waiver",
        "set_structural_load",
        "set_duty_schedule",
        "set_converters",
        "set_fastener_torque",
        "set_adhesive",
        "seed_bringup_requirements",
        "set_friction_id_evidence",
        "set_hil_sensor_evidence",
    }
)


@dataclass
class PendingProposal:
    """One dry-run result waiting for Apply or Reject."""

    proposal_id: str
    transcript_name: str
    recorded_by: str
    before_assembly: Any
    after_assembly: Any
    document_diff: DocumentDiff
    before_scene_sha256: str
    after_scene_sha256: str
    before_design_sha256: str
    after_design_sha256: str
    applied_calls: list[dict[str, Any]] = field(default_factory=list)
    skipped_calls: list[dict[str, Any]] = field(default_factory=list)
    provenance: str = "matched_initial"
    note: str = ""


def _wrap_editor(editor: EditSession, workspace: str | Any = ".") -> DesignSession:
    return DesignSession(
        session_id=f"studio-{uuid.uuid4().hex[:10]}",
        workspace=workspace,
        editor=editor,
    )


@gated("physical_agent.hardware.proposal_apply.live_digests")
def live_digests(editor: EditSession, workspace: str | Any = ".") -> dict[str, str]:
    session = _wrap_editor(editor, workspace)
    return {
        "scene_sha256": session.scene_sha256(),
        "design_sha256": session.design_sha256(),
    }


def _selected_calls(
    transcript: DesignTranscript, call_indices: list[int] | None
) -> list[DesignToolCall]:
    if call_indices is None:
        return list(transcript.calls)
    wanted = set(call_indices)
    return [call for call in transcript.calls if call.index in wanted]


@gated("physical_agent.hardware.proposal_apply.preview_transcript_apply")
def preview_transcript_apply(
    editor: EditSession,
    transcript: DesignTranscript,
    *,
    workspace: str | Any = ".",
    transcript_name: str = "",
    call_indices: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Dry-run mutating transcript calls onto a scratch copy of the live editor.

    Refuses when the open design does not match the transcript's initial digests
    unless ``force`` is true (then provenance is labeled ``forced``).
    """

    live = _wrap_editor(editor, workspace)
    live_scene = live.scene_sha256()
    live_design = live.design_sha256()

    if transcript.final_scene_sha256 and live_scene == transcript.final_scene_sha256:
        return {
            "ok": False,
            "error": "live design already matches transcript final_scene_sha256",
            "recovery_options": [
                "open a design at the transcript's initial state",
                "Reject if a pending proposal is open",
            ],
        }

    matched_initial = (
        (not transcript.initial_design_sha256 or live_design == transcript.initial_design_sha256)
        and (not transcript.initial_scene_sha256 or live_scene == transcript.initial_scene_sha256)
    )
    if not matched_initial and not force:
        return {
            "ok": False,
            "error": (
                "live digests do not match transcript initial_scene_sha256 / "
                "initial_design_sha256; refuse Apply to avoid silent overwrite"
            ),
            "live_scene_sha256": live_scene,
            "live_design_sha256": live_design,
            "expected_initial_scene_sha256": transcript.initial_scene_sha256,
            "expected_initial_design_sha256": transcript.initial_design_sha256,
            "recovery_options": [
                "load the document/sample the transcript started from",
                "preview with force=true only when intentionally applying a call suffix",
            ],
        }

    before = editor.assembly.model_copy(deep=True)
    scratch_editor = EditSession(before.model_copy(deep=True))
    scratch = _wrap_editor(scratch_editor, workspace)
    # Align scratch digests' "initial" with the copy we started from.
    scratch.initial_scene_sha256 = scratch.scene_sha256()
    scratch.initial_design_sha256 = scratch.design_sha256()
    scratch.calls.clear()

    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for call in _selected_calls(transcript, call_indices):
        if call.tool not in APPLY_MUTATORS:
            skipped.append(
                {
                    "index": call.index,
                    "tool": call.tool,
                    "reason": "non-mutating or side-effect tool skipped on Apply",
                }
            )
            continue
        if not call.ok:
            skipped.append(
                {
                    "index": call.index,
                    "tool": call.tool,
                    "reason": "original call failed; not re-applied",
                }
            )
            continue
        try:
            _dispatch_design_call(scratch, call)
            # Drop auto-recorded entries so the scratch transcript stays lean.
            scratch.calls.clear()
            applied.append({"index": call.index, "tool": call.tool, "ok": True})
        except Exception as exc:
            errors.append(
                {
                    "index": call.index,
                    "tool": call.tool,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            break

    if errors:
        return {
            "ok": False,
            "error": "dry-run failed",
            "errors": errors,
            "applied_before_failure": applied,
            "skipped_calls": skipped,
            "recovery_options": [
                "inspect the failing tool arguments",
                "apply a smaller call_indices range",
            ],
        }

    if not applied:
        return {
            "ok": False,
            "error": "no mutating calls to apply",
            "skipped_calls": skipped,
        }

    after = scratch.editor.assembly.model_copy(deep=True)
    document_diff = diff(new_document(before), new_document(after))
    after_wrap = _wrap_editor(EditSession(after.model_copy(deep=True)), workspace)

    proposal = PendingProposal(
        proposal_id=uuid.uuid4().hex,
        transcript_name=transcript_name,
        recorded_by=transcript.recorded_by,
        before_assembly=before,
        after_assembly=after,
        document_diff=document_diff,
        before_scene_sha256=live_scene,
        after_scene_sha256=after_wrap.scene_sha256(),
        before_design_sha256=live_design,
        after_design_sha256=after_wrap.design_sha256(),
        applied_calls=applied,
        skipped_calls=skipped,
        provenance="matched_initial" if matched_initial else "forced",
        note=(
            "Dry-run only. Apply commits via one replace_assembly; "
            "Reject discards the pending proposal."
        ),
    )
    return {
        "ok": True,
        "proposal_id": proposal.proposal_id,
        "transcript_name": transcript_name,
        "recorded_by": transcript.recorded_by,
        "provenance": proposal.provenance,
        "diff": document_diff.model_dump(mode="json"),
        "diff_summary": document_diff.summary(),
        "applied_calls": applied,
        "skipped_calls": skipped,
        "before_scene_sha256": proposal.before_scene_sha256,
        "after_scene_sha256": proposal.after_scene_sha256,
        "before_design_sha256": proposal.before_design_sha256,
        "after_design_sha256": proposal.after_design_sha256,
        "ghost_roles": _ghost_roles(document_diff),
        "physical_validation": False,
        "note": proposal.note,
        "_pending": proposal,
    }


def _ghost_roles(document_diff: DocumentDiff) -> dict[str, str]:
    roles: dict[str, str] = {}
    for instance_id in document_diff.removed_instances:
        roles[instance_id] = "removed"
    for instance_id in document_diff.added_instances:
        roles[instance_id] = "added"
    for row in document_diff.changed_instances:
        roles[str(row["instance_id"])] = "changed"
    return roles


@gated("physical_agent.hardware.proposal_apply.preview_assembly_replace")
def preview_assembly_replace(
    editor: EditSession,
    after: Any,
    *,
    workspace: str | Any = ".",
    transcript_name: str = "",
    recorded_by: str = "studio_ai_mode",
    applied_calls: list[dict[str, Any]] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Stage an already-built after-assembly as a digest-gated proposal.

    Used when subcomponents were dry-run on scratch sessions and then merged.
    Apply is still one ``replace_assembly``. Not ``physical_validation``.
    """

    if after is None or not getattr(after, "instances", None):
        return {
            "ok": False,
            "error": "combined assembly is empty",
            "recovery_options": [
                "build at least one subcomponent with mutators",
            ],
            "physical_validation": False,
        }
    live = _wrap_editor(editor, workspace)
    live_scene = live.scene_sha256()
    live_design = live.design_sha256()
    before = editor.assembly.model_copy(deep=True)
    after_copy = after.model_copy(deep=True)
    document_diff = diff(new_document(before), new_document(after_copy))
    after_wrap = _wrap_editor(EditSession(after_copy.model_copy(deep=True)), workspace)
    proposal = PendingProposal(
        proposal_id=uuid.uuid4().hex,
        transcript_name=transcript_name,
        recorded_by=recorded_by,
        before_assembly=before,
        after_assembly=after_copy,
        document_diff=document_diff,
        before_scene_sha256=live_scene,
        after_scene_sha256=after_wrap.scene_sha256(),
        before_design_sha256=live_design,
        after_design_sha256=after_wrap.design_sha256(),
        applied_calls=list(applied_calls or []),
        skipped_calls=[],
        provenance="matched_initial",
        note=note or (
            "Dry-run only. Combined from independently built subcomponents. "
            "Apply commits via one replace_assembly."
        ),
    )
    return {
        "ok": True,
        "proposal_id": proposal.proposal_id,
        "transcript_name": transcript_name,
        "recorded_by": recorded_by,
        "provenance": proposal.provenance,
        "diff": document_diff.model_dump(mode="json"),
        "diff_summary": document_diff.summary(),
        "applied_calls": proposal.applied_calls,
        "skipped_calls": [],
        "before_scene_sha256": proposal.before_scene_sha256,
        "after_scene_sha256": proposal.after_scene_sha256,
        "before_design_sha256": proposal.before_design_sha256,
        "after_design_sha256": proposal.after_design_sha256,
        "ghost_roles": _ghost_roles(document_diff),
        "physical_validation": False,
        "note": proposal.note,
        "_pending": proposal,
    }


@gated("physical_agent.hardware.proposal_apply.commit_proposal")
def commit_proposal(editor: EditSession, pending: PendingProposal) -> dict[str, Any]:
    """Commit the dry-run after-assembly as one undoable replace."""

    live = _wrap_editor(editor)
    if live.scene_sha256() != pending.before_scene_sha256:
        return {
            "ok": False,
            "error": "live design changed since preview; re-run preview",
            "recovery_options": ["preview again", "Reject the stale proposal"],
        }
    editor.replace_assembly(pending.after_assembly)
    return {
        "ok": True,
        "proposal_id": pending.proposal_id,
        "committed": True,
        "scene_sha256": _wrap_editor(editor).scene_sha256(),
        "design_sha256": _wrap_editor(editor).design_sha256(),
        "diff_summary": pending.document_diff.summary(),
        "undo": "one EditSession.undo() reverts the whole Apply",
    }


def ghost_scenes(pending: PendingProposal) -> dict[str, Any]:
    """Tessellate before/after assemblies for ghost overlay in the viewport."""

    before_editor = EditSession(pending.before_assembly.model_copy(deep=True))
    after_editor = EditSession(pending.after_assembly.model_copy(deep=True))
    before_scene = before_editor.scene()
    after_scene = after_editor.scene()
    roles = _ghost_roles(pending.document_diff)

    def _filter(scene: dict[str, Any], want: set[str]) -> list[dict[str, Any]]:
        if scene.get("empty"):
            return []
        out = []
        for inst in scene.get("instances") or []:
            iid = inst["instance_id"]
            if iid not in want:
                continue
            payload = dict(inst)
            payload["ghost_role"] = roles.get(iid, "changed")
            out.append(payload)
        return out

    removed_or_changed = {
        iid for iid, role in roles.items() if role in {"removed", "changed"}
    }
    added_or_changed = {
        iid for iid, role in roles.items() if role in {"added", "changed"}
    }
    before_ids = {item.instance_id for item in pending.before_assembly.instances}
    removed = {iid for iid, role in roles.items() if role == "removed"}
    added = {iid for iid, role in roles.items() if role == "added"}
    # compile_codesign replaces the whole machine. Overlaying red "removed"
    # live parts with green "added" ghosts is how a connected arm read as a
    # parts bucket on top of the linear-axis demo.
    full_replace = bool(added) and before_ids <= removed
    return {
        "ok": True,
        "proposal_id": pending.proposal_id,
        "roles": roles,
        "full_replace": full_replace,
        "before_ghosts": _filter(before_scene, removed_or_changed),
        "after_ghosts": _filter(after_scene, added_or_changed),
        "physical_validation": False,
    }


def system_graph(assembly: Any) -> dict[str, Any]:
    """Mate + drive + electrical net projection for the cockpit graph panel.

    Delegates to the typed physical-system graph so Studio stays compatible
    while agents get requirements/evidence/adapter identity in ``graph``.
    """

    from .system_graph import build_system_graph

    return build_system_graph(assembly).as_cockpit_dict()


__all__ = [
    "APPLY_MUTATORS",
    "PendingProposal",
    "commit_proposal",
    "ghost_scenes",
    "live_digests",
    "preview_assembly_replace",
    "preview_transcript_apply",
    "system_graph",
]
