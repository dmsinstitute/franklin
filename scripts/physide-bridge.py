#!/usr/bin/env python3
"""CLI bridge: DSH PhysIDE creator mode -> Franklin design sessions.

Deterministic bridge over Franklin's library API (the same code the MCP
server and Design Studio use). The agent proposes; Franklin's verifiers
decide. physical_validation stays False — nothing here touches hardware.

Protocol
--------
stdin/stdout carries one JSON request/response pair per process (stateless
per call). The request is base64 on argv to avoid quoting/escaping issues:
    python physide-bridge.py --request-b64 <base64(json)>
Stdout is one JSON object as the final non-empty line (Franklin may print
warnings before it). Exit code 0 on success, 1 with {"ok": false} on
handled failure.

Persistence
-----------
Each tool call is a fresh process, so live sessions are persisted after every
mutation: the design document is saved into <workspace>/designs/ (the same
store the Design Studio lists) and a session map is kept in
<workspace>/.physide/state.json keyed by the client-facing session id.

Harness gate
------------
Franklin mutators refuse until the versioned harness contract is
acknowledged; get_and_acknowledge(echo=False) does that in-process, exactly
like the fel/feel/cyber bridges.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

WORKSPACE_DEFAULT = Path(__file__).resolve().parents[1]


def _emit(payload: object, code: int = 0) -> int:
    sys.stdout.write(json.dumps(payload, indent=2, default=str))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return code


def _bootstrap(workspace: Path) -> None:
    src = workspace / "src"
    if not src.is_dir():
        raise RuntimeError(f"workspace missing src/: {workspace}")
    sys.path.insert(0, str(src))
    venv = os.environ.get("FRANKLIN_VENV")
    venv_candidates: list[Path] = []
    if venv:
        venv_candidates.append(Path(venv))
    if (workspace / ".venv").is_dir():
        venv_candidates.append(workspace / ".venv")
    seen: set[Path] = set()
    for candidate in venv_candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        lib = candidate / "lib"
        if lib.is_dir():
            for child in lib.iterdir():
                sp = child / "site-packages"
                if sp.is_dir() and str(sp) not in sys.path:
                    sys.path.insert(0, str(sp))

    from physical_agent.harness_gate import get_and_acknowledge

    get_and_acknowledge(echo=False)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

STATE_DIR_NAME = ".physide"


def _state_dir(workspace: Path) -> Path:
    directory = workspace / STATE_DIR_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _state_path(workspace: Path) -> Path:
    return _state_dir(workspace) / "state.json"


def _load_state(workspace: Path) -> dict[str, Any]:
    path = _state_path(workspace)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:  # noqa: BLE001 - corrupt state is not fatal
            pass
    return {"sessions": {}}


def _save_state(workspace: Path, state: dict[str, Any]) -> None:
    _state_path(workspace).write_text(
        json.dumps(state, indent=2, default=str), encoding="utf-8"
    )


def _persist_session(workspace: Path, session: Any) -> dict[str, Any]:
    state = _load_state(workspace)
    saved = session.save(author="physide-bridge")
    entry = {
        "document_id": session.document_id or "",
        "path": str(saved["path"]),
        "content_sha256": saved.get("content_sha256", ""),
        "instance_count": len(session.assembly.instances),
    }
    state.setdefault("sessions", {})[session.session_id] = entry
    _save_state(workspace, state)
    return entry


_REGISTRY_CACHE: dict[str, Any] = {}


def _get_registry(workspace: Path) -> Any:
    """One DesignSessionRegistry per workspace per process (each request is one process)."""
    from physical_agent.hardware.design_session import DesignSessionRegistry

    key = str(workspace)
    registry = _REGISTRY_CACHE.get(key)
    if registry is None:
        registry = DesignSessionRegistry(workspace)
        _REGISTRY_CACHE[key] = registry
    return registry


def _open_session(workspace: Path, registry: Any, session_id: str) -> Any:
    """Resolve a live session from the registry, or reload it from state."""
    try:
        return registry.get(session_id)
    except KeyError:
        pass
    state = _load_state(workspace)
    entry = state.get("sessions", {}).get(session_id)
    if not entry or not entry.get("path"):
        raise RuntimeError(f"unknown design session {session_id!r}")
    path = Path(entry["path"])
    if not path.is_file():
        raise RuntimeError(f"session document missing: {path}")
    from physical_agent.hardware.document import load_document
    from physical_agent.hardware.editor import EditSession

    doc = load_document(path)
    session = _construct(workspace, session_id, doc, str(path))
    registry.register(session)
    return session


def _construct(
    workspace: Path,
    session_id: str,
    doc: Any,
    source_path: str,
) -> Any:
    from physical_agent.hardware.design_session import DesignSession
    from physical_agent.hardware.editor import EditSession

    return DesignSession(
        session_id,
        workspace,
        editor=EditSession(doc.assembly),
        document_id=doc.document_id,
        source_path=source_path,
    )


# --------------------------------------------------------------------------
# Command implementations
# --------------------------------------------------------------------------


def cmd_status(workspace: Path, _req: dict[str, Any] | None = None) -> dict[str, Any]:
    from physical_agent.hardware.editor import builder_specs
    from physical_agent.hardware.document import list_document_summaries

    registry = _get_registry(workspace)
    live = len(registry._sessions)  # type: ignore[attr-defined]
    specs = builder_specs()
    docs = list_document_summaries(workspace)
    state = _load_state(workspace)
    return {
        "ok": True,
        "workspace": str(workspace),
        "python": sys.executable,
        "catalogue_builders": len(specs),
        "saved_designs": len(docs),
        "tracked_sessions": len(state.get("sessions", {})),
        "live_sessions_in_process": live,
        "physical_validation": False,
    }


def cmd_open(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    sample = req.get("sample") or None
    path = req.get("path") or None
    document_id = req.get("document_id") or None
    if sample and path:
        return {"ok": False, "error": "pass sample or path, not both"}
    registry = _get_registry(workspace)
    if sample:
        session = registry.create_from_sample(sample)
    elif path:
        session = registry.open_document(path)
    else:
        session = registry.create(document_id=document_id)
    entry = _persist_session(workspace, session)
    inspect = session.inspect()
    inspect["persisted"] = entry
    inspect["ok"] = True
    return inspect


def cmd_decompose(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    goal = req.get("goal") or ""
    if not goal.strip():
        return {"ok": False, "error": "missing goal"}
    from physical_agent.hardware.autonomous_designer import (
        AutonomousDesignBrief,
        _infer_domain,
    )
    from physical_agent.hardware.studio_decompose import decompose_goal
    from physical_agent.mcp_server import _functional_submodules

    brief = AutonomousDesignBrief(goal=goal, domain_hint=req.get("domain_hint"))
    domain = _infer_domain(brief)
    decomposition = decompose_goal(goal)
    subs = decomposition.subcomponents
    if len(subs) < 2:
        subs = _functional_submodules(goal, domain)
    return {
        "ok": True,
        "goal": goal,
        "domain": domain,
        "submodules": [
            {
                "id": s.id if hasattr(s, "id") else s["id"],
                "title": s.title if hasattr(s, "title") else s["title"],
                "goal": s.goal if hasattr(s, "goal") else s["goal"],
                "part_categories": (
                    s.get("part_categories", [])
                    if isinstance(s, dict)
                    else getattr(s, "part_categories", [])
                ),
                "depends_on": (
                    s.depends_on if hasattr(s, "depends_on")
                    else s.get("depends_on", [])
                ),
            }
            for s in subs
        ],
        "workflow": (
            "For each submodule: add the parts its part_categories suggest "
            "with physide_add, mate them with physide_mate using the ports "
            "from physide_session action=part, then save."
        ),
        "physical_validation": False,
    }


def cmd_parts(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    from physical_agent.hardware.editor import builder_specs

    needle = (req.get("query") or "").strip().lower()
    wanted = (req.get("category") or "").strip().lower()
    entries = []
    for spec in builder_specs():
        haystack = (
            f"{spec.builder} {spec.label} {spec.standard} {spec.category}"
        ).lower()
        if needle and needle not in haystack:
            continue
        if wanted and spec.category.lower() != wanted:
            continue
        entries.append(
            {
                "builder": spec.builder,
                "label": spec.label,
                "category": spec.category,
                "standard": spec.standard,
                "envelope_mm": spec.envelope_mm,
                "mass_kg_estimated": spec.mass_kg_estimated,
                "parameters": [
                    {
                        "name": item.name,
                        "kind": item.kind,
                        "default": item.default,
                        "choices": item.choices,
                        "unit": item.unit,
                    }
                    for item in spec.parameters
                ],
            }
        )
    return {
        "ok": True,
        "count": len(entries),
        "filtered_from": len(builder_specs()),
        "parts": entries,
        "physical_validation": False,
    }


def _session(workspace: Path, registry: Any, req: dict[str, Any]) -> Any:
    session_id = req.get("session_id") or ""
    if not session_id:
        raise RuntimeError("missing session_id")
    return _open_session(workspace, registry, session_id)


def cmd_add(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    builder = req.get("builder") or ""
    if not builder:
        return {"ok": False, "error": "missing builder"}
    registry = _get_registry(workspace)
    session = _session(workspace, registry, req)
    pos = req.get("position_m")
    rot = req.get("rotation_deg")
    position = tuple(float(v) for v in pos) if pos else (0.0, 0.0, 0.0)
    rotation = tuple(float(v) for v in rot) if rot else (0.0, 0.0, 0.0)
    if len(position) != 3 or len(rotation) != 3:
        return {"ok": False, "error": "position_m and rotation_deg need 3 values each"}
    try:
        result = session.add_catalogue_part(
            builder,
            req.get("parameters") or {},
            instance_id=req.get("instance_id"),
            position_m=position,
            rotation_deg=rotation,
        )
    except Exception as exc:  # noqa: BLE001 - surface the typed failure
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "hint": "check parameters against physide_parts for this builder",
        }
    entry = _persist_session(workspace, session)
    result["ok"] = True
    result["session_id"] = session.session_id
    result["persisted"] = entry
    result["physical_validation"] = False
    return result


def cmd_mate(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    session = _session(workspace, registry, req)
    missing = [key for key in ("child", "child_port", "parent", "parent_port") if not req.get(key)]
    if missing:
        return {"ok": False, "error": f"missing: {', '.join(missing)}"}
    slide = req.get("slide_m")
    limits = req.get("limits")
    try:
        result = session.mate(
            req["child"],
            req["child_port"],
            req["parent"],
            req["parent_port"],
            offset_m=float(req.get("offset_m") or 0.0),
            roll_deg=float(req.get("roll_deg") or 0.0),
            slide_m=(float(slide[0]), float(slide[1])) if slide else (0.0, 0.0),
            joint=req.get("joint") or "fixed",
            joint_axis=req.get("joint_axis") or "z",
            limits=(float(limits[0]), float(limits[1])) if limits else (0.0, 0.0),
            role=req.get("role") or "tree",
        )
    except Exception as exc:  # noqa: BLE001 - surface the typed failure
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    entry = _persist_session(workspace, session)
    result["ok"] = True
    result["session_id"] = session.session_id
    result["persisted"] = entry
    result["physical_validation"] = False
    return result


def cmd_inspect(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    inspect = session.inspect()
    inspect["ok"] = True
    inspect["physical_validation"] = False
    return inspect


def cmd_part(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    instance_id = req.get("instance_id") or ""
    if not instance_id:
        return {"ok": False, "error": "missing instance_id"}
    try:
        state = session.part_state(instance_id)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    state["ok"] = True
    state["physical_validation"] = False
    return state


def cmd_save(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    if not session.assembly.instances:
        return {
            "ok": False,
            "error": "design is empty - add parts before saving",
            "session_id": session.session_id,
        }
    saved = session.save(document_id=req.get("document_id"), author="physide-bridge")
    entry = _persist_session(workspace, session)
    saved["persisted"] = entry
    saved["physical_validation"] = False
    return saved


def cmd_verify(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    from physical_agent.hardware.faults import verify

    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    report = verify(
        session.assembly,
        include_motion=bool(req.get("include_motion", True)),
        include_sizing=bool(req.get("include_sizing", False)),
        include_completeness=bool(req.get("include_completeness", False)),
    )
    return {
        "ok": report.passed,
        "session_id": session.session_id,
        **report.as_dict(),
        "physical_validation": False,
    }


def cmd_analyse(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        return session.analyse(
            applied_load_kg=float(req.get("applied_load_kg") or 30.0),
            detail=bool(req.get("detail", False)),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def cmd_simulate(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        return session.simulate(
            lateral_push_n=float(req.get("lateral_push_n") or 0.0),
            payload_kg=float(req.get("payload_kg") or 0.0),
            duration_s=float(req.get("duration_s") or 2.0),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def cmd_saved(workspace: Path, _req: dict[str, Any]) -> dict[str, Any]:
    from physical_agent.hardware.document import list_document_summaries

    docs = list_document_summaries(workspace)
    return {"ok": True, "count": len(docs), "documents": docs, "physical_validation": False}


def cmd_close(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    session_id = req.get("session_id") or ""
    if not session_id:
        return {"ok": False, "error": "missing session_id"}
    state = _load_state(workspace)
    sessions = state.setdefault("sessions", {})
    removed = sessions.pop(session_id, None)
    _save_state(workspace, state)
    return {
        "ok": True,
        "session_id": session_id,
        "removed": removed is not None,
        "note": "tracking removed; any saved design document stays in designs/",
        "physical_validation": False,
    }


def _pick_builder(workspace: Path, category: str) -> tuple[str | None, str]:
    """Deterministic first-pass part pick for one module category.

    Tries exact catalogue category, then the whole category string as a
    keyword query, then each token, preferring real builders over `spec:`-style
    grounded examples. Returns (builder, how) where `how` names the rule that
    matched; (None, reason) when nothing matched.
    """
    for request, how in (
        ({"category": category}, "exact_category"),
        ({"query": category}, "keyword_whole"),
    ):
        found = cmd_parts(workspace, request)
        candidates = [p["builder"] for p in found.get("parts", []) if not p["builder"].startswith("spec:")]
        if not candidates:
            candidates = [p["builder"] for p in found.get("parts", [])]
        if candidates:
            return candidates[0], how
    tokens = [token for token in category.replace("-", " ").replace("_", " ").split() if token]
    for token in tokens:
        found = cmd_parts(workspace, {"query": token})
        candidates = [p["builder"] for p in found.get("parts", []) if not p["builder"].startswith("spec:")]
        if not candidates:
            candidates = [p["builder"] for p in found.get("parts", [])]
        if candidates:
            return candidates[0], f"keyword_token:{token}"
    return None, "no_catalogue_match"


def _spec_defaults(workspace: Path, builder: str) -> dict[str, Any]:
    """Declared parameter defaults for one builder (catalogue metadata, not invention)."""
    from physical_agent.hardware.editor import builder_specs

    for spec in builder_specs():
        if spec.builder != builder:
            continue
        defaults: dict[str, Any] = {}
        for item in spec.parameters:
            if item.default in (None, ""):
                continue
            raw = item.default
            kind = item.kind or ""
            if kind == "number":
                defaults[item.name] = float(raw)
            elif kind == "integer":
                defaults[item.name] = int(float(raw))
            elif kind == "boolean":
                defaults[item.name] = str(raw).lower() in ("true", "1", "yes")
            else:
                defaults[item.name] = str(raw)
        return defaults
    return {}


def cmd_create(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Turnkey first pass: open -> decompose -> place suggested parts -> save -> verify."""
    goal = req.get("goal") or ""
    if not goal.strip():
        return {"ok": False, "error": "missing goal"}

    registry = _get_registry(workspace)
    session = registry.create(document_id=req.get("document_id"))
    entry = _persist_session(workspace, session)
    inspect = session.inspect()

    decomposition = cmd_decompose(workspace, req)
    if not decomposition.get("ok"):
        return {"ok": False, "error": decomposition.get("error"), "session_id": session.session_id}

    placed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    index = 0

    # Build a deduplicated category plan; when the goal decomposition names no
    # placeable categories, fall back to the deterministic per-domain template
    # (the same _functional_submodules the MCP decompose_design_goal uses).
    category_plan: list[dict[str, str]] = []
    seen_categories: set[str] = set()
    for sub in decomposition.get("submodules", []):
        for category in sub.get("part_categories", []) or []:
            if category in seen_categories:
                continue
            seen_categories.add(category)
            category_plan.append({
                "submodule": str(sub.get("id", "?")),
                "category": category,
                "source": "goal_decomposition",
            })
    if not category_plan:
        from physical_agent.mcp_server import _functional_submodules

        for sub in _functional_submodules(goal, decomposition.get("domain", "mechanism")):
            for category in sub.get("part_categories", []) or []:
                if category in seen_categories:
                    continue
                seen_categories.add(category)
                category_plan.append({
                    "submodule": str(sub.get("id", "?")),
                    "category": category,
                    "source": "domain_template_fallback",
                })

    for plan in category_plan:
        category = plan["category"]
        builder, how = _pick_builder(workspace, category)
        if builder is None:
            skipped.append({
                "submodule": plan["submodule"],
                "category": category,
                "reason": how,
            })
            continue
        position = (round(index * 0.12, 3), 0.0, 0.0)
        added = cmd_add(workspace, {
            "session_id": session.session_id,
            "builder": builder,
            "position_m": position,
        })
        parameters_used: dict[str, Any] | None = None
        if not added.get("ok"):
            # The catalogue declares defaults the editor does not apply; retry
            # once with them, deterministically and from catalogue metadata.
            defaults = _spec_defaults(workspace, builder)
            if defaults:
                parameters_used = defaults
                added = cmd_add(workspace, {
                    "session_id": session.session_id,
                    "builder": builder,
                    "parameters": defaults,
                    "position_m": position,
                })
        if added.get("ok"):
            placed.append({
                "submodule": plan["submodule"],
                "category": category,
                "builder": builder,
                "matched_by": how,
                "plan_source": plan["source"],
                "parameters": parameters_used or {},
                "instance_id": added.get("instance_id"),
            })
            index += 1
        else:
            skipped.append({
                "submodule": plan["submodule"],
                "category": category,
                "error": added.get("error", "add refused"),
            })

    verify_report = None
    if req.get("auto_verify", True) and session.assembly.instances:
        verify_report = cmd_verify(workspace, {"session_id": session.session_id})

    return {
        "ok": True,
        "session_id": session.session_id,
        "goal": goal,
        "domain": decomposition.get("domain"),
        "submodules": decomposition.get("submodules"),
        "document_id": session.document_id,
        "persisted": _persist_session(workspace, session),
        "instance_count": len(session.assembly.instances),
        "mate_count": len(session.assembly.mates),
        "placed": placed,
        "skipped": skipped,
        "verify": verify_report,
        "next_steps": (
            "mate the placed parts with physide_mate (read ports with "
            "physide_session action=part), then physide_session action=verify "
            "and action=simulate"
        ),
        "physical_validation": False,
    }


def cmd_batch(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Run many add/mate ops on one session in a single process.

    Same deterministic library calls as add/mate, but one Python startup and
    one persistence pass, so building a multi-part assembly does not spawn a
    process per part. Ops: [{"op": "add", "builder", "parameters",
    "position_m", "rotation_deg", "id"?}, {"op": "mate", "child",
    "child_port", "parent", "parent_port", "joint", "limits", ...}]. Each
    result carries the op's own "id" (or its index) plus ok/error and, for
    adds, the assigned instance_id.
    """
    ops = req.get("ops")
    if not isinstance(ops, list) or not ops:
        return {"ok": False, "error": "missing ops list"}

    registry = _get_registry(workspace)
    session_id = req.get("session_id") or ""
    if session_id:
        try:
            session = _open_session(workspace, registry, session_id)
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc)}
    else:
        session = registry.create(document_id=req.get("document_id"))

    results: list[dict[str, Any]] = []
    for index, op in enumerate(ops):
        label = op.get("id") or f"#{index}"
        kind = op.get("op")
        entry: dict[str, Any] = {"id": label, "op": kind}
        try:
            if kind == "add":
                builder = op.get("builder") or ""
                if not builder:
                    raise RuntimeError("add op missing builder")
                pos = op.get("position_m")
                rot = op.get("rotation_deg")
                position = tuple(float(v) for v in pos) if pos else (0.0, 0.0, 0.0)
                rotation = tuple(float(v) for v in rot) if rot else (0.0, 0.0, 0.0)
                if len(position) != 3 or len(rotation) != 3:
                    raise RuntimeError("position_m and rotation_deg need 3 values each")
                result = session.add_catalogue_part(
                    builder,
                    op.get("parameters") or {},
                    instance_id=op.get("instance_id"),
                    position_m=position,
                    rotation_deg=rotation,
                )
                entry["ok"] = True
                entry["instance_id"] = result.get("instance_id")
            elif kind == "mate":
                missing = [
                    key for key in ("child", "child_port", "parent", "parent_port")
                    if not op.get(key)
                ]
                if missing:
                    raise RuntimeError(f"mate op missing: {', '.join(missing)}")
                slide = op.get("slide_m")
                limits = op.get("limits")
                result = session.mate(
                    op["child"],
                    op["child_port"],
                    op["parent"],
                    op["parent_port"],
                    offset_m=float(op.get("offset_m") or 0.0),
                    roll_deg=float(op.get("roll_deg") or 0.0),
                    slide_m=(float(slide[0]), float(slide[1])) if slide else (0.0, 0.0),
                    joint=op.get("joint") or "fixed",
                    joint_axis=op.get("joint_axis") or "z",
                    limits=(float(limits[0]), float(limits[1])) if limits else (0.0, 0.0),
                    role=op.get("role") or "tree",
                )
                entry["ok"] = True
                entry["joint"] = op.get("joint") or "fixed"
            elif kind == "elect_role":
                instance_id = op.get("instance_id") or ""
                role = op.get("role") or ""
                if not instance_id or not role:
                    raise RuntimeError("elect_role op missing instance_id/role")
                rec = session.set_electrical_role(
                    instance_id, role,
                    current_a=op.get("current_a"),
                    capacity_a=op.get("capacity_a"),
                    voltage_v=op.get("voltage_v"),
                    rail=op.get("rail") or "",
                    note=op.get("note") or "",
                )
                entry["ok"] = True
                entry["instance_id"] = instance_id
            elif kind == "net":
                net_id = op.get("net_id") or ""
                endpoints = op.get("endpoints") or []
                if not net_id or not endpoints:
                    raise RuntimeError("net op missing net_id/endpoints")
                result = session.connect_net(
                    net_id, list(endpoints),
                    kind=op.get("kind") or "power",
                    nominal_voltage_v=float(op.get("nominal_voltage_v") or 0.0),
                    awg=op.get("awg"),
                )
                entry["ok"] = True
                entry["net_id"] = net_id
                entry["net"] = result.get("net", {}).get("id", net_id)
            elif kind == "bus":
                instance_id = op.get("instance_id") or ""
                if not instance_id or op.get("address") is None:
                    raise RuntimeError("bus op missing instance_id/address")
                rec = session.set_bus_address(instance_id, op["address"], bus=op.get("bus") or "")
                entry["ok"] = True
                entry["instance_id"] = instance_id
                entry["address"] = op["address"]
            elif kind == "promote":
                path = op.get("path") or ""
                if not path:
                    raise RuntimeError("promote op missing path")
                pos = op.get("position_m")
                position = tuple(float(v) for v in pos) if pos else (0.0, 0.0, 0.0)
                name = session.editor.add_subassembly(
                    path,
                    instance_id=op.get("instance_id"),
                    position_m=position,
                )
                part = session.editor._instance(name).part
                entry["ok"] = True
                entry["instance_id"] = name
                entry["promoted_ports"] = part.parameters.get("promoted_ports", [])
            elif kind == "set_req":
                reqs = op.get("requirements") or []
                session.set_requirements(reqs)
                entry["ok"] = True
                entry["requirements"] = len(reqs)
            else:
                entry["ok"] = False
                entry["error"] = f"unknown batch op {kind!r}"
        except Exception as exc:  # noqa: BLE001 - per-op typed failure
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)

    entry_persisted = _persist_session(workspace, session)
    inspect = session.inspect()
    return {
        "ok": True,
        "session_id": session.session_id,
        "document_id": session.document_id,
        "results": results,
        "persisted": entry_persisted,
        "instance_count": inspect["instance_count"],
        "mate_count": inspect["mate_count"],
        "scene_sha256": inspect["scene_sha256"],
        "physical_validation": False,
    }


def cmd_compile_articulated(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Replace a session with an agent-authored link/joint graph.

    Same library entry point as the MCP compile_articulated_structure. The
    spec is the ArticulatedStructureSpec (link solids + sites + joints with
    kind/limits/pose). Compilation is atomic against a temp assembly.
    """
    registry = _get_registry(workspace)
    session_id = req.get("session_id") or ""
    if session_id:
        try:
            session = _open_session(workspace, registry, session_id)
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc)}
    else:
        session = registry.create(document_id=req.get("document_id"))
    spec = req.get("spec")
    if not isinstance(spec, dict):
        return {"ok": False, "error": "missing spec"}
    try:
        result = session.compile_articulated_structure(spec)
    except Exception as exc:  # noqa: BLE001 - typed compile refusal
        return {"ok": False, "error": f"compile refused: {type(exc).__name__}: {exc}"}
    entry = _persist_session(workspace, session)
    inspect = session.inspect()
    return {
        "ok": True,
        "session_id": session.session_id,
        "compile": result,
        "persisted": entry,
        "instance_count": inspect["instance_count"],
        "mate_count": inspect["mate_count"],
        "scene_sha256": inspect["scene_sha256"],
        "physical_validation": False,
    }


def cmd_add_subassembly(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Promote a saved design document into the session as one nested module."""
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    path = req.get("path") or ""
    if not path:
        return {"ok": False, "error": "missing path to a saved design document"}
    pos = req.get("position_m")
    position = tuple(float(v) for v in pos) if pos else (0.0, 0.0, 0.0)
    try:
        name = session.editor.add_subassembly(
            path,
            instance_id=req.get("instance_id"),
            position_m=position,
        )
        part = session.editor._instance(name).part
    except Exception as exc:  # noqa: BLE001 - typed refusal
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    entry = _persist_session(workspace, session)
    return {
        "ok": True,
        "session_id": session.session_id,
        "instance_id": name,
        "module_id": part.parameters.get("module_id"),
        "promoted_ports": part.parameters.get("promoted_ports"),
        "envelope_m": part.parameters.get("envelope_m"),
        "persisted": entry,
        "scene_sha256": session.scene_sha256(),
        "physical_validation": False,
    }


def cmd_connect_net(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Wire ``instance.port`` terminals into a named electrical net."""
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    net_id = req.get("net_id") or ""
    endpoints = req.get("endpoints") or []
    if not net_id or not endpoints:
        return {"ok": False, "error": "missing net_id and/or endpoints"}
    try:
        result = session.connect_net(
            net_id,
            list(endpoints),
            kind=req.get("kind") or "power",
            nominal_voltage_v=float(req.get("nominal_voltage_v") or 0.0),
            awg=req.get("awg"),
        )
    except Exception as exc:  # noqa: BLE001 - typed refusal
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    entry = _persist_session(workspace, session)
    result["persisted"] = entry
    result["physical_validation"] = False
    return result


def cmd_set_electrical_role(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    """Stamp electrical role/current on a placed instance."""
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    instance_id = req.get("instance_id") or ""
    role = req.get("role") or ""
    if not instance_id or not role:
        return {"ok": False, "error": "missing instance_id and/or role"}
    record = session.set_electrical_role(
        instance_id,
        role,
        current_a=req.get("current_a"),
        capacity_a=req.get("capacity_a"),
        voltage_v=req.get("voltage_v"),
        rail=req.get("rail") or "",
        note=req.get("note") or "",
    )
    entry = _persist_session(workspace, session)
    return {"ok": True, "session_id": session.session_id, **record,
            "persisted": entry, "physical_validation": False}


def cmd_set_bus_address(workspace: Path, req: dict[str, Any]) -> dict[str, Any]:
    registry = _get_registry(workspace)
    try:
        session = _session(workspace, registry, req)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    instance_id = req.get("instance_id") or ""
    if not instance_id or req.get("address") is None:
        return {"ok": False, "error": "missing instance_id and/or address"}
    record = session.set_bus_address(instance_id, req["address"], bus=req.get("bus") or "")
    entry = _persist_session(workspace, session)
    return {"ok": True, "session_id": session.session_id, **record,
            "persisted": entry, "physical_validation": False}


COMMANDS: dict[str, Any] = {
    "status": cmd_status,
    "open": cmd_open,
    "decompose": cmd_decompose,
    "parts": cmd_parts,
    "add": cmd_add,
    "mate": cmd_mate,
    "inspect": cmd_inspect,
    "part": cmd_part,
    "save": cmd_save,
    "verify": cmd_verify,
    "analyse": cmd_analyse,
    "simulate": cmd_simulate,
    "saved": cmd_saved,
    "close": cmd_close,
    "create": cmd_create,
    "batch": cmd_batch,
    "compile_articulated": cmd_compile_articulated,
    "add_subassembly": cmd_add_subassembly,
    "connect_net": cmd_connect_net,
    "elect_role": cmd_set_electrical_role,
    "bus_address": cmd_set_bus_address,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Franklin PhysIDE bridge for DSH")
    parser.add_argument("--request-b64", default="", help="base64 JSON request")
    parser.add_argument("--workspace", default="", help="design workspace override")
    args = parser.parse_args(argv)

    if not args.request_b64:
        return _emit({"ok": False, "error": "missing --request-b64"})

    try:
        request = json.loads(base64.b64decode(args.request_b64).decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return _emit({"ok": False, "error": f"bad request b64: {exc}"})

    if not isinstance(request, dict) or not request.get("command"):
        return _emit({"ok": False, "error": "request needs a command"})

    workspace = Path(args.workspace) if args.workspace else WORKSPACE_DEFAULT
    workspace = Path(os.environ.get("FRANKLIN_ROOT") or workspace).resolve()

    try:
        _bootstrap(workspace)
    except Exception as exc:  # noqa: BLE001 - bridge boundary
        return _emit({"ok": False, "error": f"harness bootstrap failed: {exc}"}, code=2)

    handler = COMMANDS.get(request["command"])
    if handler is None:
        return _emit({
            "ok": False,
            "error": f"unknown command {request['command']!r}",
            "commands": sorted(COMMANDS),
        })

    try:
        payload = handler(workspace, request)
    except Exception as exc:  # noqa: BLE001 - bridge boundary
        return _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    if not isinstance(payload, dict):
        payload = {"ok": True, "result": payload}
    return _emit(payload)


if __name__ == "__main__":
    sys.exit(main())
