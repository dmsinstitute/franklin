"""Read-only browser for saved MCP design transcripts (Studio cockpit).

Lists and loads :class:`~physical_agent.hardware.design_session.DesignTranscript`
JSON under allowlisted workspace paths. Studio never replays or mutates through
these helpers — apply/reject remains a later cut.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .design_episodes import EPISODE_DIRNAME
from .design_session import DesignTranscript

#: Extra allowlisted directories (relative to workspace) for agent-saved transcripts
#: outside the committed episode fixtures.
_EXTRA_TRANSCRIPT_DIRS: tuple[Path, ...] = (
    Path("artifacts") / "design_transcripts",
)


def transcript_roots(workspace: str | Path) -> list[Path]:
    """Absolute allowlisted directories that may contain transcript JSON."""

    root = Path(workspace).resolve()
    dirs = [root / EPISODE_DIRNAME]
    for relative in _EXTRA_TRANSCRIPT_DIRS:
        dirs.append(root / relative)
    return dirs


def _safe_under(root: Path, candidate: Path) -> bool:
    try:
        return str(candidate.resolve()).startswith(str(root.resolve()))
    except OSError:
        return False


def list_design_transcripts(workspace: str | Path = ".") -> list[dict[str, Any]]:
    """Summaries of every ``*.json`` transcript under allowlisted roots."""

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for directory in transcript_roots(workspace):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            if not path.is_file():
                continue
            key = path.name
            if key in seen:
                continue
            seen.add(key)
            entry: dict[str, Any] = {
                "name": path.name,
                "path": str(path.resolve()),
                "ok": True,
                "recorded_by": "unspecified",
                "call_count": 0,
                "session_id": "",
                "sample": None,
                "document_id": None,
                "transcript_sha256": "",
                "error": None,
            }
            try:
                transcript = DesignTranscript.model_validate(
                    json.loads(path.read_text(encoding="utf-8"))
                )
                entry.update(
                    {
                        "recorded_by": transcript.recorded_by,
                        "call_count": len(transcript.calls),
                        "session_id": transcript.session_id,
                        "sample": transcript.sample,
                        "document_id": transcript.document_id,
                        "transcript_sha256": transcript.transcript_sha256,
                    }
                )
            except Exception as exc:
                entry["ok"] = False
                entry["error"] = f"{type(exc).__name__}: {exc}"
            items.append(entry)
    items.sort(key=lambda item: item["name"])
    return items


def load_design_transcript(
    name: str, *, workspace: str | Path = "."
) -> dict[str, Any]:
    """Load one transcript by basename from an allowlisted directory.

    Returns a structured error payload when the name is missing or invalid —
    never invents a silent empty transcript.
    """

    basename = Path(name).name
    if not basename or basename != name or "/" in name or "\\" in name:
        return {"ok": False, "error": "transcript name must be a bare filename"}
    if not basename.endswith(".json"):
        return {"ok": False, "error": "transcript must be a .json file"}

    for directory in transcript_roots(workspace):
        candidate = (directory / basename).resolve()
        if not _safe_under(directory, candidate):
            continue
        if not candidate.is_file():
            continue
        try:
            transcript = DesignTranscript.model_validate(
                json.loads(candidate.read_text(encoding="utf-8"))
            )
        except Exception as exc:
            return {
                "ok": False,
                "name": basename,
                "error": f"{type(exc).__name__}: {exc}",
            }
        payload = transcript.as_dict()
        payload["ok"] = True
        payload["name"] = basename
        payload["path"] = str(candidate)
        return payload

    return {
        "ok": False,
        "name": basename,
        "error": "transcript not found in allowlisted directories",
    }


def validation_summary(session: Any) -> dict[str, Any]:
    """Aggregate report / requirements / electrical / lightweight verify.

    Surfaces ``missing`` and ``unevaluated`` as-is. Does not invent pass.
    """

    from .electrical import analyse_electrical
    from .requirements import check_requirements, get_requirements

    items: list[dict[str, Any]] = []
    assembly = session.assembly

    report = session.report()
    if report.get("empty"):
        return {
            "ok": True,
            "empty": True,
            "worst": "empty",
            "pass_count": 0,
            "fail_count": 0,
            "unevaluated_count": 0,
            "items": [],
            "physical_validation": False,
        }

    def _push(
        source: str,
        label: str,
        *,
        passed: bool | None,
        evaluated: bool = True,
        instance_id: str = "",
        detail: str = "",
    ) -> None:
        if not evaluated:
            status = "unevaluated"
        elif passed is True:
            status = "pass"
        elif passed is False:
            status = "fail"
        else:
            status = "unevaluated"
        items.append(
            {
                "source": source,
                "label": label,
                "status": status,
                "instance_id": instance_id,
                "detail": detail,
            }
        )

    for key, label in (
        ("interference", "Interference"),
        ("stability", "Stability"),
        ("deflection", "Deflection"),
        ("access", "Fastener access"),
    ):
        block = report.get(key) or {}
        detail = ""
        subject = ""
        if key == "interference":
            failing = block.get("failing") or []
            detail = ", ".join(failing[:4])
            if failing:
                subject = str(failing[0]).split("/")[0].strip()
        elif key == "access":
            blocked = block.get("blocked") or []
            detail = ", ".join(blocked[:4])
            if blocked:
                subject = str(blocked[0])
        _push(
            "report",
            label,
            passed=bool(block.get("passed")),
            instance_id=subject,
            detail=detail,
        )

    declared = {item.id: item for item in get_requirements(assembly)}
    req_report = check_requirements(assembly, fast=True)
    for result in req_report.results:
        req = declared.get(result.id)
        subject = req.subject if req is not None else ""
        _push(
            "requirements",
            result.id,
            passed=result.passed if result.evaluated else None,
            evaluated=result.evaluated,
            instance_id=subject,
            detail=result.detail or result.note,
        )

    if assembly.instances:
        electrical = analyse_electrical(assembly)
        for finding in electrical.findings:
            _push(
                "electrical",
                finding.code,
                passed=finding.passed,
                instance_id=finding.instance_id,
                detail=finding.detail or "",
            )
        if not electrical.findings:
            _push(
                "electrical",
                "Electrical",
                passed=electrical.passed,
                detail="no findings",
            )

    # Static verify stays behind the Verify button — folding it into every
    # refresh made the cockpit lag on ordinary edits.

    pass_count = sum(1 for item in items if item["status"] == "pass")
    fail_count = sum(1 for item in items if item["status"] == "fail")
    unevaluated_count = sum(1 for item in items if item["status"] == "unevaluated")
    if fail_count:
        worst = "fail"
    elif unevaluated_count:
        worst = "unevaluated"
    elif pass_count:
        worst = "pass"
    else:
        worst = "empty"

    return {
        "ok": True,
        "empty": False,
        "worst": worst,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "unevaluated_count": unevaluated_count,
        "items": items,
        "physical_validation": False,
    }


__all__ = [
    "list_design_transcripts",
    "load_design_transcript",
    "transcript_roots",
    "validation_summary",
]
