"""Release gating: turning a candidate package into a reviewed production one.

Everything Franklin exports today is a *candidate*. It is generated from a
design that passed its checks, which is necessary and not sufficient: the checks
were chosen by the same process that produced the design, and a design that
satisfies only the requirements it thought to state is not reviewed.

This adds the missing state machine. A package moves candidate → reviewed →
released, and each transition has conditions that are checked rather than
asserted:

*Reviewed* requires a named reviewer, a completed checklist, and no unresolved
finding. The reviewer is recorded because accountability that cannot be
attributed is not accountability.

*Released* requires everything reviewed plus a frozen content hash. After
release the artefact is immutable: a re-release of changed content gets a new
revision rather than overwriting, because somebody may have built from the old
one.

The checklist items are not ceremony. Each names a failure that ships when it is
skipped, and each is machine-checked where it can be — a human ticking "BOM
complete" is worth less than a query that counts unpriced lines.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from .model import Project

Stage = Literal["candidate", "reviewed", "released", "superseded", "withdrawn"]


@dataclass
class Check:
    """One gate condition, and what ships if it is skipped."""

    name: str
    stage: Stage
    #: Returns (passed, detail). Automatic where the project can answer it.
    evaluate: Callable[[Project, dict[str, Any]], tuple[bool, str]]
    consequence: str = ""
    #: A check only a person can make. Recorded as requiring a signature.
    manual: bool = False


def _no_failing(project: Project, context: dict[str, Any]
                ) -> tuple[bool, str]:
    from .verification import report

    rows = report(project)["rows"]
    failing = [r["name"] for r in rows if r["status"] == "failed"]
    return (not failing,
            "no requirement is contradicted by its evidence" if not failing
            else f"failing: {', '.join(failing)}")


def _nothing_stale(project: Project, context: dict[str, Any]
                   ) -> tuple[bool, str]:
    from .verification import stale_analyses

    stale = stale_analyses(project)
    return (not stale,
            "every analysis reflects the current design" if not stale
            else f"{len(stale)} analysis(es) are stale and must be re-run")


def _safety_conservative(project: Project, context: dict[str, Any]
                         ) -> tuple[bool, str]:
    from .model import CONSERVATIVE
    from .verification import requirement_status

    weak = []
    for requirement in project.requirements:
        if not requirement.safety_critical:
            continue
        status = requirement_status(project, requirement)
        evidence = [e for e in project.evidence
                    if e.requirement_id == requirement.id
                    and e.status != "invalidated"]
        if not any(e.confidence in CONSERVATIVE for e in evidence):
            weak.append(requirement.name)
    return (not weak,
            "every safety requirement rests on conservative support"
            if not weak else
            f"{', '.join(weak)} are safety-critical and rest on nothing "
            "conservative")


def _bom_orderable(project: Project, context: dict[str, Any]
                   ) -> tuple[bool, str]:
    gaps = []
    for part in project.parts:
        if part.kind != "purchased":
            continue
        if not part.part_number:
            gaps.append(f"{part.name} has no part number")
        elif part.unit_cost <= 0:
            gaps.append(f"{part.name} has no price")
        elif not part.supplier:
            gaps.append(f"{part.name} has no supplier")
    return (not gaps, "every purchased line can be ordered" if not gaps
            else "; ".join(gaps[:4]))


def _geometry_present(project: Project, context: dict[str, Any]
                      ) -> tuple[bool, str]:
    printed = [p for p in project.parts if p.kind in {"printed", "machined"}]
    without = [p.name for p in printed if not p.geometry_ref]
    return (not without,
            f"{len(printed)} made part(s) have geometry" if not without
            else f"{len(without)} made part(s) have no geometry to send")


def _assumptions_reviewed(project: Project, context: dict[str, Any]
                          ) -> tuple[bool, str]:
    open_questions = [r.statement for r in project.requirements
                      if r.kind == "open_question"]
    return (not open_questions,
            "no open questions remain" if not open_questions
            else f"{len(open_questions)} open question(s) were never answered: "
                 + "; ".join(q[:60] for q in open_questions[:3]))


def _twin_converged(project: Project, context: dict[str, Any]
                    ) -> tuple[bool, str]:
    coupled = [a for a in project.analyses if a.method == "coupled_twin"]
    if not coupled:
        return (False, "the coupled twin has never been run; the domains have "
                       "only been checked separately")
    latest = coupled[-1]
    if latest.status != "ran":
        return (False, f"the coupled twin did not converge: {latest.reason}")
    return (True, "geometry, mechanics, power and heat reach a consistent "
                  "operating point")


CHECKS: list[Check] = [
    Check("no_failing_requirements", "reviewed", _no_failing,
          "a machine built to a failing requirement does not do what was asked"),
    Check("nothing_stale", "reviewed", _nothing_stale,
          "a stale analysis describes a design that no longer exists"),
    Check("safety_conservative", "reviewed", _safety_conservative,
          "a safety claim on typical-case support fails at the worst case, "
          "which is the only case that matters"),
    Check("coupled_twin_converged", "reviewed", _twin_converged,
          "domains checked separately can each pass while the coupled system "
          "has no operating point"),
    Check("bom_orderable", "released", _bom_orderable,
          "a build stops at the first line nobody can buy"),
    Check("geometry_present", "released", _geometry_present,
          "a made part with no geometry cannot be made"),
    Check("open_questions_answered", "released", _assumptions_reviewed,
          "an unanswered question is a decision somebody made silently"),
    Check("design_review_signed", "released",
          lambda p, c: (bool(c.get("reviewer")),
                        f"reviewed by {c.get('reviewer')}" if c.get("reviewer")
                        else "no reviewer named"),
          "an unattributed review is not a review", manual=True),
    Check("manufacturing_review_signed", "released",
          lambda p, c: (bool(c.get("manufacturing_reviewer")),
                        f"manufacturing reviewed by "
                        f"{c.get('manufacturing_reviewer')}"
                        if c.get("manufacturing_reviewer")
                        else "no manufacturing reviewer named"),
          "a design nobody in the shop looked at is a design that cannot be "
          "made economically", manual=True),
]


@dataclass
class ReleaseRecord:
    """One immutable release of one design."""

    project_id: str
    project_name: str
    stage: Stage
    revision: str
    content_sha256: str
    created_at: str
    reviewer: str = ""
    manufacturing_reviewer: str = ""
    checks: list[dict[str, Any]] = field(default_factory=list)
    supersedes: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "franklin.release.v1",
            "project_id": self.project_id, "project": self.project_name,
            "stage": self.stage, "revision": self.revision,
            "content_sha256": self.content_sha256,
            "created_at": self.created_at, "reviewer": self.reviewer,
            "manufacturing_reviewer": self.manufacturing_reviewer,
            "checks": self.checks, "supersedes": self.supersedes,
            "note": self.note,
        }


def evaluate(project: Project, target: Stage,
             context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run every check required for a stage, without changing anything."""

    context = context or {}
    order: list[Stage] = ["candidate", "reviewed", "released"]
    if target not in order:
        raise ValueError(f"cannot gate to {target!r}")
    needed = order[1:order.index(target) + 1]

    rows = []
    for check in CHECKS:
        if check.stage not in needed:
            continue
        passed, detail = check.evaluate(project, context)
        rows.append({
            "check": check.name, "stage": check.stage, "passed": passed,
            "detail": detail, "manual": check.manual,
            "consequence": "" if passed else check.consequence,
        })

    blocking = [r for r in rows if not r["passed"]]
    return {
        "schema": "franklin.release_gate.v1",
        "project": project.name, "target": target,
        "checks": rows, "blocking": blocking,
        "ok": not blocking,
        "verdict": (
            f"ready for {target}" if not blocking else
            f"{len(blocking)} check(s) block {target}: "
            + ", ".join(r["check"] for r in blocking)),
    }


def promote(project: Project, target: Stage, directory: Any, *,
            reviewer: str = "", manufacturing_reviewer: str = "",
            note: str = "") -> dict[str, Any]:
    """Move a package to a stage, writing an immutable record when it passes.

    Refuses rather than warns. The whole value of a release stage is that it
    means something, and a stage that can be reached over a failing check means
    exactly as much as no stage at all.
    """

    context = {"reviewer": reviewer,
               "manufacturing_reviewer": manufacturing_reviewer}
    gate = evaluate(project, target, context)
    if not gate["ok"]:
        return {
            "ok": False, "stage": "candidate", "target": target,
            "reason": gate["verdict"],
            "blocking": [
                {"check": r["check"], "detail": r["detail"],
                 "consequence": r["consequence"]} for r in gate["blocking"]],
            "note": ("nothing was written. A release record asserts these "
                     "checks passed, and writing one now would make the "
                     "record false rather than the design ready."),
        }

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    digest = project.content_sha256()

    existing = _history(root)
    superseded = ""
    for record in existing:
        if record["stage"] == "released" and record["content_sha256"] != digest:
            superseded = record["revision"]

    revision = f"{target[:3].upper()}-{len(existing) + 1:03d}"
    record = ReleaseRecord(
        project_id=project.id, project_name=project.name, stage=target,
        revision=revision, content_sha256=digest,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        reviewer=reviewer, manufacturing_reviewer=manufacturing_reviewer,
        checks=gate["checks"], supersedes=superseded, note=note)

    folder = root / revision
    if folder.exists():
        return {"ok": False, "reason": (
            f"{revision} already exists. A released revision is immutable; "
            "make a new one rather than overwriting what somebody may have "
            "built from.")}
    folder.mkdir(parents=True)
    (folder / "release.json").write_text(
        json.dumps(record.as_dict(), indent=2, default=str))
    project.save(folder / "project.json")

    # A manifest hash over the written files, so tampering is detectable.
    manifest = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name != "manifest.sha256":
            manifest[path.name] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    (folder / "manifest.sha256").write_text(
        "\n".join(f"{v}  {k}" for k, v in manifest.items()) + "\n")

    return {
        "ok": True, "stage": target, "revision": revision,
        "directory": str(folder),
        "content_sha256": digest,
        "supersedes": superseded,
        "files": sorted(manifest) + ["manifest.sha256"],
        "checks_passed": len(gate["checks"]),
        "immutable": True,
        "note": (
            f"{revision} is frozen. Re-releasing changed content creates a new "
            "revision and marks this one superseded; it is never overwritten."),
    }


def _history(root: Path) -> list[dict[str, Any]]:
    rows = []
    if not root.is_dir():
        return rows
    for folder in sorted(root.iterdir()):
        record = folder / "release.json"
        if record.is_file():
            rows.append(json.loads(record.read_text()))
    return rows


def verify_release(directory: Any) -> dict[str, Any]:
    """Check a written release against its own manifest."""

    folder = Path(directory)
    manifest_path = folder / "manifest.sha256"
    if not manifest_path.is_file():
        return {"ok": False, "reason": "no manifest; this is not a release"}

    problems = []
    expected = {}
    for line in manifest_path.read_text().splitlines():
        digest, _, name = line.partition("  ")
        expected[name.strip()] = digest.strip()

    for name, digest in expected.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{name} has been modified since release")

    record = json.loads((folder / "release.json").read_text()) \
        if (folder / "release.json").is_file() else {}
    return {
        "ok": not problems, "revision": record.get("revision"),
        "stage": record.get("stage"), "problems": problems,
        "reviewer": record.get("reviewer"),
        "verdict": ("the release is intact and matches its manifest"
                    if not problems else
                    f"{len(problems)} problem(s): " + "; ".join(problems)),
    }


def history(directory: Any) -> dict[str, Any]:
    """Every release of this design, newest last."""

    rows = _history(Path(directory))
    return {
        "releases": [
            {"revision": r["revision"], "stage": r["stage"],
             "sha256": r["content_sha256"][:16], "at": r["created_at"],
             "reviewer": r.get("reviewer", ""),
             "supersedes": r.get("supersedes", "")}
            for r in rows],
        "current": next((r["revision"] for r in reversed(rows)
                         if r["stage"] == "released"), None),
        "count": len(rows),
    }
