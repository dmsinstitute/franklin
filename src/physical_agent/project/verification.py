"""The verification graph: requirement → decision → analysis → evidence → status.

This is the spine. Every other engine in the project produces analyses; this is
what turns an analysis into a *verdict on a requirement*, and — the part that
makes the loop closed — what decides which verdicts stop being true when the
design changes.

Staleness is computed, never remembered. An analysis records the ids and
versions of everything it read. When a part is revised its version bumps, and
any analysis whose recorded version no longer matches is stale by arithmetic.
Nothing has to remember to invalidate anything, which matters because the thing
that gets forgotten is always the one that mattered.

The status vocabulary is deliberately six-valued. ``failed`` and ``untested``
are different problems needing different work; ``blocked`` says the check could
not run at all, which is different again from it running and failing; and
``invalidated`` says a result was true of a design that no longer exists. A
three-valued pass/fail/unknown collapses those and loses the distinction that
tells an engineer what to do next.
"""

from __future__ import annotations

from typing import Any

from .model import (
    CONFIDENCE_RANK, CONSERVATIVE, Analysis, Evidence, EvidenceStatus, Project,
    Requirement, new_id,
)


class VerificationError(ValueError):
    """A verification structure that cannot mean what it says."""


# --------------------------------------------------------------------- #
# recording
# --------------------------------------------------------------------- #


def record_analysis(project: Project, *, name: str, domain: str, method: str,
                    addresses: list[str], inputs: list[str],
                    results: dict[str, float],
                    assumptions: list[str] | None = None,
                    applicability: str = "",
                    confidence: str = "simulated",
                    status: str = "ran",
                    reason: str = "") -> Analysis:
    """Record a run, capturing the version of every input it read.

    The version capture is the whole point. Without it an analysis is a number
    with a timestamp, and the only way to know whether it still applies is to
    re-run everything.
    """

    unknown = [item for item in addresses if project.get(item) is None]
    if unknown:
        raise VerificationError(
            f"analysis {name!r} claims to address {unknown}, which this "
            "project does not contain; an analysis of a requirement nobody "
            "stated cannot be checked against anything")

    versions: dict[str, int] = {}
    missing_inputs = []
    for identifier in inputs:
        entity = project.get(identifier)
        if entity is None:
            missing_inputs.append(identifier)
            continue
        versions[identifier] = getattr(entity, "version", 1)
    if missing_inputs:
        raise VerificationError(
            f"analysis {name!r} reads {missing_inputs}, which are not in the "
            "project; an input that cannot be found cannot be watched for "
            "change, and the analysis would never go stale")

    analysis = Analysis(
        id=new_id("an"), name=name, domain=domain,  # type: ignore[arg-type]
        method=method, addresses=list(addresses), inputs=list(inputs),
        input_versions=versions, status=status,  # type: ignore[arg-type]
        results=dict(results), assumptions=list(assumptions or []),
        applicability=applicability,
        confidence=confidence, reason=reason)  # type: ignore[arg-type]
    project.add(analysis)
    return analysis


def judge(project: Project, analysis: Analysis, *,
          quantity: str = "") -> list[Evidence]:
    """Turn an analysis into a verdict on each requirement it addresses.

    The comparison is against the requirement's own target and comparator, so a
    single analysis can satisfy one requirement and fail another without any
    special handling.
    """

    produced: list[Evidence] = []
    for identifier in analysis.addresses:
        requirement = project.requirement(identifier)
        key = quantity or requirement.measured_quantity
        measured = analysis.results.get(key)

        if analysis.status != "ran":
            evidence = _evidence(requirement, analysis, "blocked", None,
                                 reason=(analysis.reason
                                         or f"the analysis did not run "
                                            f"({analysis.status})"))
        elif measured is None:
            evidence = _evidence(
                requirement, analysis, "blocked", None,
                reason=(f"the analysis produced {sorted(analysis.results)} and "
                        f"nothing called {key!r}; it does not answer this "
                        "requirement"))
        else:
            evidence = _verdict(project, requirement, analysis, measured)

        project.add(evidence)
        produced.append(evidence)
    return produced


def _verdict(project: Project, requirement: Requirement, analysis: Analysis,
             measured: float) -> Evidence:
    target = requirement.target
    if target is None:
        return _evidence(requirement, analysis, "provisionally_verified",
                         measured,
                         reason="the requirement states no numeric target, so "
                                "this records the measurement without a test")

    comparator = requirement.comparator
    passes = {
        "<=": measured <= target, ">=": measured >= target,
        "==": abs(measured - target) <= 1e-9 * max(1.0, abs(target)),
        "in": True, "bool": bool(measured),
    }.get(comparator, False)

    margin = ((target - measured) / abs(target) if comparator == "<="
              else (measured - target) / abs(target)) if target else None

    if not passes:
        return _evidence(
            requirement, analysis, "failed", measured, margin=margin,
            reason=(f"{requirement.name} is {measured:.6g} {requirement.unit} "
                    f"against a {comparator} {target:.6g} "
                    f"{requirement.unit} requirement"
                    f" — short by {abs(margin):.1%}" if margin is not None
                    else ""))

    # It passes. Whether that counts depends on how well the analysis is
    # supported, and on whether the requirement demanded more.
    achieved = analysis.confidence
    if CONFIDENCE_RANK.get(achieved, 0) < CONFIDENCE_RANK.get(
            requirement.demands, 0):
        return _evidence(
            requirement, analysis, "provisionally_verified", measured,
            margin=margin, confidence=achieved,
            reason=(f"the number passes with {margin:.1%} margin, but this "
                    f"analysis is {achieved!r} support and the requirement "
                    f"demands {requirement.demands!r}"))

    if requirement.safety_critical and achieved not in CONSERVATIVE:
        return _evidence(
            requirement, analysis, "provisionally_verified", measured,
            margin=margin, confidence=achieved,
            reason=(f"a safety-critical requirement cannot rest on {achieved!r} "
                    "support; it needs a conservative bound, not a typical case"))

    return _evidence(requirement, analysis, "verified", measured,
                     margin=margin, confidence=achieved,
                     reason=f"passes with {margin:.1%} margin"
                     if margin is not None else "passes")


def _evidence(requirement: Requirement, analysis: Analysis,
              status: EvidenceStatus, measured: float | None, *,
              margin: float | None = None, confidence: str = "unresolved",
              reason: str = "") -> Evidence:
    return Evidence(
        id=new_id("ev"), name=f"{requirement.name}<-{analysis.method}",
        requirement_id=requirement.id, analysis_id=analysis.id,
        status=status, measured=measured, target=requirement.target,
        margin=margin, confidence=confidence,  # type: ignore[arg-type]
        reason=reason)


# --------------------------------------------------------------------- #
# staleness
# --------------------------------------------------------------------- #


def stale_analyses(project: Project) -> list[dict[str, Any]]:
    """Analyses whose inputs have moved since they ran.

    The version arithmetic lives in ``graph.store`` now, and this is the
    adapter. That is the point of the unification rather than an implementation
    detail: while this function did its own comparison, an analysis could not be
    invalidated by a change to a geometry it read through ``hardware``, because
    the arithmetic could not see across the seam. Running it over the graph
    means the same rule applies to every input regardless of which layer holds
    it, and there is one place to be wrong instead of three.
    """

    from .. import graph as G

    unified = G.from_project(project)
    by_analysis: dict[str, dict[str, Any]] = {}
    for finding in G.stale(unified):
        node = unified.node(finding["node"])
        if node.kind != "analysis":
            continue
        analysis = project.get(node.origin_id)
        if analysis is None or getattr(analysis, "status", "") == "stale":
            continue
        row = by_analysis.setdefault(node.origin_id, {
            "analysis": node.origin_id, "name": node.name,
            "method": getattr(analysis, "method", ""), "changed": []})
        source = finding.get("input", "")
        row["changed"].append({
            "input": (unified.node(source).origin_id
                      if source in unified else source),
            "name": finding.get("input_name", ""),
            "was": finding["read_at_version"], "now": finding["now_at_version"],
            "why": ("removed from the project"
                    if finding["now_at_version"] is None else
                    "revised since this analysis ran"),
        })
    return list(by_analysis.values())


def invalidate_stale(project: Project) -> dict[str, Any]:
    """Mark stale analyses and the evidence that rested on them.

    Called after every design change. Evidence is not deleted — the record of
    what was once shown, and of what invalidated it, is exactly what stops the
    revision loop from re-treading a path it has already tried.
    """

    stale = stale_analyses(project)
    stale_ids = {row["analysis"] for row in stale}
    touched_analyses, touched_evidence = [], []

    for analysis in project.analyses:
        if analysis.id in stale_ids and analysis.status != "stale":
            analysis.status = "stale"
            touched_analyses.append(analysis.id)

    for evidence in project.evidence:
        if evidence.analysis_id in stale_ids and \
                evidence.status != "invalidated":
            row = next(r for r in stale if r["analysis"] == evidence.analysis_id)
            evidence.status = "invalidated"
            evidence.invalidated_by = [c["input"] for c in row["changed"]]
            evidence.reason = (
                "invalidated: "
                + "; ".join(f"{c.get('name') or c['input']} {c['why']}"
                            for c in row["changed"]))
            touched_evidence.append(evidence.id)

    return {
        "schema": "franklin.invalidation.v1",
        "stale_analyses": touched_analyses,
        "invalidated_evidence": touched_evidence,
        "detail": stale,
        "untouched_evidence": [
            e.id for e in project.evidence
            if e.id not in touched_evidence and e.status != "invalidated"],
        "verdict": (
            "nothing went stale" if not touched_evidence else
            f"{len(touched_evidence)} piece(s) of evidence invalidated by "
            f"{len(touched_analyses)} stale analysis(es); "
            f"{len([e for e in project.evidence if e.id not in touched_evidence and e.status != 'invalidated'])} "
            "left standing"),
    }


# --------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------- #


def requirement_status(project: Project,
                       requirement: Requirement) -> dict[str, Any]:
    """The current verdict on one requirement, and why."""

    evidence = [e for e in project.evidence
                if e.requirement_id == requirement.id]
    live = [e for e in evidence if e.status != "invalidated"]

    if not evidence:
        status: EvidenceStatus = "untested"
        reason = ("nothing has checked this requirement; it is not failing, it "
                  "is unexamined")
    elif not live:
        status = "invalidated"
        reason = ("every piece of evidence for this requirement was "
                  "invalidated by a design change; it must be re-checked")
    elif any(e.status == "failed" for e in live):
        failures = [e for e in live if e.status == "failed"]
        status = "failed"
        reason = "; ".join(e.reason for e in failures)
    elif any(e.status == "verified" for e in live):
        status = "verified"
        reason = next(e.reason for e in live if e.status == "verified")
    elif any(e.status == "provisionally_verified" for e in live):
        status = "provisionally_verified"
        reason = next(e.reason for e in live
                      if e.status == "provisionally_verified")
    else:
        status = "blocked"
        reason = "; ".join(e.reason for e in live)

    blocking = [d for d in requirement.depends_on
                if _unmet(project, d)]
    if blocking and status not in {"failed"}:
        status = "blocked"
        reason = (f"depends on {blocking}, which "
                  + ("is" if len(blocking) == 1 else "are")
                  + " not satisfied")

    return {
        "requirement": requirement.id, "name": requirement.name,
        "kind": requirement.kind, "domain": requirement.domain,
        "statement": requirement.statement,
        "target": requirement.target, "unit": requirement.unit,
        "status": status, "reason": reason,
        "safety_critical": requirement.safety_critical,
        "demands": requirement.demands,
        "evidence": [e.id for e in live],
        "invalidated": [e.id for e in evidence if e.status == "invalidated"],
        "priority": requirement.priority,
    }


def _unmet(project: Project, identifier: str) -> bool:
    try:
        requirement = project.requirement(identifier)
    except KeyError:
        return False
    return requirement_status(project, requirement)["status"] not in {
        "verified", "provisionally_verified"}


def report(project: Project) -> dict[str, Any]:
    """The whole verification picture, ranked so the next action is obvious."""

    rows = [requirement_status(project, r) for r in project.requirements
            if r.kind in {"hard", "objective"}]

    by_status: dict[str, list[str]] = {}
    for row in rows:
        by_status.setdefault(row["status"], []).append(row["name"])

    failures = [r for r in rows if r["status"] == "failed"]
    # Rank by priority, then by how badly it misses: a safety requirement that
    # fails by 1% still outranks a cost target that fails by 50%.
    failures.sort(key=lambda r: (-r["priority"], r["name"]))

    untested = [r for r in rows if r["status"] == "untested"]
    invalidated = [r for r in rows if r["status"] == "invalidated"]
    blocked = [r for r in rows if r["status"] == "blocked"]
    verified = [r for r in rows if r["status"] == "verified"]
    provisional = [r for r in rows
                   if r["status"] == "provisionally_verified"]

    return {
        "schema": "franklin.verification.v1",
        "project": project.name,
        "sha256": project.content_sha256()[:16],
        "rows": rows,
        "by_status": by_status,
        "counts": {
            "verified": len(verified), "provisional": len(provisional),
            "failed": len(failures), "untested": len(untested),
            "blocked": len(blocked), "invalidated": len(invalidated),
        },
        "ok": not (failures or untested or blocked or invalidated),
        "next_actions": _next_actions(failures, invalidated, untested, blocked),
        "verdict": _overall(verified, provisional, failures, untested,
                            invalidated, blocked),
    }


def _next_actions(failures: list[dict[str, Any]],
                  invalidated: list[dict[str, Any]],
                  untested: list[dict[str, Any]],
                  blocked: list[dict[str, Any]]) -> list[dict[str, str]]:
    """What to do next, in the order it should be done.

    Invalidated work comes before new work: re-running a check that already
    exists is cheaper than designing around a failure that may have been fixed
    by the same change that invalidated it.
    """

    actions = []
    for row in invalidated:
        actions.append({
            "action": "re-run analysis", "requirement": row["name"],
            "why": ("its evidence was invalidated by a design change; the "
                    "result may now pass without any further design work")})
    for row in failures:
        actions.append({
            "action": "revise design", "requirement": row["name"],
            "why": row["reason"][:200]})
    for row in blocked:
        actions.append({
            "action": "unblock", "requirement": row["name"],
            "why": row["reason"][:200]})
    for row in untested:
        actions.append({
            "action": "run verification", "requirement": row["name"],
            "why": "no analysis has addressed this requirement"})
    return actions


def _overall(verified: list[Any], provisional: list[Any], failures: list[Any],
             untested: list[Any], invalidated: list[Any],
             blocked: list[Any]) -> str:
    total = (len(verified) + len(provisional) + len(failures) + len(untested)
             + len(invalidated) + len(blocked))
    if not total:
        return "no requirements to verify"
    if not (failures or untested or invalidated or blocked):
        note = (f", {len(provisional)} of them provisionally"
                if provisional else "")
        return f"all {total} requirement(s) satisfied{note}"
    parts = []
    if failures:
        parts.append(f"{len(failures)} failing")
    if invalidated:
        parts.append(f"{len(invalidated)} invalidated by a design change")
    if blocked:
        parts.append(f"{len(blocked)} blocked")
    if untested:
        parts.append(f"{len(untested)} never checked")
    return (f"{len(verified) + len(provisional)} of {total} satisfied; "
            + ", ".join(parts))


def trace(project: Project, requirement_id: str) -> dict[str, Any]:
    """The full chain behind one requirement, for an audit or an explanation."""

    requirement = project.requirement(requirement_id)
    status = requirement_status(project, requirement)
    chain = []
    for evidence in project.evidence:
        if evidence.requirement_id != requirement_id:
            continue
        analysis = project.get(evidence.analysis_id)
        chain.append({
            "evidence": evidence.id, "status": evidence.status,
            "measured": evidence.measured, "target": evidence.target,
            "margin": evidence.margin, "reason": evidence.reason,
            "invalidated_by": evidence.invalidated_by,
            "analysis": None if analysis is None else {
                "id": analysis.id, "method": analysis.method,
                "domain": analysis.domain, "status": analysis.status,
                "confidence": analysis.confidence,
                "assumptions": analysis.assumptions,
                "applicability": analysis.applicability,
                "inputs": [
                    {"id": i, "name": getattr(project.get(i), "name", "?"),
                     "version_then": analysis.input_versions.get(i),
                     "version_now": getattr(project.get(i), "version", None)}
                    for i in analysis.inputs],
            },
        })
    return {
        "requirement": status,
        "chain": chain,
        "revisions": [
            {"id": r.id, "summary": r.summary, "modified": r.modified}
            for r in project.revisions
            if requirement_id in r.motivated_by
            or any(i in r.modified for e in chain
                   for i in (e["analysis"] or {}).get("inputs", [])
                   if isinstance(i, str))],
    }
