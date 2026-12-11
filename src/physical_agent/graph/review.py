"""Adversarial review: agents that argue about a design, and a record of it.

One agent proposing and verifying its own design has a structural problem that
no amount of care fixes: the assumptions it made while designing are the same
assumptions it brings to checking. A margin it chose looks reasonable to it by
construction. The failure mode this produces is not sloppiness, it is a design
that is internally consistent and wrong at a premise nobody restated.

Engineering handles this with review by people who did not do the work, and the
useful part is not the seniority — it is the *independence of the premises*.
That is reproducible here. Each reviewer below reads the same graph with a
different question, and the questions are chosen to be the ones a designer
optimising for their own objective is least likely to ask themselves.

Two rules make this a review rather than theatre:

**A reviewer must cite a node.** An objection that does not point at something
in the graph is an opinion, and is dropped. This is the same rule that makes the
verifiers trustworthy, applied to critique.

**Disagreement is recorded, not resolved by vote.** Two reviewers reaching
opposite conclusions from the same evidence is a finding about the evidence.
Averaging them destroys exactly the signal that says a human should look.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..fel.model import ASSURANCE_RANK, CONSERVATIVE
from .fidelity import assess
from .memory import Memory
from .model import Graph
from .queries import CRITICAL_CATEGORIES, trace
from .store import stale

SEVERITY_RANK = {"blocking": 3, "serious": 2, "minor": 1}


@dataclass
class Finding:
    """One objection, tied to something in the graph."""

    reviewer: str
    severity: str
    node: str
    node_name: str
    claim: str
    remedy: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"reviewer": self.reviewer, "severity": self.severity,
                "node": self.node, "node_name": self.node_name,
                "claim": self.claim, "remedy": self.remedy}


# --------------------------------------------------------------------- #
# reviewers
# --------------------------------------------------------------------- #


def evidence_reviewer(graph: Graph, **_: Any) -> list[Finding]:
    """Asks whether the claims are actually supported."""

    findings: list[Finding] = []
    for requirement in graph.nodes(kind="requirement"):
        result = trace(graph, requirement.id)
        critical = str(requirement.attributes.get("category", "")) in \
            CRITICAL_CATEGORIES
        if result["supporting_nodes"] == 0:
            findings.append(Finding(
                "evidence", "blocking" if critical else "serious",
                requirement.id, requirement.name,
                "nothing supports this requirement at all",
                "run an analysis that addresses it, or drop the requirement"))
        elif result["invalidated"]:
            findings.append(Finding(
                "evidence", "serious", requirement.id, requirement.name,
                f"{len(result['invalidated'])} supporting result(s) are "
                "invalidated by a change to their inputs",
                "re-run the invalidated analyses before reading their verdict"))
        elif critical and result["weakest_link"]["assurance"] not in CONSERVATIVE:
            findings.append(Finding(
                "evidence", "blocking", requirement.id, requirement.name,
                f"critical requirement resting on "
                f"{result['weakest_link']['assurance']!r} support",
                "obtain a bounded or certified figure for "
                f"{result['weakest_link']['name']!r}"))
    return findings


def fidelity_reviewer(graph: Graph, **_: Any) -> list[Finding]:
    """Asks whether the models used could actually settle the questions."""

    findings: list[Finding] = []
    report = assess(graph)
    for row in report["inadequate"]:
        findings.append(Finding(
            "fidelity", "blocking" if row["critical"] else "serious",
            row["requirement"], row["name"],
            f"margin {row['margin'] * 100:.0f}% sits inside the "
            f"{row['uncertainty_band'] * 100:.0f}% band of the model that "
            "produced it, so the verdict is not decided",
            f"re-run at {row['needed_tier']}"))
    for row in report["over_modelled"][:3]:
        findings.append(Finding(
            "fidelity", "minor", row["requirement"], row["name"],
            "settled at more fidelity than the margin needs",
            f"{row['cheapest_adequate_tier']} would settle this for less"))
    return findings


def staleness_reviewer(graph: Graph, **_: Any) -> list[Finding]:
    """Asks whether the design being reviewed is the one that was checked."""

    findings: list[Finding] = []
    seen: set[str] = set()
    for row in stale(graph):
        if row["node"] in seen:
            continue
        seen.add(row["node"])
        findings.append(Finding(
            "staleness", "serious", row["node"], row["name"],
            row["detail"],
            "re-run it, or state why the change does not affect it"))
    return findings


def memory_reviewer(graph: Graph, *, memory: Memory | None = None,
                    project: str = "", **_: Any) -> list[Finding]:
    """Asks whether this has been tried before, and how it went."""

    if memory is None:
        return []
    findings: list[Finding] = []
    recalled = memory.recall(graph, project=project)
    for row in recalled["warnings"]:
        findings.append(Finding(
            "memory", "serious", row["node"], row["name"],
            row["warning"],
            "review why this project expects a different outcome"))
    for row in recalled["contradictions"]:
        findings.append(Finding(
            "memory", "minor", row.get("key", ""), row.get("name", ""),
            row["detail"], "resolve which earlier result was right"))
    return findings


def coverage_reviewer(graph: Graph, **_: Any) -> list[Finding]:
    """Asks what the design does not say — the question a designer never asks.

    Orphaned nodes and unconstrained parts are where a design is silent, and
    silence reads as absence of risk to everyone including the author.
    """

    findings: list[Finding] = []
    for finding in graph.check():
        if finding["code"] != "orphan":
            continue
        node = graph.node(finding["node"])
        if node.kind not in ("part", "requirement", "component"):
            continue
        findings.append(Finding(
            "coverage", "minor" if node.kind != "requirement" else "serious",
            node.id, node.name,
            f"{node.kind} is connected to nothing: no analysis reads it and no "
            "requirement constrains it",
            "connect it to what it bears on, or remove it"))
    for part in graph.nodes(kind="part"):
        if part.origin != "project":
            continue
        if not graph.in_edges(part.id, kind="consumes"):
            findings.append(Finding(
                "coverage", "minor", part.id, part.name,
                "no analysis reads this part; nothing would notice if it were "
                "wrong",
                "check whether it belongs in the design at all"))
    return findings


REVIEWERS: dict[str, Callable[..., list[Finding]]] = {
    "evidence": evidence_reviewer,
    "fidelity": fidelity_reviewer,
    "staleness": staleness_reviewer,
    "memory": memory_reviewer,
    "coverage": coverage_reviewer,
}


# --------------------------------------------------------------------- #
# the panel
# --------------------------------------------------------------------- #


def review(graph: Graph, *, memory: Memory | None = None, project: str = "",
           reviewers: list[str] | None = None,
           limit: int = 40) -> dict[str, Any]:
    """Run the panel and report what it found, including where it disagreed.

    The verdict is the *worst* finding, not the average of them. A panel where
    four reviewers are content and one has found a blocking defect has found a
    blocking defect.
    """

    chosen = reviewers or list(REVIEWERS)
    findings: list[Finding] = []
    ran: list[str] = []
    for name in chosen:
        reviewer = REVIEWERS.get(name)
        if reviewer is None:
            continue
        ran.append(name)
        findings.extend(reviewer(graph, memory=memory, project=project))

    findings.sort(key=lambda f: -SEVERITY_RANK.get(f.severity, 0))

    # Where two reviewers land on the same node from different premises, that
    # is corroboration and should outrank a lone objection.
    by_node: dict[str, list[Finding]] = {}
    for finding in findings:
        by_node.setdefault(finding.node, []).append(finding)
    corroborated = [
        {"node": node, "name": group[0].node_name,
         "reviewers": sorted({f.reviewer for f in group}),
         "claims": [f.claim for f in group]}
        for node, group in by_node.items()
        if len({f.reviewer for f in group}) > 1]

    blocking = [f for f in findings if f.severity == "blocking"]
    serious = [f for f in findings if f.severity == "serious"]

    if blocking:
        detail = (f"{len(blocking)} blocking objection(s); the first is "
                  f"{blocking[0].reviewer}: {blocking[0].claim}")
    elif serious:
        detail = (f"no blocking objections, {len(serious)} serious one(s); the "
                  f"first is {serious[0].reviewer}: {serious[0].claim}")
    else:
        detail = (f"{len(ran)} reviewer(s) found nothing blocking or serious")

    return {
        "schema": "franklin.graph.review.v1",
        "ok": not blocking,
        "reviewers": ran,
        "findings": [f.as_dict() for f in findings[:limit]],
        "finding_count": len(findings),
        "blocking": [f.as_dict() for f in blocking[:limit]],
        "blocking_count": len(blocking),
        "serious_count": len(serious),
        "corroborated": corroborated[:10],
        "detail": detail,
        "scope": ("independent premises, not independent judgement: every "
                  "reviewer reads the same graph, so a fact absent from the "
                  "graph is invisible to all of them at once"),
    }
