"""The evidence graph: what supports what, and what stops being true when.

A requirement is satisfied by evidence; evidence rests on assumptions; solvers
consume design values. All three change. The specification asks for an evidence
graph rather than a list because the interesting question is not "is this
requirement met" but "if I revise this assumption, which conclusions do I lose"
— and that is reachability in a graph, not a lookup.

Three properties the graph is built to make unavoidable:

*Staleness is computed, not remembered.* Evidence records the assumption
revisions in force when it was produced. Comparing those to current revisions is
how staleness is discovered; nothing has to remember to invalidate anything.

*Coverage counts the unsupported.* A report that lists satisfied requirements
and stops is the failure mode this exists to prevent. Every requirement appears,
and the ones with no evidence are the headline rather than a footnote.

*A bundle is reproducible or it says why not.* Solver runs record tool versions
and input digests, so a bundle can be checked against the environment rather
than trusted.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .model import (
    ASSURANCE_RANK, CONSERVATIVE, Design, EvidenceRef, FelError, Requirement,
)
from .solvers import SolveResult
from .units import Quantity, UnitError

_COMPARISONS = ("<=", ">=", "<", ">")


def _parse_claim(statement: str) -> tuple[str, str, float] | None:
    """Split ``"winding_temperature <= 398 K"`` into subject, operator, SI bound."""

    for operator in _COMPARISONS:
        if operator in statement:
            left, _, right = statement.partition(operator)
            try:
                bound = Quantity.parse(right.strip()).si_value
            except UnitError:
                return None
            return (left.strip(), operator, bound)
    return None


def _meets(node: EvidenceNode, requirement: Requirement) -> tuple[bool, str]:
    """Does this evidence's value actually satisfy the requirement?

    Assurance says how well a number is established; this says whether the
    number passes. Checking only the first is how a report comes back
    "satisfied" while carrying a value that violates the limit — the evidence
    was impeccably supported and said the opposite of what was needed.

    An interval is judged at its conservative end: the upper bound against a
    ``<=``, the lower against a ``>=``. Judging the centre would let a bound
    that half-fails read as a pass.
    """

    # A producer's explicit verdict outranks anything derived here: it saw the
    # geometry, ran the check, and decided. Consulted first so a boolean
    # requirement — interference, access, "every actuator driven" — cannot pass
    # merely because it has no number to compare.
    if node.holds is False:
        return (False, (
            f"{node.source} evaluated this requirement and reports it does not "
            f"hold{': ' + node.detail if node.detail else ''}"
        ))

    claim = _parse_claim(requirement.statement)
    if claim is None:
        # Not a numeric comparison. Either a verdict was supplied — handled
        # above — or there is nothing here to contradict.
        return (True, "")
    _, operator, limit = claim
    if node.value is None and node.interval is None:
        # A declaration with no number attached asserts the claim rather than
        # demonstrating it. That is what `assumed` evidence is, and the
        # assurance check already governs whether it may count.
        return (True, "")

    if node.interval is not None:
        low, high = node.interval
        actual = high if operator in {"<=", "<"} else low
        where = "upper bound" if operator in {"<=", "<"} else "lower bound"
    else:
        actual = float(node.value)  # type: ignore[arg-type]
        where = "value"

    passes = {
        "<=": actual <= limit, "<": actual < limit,
        ">=": actual >= limit, ">": actual > limit,
    }[operator]
    if passes:
        return (True, "")
    return (False, (
        f"the evidence's {where} is {actual:.6g}, which does not satisfy "
        f"{requirement.statement!r} — the claim is well supported and false"
    ))


@dataclass
class EvidenceNode:
    """One piece of support, and everything it depends on."""

    identifier: str
    kind: str  # "solver" | "test" | "citation" | "declaration"
    assurance: str
    source: str
    supports: list[str] = field(default_factory=list)      # requirement names
    under: dict[str, int] = field(default_factory=dict)    # assumption revisions
    consumes: list[str] = field(default_factory=list)      # value names
    detail: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    recorded_at: str = ""
    #: What the evidence actually computed, so coverage can check the claim
    #: rather than only its pedigree. ``interval`` is the worst-case enclosure
    #: when the producing solver gave one.
    value: float | None = None
    interval: tuple[float, float] | None = None
    #: The producer's own verdict, when it has one. Needed because not every
    #: requirement is a numeric comparison: a checker that reports "these two
    #: parts interfere" has decided the question, and coverage has no number to
    #: re-derive that from. Without this a boolean failure read as a pass.
    holds: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.identifier, "kind": self.kind, "assurance": self.assurance,
            "source": self.source, "supports": self.supports, "under": self.under,
            "consumes": self.consumes, "detail": self.detail,
            "provenance": self.provenance, "recorded_at": self.recorded_at,
            "value": self.value, "holds": self.holds,
            "interval": list(self.interval) if self.interval else None,
        }


def _verdict(violated: list[dict[str, Any]], unsupported: list[dict[str, Any]],
             uncovered: list[dict[str, Any]]) -> str:
    if not (violated or unsupported or uncovered):
        return "every requirement has support that meets what it demanded"
    parts = []
    if violated:
        # Named first and named individually: a violated requirement is a
        # design failure, and burying it in a count next to two kinds of gap is
        # how it gets read as a gap.
        parts.append(
            f"{len(violated)} requirement(s) are contradicted by their own "
            "evidence (" + ", ".join(r["requirement"] for r in violated) + ")"
        )
    if unsupported:
        parts.append(f"{len(unsupported)} have only evidence that does not "
                     "count")
    if uncovered:
        parts.append(f"{len(uncovered)} have no evidence at all")
    return "; ".join(parts)


class EvidenceGraph:
    """Requirements, evidence and assumptions as one queryable structure."""

    def __init__(self, design: Design) -> None:
        self.design = design
        self.nodes: dict[str, EvidenceNode] = {}

    # -- building ------------------------------------------------------- #

    def add(self, node: EvidenceNode) -> EvidenceNode:
        known = {r.name for r in self.design.requirements}
        unknown = [name for name in node.supports if name not in known]
        if unknown:
            raise FelError(
                f"evidence {node.identifier!r} claims to support {unknown}, "
                "which the design does not require; evidence for a requirement "
                "nobody stated cannot be checked against anything"
            )
        for name in node.under:
            if self.design.assumption(name) is None:
                raise FelError(
                    f"evidence {node.identifier!r} cites assumption {name!r}, "
                    "which is not declared"
                )
        node.recorded_at = node.recorded_at or datetime.now(
            timezone.utc).isoformat(timespec="seconds")
        self.nodes[node.identifier] = node
        return node

    def add_solver_result(self, result: SolveResult, *, supports: list[str],
                          under: list[str] | None = None,
                          consumes: list[str] | None = None) -> EvidenceNode:
        citations: dict[str, int] = {}
        for name in under or []:
            assumption = self.design.assumption(name)
            if assumption is None:
                raise FelError(f"undeclared assumption {name!r}")
            citations[name] = assumption.revision
        identifier = f"{result.adapter}:{result.quantity}:" \
                     f"{result.provenance.get('request_sha256', '')[:12]}"
        return self.add(EvidenceNode(
            identifier=identifier, kind="solver", assurance=result.assurance,
            source=result.adapter, supports=supports, under=citations,
            consumes=consumes or [],
            detail=result.reason or "; ".join(
                c["message"] for c in result.validation if
                c.get("severity") != "info"),
            provenance=result.provenance,
            value=result.value, interval=result.interval,
        ))

    def add_evidence_ref(self, reference: EvidenceRef, *,
                         supports: list[str]) -> EvidenceNode:
        identifier = f"{reference.source or 'declared'}:" \
                     f"{'+'.join(sorted(supports))}"
        return self.add(EvidenceNode(
            identifier=identifier, kind="declaration",
            assurance=reference.assurance, source=reference.source,
            supports=supports, under=dict(reference.under),
            detail=reference.detail,
        ))

    def add_composition(self, assembly: Any, *,
                        under: list[str] | None = None) -> dict[str, Any]:
        """Turn a contract composition into evidence against requirements.

        This is the join between the two halves of the idea. Contracts discharge
        each other's assumptions and export guarantees; requirements state what
        the design must do. Until these met, composing an assembly produced a
        satisfying report and changed nothing about whether any requirement was
        met.

        The matching is by reference, not by name similarity: a guarantee counts
        for a requirement when the requirement's expression actually reads the
        guaranteed quantity. That is what makes it a link rather than a guess.
        """

        from .checking import bind_requirement

        result = assembly.compose()
        if not result["ok"]:
            return {
                "ok": False,
                "reason": result.get("reason") or result["verdict"],
                "note": ("a composition that does not hold cannot support "
                         "anything; its obligations have to be discharged first"),
                "composition": result,
            }

        citations: dict[str, int] = {}
        for name in under or []:
            assumption = self.design.assumption(name)
            if assumption is None:
                raise FelError(f"undeclared assumption {name!r}")
            citations[name] = assumption.revision

        # What each requirement reads, so a guarantee can be matched to it.
        reads: dict[str, set[str]] = {}
        for requirement in self.design.requirements:
            binding = bind_requirement(self.design, requirement)
            reads[requirement.name] = set(binding.get("depends_on", []))

        added, unmatched = [], []
        for exported, payload in sorted(result["exports"].items()):
            bound = payload["bound"]
            quantity = bound["quantity"]
            bare = quantity.split(".")[-1]

            supports = [
                name for name, names in reads.items()
                if exported in names or quantity in names
                or bare in {n.split(".")[-1] for n in names}
            ]
            if not supports:
                unmatched.append(exported)
                continue

            low, high = bound.get("lower"), bound.get("upper")
            node = self.add(EvidenceNode(
                identifier=f"contract:{assembly.name}:{exported}",
                kind="contract",
                assurance=payload["assurance"],
                source=f"{assembly.name} composition",
                supports=supports,
                under=citations,
                detail=(f"guaranteed by {payload['support']}; composed "
                        f"assurance is capped at "
                        f"{result['composed_assurance']!r}, the weakest support "
                        "in the chain"),
                value=(low + high) / 2.0 if low is not None
                and high is not None else (high if high is not None else low),
                interval=(low, high) if low is not None and high is not None
                else None,
            ))
            added.append(node.identifier)

        return {
            "ok": True,
            "assembly": assembly.name,
            "composed_assurance": result["composed_assurance"],
            "discharged": result["discharged"],
            "evidence_added": added,
            "unmatched_guarantees": unmatched,
            "note": (
                f"{len(added)} guarantee(s) matched a requirement that reads "
                f"them; {len(unmatched)} were exported but no requirement "
                "refers to them, which is not an error — it means the assembly "
                "guarantees more than this design asked for"
            ),
            "composition": result,
        }

    def ingest_design(self) -> EvidenceGraph:
        """Pull the evidence already attached to requirements into the graph."""

        for requirement in self.design.requirements:
            if requirement.evidence is not None:
                self.add_evidence_ref(requirement.evidence,
                                      supports=[requirement.name])
        return self

    # -- queries -------------------------------------------------------- #

    def stale(self) -> list[dict[str, Any]]:
        """Evidence produced under an assumption that has since moved."""

        rows: list[dict[str, Any]] = []
        for node in self.nodes.values():
            for name, cited in node.under.items():
                assumption = self.design.assumption(name)
                if assumption is None:
                    rows.append({"evidence": node.identifier,
                                 "assumption": name, "cited": cited,
                                 "current": None,
                                 "reason": "the assumption was deleted"})
                elif assumption.revision != cited:
                    rows.append({
                        "evidence": node.identifier, "assumption": name,
                        "cited": cited, "current": assumption.revision,
                        "supports": node.supports,
                        "reason": (f"{name} moved from r{cited} to "
                                   f"r{assumption.revision} after this evidence "
                                   "was produced"),
                    })
        return rows

    def supporting(self, requirement: str) -> list[EvidenceNode]:
        return [n for n in self.nodes.values() if requirement in n.supports]

    def dependents_of_assumption(self, name: str) -> dict[str, Any]:
        """What falls over if this assumption changes."""

        nodes = [n for n in self.nodes.values() if name in n.under]
        requirements = sorted({r for n in nodes for r in n.supports})
        conservative_loss = [
            r for r in requirements
            if any(n.assurance in CONSERVATIVE for n in nodes if r in n.supports)
        ]
        return {
            "assumption": name,
            "evidence": [n.identifier for n in nodes],
            "requirements": requirements,
            "loses_conservative_support": conservative_loss,
            "note": (
                "changing this assumption does not make these requirements "
                "false; it makes them unsupported, which is a different and "
                "recoverable state"
            ),
        }

    def coverage(self) -> dict[str, Any]:
        """Every requirement, whether it is met, and why not when it is not."""

        stale_by_evidence: dict[str, list[dict[str, Any]]] = {}
        for row in self.stale():
            stale_by_evidence.setdefault(row["evidence"], []).append(row)

        rows: list[dict[str, Any]] = []
        for requirement in self.design.requirements:
            supporting = self.supporting(requirement.name)
            demanded = ASSURANCE_RANK.get(requirement.demands, 0)

            usable, rejected, failing = [], [], []
            for node in supporting:
                met, why = _meets(node, requirement)
                if not met:
                    # Kept separate from `rejected`: this evidence counts, and
                    # what it says is that the requirement is not met. That is
                    # a failure, not a gap, and the two need different actions.
                    failing.append({"evidence": node.identifier,
                                    "why": "not_met", "detail": why})
                    continue
                if node.identifier in stale_by_evidence:
                    rejected.append({
                        "evidence": node.identifier, "why": "stale",
                        "detail": stale_by_evidence[node.identifier][0]["reason"],
                    })
                    continue
                if ASSURANCE_RANK.get(node.assurance, 0) < demanded:
                    rejected.append({
                        "evidence": node.identifier, "why": "too_weak",
                        "detail": (f"{node.assurance!r} is weaker than the "
                                   f"{requirement.demands!r} this requirement "
                                   "demands"),
                    })
                    continue
                if (requirement.category == "safety"
                        and node.assurance not in CONSERVATIVE):
                    rejected.append({
                        "evidence": node.identifier, "why": "not_conservative",
                        "detail": (f"a safety requirement cannot rest on "
                                   f"{node.assurance!r} support"),
                    })
                    continue
                usable.append(node)

            best = max(
                (n.assurance for n in usable),
                key=lambda a: ASSURANCE_RANK.get(a, 0), default="unresolved",
            )
            if failing:
                # A violation outranks everything else: other evidence may
                # support the requirement, but something computed says it does
                # not hold, and that has to be resolved rather than outvoted.
                status = "violated"
                reason = "; ".join(r["detail"] for r in failing)
            elif usable:
                status, reason = "satisfied", ""
            elif supporting:
                status = "unsupported"
                reason = (f"{len(supporting)} piece(s) of evidence exist and "
                          "none of them count: "
                          + "; ".join(r["detail"] for r in rejected))
            else:
                status = "uncovered"
                reason = ("no evidence at all — this requirement has never been "
                          "checked by anything")

            rows.append({
                "requirement": requirement.name,
                "category": requirement.category,
                "statement": requirement.statement,
                "demands": requirement.demands,
                "status": status, "achieved": best, "reason": reason,
                "usable": [n.identifier for n in usable],
                "rejected": rejected, "failing": failing,
            })

        satisfied = [r for r in rows if r["status"] == "satisfied"]
        uncovered = [r for r in rows if r["status"] == "uncovered"]
        unsupported = [r for r in rows if r["status"] == "unsupported"]
        violated = [r for r in rows if r["status"] == "violated"]
        safety = [r for r in rows if r["category"] == "safety"]
        return {
            "schema": "fel.coverage.v1",
            "design": self.design.name,
            "design_sha256": self.design.content_sha256(),
            "total": len(rows),
            "satisfied": len(satisfied),
            "violated": len(violated),
            "unsupported": len(unsupported),
            "uncovered": len(uncovered),
            "safety_total": len(safety),
            "safety_satisfied": sum(1 for r in safety
                                    if r["status"] == "satisfied"),
            "safety_violated": [r["requirement"] for r in safety
                                if r["status"] == "violated"],
            "rows": rows,
            "stale": self.stale(),
            "ok": not (violated or unsupported or uncovered),
            "verdict": _verdict(violated, unsupported, uncovered),
        }

    # -- bundles -------------------------------------------------------- #

    def bundle(self) -> dict[str, Any]:
        """A reproducible record: the design, the evidence, and the environment.

        The environment block is what makes the bundle checkable later. A bundle
        that merely asserts "this was verified" is a claim; one that records the
        tool versions the claim rests on can be contradicted, which is the only
        kind of claim worth storing.
        """

        payload = {
            "schema": "fel.bundle.v1",
            "design": self.design.model_dump(mode="json"),
            "design_sha256": self.design.content_sha256(),
            "evidence": [node.as_dict() for node in
                         sorted(self.nodes.values(), key=lambda n: n.identifier)],
            "coverage": self.coverage(),
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "recorded_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"),
            },
        }
        payload["bundle_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"),
                       default=str).encode()
        ).hexdigest()
        return payload

    @staticmethod
    def verify_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
        """Check a bundle against the design it claims to describe."""

        stored = bundle.get("bundle_sha256", "")
        recomputed_source = {k: v for k, v in bundle.items()
                             if k != "bundle_sha256"}
        recomputed = hashlib.sha256(
            json.dumps(recomputed_source, sort_keys=True,
                       separators=(",", ":"), default=str).encode()
        ).hexdigest()

        design = Design.model_validate(bundle["design"])
        design_matches = design.content_sha256() == bundle.get("design_sha256")

        problems = []
        if stored != recomputed:
            problems.append("the bundle hash does not match its contents")
        if not design_matches:
            problems.append(
                "the recorded design hash does not match the recorded design"
            )
        environment = bundle.get("environment", {})
        drift = []
        if environment.get("python") != sys.version.split()[0]:
            drift.append(f"python {environment.get('python')} -> "
                         f"{sys.version.split()[0]}")
        if environment.get("platform") != platform.platform():
            drift.append("platform differs")

        return {
            "ok": not problems,
            "intact": not problems,
            "problems": problems,
            "environment_drift": drift,
            "note": (
                "environment drift does not invalidate the bundle; it means a "
                "re-run may not reproduce it exactly, which is a fact about the "
                "re-run rather than about the evidence"
            ),
        }
