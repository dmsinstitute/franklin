"""Choosing the cheapest model that can still settle the question.

"Simulate at the cheapest adequate level" is the whole promise of hierarchical
simulation, and the word carrying the weight is *adequate*. Adequacy is not a
property of a model. A one-percent model is inadequate for a requirement passing
by half a percent and wildly excessive for one passing by a factor of three, and
nothing about the model itself distinguishes those cases.

So the criterion here is about the pair, and it is sharp:

    a model is adequate for a requirement exactly when refining it
    cannot change the verdict

Which is checkable. Take the margin — how far the predicted value sits from the
threshold, relative to the threshold — and compare it to the model's uncertainty
band. If the band is narrower than the margin, a better model moves the number
but not the answer, and the extra fidelity buys nothing. If the band straddles
the threshold, the verdict is currently a coin flip dressed as a result, and the
model must be refined until it is not.

That is why this could not be written before the unification. The margin lives
in the project layer's evidence; the uncertainty lives on whichever layer
produced the number; the requirement's criticality lives with the requirement.
Three schemas, no shared identity, so the comparison had nowhere to happen.

The escalation ladder is deliberately about *classes* of model rather than named
tools, because the rungs are what generalise: a lumped thermal network and a
lumped circuit model have the same standing relative to their field solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..fel.model import ASSURANCE_RANK
from .model import Graph
from .queries import CRITICAL_CATEGORIES


@dataclass(frozen=True)
class Tier:
    """One rung of model fidelity: what it typically costs, and what it buys."""

    name: str
    #: Relative uncertainty a model of this class typically carries. Screening
    #: figures, and stated as such: a well-calibrated lumped model can beat a
    #: badly-meshed FEA, and when a real uncertainty is recorded on the node it
    #: is used in preference to this.
    typical_uncertainty: float
    #: Order-of-magnitude cost relative to a closed-form evaluation.
    relative_cost: float
    note: str = ""


#: Coarse to fine. The gaps are wide because the real ones are: each rung is
#: roughly an order of magnitude more expensive than the last and buys roughly
#: a halving of uncertainty, which is why picking the right rung matters more
#: than optimising within one.
TIERS: tuple[Tier, ...] = (
    Tier("closed_form", 0.30, 1.0,
         "an algebraic relation with stated validity conditions"),
    Tier("lumped", 0.15, 10.0,
         "a network of ideal elements: circuits, thermal resistances, "
         "compliances"),
    Tier("coupled_lumped", 0.10, 100.0,
         "several lumped domains solved to a joint fixed point, so feedback "
         "between them is captured"),
    Tier("discretised", 0.05, 1_000.0,
         "FEA, CFD, multibody: the field resolved over geometry"),
    Tier("measured", 0.02, 10_000.0,
         "an instrumented article; the only rung that is not a model"),
)

TIER_RANK: dict[str, int] = {tier.name: index
                             for index, tier in enumerate(TIERS)}

#: Which tier an assurance rung implies, when a node does not say outright.
_ASSURANCE_TO_TIER = {
    "unresolved": "closed_form", "assumed": "closed_form",
    "simulated": "lumped", "calibrated": "coupled_lumped",
    "bounded": "discretised", "certified": "discretised",
    "proved": "discretised", "tested": "measured",
}

#: A critical requirement must clear its threshold by more than its uncertainty
#: band by this factor, not merely by any amount. A margin exactly equal to the
#: band is a fifty-fifty verdict.
CRITICAL_SAFETY_FACTOR = 2.0


def _tier_for(node: Any) -> Tier:
    named = str(node.attributes.get("fidelity_tier", "") or "")
    if named in TIER_RANK:
        return TIERS[TIER_RANK[named]]
    method = str(node.attributes.get("method", "") or "").lower()
    for tier in TIERS:
        if tier.name in method:
            return tier
    return TIERS[TIER_RANK[_ASSURANCE_TO_TIER.get(
        node.worst_assurance, "closed_form")]]


def _margin(measured: float, target: float, comparator: str) -> float | None:
    """Fractional distance from the threshold, signed so positive is passing."""

    scale = max(abs(target), 1e-12)
    if comparator in ("<=", "<", "max", "at_most"):
        return (target - measured) / scale
    if comparator in (">=", ">", "min", "at_least"):
        return (measured - target) / scale
    return abs(target - measured) / scale or None


def assess(graph: Graph, *, limit: int = 20) -> dict[str, Any]:
    """For every requirement: is its current model good enough to settle it?

    Returns the requirements whose verdict could flip under refinement, the
    tier each would need, and — as importantly — the ones already resolved at
    more fidelity than they need, because over-modelling is a cost nobody
    reports and everybody pays.
    """

    rows: list[dict[str, Any]] = []

    for requirement in graph.nodes(kind="requirement"):
        category = str(requirement.attributes.get("category", "") or "")
        critical = category in CRITICAL_CATEGORIES
        comparator = str(requirement.attributes.get("comparator", "") or "")

        support = [node for node in graph.neighbours(
            requirement.id, kind="supports", direction="in")]
        if not support:
            rows.append({
                "requirement": requirement.id, "name": requirement.name,
                "critical": critical, "status": "unsupported",
                "margin": None, "current_tier": None, "needed_tier": TIERS[0].name,
                "why": ("nothing supports this yet, so no model is adequate for "
                        "it — the cheapest rung is where to start"),
            })
            continue

        best = max(support,
                   key=lambda n: ASSURANCE_RANK.get(n.worst_assurance, 0))
        measured = best.values.get("measured")
        target = best.values.get("target")
        if measured is None or target is None:
            continue

        producers = graph.neighbours(best.id, kind="derived_from",
                                     direction="out") or [best]
        producer = producers[0]
        tier = _tier_for(producer)
        # A stated uncertainty always beats the tier's nominal figure.
        band = (producer.uncertainty if any(
            value.quantified for value in producer.values.values())
            else tier.typical_uncertainty)

        margin = _margin(measured.magnitude, target.magnitude, comparator)
        if margin is None:
            continue

        required_clearance = band * (CRITICAL_SAFETY_FACTOR if critical else 1.0)
        adequate = margin > required_clearance

        needed = tier
        if not adequate:
            for candidate in TIERS:
                clearance = candidate.typical_uncertainty * (
                    CRITICAL_SAFETY_FACTOR if critical else 1.0)
                if margin > clearance:
                    needed = candidate
                    break
            else:
                needed = TIERS[-1]

        # Over-modelled: a coarser rung would still settle it.
        cheapest = tier
        for candidate in TIERS:
            clearance = candidate.typical_uncertainty * (
                CRITICAL_SAFETY_FACTOR if critical else 1.0)
            if margin > clearance:
                cheapest = candidate
                break

        over = (adequate
                and TIER_RANK[cheapest.name] < TIER_RANK[tier.name])

        if adequate and not over:
            status, why = "adequate", (
                f"passes by {margin * 100:.0f}% against a {band * 100:.0f}% "
                f"band; refining past {tier.name} cannot change the verdict")
        elif adequate and over:
            status, why = "over_modelled", (
                f"passes by {margin * 100:.0f}%, which {cheapest.name} "
                f"({cheapest.typical_uncertainty * 100:.0f}% band) already "
                f"settles — {tier.name} costs "
                f"{tier.relative_cost / cheapest.relative_cost:.0f}x more for "
                "the same answer")
        else:
            status, why = "inadequate", (
                f"passes by only {margin * 100:.0f}% against a "
                f"{band * 100:.0f}% band"
                + (" and is critical, so it must clear twice its band"
                   if critical else "")
                + f"; the verdict could flip, so {needed.name} is required")

        rows.append({
            "requirement": requirement.id, "name": requirement.name,
            "critical": critical, "status": status,
            "margin": round(margin, 4),
            "uncertainty_band": round(band, 4),
            "current_tier": tier.name, "needed_tier": needed.name,
            "cheapest_adequate_tier": cheapest.name,
            "cost_change": round(needed.relative_cost / tier.relative_cost, 1),
            "why": why,
        })

    inadequate = [r for r in rows if r["status"] == "inadequate"]
    over = [r for r in rows if r["status"] == "over_modelled"]
    unsupported = [r for r in rows if r["status"] == "unsupported"]
    inadequate.sort(key=lambda r: (not r["critical"], r["margin"] or 0.0))

    if inadequate:
        head = inadequate[0]
        detail = (f"{len(inadequate)} requirement(s) rest on a model too coarse "
                  f"to settle them; the tightest is {head['name']!r} — "
                  f"{head['why']}")
    elif over:
        detail = (f"every requirement is settled, and {len(over)} are settled "
                  "at more fidelity than they need")
    else:
        detail = (f"every supported requirement is settled at an adequate and "
                  f"non-excessive fidelity")

    return {
        "schema": "franklin.graph.fidelity.v1",
        "ok": not inadequate,
        "assessed": len(rows),
        "inadequate": inadequate[:limit],
        "over_modelled": over[:limit],
        "unsupported": unsupported[:limit],
        "inadequate_count": len(inadequate),
        "over_modelled_count": len(over),
        "detail": detail,
        "criterion": ("a model is adequate for a requirement exactly when "
                      "refining it cannot change the verdict"),
        "scope": ("tier uncertainties are screening figures used only where a "
                  "node states no uncertainty of its own; a calibrated lumped "
                  "model that reports its band is judged on that band"),
    }
