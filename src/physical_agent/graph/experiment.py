"""Which experiment to run next, and what it would be worth.

Franklin can ingest a measurement, compare it to a prediction, and fit a model
to it. What it could not do was decide *what to measure*, which is the decision
that actually costs money: a test campaign is a budget, and the difference
between a well-chosen first test and a poorly-chosen one is usually larger than
the difference between a good model and a bad one.

The criterion is expected reduction in doubt about a decision, not reduction in
uncertainty as such. Measuring the most uncertain parameter in the project is
the obvious move and often the wrong one — if nothing rests on it, resolving it
changes no verdict and the money is gone. What matters is the product of three
things the graph now holds together:

*How badly it is known.* A parameter already bounded has little left to give.

*How much rests on it.* The requirements downstream, weighted by criticality.

*Whether resolving it would actually change an answer.* A requirement passing by
a mile stays passing however the parameter lands. One whose margin is inside the
uncertainty band is a verdict waiting to be decided, and that is where a
measurement earns its cost.

The third factor is what makes this a design-of-experiments criterion rather
than a sorted list of error bars, and it is the one that needed the unification:
margins live with evidence, uncertainty with whatever produced the number.
"""

from __future__ import annotations

from typing import Any

from .fidelity import TIERS, _tier_for, assess
from .model import Graph
from .queries import CRITICAL_CATEGORIES, _influence

#: What it costs to resolve a node, relative to a bench measurement, by the
#: kind of thing it is. Screening figures — a caller with real quotes should
#: pass them in.
DEFAULT_COST = {
    "part": 1.0,          # measure a bought article
    "material": 3.0,      # coupon testing
    "analysis": 0.3,      # re-run at higher fidelity: cheap by comparison
    "component": 1.0,
    "assembly": 8.0,      # build and instrument the whole thing
    "test_result": 0.0,   # already measured
}


def _decision_weight(graph: Graph, node_id: str,
                     fidelity: dict[str, Any]) -> tuple[float, list[str]]:
    """How many downstream verdicts are actually in doubt.

    A requirement whose margin exceeds its uncertainty band is decided; nothing
    a measurement reveals will move it. Only the undecided ones count, which is
    what stops this ranking from being "sort by error bar".
    """

    undecided = {row["requirement"] for row in fidelity["inadequate"]}
    unsupported = {row["requirement"] for row in fidelity["unsupported"]}
    at_stake: list[str] = []
    weight = 0.0
    for node, _ in graph.walk(node_id, direction="out", max_depth=6,
                              kinds=("addresses", "supports", "constrains",
                                     "derived_from", "refines", "contains",
                                     "consumes", "realises", "measures")):
        if node.kind != "requirement":
            continue
        critical = str(node.attributes.get("category", "")) in CRITICAL_CATEGORIES
        if node.id in undecided:
            weight += 4.0 if critical else 2.0
            at_stake.append(node.name)
        elif node.id in unsupported:
            weight += 2.0 if critical else 1.0
            at_stake.append(node.name)
        else:
            # Decided requirements still count for something: a measurement can
            # overturn a prediction nobody has checked against reality.
            weight += 0.25
    return weight, at_stake


def propose(graph: Graph, *, limit: int = 8,
            costs: dict[str, float] | None = None) -> dict[str, Any]:
    """Rank candidate experiments by expected information per unit cost.

    Returns what to measure, why, what it would settle, and — for the ones worth
    naming — what a null result would mean, because an experiment whose outcomes
    all lead to the same action is not worth running whatever it scores.
    """

    fidelity = assess(graph)
    schedule = {**DEFAULT_COST, **(costs or {})}
    rows: list[dict[str, Any]] = []

    for node in graph.nodes():
        if node.kind in ("requirement", "evidence", "test_result"):
            continue
        reach, critical = _influence(graph, node.id)
        if not reach:
            continue
        uncertainty = node.uncertainty
        if uncertainty <= 0.0:
            continue

        weight, at_stake = _decision_weight(graph, node.id, fidelity)
        if weight <= 0.0:
            continue

        cost = schedule.get(node.kind, 1.0)
        tier = _tier_for(node)
        # Resolving cannot do better than removing the uncertainty entirely, and
        # measurement itself carries the bottom rung's residual band.
        recoverable = max(uncertainty - TIERS[-1].typical_uncertainty, 0.0)
        value = recoverable * weight
        rows.append({
            "id": node.id, "kind": node.kind, "name": node.name,
            "origin": node.origin, "level": node.level,
            "assurance": node.worst_assurance,
            "uncertainty": round(uncertainty, 4),
            "recoverable": round(recoverable, 4),
            "decisions_at_stake": sorted(set(at_stake)),
            "requirements_reached": reach,
            "critical_reached": critical,
            "cost": cost,
            "value": round(value, 4),
            "value_per_cost": round(value / max(cost, 1e-6), 4),
            "current_tier": tier.name,
            "proposal": _proposal(node, tier),
        })

    # One candidate per real thing, newest run wins.
    newest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        signature = (row["origin"], row["kind"], row["name"])
        version = graph.node(row["id"]).version
        held = newest.get(signature)
        if held is None or version > held["_version"]:
            newest[signature] = {**row, "_version": version}
    rows = [{k: v for k, v in row.items() if k != "_version"}
            for row in newest.values()]

    # An experiment that settles nothing currently undecided ranks below every
    # one that settles something, however uncertain it is. Ordering purely on
    # value per cost led with a candidate whose own report said "0 undecided
    # requirement(s) turn on it", which is a recommendation to spend money for
    # no decision.
    rows.sort(key=lambda row: (not row["decisions_at_stake"],
                               -row["value_per_cost"]))
    top = rows[:limit]

    if not top:
        detail = ("no experiment would change a verdict: every requirement is "
                  "either already decided by a wide margin or has nothing "
                  "under it to measure")
    else:
        head = top[0]
        settles = head["decisions_at_stake"]
        detail = (
            f"measure {head['kind']} {head['name']!r} first: "
            f"{head['assurance']} at {head['uncertainty'] * 100:.0f}% width, "
            f"and {len(settles)} undecided requirement(s) turn on it"
            + (f" ({', '.join(settles[:3])})" if settles else "")
            + f". Value per unit cost {head['value_per_cost']:.2f}."
            if settles else
            f"nothing currently undecided turns on any candidate; the best "
            f"available is {head['kind']} {head['name']!r} at "
            f"{head['uncertainty'] * 100:.0f}% width, which would confirm "
            "rather than decide")

    return {
        "schema": "franklin.graph.experiment.v1",
        "ok": bool(top),
        "candidates": len(rows),
        "proposals": top,
        "undecided_requirements": [row["name"] for row in fidelity["inadequate"]],
        "detail": detail,
        "criterion": ("expected reduction in doubt about an undecided verdict, "
                      "per unit cost — not reduction in uncertainty as such"),
        "scope": ("costs are screening ratios unless supplied; the value term "
                  "assumes a measurement resolves a parameter to the bottom "
                  "rung's residual band, which a poorly instrumented rig will "
                  "not"),
    }


def _proposal(node: Any, tier: Any) -> str:
    """What the experiment would concretely be."""

    if node.kind == "analysis":
        nxt = TIERS[min(len(TIERS) - 1,
                        [t.name for t in TIERS].index(tier.name) + 1)]
        return (f"re-run at {nxt.name} rather than instrumenting anything — "
                f"about {nxt.relative_cost / max(tier.relative_cost, 1e-9):.0f}x "
                "the compute and no hardware")
    if node.kind == "material":
        return (f"coupon test {node.name}: the published figure is "
                f"{node.worst_assurance}, and a measured modulus or strength "
                "moves everything resting on it at once")
    if node.kind in ("part", "component"):
        names = ", ".join(sorted(node.values)[:3]) or "its governing parameter"
        return (f"bench {node.name} for {names}; one article on a rig, "
                "compared against the predicted value")
    return f"resolve {node.name} by direct measurement"
