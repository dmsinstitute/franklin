"""The questions one graph can answer that three representations cannot.

Both of these are joins across layers. Neither was expressible before, not
because the information was missing, but because it was in three schemas with
no shared identity — the uncertainty of a parameter in one, the requirement it
bears on in another, the geometry it describes in a third.
"""

from __future__ import annotations

from typing import Any

from ..fel.model import ASSURANCE_RANK
from .model import Graph, Node

#: Requirement categories where a weak link is a stop rather than a note. Kept
#: aligned with the FEL rule that a safety claim cannot rest on a typical.
CRITICAL_CATEGORIES = frozenset({"safety", "structural", "thermal"})


def trace(graph: Graph, requirement_id: str, *,
          max_depth: int = 8) -> dict[str, Any]:
    """Everything a requirement's satisfaction rests on, and its weakest link.

    Walks backwards from the requirement through the evidence that supports it,
    the analyses that evidence came from, and the parameters those analyses
    read. The verdict is the *minimum* assurance anywhere on that chain, because
    a requirement is exactly as well established as the shakiest thing under it
    — which is the fact that a per-layer view structurally cannot show you.
    """

    requirement = graph.node(requirement_id)
    chain: list[dict[str, Any]] = []
    # The requirement's own rung describes where the *requirement* came from,
    # not how well it is supported. Including it made every trace report the
    # requirement as its own weakest link, which is true and useless.
    weakest: Node | None = None
    invalidated: list[str] = []
    for node, depth in graph.walk(
            requirement_id, direction="in", max_depth=max_depth,
            kinds=("supports", "addresses", "derived_from", "consumes",
                   "measures", "refines", "constrains")):
        chain.append({
            "id": node.id, "kind": node.kind, "name": node.name,
            "origin": node.origin, "level": node.level, "depth": depth,
            "assurance": node.worst_assurance,
            "uncertainty": round(node.uncertainty, 4),
        })
        if str(node.attributes.get("status", "")) == "invalidated":
            invalidated.append(node.name or node.id)
        if (weakest is None
                or ASSURANCE_RANK.get(node.worst_assurance, 0)
                < ASSURANCE_RANK.get(weakest.worst_assurance, 0)):
            weakest = node

    category = str(requirement.attributes.get("category", "") or "")
    critical = category in CRITICAL_CATEGORIES
    anchor = weakest or requirement
    conservative = anchor.provenance.conservative

    if not chain:
        detail = (f"nothing supports {requirement.name!r}: no evidence, no "
                  "analysis, no measurement reaches it")
    elif critical and not conservative:
        detail = (f"{requirement.name!r} is {category} and its weakest support "
                  f"is {anchor.kind} {anchor.name!r} at "
                  f"{anchor.worst_assurance!r} — not a conservative rung, so "
                  "the chain does not establish the claim however good the "
                  "arithmetic on top of it is")
    elif invalidated:
        detail = (f"{len(chain)} node(s) support {requirement.name!r}, but "
                  f"{len(invalidated)} are invalidated ({invalidated[0]!r}"
                  + (f" and {len(invalidated) - 1} more" if len(invalidated) > 1
                     else "") + ") — an input changed under them and they have "
                  "not been re-run")
    else:
        detail = (f"{len(chain)} node(s) support {requirement.name!r}; the "
                  f"weakest is {anchor.kind} {anchor.name!r} at "
                  f"{anchor.worst_assurance!r}")

    return {
        "schema": "franklin.graph.trace.v1",
        "ok": (bool(chain) and not (critical and not conservative)
               and not invalidated),
        "requirement": requirement_id,
        "statement": requirement.attributes.get("statement", ""),
        "category": category,
        "critical": critical,
        "supporting_nodes": len(chain),
        "layers_touched": sorted({item["origin"] for item in chain if item["origin"]}),
        "weakest_link": {
            "id": anchor.id, "kind": anchor.kind, "name": anchor.name,
            "origin": anchor.origin, "assurance": anchor.worst_assurance,
        },
        "invalidated": invalidated,
        "chain": chain,
        "detail": detail,
    }


def _influence(graph: Graph, node_id: str, *, max_depth: int = 6
               ) -> tuple[int, int]:
    """How many requirements this node reaches, and how many are critical."""

    total = 0
    critical = 0
    for node, _ in graph.walk(node_id, direction="out", max_depth=max_depth,
                              kinds=("addresses", "supports", "constrains",
                                     "derived_from", "refines", "contains",
                                     "realises", "consumes", "measures")):
        if node.kind == "requirement":
            total += 1
            if str(node.attributes.get("category", "")) in CRITICAL_CATEGORIES:
                critical += 1
    return total, critical


def refinement_targets(graph: Graph, *, limit: int = 12) -> dict[str, Any]:
    """Where spending fidelity buys the most, ranked.

    The premise of hierarchical simulation is to model at the cheapest adequate
    level. "Adequate" is not a property of a model — it is a property of a model
    *and* the decisions resting on it. A crude number nothing depends on is
    fine; a crude number under a safety requirement is the whole problem.

    So the score is uncertainty times influence: how badly a thing is known,
    multiplied by how much rests on it. Neither factor alone ranks anything
    usefully, and until the layers shared a graph the two lived in different
    ones — the uncertainty in the parameter, the influence in the requirement
    tree — which is why this could not be asked.

    A screening heuristic, not a derivative. It ranks where to look, and it
    deliberately favours the unquantified: a value nobody has put an error bar
    on sorts high, because "we never checked" and "we checked and it is tight"
    are indistinguishable until somebody does.
    """

    rows: list[dict[str, Any]] = []
    for node in graph.nodes():
        if node.kind in ("requirement", "evidence"):
            continue
        reach, critical = _influence(graph, node.id)
        if not reach:
            continue
        uncertainty = node.uncertainty
        # A critical requirement downstream is worth more than a spare one;
        # weighting rather than filtering keeps a very uncertain non-critical
        # parameter visible instead of hiding it behind the categories.
        weight = reach + 2.0 * critical
        score = uncertainty * weight
        unquantified = any(not value.quantified for value in node.values.values())
        rows.append({
            "id": node.id, "kind": node.kind, "name": node.name,
            "origin": node.origin, "level": node.level,
            "assurance": node.worst_assurance,
            "uncertainty": round(uncertainty, 4),
            "requirements_reached": reach,
            "critical_reached": critical,
            "score": round(score, 4),
            "uncertainty_stated": not unquantified,
            "why": (f"{node.worst_assurance} value with "
                    f"{uncertainty * 100:.0f}% width under {reach} requirement(s)"
                    + (f", {critical} of them critical" if critical else "")
                    + ("; no error bar was ever stated, so this width is "
                       "inferred from its rung" if unquantified else "")),
        })

    # A revision loop legitimately leaves several runs of the same analysis in
    # the graph. They are all real history, but as a ranking they are one
    # finding repeated, and a list of eight rows that names three things is
    # worse than a list of three. Collapse to the newest, and say how many were
    # behind it so the history is not silently hidden.
    newest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        signature = (row["origin"], row["name"])
        version = graph.node(row["id"]).version
        held = newest.get(signature)
        if held is None or version > held["_version"]:
            newest[signature] = {**row, "_version": version, "runs": 1}
        else:
            held["runs"] += 1
    collapsed = []
    for row in newest.values():
        runs = row.pop("runs")
        row.pop("_version")
        if runs > 1:
            row["earlier_runs"] = runs - 1
            row["why"] += (f"; {runs - 1} earlier run(s) of this are still in "
                           "the graph as history")
        collapsed.append(row)

    collapsed.sort(key=lambda row: -row["score"])
    rows = collapsed
    top = rows[:limit]
    return {
        "schema": "franklin.graph.refinement.v1",
        "ok": True,
        "considered": len(rows),
        "targets": top,
        "detail": (
            f"{top[0]['kind']} {top[0]['name']!r} scores highest: "
            f"{top[0]['why']}" if top else
            "no node reaches a requirement; nothing here is load-bearing yet"),
        "scope": ("a screening rank over uncertainty times influence, not a "
                  "sensitivity derivative. It says where to look first, not "
                  "how much the answer would move."),
    }
