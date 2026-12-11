"""What happens to a machine after it is built.

A design package is not the end of the engineering. The article wears, parts go
out of production, operators report faults, a fleet accumulates hours that say
more about the design than any simulation did, and eventually the thing has to
come apart. Franklin stopped at the release gate, which meant every one of those
was somebody else's spreadsheet.

All of it is the same graph, read forward in time:

*Maintenance* is a duty cycle applied to parts whose life models are already in
the graph — a bearing's L10, an actuator's thermal duty, a fastener's preload
relaxation. The interval is not a policy, it is the point at which reliability
falls below what the requirement demanded.

*Diagnostics* invert the design graph. A symptom is an observation on a node;
the causes are the nodes upstream of it, ranked by how badly each is known,
which is the refinement ranking pointed backwards.

*Fleet learning* is calibration across articles rather than within one. A
parameter whose fitted value differs consistently between units is a
manufacturing variation; one that drifts with hours is wear, and the two demand
opposite responses.

*Disassembly* is the connection graph traversed in reverse, with materials
attached — which makes recyclable fraction a property that can be computed
rather than estimated.
"""

from __future__ import annotations

import math
from typing import Any

from .model import Graph

#: Reliability below which a part is treated as due rather than merely aged.
#: 0.9 is the conventional L10 convention: ten percent of units have failed.
SURVIVAL_TARGET = 0.90

#: Weibull shape by wear mechanism. Shape is what distinguishes random failure
#: (1.0, no benefit to preventive replacement) from wear-out (>1, where an
#: interval buys something), and getting it wrong is how maintenance schedules
#: come to cost more than the failures they prevent.
SHAPE = {
    "bearing": 1.5,      # rolling contact fatigue
    "gearbox": 2.0,
    "actuator": 1.8,
    "fastener": 3.0,     # preload relaxation, strongly wear-out
    "seal": 2.5,
    "cable": 2.2,        # flex fatigue
    "battery": 2.0,
    "electronics": 1.0,  # random; replacing on a schedule buys nothing
}

#: Recyclable fraction by material family, and whether separation is needed.
RECOVERY = {
    "aluminium": (0.95, "remelt"), "steel": (0.98, "remelt"),
    "titanium": (0.90, "remelt"), "copper": (0.95, "remelt"),
    "abs": (0.30, "mechanical"), "pla": (0.20, "industrial compost"),
    "nylon": (0.25, "mechanical"), "petg": (0.30, "mechanical"),
    "carbon": (0.05, "pyrolysis; practically landfill today"),
    "epoxy": (0.0, "thermoset: not recoverable"),
    "magnet": (0.10, "rare earth recovery is possible and rarely done"),
}


def _family(material: str) -> str:
    lowered = material.lower()
    for name in RECOVERY:
        if name in lowered:
            return name
    return ""


def _survival(hours: float, characteristic_life: float, shape: float) -> float:
    if characteristic_life <= 0:
        return 1.0
    return math.exp(-((hours / characteristic_life) ** shape))


def maintenance_plan(graph: Graph, *, service_hours: float = 8760.0,
                     duty_fraction: float = 0.3) -> dict[str, Any]:
    """When each part falls below the reliability its requirements assumed.

    Parts with no life model are reported as such rather than assumed immortal,
    which is the failure mode of every maintenance schedule assembled from the
    parts that happened to have data.
    """

    items: list[dict[str, Any]] = []
    unmodelled: list[dict[str, Any]] = []
    loaded = service_hours * max(duty_fraction, 1e-6)

    for node in graph.nodes(kind="part"):
        life = None
        for name in ("l10_hours", "life_hours", "rated_life_hours",
                     "mtbf_hours", "cycles_to_failure"):
            if name in node.values:
                life = node.values[name].magnitude
                break
        kind = ""
        for candidate in SHAPE:
            if candidate in (node.name + " " + str(
                    node.attributes.get("kind", ""))).lower():
                kind = candidate
                break

        if life is None:
            unmodelled.append({
                "part": node.id, "name": node.name,
                "why": ("no life figure recorded, so nothing can be said about "
                        "when it is due — not that it never is")})
            continue

        shape = SHAPE.get(kind, 2.0)
        # L10 is the 10% failure point; back out the characteristic life.
        characteristic = life / ((-math.log(0.9)) ** (1.0 / shape))
        survival = _survival(loaded, characteristic, shape)
        interval = characteristic * ((-math.log(SURVIVAL_TARGET))
                                     ** (1.0 / shape))
        items.append({
            "part": node.id, "name": node.name, "mechanism": kind or "generic",
            "weibull_shape": shape,
            "rated_life_h": round(life, 1),
            "loaded_hours_in_service": round(loaded, 1),
            "survival_at_service": round(survival, 4),
            "interval_h": round(interval, 1),
            "replacements_per_service_life": math.ceil(loaded / max(interval, 1e-6)) - 1,
            "preventive_replacement_worthwhile": shape > 1.2,
            "why": (f"shape {shape:g}: "
                    + ("wear-out, so replacing on an interval prevents failures"
                       if shape > 1.2 else
                       "random failure, so a replacement interval buys nothing "
                       "and costs parts")),
        })

    items.sort(key=lambda row: row["interval_h"])
    due = [row for row in items if row["survival_at_service"] < SURVIVAL_TARGET]
    return {
        "schema": "franklin.graph.maintenance.v1",
        "ok": True,
        "service_hours": service_hours, "duty_fraction": duty_fraction,
        "items": items, "due_within_service_life": due,
        "unmodelled": unmodelled,
        "detail": (
            f"{len(due)} part(s) fall below {SURVIVAL_TARGET:.0%} reliability "
            f"within {service_hours:g} h at {duty_fraction:.0%} duty"
            + (f"; the first is {due[0]['name']!r} at {due[0]['interval_h']:.0f} h"
               if due else "")
            + (f". {len(unmodelled)} part(s) have no life figure at all"
               if unmodelled else "")),
    }


def diagnose(graph: Graph, symptom_node: str, *,
             limit: int = 8) -> dict[str, Any]:
    """Rank the causes upstream of an observed symptom.

    The design graph read backwards: what fed this, and of those, which is least
    well known. That ordering is deliberate — the most likely cause of a
    surprise is the thing nobody had pinned down, not the thing with the largest
    nominal effect.
    """

    node = graph.node(symptom_node)
    causes: list[dict[str, Any]] = []
    for upstream, depth in graph.walk(
            symptom_node, direction="out", max_depth=6,
            kinds=("consumes", "derived_from", "contains", "made_of",
                   "refines", "connects")):
        if upstream.kind in ("requirement", "evidence"):
            continue
        causes.append({
            "id": upstream.id, "name": upstream.name, "kind": upstream.kind,
            "origin": upstream.origin, "distance": depth,
            "assurance": upstream.worst_assurance,
            "uncertainty": round(upstream.uncertainty, 4),
            # Nearer causes are likelier; worse-known causes are likelier still.
            "suspicion": round(upstream.uncertainty / (1.0 + 0.35 * depth), 4),
            "why": (f"{upstream.worst_assurance} at "
                    f"{upstream.uncertainty * 100:.0f}% width, {depth} step(s) "
                    "upstream of the symptom"),
        })
    causes.sort(key=lambda row: -row["suspicion"])
    return {
        "schema": "franklin.graph.diagnose.v1",
        "ok": bool(causes),
        "symptom": symptom_node, "symptom_name": node.name,
        "causes": causes[:limit], "considered": len(causes),
        "detail": (f"{causes[0]['name']!r} is the most suspect cause of "
                   f"{node.name!r}: {causes[0]['why']}" if causes else
                   f"nothing feeds {node.name!r}; the symptom has no modelled "
                   "cause in this graph"),
    }


def fleet_learning(observations: dict[str, dict[str, list[float]]], *,
                   hours: dict[str, float] | None = None) -> dict[str, Any]:
    """Separate unit-to-unit variation from wear, across a fleet.

    ``observations`` maps unit id -> parameter -> repeated measurements. The two
    signals demand opposite responses and look identical in a single unit's
    data: spread between units at similar hours is manufacturing variation and
    is fixed in process control; a trend against hours is wear and is fixed in
    the design or the maintenance interval.
    """

    ages = hours or {}
    parameters: dict[str, list[tuple[str, float, float]]] = {}
    for unit, readings in observations.items():
        for name, values in readings.items():
            if not values:
                continue
            mean = sum(values) / len(values)
            parameters.setdefault(name, []).append((unit, mean, ages.get(unit, 0.0)))

    findings: list[dict[str, Any]] = []
    for name, rows in parameters.items():
        if len(rows) < 3:
            findings.append({"parameter": name, "verdict": "insufficient_fleet",
                             "units": len(rows),
                             "why": ("fewer than three units: variation and "
                                     "trend cannot be told apart")})
            continue
        values = [value for _, value, _ in rows]
        times = [age for _, _, age in rows]
        mean = sum(values) / len(values)
        spread = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        relative = spread / max(abs(mean), 1e-12)

        mean_t = sum(times) / len(times)
        denominator = sum((t - mean_t) ** 2 for t in times)
        slope = (sum((t - mean_t) * (v - mean) for t, v in zip(times, values))
                 / denominator) if denominator > 1e-12 else 0.0
        explained = 0.0
        if denominator > 1e-12 and spread > 1e-12:
            predicted = [mean + slope * (t - mean_t) for t in times]
            residual = sum((v - p) ** 2 for v, p in zip(values, predicted))
            total = sum((v - mean) ** 2 for v in values)
            explained = max(0.0, 1.0 - residual / max(total, 1e-12))

        if explained > 0.6 and abs(slope) > 0:
            verdict = "wear"
            why = (f"{explained:.0%} of the spread is explained by hours "
                   f"({slope:+.3g} per hour): this is wear, and process control "
                   "will not touch it")
        elif relative > 0.05:
            verdict = "unit_variation"
            why = (f"{relative:.1%} spread between units with no trend against "
                   "hours: manufacturing variation, not wear")
        else:
            verdict = "consistent"
            why = f"{relative:.1%} spread and no trend; the fleet agrees"

        findings.append({
            "parameter": name, "units": len(rows), "mean": round(mean, 6),
            "relative_spread": round(relative, 4),
            "slope_per_hour": round(slope, 9),
            "variance_explained_by_hours": round(explained, 3),
            "verdict": verdict, "why": why})

    wear = [f for f in findings if f.get("verdict") == "wear"]
    return {
        "schema": "franklin.graph.fleet.v1", "ok": True,
        "findings": findings, "units": len(observations),
        "detail": (f"{len(wear)} parameter(s) show wear across the fleet"
                   if wear else
                   "no parameter shows a trend against hours; what spread "
                   "there is looks like unit-to-unit variation"),
    }


def disassembly_plan(graph: Graph, root: str = "") -> dict[str, Any]:
    """Take-apart order and what comes back, from the connection graph.

    Recoverable fraction is computed from the materials actually attached to
    parts rather than estimated, which means it changes when somebody swaps a
    material — the number stays true instead of becoming a stale claim in a
    sustainability appendix.
    """

    assemblies = graph.nodes(kind="assembly")
    start = root or (assemblies[0].id if assemblies else "")
    if not start or start not in graph:
        return {"schema": "franklin.graph.disassembly.v1", "ok": False,
                "detail": "no assembly node to take apart"}

    ordered: list[dict[str, Any]] = []
    for node, depth in graph.walk(start, direction="out", max_depth=12,
                                  kinds=("contains",)):
        if node.kind != "part":
            continue
        materials = [n.name for n in graph.neighbours(node.id, kind="made_of")]
        mass = node.values.get("mass_kg")
        joints = [e.attributes.get("joint", "fixed")
                  for e in graph.out_edges(node.id, kind="connects")
                  + graph.in_edges(node.id, kind="connects")]
        recoverable = 0.0
        route = ""
        for material in materials:
            family = _family(material)
            if family:
                fraction, method = RECOVERY[family]
                if fraction > recoverable:
                    recoverable, route = fraction, method
        ordered.append({
            "part": node.id, "name": node.name, "depth": depth,
            "mass_kg": round(mass.magnitude, 4) if mass else None,
            "materials": materials, "recoverable_fraction": recoverable,
            "route": route or "unknown material: assume landfill",
            "fasteners": len([j for j in joints if j in ("fixed", "")]),
        })

    # Deepest first: you cannot remove a part something else is bolted through.
    ordered.sort(key=lambda row: -row["depth"])
    total = sum(row["mass_kg"] or 0.0 for row in ordered)
    recovered = sum((row["mass_kg"] or 0.0) * row["recoverable_fraction"]
                    for row in ordered)
    unknown = [row for row in ordered if not row["materials"]]
    return {
        "schema": "franklin.graph.disassembly.v1", "ok": True,
        "order": ordered, "parts": len(ordered),
        "total_mass_kg": round(total, 4),
        "recoverable_mass_kg": round(recovered, 4),
        "recoverable_fraction": round(recovered / total, 4) if total else 0.0,
        "unknown_material_parts": len(unknown),
        "detail": (
            f"{len(ordered)} part(s), {total:.2f} kg, of which "
            f"{recovered:.2f} kg ({recovered / total:.0%}) is recoverable"
            if total else "no part carries a mass, so nothing can be totalled")
            + (f"; {len(unknown)} part(s) have no material recorded and are "
               "counted as unrecoverable" if unknown else ""),
    }
