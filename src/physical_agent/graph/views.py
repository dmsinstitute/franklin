"""Projections of the three existing layers into the one graph.

This is the first half of the unification and deliberately the non-destructive
half. Each layer still owns its storage; this reads it and states it in the
common vocabulary. Nothing downstream breaks, and the graph is populated from
real projects rather than from a parallel model somebody has to remember to
update — which is the failure mode of every "unified model" that arrives as a
fourth representation alongside the three it was meant to replace.

Ids are namespaced by layer, because the same machine legitimately appears in
all three and the whole point is to be able to say so with a ``refines`` edge
rather than by hoping two strings match.
"""

from __future__ import annotations

from typing import Any

from .model import Graph, Node, Provenance, Value

#: How a project-layer provenance confidence maps onto the assurance ladder.
#: Where a layer says less than the ladder can express, the projection must
#: round *down*: inventing assurance is the one translation error that cannot
#: be detected downstream.
_CONFIDENCE_TO_ASSURANCE = {
    "unresolved": "unresolved", "assumed": "assumed",
    "calibrated": "calibrated", "simulated": "simulated",
    "tested": "tested", "bounded": "bounded",
    "certified": "certified", "proved": "proved",
    "estimated": "assumed", "declared": "assumed",
    "manufacturer": "assumed", "measured": "tested",
}


def _provenance(source: Any, layer: str, *, entity: Any = None) -> Provenance:
    """Read the rung from wherever the layer actually keeps it.

    ``Entity.provenance.confidence`` is a uniform ``assumed`` default across the
    project layer; the rung that means something sits on the entity itself, as
    ``Analysis.confidence`` and ``Evidence.confidence``. Reading the wrong one
    made every node in the graph report ``assumed`` and flattened the whole
    refinement ranking to a constant.
    """

    confidence = (getattr(entity, "confidence", None)
                  or getattr(source, "confidence", None)
                  or getattr(source, "assurance", None) or "unresolved")
    return Provenance(
        source=getattr(source, "source", "") or layer,
        assurance=_CONFIDENCE_TO_ASSURANCE.get(str(confidence), "unresolved"),
        citation=getattr(source, "citation", "") or "",
        recorded_at=str(getattr(source, "recorded_at", "") or ""),
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


# --------------------------------------------------------------------- #
# project layer: requirements, analyses, evidence
# --------------------------------------------------------------------- #


def from_project(project: Any, *, prefix: str = "pr") -> Graph:
    """The requirement-and-evidence side of the machine."""

    graph = Graph(name=f"project:{getattr(project, 'name', '')}")

    def key(entity: Any) -> str:
        return f"{prefix}:{entity.id}"

    def add(entity: Any, kind: str, level: str, **values: Any) -> Node:
        provenance = _provenance(getattr(entity, "provenance", None), "project",
                                 entity=entity)
        held = {}
        for name, raw in values.items():
            magnitude = _number(raw)
            if magnitude is not None:
                held[name] = Value(magnitude, provenance=provenance)
        return graph.add(Node(
            id=key(entity), kind=kind, name=getattr(entity, "name", "") or entity.id,
            level=level, origin="project", origin_id=entity.id, values=held,
            attributes={"note": getattr(entity, "note", "")},
            provenance=provenance,
            version=int(getattr(entity, "version", 1) or 1)))

    for requirement in getattr(project, "requirements", []) or []:
        node = add(requirement, "requirement", "intent",
                   target=getattr(requirement, "target", None))
        node.attributes.update({
            "statement": getattr(requirement, "statement", ""),
            "category": getattr(requirement, "kind", ""),
            "domain": getattr(requirement, "domain", ""),
            "comparator": getattr(requirement, "comparator", ""),
        })

    for function in getattr(project, "functions", []) or []:
        add(function, "function", "system")

    for subsystem in getattr(project, "subsystems", []) or []:
        add(subsystem, "subsystem", "system")

    for part in getattr(project, "parts", []) or []:
        node = add(part, "part", "part",
                   unit_cost=getattr(part, "unit_cost", None),
                   mass_kg=getattr(part, "mass_kg", None))
        for name, raw in (getattr(part, "attributes", {}) or {}).items():
            magnitude = _number(raw)
            if magnitude is not None:
                node.values.setdefault(name, Value(
                    magnitude, provenance=node.provenance))

    for interface in getattr(project, "interfaces", []) or []:
        add(interface, "interface", "feature")

    for analysis in getattr(project, "analyses", []) or []:
        node = add(analysis, "analysis", "system")
        node.attributes.update({"domain": getattr(analysis, "domain", ""),
                                "method": getattr(analysis, "method", "")})
        node.attributes["status"] = getattr(analysis, "status", "")
        node.attributes["applicability"] = getattr(analysis, "applicability", "")
        for name, raw in (getattr(analysis, "results", {}) or {}).items():
            magnitude = _number(raw)
            if magnitude is not None:
                node.values[name] = Value(magnitude, provenance=node.provenance)

    for evidence in getattr(project, "evidence", []) or []:
        node = add(evidence, "evidence", "intent",
                   measured=getattr(evidence, "measured", None),
                   target=getattr(evidence, "target", None))
        node.attributes["status"] = getattr(evidence, "status", "")
        node.attributes["required_confidence"] = getattr(
            evidence, "required_confidence", None)

    for test in getattr(project, "tests", []) or []:
        node = add(test, "test_result", "part",
                   measured=getattr(test, "measured", None),
                   predicted=getattr(test, "predicted", None))
        # A measurement is the only thing here that touched the world.
        node.provenance = Provenance(source="measurement", assurance="tested")
        for name, value in node.values.items():
            node.values[name] = Value(value.magnitude, provenance=node.provenance)

    # -- relations ------------------------------------------------------- #
    def present(entity_id: str) -> bool:
        return f"{prefix}:{entity_id}" in graph

    for analysis in getattr(project, "analyses", []) or []:
        for requirement_id in getattr(analysis, "addresses", []) or []:
            if present(requirement_id):
                graph.link("addresses", key(analysis),
                           f"{prefix}:{requirement_id}")
        # The version each input was read at travels with the edge. That is
        # what turns "this depends on that" into "this was computed when that
        # looked like this", which is the difference between a dependency graph
        # and a staleness mechanism.
        recorded = getattr(analysis, "input_versions", {}) or {}
        missing: list[dict[str, Any]] = []
        for input_id, version in recorded.items():
            if present(input_id):
                graph.link("consumes", key(analysis), f"{prefix}:{input_id}",
                           input_version=int(version))
            else:
                # An input that has been deleted cannot be an edge, because an
                # edge needs two ends. It is still a reason this analysis is
                # stale — arguably the strongest one — so it is recorded on the
                # node rather than dropped.
                missing.append({"input": input_id, "was": int(version)})
        for input_id in getattr(analysis, "inputs", []) or []:
            if present(input_id) and input_id not in recorded:
                graph.link("consumes", key(analysis), f"{prefix}:{input_id}",
                           input_version=graph.node(f"{prefix}:{input_id}").version)
        if missing:
            node.attributes["missing_inputs"] = missing

    for evidence in getattr(project, "evidence", []) or []:
        requirement_id = getattr(evidence, "requirement_id", "")
        if requirement_id and present(requirement_id):
            graph.link("supports", key(evidence), f"{prefix}:{requirement_id}")
        analysis_id = getattr(evidence, "analysis_id", "")
        if analysis_id and present(analysis_id):
            graph.link("derived_from", key(evidence), f"{prefix}:{analysis_id}")

    for test in getattr(project, "tests", []) or []:
        part_id = getattr(test, "part_id", "")
        if part_id and present(part_id):
            graph.link("measures", key(test), f"{prefix}:{part_id}")
        requirement_id = getattr(test, "requirement_id", "")
        if requirement_id and present(requirement_id):
            graph.link("supports", key(test), f"{prefix}:{requirement_id}")

    for interface in getattr(project, "interfaces", []) or []:
        for side in ("part_a", "part_b"):
            other = getattr(interface, side, "")
            if other and present(other):
                graph.link("connects", key(interface), f"{prefix}:{other}")

    for subsystem in getattr(project, "subsystems", []) or []:
        for part_id in getattr(subsystem, "part_ids", []) or []:
            if present(part_id):
                graph.link("contains", key(subsystem), f"{prefix}:{part_id}")
        for function_id in getattr(subsystem, "function_ids", []) or []:
            if present(function_id):
                graph.link("realises", key(subsystem), f"{prefix}:{function_id}")

    return graph


# --------------------------------------------------------------------- #
# hardware layer: geometry, mates, mass
# --------------------------------------------------------------------- #


def from_assembly(assembly: Any, *, prefix: str = "hw") -> Graph:
    """The geometric side: what exists in space and what is joined to what."""

    graph = Graph(name=f"assembly:{getattr(assembly, 'id', '')}")
    root = graph.add(Node(
        id=f"{prefix}:{assembly.id}", kind="assembly", level="assembly",
        name=getattr(assembly, "name", "") or assembly.id,
        origin="hardware", origin_id=str(assembly.id),
        attributes={"free_standing": bool(getattr(assembly, "free_standing", False))},
        provenance=Provenance(source="hardware", assurance="simulated")))

    try:
        placements = assembly.solve(None)
    except Exception:
        placements = {}

    materials: dict[str, str] = {}
    for instance in getattr(assembly, "instances", []) or []:
        part = getattr(instance, "part", None)
        provenance = Provenance(
            source="hardware",
            assurance=_CONFIDENCE_TO_ASSURANCE.get(
                str(getattr(part, "mass_status", "") or "declared"), "assumed"))
        values: dict[str, Value] = {}
        mass = _number(getattr(part, "mass_kg", None))
        if mass is not None:
            values["mass_kg"] = Value(mass, "kg", "mass", provenance=provenance)
        placement = placements.get(instance.instance_id)
        if placement is not None:
            for axis, name in enumerate(("x_m", "y_m", "z_m")):
                values[name] = Value(float(placement.position_m[axis]), "m",
                                     "length", provenance=provenance)
        node = graph.add(Node(
            id=f"{prefix}:{instance.instance_id}", kind="part", level="part",
            name=instance.instance_id, origin="hardware",
            origin_id=instance.instance_id, values=values,
            provenance=provenance))


        material = getattr(part, "material", "") or ""
        if material:
            material_id = f"{prefix}:material:{material}"
            if material_id not in graph:
                graph.add(Node(id=material_id, kind="material", level="material",
                               name=material, origin="hardware",
                               provenance=Provenance(source="material_library",
                                                     assurance="assumed")))
            materials[node.id] = material_id
            graph.link("made_of", node.id, material_id)

    # Containment follows the mate tree, not the instance list. Linking the
    # root to every part directly made every part depth 1, which reads as a
    # flat bag of components: a disassembly order derived from it put the
    # pelvis before the foot bolted to the end of the leg.
    children: set[str] = set()
    for index, mate in enumerate(getattr(assembly, "mates", []) or []):
        parent = f"{prefix}:{mate.parent}"
        child = f"{prefix}:{mate.child}"
        if parent in graph and child in graph:
            graph.link("connects", parent, child,
                       edge_id=f"{prefix}:mate:{index}",
                       joint=getattr(mate, "joint", "") or "fixed",
                       limits=list(getattr(mate, "limits", ()) or ()))
            graph.link("contains", parent, child,
                       edge_id=f"{prefix}:contains:{index}")
            children.add(child)
    for instance in getattr(assembly, "instances", []) or []:
        node_id = f"{prefix}:{instance.instance_id}"
        if node_id in graph and node_id not in children:
            graph.link("contains", root.id, node_id)
    return graph


# --------------------------------------------------------------------- #
# fel layer: the formal statement
# --------------------------------------------------------------------- #


def from_design(design: Any, *, prefix: str = "fel") -> Graph:
    """The formal side: components, their parameters, and what is demanded."""

    graph = Graph(name=f"fel:{getattr(design, 'name', '')}")

    for component in getattr(design, "components", []) or []:
        node = graph.add(Node(
            id=f"{prefix}:component:{component.name}", kind="component",
            level="system", name=component.name, origin="fel",
            origin_id=component.name,
            provenance=Provenance(source="fel", assurance="assumed")))
        for parameter in getattr(component, "parameters", []) or []:
            quantity = getattr(parameter, "value", None) or getattr(
                parameter, "quantity", None)
            magnitude = _number(getattr(quantity, "si_value", None))
            if magnitude is None:
                continue
            node.values[parameter.name] = Value(
                magnitude,
                unit=str(getattr(quantity, "unit", "") or ""),
                dimension=str(getattr(quantity, "dimension", "") or ""),
                plus_minus=_number(getattr(quantity, "plus_minus", None)),
                lower=_number(getattr(quantity, "lower", None)),
                upper=_number(getattr(quantity, "upper", None)),
                provenance=Provenance(source="fel", assurance="assumed"))

    for instance in getattr(design, "instances", []) or []:
        node = graph.add(Node(
            id=f"{prefix}:instance:{instance.name}", kind="part", level="part",
            name=instance.name, origin="fel", origin_id=instance.name,
            provenance=Provenance(source="fel", assurance="assumed")))
        component_id = f"{prefix}:component:{instance.component}"
        if component_id in graph:
            graph.link("refines", node.id, component_id)

    for requirement in getattr(design, "requirements", []) or []:
        assurance = "unresolved"
        evidence = getattr(requirement, "evidence", None)
        if evidence is not None:
            assurance = str(getattr(evidence, "assurance", "unresolved"))
        graph.add(Node(
            id=f"{prefix}:requirement:{requirement.name}", kind="requirement",
            level="intent", name=requirement.name, origin="fel",
            origin_id=requirement.name,
            attributes={"statement": getattr(requirement, "statement", ""),
                        "category": getattr(requirement, "category", "")},
            provenance=Provenance(source="fel", assurance=assurance)))

    for connection in getattr(design, "connections", []) or []:
        endpoints = [str(e).split(".")[0]
                     for e in getattr(connection, "endpoints", []) or []]
        nodes = [f"{prefix}:instance:{name}" for name in endpoints]
        for left, right in zip(nodes, nodes[1:]):
            if left in graph and right in graph:
                graph.link("connects", left, right,
                           edge_id=f"{prefix}:conn:{connection.name}:"
                                   f"{left}:{right}")
    return graph


# --------------------------------------------------------------------- #
# unification
# --------------------------------------------------------------------- #


def unify(*, project: Any = None, assembly: Any = None, design: Any = None,
          bindings: dict[str, str] | None = None,
          name: str = "unified") -> Graph:
    """One graph over whichever layers are present, with cross-layer links.

    The ``refines`` edges are the whole point: they are the statement that the
    part the requirements talk about and the body the simulator moves are the
    same object. Until now that identity lived in whoever was calling, which is
    exactly where it kept getting lost.
    """

    graph = Graph(name=name)
    for source in (project, assembly, design):
        if source is None:
            continue
        if source is project:
            graph.merge(from_project(project))
        elif source is assembly:
            graph.merge(from_assembly(assembly))
        else:
            graph.merge(from_design(design))

    # Declared identity first. A binding is somebody stating that the part the
    # requirements talk about and the body the simulator moves are the same
    # object, which is knowledge no amount of string comparison recovers: a
    # project part called "upper_link" and an assembly instance called
    # "link_1" are the same thing or are not, and only the caller knows.
    linked: set[str] = set()
    for left, right in (bindings or {}).items():
        candidates = [(f"pr:{left}", f"hw:{right}"), (left, right),
                      (f"pr:{left}", f"fel:instance:{right}")]
        for source, target in candidates:
            if source in graph and target in graph:
                graph.link("refines", target, source,
                           edge_id=f"refines:{target}->{source}",
                           basis="declared_binding",
                           provenance=Provenance(source="binding",
                                                 assurance="tested"))
                linked.update({source, target})
                break

    # Name matching is the fallback and is recorded as a guess, so a wrong
    # match is visible in the edge rather than baked into the traversal.
    by_name: dict[str, list[Node]] = {}
    for node in graph.nodes():
        if node.kind in ("part", "component", "requirement"):
            by_name.setdefault(node.name.strip().lower(), []).append(node)

    for name_key, group in by_name.items():
        if len(group) < 2 or any(node.id in linked for node in group):
            continue
        origins = {node.origin for node in group}
        if len(origins) < 2:
            continue
        anchor = sorted(group, key=lambda n: n.origin)[0]
        for other in group:
            if other.id == anchor.id:
                continue
            graph.link("refines", other.id, anchor.id,
                       edge_id=f"refines:{other.id}->{anchor.id}",
                       basis="name_match", matched_on=name_key,
                       provenance=Provenance(source="unify",
                                             assurance="assumed"))
    return graph
