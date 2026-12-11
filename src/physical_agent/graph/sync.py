"""Writing the graph back to the layers, and checking that it survived.

The projection in :mod:`views` reads the layers. That alone makes the graph a
report — useful, but not authoritative, and a report drifts from what it
describes the moment anyone edits either side. This closes the loop: values
changed on the graph are written back to the entity they came from, and a
round-trip check states plainly what survived and what did not.

The honesty here matters more than the coverage. A projection is lossy in one
direction and this one is lossy in both: ``hardware`` holds geometry the graph
does not represent, and the graph holds provenance some layers have nowhere to
put. Rather than pretend otherwise, :func:`round_trip` reports exactly which
fields made it home, so a caller knows whether the graph may be treated as the
source of truth for a given quantity — which, for the ones it can, it now is.
"""

from __future__ import annotations

from typing import Any

from .model import Graph, Node
from .views import from_assembly, from_project, unify


def apply_to_project(graph: Graph, project: Any) -> dict[str, Any]:
    """Push graph values back onto the project entities they came from.

    Only writes where the graph's node carries a higher version than the entity
    it projects from: the graph is authoritative for what has been changed *on*
    it, and the layer stays authoritative for everything else. Writing
    unconditionally would silently overwrite a layer edit made since the
    projection, which is the classic way a cache becomes the bug.
    """

    by_origin = {node.origin_id: node for node in graph.nodes(origin="project")}
    written: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    collections = ("requirements", "parts", "interfaces", "analyses",
                   "evidence", "tests")
    for collection in collections:
        for entity in getattr(project, collection, []) or []:
            node = by_origin.get(getattr(entity, "id", None))
            if node is None:
                continue
            entity_version = int(getattr(entity, "version", 1) or 1)
            if node.version <= entity_version:
                continue
            for name, value in node.values.items():
                if not hasattr(entity, name):
                    skipped.append({
                        "entity": entity.id, "field": name,
                        "why": (f"{type(entity).__name__} has no field {name!r}; "
                                "the graph can hold quantities this layer has "
                                "nowhere to put")})
                    continue
                try:
                    setattr(entity, name, value.magnitude)
                except Exception as error:  # pydantic validation, frozen fields
                    skipped.append({"entity": entity.id, "field": name,
                                    "why": str(error)[:120]})
                    continue
                written.append({"entity": entity.id, "field": name,
                                "value": value.magnitude,
                                "assurance": value.provenance.assurance})
            try:
                entity.version = node.version
            except Exception:
                pass

    return {
        "schema": "franklin.graph.apply.v1",
        "ok": not skipped or bool(written),
        "written": written, "written_count": len(written),
        "skipped": skipped, "skipped_count": len(skipped),
        "detail": (f"wrote {len(written)} field(s) back to the project"
                   + (f"; {len(skipped)} had nowhere to go" if skipped else "")
                   if written else
                   "nothing to write: no graph node is ahead of its entity"),
    }


def round_trip(project: Any = None, assembly: Any = None) -> dict[str, Any]:
    """Project, write back, re-project, and report what changed.

    A projection that does not survive a round trip is a view, not a
    representation. This is the check that says which it currently is, per
    field, rather than asserting either.
    """

    first = unify(project=project, assembly=assembly, name="round_trip")
    before = first.digest()

    if project is not None:
        apply_to_project(first, project)
    second = unify(project=project, assembly=assembly, name="round_trip")
    after = second.digest()

    lost: list[dict[str, Any]] = []
    for node in first.nodes():
        if node.id not in second:
            lost.append({"node": node.id, "why": "absent after re-projection"})
            continue
        other = second.node(node.id)
        for name, value in node.values.items():
            if name not in other.values:
                lost.append({"node": node.id, "field": name,
                             "why": "value not re-projected"})
            elif abs(other.values[name].magnitude - value.magnitude) > 1e-9:
                lost.append({"node": node.id, "field": name,
                             "why": (f"changed {value.magnitude:g} -> "
                                     f"{other.values[name].magnitude:g}")})

    return {
        "schema": "franklin.graph.round_trip.v1",
        "ok": not lost,
        "stable": before == after,
        "digest_before": before[:16], "digest_after": after[:16],
        "nodes": len(first), "lost": lost[:20], "lost_count": len(lost),
        "detail": ("the projection survives a round trip unchanged; the graph "
                   "may be treated as the representation for the fields it "
                   "holds" if not lost else
                   f"{len(lost)} field(s) did not survive the round trip — the "
                   "graph is a view of those, not their home"),
    }


def refresh(graph: Graph, *, project: Any = None, assembly: Any = None
            ) -> dict[str, Any]:
    """Re-read the layers, preserving edits made on the graph.

    Nodes whose graph version is ahead of the freshly projected one keep their
    values: a projection must not silently undo a change somebody made through
    the graph, which is the other half of not letting the layer drift.
    """

    fresh = unify(project=project, assembly=assembly, name=graph.name)
    kept: list[str] = []
    for node in graph.nodes():
        if node.id not in fresh:
            continue
        current = fresh.node(node.id)
        if node.version > current.version:
            current.values.update(node.values)
            current.version = node.version
            kept.append(node.id)
    return {
        "schema": "franklin.graph.refresh.v1", "ok": True,
        "graph": fresh, "nodes": len(fresh), "preserved": kept,
        "detail": (f"re-read the layers; kept {len(kept)} node(s) that the "
                   "graph had moved ahead" if kept else
                   "re-read the layers; no graph edit needed preserving"),
    }
