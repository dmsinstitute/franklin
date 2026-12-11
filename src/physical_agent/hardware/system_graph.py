"""Typed physical-system graph — the shared identity layer.

Franklin's contribution is not another CAD kernel or CFD solver. It is a
typed projection of the live design that keeps the same objects identifiable
across geometry, requirements, evidence, nets, and adapters.

The graph is a **verified projection** of ``Assembly`` (+ authored records),
not a second mutable source of truth. Compilers still emit assemblies;
verifiers still decide. Missing evidence stays missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

NodeKind = Literal[
    "instance",
    "port",
    "requirement",
    "evidence",
    "adapter",
    "net",
    "joint",
]
EdgeKind = Literal[
    "mate",
    "drive",
    "net",
    "port_of",
    "constrains",
    "satisfies",
    "supported_by",
    "evaluates",
    "wired",
]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


class GraphNode(BaseModel):
    """One typed node in the physical-system graph."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: NodeKind
    label: str = ""
    #: Cockpit / catalogue fields (optional).
    category: str = ""
    standard: str = ""
    status: str = ""
    fidelity: str = ""
    subject: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def as_cockpit_node(self) -> dict[str, Any]:
        """Shape expected by Studio's system-graph panel (instances only)."""

        return {
            "id": self.id,
            "label": self.label or self.id,
            "category": self.category or self.kind,
            "standard": self.standard,
            "node_kind": self.kind,
            "status": self.status,
        }


class GraphEdge(BaseModel):
    """One typed edge. Identity is stable for the same design state."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: EdgeKind
    source: str
    target: str
    label: str = ""
    role: str = ""
    joint: str = ""
    status: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def as_cockpit_edge(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind if self.kind != "wired" else f"net_{self.role or 'power'}",
            "role": self.role or self.kind,
            "joint": self.joint or self.kind,
            "source": self.source,
            "target": self.target,
            "label": self.label,
            "status": self.status,
        }


class PhysicalSystemGraph(BaseModel):
    """Hashed typed projection of a design across domains."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.physical_system_graph.v1"
    assembly_id: str = ""
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    adapters: list[dict[str, Any]] = Field(default_factory=list)
    traces: list[dict[str, Any]] = Field(default_factory=list)
    open_failures: list[dict[str, Any]] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        if not payload.get("artifact_sha256"):
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
        return payload

    def as_cockpit_dict(self) -> dict[str, Any]:
        """Backward-compatible payload for ``/api/system-graph``. """

        instance_nodes = [n for n in self.nodes if n.kind == "instance"]
        cockpit_edges = [
            e.as_cockpit_edge()
            for e in self.edges
            if e.kind in {"mate", "drive", "net", "wired"}
        ]
        return {
            "ok": True,
            "empty": not instance_nodes,
            "nodes": [n.as_cockpit_node() for n in instance_nodes],
            "edges": cockpit_edges,
            "counts": {
                "nodes": len(instance_nodes),
                "mates": sum(1 for e in cockpit_edges if e["kind"] == "mate"),
                "drives": sum(1 for e in cockpit_edges if e["kind"] == "drive"),
                "nets": sum(1 for e in cockpit_edges if str(e["kind"]).startswith("net")),
            },
            "graph": self.as_dict(),
            "physical_validation": False,
        }


@gated("system_graph.build_system_graph")
def build_system_graph(
    assembly: Assembly,
    *,
    include_ports: bool = False,
    include_requirements: bool = True,
    include_evidence: bool = True,
    include_adapters: bool = True,
    requirement_report: dict[str, Any] | None = None,
) -> PhysicalSystemGraph:
    """Project the live assembly into a typed physical-system graph."""

    from .electrical import endpoint_instance_id, get_nets
    from .evidence import list_evidence
    from .requirements import get_requirements
    from .robotics import get_drives
    from .traceability import build_traceability

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    instance_ids = {inst.instance_id for inst in assembly.instances}

    for inst in assembly.instances:
        nodes.append(
            GraphNode(
                id=inst.instance_id,
                kind="instance",
                label=inst.part.name,
                category=inst.part.category,
                standard=inst.part.standard,
                meta={
                    "builder": inst.part.parameters.get("builder"),
                    "mass_kg": inst.part.mass_kg,
                },
            )
        )
        if include_ports:
            for port in inst.part.ports:
                pid = f"{inst.instance_id}.{port.id}"
                nodes.append(
                    GraphNode(
                        id=pid,
                        kind="port",
                        label=port.id,
                        category=port.kind,
                        standard=port.designation or "",
                        subject=inst.instance_id,
                    )
                )
                edges.append(
                    GraphEdge(
                        id=f"port_of:{pid}",
                        kind="port_of",
                        source=pid,
                        target=inst.instance_id,
                        label=port.kind,
                        role=port.kind,
                    )
                )

    for mate in assembly.mates:
        edges.append(
            GraphEdge(
                id=f"mate:{mate.child}->{mate.parent}",
                kind="mate",
                source=mate.child,
                target=mate.parent,
                label=f"{mate.child_port}→{mate.parent_port}",
                role=mate.role,
                joint=mate.joint,
                meta={"child_port": mate.child_port, "parent_port": mate.parent_port},
            )
        )
        if mate.joint != "fixed":
            jid = f"joint:{mate.child}"
            if not any(n.id == jid for n in nodes):
                nodes.append(
                    GraphNode(
                        id=jid,
                        kind="joint",
                        label=mate.child,
                        category=mate.joint,
                        subject=mate.child,
                        meta={"limits": list(mate.limits) if mate.limits else []},
                    )
                )

    for drive in get_drives(assembly):
        edges.append(
            GraphEdge(
                id=f"drive:{drive.motor}->{drive.joint}",
                kind="drive",
                source=drive.motor,
                target=drive.joint,
                label=drive.transmission,
                role=drive.transmission,
                joint="drive",
            )
        )

    for net in get_nets(assembly):
        nodes.append(
            GraphNode(
                id=f"net:{net.id}",
                kind="net",
                label=net.id,
                category=net.kind,
                meta={"awg": net.awg, "voltage_v": net.nominal_voltage_v},
            )
        )
        endpoints = list(net.endpoints)
        if len(endpoints) < 2:
            continue
        root = endpoint_instance_id(endpoints[0])
        for endpoint in endpoints[1:]:
            other = endpoint_instance_id(endpoint)
            edges.append(
                GraphEdge(
                    id=f"net:{net.id}:{root}->{other}",
                    kind="wired",
                    source=root,
                    target=other,
                    label=net.id,
                    role=net.kind,
                    joint="net",
                )
            )

    adapters: list[dict[str, Any]] = []
    if include_adapters:
        from physical_agent.adapters.registry import list_adapter_capabilities

        adapters = list_adapter_capabilities()
        assembly_ref = assembly.id or "assembly"
        for item in adapters:
            aid = f"adapter:{item['id']}"
            nodes.append(
                GraphNode(
                    id=aid,
                    kind="adapter",
                    label=item.get("name") or item["id"],
                    category=item.get("layer") or "adapter",
                    status=item.get("status") or "missing",
                    fidelity=item.get("fidelity") or "missing",
                    meta={
                        "foundation": item.get("foundation"),
                        "capability": item.get("capability"),
                    },
                )
            )
            edges.append(
                GraphEdge(
                    id=f"evaluates:{item['id']}",
                    kind="evaluates",
                    source=aid,
                    target=assembly_ref,
                    label=item.get("capability") or item["id"],
                    role=item.get("layer") or "",
                    status=item.get("status") or "missing",
                )
            )

    requirements = get_requirements(assembly)
    results_by_id: dict[str, dict[str, Any]] = {}
    if requirement_report and isinstance(requirement_report.get("results"), list):
        for row in requirement_report["results"]:
            if isinstance(row, dict) and row.get("id"):
                results_by_id[str(row["id"])] = row

    if include_requirements:
        for req in requirements:
            rid = f"req:{req.id}"
            result = results_by_id.get(req.id)
            status = "unknown"
            if result is not None:
                if not result.get("evaluated", True):
                    status = "unevaluated"
                else:
                    status = "pass" if result.get("passed") else "fail"
            nodes.append(
                GraphNode(
                    id=rid,
                    kind="requirement",
                    label=req.id,
                    category=req.kind,
                    status=status,
                    subject=req.subject,
                    meta={
                        "kind": req.kind,
                        "value": req.value,
                        "note": req.note,
                        "enabled": req.enabled,
                        "measured": None if result is None else result.get("measured"),
                        "target": None if result is None else result.get("target"),
                        "detail": "" if result is None else result.get("detail") or "",
                    },
                )
            )
            subject = (req.subject or "").strip()
            constrain_target = ""
            if subject:
                constrain_target = subject
                if constrain_target not in instance_ids and f"joint:{constrain_target}" in {
                    n.id for n in nodes
                }:
                    constrain_target = f"joint:{constrain_target}"
                edges.append(
                    GraphEdge(
                        id=f"constrains:{req.id}->{constrain_target}",
                        kind="constrains",
                        source=rid,
                        target=constrain_target,
                        label=req.kind,
                        role="requirement",
                        status=status,
                    )
                )
            if result is not None and result.get("passed") and result.get("evaluated", True):
                sat_source = constrain_target or (assembly.id or "assembly")
                edges.append(
                    GraphEdge(
                        id=f"satisfies:{req.id}",
                        kind="satisfies",
                        source=sat_source,
                        target=rid,
                        label="satisfies",
                        role="verified",
                        status="pass",
                        meta={"measured": result.get("measured")},
                    )
                )

    if include_evidence:
        for item in list_evidence(assembly):
            eid = f"evidence:{item.id}"
            nodes.append(
                GraphNode(
                    id=eid,
                    kind="evidence",
                    label=item.id,
                    category=item.kind,
                    status=item.status,
                    fidelity=item.fidelity or item.status,
                    subject=item.subject,
                    meta={
                        "gates": list(item.gates),
                        "unit": item.unit,
                        "value": item.value,
                        "content_sha256": item.content_sha256,
                    },
                )
            )
            if item.subject:
                edges.append(
                    GraphEdge(
                        id=f"supported_by:{item.id}->{item.subject}",
                        kind="supported_by",
                        source=eid,
                        target=item.subject,
                        label=item.kind,
                        role="evidence",
                        status=item.status,
                    )
                )

    traces = build_traceability(
        assembly,
        requirement_report=requirement_report,
        graph_nodes=nodes,
        graph_edges=edges,
    )
    open_failures = [
        row
        for row in traces
        if row.get("kind") == "requirement" and row.get("status") in {"fail", "unevaluated"}
    ]

    counts = {
        "nodes": len(nodes),
        "edges": len(edges),
        "instances": sum(1 for n in nodes if n.kind == "instance"),
        "requirements": sum(1 for n in nodes if n.kind == "requirement"),
        "evidence": sum(1 for n in nodes if n.kind == "evidence"),
        "adapters": sum(1 for n in nodes if n.kind == "adapter"),
        "open_failures": len(open_failures),
    }
    graph = PhysicalSystemGraph(
        assembly_id=assembly.id,
        nodes=nodes,
        edges=edges,
        counts=counts,
        adapters=adapters,
        traces=traces,
        open_failures=open_failures,
    )
    graph.artifact_sha256 = _sha256(
        {
            "assembly_id": graph.assembly_id,
            "nodes": [n.as_dict() for n in graph.nodes],
            "edges": [e.as_dict() for e in graph.edges],
            "counts": graph.counts,
        }
    )
    return graph


__all__ = [
    "EdgeKind",
    "GraphEdge",
    "GraphNode",
    "NodeKind",
    "PhysicalSystemGraph",
    "build_system_graph",
]
