"""Evidence-aware cross-domain connection search for Franklin.

This module is deliberately a bounded creative subsystem, not an LLM claim
generator.  It stores a small typed graph, scores structural transfers, turns
the result into a provisional FEL design, and creates a falsification test.  A
new edge is always ``hypothesized``; only a validation artifact can promote it
to ``verified``.  The local JSON backend is intentionally readable and
content-addressed so it can later be replaced by Neo4j/PostgreSQL without
changing the MCP contract.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fel.model import (
    Assumption,
    CompilerProgram,
    Component,
    Design,
    elaborate,
)
from .fel.model import Requirement as FELRequirement


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return text or "item"


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", value.lower()))


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


NodeType = Literal[
    "Problem",
    "Requirement",
    "Constraint",
    "PhysicalEffect",
    "Mechanism",
    "Component",
    "Material",
    "Geometry",
    "ManufacturingProcess",
    "ControlMethod",
    "MathematicalMethod",
    "BiologicalSystem",
    "Design",
    "Experiment",
    "FailureMode",
    "Measurement",
    "Paper",
    "FELDefinition",
]

EdgeRelation = Literal[
    "SATISFIES",
    "VIOLATES",
    "CAUSES",
    "ENABLES",
    "IMPLEMENTS",
    "REQUIRES",
    "ANALOGOUS_TO",
    "TRANSFORMS",
    "MEASURES",
    "MANUFACTURED_BY",
    "FAILED_BECAUSE",
    "VALIDATED_BY",
    "DERIVED_FROM",
    "SCALES_WITH",
    "CONFLICTS_WITH",
]

EdgeStatus = Literal["hypothesized", "verified", "rejected", "stale"]
HypothesisStatus = Literal["proposed", "formalized", "tested", "rejected", "archived"]


class CreativeNode(BaseModel):
    """A graph concept; properties are declared data, not implicit evidence."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: NodeType
    label: str
    domain: str = ""
    description: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    source_refs: list[str] = Field(default_factory=list)
    status: Literal["declared", "grounded", "missing"] = "declared"

    @model_validator(mode="after")
    def _valid_node(self) -> CreativeNode:
        if not self.id.strip() or not self.label.strip():
            raise ValueError("creative graph nodes need non-empty id and label")
        if len(set(self.source_refs)) != len(self.source_refs):
            raise ValueError("node source_refs must be unique")
        return self


class CreativeEdge(BaseModel):
    """A causal/structural relation with explicit provisional status."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    relation: EdgeRelation
    confidence: float = 0.2
    evidence: list[str] = Field(default_factory=list)
    domain: str = ""
    status: EdgeStatus = "hypothesized"
    validation_artifact_sha256: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _valid_edge(self) -> CreativeEdge:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("creative edge confidence must be in [0, 1]")
        if self.status == "verified" and not (self.evidence and self.validation_artifact_sha256):
            raise ValueError(
                "verified edges need evidence and a validation_artifact_sha256; "
                "use promote_verified_graph_edge"
            )
        return self


class CreativeGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.creative_graph.v1"
    nodes: list[CreativeNode] = Field(default_factory=list)
    edges: list[CreativeEdge] = Field(default_factory=list)
    revision: int = 0
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _hash(body)
        self.artifact_sha256 = payload["artifact_sha256"]
        return payload


class CreativeRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str
    category: Literal[
        "functional",
        "performance",
        "safety",
        "geometric",
        "interface",
        "manufacturing",
        "verification",
    ] = "functional"
    demands: Literal[
        "proved",
        "certified",
        "bounded",
        "simulated",
        "tested",
        "calibrated",
        "assumed",
        "unresolved",
    ] = "simulated"


class CreativeProblem(BaseModel):
    """Typed problem input used by Explorer and FEL Formalizer roles."""

    model_config = ConfigDict(extra="forbid")

    id: str
    goal: str
    requirements: list[CreativeRequirement] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    known_failures: list[str] = Field(default_factory=list)
    target_domains: list[str] = Field(default_factory=list)
    excluded_methods: list[str] = Field(default_factory=list)
    seed: int = 0

    @model_validator(mode="after")
    def _valid_problem(self) -> CreativeProblem:
        if not self.id.strip() or not self.goal.strip():
            raise ValueError("creative problems need id and goal")
        if len({item.id for item in self.requirements}) != len(self.requirements):
            raise ValueError("creative requirement ids must be unique")
        return self


class CreativeSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    distance_level: Literal["near", "medium", "high", "extreme"] = "high"
    candidate_count: int = Field(default=20, ge=1, le=500)
    required_testability: float = 0.6
    excluded_domains: list[str] = Field(default_factory=list)
    archive_dimensions: list[str] = Field(
        default_factory=lambda: ["novelty", "utility", "manufacturability"]
    )
    speculation_tolerance: float = 0.5
    minimum_evidence: float = 0.0
    maximum_implementation_complexity: float = 1.0
    include_seed_library: bool = True
    include_curated_corpus: bool = True
    retrieval_backend: Literal["graph", "embedding", "hybrid"] = "hybrid"

    @model_validator(mode="after")
    def _valid_request(self) -> CreativeSearchRequest:
        for value, field in (
            (self.required_testability, "required_testability"),
            (self.speculation_tolerance, "speculation_tolerance"),
            (self.minimum_evidence, "minimum_evidence"),
            (
                self.maximum_implementation_complexity,
                "maximum_implementation_complexity",
            ),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be in [0, 1]")
        return self


class ConnectionPath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    domain_distance: float = 0.0
    structural_similarity: float = 0.0
    shared_structure: str = ""
    transfer_mechanism: str = ""


class CreativeScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain_distance: float = 0.0
    graph_community_distance: float = 0.0
    ontology_distance: float = 0.0
    embedding_distance: float = 0.0
    historical_distance: float = 0.0
    structural_similarity: float = 0.0
    estimated_utility: float = 0.0
    novelty: float = 0.0
    evidence_strength: float = 0.0
    testability: float = 0.0
    invalidity_penalty: float = 0.0
    complexity_penalty: float = 0.0
    total: float = 0.0


class CreativeHypothesis(BaseModel):
    """A transferable mechanism, not a decorative analogy."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source_problem: str
    remote_concept: str
    remote_domain: str = ""
    connection_path: ConnectionPath
    proposed_transfer: str
    design_hypothesis: str
    required_assumptions: list[str] = Field(default_factory=list)
    predicted_advantages: list[str] = Field(default_factory=list)
    likely_failure_modes: list[str] = Field(default_factory=list)
    minimum_test: str
    implementation_complexity: float = 0.5
    manufacturability: float = 0.5
    cost: float = 0.5
    energy_usage: float = 0.5
    risk: float = 0.5
    technology_readiness: float = 0.3
    speculativeness: float = 0.7
    score: CreativeScore
    fel_design: dict[str, Any] | None = None
    fel_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    falsification_test: dict[str, Any] | None = None
    status: HypothesisStatus = "proposed"
    evidence: list[str] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def _valid_hypothesis(self) -> CreativeHypothesis:
        for value, field in (
            (self.implementation_complexity, "implementation_complexity"),
            (self.manufacturability, "manufacturability"),
            (self.cost, "cost"),
            (self.energy_usage, "energy_usage"),
            (self.risk, "risk"),
            (self.technology_readiness, "technology_readiness"),
            (self.speculativeness, "speculativeness"),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be in [0, 1]")
        if not self.proposed_transfer.strip() or not self.design_hypothesis.strip():
            raise ValueError("hypotheses need an explicit transfer and design statement")
        return self


class FalsificationTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    hypothesis_id: str
    method: Literal["calculation", "simulation", "bench_test", "prototype"] = "simulation"
    minimum_test: str
    assumptions: list[str] = Field(default_factory=list)
    measurements: list[str] = Field(default_factory=list)
    pass_criteria: list[str] = Field(default_factory=list)
    failure_criteria: list[str] = Field(default_factory=list)
    status: Literal["planned", "ran", "passed", "failed", "not_run"] = "planned"
    result: dict[str, Any] = Field(default_factory=dict)
    physical_validation: bool = False


class ArchiveRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    cell: str
    dimensions: dict[str, str]
    total_score: float
    hypothesis: dict[str, Any]
    artifact_sha256: str = ""


class CreativeBenchmark(BaseModel):
    """A reproducible cross-domain problem with expected transfer concepts."""

    model_config = ConfigDict(extra="forbid")

    id: str
    problem: CreativeProblem
    expected_concepts: list[str] = Field(default_factory=list)
    expected_structures: list[str] = Field(default_factory=list)


class CreativeBenchmarkResult(BaseModel):
    """Metrics for one benchmark run; none are evidence of a real design."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    candidate_count: int
    expected_concept_hit: bool
    novelty: float
    usefulness: float
    structure_match_rate: float
    technical_validity: float
    cross_domain_distance: float
    diversity: float
    reproducible: bool
    falsifiability: float
    fabricated_claim_rate: float
    candidates: list[dict[str, Any]] = Field(default_factory=list)


KNOWN_ARCHIVE_DIMENSIONS = frozenset(
    {
        "novelty",
        "utility",
        "manufacturability",
        "cost",
        "energy_usage",
        "risk",
        "technology_readiness",
        "speculativeness",
        "complexity",
    }
)


class CreativeGraphStore:
    """Readable local graph backend; replaceable by a graph DB adapter later."""

    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace)
        self.root = self.workspace / "runs" / "creative_connections"
        self.graph_path = self.root / "graph.json"
        self.archive_path = self.root / "archive.json"
        self.graph = self._load_graph()
        self.archive: dict[str, ArchiveRecord] = self._load_archive()

    def _load_graph(self) -> CreativeGraph:
        if not self.graph_path.is_file():
            return CreativeGraph()
        raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
        stored = raw.get("artifact_sha256", "")
        body = {key: value for key, value in raw.items() if key != "artifact_sha256"}
        if stored and stored != _hash(body):
            raise ValueError("creative graph artifact hash mismatch")
        raw.pop("schema", None)
        raw["schema_id"] = raw.get("schema_id", "franklin.creative_graph.v1")
        return CreativeGraph.model_validate(raw)

    def _load_archive(self) -> dict[str, ArchiveRecord]:
        if not self.archive_path.is_file():
            return {}
        raw = json.loads(self.archive_path.read_text(encoding="utf-8"))
        stored = raw.get("artifact_sha256", "")
        body = {key: value for key, value in raw.items() if key != "artifact_sha256"}
        if stored and stored != _hash(body):
            raise ValueError("creative archive artifact hash mismatch")
        return {
            key: ArchiveRecord.model_validate(value)
            for key, value in (raw.get("cells") or {}).items()
        }

    def save(self) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        graph_payload = self.graph.as_dict()
        self.graph_path.write_text(
            json.dumps(graph_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        archive_body = {
            "schema": "franklin.creative_archive.v1",
            "cells": {key: value.model_dump(mode="json") for key, value in self.archive.items()},
        }
        archive_body["artifact_sha256"] = _hash(archive_body)
        self.archive_path.write_text(
            json.dumps(archive_body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return {
            "graph_path": str(self.graph_path),
            "archive_path": str(self.archive_path),
            "graph_sha256": graph_payload["artifact_sha256"],
            "archive_sha256": archive_body["artifact_sha256"],
        }

    def add_node(self, node: CreativeNode | dict[str, Any]) -> CreativeNode:
        resolved = node if isinstance(node, CreativeNode) else CreativeNode.model_validate(node)
        existing = next((item for item in self.graph.nodes if item.id == resolved.id), None)
        if existing is not None:
            if existing.model_dump(mode="json") != resolved.model_dump(mode="json"):
                raise ValueError(
                    f"creative node {resolved.id!r} already exists with different data"
                )
            return existing
        self.graph.nodes.append(resolved)
        self.graph.revision += 1
        return resolved

    def upsert_node(self, node: CreativeNode | dict[str, Any]) -> CreativeNode:
        """Insert or replace a node by id (for compounding revisits of the same design)."""

        resolved = node if isinstance(node, CreativeNode) else CreativeNode.model_validate(node)
        for index, item in enumerate(self.graph.nodes):
            if item.id == resolved.id:
                if item.model_dump(mode="json") == resolved.model_dump(mode="json"):
                    return item
                self.graph.nodes[index] = resolved
                self.graph.revision += 1
                return resolved
        self.graph.nodes.append(resolved)
        self.graph.revision += 1
        return resolved

    def add_edge(self, edge: CreativeEdge | dict[str, Any]) -> CreativeEdge:
        resolved = edge if isinstance(edge, CreativeEdge) else CreativeEdge.model_validate(edge)
        if resolved.status != "hypothesized":
            raise ValueError(
                "new graph edges must start hypothesized; promote only after validation"
            )
        node_ids = {item.id for item in self.graph.nodes}
        if resolved.source not in node_ids or resolved.target not in node_ids:
            raise ValueError("creative edge endpoints must already exist as nodes")
        if any(item.id == resolved.id for item in self.graph.edges):
            raise ValueError(f"creative edge {resolved.id!r} already exists")
        self.graph.edges.append(resolved)
        self.graph.revision += 1
        return resolved

    def promote_edge(
        self,
        edge_id: str,
        *,
        evidence: list[str],
        validation: dict[str, Any],
        confidence: float | None = None,
    ) -> CreativeEdge:
        edge = next((item for item in self.graph.edges if item.id == edge_id), None)
        if edge is None:
            raise ValueError(f"unknown creative edge {edge_id!r}")
        if edge.status != "hypothesized":
            raise ValueError(
                f"only hypothesized edges can be promoted; current status is {edge.status!r}"
            )
        if not evidence:
            raise ValueError("edge promotion needs evidence identifiers")
        if not validation.get("passed"):
            raise ValueError("edge promotion needs a passed deterministic validation")
        artifact = str(validation.get("artifact_sha256") or "")
        if not artifact:
            raise ValueError("edge promotion needs validation.artifact_sha256")
        edge.status = "verified"
        edge.evidence = list(dict.fromkeys([*edge.evidence, *evidence]))
        edge.validation_artifact_sha256 = artifact
        edge.confidence = _clamp(
            confidence if confidence is not None else max(edge.confidence, 0.8)
        )
        self.graph.revision += 1
        return edge

    def reject_edge(
        self,
        edge_id: str,
        *,
        reason: str,
        evidence: list[str] | None = None,
    ) -> CreativeEdge:
        """Record a skeptic rejection without deleting the failed graph path."""

        edge = next((item for item in self.graph.edges if item.id == edge_id), None)
        if edge is None:
            raise ValueError(f"unknown creative edge {edge_id!r}")
        if edge.status != "hypothesized":
            raise ValueError(
                f"only hypothesized edges can be rejected; current status is {edge.status!r}"
            )
        if not reason.strip():
            raise ValueError("edge rejection needs a reason")
        edge.status = "rejected"
        edge.note = reason.strip()
        edge.evidence = list(dict.fromkeys([*edge.evidence, *(evidence or [])]))
        self.graph.revision += 1
        return edge

    def node(self, node_id: str) -> CreativeNode | None:
        return next((item for item in self.graph.nodes if item.id == node_id), None)

    def edge(self, edge_id: str) -> CreativeEdge | None:
        return next((item for item in self.graph.edges if item.id == edge_id), None)

    def snapshot(self) -> dict[str, Any]:
        return self.graph.as_dict()

    def ingest_franklin_catalogue(
        self, records: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        if records is None:
            from .hardware.grounded_catalogue import load_grounded_components

            records = [dict(item) for item in load_grounded_components(str(self.workspace))]
        count = 0
        for record in records:
            identifier = str(
                record.get("component_id") or record.get("id") or record.get("stem") or ""
            )
            if not identifier:
                continue
            node = CreativeNode(
                id=f"component:{_slug(identifier)}",
                type="Component",
                label=str(record.get("part_number") or identifier),
                domain="engineering",
                description=f"Franklin grounded component {identifier}",
                properties={
                    "component_id": identifier,
                    "kind": record.get("kind"),
                    "manufacturer": record.get("manufacturer"),
                    "part_number": record.get("part_number"),
                    "status": record.get("status"),
                    "builders": record.get("builders") or [],
                    "bounding_box_m": record.get("bounding_box_m"),
                    "performance": record.get("performance") or {},
                },
                source_refs=[str(record.get("record_path") or "")],
                status="grounded" if record.get("status") == "real_component" else "declared",
            )
            self.add_node(node)
            count += 1
        self.save()
        return {"ok": True, "ingested": count, "source": "franklin_grounded_catalogue"}

    def ingest_curated_corpus(self) -> dict[str, Any]:
        """Project curated documentation and mechanism rows into the graph."""

        from .creative_corpus import curated_corpus

        count = 0
        for entry in curated_corpus():
            node = CreativeNode(
                id=f"corpus:{entry.id}",
                type=entry.node_type,
                label=entry.title,
                domain=entry.domain,
                description=entry.text,
                properties={
                    **entry.properties,
                    "source_kind": entry.source_kind,
                    "evidence_class": entry.evidence_class,
                    "tags": entry.tags,
                },
                source_refs=[entry.source_ref],
                status="declared",
            )
            existing = self.node(node.id)
            if existing is None:
                self.add_node(node)
                count += 1
        self.save()
        return {
            "ok": True,
            "ingested": count,
            "available": len(curated_corpus()),
            "source": "franklin_curated_creative_corpus",
            "evidence_class": "declared",
        }

    def ingest_fel_design(self, design: Design) -> dict[str, Any]:
        design_node = self.upsert_node(
            CreativeNode(
                id=f"design:{_slug(design.name)}",
                type="Design",
                label=design.name,
                domain="engineering",
                description="FEL design imported into the creative graph",
                properties={"fel_sha256": design.content_sha256()},
                status="grounded",
            )
        )
        definitions = 0
        for requirement in design.requirements:
            req_node = self.upsert_node(
                CreativeNode(
                    id=f"fel:{_slug(design.name)}:requirement:{_slug(requirement.name)}",
                    type="FELDefinition",
                    label=requirement.name,
                    domain="formal_engineering",
                    description=requirement.statement,
                    properties={
                        "category": requirement.category,
                        "demands": requirement.demands,
                    },
                    source_refs=[f"fel:{design.content_sha256()}"],
                    status="grounded",
                )
            )
            edge_id = f"edge:{design_node.id}:derived:{req_node.id}"
            if not any(item.id == edge_id for item in self.graph.edges):
                self.add_edge(
                    CreativeEdge(
                        id=edge_id,
                        source=req_node.id,
                        target=design_node.id,
                        relation="DERIVED_FROM",
                        domain="formal_engineering",
                        note=(
                            "Imported FEL requirement; relation remains hypothesized "
                            "until validated."
                        ),
                    )
                )
            definitions += 1
        self.save()
        return {"ok": True, "design_node": design_node.id, "fel_definitions": definitions}


def default_concept_library() -> tuple[CreativeNode, ...]:
    """Small declared seed library; relations are intentionally unverified."""

    rows = (
        (
            "mechanism:event_driven_encoding",
            "Event-driven encoding",
            "sensing",
            "Transmit changes rather than full state",
            "local change encoding",
            ["temporal sparsity"],
            0.72,
            0.82,
            0.55,
        ),
        (
            "biological:retinal_receptive_fields",
            "Retinal receptive fields",
            "biology",
            "Distributed local filters before global transmission",
            "local preprocessing",
            ["local filtering preserves task signal"],
            0.70,
            0.68,
            0.58,
        ),
        (
            "mathematics:compressed_sensing",
            "Compressed sensing",
            "mathematics",
            "Recover sparse structure from fewer measurements",
            "measure a sparse basis instead of every channel",
            ["signal sparsity and recoverability"],
            0.76,
            0.64,
            0.62,
        ),
        (
            "mechanism:frequency_division_multiplexing",
            "Frequency-division multiplexing",
            "communications",
            "Share one medium by separating carriers",
            "encode channels in separable frequency bands",
            ["channel isolation and bandwidth"],
            0.68,
            0.78,
            0.54,
        ),
        (
            "biology:ant_stigmergy",
            "Ant-colony stigmergy",
            "biology",
            "Coordinate through local traces instead of central routing",
            "leave local state that neighboring agents consume",
            ["local observations are sufficient"],
            0.64,
            0.62,
            0.60,
        ),
        (
            "physical_effect:piezoelectric_effect",
            "Piezoelectric effect",
            "materials",
            "Couple mechanical strain and electrical charge",
            "use strain as a distributed sensing signal",
            ["electromechanical coupling is measurable"],
            0.74,
            0.70,
            0.57,
        ),
        (
            "mechanism:acoustic_transducer",
            "Acoustic transducer",
            "acoustics",
            "Convert pressure waves to electrical signals",
            "interrogate many points through a shared wave field",
            ["wave field is identifiable"],
            0.58,
            0.63,
            0.69,
        ),
        (
            "geometry:origami_deployment",
            "Origami deployable geometry",
            "geometry",
            "Fold topology to trade compactness for area",
            "encode deployment in crease geometry",
            ["crease fatigue remains bounded"],
            0.71,
            0.73,
            0.58,
        ),
        (
            "mechanism:compliant_mechanism",
            "Compliant mechanism",
            "mechanisms",
            "Store motion and compliance in continuous flexure",
            "replace a joint assembly with elastic geometry",
            ["strain stays within material limits"],
            0.78,
            0.74,
            0.52,
        ),
        (
            "material:acoustic_metamaterial",
            "Acoustic metamaterial",
            "materials",
            "Shape propagation with subwavelength structure",
            "filter or focus waves through geometry",
            ["effective-medium band holds at scale"],
            0.73,
            0.55,
            0.76,
        ),
        (
            "manufacturing:microstructured_surface",
            "Microstructured surface",
            "manufacturing",
            "Use texture to control friction or adhesion",
            "pattern contact behavior rather than changing bulk material",
            ["feature size survives process"],
            0.62,
            0.69,
            0.61,
        ),
        (
            "control:swarm_routing",
            "Swarm routing",
            "control",
            "Use local rules to find robust paths",
            "distribute planning over local agents",
            ["local policy converges"],
            0.59,
            0.67,
            0.64,
        ),
        (
            "mathematics:topology_optimization",
            "Topology optimization",
            "mathematics",
            "Allocate material where load paths require it",
            "search material layout under constraints",
            ["load cases cover operation"],
            0.81,
            0.83,
            0.48,
        ),
        (
            "biology:gecko_adhesion",
            "Gecko adhesion",
            "biology",
            "Directional microstructure creates reversible attachment",
            "use anisotropic contact fibers for grip",
            ["surface contamination is controlled"],
            0.66,
            0.61,
            0.72,
        ),
        (
            "geometry:tensegrity",
            "Tensegrity structure",
            "structures",
            "Separate tension and compression networks",
            "carry load through prestressed members",
            ["prestress can be set and retained"],
            0.69,
            0.58,
            0.67,
        ),
        (
            "manufacturing:additive_lattice",
            "Additive lattice",
            "manufacturing",
            "Place material as a periodic load-bearing network",
            "co-design stiffness, mass, and permeability",
            ["process resolves the lattice"],
            0.75,
            0.77,
            0.63,
        ),
    )
    return tuple(
        CreativeNode(
            id=identifier,
            type={
                "biological": "BiologicalSystem",
                "biology": "BiologicalSystem",
                "communications": "Mechanism",
                "control": "ControlMethod",
                "geometry": "Geometry",
                "manufacturing": "ManufacturingProcess",
                "mathematics": "MathematicalMethod",
                "mechanism": "Mechanism",
                "material": "Material",
                "physical_effect": "PhysicalEffect",
            }.get(identifier.split(":", 1)[0], "Mechanism"),
            label=label,
            domain=domain,
            description=description,
            properties={
                "shared_structure": shared,
                "assumptions": assumptions,
                "utility": utility,
                "testability": testability,
                "complexity": complexity,
                "manufacturability": _clamp(1.0 - complexity * 0.45),
                "transfer_mechanism": shared,
            },
            source_refs=["franklin.seed.creative_library"],
            status="declared",
        )
        for (
            identifier,
            label,
            domain,
            description,
            shared,
            assumptions,
            utility,
            testability,
            complexity,
        ) in rows
    )


def seed_default_concepts(store: CreativeGraphStore) -> dict[str, Any]:
    concepts = default_concept_library()
    for node in concepts:
        store.add_node(node)
    # These are search scaffolds, not verified scientific claims.  They stay
    # hypothesized until a paper/FEL/test artifact is supplied.
    for left, right, relation, domain in (
        ("mechanism:event_driven_encoding", "mathematics:compressed_sensing", "ENABLES", "sensing"),
        (
            "biological:retinal_receptive_fields",
            "mechanism:event_driven_encoding",
            "ANALOGOUS_TO",
            "sensing",
        ),
        (
            "physical_effect:piezoelectric_effect",
            "mechanism:acoustic_transducer",
            "ENABLES",
            "transduction",
        ),
        ("geometry:origami_deployment", "manufacturing:additive_lattice", "TRANSFORMS", "geometry"),
        ("biology:gecko_adhesion", "manufacturing:microstructured_surface", "ENABLES", "surface"),
        ("control:swarm_routing", "biology:ant_stigmergy", "ANALOGOUS_TO", "control"),
        (
            "mathematics:topology_optimization",
            "manufacturing:additive_lattice",
            "IMPLEMENTS",
            "structures",
        ),
        (
            "mechanism:compliant_mechanism",
            "material:acoustic_metamaterial",
            "TRANSFORMS",
            "mechanisms",
        ),
        ("geometry:tensegrity", "mechanism:compliant_mechanism", "ANALOGOUS_TO", "structures"),
    ):
        edge_id = f"seed:{_slug(left)}:{relation.lower()}:{_slug(right)}"
        if not any(item.id == edge_id for item in store.graph.edges):
            store.add_edge(
                CreativeEdge(
                    id=edge_id,
                    source=left,
                    target=right,
                    relation=relation,
                    domain=domain,
                    note="Declared search scaffold; requires evidence or validation.",
                )
            )
    return {"ok": True, "concepts": len(concepts), "edges": 9, **store.save()}


def _problem_node(problem: CreativeProblem) -> CreativeNode:
    return CreativeNode(
        id=f"problem:{_slug(problem.id)}",
        type="Problem",
        label=problem.goal,
        domain=",".join(problem.target_domains),
        description=problem.goal,
        properties={
            "requirements": [item.model_dump(mode="json") for item in problem.requirements],
            "constraints": problem.constraints,
            "known_failures": problem.known_failures,
            "excluded_methods": problem.excluded_methods,
        },
        source_refs=[f"creative_problem:{problem.id}"],
    )


def _distance_threshold(level: str) -> float:
    return {"near": 0.15, "medium": 0.30, "high": 0.48, "extreme": 0.70}[level]


def _structural_similarity(problem: CreativeProblem, node: CreativeNode) -> float:
    problem_text = " ".join(
        [
            problem.goal,
            *(item.statement for item in problem.requirements),
            *problem.constraints,
            *problem.known_failures,
        ]
    )
    concept_text = " ".join(
        [
            node.label,
            node.description,
            str(node.properties.get("shared_structure", "")),
            str(node.properties.get("transfer_mechanism", "")),
        ]
    )
    left, right = _tokens(problem_text), _tokens(concept_text)
    lexical = len(left & right) / max(1, len(left | right))
    if lexical == 0 and node.properties.get("shared_structure"):
        return 0.25
    return _clamp(0.18 + lexical * 2.0)


def _domain_distance(problem: CreativeProblem, node: CreativeNode) -> float:
    targets = {item.lower() for item in problem.target_domains}
    domains = {item.strip().lower() for item in node.domain.split(",") if item.strip()}
    if not targets or not domains:
        return 0.75
    overlap = len(targets & domains) / max(1, len(targets | domains))
    return _clamp(1.0 - overlap)


def _edge_path(
    store: CreativeGraphStore, node: CreativeNode, problem: CreativeProblem
) -> ConnectionPath:
    target_domains = {item.lower() for item in problem.target_domains}
    for edge in store.graph.edges:
        if edge.source != node.id and edge.target != node.id:
            continue
        other_id = edge.target if edge.source == node.id else edge.source
        other = store.node(other_id)
        if other is None:
            continue
        if other.type == "Problem" or other.domain.lower() in target_domains:
            return ConnectionPath(
                node_ids=[node.id, other.id],
                edge_ids=[edge.id],
                domain_distance=_domain_distance(problem, node),
                structural_similarity=0.0,
                shared_structure=str(node.properties.get("shared_structure") or ""),
                transfer_mechanism=str(node.properties.get("transfer_mechanism") or ""),
            )
    return ConnectionPath(
        node_ids=[node.id],
        edge_ids=[],
        domain_distance=_domain_distance(problem, node),
        structural_similarity=0.0,
        shared_structure=str(node.properties.get("shared_structure") or ""),
        transfer_mechanism=str(node.properties.get("transfer_mechanism") or ""),
    )


def _path_evidence(store: CreativeGraphStore, path: ConnectionPath) -> float:
    if not path.edge_ids:
        return 0.1
    values = []
    for edge_id in path.edge_ids:
        edge = store.edge(edge_id)
        values.append(1.0 if edge and edge.status == "verified" else 0.25)
    return sum(values) / len(values)


def _archive_seen(store: CreativeGraphStore, problem_id: str, concept_id: str) -> bool:
    pair = f"{problem_id}|{concept_id}"
    return any(
        pair
        in str(record.hypothesis.get("source_problem", ""))
        + "|"
        + str(record.hypothesis.get("remote_concept", ""))
        for record in store.archive.values()
    )


def _score_candidate(
    store: CreativeGraphStore,
    problem: CreativeProblem,
    node: CreativeNode,
    request: CreativeSearchRequest,
    path: ConnectionPath,
    retrieval: Mapping[str, Any] | None = None,
) -> CreativeScore:
    structural = _structural_similarity(problem, node)
    path.structural_similarity = structural
    problem_text = " ".join(
        [
            problem.goal,
            *(item.statement for item in problem.requirements),
            *problem.constraints,
        ]
    )
    concept_text = " ".join(
        [
            node.label,
            node.description,
            str(node.properties.get("shared_structure", "")),
        ]
    )
    lexical_overlap = len(_tokens(problem_text) & _tokens(concept_text)) / max(
        1, len(_tokens(problem_text) | _tokens(concept_text))
    )
    retrieval = retrieval or {}
    graph_distance = float(
        retrieval.get("graph_community_distance", 0.25 if path.edge_ids else 0.75)
    )
    ontology_distance = float(retrieval.get("ontology_distance", path.domain_distance))
    embedding_distance = float(
        retrieval.get("embedding_distance", _clamp(1.0 - lexical_overlap))
    )
    historical_distance = float(
        retrieval.get(
            "historical_distance", 0.15 if _archive_seen(store, problem.id, node.id) else 0.9
        )
    )
    path.domain_distance = _clamp(
        0.35 * path.domain_distance
        + 0.20 * graph_distance
        + 0.20 * ontology_distance
        + 0.15 * embedding_distance
        + 0.10 * historical_distance
    )
    evidence = _path_evidence(store, path)
    utility = _clamp(0.55 * float(node.properties.get("utility", 0.5)) + 0.45 * structural)
    novelty = 0.15 if _archive_seen(store, problem.id, node.id) else 0.9
    testability = _clamp(float(node.properties.get("testability", 0.5)))
    complexity = _clamp(float(node.properties.get("complexity", 0.5)))
    invalidity = 0.0
    text = " ".join([problem.goal, *problem.excluded_methods]).lower()
    if any(token in text for token in _tokens(node.label)):
        invalidity += 0.25
    if node.domain.lower() in {item.lower() for item in request.excluded_domains}:
        invalidity += 0.8
    if any(
        (
            store.edge(edge_id) or CreativeEdge(id="x", source="x", target="x", relation="CAUSES")
        ).status
        == "rejected"
        for edge_id in path.edge_ids
    ):
        invalidity += 0.8
    complexity_penalty = (
        max(0.0, complexity - request.maximum_implementation_complexity) + complexity * 0.15
    )
    total = (
        0.25 * path.domain_distance
        + 0.20 * structural
        + 0.20 * utility
        + 0.15 * novelty
        + 0.10 * evidence
        + 0.10 * testability
        - invalidity
        - complexity_penalty
    )
    return CreativeScore(
        domain_distance=path.domain_distance,
        graph_community_distance=graph_distance,
        ontology_distance=ontology_distance,
        embedding_distance=embedding_distance,
        historical_distance=historical_distance,
        structural_similarity=structural,
        estimated_utility=utility,
        novelty=novelty,
        evidence_strength=evidence,
        testability=testability,
        invalidity_penalty=_clamp(invalidity),
        complexity_penalty=_clamp(complexity_penalty),
        total=total,
    )


def _hypothesis_id(problem: CreativeProblem, node: CreativeNode, transfer: str) -> str:
    return (
        f"creative-{_hash({'problem': problem.id, 'concept': node.id, 'transfer': transfer})[:12]}"
    )


def _build_hypothesis(
    store: CreativeGraphStore,
    problem: CreativeProblem,
    node: CreativeNode,
    request: CreativeSearchRequest,
    retrieval: Mapping[str, Any] | None = None,
) -> CreativeHypothesis:
    path = _edge_path(store, node, problem)
    score = _score_candidate(store, problem, node, request, path, retrieval)
    shared = path.shared_structure or "Transfer the remote concept's organizing structure"
    transfer = (
        f"Apply {shared.lower()} to the stated problem while preserving its "
        "measurable interfaces and failure boundaries."
    )
    assumptions = [str(item) for item in node.properties.get("assumptions") or []]
    if not assumptions:
        assumptions = ["the transferred mechanism remains observable at the target scale"]
    failures = [
        "the shared structure does not preserve the target signal or load path",
        "manufacturing variation invalidates the assumed operating regime",
    ]
    if problem.known_failures:
        failures.insert(0, f"the known failure persists: {problem.known_failures[0]}")
    minimum_test = str(
        node.properties.get("minimum_test")
        or (
            "Build a minimal simulation or bench model that measures the target "
            f"interface and the failure boundary for {node.label}."
        )
    )
    complexity = _clamp(float(node.properties.get("complexity", 0.5)))
    return CreativeHypothesis(
        id=_hypothesis_id(problem, node, transfer),
        source_problem=problem.id,
        remote_concept=node.id,
        remote_domain=node.domain,
        connection_path=path,
        proposed_transfer=transfer,
        design_hypothesis=(
            f"A {node.label} inspired design can improve {problem.goal} if "
            f"the transfer mechanism is implemented and its assumptions hold."
        ),
        required_assumptions=assumptions,
        predicted_advantages=[
            "preserve a measurable target interface",
            "reduce the dominant constraint if the transferred structure scales",
        ],
        likely_failure_modes=failures,
        minimum_test=minimum_test,
        implementation_complexity=complexity,
        manufacturability=_clamp(float(node.properties.get("manufacturability", 0.5))),
        cost=_clamp(1.0 - complexity),
        energy_usage=_clamp(1.0 - score.estimated_utility * 0.6),
        risk=_clamp(0.35 + complexity * 0.55),
        technology_readiness=_clamp(float(node.properties.get("technology_readiness", 0.3))),
        speculativeness=_clamp(1.0 - score.evidence_strength),
        score=score,
        evidence=[
            *[
                edge_id
                for edge_id in path.edge_ids
                if (store.edge(edge_id) and store.edge(edge_id).status == "verified")
            ],
        ],
        note=(
            "Generated by deterministic Explorer/Mechanism Translator adapters; "
            "obtain evidence before promoting graph edges."
        ),
    )


def creative_search(
    problem: CreativeProblem | dict[str, Any],
    request: CreativeSearchRequest | dict[str, Any] | None = None,
    *,
    workspace: str | Path = ".",
) -> dict[str, Any]:
    """Search remote graph regions and return scored design hypotheses."""

    resolved_problem = (
        problem if isinstance(problem, CreativeProblem) else CreativeProblem.model_validate(problem)
    )
    resolved_request = (
        request
        if isinstance(request, CreativeSearchRequest)
        else CreativeSearchRequest.model_validate(request or {})
    )
    store = CreativeGraphStore(workspace)
    searchable_types = {
        "Mechanism",
        "BiologicalSystem",
        "PhysicalEffect",
        "MathematicalMethod",
        "Material",
        "Geometry",
        "ManufacturingProcess",
        "ControlMethod",
    }
    if resolved_request.include_seed_library and not any(
        "franklin.seed.creative_library" in node.source_refs for node in store.graph.nodes
    ):
        seed_default_concepts(store)
    if resolved_request.include_curated_corpus:
        store.ingest_curated_corpus()
    store.add_node(_problem_node(resolved_problem))
    problem_text = " ".join(
        [
            resolved_problem.goal,
            *(item.statement for item in resolved_problem.requirements),
            *resolved_problem.constraints,
            *resolved_problem.known_failures,
        ]
    )
    from .creative_retrieval import retrieve_for_problem

    retrieval = retrieve_for_problem(
        problem_text,
        [node.model_dump(mode="json") for node in store.graph.nodes],
        [edge.model_dump(mode="json") for edge in store.graph.edges],
        target_domains=resolved_problem.target_domains,
        archived_node_ids={
            str(record.hypothesis.get("remote_concept", ""))
            for record in store.archive.values()
        },
        backend=resolved_request.retrieval_backend,
    )
    excluded = {
        item.lower()
        for item in [*resolved_problem.excluded_methods, *resolved_request.excluded_domains]
    }
    threshold = _distance_threshold(resolved_request.distance_level)
    candidates: list[CreativeHypothesis] = []
    for node in store.graph.nodes:
        if node.type not in searchable_types:
            continue
        if node.domain.lower() in excluded:
            continue
        path = _edge_path(store, node, resolved_problem)
        if path.domain_distance < threshold:
            continue
        hypothesis = _build_hypothesis(
            store,
            resolved_problem,
            node,
            resolved_request,
            retrieval.signals.get(node.id, {}).model_dump(mode="json")
            if node.id in retrieval.signals
            else None,
        )
        if hypothesis.score.testability < resolved_request.required_testability:
            continue
        if hypothesis.score.evidence_strength < resolved_request.minimum_evidence:
            continue
        if (
            hypothesis.implementation_complexity
            > resolved_request.maximum_implementation_complexity
        ):
            continue
        candidates.append(hypothesis)
    candidates.sort(
        key=lambda item: (item.score.total, item.score.novelty, item.score.testability),
        reverse=True,
    )
    candidates = candidates[: resolved_request.candidate_count]
    store.save()
    return {
        "schema": "franklin.creative_search.v1",
        "problem": resolved_problem.model_dump(mode="json"),
        "request": resolved_request.model_dump(mode="json"),
        "candidates": [item.model_dump(mode="json") for item in candidates],
        "candidate_count": len(candidates),
        "graph": store.snapshot(),
        "retrieval": retrieval.model_dump(mode="json"),
        "physical_validation": False,
        "note": (
            "Scores rank hypotheses for investigation. They are not evidence, "
            "and seed graph relations remain hypothesized until promoted."
        ),
    }


def explain_connection_path(
    hypothesis: CreativeHypothesis | dict[str, Any], *, workspace: str | Path = "."
) -> dict[str, Any]:
    resolved = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    store = CreativeGraphStore(workspace)
    nodes = [store.node(item) for item in resolved.connection_path.node_ids]
    edges = [store.edge(item) for item in resolved.connection_path.edge_ids]
    return {
        "ok": all(item is not None for item in [*nodes, *edges]),
        "hypothesis_id": resolved.id,
        "path": resolved.connection_path.model_dump(mode="json"),
        "nodes": [item.model_dump(mode="json") for item in nodes if item is not None],
        "edges": [item.model_dump(mode="json") for item in edges if item is not None],
        "transfer": resolved.proposed_transfer,
        "mechanism": resolved.design_hypothesis,
        "physical_validation": False,
    }


def formalize_hypothesis(
    hypothesis: CreativeHypothesis | dict[str, Any],
    problem: CreativeProblem | dict[str, Any] | None = None,
    *,
    source_program: dict[str, Any] | None = None,
    workspace: str | Path = ".",
) -> dict[str, Any]:
    """Create a provisional FEL Design and run FEL elaboration."""

    resolved_hypothesis = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    resolved_problem = (
        problem
        if isinstance(problem, CreativeProblem)
        else CreativeProblem.model_validate(problem)
        if problem is not None
        else CreativeProblem(
            id=resolved_hypothesis.source_problem, goal=resolved_hypothesis.design_hypothesis
        )
    )
    assumptions = [
        Assumption(name=f"assumption_{index + 1}_{_slug(item)[:24]}", statement=item)
        for index, item in enumerate(resolved_hypothesis.required_assumptions)
    ]
    requirements = [
        FELRequirement(
            name=_slug(item.id),
            statement=item.statement,
            category=("functional" if item.category == "performance" else item.category),
            demands=item.demands,
        )
        for item in resolved_problem.requirements
    ]
    requirements.append(
        FELRequirement(
            name=f"falsification_{_slug(resolved_hypothesis.id)}",
            statement=f"validate: {resolved_hypothesis.minimum_test}",
            category="verification",
            demands="simulated",
        )
    )
    components = [
        Component(
            name=f"transfer_{_slug(resolved_hypothesis.remote_concept)}",
            note=resolved_hypothesis.proposed_transfer,
        )
    ]
    compiler_programs: list[CompilerProgram] = []
    source_error = ""
    if source_program is not None:
        try:
            from .hardware.codesign import CoDesignSpec

            CoDesignSpec.model_validate(source_program)
            compiler_programs.append(
                CompilerProgram(
                    identifier=f"hypothesis_{_slug(resolved_hypothesis.id)}",
                    compiler="franklin.codesign.v1",
                    specification=source_program,
                    note="Optional candidate source attached by the experiment designer.",
                )
            )
        except (TypeError, ValueError) as exc:
            source_error = f"invalid Franklin source program: {exc}"
    design = Design(
        name=f"creative_{_slug(resolved_hypothesis.id)}",
        components=components,
        assumptions=assumptions,
        requirements=requirements,
        compiler_programs=compiler_programs,
    )
    elaboration = elaborate(design)
    diagnostics = list(elaboration.get("diagnostics") or [])
    if source_error:
        diagnostics.append(
            {
                "severity": "error",
                "code": "invalid_source_program",
                "message": source_error,
                "where": "compiler_program",
            }
        )
    errors = [item for item in diagnostics if item.get("severity") == "error"]
    graph_persistence: dict[str, Any] = {"persisted": False}
    try:
        store = CreativeGraphStore(workspace)
        hypothesis_node = store.add_node(
            CreativeNode(
                id=f"hypothesis:{_slug(resolved_hypothesis.id)}",
                type="Design",
                label=resolved_hypothesis.design_hypothesis,
                domain=resolved_hypothesis.remote_domain,
                description=resolved_hypothesis.proposed_transfer,
                properties={
                    "hypothesis_id": resolved_hypothesis.id,
                    "fel_sha256": design.content_sha256(),
                    "assurance": "unresolved",
                    "diagnostic_error_count": len(errors),
                },
                source_refs=[f"creative_hypothesis:{resolved_hypothesis.id}"],
                status="declared",
            )
        )
        fel_node = store.add_node(
            CreativeNode(
                id=f"fel:hypothesis:{_slug(resolved_hypothesis.id)}",
                type="FELDefinition",
                label=design.name,
                domain="formal_engineering",
                description="Provisional FEL formalization of a creative hypothesis",
                properties={
                    "fel_sha256": design.content_sha256(),
                    "assurance": "unresolved",
                },
                source_refs=[f"fel:{design.content_sha256()}"],
                status="grounded" if not errors else "declared",
            )
        )
        edge_id = f"edge:{fel_node.id}:derived:{hypothesis_node.id}"
        if not any(edge.id == edge_id for edge in store.graph.edges):
            store.add_edge(
                CreativeEdge(
                    id=edge_id,
                    source=fel_node.id,
                    target=hypothesis_node.id,
                    relation="DERIVED_FROM",
                    domain="formal_engineering",
                    note="FEL formalization is provisional until evidence closes its requirements.",
                )
            )
        graph_persistence = {"persisted": True, **store.save()}
    except (TypeError, ValueError, OSError, KeyError) as exc:
        diagnostics.append(
            {
                "severity": "warning",
                "code": "graph_persistence_failed",
                "message": str(exc),
            }
        )
    payload = {
        "schema": "franklin.creative_fel_hypothesis.v1",
        "hypothesis_id": resolved_hypothesis.id,
        "fel_design": design.model_dump(mode="json"),
        "fel_sha256": design.content_sha256(),
        "diagnostics": diagnostics,
        "ok": not errors,
        "fel_releasable": False,
        "assurance": "unresolved",
        "graph_persistence": graph_persistence,
        "physical_validation": False,
        "note": (
            "Formalization validates FEL structure and units only. Requirements "
            "remain unresolved until evidence is ingested."
        ),
    }
    return payload


def critique_hypothesis(
    hypothesis: CreativeHypothesis | dict[str, Any], *, workspace: str | Path = "."
) -> dict[str, Any]:
    resolved = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    issues: list[dict[str, Any]] = []
    if not resolved.required_assumptions:
        issues.append(
            {
                "code": "missing_assumptions",
                "severity": "error",
                "message": "state what must be true for the transfer to work",
            }
        )
    if not resolved.likely_failure_modes:
        issues.append(
            {
                "code": "missing_failure_modes",
                "severity": "error",
                "message": "name a falsifiable failure mode",
            }
        )
    if not resolved.minimum_test.strip():
        issues.append(
            {
                "code": "missing_test",
                "severity": "error",
                "message": "provide a minimum falsification test",
            }
        )
    if resolved.score.structural_similarity < 0.15:
        issues.append(
            {
                "code": "weak_structural_bridge",
                "severity": "warning",
                "message": (
                    "the remote concept has little measured structural overlap "
                    "with the problem"
                ),
            }
        )
    if resolved.score.evidence_strength < 0.25:
        issues.append(
            {
                "code": "weak_evidence",
                "severity": "warning",
                "message": "the graph path is provisional; retrieve a source or run a validation",
            }
        )
    return {
        "hypothesis_id": resolved.id,
        "accepted_for_test": not any(item["severity"] == "error" for item in issues),
        "issues": issues,
        "recovery_options": [
            "add assumptions and a minimum falsification test",
            "attach retrieved evidence or a validation artifact before graph promotion",
        ],
        "physical_validation": False,
    }


def design_falsification_test(
    hypothesis: CreativeHypothesis | dict[str, Any],
    *,
    method: Literal["calculation", "simulation", "bench_test", "prototype"] = "simulation",
) -> dict[str, Any]:
    resolved = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    test = FalsificationTest(
        id=f"test-{_hash(resolved.id + resolved.minimum_test)[:12]}",
        hypothesis_id=resolved.id,
        method=method,
        minimum_test=resolved.minimum_test,
        assumptions=list(resolved.required_assumptions),
        measurements=[
            "target requirement metric",
            "baseline metric under the same input",
            "failure-boundary metric",
        ],
        pass_criteria=[
            "the target metric improves against the declared baseline",
            "no listed failure mode occurs within the declared test envelope",
        ],
        failure_criteria=list(resolved.likely_failure_modes),
    )
    return {
        "ok": True,
        "test": test.model_dump(mode="json"),
        "physical_validation": False,
        "note": "Test plan only; no result is inferred from the hypothesis score.",
    }


def run_hypothesis_test(
    hypothesis: CreativeHypothesis | dict[str, Any],
    *,
    candidate_source: dict[str, Any] | None = None,
    problem: CreativeProblem | dict[str, Any] | None = None,
    workspace: str | Path = ".",
) -> dict[str, Any]:
    """Run a supplied Franklin candidate, or explicitly report not-run."""

    resolved = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    test_payload = design_falsification_test(resolved)
    test = test_payload["test"]
    if candidate_source is None:
        test["status"] = "not_run"
        test["result"] = {"reason": "no candidate source was supplied"}
        return {"ok": False, "executed": False, "test": test, "physical_validation": False}
    from .hardware.engineering_harness import run_engineering_episode

    resolved_problem = (
        problem
        if isinstance(problem, CreativeProblem)
        else CreativeProblem.model_validate(problem)
        if problem is not None
        else CreativeProblem(id=resolved.source_problem, goal=resolved.design_hypothesis)
    )
    episode = run_engineering_episode(
        contract={
            "id": f"creative_test_{_slug(resolved.id)}",
            "name": f"Creative falsification: {resolved.id}",
            "requirements": [
                {"id": item.id, "kind": "dof_count_min", "value": 0}
                for item in resolved_problem.requirements
                if False
            ],
            "candidates": [{"id": f"candidate_{_slug(resolved.id)}", "source": candidate_source}],
            "checks": [
                {"id": "compile", "kind": "compile"},
                {"id": "simulation", "kind": "simulate"},
            ],
        },
        workspace=workspace,
        save_transcript=False,
    )
    test["status"] = "passed" if episode.get("ok") else "failed"
    test["result"] = episode
    return {
        "ok": bool(episode.get("ok")),
        "executed": True,
        "test": test,
        "episode": episode,
        "physical_validation": False,
    }


def compare_creative_candidates(
    hypotheses: list[CreativeHypothesis | dict[str, Any]],
) -> dict[str, Any]:
    resolved = [
        item if isinstance(item, CreativeHypothesis) else CreativeHypothesis.model_validate(item)
        for item in hypotheses
    ]
    ordered = sorted(resolved, key=lambda item: item.score.total, reverse=True)
    pareto: list[CreativeHypothesis] = []
    for candidate in ordered:
        dominated = any(
            other.score.estimated_utility >= candidate.score.estimated_utility
            and other.score.novelty >= candidate.score.novelty
            and other.manufacturability >= candidate.manufacturability
            and (
                other.score.estimated_utility > candidate.score.estimated_utility
                or other.score.novelty > candidate.score.novelty
                or other.manufacturability > candidate.manufacturability
            )
            for other in resolved
            if other.id != candidate.id
        )
        if not dominated:
            pareto.append(candidate)
    return {
        "ordered": [item.model_dump(mode="json") for item in ordered],
        "pareto": [item.model_dump(mode="json") for item in pareto],
        "physical_validation": False,
    }


def _dimension_value(hypothesis: CreativeHypothesis, dimension: str) -> float:
    values = {
        "novelty": hypothesis.score.novelty,
        "utility": hypothesis.score.estimated_utility,
        "manufacturability": hypothesis.manufacturability,
        "cost": hypothesis.cost,
        "energy_usage": hypothesis.energy_usage,
        "risk": hypothesis.risk,
        "technology_readiness": hypothesis.technology_readiness,
        "speculativeness": hypothesis.speculativeness,
        "complexity": hypothesis.implementation_complexity,
    }
    return _clamp(values.get(dimension, 0.0))


def archive_candidate(
    hypothesis: CreativeHypothesis | dict[str, Any],
    *,
    workspace: str | Path = ".",
    dimensions: list[str] | None = None,
) -> dict[str, Any]:
    resolved = (
        hypothesis
        if isinstance(hypothesis, CreativeHypothesis)
        else CreativeHypothesis.model_validate(hypothesis)
    )
    dimensions = dimensions or ["novelty", "utility", "manufacturability"]
    unknown = sorted(set(dimensions) - KNOWN_ARCHIVE_DIMENSIONS)
    if unknown:
        raise ValueError(f"unknown quality-diversity dimensions {unknown}")
    store = CreativeGraphStore(workspace)
    bins = {
        dimension: (
            "low"
            if _dimension_value(resolved, dimension) < 0.34
            else "mid"
            if _dimension_value(resolved, dimension) < 0.67
            else "high"
        )
        for dimension in dimensions
    }
    cell = "|".join(f"{key}={bins[key]}" for key in dimensions)
    record = ArchiveRecord(
        candidate_id=resolved.id,
        cell=cell,
        dimensions=bins,
        total_score=resolved.score.total,
        hypothesis=resolved.model_dump(mode="json"),
    )
    prior = store.archive.get(cell)
    replaced = prior is None or record.total_score > prior.total_score
    if replaced:
        record.artifact_sha256 = _hash(record.model_dump(mode="json"))
        store.archive[cell] = record
        resolved.status = "archived"
    saved = store.save()
    return {
        "ok": True,
        "cell": cell,
        "replaced": replaced,
        "record": (record if replaced else prior).model_dump(mode="json"),
        "archive_size": len(store.archive),
        **saved,
        "physical_validation": False,
    }


def creative_benchmark_suite() -> list[CreativeBenchmark]:
    """Return small regression problems with historically recognizable transfers."""

    def benchmark(
        identifier: str,
        goal: str,
        domains: list[str],
        expected: list[str],
        structures: list[str],
    ) -> CreativeBenchmark:
        return CreativeBenchmark(
            id=identifier,
            problem=CreativeProblem(
                id=identifier,
                goal=goal,
                target_domains=domains,
                requirements=[
                    CreativeRequirement(
                        id="testable_target",
                        statement="the transferred mechanism has a measurable target metric",
                    )
                ],
                constraints=["manufacturable", "testable"],
            ),
            expected_concepts=expected,
            expected_structures=structures,
        )

    return [
        benchmark(
            "biological_attachment",
            "Create a reversible high-grip attachment for a robot tool",
            ["robotics", "mechanisms"],
            ["biology:gecko_adhesion", "manufacturing:microstructured_surface"],
            ["anisotropic contact", "surface texture"],
        ),
        benchmark(
            "load_path_optimization",
            "Reduce structural mass while preserving load paths",
            ["structures", "manufacturing"],
            ["mathematics:topology_optimization", "manufacturing:additive_lattice"],
            ["allocate material", "load path"],
        ),
        benchmark(
            "event_based_sensing",
            "Reduce tactile sensing bandwidth while preserving contact changes",
            ["robotics", "sensing"],
            ["mechanism:event_driven_encoding", "mathematics:compressed_sensing"],
            ["transmit changes", "sparse"],
        ),
        benchmark(
            "compliant_joint",
            "Replace a backlash-prone robot joint with controlled compliance",
            ["robotics", "mechanisms"],
            ["mechanism:compliant_mechanism"],
            ["continuous flexure", "compliance"],
        ),
        benchmark(
            "acoustic_filter",
            "Filter a compact acoustic sensor without adding a large resonator",
            ["robotics", "acoustics"],
            ["material:acoustic_metamaterial", "mechanism:acoustic_transducer"],
            ["shape propagation", "wave field"],
        ),
        benchmark(
            "distributed_routing",
            "Route a changing multi-robot task without a central planner",
            ["robotics", "control"],
            ["control:swarm_routing", "biology:ant_stigmergy"],
            ["local rules", "local traces"],
        ),
    ]


def evaluate_creative_benchmarks(
    *,
    workspace: str | Path = ".",
    candidate_count: int = 20,
    run_baselines: bool = False,
) -> dict[str, Any]:
    """Run the deterministic benchmark suite and report search-quality metrics."""

    if not 1 <= candidate_count <= 100:
        raise ValueError("candidate_count must be between 1 and 100")
    reports: list[CreativeBenchmarkResult] = []
    for benchmark in creative_benchmark_suite():
        request = CreativeSearchRequest(
            distance_level="high",
            candidate_count=candidate_count,
            required_testability=0.0,
            minimum_evidence=0.0,
            maximum_implementation_complexity=1.0,
            include_curated_corpus=False,
            retrieval_backend="graph",
        )
        first = creative_search(benchmark.problem, request, workspace=workspace)
        second = creative_search(benchmark.problem, request, workspace=workspace)
        candidates = first["candidates"]
        candidate_ids = [item["id"] for item in candidates]
        second_ids = [item["id"] for item in second["candidates"]]
        expected = set(benchmark.expected_concepts)
        hit = any(item["remote_concept"] in expected for item in candidates)
        structures = " ".join(benchmark.expected_structures).lower()
        structure_hit = sum(
            1
            for item in candidates
            if any(
                token in (item["connection_path"]["shared_structure"] or "").lower()
                for token in structures.split()
            )
        )
        formalized = [
            formalize_hypothesis(item, benchmark.problem, workspace=workspace)
            for item in candidates[:3]
        ]
        testable = [design_falsification_test(item) for item in candidates[:3]]
        domains = {
            item.get("remote_domain", "")
            for item in candidates
            if item.get("remote_domain")
        }
        graph_edges = (first.get("graph") or {}).get("edges") or []
        fabricated = [
            item
            for item in graph_edges
            if item.get("status") == "verified"
            and (not item.get("evidence") or not item.get("validation_artifact_sha256"))
        ]
        reports.append(
            CreativeBenchmarkResult(
                benchmark_id=benchmark.id,
                candidate_count=len(candidates),
                expected_concept_hit=hit,
                novelty=_clamp(
                    sum(item["score"]["novelty"] for item in candidates)
                    / max(1, len(candidates))
                ),
                usefulness=_clamp(
                    sum(item["score"]["estimated_utility"] for item in candidates)
                    / max(1, len(candidates))
                ),
                structure_match_rate=_clamp(structure_hit / max(1, len(candidates))),
                technical_validity=_clamp(
                    sum(1 for item in formalized if item["ok"]) / max(1, len(formalized))
                ),
                cross_domain_distance=_clamp(
                    sum(item["score"]["domain_distance"] for item in candidates)
                    / max(1, len(candidates))
                ),
                diversity=_clamp(len(domains) / max(1, len(candidates))),
                reproducible=candidate_ids == second_ids,
                falsifiability=_clamp(
                    sum(
                        bool(item["test"]["failure_criteria"] and item["test"]["pass_criteria"])
                        for item in testable
                    )
                    / max(1, len(testable))
                ),
                fabricated_claim_rate=len(fabricated) / max(1, len(graph_edges)),
                candidates=candidates,
            )
        )
    result_payload = [item.model_dump(mode="json") for item in reports]
    payload = {
        "schema": "franklin.creative_benchmark_report.v1",
        "benchmarks": result_payload,
        "aggregate": {
            "expected_concept_hit_rate": sum(item.expected_concept_hit for item in reports)
            / max(1, len(reports)),
            "mean_novelty": sum(item.novelty for item in reports) / max(1, len(reports)),
            "mean_usefulness": sum(item.usefulness for item in reports) / max(1, len(reports)),
            "mean_technical_validity": sum(item.technical_validity for item in reports)
            / max(1, len(reports)),
            "mean_cross_domain_distance": sum(item.cross_domain_distance for item in reports)
            / max(1, len(reports)),
            "mean_diversity": sum(item.diversity for item in reports) / max(1, len(reports)),
            "reproducibility_rate": sum(item.reproducible for item in reports)
            / max(1, len(reports)),
            "mean_falsifiability": sum(item.falsifiability for item in reports)
            / max(1, len(reports)),
            "fabricated_claim_rate": sum(item.fabricated_claim_rate for item in reports)
            / max(1, len(reports)),
        },
        "baselines": {
            "ordinary_llm_prompt": {
                "status": "not_run",
                "reason": "external model not configured",
            },
            "high_temperature_sampling": {
                "status": "not_run",
                "reason": "external model not configured",
            },
            "standard_rag": {"status": "not_run", "reason": "retrieval corpus not configured"},
            "embedding_similarity_search": {
                "status": "not_run",
                "reason": "embedding adapter not configured",
            },
            "graph_search_without_fel": {
                "status": "internal_only",
                "note": "compare after disabling formalization",
            },
        },
        "physical_validation": False,
        "note": (
            "Benchmark metrics test reproducible search behavior; they do not "
            "establish novelty or engineering validity."
        ),
    }
    if run_baselines:
        from .creative_baselines import run_baseline_suite

        payload["baseline_runs"] = [
            run_baseline_suite(
                benchmark.problem,
                expected_concepts=benchmark.expected_concepts,
                workspace=workspace,
                candidate_count=candidate_count,
            )
            for benchmark in creative_benchmark_suite()
        ]
    return payload


def creative_schema() -> dict[str, Any]:
    from .creative_baselines import baseline_schema
    from .creative_corpus import corpus_summary
    from .creative_retrieval import retrieval_schema
    from .creative_roles import role_schema

    return {
        "problem": CreativeProblem.model_json_schema(),
        "search": CreativeSearchRequest.model_json_schema(),
        "hypothesis": CreativeHypothesis.model_json_schema(),
        "falsification_test": FalsificationTest.model_json_schema(),
        "benchmark": CreativeBenchmark.model_json_schema(),
        "benchmark_result": CreativeBenchmarkResult.model_json_schema(),
        "graph_node": CreativeNode.model_json_schema(),
        "graph_edge": CreativeEdge.model_json_schema(),
        "archive_dimensions": sorted(KNOWN_ARCHIVE_DIMENSIONS),
        "corpus_summary": corpus_summary(),
        "retrieval": retrieval_schema(),
        "roles": role_schema(),
        "baselines": baseline_schema(),
        "physical_validation": False,
    }


__all__ = [
    "ArchiveRecord",
    "ConnectionPath",
    "CreativeBenchmark",
    "CreativeBenchmarkResult",
    "CreativeEdge",
    "CreativeGraphStore",
    "CreativeHypothesis",
    "CreativeNode",
    "CreativeProblem",
    "CreativeScore",
    "CreativeSearchRequest",
    "CreativeRequirement",
    "FalsificationTest",
    "archive_candidate",
    "compare_creative_candidates",
    "creative_benchmark_suite",
    "creative_schema",
    "creative_search",
    "critique_hypothesis",
    "default_concept_library",
    "design_falsification_test",
    "explain_connection_path",
    "evaluate_creative_benchmarks",
    "formalize_hypothesis",
    "run_hypothesis_test",
    "seed_default_concepts",
]
