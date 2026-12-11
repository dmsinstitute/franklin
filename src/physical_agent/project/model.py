"""The canonical project model: one representation every subsystem reads.

Franklin had grown several partial pictures of a design — an assembly in the
hardware layer, a Core IR in FEL, a schematic in the electronics layer, a
requirement list in two different vocabularies. Each was coherent on its own,
and nothing could answer a question that crossed two of them. "Which analyses
does changing this material invalidate" is that kind of question, and it is the
one that matters.

This module is the single object those subsystems attach to. The design rules
that make it work:

**Every entity has a stable identity.** An id survives revisions; a name does
not. Analyses, evidence and requirements refer to ids, so renaming a part does
not silently detach the evidence that was about it.

**Every value carries where it came from.** :class:`Provenance` records the
source, the date and the confidence. A number with no provenance cannot be
distinguished from a guess, and in a system that revises itself automatically
the guesses multiply quickly.

**Change is recorded, not applied.** Mutating the project goes through
:meth:`Project.revise`, which appends a :class:`Revision` and returns what the
change touched. That list is what the verification graph consumes to decide
which evidence went stale, and it is the mechanism the whole closed loop rests
on.

Nothing here computes anything. It is deliberately a data model with integrity
rules; the engines live beside it and are the only things allowed to write.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------- #
# identity and provenance
# --------------------------------------------------------------------- #


def new_id(prefix: str) -> str:
    """A stable id. Prefixed so a bare id says what kind of thing it names."""

    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


#: How well a value is known. Deliberately the same vocabulary as FEL's
#: assurance ladder so the two never need translating — see
#: ``physical_agent.fel.model.ASSURANCE_RANK``.
Confidence = Literal[
    "proved", "certified", "bounded", "tested", "simulated", "calibrated",
    "assumed", "unresolved",
]

CONFIDENCE_RANK: dict[str, int] = {
    "unresolved": 0, "assumed": 1, "calibrated": 2, "simulated": 3,
    "tested": 4, "bounded": 5, "certified": 6, "proved": 7,
}

#: Confidence levels that are conservative about the worst case. Only these may
#: back a safety-critical requirement.
CONSERVATIVE = frozenset({"proved", "certified", "bounded"})


class Provenance(BaseModel):
    """Where a value came from, and how much it can be trusted."""

    model_config = ConfigDict(extra="forbid")

    source: str = ""
    confidence: Confidence = "assumed"
    #: A datasheet revision, a test report id, a solver name and version.
    citation: str = ""
    recorded_at: str = Field(default_factory=_now)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Entity(BaseModel):
    """Anything with an identity, a version and a history."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    #: Bumped whenever the entity is revised. Evidence records the version it
    #: was produced against, which is how staleness is detected rather than
    #: remembered.
    version: int = 1
    provenance: Provenance = Field(default_factory=Provenance)
    tags: list[str] = Field(default_factory=list)
    note: str = ""

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(
            self.model_dump(mode="json"), sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()[:16]


# --------------------------------------------------------------------- #
# requirements
# --------------------------------------------------------------------- #

RequirementKind = Literal["hard", "objective", "operating_condition",
                          "assumption", "open_question"]

Comparator = Literal["<=", ">=", "==", "in", "bool"]

#: What a requirement is about. Used to route it to the right analysis and to
#: decide which domain's change invalidates it.
Domain = Literal["mechanical", "kinematic", "electrical", "thermal",
                 "control", "manufacturing", "cost", "safety", "system"]


class Requirement(Entity):
    """One machine-readable acceptance criterion.

    ``expression`` is the authoritative statement and is written in FEL
    expression syntax, so it binds to real quantities and re-evaluates when the
    design changes. ``statement`` is the human sentence it came from, kept so a
    reviewer can check the translation.
    """

    kind: RequirementKind = "hard"
    domain: Domain = "system"
    statement: str = ""
    expression: str = ""
    comparator: Comparator = "<="
    target: float | None = None
    unit: str = ""
    #: Higher is more important. Used to rank failures and to decide what to
    #: trade when the design cannot satisfy everything.
    priority: int = 5
    safety_critical: bool = False
    #: The weakest confidence that may satisfy this requirement.
    demands: Confidence = "simulated"
    #: Which analysis result answers this requirement. Defaults to the
    #: requirement's own name, which is right when the requirement is named
    #: after the quantity — and wrong whenever it is named after the property,
    #: as `printable` is answered by `max_overhang_deg`.
    measures: str = ""
    #: Verification methods that would settle it, in order of preference.
    verification: list[str] = Field(default_factory=list)
    #: Ids of requirements this one depends on.
    depends_on: list[str] = Field(default_factory=list)
    rationale: str = ""

    @property
    def measured_quantity(self) -> str:
        return self.measures or self.name

    @model_validator(mode="after")
    def _safety_needs_conservative(self) -> Requirement:
        if self.safety_critical and self.demands not in CONSERVATIVE:
            raise ValueError(
                f"requirement {self.name or self.id!r} is safety critical but "
                f"demands only {self.demands!r}. A safety claim needs proved, "
                "certified or bounded support: a statement about a typical case "
                "is not a statement about the worst one."
            )
        return self

    @model_validator(mode="after")
    def _needs_verification(self) -> Requirement:
        if self.kind == "hard" and not self.verification:
            raise ValueError(
                f"requirement {self.name or self.id!r} is a hard constraint "
                "with no verification method. A requirement nobody plans to "
                "check is a wish."
            )
        return self


# --------------------------------------------------------------------- #
# architecture
# --------------------------------------------------------------------- #


class Function(Entity):
    """One thing the machine must do, independent of how."""

    domain: Domain = "system"
    satisfies: list[str] = Field(default_factory=list)   # requirement ids


class Subsystem(Entity):
    """A functional block, and the parts that realise it."""

    function_ids: list[str] = Field(default_factory=list)
    part_ids: list[str] = Field(default_factory=list)
    domain: Domain = "system"


class Architecture(Entity):
    """One candidate decomposition, with the numbers behind its score."""

    subsystems: list[Subsystem] = Field(default_factory=list)
    #: Per-criterion scores, so a choice can be explained rather than asserted.
    scores: dict[str, float] = Field(default_factory=dict)
    total_score: float = 0.0
    rationale: str = ""
    rejected_because: str = ""
    #: What this architecture is worse at. Recorded because an architecture
    #: chosen without knowing what it costs is a preference, not a decision.
    tradeoffs: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------- #
# parts, interfaces, geometry
# --------------------------------------------------------------------- #

PartKind = Literal["purchased", "printed", "machined", "sheet", "assembly",
                   "electronic", "software"]


class Part(Entity):
    """One physical or logical item in the design."""

    kind: PartKind = "purchased"
    #: Manufacturer part number for purchased items; empty for made ones.
    part_number: str = ""
    manufacturer: str = ""
    supplier: str = ""
    unit_cost: float = 0.0
    quantity: int = 1
    lead_time_days: int = 0
    mass_kg: float | None = None
    material: str = ""
    #: Engineering attributes, each with its own provenance.
    attributes: dict[str, float] = Field(default_factory=dict)
    attribute_provenance: dict[str, Provenance] = Field(default_factory=dict)
    #: Free-form geometry handle: a Franklin catalogue id, a feature tree name,
    #: a STEP path. The geometry itself lives in the hardware layer.
    geometry_ref: str = ""
    subsystem_id: str = ""

    def attribute(self, name: str) -> tuple[float | None, Provenance]:
        return (self.attributes.get(name),
                self.attribute_provenance.get(name, Provenance()))


InterfaceKind = Literal["mechanical", "electrical", "logical", "thermal",
                        "manufacturing"]


class Interface(Entity):
    """A declared connection between two parts, and what must match.

    ``constraints`` is the whole content: a mechanical interface between a
    motor shaft and a gearbox input is compatible when the diameters, the
    tolerance classes and the torque ratings agree, and listing which of those
    were checked is what separates a verified interface from an assumed one.
    """

    kind: InterfaceKind = "mechanical"
    part_a: str = ""
    port_a: str = ""
    part_b: str = ""
    port_b: str = ""
    #: Attribute pairs that must be compatible, as
    #: ``{"shaft_diameter_m": "bore_diameter_m"}``.
    constraints: dict[str, str] = Field(default_factory=dict)
    #: Whether an adapter was generated to make this work.
    adapter_part_id: str = ""
    status: Literal["unchecked", "compatible", "incompatible",
                    "adapted"] = "unchecked"
    findings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------- #
# analyses and evidence
# --------------------------------------------------------------------- #

AnalysisStatus = Literal["pending", "ran", "failed_to_run", "stale"]


class Analysis(Entity):
    """One run of one check, with everything needed to disbelieve it."""

    domain: Domain = "mechanical"
    method: str = ""
    #: Requirement ids this analysis was run to settle.
    addresses: list[str] = Field(default_factory=list)
    #: Ids of entities the analysis read. This is what makes invalidation
    #: exact: change one of these and this analysis is stale, change anything
    #: else and it is not.
    inputs: list[str] = Field(default_factory=list)
    #: Version of each input at the time of the run.
    input_versions: dict[str, int] = Field(default_factory=dict)
    status: AnalysisStatus = "pending"
    results: dict[str, float] = Field(default_factory=dict)
    #: Assumptions the result rests on, stated rather than implied.
    assumptions: list[str] = Field(default_factory=list)
    #: Where the result stops being applicable.
    applicability: str = ""
    confidence: Confidence = "simulated"
    reason: str = ""


EvidenceStatus = Literal["verified", "provisionally_verified", "failed",
                         "untested", "blocked", "invalidated"]


class Evidence(Entity):
    """The link from an analysis result to a requirement, with a verdict."""

    requirement_id: str = ""
    analysis_id: str = ""
    status: EvidenceStatus = "untested"
    measured: float | None = None
    target: float | None = None
    margin: float | None = None
    confidence: Confidence = "unresolved"
    #: Why it is in this state, in a sentence somebody can act on.
    reason: str = ""
    #: Set when the evidence was invalidated, naming what changed.
    invalidated_by: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------- #
# tests, revisions
# --------------------------------------------------------------------- #


class TestResult(Entity):
    """A measurement from the physical article, not from a model."""

    quantity: str = ""
    measured: float = 0.0
    unit: str = ""
    #: What the model predicted, so the two can be compared.
    predicted: float | None = None
    part_id: str = ""
    requirement_id: str = ""
    conditions: str = ""
    replicate: int = 1
    operator: str = ""

    @property
    def error(self) -> float | None:
        if self.predicted is None or self.predicted == 0:
            return None
        return (self.measured - self.predicted) / abs(self.predicted)


class Revision(Entity):
    """One recorded change, and everything it touched."""

    summary: str = ""
    #: Entity ids created, modified and removed.
    created: list[str] = Field(default_factory=list)
    modified: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    #: Evidence ids this change invalidated.
    invalidated: list[str] = Field(default_factory=list)
    #: Why the change was made — a failing requirement id, usually.
    motivated_by: list[str] = Field(default_factory=list)
    author: str = "franklin"


# --------------------------------------------------------------------- #
# the project
# --------------------------------------------------------------------- #


class Project(BaseModel):
    """One design, whole. Every subsystem reads and writes this object."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("prj"))
    name: str = "project"
    schema_id: str = "franklin.project.v1"
    description: str = ""
    created_at: str = Field(default_factory=_now)

    requirements: list[Requirement] = Field(default_factory=list)
    functions: list[Function] = Field(default_factory=list)
    architectures: list[Architecture] = Field(default_factory=list)
    selected_architecture: str = ""
    parts: list[Part] = Field(default_factory=list)
    interfaces: list[Interface] = Field(default_factory=list)
    analyses: list[Analysis] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    tests: list[TestResult] = Field(default_factory=list)
    revisions: list[Revision] = Field(default_factory=list)
    #: Free-form links to artefacts the project produced.
    artifacts: dict[str, str] = Field(default_factory=dict)

    # -- lookup ---------------------------------------------------------- #

    def _table(self, identifier: str) -> list[Any]:
        prefix = identifier.split("-")[0]
        return {
            "req": self.requirements, "fn": self.functions,
            "arch": self.architectures, "part": self.parts,
            "iface": self.interfaces, "an": self.analyses,
            "ev": self.evidence, "test": self.tests, "rev": self.revisions,
        }.get(prefix, [])

    def get(self, identifier: str) -> Any | None:
        for item in self._table(identifier):
            if item.id == identifier:
                return item
        return None

    def require(self, identifier: str) -> Any:
        found = self.get(identifier)
        if found is None:
            raise KeyError(
                f"no entity {identifier!r} in project {self.name!r}")
        return found

    def requirement(self, identifier: str) -> Requirement:
        found = self.get(identifier)
        if not isinstance(found, Requirement):
            raise KeyError(f"{identifier!r} is not a requirement")
        return found

    def part(self, identifier: str) -> Part:
        found = self.get(identifier)
        if not isinstance(found, Part):
            raise KeyError(f"{identifier!r} is not a part")
        return found

    def architecture(self) -> Architecture | None:
        if not self.selected_architecture:
            return None
        found = self.get(self.selected_architecture)
        return found if isinstance(found, Architecture) else None

    def by_tag(self, tag: str) -> list[Entity]:
        everything = (self.requirements + self.functions + self.parts
                      + self.interfaces + self.analyses)
        return [item for item in everything if tag in item.tags]

    # -- mutation -------------------------------------------------------- #

    def add(self, entity: Any) -> Any:
        table = self._table(entity.id)
        if any(item.id == entity.id for item in table):
            raise ValueError(f"{entity.id!r} is already in this project")
        table.append(entity)
        return entity

    def revise(self, summary: str, *, modified: list[str] | None = None,
               created: list[str] | None = None,
               removed: list[str] | None = None,
               motivated_by: list[str] | None = None,
               author: str = "franklin") -> Revision:
        """Record a change and bump the versions of what it touched.

        Every write goes through here. The version bump is what lets the
        verification graph find stale evidence without anything having to
        remember to invalidate it — an analysis recorded the versions it read,
        and a mismatch is staleness.
        """

        for identifier in (modified or []):
            entity = self.get(identifier)
            if entity is not None and hasattr(entity, "version"):
                entity.version += 1

        revision = Revision(
            id=new_id("rev"), name=f"r{len(self.revisions) + 1}",
            summary=summary, created=list(created or []),
            modified=list(modified or []), removed=list(removed or []),
            motivated_by=list(motivated_by or []), author=author)
        self.revisions.append(revision)
        return revision

    # -- serialisation --------------------------------------------------- #

    def content_sha256(self) -> str:
        return hashlib.sha256(json.dumps(
            self.model_dump(mode="json"), sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()

    def save(self, path: Any) -> dict[str, Any]:
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.model_dump(mode="json"), indent=2,
                                     sort_keys=True))
        return {"ok": True, "path": str(target),
                "sha256": self.content_sha256()}

    @classmethod
    def load(cls, path: Any) -> Project:
        from pathlib import Path

        return cls.model_validate(json.loads(Path(path).read_text()))

    def summary(self) -> dict[str, Any]:
        """What the project contains and how much of it is settled."""

        from collections import Counter

        statuses = Counter(item.status for item in self.evidence)
        hard = [r for r in self.requirements if r.kind == "hard"]
        settled = {e.requirement_id for e in self.evidence
                   if e.status in {"verified", "provisionally_verified"}}
        return {
            "project": self.name, "id": self.id,
            "sha256": self.content_sha256()[:16],
            "requirements": {
                "total": len(self.requirements), "hard": len(hard),
                "objectives": sum(1 for r in self.requirements
                                  if r.kind == "objective"),
                "open_questions": sum(1 for r in self.requirements
                                      if r.kind == "open_question"),
                "satisfied": len([r for r in hard if r.id in settled]),
            },
            "architectures": len(self.architectures),
            "selected_architecture": self.selected_architecture,
            "parts": len(self.parts),
            "interfaces": {
                "total": len(self.interfaces),
                "unchecked": sum(1 for i in self.interfaces
                                 if i.status == "unchecked"),
                "incompatible": sum(1 for i in self.interfaces
                                    if i.status == "incompatible"),
            },
            "analyses": len(self.analyses),
            "evidence": dict(statuses),
            "tests": len(self.tests),
            "revisions": len(self.revisions),
            "cost": self.total_cost(),
        }

    def total_cost(self) -> float:
        return sum(part.unit_cost * part.quantity for part in self.parts)

    def total_mass_kg(self) -> float | None:
        masses = [p.mass_kg * p.quantity for p in self.parts
                  if p.mass_kg is not None]
        return sum(masses) if masses else None
