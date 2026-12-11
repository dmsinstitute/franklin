"""The FEL Core IR: what a system is, what must hold, and what backs each claim.

The specification's central rule is the one everything here is arranged around:

    No engineering claim exists without its assumptions, evidence type and
    provenance.

Three consequences follow, and each is structural rather than advisory.

**A requirement without evidence is ``unresolved``, not satisfied.** There is no
state in which a requirement is met because nobody looked. Franklin already
applies this to a single checker; the assurance ladder below extends it to every
claim in a design and orders the kinds of support by how much they actually
settle.

**A probabilistic bound is not a safety guarantee.** The spec is explicit and
the enforcement is mechanical: a ``safety`` requirement backed by a
distribution is refused. A three-sigma statement about a population says
nothing conservative about the worst case, and the difference is exactly where
safety arguments fail.

**Assumptions are objects, and changing one invalidates what rested on it.**
This is the same mechanism as :mod:`physical_agent.hardware.closure`, applied
one level up: there, a measurement contradicting a model invalidates evidence;
here, an assumption changing invalidates every claim that depended on it.
Without it, an assumption is a comment.

Ports carry a physical domain rather than a label. A connection between two
ports of the same domain generates the two equations that domain implies — an
effort variable that equalises and a flow variable that sums to zero — which is
where Kirchhoff, force balance and thermal continuity all come from. Connecting
an acoustic port to a thermal one is refused because there is no such pairing.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .units import (
    NAMED_DIMENSIONS,
    DimensionError,
    Quantity,
    UnitError,
    dimension_of,
)

# --- assurance ------------------------------------------------------- #

Assurance = Literal[
    "proved", "certified", "bounded", "simulated",
    "tested", "calibrated", "assumed", "unresolved",
]

#: Ordered by how much a kind of support actually settles a claim. Used to ask
#: "does this meet the level the requirement demanded", which is a comparison
#: and therefore needs an order.
ASSURANCE_RANK: dict[str, int] = {
    "unresolved": 0, "assumed": 1, "calibrated": 2, "simulated": 3,
    "tested": 4, "bounded": 5, "certified": 6, "proved": 7,
}

#: Support that is conservative about the worst case rather than typical of a
#: population. Only these may back a safety requirement.
CONSERVATIVE = frozenset({"proved", "certified", "bounded"})

RequirementCategory = Literal[
    "functional", "performance", "safety", "geometric", "interface",
    "manufacturing", "reliability", "regulatory", "verification",
]

#: Physical domains, each with its effort and flow variable. A connection
#: equalises effort and conserves flow, which is the whole content of
#: Kirchhoff's laws, Newton's third law and thermal continuity at once.
PortDomain = Literal[
    "mechanical", "electrical", "acoustic", "thermal", "fluid", "optical",
    "digital",
]

DOMAIN_VARIABLES: dict[str, tuple[str, str, str, str]] = {
    # domain: (effort name, effort dimension, flow name, flow dimension)
    "mechanical": ("force", "Force", "velocity", "Velocity"),
    "electrical": ("voltage", "Voltage", "current", "Current"),
    "acoustic": ("pressure", "Pressure", "volume_velocity", "VolumeFlow"),
    "thermal": ("temperature", "Temperature", "heat_flow", "Power"),
    "fluid": ("pressure", "Pressure", "mass_flow", "MassFlow"),
    "optical": ("irradiance", "Power", "area", "Area"),
    "digital": ("level", "Dimensionless", "rate", "Frequency"),
}

#: Which variable a junction equalises. Not every domain joins the same way, and
#: assuming they do is wrong in exactly one place — mechanics.
#:
#: An electrical node equalises *effort*: the voltage is common and the currents
#: sum to zero. A rigid mechanical attachment is the other kind: the *velocity*
#: is common — the parts move together — and the forces sum to zero, which is
#: Newton's third law. Treating a bolted joint like a wire junction sets the
#: forces equal and makes the velocities cancel, which is not a mistake in
#: degree but in kind.
JUNCTION_EQUALISES: dict[str, str] = {
    "electrical": "effort",
    "thermal": "effort",
    "fluid": "effort",
    "acoustic": "effort",
    "optical": "effort",
    "digital": "effort",
    "mechanical": "flow",
}


class FelError(ValueError):
    """A model that cannot be elaborated as written."""


# --- values ----------------------------------------------------------- #

ValueKind = Literal[
    "exact", "tolerance", "interval", "distribution", "constrained",
    "calibrated",
]


class Value(BaseModel):
    """A quantity and what is actually known about it.

    The kinds are not interchangeable and the distinction is load-bearing. A
    tolerance is a manufacturing statement about a population. An interval is a
    guarantee about every instance. A distribution is neither. Collapsing them
    to "a number with an error bar" is how a three-sigma figure ends up
    supporting a worst-case argument.
    """

    model_config = ConfigDict(extra="forbid")

    kind: ValueKind = "exact"
    #: SI magnitude, and the unit it was written in.
    si_value: float = 0.0
    unit: str = ""
    dimension: str = "1"
    #: ``tolerance``: symmetric half-width. ``interval``/``constrained``: bounds.
    plus_minus: float | None = None
    lower: float | None = None
    upper: float | None = None
    #: ``distribution``: name and parameters, in SI.
    distribution: str = ""
    parameters: dict[str, float] = Field(default_factory=dict)
    #: ``calibrated``: what it was fitted to.
    fitted_to: str = ""
    note: str = ""

    @classmethod
    def parse(cls, text: str, *, kind: ValueKind = "exact") -> Value:
        quantity = Quantity.parse(text)
        return cls(kind=kind, si_value=quantity.si_value, unit=text.split(" ", 1)[-1],
                   dimension=quantity.dimension.symbol())

    def bounds_si(self) -> tuple[float, float]:
        """Worst-case bounds, or a refusal for kinds that do not have any.

        A distribution deliberately has no bounds here. Returning ``mean +- 3s``
        would make it look like an interval, and the entire point of separating
        the kinds is that it is not one.
        """

        if self.kind == "exact":
            return (self.si_value, self.si_value)
        if self.kind == "tolerance":
            half = abs(self.plus_minus or 0.0)
            return (self.si_value - half, self.si_value + half)
        if self.kind in {"interval", "constrained"}:
            if self.lower is None or self.upper is None:
                raise FelError("an interval needs both bounds")
            return (self.lower, self.upper)
        if self.kind == "calibrated":
            return (self.si_value, self.si_value)
        raise FelError(
            "a distribution has no worst-case bounds; use an interval if a "
            "conservative bound is what the argument needs"
        )

    @property
    def is_probabilistic(self) -> bool:
        return self.kind == "distribution"


# --- structure -------------------------------------------------------- #


class Port(BaseModel):
    """A typed physical interaction point."""

    model_config = ConfigDict(extra="forbid")

    name: str
    domain: PortDomain
    note: str = ""


class Parameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    #: Declared dimension name, checked against the value.
    quantity: str = "Dimensionless"
    value: Value | None = None
    note: str = ""


class Component(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    parameters: list[Parameter] = Field(default_factory=list)
    ports: list[Port] = Field(default_factory=list)
    #: Constitutive equations, written over this component's own parameters and
    #: port variables — e.g. ``a.voltage - b.voltage = resistance * a.current``.
    #: Connections supply the topology; these supply the physics. A component
    #: without them contributes ports and no behaviour, which is why a design
    #: made only of such components has no system to solve.
    equations: list[str] = Field(default_factory=list)
    note: str = ""

    def port(self, name: str) -> Port | None:
        return next((item for item in self.ports if item.name == name), None)


class Instance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    component: str
    bindings: dict[str, Value] = Field(default_factory=dict)


class Connection(BaseModel):
    """A junction between ports. Two ports minimum; more is a node."""

    model_config = ConfigDict(extra="forbid")

    name: str
    endpoints: list[str] = Field(default_factory=list)  # "instance.port"
    note: str = ""


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    note: str = ""


class Transform(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    #: Uncertainty in the placement itself, which the spec requires be tracked
    #: rather than assumed away.
    translation_uncertainty_m: float = 0.0
    rotation_uncertainty_rad: float = 0.0


class Assumption(BaseModel):
    """A first-class claim accepted without independent verification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    statement: str
    #: Bumped when the assumption changes. Anything that cited the old revision
    #: is stale — this is the mechanism that makes assumptions more than
    #: comments.
    revision: int = 1
    rationale: str = ""
    note: str = ""

    def digest(self) -> str:
        return hashlib.sha256(
            f"{self.name}|{self.statement}|{self.revision}".encode()
        ).hexdigest()[:16]


class EvidenceRef(BaseModel):
    """What supports a claim, and of what kind."""

    model_config = ConfigDict(extra="forbid")

    assurance: Assurance = "unresolved"
    source: str = ""
    #: Assumptions this evidence was produced under, with the revision current
    #: at the time. A mismatch later is staleness, detected rather than assumed
    #: away.
    under: dict[str, int] = Field(default_factory=dict)
    detail: str = ""
    content_sha256: str = ""


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    statement: str
    category: RequirementCategory = "functional"
    #: The weakest assurance that may satisfy this requirement.
    demands: Assurance = "simulated"
    evidence: EvidenceRef | None = None
    note: str = ""

    @model_validator(mode="after")
    def _safety_needs_conservative(self) -> Requirement:
        if self.category == "safety" and self.demands not in CONSERVATIVE:
            raise FelError(
                f"safety requirement {self.name!r} demands {self.demands!r}; "
                "safety claims need proved, certified or bounded support "
                "because a statement about a population is not a statement "
                "about the worst case"
            )
        return self


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    sense: Literal["minimize", "maximize"] = "minimize"
    weight: float = 1.0


class CompilerProgram(BaseModel):
    """A typed request for a physical compiler owned by Franklin.

    FEL deliberately does not duplicate CAD, morphology, or simulator schemas.
    Instead it records the exact source program accepted by a named compiler,
    plus explicit requirement bindings. The JSON source is part of the hashed
    Core IR and is rendered in ``.fel`` source, so a compiled machine never
    becomes an untraceable side-channel beside its formal requirements.
    """

    model_config = ConfigDict(extra="forbid")

    identifier: str
    compiler: str
    specification: dict[str, Any]
    #: FEL requirement name -> requirement id produced by the target compiler.
    #: An omitted requirement remains unresolved rather than being matched by
    #: text similarity.
    requirement_bindings: dict[str, str] = Field(default_factory=dict)
    note: str = ""


class Design(BaseModel):
    """The Core IR. Serialisable, and the same object Lean and Franklin read."""

    model_config = ConfigDict(extra="forbid")

    name: str
    schema_id: str = "fel.core_ir.v1"
    components: list[Component] = Field(default_factory=list)
    instances: list[Instance] = Field(default_factory=list)
    connections: list[Connection] = Field(default_factory=list)
    frames: list[Frame] = Field(default_factory=list)
    transforms: list[Transform] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    objectives: list[Objective] = Field(default_factory=list)
    compiler_programs: list[CompilerProgram] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_compiler_programs(self) -> Design:
        identifiers = [item.identifier for item in self.compiler_programs]
        duplicates = sorted({item for item in identifiers if identifiers.count(item) > 1})
        if duplicates:
            raise FelError(f"duplicate compiler program identifiers {duplicates}")
        return self

    def compiler_program(self, identifier: str) -> CompilerProgram | None:
        return next(
            (item for item in self.compiler_programs if item.identifier == identifier), None
        )

    def component(self, name: str) -> Component | None:
        return next((c for c in self.components if c.name == name), None)

    def instance(self, name: str) -> Instance | None:
        return next((i for i in self.instances if i.name == name), None)

    def assumption(self, name: str) -> Assumption | None:
        return next((a for a in self.assumptions if a.name == name), None)

    def content_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       separators=(",", ":")).encode()
        ).hexdigest()


# --- elaboration ------------------------------------------------------ #


class Diagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"] = "error"
    code: str
    message: str
    where: str = ""


def elaborate(design: Design) -> dict[str, Any]:
    """Check the model and derive what the connections imply.

    Errors are structural: a dimension that does not match its declaration, a
    port that does not exist, a connection between incompatible domains, a
    frame that was never declared. Each is reported with a location rather than
    raised, because an engineer wants all of them at once and not the first.
    """

    problems: list[Diagnostic] = []
    equations: list[dict[str, Any]] = []
    #: Endpoints that appear in some connection. What is left over is a free
    #: boundary and needs a boundary condition, or the system is short exactly
    #: as many equations as there are dangling ports.
    connected: set[str] = set()

    component_names = {item.name for item in design.components}
    frame_names = {item.name for item in design.frames}

    # Parameter dimensions against their declarations.
    for component in design.components:
        for parameter in component.parameters:
            if parameter.value is None:
                continue
            try:
                declared = dimension_of(parameter.quantity)
            except UnitError as exc:
                problems.append(Diagnostic(
                    code="unknown_dimension", message=str(exc),
                    where=f"{component.name}.{parameter.name}"))
                continue
            # A value's `dimension` may be a name ("Resistance") or a symbol
            # ("m^2*kg/s^3*A^2") depending on whether it came from the parser or
            # was built directly. Resolve both before comparing, or identical
            # dimensions spelled two ways read as a mismatch.
            written = parameter.value.dimension
            if written in NAMED_DIMENSIONS:
                mismatched = NAMED_DIMENSIONS[written] != declared
            else:
                mismatched = written != declared.symbol()
            if mismatched:
                problems.append(Diagnostic(
                    code="dimension_mismatch",
                    message=(
                        f"declared {parameter.quantity} "
                        f"({declared.symbol()}) but the value is "
                        f"{parameter.value.dimension}"),
                    where=f"{component.name}.{parameter.name}"))

    for instance in design.instances:
        if instance.component not in component_names:
            problems.append(Diagnostic(
                code="unknown_component",
                message=f"no component {instance.component!r}",
                where=instance.name))

    for transform in design.transforms:
        for frame in (transform.source, transform.target):
            if frame not in frame_names:
                problems.append(Diagnostic(
                    code="unknown_frame",
                    message=f"frame {frame!r} was never declared",
                    where=f"{transform.source}->{transform.target}"))

    # Connections: resolve endpoints, check the domains agree, and emit the
    # equations the domain implies.
    for connection in design.connections:
        resolved: list[tuple[str, Port]] = []
        for endpoint in connection.endpoints:
            instance_name, _, port_name = endpoint.partition(".")
            instance = design.instance(instance_name)
            if instance is None:
                problems.append(Diagnostic(
                    code="unknown_instance",
                    message=f"no instance {instance_name!r}",
                    where=connection.name))
                continue
            component = design.component(instance.component)
            port = component.port(port_name) if component else None
            if port is None:
                problems.append(Diagnostic(
                    code="unknown_port",
                    message=f"{instance.component!r} has no port {port_name!r}",
                    where=connection.name))
                continue
            resolved.append((endpoint, port))

        if len(resolved) < 2:
            continue
        domains = {port.domain for _, port in resolved}
        if len(domains) > 1:
            problems.append(Diagnostic(
                code="domain_mismatch",
                message=(
                    f"connects {sorted(domains)}; there is no physical pairing "
                    "between these domains, so no conservation law to write"),
                where=connection.name))
            continue

        domain = resolved[0][1].domain
        effort, effort_dim, flow, flow_dim = DOMAIN_VARIABLES[domain]
        names = [endpoint for endpoint, _ in resolved]
        connected.update(names)

        # Which variable is shared and which is conserved depends on the
        # domain — see JUNCTION_EQUALISES. Structured `terms`, not only a
        # rendered string: the string is for a reader, the terms are what a
        # solver can assemble.
        if JUNCTION_EQUALISES[domain] == "effort":
            shared, shared_dim = effort, effort_dim
            conserved, conserved_dim = flow, flow_dim
            share_basis = f"{effort} is common across a {domain} junction"
            conserve_basis = f"{flow} sums to zero at a {domain} junction"
        else:
            shared, shared_dim = flow, flow_dim
            conserved, conserved_dim = effort, effort_dim
            share_basis = (f"{flow} is common across a rigid {domain} "
                           "attachment: the parts move together")
            conserve_basis = (f"{effort} sums to zero at a {domain} "
                              "attachment, by Newton's third law")

        for other in names[1:]:
            equations.append({
                "connection": connection.name, "domain": domain,
                "kind": "shared_variable",
                "relation": f"{names[0]}.{shared} = {other}.{shared}",
                "terms": {f"{names[0]}.{shared}": 1.0,
                          f"{other}.{shared}": -1.0},
                "constant": 0.0,
                "dimension": dimension_of(shared_dim).symbol(),
                "basis": share_basis,
            })
        equations.append({
            "connection": connection.name, "domain": domain,
            "kind": "conservation",
            "relation": " + ".join(f"{name}.{conserved}"
                                   for name in names) + " = 0",
            "terms": {f"{name}.{conserved}": 1.0 for name in names},
            "constant": 0.0,
            "dimension": dimension_of(conserved_dim).symbol(),
            "basis": conserve_basis,
        })

    # Component constitutive equations, instantiated per instance. These are
    # the physics; the equations above are only the wiring.
    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for text in component.equations:
            equations.append({
                "instance": instance.name, "component": component.name,
                "kind": "constitutive",
                "relation": text,
                "scope": instance.name,
                "basis": f"{component.name} constitutive law",
            })

    # Unknowns the system will have to solve for: two per port per instance.
    unknowns: list[dict[str, str]] = []
    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for port in component.ports:
            effort, effort_dim, flow, flow_dim = DOMAIN_VARIABLES[port.domain]
            unknowns.append({"name": f"{instance.name}.{port.name}.{effort}",
                             "role": "effort", "domain": port.domain,
                             "quantity": effort_dim})
            unknowns.append({"name": f"{instance.name}.{port.name}.{flow}",
                             "role": "flow", "domain": port.domain,
                             "quantity": flow_dim})

            # A port joined to nothing still needs a boundary condition, and
            # there is exactly one physical answer: nothing crosses it. For an
            # electrical or thermal port that is zero current or zero heat
            # flow; for a free mechanical end it is zero force. In both cases
            # it is the *conserved* variable — the one a junction sums — that
            # vanishes, which is why the rule reads off JUNCTION_EQUALISES
            # rather than being written per domain.
            endpoint = f"{instance.name}.{port.name}"
            if endpoint in connected:
                continue
            if JUNCTION_EQUALISES[port.domain] == "effort":
                variable, quantity = flow, flow_dim
                reason = (f"{port.name} is joined to nothing, so no {flow} "
                          "crosses it")
            else:
                variable, quantity = effort, effort_dim
                reason = (f"{port.name} is a free end, so it carries no "
                          f"{effort}")
            equations.append({
                "connection": "", "instance": instance.name,
                "domain": port.domain, "kind": "boundary",
                "relation": f"{endpoint}.{variable} = 0",
                "terms": {f"{endpoint}.{variable}": 1.0},
                "constant": 0.0,
                "dimension": dimension_of(quantity).symbol(),
                "basis": reason,
            })

    return {
        "schema": "fel.elaboration.v2",
        "design": design.name,
        "ok": not any(item.severity == "error" for item in problems),
        "diagnostics": [item.model_dump(mode="json") for item in problems],
        "equations": equations,
        "unknowns": unknowns,
        "determinacy": len(equations) - len(unknowns),
        "content_sha256": design.content_sha256(),
    }


def assess(design: Design) -> dict[str, Any]:
    """Assurance status of every requirement, and what is stale.

    Three ways a requirement fails to be satisfied, kept distinct because they
    need different work: nothing supports it, what supports it is weaker than
    it demanded, or the support is real but rests on an assumption that has
    since changed.
    """

    assumptions = {item.name: item for item in design.assumptions}
    rows: list[dict[str, Any]] = []
    for requirement in design.requirements:
        evidence = requirement.evidence
        stale: list[str] = []
        if evidence:
            for name, revision in evidence.under.items():
                current = assumptions.get(name)
                if current is None:
                    stale.append(f"{name} (no longer declared)")
                elif current.revision != revision:
                    stale.append(
                        f"{name} (cited r{revision}, now r{current.revision})")

        assurance = evidence.assurance if evidence else "unresolved"
        meets = (
            ASSURANCE_RANK[assurance] >= ASSURANCE_RANK[requirement.demands]
            and not stale
        )
        reason = ""
        if not evidence:
            reason = "no evidence attached"
        elif stale:
            reason = "rests on assumptions that have changed: " + "; ".join(stale)
        elif not meets:
            reason = (
                f"supported at {assurance!r} but demands {requirement.demands!r}")
        rows.append({
            "requirement": requirement.name,
            "category": requirement.category,
            "demands": requirement.demands,
            "assurance": assurance,
            "satisfied": meets,
            "stale_assumptions": stale,
            "reason": reason,
        })

    unmet = [row for row in rows if not row["satisfied"]]
    return {
        "schema": "fel.assurance.v1",
        "design": design.name,
        "requirements": rows,
        "releasable": not unmet,
        "unmet": [row["requirement"] for row in unmet],
        "note": (
            "a design is releasable only when every requirement is supported "
            "at or above the level it demanded, under assumptions that have "
            "not changed since"
        ),
        "physical_validation": False,
    }


def invalidate_assumption(design: Design, name: str) -> dict[str, Any]:
    """Revise an assumption and report every claim that just went stale.

    The spec's requirement that changing an assumption invalidates dependent
    results, made mechanical. Nothing is deleted — the evidence still exists
    and still says what it said. What changes is that it no longer supports the
    requirement, because the world it was produced under is not this one.
    """

    assumption = design.assumption(name)
    if assumption is None:
        raise FelError(f"no assumption {name!r}")
    assumption.revision += 1
    affected = [
        item.name for item in design.requirements
        if item.evidence and name in item.evidence.under
    ]
    return {
        "schema": "fel.assumption_change.v1",
        "assumption": name,
        "new_revision": assumption.revision,
        "invalidated_requirements": affected,
        "note": (
            "evidence produced under the previous revision is retained and no "
            "longer counts; re-run or re-cite it"
        ),
    }
