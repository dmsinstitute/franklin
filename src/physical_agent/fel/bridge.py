"""The bridge: Franklin's designs and evidence, expressed in FEL.

Franklin and FEL had grown two complete answers to the same question. Franklin
carries the content — 86 catalogue parts, real geometry, joints, harnesses, and
a few hundred checkers that measure physical things — and states its confidence
as an evidence *status*: measured, manufacturer, declared, estimated,
external_fea, missing. FEL carries the representation — dimensional checking,
expression-bound requirements, contracts, an eight-level assurance ladder — and
knew nothing about any of it.

Two vocabularies for one idea is worse than either alone, because a
``measured`` value and a ``tested`` value are the same claim in different words
and nothing could see that. This module makes them one system.

The mapping is deliberately **conservative and lossy in the stated direction**.
Franklin's ``manufacturer`` does not distinguish a datasheet typical from a
guaranteed minimum, and those support different claims — a typical cannot back a
worst-case argument. So ``manufacturer`` maps to ``assumed`` rather than
``bounded``, and :func:`assurance_of` reports what the collapse cost. Mapping it
optimistically would launder a population centre into a bound, which is the
single failure this codebase is most careful about everywhere else.

The other direction — FEL assurance back to a Franklin status — cannot be
faithful, because three FEL levels collapse onto one Franklin status. That is
stated rather than hidden, and the round trip is not offered as lossless.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model import (
    Assumption, Component, Connection, Design, EvidenceRef, FelError, Instance,
    Parameter, Port, Requirement, Value,
)

# --------------------------------------------------------------------- #
# the assurance mapping
# --------------------------------------------------------------------- #

#: Franklin evidence status -> (FEL assurance, what the mapping costs).
#:
#: Read the notes rather than the table: every entry that is not an exact
#: correspondence says so, and three of the six are not.
ASSURANCE_MAP: dict[str, tuple[str, str]] = {
    "measured": (
        "tested",
        "an exact correspondence: a measurement on an article under stated "
        "conditions is what `tested` means",
    ),
    "external_fea": (
        "simulated",
        "an exact correspondence, with the same caveat both systems already "
        "carry: a converged solution bounds the discretised model, not the part",
    ),
    "manufacturer": (
        "assumed",
        "LOSSY, and conservatively so. Franklin's `manufacturer` covers both a "
        "datasheet typical and a guaranteed minimum; the first is a population "
        "centre and the second is a bound, and they support different claims. "
        "Without the distinction the honest floor is `assumed`. A part whose "
        "datasheet states a guaranteed limit deserves `bounded` and has to say "
        "so explicitly — see `promote_manufacturer_evidence`.",
    ),
    "declared": (
        "assumed",
        "an exact correspondence: a value asserted by the designer without "
        "independent support",
    ),
    "estimated": (
        "assumed",
        "LOSSY: an estimate is weaker than a declaration in practice, but FEL "
        "has no rung below `assumed` that is not `unresolved`, and an estimate "
        "is not nothing",
    ),
    "missing": (
        "unresolved",
        "an exact correspondence",
    ),
}

#: The reverse direction, which cannot be faithful.
_REVERSE: dict[str, str] = {
    "tested": "measured",
    "bounded": "manufacturer",
    "certified": "manufacturer",
    "proved": "manufacturer",
    "simulated": "external_fea",
    "calibrated": "external_fea",
    "assumed": "declared",
    "unresolved": "missing",
}


def assurance_of(status: str) -> dict[str, Any]:
    """Franklin evidence status as a FEL assurance, with what was lost."""

    if status not in ASSURANCE_MAP:
        raise FelError(
            f"unknown Franklin evidence status {status!r}; known: "
            f"{sorted(ASSURANCE_MAP)}"
        )
    assurance, note = ASSURANCE_MAP[status]
    return {"status": status, "assurance": assurance, "note": note,
            "lossy": note.startswith("LOSSY")}


def evidence_status_of(assurance: str) -> dict[str, Any]:
    """FEL assurance back to a Franklin status. Never lossless."""

    if assurance not in _REVERSE:
        raise FelError(f"unknown assurance {assurance!r}")
    status = _REVERSE[assurance]
    collapsed = sorted(k for k, v in _REVERSE.items() if v == status)
    return {
        "assurance": assurance, "status": status,
        "collapses_with": [k for k in collapsed if k != assurance],
        "note": (
            f"{sorted(collapsed)} all become {status!r} in Franklin's "
            "vocabulary; the distinction between them is not representable "
            "there, so this direction loses information and a round trip is "
            "not an identity"
            if len(collapsed) > 1 else "an exact correspondence"
        ),
    }


def mapping_report() -> dict[str, Any]:
    """The whole correspondence, for anyone who has to trust it."""

    return {
        "schema": "fel.bridge.mapping.v1",
        "forward": {status: assurance_of(status) for status in ASSURANCE_MAP},
        "reverse": {a: evidence_status_of(a) for a in _REVERSE},
        "principle": (
            "where the two vocabularies do not line up, the mapping takes the "
            "weaker reading. A claim cannot become better supported by being "
            "translated."
        ),
    }


def promote_manufacturer_evidence(reference: EvidenceRef, *,
                                  guaranteed: bool,
                                  citation: str) -> EvidenceRef:
    """Raise a manufacturer claim to ``bounded`` when it really is a guarantee.

    The promotion is explicit and takes a citation, because the whole reason
    ``manufacturer`` maps down to ``assumed`` is that nothing in the Franklin
    record distinguishes a typical from a limit. Somebody has to read the
    datasheet and say which it is; this is where they record that they did.
    """

    if not guaranteed:
        return reference
    if not citation.strip():
        raise FelError(
            "promoting manufacturer evidence to `bounded` needs a citation "
            "naming the datasheet and the guaranteed limit; without one the "
            "promotion is indistinguishable from wishful thinking"
        )
    return reference.model_copy(update={
        "assurance": "bounded",
        "detail": (f"{reference.detail} | promoted to bounded: {citation}"
                   ).strip(" |"),
    })


# --------------------------------------------------------------------- #
# Franklin requirements -> FEL requirements
# --------------------------------------------------------------------- #

#: Which FEL requirement category a Franklin requirement kind belongs to.
_CATEGORY: dict[str, str] = {
    "mass_max_kg": "performance",
    "envelope_max_m": "geometric",
    "no_interference": "geometric",
    "fit_clearance_min_m": "geometric",
    "stability_margin_min_m": "safety",
    "tipping_angle_min_deg": "safety",
    "survives_push_n": "safety",
    "floating_base_holds": "safety",
    "zmp_margin_min_m": "safety",
    "stands_with_payload_kg": "safety",
    "deflection_max_m": "performance",
    "deflection_ratio_min": "performance",
    "first_mode_min_hz": "performance",
    "actuator_margin_min": "performance",
    "continuous_margin_min": "performance",
    "power_budget": "interface",
    "every_actuator_driven": "interface",
    "fastener_access": "manufacturing",
    "joint_travel_min": "functional",
    "reach_span_min_m": "functional",
    "motion_clearance": "functional",
    "joint_tracks_to": "functional",
    "places_at": "functional",
    "dof_count_min": "functional",
    "grasp_dof_min": "functional",
    "fingertip_force_min_n": "performance",
}

#: Franklin reports a measurement in a unit; the requirement statement needs it.
_UNIT_FOR_KIND: dict[str, str] = {
    "mass_max_kg": "kg", "envelope_max_m": "m", "deflection_max_m": "m",
    "first_mode_min_hz": "Hz", "stability_margin_min_m": "m",
    "reach_span_min_m": "m", "fit_clearance_min_m": "m",
    "zmp_margin_min_m": "m", "survives_push_n": "N",
    "stands_with_payload_kg": "kg", "power_budget": "W",
    "fingertip_force_min_n": "N",
}


def requirement_from_franklin(record: Any, result: Any = None) -> Requirement:
    """A Franklin requirement as a FEL one, with its statement made explicit.

    Franklin stores a requirement as a *kind* plus a target — ``mass_max_kg``,
    ``2.5`` — which is compact and unreadable. FEL wants a statement an
    expression parser can bind. The subject becomes a reference where Franklin
    named one, so the resulting requirement participates in dependency tracking
    like any other.
    """

    kind = record.kind
    unit = _UNIT_FOR_KIND.get(kind, "")
    subject = record.subject or kind
    # A Franklin subject is an instance or axis name; qualify it so the
    # expression layer sees a reference rather than a bare word where it can.
    reference = f"{subject}.{kind}" if record.subject else kind

    comparator = getattr(result, "comparator", None) if result else None
    if comparator in {"<=", ">="}:
        operator = comparator
    elif kind.endswith("_max_kg") or kind.endswith("_max_m") or "max" in kind:
        operator = "<="
    elif "min" in kind:
        operator = ">="
    else:
        operator = None

    if record.value is None or operator is None:
        statement = f"{reference} holds"
    else:
        statement = f"{reference} {operator} {record.value:g}" + (
            f" {unit}" if unit else "")

    return Requirement(
        name=record.id,
        statement=statement,
        category=_CATEGORY.get(kind, "functional"),  # type: ignore[arg-type]
        demands="simulated",
        note=(f"from Franklin requirement kind {kind!r}"
              + (f"; {record.note}" if record.note else "")),
    )


def evidence_from_result(result: Any, *, source: str = "franklin",
                         status: str = "external_fea") -> EvidenceRef:
    """A Franklin check result as FEL evidence, at the mapped assurance.

    The default status is ``external_fea`` — mapping to ``simulated`` — because
    that is what a Franklin checker actually is: a computation against the
    model, not a measurement of an article. A checker that genuinely measures
    should pass ``status="measured"``.
    """

    mapped = assurance_of(status)
    detail = result.detail or ""
    if not result.evaluated:
        return EvidenceRef(assurance="unresolved", source=source,
                           detail=f"not evaluated: {detail}")
    return EvidenceRef(
        assurance=mapped["assurance"],  # type: ignore[arg-type]
        source=source,
        detail=(f"{result.kind}: measured {result.measured} "
                f"{result.unit} against {result.target}"
                + (f" — {detail}" if detail else "")),
    )


# --------------------------------------------------------------------- #
# Franklin assembly -> FEL design
# --------------------------------------------------------------------- #

#: Ports each Franklin catalogue category carries, keyed by Franklin's own
#: `Category` vocabulary rather than by guessed names.
#:
#: A category is a coarse signal and this mapping is correspondingly coarse: an
#: `actuation` part gets electrical, mechanical and thermal ports because that
#: is what an actuator is, and a `structure` part gets one mechanical port
#: because it carries load and nothing else. Categories with no energy port at
#: all — `panel`, `printed`, `imported` — are absent on purpose. A part with no
#: ports contributes no unknowns, which is right: it takes part in the geometry
#: and not in the physics.
_DOMAIN_PORTS: dict[str, list[tuple[str, str]]] = {
    "actuation": [("phase", "electrical"), ("shaft", "mechanical"),
                  ("case", "thermal")],
    "transmission": [("input", "mechanical"), ("output", "mechanical"),
                     ("case", "thermal")],
    "bearing": [("inner", "mechanical"), ("outer", "mechanical")],
    "linear_motion": [("input", "mechanical"), ("carriage", "mechanical")],
    "electrical": [("a", "electrical"), ("b", "electrical")],
    # `structure` and `fastener` are deliberately absent. A bracket has one
    # attachment and no constitutive law: whether it is a ground or a free end
    # is a property of the assembly, not of the part. Giving it a port adds two
    # unknowns nothing can constrain, and the whole system then reports as
    # underdetermined because of a plate.
}


#: Canonical parameter names, and the Franklin spellings that mean the same
#: thing. Franklin's catalogue names a resistance `resistance_ohm` in one
#: builder and `winding_resistance` in another; a template that referenced one
#: spelling would work on half the catalogue and silently produce no equations
#: on the other half.
_ALIASES: dict[str, tuple[str, ...]] = {
    "resistance": ("resistance_ohm", "winding_resistance",
                   "winding_resistance_ohm", "phase_resistance_ohm"),
    "torque_constant": ("torque_constant_nm_per_a", "torque_constant",
                        "kt_nm_per_a"),
    "ratio": ("ratio", "gear_ratio", "reduction"),
    "efficiency": ("efficiency", "mechanical_efficiency"),
    "thermal_resistance": ("thermal_resistance_k_w", "case_to_ambient_k_w",
                           "thermal_resistance"),
    "friction_torque": ("friction_torque_nm", "friction_torque",
                        "drag_torque_nm"),
    "lead": ("lead", "lead_m", "pitch_m"),
    "voltage": ("nominal_voltage_v", "supply_v", "voltage_v"),
    "capacity": ("capacity_ah", "capacity"),
    "internal_resistance": ("internal_resistance_ohm", "internal_resistance"),
}


@dataclass(frozen=True)
class EquationTemplate:
    """Constitutive laws a category contributes, and what they need to hold.

    ``requires`` is the whole safety mechanism. A template emits its equations
    only when every parameter it references is present on the part; otherwise
    the part gets its ports and no behaviour, and the system solve reports an
    underdetermined system naming it. Emitting an equation that references a
    parameter the part does not have would produce a system that fails to
    assemble, far from the part that caused it.
    """

    category: str
    requires: tuple[str, ...]
    equations: tuple[str, ...]
    note: str = ""


#: One template per Franklin catalogue category that has physics worth writing.
#:
#: The mechanical equations are written for the *translational* effort/flow
#: pair FEL declares — force and velocity — because that is what the junction
#: rules operate on. A rotary machine's torque and angular velocity map onto
#: them through the joint radius, which the assembly knows and the part does
#: not; so the templates below state the through/across relationship and leave
#: the radius to whatever declares the joint.
EQUATION_TEMPLATES: dict[str, EquationTemplate] = {
    "actuation": EquationTemplate(
        category="actuation",
        requires=("resistance", "torque_constant"),
        equations=(
            "phase.voltage - phase.voltage == 0",
            "shaft.force == torque_constant * phase.current",
            "case.heat_flow == -(resistance * phase.current * phase.current)",
        ),
        note=("a motor converts current to force and dissipates the rest; the "
              "thermal port is where the loss actually goes, which is why it "
              "is a port and not a note")),
    "transmission": EquationTemplate(
        category="transmission",
        requires=("ratio", "efficiency"),
        equations=(
            "output.force == input.force * ratio * efficiency",
            "input.velocity == output.velocity * ratio",
            "case.heat_flow == -(input.force * input.velocity * (1 - efficiency))",
        ),
        note=("torque multiplies and speed divides by the same ratio; the "
              "difference is the loss, and it leaves through the case")),
    "bearing": EquationTemplate(
        category="bearing",
        requires=(),
        equations=(
            "inner.velocity - outer.velocity == 0",
            "inner.force + outer.force == 0",
        ),
        note=("radially rigid: the races move together and the load passes "
              "through. Rotation about the axis is free and is not modelled "
              "in the translational pair")),
    "electrical": EquationTemplate(
        category="electrical",
        requires=("resistance",),
        equations=(
            "a.voltage - b.voltage == resistance * a.current",
            "a.current + b.current == 0",
        ),
        note="a two-terminal electrical element with a series resistance"),
}


def equations_for(part: Any) -> tuple[list[str], list[str], dict[str, float]]:
    """The equations a catalogue part contributes, and what is missing.

    Returns ``(equations, missing_parameters, resolved_values)``. When anything
    is missing the equation list is empty by design: a part that cannot be
    described is described as having no behaviour rather than as having wrong
    behaviour.
    """

    template = EQUATION_TEMPLATES.get(part.category)
    if template is None:
        return ([], [], {})

    resolved: dict[str, float] = {}
    missing: list[str] = []
    for canonical in template.requires:
        value = None
        for spelling in _ALIASES.get(canonical, (canonical,)):
            candidate = part.parameters.get(spelling)
            if isinstance(candidate, (int, float)) \
                    and not isinstance(candidate, bool):
                value = float(candidate)
                break
        if value is None:
            missing.append(canonical)
        else:
            resolved[canonical] = value

    if missing:
        return ([], missing, resolved)
    return (list(template.equations), [], resolved)


def design_from_assembly(assembly: Any, *, name: str = "") -> Design:
    """Express a Franklin assembly as a FEL design.

    Every placed instance becomes a FEL instance of a component derived from its
    catalogue part; mates become connections; Franklin's own requirement records
    become FEL requirements. Numeric catalogue parameters become FEL parameters
    so requirement expressions can refer to them.

    What this does *not* do is invent physics. A part with no constitutive
    equations contributes ports and no behaviour, so the resulting design will
    not system-solve until equations are supplied. That is visible as an
    underdetermined system rather than as a wrong answer.
    """

    design = Design(name=name or assembly.name or assembly.id)

    seen: dict[str, Component] = {}
    passive: list[dict[str, Any]] = []
    for instance in assembly.instances:
        part = instance.part
        if part.id in seen:
            continue
        component = Component(
            name=_identifier(part.id),
            note=f"{part.name} ({part.category}, {part.standard})",
        )
        for key, value in sorted(part.parameters.items()):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            component.parameters.append(Parameter(
                name=_identifier(key), quantity=_quantity_for(key),
                value=Value(kind="exact", si_value=float(value),
                            dimension=_quantity_for(key),
                            note="from the Franklin catalogue")))
        if part.mass_kg is not None:
            component.parameters.append(Parameter(
                name="mass", quantity="Mass",
                value=Value(kind="exact", si_value=float(part.mass_kg),
                            unit="kg", dimension="Mass")))
        equations, missing, resolved = equations_for(part)
        if equations:
            for port_name, domain in _DOMAIN_PORTS.get(part.category, []):
                component.ports.append(
                    Port(name=port_name, domain=domain))  # type: ignore[arg-type]
            component.equations = equations
            # The canonical names the equations use, bound to whatever spelling
            # the catalogue actually had.
            existing = {p.name for p in component.parameters}
            for canonical, value in sorted(resolved.items()):
                if canonical in existing:
                    continue
                component.parameters.append(Parameter(
                    name=canonical, quantity=_quantity_for(canonical + "_x"),
                    value=Value(kind="exact", si_value=value,
                                dimension=_quantity_for(canonical + "_x"),
                                note="canonical alias of a catalogue "
                                     "parameter")))
        else:
            # No ports either. A part with ports and no constitutive law
            # contributes unknowns nothing constrains, and the whole system
            # then reports as underdetermined because of a part that simply
            # has no physics recorded.
            passive.append({
                "part": part.id, "category": part.category,
                "missing": missing,
                "why": ("no equation template for this category"
                        if not missing else
                        f"the template needs {missing}, which this part does "
                        "not record")})
        seen[part.id] = component
        design.components.append(component)

    for instance in assembly.instances:
        design.instances.append(Instance(
            name=_identifier(instance.instance_id),
            component=_identifier(instance.part.id)))

    # Mates become connections only where both sides carry a domain port. A
    # bolted joint between two brackets is a mate and not a FEL connection:
    # there is no effort/flow pair across it to write an equation about.
    for mate in assembly.mates:
        endpoints = _mate_endpoints(mate, assembly, seen)
        if endpoints:
            design.connections.append(Connection(
                name=_identifier(f"{endpoints[0]}_{endpoints[1]}"),
                endpoints=list(endpoints),
                note=f"from Franklin mate ({getattr(mate, 'kind', '?')})"))

    for record in assembly.requirement_records:
        try:
            from ..hardware.requirements import Requirement as FranklinRequirement

            parsed = FranklinRequirement.model_validate(record)
        except Exception:  # noqa: BLE001 - a malformed record is not fatal
            continue
        design.requirements.append(requirement_from_franklin(parsed))

    if passive:
        design.assumptions.append(Assumption(
            name="passive_parts",
            statement=(f"{len(passive)} part(s) contribute geometry but no "
                       "constitutive law and are absent from any system solve: "
                       + ", ".join(sorted({row['category']
                                           for row in passive}))),
            rationale=("recorded so an underdetermined system points at the "
                       "parts that caused it rather than at the solver")))

    design.assumptions.append(Assumption(
        name="franklin_model",
        statement=("the Franklin model — collision proxies, catalogue "
                   "parameters and mate topology — represents the built "
                   "article"),
        rationale=("carried explicitly so evidence derived from Franklin "
                   "checks cites it, and goes stale when the model changes")))

    return design


def _mate_endpoints(mate: Any, assembly: Any,
                    components: dict[str, Component]) -> tuple[str, str] | None:
    """Find a domain-carrying port pair for a mate, if there is one.

    A Franklin mate joins ``child.child_port`` to ``parent.parent_port``, and
    its ports are *geometric* — mounting faces, bores, shaft ends. A FEL
    connection is an *energy* junction. Most mates are neither: bolting a
    bracket to a rail is a real attachment with no effort/flow pair across it,
    and inventing one would put a conservation equation where no energy flows.

    So only mates between two parts that both carry a port in the same domain
    become connections, and the FEL port chosen is that domain's first port.
    """

    child = getattr(mate, "child", None)
    parent = getattr(mate, "parent", None)
    if not child or not parent:
        return None

    def lookup(instance_id: str) -> Component | None:
        instance = next((i for i in assembly.instances
                         if i.instance_id == instance_id), None)
        if instance is None:
            return None
        return components.get(instance.part.id)

    child_component = lookup(child)
    parent_component = lookup(parent)
    if child_component is None or parent_component is None:
        return None
    if not child_component.ports or not parent_component.ports:
        return None

    shared = {p.domain for p in child_component.ports} & {
        p.domain for p in parent_component.ports}
    if not shared:
        return None
    # Mechanical when available: a mate is a physical attachment first, and a
    # shared thermal or electrical path is a consequence of it rather than the
    # thing the mate records.
    domain = "mechanical" if "mechanical" in shared else sorted(shared)[0]

    child_port = next(p for p in child_component.ports if p.domain == domain)
    parent_port = next(p for p in parent_component.ports if p.domain == domain)
    return (f"{_identifier(child)}.{child_port.name}",
            f"{_identifier(parent)}.{parent_port.name}")


def _identifier(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text)
    return cleaned if cleaned[:1].isalpha() or cleaned[:1] == "_" \
        else f"p_{cleaned}"


#: Catalogue parameter names carry their unit in the name, which is the only
#: dimensional information Franklin records about them.
_SUFFIX_QUANTITY: list[tuple[str, str]] = [
    ("_kg_m3", "Density"), ("_kg", "Mass"), ("_m3", "Volume"),
    ("_m2", "Area"), ("_mm", "Length"), ("_m", "Length"),
    ("_n_m", "Stiffness"), ("_nm", "Torque"), ("_n", "Force"),
    ("_hz", "Frequency"), ("_rpm", "Frequency"), ("_v", "Voltage"),
    ("_a", "Current"), ("_w", "Power"), ("_ohm", "Resistance"),
    ("_pa", "Pressure"), ("_k", "Temperature"), ("_c", "Temperature"),
    ("_s", "Time"), ("_deg", "Angle"), ("_rad", "Angle"),
    ("_k_w", "ThermalResistance"), ("_ah", "Charge"),
]


def _quantity_for(name: str) -> str:
    lowered = name.lower()
    for suffix, quantity in _SUFFIX_QUANTITY:
        if lowered.endswith(suffix):
            return quantity
    return "Dimensionless"


# --------------------------------------------------------------------- #
# Franklin catalogue -> FEL catalogue
# --------------------------------------------------------------------- #


def catalog_entry_from_part(part: Any) -> Any:
    """A Franklin catalogue part as a FEL catalogue entry.

    This is what turns the FEL catalogue from three hand-written examples into
    something that accumulates: Franklin already has 86 parts with geometry,
    materials and parameters, and they arrive here with their provenance stated
    rather than assumed.

    Every imported parameter is marked ``declared``, mapping to ``assumed``.
    That is not pessimism — Franklin's catalogue does not record whether a
    number is a typical, a limit or a measurement, and inventing a stronger
    provenance during an import is exactly how an unsupported claim gets laundered.
    """

    from .catalog import CatalogEntry, Spec

    geometry: dict[str, Spec] = {}
    models: dict[str, dict[str, Spec]] = {}

    if part.mass_kg is not None:
        geometry["mass"] = Spec(
            name="mass", nominal=float(part.mass_kg), unit="kg",
            dimension="Mass", source="declared",
            citation=f"Franklin catalogue {part.id}")

    for key, value in sorted(part.parameters.items()):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        quantity = _quantity_for(key)
        domain = _domain_for_quantity(quantity)
        spec = Spec(name=_identifier(key), nominal=float(value), unit="",
                    dimension=quantity, source="declared",
                    citation=f"Franklin catalogue {part.id}",
                    conditions="imported; Franklin does not record whether "
                               "this is a typical, a limit or a measurement")
        if domain == "geometry":
            geometry[spec.name] = spec
        else:
            models.setdefault(domain, {})[spec.name] = spec

    return CatalogEntry(
        part_number=part.id,
        manufacturer=part.standard or "unspecified",
        category=part.category,
        geometry=geometry,
        models=models,
        datasheet=f"Franklin catalogue: {part.name}",
        revision="imported",
        note=("imported from the Franklin catalogue; every parameter is "
              "`declared` because the source does not distinguish a typical "
              "from a guaranteed limit"),
    )


def _domain_for_quantity(quantity: str) -> str:
    if quantity in {"Length", "Area", "Volume", "Angle"}:
        return "geometry"
    if quantity in {"Voltage", "Current", "Resistance", "Charge", "Power"}:
        return "electrical"
    if quantity in {"Temperature", "ThermalResistance"}:
        return "thermal"
    return "mechanical"


def import_franklin_catalogue(*, categories: list[str] | None = None
                              ) -> dict[str, Any]:
    """Import Franklin's catalogue into FEL's, and report what came across."""

    from ..hardware.catalogue import CATALOGUE
    from .catalog import CATALOG

    wanted = set(categories or [])
    imported, skipped = [], []
    for identifier, factory in sorted(CATALOGUE.items()):
        if identifier in CATALOG:
            skipped.append({"part": identifier,
                            "why": "already present in the FEL catalogue"})
            continue
        try:
            # Franklin's catalogue maps a name to a *builder*, because most
            # entries are families parameterised by designation. Importing the
            # default instance of each is the honest reading: it is one real
            # part, not the family, and it says which designation it is.
            part = factory()
        except Exception as error:  # noqa: BLE001
            skipped.append({"part": identifier,
                            "why": f"could not build a default instance: "
                                   f"{error}"})
            continue
        if wanted and part.category not in wanted:
            continue
        try:
            entry = catalog_entry_from_part(part)
        except Exception as error:  # noqa: BLE001
            skipped.append({"part": identifier, "why": str(error)})
            continue
        CATALOG[entry.part_number] = entry
        imported.append({"part": entry.part_number, "family": identifier,
                         "category": part.category,
                         "parameters": sum(len(t) for t in entry.models.values())
                         + len(entry.geometry)})

    return {
        "schema": "fel.bridge.catalogue_import.v1",
        "imported": imported, "skipped": skipped,
        "total": len(CATALOG),
        "note": (
            "every imported parameter is `declared`, which maps to `assumed`. "
            "A part that needs to back a bounded claim has to have its "
            "datasheet read and its guaranteed limits recorded explicitly; the "
            "import cannot do that for you."
        ),
    }


# --------------------------------------------------------------------- #
# whole-session bridge
# --------------------------------------------------------------------- #


def design_from_session(session: Any, *, name: str = "") -> Design:
    """Express a live Franklin design session as a FEL design."""

    editor = getattr(session, "editor", session)
    assembly = getattr(editor, "assembly", None)
    if assembly is None:
        raise FelError(
            "this session has no assembly to express; open a design and add "
            "parts before bridging it"
        )
    return design_from_assembly(assembly, name=name or f"session_{
        getattr(session, 'session_id', 'design')}")


def ingest_requirement_report(design: Design, report: Any, *,
                              graph: Any = None,
                              status: str = "external_fea",
                              source: str = "franklin") -> dict[str, Any]:
    """Turn a Franklin requirement report into FEL evidence.

    This is the payoff. Franklin's checkers already produce a measurement, a
    target and a verdict for every requirement they evaluate; that is precisely
    an evidence node. Once they land in the graph, FEL's coverage report,
    staleness tracking and release gate apply to Franklin's own results — and
    the assurance they arrive at is the mapped one, not a flattering guess.
    """

    from .evidence import EvidenceGraph, EvidenceNode

    graph = graph or EvidenceGraph(design)
    known = {r.name for r in design.requirements}

    # Franklin's session methods return plain dicts while its internal API
    # returns models. Accept both rather than making every caller remember
    # which one they are holding.
    rows = report.get("results", []) if isinstance(report, dict) \
        else report.results

    added, unmatched = [], []
    for row in rows:
        result = _ResultView(row) if isinstance(row, dict) else row
        if result.id not in known:
            unmatched.append({
                "result": result.id,
                "why": ("the FEL design states no requirement with this id; "
                        "bridge the assembly first so its requirement records "
                        "come across"),
            })
            continue
        reference = evidence_from_result(result, source=source, status=status)
        node = EvidenceNode(
            identifier=f"franklin:{result.kind}:{result.id}",
            kind="solver",
            assurance=reference.assurance,
            source=source,
            supports=[result.id],
            under={"franklin_model": _revision_of(design, "franklin_model")},
            detail=reference.detail,
            value=result.measured,
            holds=bool(result.passed) if result.evaluated else None,
            provenance={"franklin_kind": result.kind,
                        "comparator": result.comparator,
                        "unit": result.unit,
                        "passed": result.passed,
                        "evaluated": result.evaluated},
        )
        graph.add(node)
        added.append(node.identifier)

    mapped = assurance_of(status)
    return {
        "schema": "fel.bridge.ingest.v1",
        "design": design.name,
        "evidence_added": added,
        "unmatched": unmatched,
        "assurance": mapped["assurance"],
        "mapping_note": mapped["note"],
        "coverage": graph.coverage(),
        "graph": graph,
    }


class _ResultView:
    """Attribute access over a Franklin result dict."""

    __slots__ = ("_row",)

    def __init__(self, row: dict[str, Any]) -> None:
        self._row = row

    def __getattr__(self, name: str) -> Any:
        if name not in self._row:
            # Defaults matching RequirementResult, so a partial row from an
            # older document does not crash the ingest.
            return {"evaluated": True, "passed": False, "measured": None,
                    "target": None, "unit": "", "comparator": "bool",
                    "detail": "", "note": "", "kind": "unknown",
                    "id": ""}.get(name)
        return self._row[name]


def _revision_of(design: Design, name: str) -> int:
    assumption = design.assumption(name)
    if assumption is None:
        design.assumptions.append(Assumption(
            name=name,
            statement="the Franklin model represents the built article"))
        return 1
    return assumption.revision


def bridge_session(session: Any, *, report: Any = None,
                   name: str = "") -> dict[str, Any]:
    """The whole bridge in one call: session to design, results to evidence."""

    from .evidence import EvidenceGraph

    design = design_from_session(session, name=name)
    graph = EvidenceGraph(design)
    ingested = None
    if report is not None:
        ingested = ingest_requirement_report(design, report, graph=graph)

    from .model import elaborate

    elaboration = elaborate(design)
    return {
        "schema": "fel.bridge.session.v1",
        "design": design.model_dump(mode="json"),
        "design_sha256": design.content_sha256(),
        "components": len(design.components),
        "instances": len(design.instances),
        "connections": len(design.connections),
        "requirements": [r.name for r in design.requirements],
        "elaboration": {
            "ok": elaboration["ok"],
            "diagnostics": elaboration["diagnostics"],
            "equations": len(elaboration["equations"]),
            "unknowns": len(elaboration["unknowns"]),
        },
        "ingested": None if ingested is None else {
            k: v for k, v in ingested.items() if k != "graph"},
        "note": (
            "the bridged design has ports but no constitutive equations, so it "
            "will not system-solve until they are supplied. That shows up as "
            "an underdetermined system rather than as a wrong answer."
        ),
    }
