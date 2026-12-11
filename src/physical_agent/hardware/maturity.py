"""Design maturity: which evidence classes a design is allowed to rest on.

Franklin already knew how good every number was. What it had no way to say was
how good the numbers *needed* to be, so the question "is this ready?" had no
answer and the checks that would have caught an unfinished design were
individually optional. ``require_continuous_evidence`` was a flag somebody had
to remember to set, and the failure mode was silent: a design passed with its
motor's continuous rating missing, its winding resistance quoted at the wrong
ambient, and its geometry a labelled box, because nothing had been asked to
object.

A maturity stage is a contract on evidence classes. It does not add checks — it
states the standard the existing checks are held to, so the same design can be
legitimately complete at ``concept`` and legitimately blocked at ``release``.

``concept``
    Estimates are fine. The question is whether the thing could work at all, so
    blocking on a missing datasheet would only stop the work that decides
    whether the datasheet is worth chasing. Only ``missing`` blocks, and only
    where a missing value means a check never ran.

``detailed``
    The design is being committed to. Anything load-bearing needs a published
    manufacturer figure or better: torque, mass, structural capacity,
    electrical ratings. Estimates survive only where nothing has been chosen
    yet.

``release``
    Somebody will build it and stand next to it. The quantities that hurt when
    they are wrong need a measurement with an artifact behind it, not a
    catalogue promise: continuous torque, structural margin, thermal limits.

The ladder is deliberately short and the rules are data, not code, so the
argument about where a given quantity belongs happens in one table that can be
read and disputed rather than scattered across the checkers.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

Stage = Literal["concept", "detailed", "release"]

STAGES: tuple[Stage, ...] = ("concept", "detailed", "release")

#: Evidence classes in ascending strength. A requirement of ``manufacturer``
#: is met by ``manufacturer`` or ``measured``, never by ``estimated``.
#:
#: ``handbook`` and ``nominal`` come from :mod:`materials`, which has its own
#: provenance words. They are mapped here rather than renamed there: a handbook
#: density is a published reference figure and ranks with ``declared``; a
#: nominal one is a plausible value for a family of materials, which is an
#: estimate whatever confidence it is quoted with. Leaving them unmapped scored
#: every density as ``missing`` and made the whole ladder fail at concept.
STRENGTH: dict[str, int] = {
    "missing": 0,
    "estimated": 1,
    "nominal": 1,
    "declared": 2,
    "computed": 2,
    "handbook": 2,
    # A payload mass the requirement itself stated. It is not an estimate of
    # anything — it is the specification, and the strongest claim available
    # about a load nobody has built yet.
    "provided_requirement": 2,
    "external_fea": 3,
    "manufacturer": 4,
    "published": 4,
    "measured": 5,
}

#: Geometry fidelities map onto the same ladder: an envelope is an estimate of
#: the shape however precisely its dimensions were published.
GEOMETRY_STRENGTH: dict[str, int] = {
    "missing": 0,
    "envelope_estimated": 1,
    "envelope_published": 2,
    "shape_synthetic": 2,
    "shape_vendor": 4,
}


class Rule(BaseModel):
    """One quantity, and the weakest evidence each stage will accept."""

    model_config = ConfigDict(extra="forbid")

    quantity: str
    #: Human sentence for why this matters, shown when it blocks.
    because: str
    concept: str = "missing"
    detailed: str = "estimated"
    release: str = "estimated"

    def required(self, stage: Stage) -> str:
        return getattr(self, stage)


#: The ladder itself. Each row is an argument someone can disagree with in one
#: place, rather than a policy buried in a checker.
RULES: tuple[Rule, ...] = (
    Rule(
        quantity="continuous_torque",
        because=(
            "a drive sized on peak or stall torque runs until it overheats, "
            "and the catalogue figure is a promise about a motor rather than "
            "about this stack"
        ),
        concept="estimated",
        detailed="manufacturer",
        release="measured",
    ),
    Rule(
        quantity="mass",
        because="mass drives every load, every torque, and the power budget",
        concept="estimated",
        detailed="declared",
        release="measured",
    ),
    Rule(
        quantity="geometry",
        because=(
            "an envelope is enough to check clearance and mass, and not enough "
            "to make the part or to trust an interference result at a fit"
        ),
        concept="envelope_estimated",
        detailed="envelope_published",
        release="shape_vendor",
    ),
    Rule(
        quantity="structural",
        because="deflection and margin decide whether the frame holds the load",
        concept="missing",
        detailed="estimated",
        release="external_fea",
    ),
    Rule(
        quantity="thermal",
        because=(
            "winding temperature is what actually limits continuous duty, and "
            "a lumped model is an assumption about mounting and airflow"
        ),
        concept="missing",
        detailed="estimated",
        release="measured",
    ),
    Rule(
        quantity="material_density",
        because="every geometric mass rests on it",
        concept="estimated",
        detailed="declared",
        release="declared",
    ),
)

RULES_BY_QUANTITY: dict[str, Rule] = {item.quantity: item for item in RULES}


class Gap(BaseModel):
    """One quantity that does not reach the stage's standard."""

    model_config = ConfigDict(extra="forbid")

    quantity: str
    subject: str
    observed: str
    required: str
    because: str
    blocking: bool = True

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class MaturityReport(BaseModel):
    """Whether a design meets the standard for a stage, and what is short."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str = ""
    stage: Stage = "concept"
    passed: bool = False
    gaps: list[Gap] = Field(default_factory=list)
    #: Quantities that met the bar, so the report says what is settled and not
    #: only what is missing.
    satisfied: list[str] = Field(default_factory=list)
    #: The strongest stage this design would pass right now.
    highest_stage_met: Stage | None = None
    physical_validation: bool = False
    fidelity: str = "evidence_class_contract"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["gap_count"] = len(self.gaps)
        payload["artifact_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        return payload


def _strength(value: str, *, geometry: bool = False) -> int:
    table = GEOMETRY_STRENGTH if geometry else STRENGTH
    return table.get(str(value or "missing"), 0)


@gated("physical_agent.hardware.maturity.observed_evidence")
def observed_evidence(assembly: Assembly) -> list[tuple[str, str, str]]:
    """Every ``(quantity, subject, evidence_class)`` the assembly can show.

    Reads what the parts and the ledger already record rather than asking for a
    parallel declaration, so a design does not have to be annotated twice to be
    graded.
    """

    from .ledger import list_measurements
    from .materials import density_provenance

    found: list[tuple[str, str, str]] = []
    for instance in assembly.instances:
        part = instance.part
        parameters = part.parameters or {}
        name = instance.instance_id

        # A mass allowance is a declared budget line, not a part: a payload
        # somebody will bolt on later, or a wiring estimate. Grading it for
        # geometry and density asks a placeholder to have a shape and a
        # material, which it never will, and buries the real gaps under
        # entries nobody can close.
        if not part.solids and part.mass_kg is not None:
            found.append(("mass", name, str(parameters.get("mass_status") or "declared")))
            continue

        status = parameters.get("continuous_torque_status")
        if status:
            found.append(("continuous_torque", name, str(status)))

        # Catalogue parts do not stamp a mass: it is derived from geometry and
        # density at read time, so ``mass_kg`` being None is the normal case
        # rather than an absence of evidence. Grade what actually determines
        # the number — a declaration if the author gave one, otherwise the
        # density the geometric estimate rests on.
        if parameters.get("mass_status"):
            found.append(("mass", name, str(parameters["mass_status"])))
        elif part.mass_kg is not None:
            found.append(("mass", name, "declared"))
        else:
            provenance = density_provenance(part.material)
            found.append(
                (
                    "mass",
                    name,
                    "estimated" if provenance.get("density_kg_m3") else "missing",
                )
            )

        provenance = density_provenance(part.material)
        found.append(
            ("material_density", name, str(provenance.get("density_status") or "missing"))
        )

        found.append(("geometry", name, _geometry_fidelity(part)))
    return _finish(found, assembly, list_measurements)


def _geometry_fidelity(part: Any) -> str:
    """How much is known about one part's shape.

    A grounded aerial record carries this explicitly. Everything else is
    classified by what it is made of: an imported STEP is the vendor's outline,
    a B-rep or a set of constructive primitives is Franklin's own model of a
    standard part — a real shape, but one nobody in the supply chain has
    confirmed — and a part with no geometry at all is a mass allowance.
    """

    parameters = getattr(part, "parameters", None) or {}
    evidence = parameters.get("geometry_evidence")
    if isinstance(evidence, dict) and evidence.get("geometry_fidelity"):
        return str(evidence["geometry_fidelity"])
    if getattr(part, "standard", "") == "step_import":
        return "shape_vendor"
    if getattr(part, "display_mesh", None) is not None:
        return "shape_synthetic"
    if getattr(part, "solids", None):
        return "shape_synthetic"
    return "missing"


def _finish(
    found: list[tuple[str, str, str]], assembly: Assembly, list_measurements: Any
) -> list[tuple[str, str, str]]:

    from .evidence import list_evidence

    for record in list_evidence(assembly):
        if record.kind == "structural_fea":
            found.append(("structural", record.subject or record.id, record.status))
        elif record.kind == "thermal_soak":
            found.append(("thermal", record.subject or record.id, record.status))
        elif record.kind == "continuous_torque":
            found.append(("continuous_torque", record.subject or record.id, record.status))

    # A recorded physical measurement upgrades its own quantity, which is the
    # entire point of taking one.
    for measurement in list_measurements(assembly):
        quantity = measurement.quantity.rsplit("_", 1)[0]
        for candidate in (measurement.quantity, quantity):
            if candidate in RULES_BY_QUANTITY:
                found.append((candidate, measurement.subject, measurement.evidence_status))
                break
    return found


def _strongest(
    observations: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """Keep the best evidence per subject and quantity.

    A subject can be observed more than once — a part's mass is estimated from
    geometry *and*, once somebody weighs it, recorded as a measurement. Grading
    both meant the estimate went on failing beside the measurement that
    superseded it, so weighing a part added a passing entry without removing
    the gap, and no amount of measuring could move a design to ``release``.
    That defeats the entire point of the ladder: better evidence has to
    displace worse, not accumulate next to it.
    """

    best: dict[tuple[str, str], tuple[str, str, str]] = {}
    for quantity, subject, observed in observations:
        key = (quantity, subject)
        geometry = quantity == "geometry"
        current = best.get(key)
        if current is None or _strength(observed, geometry=geometry) > _strength(
            current[2], geometry=geometry
        ):
            best[key] = (quantity, subject, observed)
    return sorted(best.values())


def _grade(
    observations: list[tuple[str, str, str]], stage: Stage
) -> tuple[list[Gap], set[str]]:
    """Split one set of observations into gaps and satisfied entries."""

    gaps: list[Gap] = []
    satisfied: set[str] = set()
    for quantity, subject, observed in _strongest(observations):
        rule = RULES_BY_QUANTITY.get(quantity)
        if rule is None:
            continue
        geometry = quantity == "geometry"
        required = rule.required(stage)
        if _strength(observed, geometry=geometry) >= _strength(
            required, geometry=geometry
        ):
            satisfied.add(f"{quantity}:{subject}")
            continue
        gaps.append(
            Gap(
                quantity=quantity,
                subject=subject,
                observed=str(observed or "missing"),
                required=required,
                because=rule.because,
            )
        )
    return gaps, satisfied


@gated("maturity.evaluate_maturity")
def evaluate_maturity(assembly: Assembly, stage: Stage = "concept") -> MaturityReport:
    """Grade a design against one stage's evidence contract."""

    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {list(STAGES)}")

    # Observations are read once and graded against every stage. Calling this
    # function recursively to find the highest stage met was an unbounded loop:
    # each stage re-entered the others.
    observations = observed_evidence(assembly)
    gaps, satisfied = _grade(observations, stage)

    highest: Stage | None = None
    for candidate in STAGES:
        candidate_gaps, _ = _grade(observations, candidate)
        if candidate_gaps:
            break
        highest = candidate

    return MaturityReport(
        assembly_id=getattr(assembly, "id", ""),
        stage=stage,
        passed=not gaps,
        gaps=sorted(gaps, key=lambda item: (item.quantity, item.subject)),
        satisfied=sorted(satisfied),
        highest_stage_met=highest,
    )


@gated("physical_agent.hardware.maturity.maturity_summary")
def maturity_summary(assembly: Assembly, stage: Stage = "concept") -> dict[str, Any]:
    payload = evaluate_maturity(assembly, stage).as_dict()
    payload["stages"] = list(STAGES)
    payload["rules"] = [item.model_dump(mode="json") for item in RULES]
    payload["not_included"] = [
        "a stage grades evidence class, not correctness: passing release means "
        "the numbers are backed, not that the design is right",
        "physical_validation stays false; a measured quantity is not a "
        "qualified system",
    ]
    return payload


__all__ = [
    "GEOMETRY_STRENGTH",
    "RULES",
    "RULES_BY_QUANTITY",
    "STAGES",
    "STRENGTH",
    "Gap",
    "MaturityReport",
    "Rule",
    "Stage",
    "_strongest",
    "evaluate_maturity",
    "maturity_summary",
    "observed_evidence",
]
