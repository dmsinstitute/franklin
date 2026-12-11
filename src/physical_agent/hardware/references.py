"""The reference shelf, and citations on computed values.

:mod:`engineering_citations` cites *parts*: this bearing exists, here is the
page that says so. This module cites *calculations*: this number came from that
clause, under these assumptions.

The distinction matters because the failure modes differ. An uncited part is
unbuyable. An uncited calculation is worse — it looks like a result. A torque, a
deflection, an L10 life is a number on a screen whether it came from the right
formula, the wrong formula, or the right formula applied outside the range it
holds over. Recording the clause makes it checkable; recording the assumptions
makes it falsifiable.

Two rules are enforced rather than suggested.

**Assumptions are mandatory.** :class:`CitedComputation` refuses an empty
``assumptions`` list. Every closed-form result in engineering carries
conditions — small deflection, thin wall, fully developed flow, constant
temperature, adequate lubrication — and the conditions are what decide whether
the equation applies to the thing in front of you. A formula copied without
them is the standard way a coherent design fails in the shop.

**Copyright is a hard boundary.** Everything on the shelf except the NASA
handbook is a licensed work. A citation stores the locator and the *derived
value*, never the source text: :func:`cite_computation` refuses an excerpt from
a licensed reference outright and caps quotation from public-domain ones. A
citation a licensed reader can look up is worth more than a copy of the page,
and it is the only form that stays lawful.

A cited computation is ``declared`` evidence. It is not ``measured``, and it is
not ``computed`` unless Franklin ran the arithmetic itself — a number read off
a table is somebody else's calculation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

Licence = Literal["public_domain", "licensed", "standard_body"]

#: Longest verbatim quotation allowed, in characters, and only from a
#: public-domain source. Licensed works get zero: see :class:`Reference`.
MAX_EXCERPT_CHARS = 300

_REFERENCE_KEY = "cited_computations"


class Reference(BaseModel):
    """One work on the shelf."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    covers: str
    licence: Licence
    edition: str = ""
    #: How a locator into this work should look, so a citation can be checked
    #: for shape rather than only for presence.
    locator_hint: str = ""

    @property
    def quotable(self) -> bool:
        return self.licence == "public_domain"


#: The general layer. Deliberately short: a carefully chosen shelf covers most
#: of what a first robot needs, and the hard part was never obtaining the books.
SHELF: dict[str, Reference] = {
    item.id: item
    for item in (
        Reference(
            id="nasa_se",
            title="NASA Systems Engineering Handbook",
            covers=(
                "requirements, decomposition, trade studies, verification, "
                "validation, lifecycle"
            ),
            licence="public_domain",
            edition="SP-2016-6105 Rev 2",
            locator_hint="section number, e.g. 4.3",
        ),
        Reference(
            id="machinerys",
            title="Machinery's Handbook",
            covers=(
                "threads, fits, tolerances, fasteners, gears, bearings, "
                "materials, machining"
            ),
            licence="licensed",
            edition="32nd",
            locator_hint="edition + page, e.g. 32e p.1584",
        ),
        Reference(
            id="marks",
            title="Marks' Standard Handbook for Mechanical Engineers",
            covers="broad mechanical calculations and engineering data",
            licence="licensed",
            edition="12th",
            locator_hint="section, e.g. 5.2",
        ),
        Reference(
            id="shigley",
            title="Shigley's Mechanical Engineering Design",
            covers="shafts, bearings, gears, springs, bolts, fatigue and failure",
            licence="licensed",
            locator_hint="chapter.equation, e.g. 6-8",
        ),
        Reference(
            id="roark",
            title="Roark's Formulas for Stress and Strain",
            covers="closed-form beams, plates, columns, torsion",
            licence="licensed",
            edition="9th",
            locator_hint="table.case, e.g. 8.1 case 1a",
        ),
        Reference(
            id="aoe",
            title="The Art of Electronics",
            covers=(
                "practical circuit design, power conversion, interfaces, real "
                "component behaviour"
            ),
            licence="licensed",
            edition="3rd",
            locator_hint="section, e.g. 9.6.3",
        ),
        Reference(
            id="springer_robotics",
            title="Springer Handbook of Robotics",
            covers=(
                "kinematics, dynamics, control, sensing, manipulation, "
                "locomotion, planning"
            ),
            licence="licensed",
            edition="2nd",
            locator_hint="chapter, e.g. 3.4",
        ),
        Reference(
            id="iso",
            title="ISO standards",
            covers="fits, limits, threads, fasteners, bearing life, safety",
            licence="standard_body",
            locator_hint="standard + clause, e.g. ISO 286-1 table 1",
        ),
        Reference(
            id="franklin_geometry",
            title="Franklin assembly geometry (computed)",
            covers=(
                "mate travel, AABB edges, and other values Franklin computed "
                "from the live assembly — not a licensed handbook table"
            ),
            licence="public_domain",
            locator_hint="mutator:instance, e.g. widen_mate_for_travel:carriage",
        ),
    )
}


def list_references() -> list[dict[str, Any]]:
    """The shelf, with licence status stated for each entry."""

    return [item.model_dump(mode="json") for item in SHELF.values()]


class CitedComputation(BaseModel):
    """One number, the clause it came from, and what it assumes."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.cited_computation.v1"
    subject: str
    quantity: str
    value: float
    unit: str
    reference_id: str
    #: Where in the work: clause, table, equation number, page.
    locator: str
    #: The conditions under which the cited relation holds. Mandatory.
    assumptions: list[str] = Field(default_factory=list)
    #: ``read`` = taken from a table; ``computed`` = Franklin evaluated the
    #: cited relation itself. Only the second may claim computed evidence.
    method: Literal["read", "computed"] = "computed"
    excerpt: str = ""
    asserted_by: str = "unspecified"
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _check(self) -> CitedComputation:
        if self.physical_validation:
            raise ValueError("a citation cannot claim physical_validation=True")
        reference = SHELF.get(self.reference_id)
        if reference is None:
            raise ValueError(
                f"unknown reference {self.reference_id!r}; known: {sorted(SHELF)}"
            )
        if not self.locator.strip():
            raise ValueError(
                f"cite a locator into {reference.title} "
                f"({reference.locator_hint or 'clause or page'}): a citation "
                "nobody can look up is not a citation"
            )
        if not [item for item in self.assumptions if item.strip()]:
            raise ValueError(
                "state the assumptions the cited relation holds under. Every "
                "closed-form result carries conditions, and applying one "
                "outside them is the ordinary way a correct formula produces a "
                "wrong design"
            )
        if self.excerpt.strip():
            if not reference.quotable:
                raise ValueError(
                    f"{reference.title} is a {reference.licence} work: cite the "
                    "locator and the derived value, never the source text. Use "
                    "licensed access to read it; store what you concluded"
                )
            if len(self.excerpt) > MAX_EXCERPT_CHARS:
                raise ValueError(
                    f"excerpt is {len(self.excerpt)} characters; cap is "
                    f"{MAX_EXCERPT_CHARS} even for a public-domain source"
                )
        return self

    @property
    def evidence_status(self) -> str:
        """What a cited value is allowed to claim.

        ``declared`` either way. Reading a number off a table is somebody
        else's calculation, and running the cited relation yourself does not
        make the relation's applicability to this design a measured fact.
        """

        return "declared"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["reference_title"] = SHELF[self.reference_id].title
        payload["licence"] = SHELF[self.reference_id].licence
        payload["evidence_status"] = self.evidence_status
        return payload


def _bag(assembly: Assembly) -> list[dict[str, Any]]:
    bag = assembly.parameter_records.get(_REFERENCE_KEY)
    if not isinstance(bag, list):
        bag = []
        assembly.parameter_records[_REFERENCE_KEY] = bag
    return bag


@gated("physical_agent.hardware.references.cite_computation")
def cite_computation(
    assembly: Assembly,
    *,
    subject: str,
    quantity: str,
    value: float,
    unit: str,
    reference_id: str,
    locator: str,
    assumptions: list[str],
    method: Literal["read", "computed"] = "computed",
    excerpt: str = "",
    asserted_by: str = "unspecified",
    note: str = "",
) -> CitedComputation:
    """Attach a cited value to the design."""

    citation = CitedComputation(
        subject=subject,
        quantity=quantity,
        value=value,
        unit=unit,
        reference_id=reference_id,
        locator=locator,
        assumptions=list(assumptions),
        method=method,
        excerpt=excerpt,
        asserted_by=asserted_by,
        note=note,
    )
    bag = _bag(assembly)
    key = (subject, quantity)
    bag[:] = [
        row for row in bag if (row.get("subject"), row.get("quantity")) != key
    ]
    bag.append(citation.model_dump(mode="json"))
    return citation


def list_cited_computations(assembly: Assembly) -> list[CitedComputation]:
    return [CitedComputation.model_validate(row) for row in _bag(assembly)]


@gated("physical_agent.hardware.references.uncited_computations")
def uncited_computations(assembly: Assembly, quantities: list[str]) -> list[str]:
    """Which of the named quantities carry no citation.

    Takes the list of quantities the caller cares about rather than guessing:
    what needs a citation is a judgement about the design, and a checker that
    invented the list would either nag about everything or miss the one that
    mattered.
    """

    cited = {item.quantity for item in list_cited_computations(assembly)}
    return sorted(set(quantities) - cited)


@gated("physical_agent.hardware.references.citation_summary")
def citation_summary(assembly: Assembly) -> dict[str, Any]:
    citations = list_cited_computations(assembly)
    payload: dict[str, Any] = {
        "assembly_id": getattr(assembly, "id", ""),
        "citations": [item.as_dict() for item in citations],
        "count": len(citations),
        "shelf": list_references(),
        "physical_validation": False,
        "not_included": [
            "no retrieval: Franklin does not fetch or search these works",
            "a cited value is declared evidence, never measured",
            "licensed works are cited by locator; their text is not stored",
        ],
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "MAX_EXCERPT_CHARS",
    "SHELF",
    "CitedComputation",
    "Licence",
    "Reference",
    "citation_summary",
    "cite_computation",
    "list_cited_computations",
    "list_references",
    "uncited_computations",
]
