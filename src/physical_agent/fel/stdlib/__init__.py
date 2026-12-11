"""``FEL.*`` — the engineering standard library.

Each module is a domain: component templates with typed ports, and *relations*
— named physical laws with declared dimensions, validity conditions and the
assurance the relation itself can support.

The validity conditions are the reason relations are objects rather than
functions. A beam formula is not true; it is true for slender beams in small
deflection, and a library that hands back a number without saying so is how a
plate gets analysed as a beam. Every relation here states what it assumes, and
:meth:`Relation.evaluate` refuses — with the specific violated condition — when
the inputs leave the region where the formula holds.

Modules map to the specification's names directly:

======================  ==========================
``FEL.Mechanical``      :mod:`.mechanical`
``FEL.Electrical``      :mod:`.electrical`
``FEL.Thermal``         :mod:`.thermal`
``FEL.Acoustics``       :mod:`.acoustics`
``FEL.Controls``        :mod:`.controls`
``FEL.Manufacturing``   :mod:`.manufacturing`
``FEL.Reliability``     :mod:`.reliability`
``FEL.Bioengineering``  :mod:`.bioengineering`
``FEL.Fluid``           :mod:`.fluid`
``FEL.Materials``       :mod:`.materials`
======================  ==========================

:mod:`.materials` is shaped differently from the rest — it holds property
*ranges* with provenance rather than relations — because a material property is
data with an uncertainty and a source, and flattening it to a number is the
single most common way a margin becomes fictional.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..model import Assurance, Component, FelError

__all__ = [
    "Relation", "Condition", "Library", "LIBRARIES", "register", "get_library",
    "resolve", "search",
]


@dataclass(frozen=True)
class Condition:
    """A validity condition on a relation, with the reason it exists."""

    name: str
    test: Callable[[dict[str, float]], bool]
    message: str
    #: ``error`` means the formula does not apply. ``downgrade`` means it
    #: applies but its result should not be treated as settled.
    severity: str = "error"
    to: Assurance = "assumed"


@dataclass
class Relation:
    """A named physical law: inputs, dimensions, validity, and a ceiling."""

    name: str
    module: str
    summary: str
    inputs: dict[str, str]          # name -> dimension symbol
    output: str                     # dimension symbol
    formula: Callable[[dict[str, Any]], Any]
    conditions: list[Condition] = field(default_factory=list)
    max_assurance: Assurance = "simulated"
    reference: str = ""

    @property
    def qualified_name(self) -> str:
        return f"{self.module}.{self.name}"

    def check(self, values: dict[str, float]) -> list[dict[str, Any]]:
        """Every violated condition, not just the first."""

        missing = [name for name in self.inputs if name not in values]
        if missing:
            raise FelError(
                f"{self.qualified_name} needs {sorted(missing)}; got "
                f"{sorted(values)}"
            )
        problems = []
        for condition in self.conditions:
            try:
                held = bool(condition.test(values))
            except (ZeroDivisionError, ValueError):
                held = False
            if not held:
                problems.append({
                    "condition": condition.name, "severity": condition.severity,
                    "message": condition.message, "to": condition.to,
                })
        return problems

    def evaluate(self, values: dict[str, Any]) -> dict[str, Any]:
        """Apply the relation, refusing outside its region of validity."""

        numeric = {k: v for k, v in values.items()
                   if isinstance(v, (int, float))}
        problems = self.check(numeric) if numeric else []
        fatal = [p for p in problems if p["severity"] == "error"]
        if fatal:
            return {
                "ok": False, "relation": self.qualified_name, "value": None,
                "assurance": "unresolved", "violations": problems,
                "reason": "; ".join(p["message"] for p in fatal),
            }
        assurance = self.max_assurance
        for problem in problems:
            assurance = problem["to"]
        return {
            "ok": True, "relation": self.qualified_name,
            "value": self.formula(values), "dimension": self.output,
            "assurance": assurance, "violations": problems,
            "reference": self.reference,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.qualified_name, "summary": self.summary,
            "inputs": self.inputs, "output": self.output,
            "max_assurance": self.max_assurance, "reference": self.reference,
            "conditions": [
                {"name": c.name, "message": c.message, "severity": c.severity}
                for c in self.conditions
            ],
        }


@dataclass
class Library:
    """One ``FEL.*`` module."""

    name: str
    summary: str
    components: list[Component] = field(default_factory=list)
    relations: dict[str, Relation] = field(default_factory=dict)
    #: Only ``FEL.Materials`` populates this: property ranges keyed by material.
    materials: dict[str, Any] = field(default_factory=dict)

    def relation(self, name: str) -> Relation:
        found = self.relations.get(name)
        if found is None:
            raise FelError(
                f"{self.name} has no relation {name!r}; it provides "
                f"{sorted(self.relations)}"
            )
        return found

    def component(self, name: str) -> Component:
        found = next((c for c in self.components if c.name == name), None)
        if found is None:
            raise FelError(
                f"{self.name} has no component {name!r}; it provides "
                f"{sorted(c.name for c in self.components)}"
            )
        return found.model_copy(deep=True)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "summary": self.summary,
            "components": [c.name for c in self.components],
            "relations": [r.as_dict() for r in self.relations.values()],
            "materials": sorted(self.materials),
        }


LIBRARIES: dict[str, Library] = {}


def register(library: Library) -> Library:
    LIBRARIES[library.name] = library
    return library


def get_library(name: str) -> Library:
    _load_all()
    if name in LIBRARIES:
        return LIBRARIES[name]
    raise FelError(f"no library {name!r}; loaded: {sorted(LIBRARIES)}")


def resolve(qualified: str) -> Relation:
    """``FEL.Mechanical.beam_tip_deflection`` -> the relation."""

    module, _, relation = qualified.rpartition(".")
    return get_library(module).relation(relation)


def search(term: str) -> list[dict[str, Any]]:
    """Find relations by name or summary. Used by the CLI and the MCP surface."""

    _load_all()
    needle = term.lower()
    return [
        relation.as_dict()
        for library in LIBRARIES.values()
        for relation in library.relations.values()
        if needle in relation.name.lower() or needle in relation.summary.lower()
    ]


_LOADED = False


def _load_all() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import (  # noqa: F401
        acoustics, bioengineering, controls, electrical, fluid, manufacturing,
        materials, mechanical, reliability, thermal,
    )
