"""Component contracts, and the composition rule that lets verification be reused.

This is the part that makes a library worth more than the language. A contract
says: *assuming* my environment stays inside these bounds, I *guarantee* these
properties. Once a motor, a gearbox and a bearing each carry one, assembling
them is not a new physics problem — it is a discharge problem. Each component's
assumptions must be discharged by what its neighbours guarantee, and whatever is
left over is the only thing that still needs solving.

The rule is the standard assume/guarantee one, and its two halves matter for
different reasons:

*Composition is only sound if the obligations are actually discharged.* Two
components that each assume the other is fine compose to nothing. The circular
case is detected and refused rather than resolved optimistically, because the
optimistic resolution is exactly the reasoning that produces designs where every
part is within spec and the assembly is not.

*The composed assurance is the weakest link, not the average.* A gearbox with a
proved contract bolted to a motor with an assumed one yields an assumed chain.
Nothing else is defensible: the chain's guarantee cannot be better supported
than the worst thing it rests on.

What this buys is incrementality. Change the motor and only the obligations that
mentioned the motor need rechecking; :func:`impact_of_replacement` computes that
set, so a substitution costs the verification it actually invalidates rather
than a full re-derivation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from .interval import Interval
from .model import ASSURANCE_RANK, Assurance, FelError, Value

Direction = Literal["assumes", "guarantees"]


@dataclass(frozen=True)
class Bound:
    """A named quantity confined to a range, in SI."""

    quantity: str
    lower: float | None = None
    upper: float | None = None
    unit: str = ""
    dimension: str = "1"
    note: str = ""

    def covers(self, other: Bound) -> bool:
        """True when everything ``other`` permits, this also permits.

        The direction matters and is easy to get backwards: a guarantee
        discharges an assumption when the *guaranteed* range sits inside the
        *assumed* one. This is that test, read as ``assumption.covers(guarantee)``.
        """

        if self.dimension != other.dimension:
            return False
        if self.lower is not None:
            if other.lower is None or other.lower < self.lower:
                return False
        if self.upper is not None:
            if other.upper is None or other.upper > self.upper:
                return False
        return True

    def describe(self) -> str:
        if self.lower is not None and self.upper is not None:
            return f"{self.quantity} ∈ [{self.lower:g}, {self.upper:g}] {self.unit}"
        if self.upper is not None:
            return f"{self.quantity} ≤ {self.upper:g} {self.unit}"
        if self.lower is not None:
            return f"{self.quantity} ≥ {self.lower:g} {self.unit}"
        return f"{self.quantity} (unconstrained)"

    def as_dict(self) -> dict[str, Any]:
        return {"quantity": self.quantity, "lower": self.lower,
                "upper": self.upper, "unit": self.unit,
                "dimension": self.dimension, "note": self.note}

    @classmethod
    def from_value(cls, quantity: str, value: Value) -> Bound:
        low, high = value.bounds_si()
        return cls(quantity=quantity, lower=low, upper=high, unit=value.unit,
                   dimension=value.dimension)

    def to_interval(self, symbol: str | None = None) -> Interval:
        if self.lower is None or self.upper is None:
            raise FelError(
                f"{self.quantity} is one-sided, so it does not define an "
                "interval; a contract that needs to propagate it needs both ends"
            )
        return Interval.between(self.lower, self.upper, symbol or self.quantity,
                                self.dimension)


@dataclass
class Property:
    """A guaranteed fact about a component, and what supports it."""

    name: str
    bound: Bound
    assurance: Assurance = "assumed"
    #: How this was established: a solver name, a standard, a test report.
    support: str = ""
    #: Names of this contract's own assumptions the property depends on.
    depends_on: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "bound": self.bound.as_dict(),
                "assurance": self.assurance, "support": self.support,
                "depends_on": self.depends_on}


@dataclass
class Contract:
    """One component's assume/guarantee interface.

    ``assumes`` are conditions the environment must supply. ``guarantees`` are
    properties the component then provides. ``provenance`` records where the
    numbers came from — a datasheet, a test report, a solver run — because a
    contract whose source is unrecorded cannot be audited, and an unauditable
    contract is a comment.
    """

    component: str
    version: str = "1"
    assumes: dict[str, Bound] = field(default_factory=dict)
    guarantees: dict[str, Property] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)
    note: str = ""

    def digest(self) -> str:
        return hashlib.sha256(json.dumps({
            "component": self.component, "version": self.version,
            "assumes": {k: v.as_dict() for k, v in sorted(self.assumes.items())},
            "guarantees": {k: v.as_dict() for k, v in
                           sorted(self.guarantees.items())},
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    @property
    def weakest_assurance(self) -> Assurance:
        if not self.guarantees:
            return "unresolved"
        return min((p.assurance for p in self.guarantees.values()),
                   key=lambda a: ASSURANCE_RANK.get(a, 0))  # type: ignore[return-value]

    def as_dict(self) -> dict[str, Any]:
        return {
            "component": self.component, "version": self.version,
            "digest": self.digest(),
            "assumes": {k: v.as_dict() for k, v in self.assumes.items()},
            "guarantees": {k: v.as_dict() for k, v in self.guarantees.items()},
            "provenance": self.provenance, "note": self.note,
            "weakest_assurance": self.weakest_assurance,
        }


# --------------------------------------------------------------------- #
# composition
# --------------------------------------------------------------------- #


@dataclass
class Obligation:
    """One assumption of one component, and what (if anything) discharges it."""

    on: str                      # the component that assumes
    quantity: str
    assumed: Bound
    discharged_by: str = ""      # the component that guarantees it
    guarantee: Bound | None = None
    assurance: Assurance = "unresolved"
    status: Literal["discharged", "violated", "open"] = "open"
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "component": self.on, "quantity": self.quantity,
            "assumed": self.assumed.describe(),
            "discharged_by": self.discharged_by,
            "guarantee": self.guarantee.describe() if self.guarantee else None,
            "assurance": self.assurance, "status": self.status,
            "reason": self.reason,
        }


@dataclass
class Assembly:
    """A set of contracts wired together by a quantity-sharing map.

    ``wiring`` maps ``"instance.quantity"`` on the assuming side to
    ``"instance.quantity"`` on the guaranteeing side. Quantities not wired are
    looked up by name across the assembly, which is what makes the common case
    (a bus voltage everything shares) require no wiring at all.
    """

    name: str
    contracts: dict[str, Contract] = field(default_factory=dict)
    wiring: dict[str, str] = field(default_factory=dict)
    #: Bounds the environment supplies — the assembly's own assumptions.
    environment: dict[str, Bound] = field(default_factory=dict)

    def add(self, instance: str, contract: Contract) -> Assembly:
        self.contracts[instance] = contract
        return self

    # -- the discharge computation -------------------------------------- #

    def _find_guarantee(self, instance: str,
                        quantity: str) -> tuple[str, Property] | None:
        wired = self.wiring.get(f"{instance}.{quantity}")
        if wired:
            source, _, source_quantity = wired.partition(".")
            contract = self.contracts.get(source)
            if contract is None:
                raise FelError(
                    f"wiring points {instance}.{quantity} at {wired}, but "
                    f"{source!r} is not in this assembly"
                )
            found = contract.guarantees.get(source_quantity)
            if found is None:
                raise FelError(
                    f"wiring points {instance}.{quantity} at {wired}, which "
                    f"{source!r} does not guarantee; it guarantees "
                    f"{sorted(contract.guarantees)}"
                )
            return (source, found)

        candidates = [
            (other, contract.guarantees[quantity])
            for other, contract in self.contracts.items()
            if other != instance and quantity in contract.guarantees
        ]
        if len(candidates) > 1:
            raise FelError(
                f"{instance} assumes {quantity!r} and "
                f"{sorted(c for c, _ in candidates)} all guarantee it; wire it "
                "explicitly rather than letting the resolution be arbitrary"
            )
        return candidates[0] if candidates else None

    def obligations(self) -> list[Obligation]:
        rows: list[Obligation] = []
        for instance, contract in sorted(self.contracts.items()):
            for quantity, assumed in sorted(contract.assumes.items()):
                supplied = self.environment.get(quantity)
                if supplied is not None:
                    rows.append(_check(instance, quantity, assumed, "environment",
                                       supplied, "bounded"))
                    continue
                found = self._find_guarantee(instance, quantity)
                if found is None:
                    rows.append(Obligation(
                        on=instance, quantity=quantity, assumed=assumed,
                        status="open",
                        reason=(f"nothing in the assembly guarantees "
                                f"{quantity!r}, and the environment does not "
                                "supply it; this is the part still to be solved"),
                    ))
                    continue
                source, property_ = found
                rows.append(_check(instance, quantity, assumed, source,
                                   property_.bound, property_.assurance))
        return rows

    def cycles(self) -> list[list[str]]:
        """Dependency cycles among components, found rather than resolved."""

        edges: dict[str, set[str]] = {name: set() for name in self.contracts}
        for obligation in self.obligations():
            if obligation.discharged_by and \
                    obligation.discharged_by in self.contracts:
                edges[obligation.on].add(obligation.discharged_by)

        found: list[list[str]] = []
        state: dict[str, int] = {}
        stack: list[str] = []

        def walk(node: str) -> None:
            state[node] = 1
            stack.append(node)
            for neighbour in sorted(edges.get(node, ())):
                if state.get(neighbour, 0) == 0:
                    walk(neighbour)
                elif state.get(neighbour) == 1:
                    found.append(stack[stack.index(neighbour):] + [neighbour])
            stack.pop()
            state[node] = 2

        for node in sorted(edges):
            if state.get(node, 0) == 0:
                walk(node)
        return found

    def compose(self) -> dict[str, Any]:
        """Check the assembly and derive its own contract if it holds."""

        obligations = self.obligations()
        cycles = self.cycles()
        violated = [o for o in obligations if o.status == "violated"]
        open_ = [o for o in obligations if o.status == "open"]

        if cycles:
            return {
                "ok": False, "assembly": self.name,
                "reason": (
                    "the discharge graph has a cycle: "
                    + "; ".join(" -> ".join(c) for c in cycles)
                    + ". Each component's guarantee rests on the other's, so "
                    "nothing is established. Break the cycle by giving one "
                    "component a guarantee that does not depend on the other, "
                    "or by solving the loop as one unit."
                ),
                "cycles": cycles,
                "obligations": [o.as_dict() for o in obligations],
            }

        discharged = [o for o in obligations if o.status == "discharged"]
        # The composed assurance is the weakest thing anything rests on.
        chain = [o.assurance for o in discharged] + [
            p.assurance for c in self.contracts.values()
            for p in c.guarantees.values()
        ]
        composed_assurance: Assurance = min(
            chain, key=lambda a: ASSURANCE_RANK.get(a, 0)) if chain else "unresolved"  # type: ignore[assignment]

        # Exports are namespaced by instance, so two components guaranteeing
        # the same quantity both survive rather than one shadowing the other.
        exported: dict[str, Property] = {}
        for instance, contract in sorted(self.contracts.items()):
            for quantity, property_ in contract.guarantees.items():
                exported[f"{instance}.{quantity}"] = Property(
                    name=f"{instance}.{quantity}", bound=property_.bound,
                    assurance=min(  # type: ignore[arg-type]
                        (property_.assurance, composed_assurance),
                        key=lambda a: ASSURANCE_RANK.get(a, 0)),
                    support=f"composed via {self.name}",
                    depends_on=sorted({o.discharged_by for o in discharged
                                       if o.on == instance}),
                )

        residual = {o.quantity: o.assumed for o in open_}

        return {
            "ok": not violated,
            "assembly": self.name,
            "composed_assurance": composed_assurance,
            "assurance_note": (
                "the weakest link, not the average: a chain's guarantee cannot "
                "be better supported than the worst thing it rests on"
            ),
            "discharged": len(discharged),
            "violated": [o.as_dict() for o in violated],
            "open": [o.as_dict() for o in open_],
            "obligations": [o.as_dict() for o in obligations],
            "exports": {k: v.as_dict() for k, v in exported.items()},
            "residual_assumptions": {k: v.describe() for k, v in
                                     residual.items()},
            "verdict": (
                f"{len(discharged)} of {len(obligations)} obligations "
                "discharged; " + (
                    "the assembly holds"
                    if not violated and not open_ else
                    f"{len(violated)} violated and {len(open_)} still open"
                )
            ),
        }

    def as_contract(self) -> Contract:
        """The assembly's own contract, for use one level up.

        This is what makes the library compositional rather than merely
        organised: a verified assembly becomes a component, and the level above
        reuses its guarantees without reopening its internals.
        """

        result = self.compose()
        if not result["ok"]:
            raise FelError(
                f"{self.name} does not compose, so it has no contract to "
                f"export: {result.get('reason') or result['verdict']}"
            )
        assumes = {
            o.quantity: o.assumed for o in self.obligations()
            if o.status == "open"
        }
        guarantees = {
            name: Property(name=name,
                           bound=Bound(**{**payload["bound"]}),
                           assurance=payload["assurance"],
                           support=payload["support"],
                           depends_on=payload["depends_on"])
            for name, payload in result["exports"].items()
        }
        return Contract(
            component=self.name, version="composed",
            assumes=assumes, guarantees=guarantees,
            provenance={"composition": f"{len(self.contracts)} contracts, "
                                       f"{result['discharged']} obligations "
                                       "discharged"},
            note=("exported from a composition; its guarantees are capped at "
                  f"{result['composed_assurance']!r}, the weakest support in "
                  "the chain"),
        )

    # -- incrementality -------------------------------------------------- #

    def impact_of_replacement(self, instance: str,
                              replacement: Contract) -> dict[str, Any]:
        """What rechecking a substitution actually costs.

        The value of contracts is that this set is usually small. A motor swap
        invalidates the obligations that cited the motor, not the whole design,
        and knowing which ones means the recheck is proportional to the change.
        """

        if instance not in self.contracts:
            raise FelError(f"{instance!r} is not in {self.name}")
        before = {(o.on, o.quantity): o for o in self.obligations()}
        original = self.contracts[instance]
        self.contracts[instance] = replacement
        try:
            after = {(o.on, o.quantity): o for o in self.obligations()}
            composed = self.compose()
        finally:
            self.contracts[instance] = original

        changed, broken, new = [], [], []
        for key, obligation in after.items():
            previous = before.get(key)
            if previous is None:
                new.append(obligation.as_dict())
            elif (previous.status != obligation.status
                  or previous.assurance != obligation.assurance
                  or previous.discharged_by != obligation.discharged_by):
                changed.append({"before": previous.as_dict(),
                                "after": obligation.as_dict()})
                if obligation.status != "discharged":
                    broken.append(obligation.as_dict())
        removed = [o.as_dict() for key, o in before.items() if key not in after]

        unaffected = [key for key in before if key in after
                      and before[key].status == after[key].status
                      and before[key].assurance == after[key].assurance]

        return {
            "instance": instance,
            "from": original.component, "to": replacement.component,
            "still_composes": composed["ok"],
            "changed": changed, "broken": broken, "new": new, "removed": removed,
            "unaffected_count": len(unaffected),
            "recheck_fraction": (len(changed) + len(new))
            / max(len(after), 1),
            "note": (
                "obligations not listed here were untouched by the "
                "substitution and keep the evidence they already had; that is "
                "the point of contracts"
            ),
        }


def _check(instance: str, quantity: str, assumed: Bound, source: str,
           guarantee: Bound, assurance: Assurance) -> Obligation:
    if assumed.dimension != guarantee.dimension:
        return Obligation(
            on=instance, quantity=quantity, assumed=assumed,
            discharged_by=source, guarantee=guarantee, assurance=assurance,
            status="violated",
            reason=(f"{source} guarantees {quantity!r} as "
                    f"{guarantee.dimension}, but {instance} assumes it as "
                    f"{assumed.dimension}; these are not the same quantity"),
        )
    if assumed.covers(guarantee):
        return Obligation(
            on=instance, quantity=quantity, assumed=assumed,
            discharged_by=source, guarantee=guarantee, assurance=assurance,
            status="discharged",
            reason=(f"{source} guarantees {guarantee.describe()}, inside the "
                    f"{assumed.describe()} that {instance} assumes"),
        )
    detail = []
    if assumed.lower is not None and (guarantee.lower is None
                                      or guarantee.lower < assumed.lower):
        detail.append(f"guaranteed low end {guarantee.lower} is below the "
                      f"assumed {assumed.lower}")
    if assumed.upper is not None and (guarantee.upper is None
                                      or guarantee.upper > assumed.upper):
        detail.append(f"guaranteed high end {guarantee.upper} exceeds the "
                      f"assumed {assumed.upper}")
    return Obligation(
        on=instance, quantity=quantity, assumed=assumed, discharged_by=source,
        guarantee=guarantee, assurance=assurance, status="violated",
        reason=(f"{source} does not stay inside what {instance} assumes: "
                + "; ".join(detail)),
    )


# --------------------------------------------------------------------- #
# refinement
# --------------------------------------------------------------------- #


def refines(specific: Contract, general: Contract) -> dict[str, Any]:
    """Can ``specific`` be substituted wherever ``general`` was expected?

    The rule is contravariant and people get it backwards constantly: a
    substitute may assume *less* and must guarantee *at least* as much. A motor
    that needs a narrower voltage range than the one it replaces is not a drop-in
    however much torque it makes.
    """

    problems: list[str] = []

    for quantity, general_assumption in general.assumes.items():
        specific_assumption = specific.assumes.get(quantity)
        if specific_assumption is None:
            continue  # assuming nothing is assuming less: fine
        if not specific_assumption.covers(general_assumption):
            problems.append(
                f"assumes a narrower {quantity}: the replacement needs "
                f"{specific_assumption.describe()} where the original tolerated "
                f"{general_assumption.describe()}, so an environment that "
                "satisfied the original may not satisfy this"
            )

    for quantity, general_guarantee in general.guarantees.items():
        specific_guarantee = specific.guarantees.get(quantity)
        if specific_guarantee is None:
            problems.append(
                f"does not guarantee {quantity!r} at all, which the original did"
            )
            continue
        if not general_guarantee.bound.covers(specific_guarantee.bound):
            problems.append(
                f"guarantees a weaker {quantity}: {specific_guarantee.bound.describe()} "
                f"is not inside the promised {general_guarantee.bound.describe()}"
            )
        if ASSURANCE_RANK.get(specific_guarantee.assurance, 0) < \
                ASSURANCE_RANK.get(general_guarantee.assurance, 0):
            problems.append(
                f"{quantity} is supported only at {specific_guarantee.assurance!r} "
                f"where the original had {general_guarantee.assurance!r}; the "
                "bound may hold but it is less well established"
            )

    return {
        "refines": not problems,
        "specific": specific.component, "general": general.component,
        "problems": problems,
        "rule": ("a substitute must assume no more and guarantee no less, at "
                 "no weaker assurance"),
    }


# --------------------------------------------------------------------- #
# deriving contracts from evidence
# --------------------------------------------------------------------- #


def contract_from_relations(component: str,
                            entries: list[dict[str, Any]]) -> Contract:
    """Build a contract by running standard-library relations over bounds.

    Each entry names a relation, the inputs to feed it, and the guarantee to
    record. The assurance recorded is the relation's own ceiling after its
    validity conditions have been applied — so a guarantee derived through a
    correlation with ±25% scatter comes out ``assumed``, automatically, rather
    than because somebody remembered to downgrade it.
    """

    from . import stdlib

    contract = Contract(component=component)
    for entry in entries:
        relation = stdlib.resolve(entry["relation"])
        outcome = relation.evaluate(entry["inputs"])
        if not outcome["ok"]:
            raise FelError(
                f"{component}: {entry['relation']} does not apply here — "
                f"{outcome['reason']}"
            )
        value = outcome["value"]
        tolerance = entry.get("tolerance_fraction", 0.0)
        contract.guarantees[entry["guarantee"]] = Property(
            name=entry["guarantee"],
            bound=Bound(quantity=entry["guarantee"],
                        lower=value * (1.0 - tolerance),
                        upper=value * (1.0 + tolerance),
                        unit=entry.get("unit", ""),
                        dimension=outcome["dimension"]),
            assurance=outcome["assurance"],
            support=relation.qualified_name,
        )
        contract.provenance[entry["guarantee"]] = (
            f"{relation.qualified_name}"
            + (f" ({relation.reference})" if relation.reference else "")
        )
    return contract
