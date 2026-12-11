"""Board-level bill of materials, with the checks that make one trustworthy.

A BOM is a list until somebody has to buy from it, at which point three things
decide whether it works: whether every line has a real part number, whether the
parts are actually rated for where they sit, and whether a substitution is
allowed when the first choice is out of stock. All three are absent from a
spreadsheet of designators and values, and all three are here.

The derating check is the one that earns its place. A capacitor rated 16 V on a
12 V rail is nominally fine and fails early in the field, because ceramic
capacitance falls with DC bias and the part sees transients the rail does not.
Ratings are checked against a stated derating policy rather than against the
nominal operating point.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .schematic import Component, Schematic

#: Fraction of a rating that may be used in service. Deliberately conservative
#: and per-class: electrolytics and ceramics fail differently and neither at
#: 100% of the label.
DERATING: dict[str, dict[str, float]] = {
    "capacitor_ceramic": {"voltage": 0.5, "temperature": 0.8},
    "capacitor_electrolytic": {"voltage": 0.8, "temperature": 0.7},
    "resistor": {"power": 0.5, "voltage": 0.8},
    "inductor": {"current": 0.7, "temperature": 0.8},
    "semiconductor": {"voltage": 0.8, "current": 0.7, "power": 0.5},
    "connector": {"current": 0.7, "voltage": 0.5},
    "default": {"voltage": 0.8, "current": 0.7, "power": 0.5},
}

#: Designator prefix to the class its derating policy uses.
_CLASS_BY_PREFIX = {
    "R": "resistor", "C": "capacitor_ceramic", "L": "inductor",
    "D": "semiconductor", "Q": "semiconductor", "U": "semiconductor",
    "J": "connector", "P": "connector", "F": "default", "Y": "default",
}


@dataclass
class BomLine:
    """One purchasable line: a part, the places it appears, and its sourcing."""

    part_number: str
    value: str
    footprint: str
    manufacturer: str = ""
    designators: list[str] = field(default_factory=list)
    quantity: int = 0
    unit_cost: float = 0.0
    #: Approved alternates. A BOM without them stops a build when one line goes
    #: out of stock, which is the normal case rather than the exception.
    alternates: list[str] = field(default_factory=list)
    lifecycle: str = "unknown"
    note: str = ""

    @property
    def extended_cost(self) -> float:
        return self.unit_cost * self.quantity

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_number": self.part_number, "value": self.value,
            "footprint": self.footprint, "manufacturer": self.manufacturer,
            "designators": sorted(self.designators), "quantity": self.quantity,
            "unit_cost": self.unit_cost, "extended_cost": self.extended_cost,
            "alternates": self.alternates, "lifecycle": self.lifecycle,
            "note": self.note,
        }


def build(schematic: Schematic, *, costs: dict[str, float] | None = None,
          alternates: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Roll a schematic up into purchasable lines."""

    costs = costs or {}
    alternates = alternates or {}
    lines: dict[tuple[str, str, str], BomLine] = {}
    unbuyable: list[dict[str, str]] = []
    do_not_populate: list[str] = []

    for component in sorted(schematic.components, key=lambda c: c.designator):
        if component.do_not_populate:
            do_not_populate.append(component.designator)
            continue
        if not component.part_number:
            unbuyable.append({
                "designator": component.designator,
                "value": component.value,
                "why": ("no manufacturer part number; a value and a footprint "
                        "are not enough to order from, and picking one at "
                        "purchase time is how a board acquires a part nobody "
                        "chose")})
        if not component.footprint:
            unbuyable.append({
                "designator": component.designator,
                "value": component.value,
                "why": "no footprint; this part cannot be placed on a board"})

        key = (component.part_number or f"GENERIC:{component.value}",
               component.value, component.footprint)
        line = lines.get(key)
        if line is None:
            line = BomLine(
                part_number=component.part_number,
                value=component.value, footprint=component.footprint,
                manufacturer=component.manufacturer,
                unit_cost=costs.get(component.part_number, 0.0),
                alternates=alternates.get(component.part_number, []))
            lines[key] = line
        line.designators.append(component.designator)
        line.quantity += 1

    rows = sorted(lines.values(), key=lambda l: (l.value, l.part_number))
    total = sum(line.extended_cost for line in rows)
    single_sourced = [line.part_number for line in rows
                      if line.part_number and not line.alternates]

    return {
        "schema": "electronics.bom.v1",
        "schematic": schematic.name,
        "digest": _digest(rows),
        "lines": [line.as_dict() for line in rows],
        "distinct_parts": len(rows),
        "placements": sum(line.quantity for line in rows),
        "do_not_populate": do_not_populate,
        "unbuyable": unbuyable,
        "single_sourced": single_sourced,
        "total_cost": total,
        "ok": not unbuyable,
        "verdict": (
            f"{len(rows)} line(s), {sum(l.quantity for l in rows)} placement(s)"
            + (f", {total:.2f} per board" if total else "")
            if not unbuyable else
            f"{len(unbuyable)} component(s) cannot be ordered as specified"),
        "sourcing_note": (
            f"{len(single_sourced)} line(s) have no approved alternate; each is "
            "a single point of failure for the build"
            if single_sourced else "every line has an approved alternate"),
    }


def _digest(rows: list[BomLine]) -> str:
    return hashlib.sha256(json.dumps(
        [line.as_dict() for line in rows], sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()[:16]


def check_derating(schematic: Schematic, *,
                   operating: dict[str, dict[str, float]],
                   policy: dict[str, dict[str, float]] | None = None
                   ) -> dict[str, Any]:
    """Check each part against its rating under a stated derating policy.

    ``operating`` maps a designator to the stresses it actually sees. A part
    with no entry is reported as unchecked rather than assumed fine, because a
    silent pass on an unexamined part is the failure this is meant to catch.
    """

    table = {**DERATING, **(policy or {})}
    violations, unchecked, checked = [], [], []

    for component in sorted(schematic.components, key=lambda c: c.designator):
        if component.do_not_populate:
            continue
        stresses = operating.get(component.designator)
        if not stresses:
            unchecked.append({
                "designator": component.designator,
                "why": "no operating stresses supplied for this part"})
            continue
        if not component.ratings:
            unchecked.append({
                "designator": component.designator,
                "why": ("the part carries no ratings, so nothing can be "
                        "compared against")})
            continue

        component_class = _class_of(component)
        limits = table.get(component_class, table["default"])
        for stress, applied in sorted(stresses.items()):
            rating = component.ratings.get(stress)
            if rating is None:
                unchecked.append({
                    "designator": component.designator,
                    "why": f"no {stress} rating recorded"})
                continue
            allowed_fraction = limits.get(stress, 1.0)
            allowed = rating * allowed_fraction
            row = {
                "designator": component.designator, "class": component_class,
                "stress": stress, "applied": applied, "rating": rating,
                "derated_limit": allowed,
                "utilisation": applied / rating if rating else float("inf"),
                "policy_fraction": allowed_fraction,
            }
            if applied > allowed:
                row["message"] = (
                    f"{component.designator} sees {applied:g} against a "
                    f"{rating:g} rating — {applied / rating:.0%} of the label, "
                    f"where policy allows {allowed_fraction:.0%} for a "
                    f"{component_class}")
                violations.append(row)
            else:
                checked.append(row)

    return {
        "schema": "electronics.derating.v1",
        "schematic": schematic.name,
        "ok": not violations,
        "violations": violations,
        "checked": checked,
        "unchecked": unchecked,
        "verdict": (
            f"{len(checked)} stress(es) within policy"
            + (f"; {len(unchecked)} unchecked" if unchecked else "")
            if not violations else
            f"{len(violations)} part(s) exceed the derating policy"),
        "note": (
            "a part inside its absolute rating but outside the derating policy "
            "will work on the bench and age badly in the field; that is what "
            "the policy exists to prevent"),
    }


def _class_of(component: Component) -> str:
    if component.prefix == "C" and "electrolytic" in component.note.lower():
        return "capacitor_electrolytic"
    return _CLASS_BY_PREFIX.get(component.prefix, "default")


def to_csv(bom: dict[str, Any]) -> str:
    """The BOM as CSV, which is what a purchasing system takes."""

    lines = ["Item,Quantity,Value,PartNumber,Manufacturer,Footprint,"
             "Designators,UnitCost,ExtendedCost,Alternates"]
    for index, line in enumerate(bom["lines"], start=1):
        designators = " ".join(line["designators"])
        alternates = " ".join(line["alternates"])
        lines.append(
            f"{index},{line['quantity']},\"{line['value']}\","
            f"\"{line['part_number']}\",\"{line['manufacturer']}\","
            f"\"{line['footprint']}\",\"{designators}\","
            f"{line['unit_cost']:.4f},{line['extended_cost']:.4f},"
            f"\"{alternates}\"")
    if bom["do_not_populate"]:
        lines.append(f"# do not populate: {' '.join(bom['do_not_populate'])}")
    return "\n".join(lines) + "\n"
