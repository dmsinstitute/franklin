"""How each BOM line gets obtained -- and whether the answer is honest.

"Can I buy everything for this?" is not a question about whether the toolbox
can place an order. It is a question about whether the parts list is complete:
does every line say how that part is obtained, and does it say so truthfully?

There are exactly three honest answers, and the point of naming them is that a
line must be one of them rather than silently nothing:

``designation``
    A verified manufacturer designation exists to order against. Not a price,
    not a link, not a cart -- a part number, which stays true when stock and
    currency do not.

``fabricate``
    Not bought at all. Printed, machined, or cut from stock, with geometry the
    toolbox can export. A fabricated part is *complete*, not missing: knowing
    you have to make it is a full answer.

``missing``
    Nothing verified and no geometry to make it from. This is the only failing
    state, and it is stated plainly rather than dressed up. A BOM with missing
    lines is a real BOM with a known hole, which is worth far more than one
    that quietly implies it is finished.

The distinction ``fabricate`` draws is the one that was collapsed before. A
printed bracket and an unidentified bearing were both "unsourced", so a design
could report the same status for a part that is entirely specified and one
nobody knows how to get.

Franklin never buys anything, and ``sourcing.status`` stays ``unsourced``
throughout: prices, availability and links rot, geo-lock, and are unverifiable
from inside a design tool. Producing a shopping list is in scope. Shopping
is not.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Resolution = Literal["designation", "fabricate", "missing"]
OrderAsSource = Literal[
    "stamped",
    "catalogue_example",
    "standard",
    "designation",
    "name",
    "part_id",
    "missing",
    "fabricate",
]

#: Categories whose parts are made rather than bought. A part in one of these
#: is fabricated even with no grounded designation -- that is not a gap.
FABRICATED_CATEGORIES = frozenset({"printed", "custom", "imported"})

#: Builder sources that mean the same thing.
FABRICATED_SOURCES = frozenset(
    {
        "printed",
        "machined",
        "custom",
        "generated_joint_output_carrier",
        "generated_shaft_adapter",
    }
)


class LineResolution(BaseModel):
    """How one BOM line is obtained, and what backs that up."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    resolution: Resolution
    #: Where the answer came from: a verified manufacturer designation, a
    #: published standard that fully specifies the part, or fabrication.
    source: Literal["manufacturer", "standard", "fabricate", "none"] = "none"
    quantity: int = 0
    #: The exact text to type into a distributor search (McMaster / MISUMI / …).
    order_as: str = ""
    #: Which field produced ``order_as`` — never invents a silent default.
    order_as_source: OrderAsSource = "missing"
    designation: str = ""
    #: Verified manufacturer designations, when the line resolves that way.
    examples: list[str] = Field(default_factory=list)
    #: Other grounded designations beyond the primary order text (not invented).
    alternates: list[str] = Field(default_factory=list)
    #: Lead time is never invented from inside the design tool.
    lead_time_status: Literal["missing"] = "missing"
    lead_time_days: float | None = None
    #: Compact purchased-part evidence (continuous, shaft, SKU match).
    evidence: dict[str, Any] = Field(default_factory=dict)
    #: What has to be made, and from what, when it is fabricated.
    fabrication: str = ""
    detail: str = ""

    @property
    def resolved(self) -> bool:
        return self.resolution != "missing"

    @property
    def type_this(self) -> str:
        """Alias for the buyable-layer search string."""

        return self.order_as


def resolve_order_text(line: dict[str, Any]) -> tuple[str, OrderAsSource]:
    """Pick the text someone should type into a distributor search.

    Preference order (honest, no invention):

    1. Stamped ``order_as`` on the placed part (includes cut lengths).
    2. Exact catalogue example part number (grounded manufacturer SKU).
    3. Published ``standard``, then ``designation``, then ``name`` / ``part_id``.

    Cut-to-length (``match=profile``) examples stay advisory only — the stock
    length on the example is not what you need, so the length-bearing stamped
    or standard text stays primary.
    """

    stamped = str(line.get("order_as") or "").strip()
    if stamped:
        return stamped, "stamped"

    examples = list(line.get("catalogue_examples") or [])
    exact = [item for item in examples if item.get("match") != "profile"]
    for item in exact:
        part_number = str(item.get("part_number") or "").strip()
        if not part_number:
            continue
        manufacturer = str(item.get("manufacturer") or "").strip()
        text = f"{manufacturer} {part_number}".strip() if manufacturer else part_number
        return text, "catalogue_example"

    for key, source in (
        ("standard", "standard"),
        ("designation", "designation"),
        ("name", "name"),
        ("part_id", "part_id"),
    ):
        text = str(line.get(key) or "").strip()
        if text:
            return text, source  # type: ignore[return-value]
    return "", "missing"


class BomCompleteness(BaseModel):
    """Whether a design's parts list answers the question for every line."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    lines: list[LineResolution] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        """Every line resolves. The claim worth making about a machine."""

        return bool(self.lines) and all(item.resolved for item in self.lines)

    @property
    def missing(self) -> list[LineResolution]:
        return [item for item in self.lines if item.resolution == "missing"]

    @property
    def counts(self) -> dict[str, int]:
        out = {"designation": 0, "fabricate": 0, "missing": 0}
        for item in self.lines:
            out[item.resolution] += 1
        return out

    def summary(self) -> str:
        counts = self.counts
        total = len(self.lines)
        if not total:
            return "no parts placed"
        verdict = "complete" if self.complete else "INCOMPLETE"
        return (
            f"{verdict}: {counts['designation']} by designation, "
            f"{counts['fabricate']} to fabricate, {counts['missing']} missing "
            f"of {total} lines"
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "complete": self.complete,
                "counts": self.counts,
                "summary": self.summary(),
                "missing": [item.part_id for item in self.missing],
            }
        )
        return payload


def _example_labels(line: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for item in line.get("catalogue_examples") or []:
        text = (
            f"{item.get('manufacturer', '')} {item.get('part_number', '')}".strip()
            + (
                " (same profile, cut to length)"
                if item.get("match") == "profile"
                else ""
            )
        )
        if text:
            labels.append(text)
    return labels


def _line_evidence(line: dict[str, Any]) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    continuous_status = line.get("continuous_torque_status")
    if continuous_status is not None:
        evidence["continuous_torque_status"] = continuous_status
    if line.get("continuous_torque_nm") is not None:
        evidence["continuous_torque_nm"] = line.get("continuous_torque_nm")
    if line.get("shaft_diameter_m") is not None:
        evidence["shaft_diameter_m"] = line.get("shaft_diameter_m")
    examples = list(line.get("catalogue_examples") or [])
    if not examples:
        evidence["sku_match"] = "missing"
    else:
        matches = {str(item.get("match") or "exact") for item in examples}
        if "exact" in matches:
            evidence["sku_match"] = "exact"
        elif "profile" in matches:
            evidence["sku_match"] = "profile"
        else:
            evidence["sku_match"] = "missing"
    return evidence


def _alternates_from_examples(examples: list[str], order_as: str) -> list[str]:
    """Grounded designations other than the primary order text."""

    primary = order_as.strip()
    out: list[str] = []
    for label in examples:
        base = label.replace(" (same profile, cut to length)", "").strip()
        if not base:
            continue
        if primary and (base == primary or label == primary):
            continue
        if label not in out:
            out.append(label)
    return out


def classify_line(line: dict[str, Any]) -> LineResolution:
    """Decide how one rollup line is obtained."""

    part_id = str(line.get("part_id", ""))
    category = str(line.get("category", ""))
    builder = str(line.get("builder") or "")
    examples = _example_labels(line)
    designation = str(line.get("designation", "") or "")
    procurement = str(line.get("procurement", "") or "")
    order_as, order_as_source = resolve_order_text(line)
    quantity = int(line.get("quantity", 0) or 0)
    evidence = _line_evidence(line)
    alternates = _alternates_from_examples(examples, order_as or designation)

    if examples:
        return LineResolution(
            part_id=part_id,
            resolution="designation",
            source="manufacturer",
            quantity=quantity,
            designation=designation,
            order_as=order_as or designation,
            order_as_source=(
                order_as_source if order_as else "designation"
            ),
            examples=examples,
            alternates=alternates,
            lead_time_status="missing",
            evidence=evidence,
            detail=(
                f"{len(examples)} verified designation(s) to order against or "
                "substitute an equivalent for"
            ),
        )

    if procurement == "standard" and (order_as or designation):
        # The published standard *is* the purchase specification. Demanding a
        # vendor SKU on top of "ISO 4762 M5x16" would report a screw stocked by
        # every supplier on earth as unobtainable, which is not honesty -- it
        # is a different inaccuracy pointing the other way.
        text = order_as or designation
        return LineResolution(
            part_id=part_id,
            resolution="designation",
            source="standard",
            quantity=quantity,
            designation=designation,
            order_as=text,
            order_as_source=(
                order_as_source if order_as else "designation"
            ),
            alternates=alternates,
            lead_time_status="missing",
            evidence=evidence,
            detail=(
                "the published designation fully specifies this; order it from "
                "any supplier by that name"
            ),
        )

    # Deliberately *not* "has real geometry". Every catalogue part is modelled
    # now, and a modelled 6001 bearing is still a bought part -- treating a
    # B-rep as proof of fabricability would mark the entire catalogue
    # fabricate and report a complete BOM for a design nobody can source.
    # Fabrication is a property of the part's category, not of its geometry.
    fabricated = (
        category in FABRICATED_CATEGORIES
        or builder in FABRICATED_SOURCES
        or procurement == "fabricate"
    )
    if fabricated:
        # A part that says how it is made is taken at its word. The default
        # below assumes a solid body someone can print, which is true of a
        # bracket and false of the two things most often carried as placeholder
        # mass: a wiring harness is crimped, not printed, and a payload
        # allowance has no geometry to export at all. Both were being sent to a
        # print service.
        authored = str(line.get("fabrication") or "").strip()
        geometry_missing = str(line.get("geometry_status") or "") == "missing"
        if authored:
            method = authored
        elif geometry_missing:
            method = (
                "no geometry supplied: this line is a mass allowance, and "
                "nothing can be made from it until the part is modelled"
            )
        else:
            method = (
                "export STEP or STL; FFF print or upload to a metal print "
                "service"
            )
        return LineResolution(
            part_id=part_id,
            resolution="missing" if geometry_missing and not authored else "fabricate",
            source="none" if geometry_missing and not authored else "fabricate",
            quantity=quantity,
            designation=designation,
            order_as=order_as,
            order_as_source="fabricate",
            alternates=alternates,
            lead_time_status="missing",
            evidence=evidence,
            fabrication=method,
            detail=(
                f"made rather than bought ({category or 'custom'}); "
                + ("the geometry is in the design" if not geometry_missing
                   else "no geometry has been supplied for it")
            ),
        )

    return LineResolution(
        part_id=part_id,
        resolution="missing",
        source="none",
        quantity=quantity,
        designation=designation,
        order_as=order_as,
        order_as_source=order_as_source,
        alternates=alternates,
        lead_time_status="missing",
        evidence=evidence,
        detail=(
            "no verified designation and not marked for fabrication"
            + (f"; search on {designation!r}" if designation else "")
        ),
    )


def _fastener_order_lines(assembly: Any) -> list[dict[str, Any]]:
    """Hardware derived from the design's modelled holes, as order lines.

    The BOM rolls up *placed instances*, and a bolt pattern is not one — it is
    a fact about co-axial holes through a stack. Without this, a design could
    specify a hundred M4 screws in its build guide and ship a shopping list
    with none of them on it.
    """

    from .fasteners import fastener_schedule

    try:
        schedule = fastener_schedule(assembly)
    except (ValueError, KeyError):
        return []

    lines: list[dict[str, Any]] = []
    for item in schedule["order_lines"]:
        thread = item["thread"]
        length_mm = item["length_m"] * 1000.0
        # ``type_this`` and ``order_as`` are the same string on purpose: the
        # contract for an ordered line is that what you read is what you paste
        # into a distributor search.
        screw = (
            f"{thread}x{length_mm:.0f}mm socket head cap screw "
            f"class {item['property_class']}"
        )
        lines.append(
            {
                "quantity": item["quantity"],
                "part_id": f"fastener_{thread.lower()}x{length_mm:.0f}",
                "order_as": screw,
                "type_this": screw,
                "order_as_source": "standard",
                "designation": f"ISO 4762 {thread}x{length_mm:.0f}",
                "source": "standard",
                "examples": [],
                "alternates": [],
                "lead_time_status": "missing",
                "lead_time_days": None,
                "evidence": {
                    "derivation": "bolt patterns from modelled hole features",
                    "patterns": item["patterns"],
                    "torque_nm": item["torque_nm"],
                    "torque_status": item["torque_status"],
                },
            }
        )
        if item["nuts"]:
            lines.append(
                {
                    "quantity": item["nuts"],
                    "part_id": f"nut_{thread.lower()}",
                    "order_as": f"{thread} hex nut class {item['property_class']}",
                    "type_this": f"{thread} hex nut class {item['property_class']}",
                    "order_as_source": "standard",
                    "designation": f"ISO 4032 {thread}",
                    "source": "standard",
                    "examples": [],
                    "alternates": [],
                    "lead_time_status": "missing",
                    "lead_time_days": None,
                    "evidence": {"patterns": item["patterns"]},
                }
            )
        if item["washers"]:
            lines.append(
                {
                    "quantity": item["washers"],
                    "part_id": f"washer_{thread.lower()}",
                    "order_as": f"{thread} plain washer, ISO 7089",
                    "type_this": f"{thread} plain washer, ISO 7089",
                    "order_as_source": "standard",
                    "designation": f"ISO 7089 {thread}",
                    "source": "standard",
                    "examples": [],
                    "alternates": [],
                    "lead_time_status": "missing",
                    "lead_time_days": None,
                    "evidence": {"patterns": item["patterns"]},
                }
            )
    return lines


def _stamp_supply_status(assembly: Any, order: list[dict[str, Any]]) -> None:
    """Mark order lines whose part is obsolete or on last-time-buy.

    A shopping list is where somebody acts on a design, so it is the one place
    an unobtainable part must not look ordinary. Availability is not checked
    here — Franklin queries no distributor — but whatever was recorded with
    ``set_supply_status`` is carried onto the line that would be typed into a
    search box.
    """

    try:
        from .lifecycle import SupplyRecord
    except Exception:  # pragma: no cover - lifecycle is optional at import time
        return

    raw = getattr(assembly, "parameter_records", {}).get("supply_records")
    if not isinstance(raw, dict) or not raw:
        return

    by_part: dict[str, Any] = {}
    for instance_id, payload in raw.items():
        if not isinstance(payload, dict):
            continue
        try:
            record = SupplyRecord.model_validate(payload)
        except Exception:
            continue
        try:
            part_id = assembly.instance(instance_id).part.id
        except Exception:
            continue
        by_part[part_id] = record

    for line in order:
        record = by_part.get(str(line.get("part_id") or ""))
        if record is None:
            continue
        line["supply_status"] = record.status
        line["second_sources"] = list(record.second_sources)
        if record.blocking:
            line["supply_warning"] = (
                f"{record.status}: no second source recorded. This line cannot "
                "be filled as written"
            )


def shopping_list(assembly: Any) -> dict[str, Any]:
    """The parts list split into what to order and what to make.

    Two lists because they go to two different places: one to a supplier, one
    to a printer or a mill. Anything unresolved is kept in its own list rather
    than dropped, so a short order is visibly short instead of quietly wrong.
    """

    report = bom_completeness(assembly)
    order = [
        {
            "quantity": item.quantity,
            "part_id": item.part_id,
            "order_as": item.order_as,
            "type_this": item.type_this,
            "order_as_source": item.order_as_source,
            "designation": item.designation,
            "source": item.source,
            "examples": item.examples,
            "alternates": item.alternates,
            "lead_time_status": item.lead_time_status,
            "lead_time_days": item.lead_time_days,
            "evidence": item.evidence,
        }
        for item in report.lines
        if item.resolution == "designation"
    ]
    order.extend(_fastener_order_lines(assembly))
    _stamp_supply_status(assembly, order)
    return {
        "order": order,
        "fabricate": [
            {
                "quantity": item.quantity,
                "part_id": item.part_id,
                "how": item.fabrication,
                "lead_time_status": item.lead_time_status,
                "evidence": item.evidence,
            }
            for item in report.lines
            if item.resolution == "fabricate"
        ],
        "unresolved": [
            {
                "quantity": item.quantity,
                "part_id": item.part_id,
                "detail": item.detail,
                "alternates": item.alternates,
                "lead_time_status": item.lead_time_status,
                "evidence": item.evidence,
            }
            for item in report.lines
            if item.resolution == "missing"
        ],
        "complete": report.complete,
        "summary": report.summary(),
        "note": (
            "designations and standards to type into distributor search; "
            "no prices, availability, lead times, or vendor links are asserted"
        ),
    }


def shopping_list_markdown(assembly: Any) -> str:
    """Human-readable shopping list: what to type into McMaster / MISUMI / etc."""

    result = shopping_list(assembly)
    name = getattr(assembly, "name", "") or getattr(assembly, "id", "design")
    lines = [
        f"# {name} — shopping list",
        "",
        "Type these into McMaster, MISUMI, or an equivalent distributor search. "
        "Franklin does not price, check stock, or place orders.",
        "",
        f"_{result['summary']}_",
        "",
    ]
    if result["order"]:
        lines += [
            "## Order",
            "",
            "| Qty | Type this | Source | Examples |",
            "| ---: | --- | --- | --- |",
        ]
        for item in result["order"]:
            examples = "; ".join(item["examples"][:3]) if item["examples"] else "—"
            lines.append(
                f"| {item['quantity']} | `{item['type_this']}` | "
                f"{item['order_as_source']} | {examples} |"
            )
        lines.append("")
    if result["fabricate"]:
        lines += [
            "## Fabricate",
            "",
            "| Qty | Part | How |",
            "| ---: | --- | --- |",
        ]
        for item in result["fabricate"]:
            lines.append(
                f"| {item['quantity']} | `{item['part_id']}` | {item['how']} |"
            )
        lines.append("")
    if result["unresolved"]:
        lines += [
            "## Unresolved",
            "",
            "| Qty | Part | Detail |",
            "| ---: | --- | --- |",
        ]
        for item in result["unresolved"]:
            lines.append(
                f"| {item['quantity']} | `{item['part_id']}` | {item['detail']} |"
            )
        lines.append("")
    lines += [
        "---",
        "",
        result["note"],
        "",
    ]
    return "\n".join(lines)


def bom_completeness(assembly: Any) -> BomCompleteness:
    """Ask a design whether every part on it can actually be obtained.

    This is the check behind "can I build this": not whether the toolbox can
    place an order, but whether the parts list has an answer on every line.
    """

    return BomCompleteness(
        assembly_id=getattr(assembly, "id", ""),
        lines=[classify_line(line) for line in assembly.rollup()],
    )


__all__ = [
    "FABRICATED_CATEGORIES",
    "FABRICATED_SOURCES",
    "BomCompleteness",
    "LineResolution",
    "OrderAsSource",
    "Resolution",
    "bom_completeness",
    "classify_line",
    "resolve_order_text",
    "shopping_list",
    "shopping_list_markdown",
]
