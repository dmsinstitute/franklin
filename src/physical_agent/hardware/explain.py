"""Why is this number what it is?

Franklin tells you *what* failed with measured, required and residual. It never
told you *why a value is that value* — which inputs produced it, through what
relation, and which of those inputs is the one worth changing. In software
terms: good error messages, no debugger.

That gap costs most where designs are largest. A mass is wrong; is it the
density, the geometry, a declared override, or a placeholder somebody left in?
An actuator margin is short; is it the payload, the reach, the ratio, or the
motor? Answering by reading source is exactly the work an IDE is supposed to
remove.

An :class:`Explanation` is a tree. Each node names a value, the relation that
produced it, and the inputs that fed the relation — each of which can itself be
explained until the leaves are things nobody derived: a declaration, a
catalogue figure, a measurement, or a gap.

Two properties make it useful rather than decorative:

**Leaves carry evidence class.** The bottom of the tree is where the design's
honesty lives. An explanation ending in ``estimated`` is a different answer from
one ending in ``measured``, and :meth:`Explanation.weakest` finds the poorest
link so you know which input is actually load-bearing.

**Explainers are registered, not inferred.** A relation is declared by the
module that owns it. Nothing here guesses how a number was produced, because a
plausible-looking wrong derivation is worse than no derivation at all — the
whole point is to be able to trust the chain.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Evidence strength, reused from the maturity ladder so one vocabulary
#: describes both "is this good enough" and "what is this resting on".
from .maturity import STRENGTH


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Explanation(BaseModel):
    """One value, the relation behind it, and what fed that relation."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    value: float | None = None
    unit: str = ""
    #: How the value was produced, in words a reader can check.
    relation: str = ""
    #: Where it ultimately came from when nothing derived it.
    evidence: str = "missing"
    detail: str = ""
    inputs: list[Explanation] = Field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.subject}::{self.quantity}"

    @property
    def is_leaf(self) -> bool:
        return not self.inputs

    @gated("physical_agent.hardware.explain.Explanation.walk")
    def walk(self) -> list[Explanation]:
        """This node and every node beneath it."""

        out = [self]
        for item in self.inputs:
            out.extend(item.walk())
        return out

    def leaves(self) -> list[Explanation]:
        return [item for item in self.walk() if item.is_leaf]

    def weakest(self) -> Explanation | None:
        """The poorest-evidence leaf: what this value actually rests on.

        A chain is only as good as its worst link, and that link is usually not
        the one being complained about.
        """

        candidates = self.leaves()
        if not candidates:
            return None
        return min(candidates, key=lambda item: STRENGTH.get(item.evidence, 0))

    def render(self, indent: int = 0) -> str:
        """A readable tree. The form a person actually wants back."""

        pad = "  " * indent
        value = f"{self.value:.6g} {self.unit}".strip() if self.value is not None else "—"
        head = f"{pad}{self.quantity} of {self.subject} = {value}"
        if self.relation:
            head += f"  [{self.relation}]"
        if self.is_leaf:
            head += f"  ({self.evidence})"
        lines = [head]
        if self.detail:
            lines.append(f"{pad}   {self.detail}")
        for item in self.inputs:
            lines.append(item.render(indent + 1))
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        weakest = self.weakest()
        # ``model_dump`` rather than ``as_dict``: a leaf's weakest link is
        # itself, so calling ``as_dict`` here recursed until the stack ran out.
        payload["weakest_link"] = (
            weakest.model_dump(mode="json") if weakest is not None else None
        )
        payload["leaf_count"] = len(self.leaves())
        payload["rendered"] = self.render()
        payload["artifact_sha256"] = _sha256(
            {"subject": self.subject, "quantity": self.quantity,
             "tree": self.model_dump(mode="json")}
        )
        return payload


#: Registered explainers, by quantity. A module that owns a relation declares
#: it here rather than having this module guess.
Explainer = Callable[[Assembly, str], Explanation | None]
EXPLAINERS: dict[str, Explainer] = {}


def register(quantity: str) -> Callable[[Explainer], Explainer]:
    def decorate(function: Explainer) -> Explainer:
        EXPLAINERS[quantity] = function
        return function

    return decorate


def _measured_override(assembly: Assembly, subject: str, quantity: str) -> Explanation | None:
    """A recorded measurement outranks anything derived, and says so."""

    from .ledger import list_measurements

    for item in list_measurements(assembly):
        if item.subject == subject and item.quantity == quantity:
            return Explanation(
                subject=subject,
                quantity=quantity,
                value=item.value,
                unit=item.unit,
                relation="recorded measurement",
                evidence=item.evidence_status,
                detail=f"{item.method}; {item.source or 'no source stated'}",
            )
    return None


@register("mass_kg")
def _explain_mass(assembly: Assembly, subject: str) -> Explanation | None:
    """Mass is geometry times density, unless somebody declared it."""

    from .massprops import part_mass_properties
    from .materials import density_provenance

    try:
        instance = assembly.instance(subject)
    except Exception:
        return None
    part = instance.part
    properties = part_mass_properties(part)
    provenance = density_provenance(part.material)

    declared = part.mass_kg
    if declared is not None:
        return Explanation(
            subject=subject,
            quantity="mass_kg",
            value=float(declared),
            unit="kg",
            relation="declared by the author, overriding geometry",
            evidence=str(part.parameters.get("mass_status") or "declared"),
            detail=(
                f"geometry and density imply "
                f"{properties.geometry_mass_kg or properties.mass_kg:.4g} kg"
                if getattr(properties, "geometry_mass_kg", None)
                else "no geometric estimate to compare against"
            ),
        )

    return Explanation(
        subject=subject,
        quantity="mass_kg",
        value=float(properties.mass_kg),
        unit="kg",
        relation="volume x density",
        evidence=properties.mass_status,
        inputs=[
            Explanation(
                subject=subject,
                quantity="volume_m3",
                value=float(properties.volume_m3),
                unit="m^3",
                relation="union of solids, cuts applied in order",
                evidence="measured",
                detail=(
                    f"{len(part.solids)} primitive(s), "
                    f"{sum(1 for s in part.solids if s.subtractive)} subtractive"
                ),
            ),
            Explanation(
                subject=part.material or "unspecified",
                quantity="density_kg_m3",
                value=provenance.get("density_kg_m3"),
                unit="kg/m^3",
                relation="material table",
                evidence=str(provenance.get("density_status") or "missing"),
                detail=str(provenance.get("resolved_material") or ""),
            ),
        ],
    )


@register("travel")
def _explain_travel(assembly: Assembly, subject: str) -> Explanation | None:
    """A joint's travel is the limits its mate declares."""

    from .motion import describe_axes

    for axis in describe_axes(assembly):
        if axis.get("instance_id") != subject:
            continue
        return Explanation(
            subject=subject,
            quantity="travel",
            value=float(axis.get("travel", 0.0)),
            unit=str(axis.get("unit") or ""),
            relation="upper limit minus lower limit, from the mate",
            evidence="declared",
            detail=f"{axis.get('kind')} joint on {axis.get('parent')}",
            inputs=[
                Explanation(
                    subject=subject, quantity="lower", value=float(axis.get("lower", 0.0)),
                    unit=str(axis.get("unit") or ""), relation="mate limit",
                    evidence="declared",
                ),
                Explanation(
                    subject=subject, quantity="upper", value=float(axis.get("upper", 0.0)),
                    unit=str(axis.get("unit") or ""), relation="mate limit",
                    evidence="declared",
                ),
            ],
        )
    return None


@register("assembly_mass_kg")
def _explain_assembly_mass(assembly: Assembly, subject: str) -> Explanation | None:
    """The whole machine's mass is the sum of its parts, and names the heaviest."""

    contributions: list[Explanation] = []
    for instance in assembly.instances:
        child = _explain_mass(assembly, instance.instance_id)
        if child is not None:
            contributions.append(child)
    contributions.sort(key=lambda item: -(item.value or 0.0))
    total = sum(item.value or 0.0 for item in contributions)
    return Explanation(
        subject=subject or getattr(assembly, "id", "assembly"),
        quantity="assembly_mass_kg",
        value=total,
        unit="kg",
        relation="sum over placed instances",
        evidence="computed",
        detail=(
            f"{len(contributions)} instance(s); heaviest is "
            f"{contributions[0].subject} at {contributions[0].value:.4g} kg"
            if contributions
            else "nothing placed"
        ),
        inputs=contributions[:8],
    )


@register("actuator_margin")
def _explain_actuator_margin(assembly: Assembly, subject: str) -> Explanation | None:
    """Margin is what a drive can deliver over what gravity and inertia demand.

    The most-asked "why is this short?" in the whole tool, and the one whose
    answer is least obvious: a margin can fail because the motor is small, the
    reduction is wrong, the arm is long, or the parts upstream are heavy, and
    those call for completely different edits.
    """

    from .robotics import get_drives, size_drives

    report = size_drives(assembly, samples=4000)
    row = next(
        (
            item
            for item in report.as_dict().get("drives", [])
            if item.get("joint") == subject
        ),
        None,
    )
    if row is None:
        return None

    drive = next(
        (item for item in get_drives(assembly) if getattr(item, "joint", "") == subject),
        None,
    )
    inputs = [
        Explanation(
            subject=subject,
            quantity="required_torque_nm",
            value=row.get("required_torque_nm"),
            unit="N.m",
            relation="worst-case gravity plus inertia over the sampled envelope",
            evidence="computed",
            detail="the load the joint must hold, not the load it usually sees",
        ),
        Explanation(
            subject=subject,
            quantity="available_torque_nm",
            value=row.get("available_torque_nm"),
            unit="N.m",
            relation="motor torque x ratio x efficiency",
            evidence=str(row.get("continuous_torque_status") or "estimated"),
            inputs=(
                [
                    Explanation(
                        subject=str(getattr(drive, "motor", "") or "motor"),
                        quantity="ratio",
                        value=float(getattr(drive, "ratio", 0.0) or 0.0),
                        unit="",
                        relation="declared transmission",
                        evidence="declared",
                    ),
                    Explanation(
                        subject=str(getattr(drive, "motor", "") or "motor"),
                        quantity="efficiency",
                        value=float(getattr(drive, "efficiency", 0.0) or 0.0),
                        unit="",
                        relation="declared transmission",
                        evidence="estimated",
                    ),
                ]
                if drive is not None
                else []
            ),
        ),
    ]
    return Explanation(
        subject=subject,
        quantity="actuator_margin",
        value=row.get("margin"),
        unit="x",
        relation="available torque / required torque",
        evidence="computed",
        detail=str(row.get("detail") or ""),
        inputs=inputs,
    )


@register("reach_m")
def _explain_reach(assembly: Assembly, subject: str) -> Explanation | None:
    """Reach is the link lengths the chain is made of, at the pose that maximises it."""

    from .mechanics import build_chain, reach_radius
    from .motion import describe_axes

    axes = describe_axes(assembly)
    if not axes:
        return None
    try:
        chain = build_chain(assembly)
        result = reach_radius(
            chain, subject, q_samples=[{item["instance_id"]: 0.0 for item in axes}]
        )
    except Exception:
        return None

    links = [
        Explanation(
            subject=item["instance_id"],
            quantity="travel",
            value=float(item.get("travel", 0.0)),
            unit=str(item.get("unit") or ""),
            relation="mate limit span",
            evidence="declared",
        )
        for item in axes
    ]
    return Explanation(
        subject=subject,
        quantity="reach_m",
        value=float(result.get("max_radius_m", 0.0)),
        unit="m",
        relation="forward kinematics to the named frame, over sampled joint poses",
        evidence="computed",
        detail=f"{len(axes)} driven joint(s) in the chain",
        inputs=links,
    )


@register("deflection_m")
def _explain_deflection(assembly: Assembly, subject: str) -> Explanation | None:
    """Deflection rests on load, span, section and modulus — in that order of leverage.

    Span enters as a cube, so it is almost always the term worth changing, and
    a reader who does not know that reaches for a stiffer material first.
    """

    from .evidence import evidence_for_kind

    records = evidence_for_kind(assembly, "structural_fea")
    record = next(
        (item for item in records if (item.subject or "") in {subject, ""}), None
    )
    if record is None:
        return None
    return Explanation(
        subject=subject,
        quantity="deflection_m",
        value=record.value,
        unit=record.unit or "m",
        relation="structural solve, attached as evidence",
        evidence=record.status,
        detail=(
            f"{record.source or 'no solver named'}; span enters a beam "
            "deflection as the cube, so it is usually the term with the most "
            "leverage"
        ),
    )


@register("power_w")
def _explain_power(assembly: Assembly, subject: str) -> Explanation | None:
    """The power budget is the sum of what each electrical role draws."""

    from .electrical import analyse_electrical

    payload = analyse_electrical(assembly).as_dict()
    demand = payload.get("demand_a")
    voltage = payload.get("nominal_voltage_v")
    if demand is None:
        return None
    if not voltage:
        # Demand without a bus voltage is a real state and a common one: roles
        # are declared, no power net is. Saying "no power in this design" would
        # be wrong — the current is known and the missing piece is nameable.
        return Explanation(
            subject=subject or getattr(assembly, "id", "assembly"),
            quantity="power_w",
            unit="W",
            relation="bus voltage x total demand current",
            evidence="missing",
            detail=(
                f"{demand} A of demand is declared but no power net carries a "
                "nominal voltage, so there is no wattage to report. Connect a "
                "power net and set nominal_voltage_v"
            ),
            inputs=[
                Explanation(
                    subject=subject or "bus",
                    quantity="demand_a",
                    value=float(demand),
                    unit="A",
                    relation="sum over declared electrical roles",
                    evidence="computed",
                )
            ],
        )
    return Explanation(
        subject=subject or getattr(assembly, "id", "assembly"),
        quantity="power_w",
        value=float(demand) * float(voltage),
        unit="W",
        relation="bus voltage x total demand current",
        evidence="computed",
        detail=(
            f"supply capacity {payload.get('supply_capacity_a')} A against "
            f"{demand} A demanded; headroom {payload.get('headroom')}"
        ),
        inputs=[
            Explanation(
                subject=subject or "bus",
                quantity="demand_a",
                value=float(demand),
                unit="A",
                relation="sum over declared electrical roles",
                evidence="computed",
                detail=f"plant alone draws {payload.get('plant_demand_a')} A",
            ),
            Explanation(
                subject=subject or "bus",
                quantity="nominal_voltage_v",
                value=float(voltage),
                unit="V",
                relation="declared on the power net",
                evidence="declared",
            ),
        ],
    )


def explain(
    assembly: Assembly, subject: str, quantity: str
) -> Explanation:
    """Trace a value back to what produced it.

    A recorded measurement wins over any derivation: if somebody weighed the
    part, that is the answer and the model is the thing to check against it.
    """

    measured = _measured_override(assembly, subject, quantity)
    if measured is not None:
        derived = EXPLAINERS.get(quantity)
        candidate = derived(assembly, subject) if derived else None
        if candidate is not None:
            measured.inputs = [candidate]
            measured.relation = "recorded measurement, model shown beneath"
        return measured

    explainer = EXPLAINERS.get(quantity)
    if explainer is None:
        return Explanation(
            subject=subject,
            quantity=quantity,
            relation="",
            evidence="missing",
            detail=(
                f"no registered explainer for {quantity!r}. Known: "
                f"{sorted(EXPLAINERS)}. A relation has to be declared by the "
                "module that owns it — guessing one would produce a plausible "
                "chain nobody should trust"
            ),
        )
    result = explainer(assembly, subject)
    if result is None:
        return Explanation(
            subject=subject,
            quantity=quantity,
            evidence="missing",
            detail=f"{subject!r} has no {quantity} in this design",
        )
    return result


def explain_summary(assembly: Assembly, subject: str, quantity: str) -> dict[str, Any]:
    payload = explain(assembly, subject, quantity).as_dict()
    payload["not_included"] = [
        "only registered relations are traced; an unregistered quantity says so",
        "this explains how a value was produced, not whether it is right",
    ]
    return payload


__all__ = [
    "EXPLAINERS",
    "Explainer",
    "Explanation",
    "explain",
    "explain_summary",
    "register",
]
