"""Wear, obsolescence, service access, and telemetry from a running machine.

Four gaps that share one theme: Franklin's model of a design stopped at the
moment it was fabricated. Nothing represented a part wearing out, a supplier
discontinuing it, an engineer needing to reach it, or the machine reporting back
once it was running.

**Wear.** Bearings had L10 life; guides, gears and seals had nothing. Archard's
law gives a first-order volume loss from load, sliding distance and a material
pair's wear coefficient. Coefficients span orders of magnitude, so the answer is
a screen — "this rail is consumable at this duty" — not a service interval.

**Obsolescence.** Zero representation. A design pinned to a discontinued part is
unbuildable in a way no geometric check can see, and the failure arrives as a
purchase order that cannot be filled.

**Service access.** Fastener access was checked; nothing asked whether a
*component* can be removed once its neighbours are in place. A bearing you
cannot reach is a machine you replace instead of repair.

**Telemetry.** :mod:`ledger` accepted a bench measurement. It could not consume
a running machine's logs, which is the largest source of measurement anybody
has, and the only one that arrives continuously.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Archard dimensionless wear coefficients by contact pair. Spread across
#: orders of magnitude is real and is why this is a screen: a lubricated steel
#: pair and a dry polymer one differ by 10^4.
WEAR_COEFFICIENT: dict[str, float] = {
    "steel_on_steel_lubricated": 1e-7,
    "steel_on_steel_dry": 1e-3,
    "steel_on_bronze": 1e-5,
    "steel_on_polymer": 1e-6,
    "polymer_on_polymer": 1e-5,
    "hardened_on_hardened_lubricated": 1e-8,
}

#: Indentation hardness, Pa, for the softer member of the pair.
HARDNESS_PA: dict[str, float] = {
    "steel_on_steel_lubricated": 2.0e9,
    "steel_on_steel_dry": 2.0e9,
    "steel_on_bronze": 0.6e9,
    "steel_on_polymer": 0.1e9,
    "polymer_on_polymer": 0.08e9,
    "hardened_on_hardened_lubricated": 6.0e9,
}

LifecycleStatus = Literal[
    "active", "not_recommended_for_new_design", "last_time_buy", "obsolete", "unknown"
]

#: Statuses that should stop a design going further without a decision.
BLOCKING_STATUS: frozenset[str] = frozenset({"last_time_buy", "obsolete"})


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


# -- wear --------------------------------------------------------------- #


class WearEstimate(BaseModel):
    """Archard volume loss for one sliding contact."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    pair: str
    normal_load_n: float
    sliding_distance_m: float
    wear_coefficient: float
    hardness_pa: float
    volume_loss_m3: float
    #: Depth lost over the apparent contact area, if one was given.
    depth_loss_m: float | None = None
    allowable_depth_m: float | None = None

    @property
    def consumed_fraction(self) -> float | None:
        if self.depth_loss_m is None or not self.allowable_depth_m:
            return None
        return self.depth_loss_m / self.allowable_depth_m

    @property
    def verdict(self) -> str:
        fraction = self.consumed_fraction
        if fraction is None:
            return "unquantified"
        if fraction >= 1.0:
            return "worn_out"
        return "acceptable" if fraction < 0.5 else "consumable"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["consumed_fraction"] = self.consumed_fraction
        payload["verdict"] = self.verdict
        return payload


def archard_wear(
    *,
    subject: str,
    pair: str,
    normal_load_n: float,
    sliding_distance_m: float,
    contact_area_m2: float | None = None,
    allowable_depth_m: float | None = None,
) -> WearEstimate:
    """Volume lost to sliding wear: ``V = k F L / H``.

    A first-order screen. Archard assumes a steady regime with no seizure, no
    third-body debris and no lubrication breakdown, all of which change the
    answer by more than the coefficient's own uncertainty.
    """

    if pair not in WEAR_COEFFICIENT:
        raise ValueError(
            f"unknown contact pair {pair!r}; known: {sorted(WEAR_COEFFICIENT)}"
        )
    if normal_load_n < 0 or sliding_distance_m < 0:
        raise ValueError("load and sliding distance must be non-negative")

    coefficient = WEAR_COEFFICIENT[pair]
    hardness = HARDNESS_PA[pair]
    volume = coefficient * normal_load_n * sliding_distance_m / hardness
    depth = volume / contact_area_m2 if contact_area_m2 else None
    return WearEstimate(
        subject=subject,
        pair=pair,
        normal_load_n=normal_load_n,
        sliding_distance_m=sliding_distance_m,
        wear_coefficient=coefficient,
        hardness_pa=hardness,
        volume_loss_m3=volume,
        depth_loss_m=depth,
        allowable_depth_m=allowable_depth_m,
    )


def sliding_distance_m(
    *, stroke_m: float, cycles: float, passes_per_cycle: int = 2
) -> float:
    """Total sliding for a reciprocating axis over its life."""

    if stroke_m < 0 or cycles < 0:
        raise ValueError("stroke and cycles must be non-negative")
    return stroke_m * cycles * passes_per_cycle


# -- obsolescence ------------------------------------------------------- #


class SupplyRecord(BaseModel):
    """What is known about a part's availability."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    designation: str = ""
    status: LifecycleStatus = "unknown"
    #: Alternates that would drop in. Empty is a finding, not a default.
    second_sources: list[str] = Field(default_factory=list)
    note: str = ""
    source: str = ""

    @property
    def blocking(self) -> bool:
        return self.status in BLOCKING_STATUS and not self.second_sources

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["blocking"] = self.blocking
        return payload


_SUPPLY_KEY = "supply_records"


@gated("lifecycle.set_supply_status")
def set_supply_status(
    assembly: Assembly,
    *,
    instance_id: str,
    status: LifecycleStatus,
    designation: str = "",
    second_sources: list[str] | None = None,
    note: str = "",
    source: str = "",
) -> SupplyRecord:
    """Record what is known about one part's availability.

    Franklin does not check stock or scrape distributors — availability rots
    and is unverifiable from inside a design tool. What it can do is hold what
    somebody found out, and refuse to let ``obsolete`` sit quietly in a BOM.
    """

    record = SupplyRecord(
        instance_id=instance_id,
        designation=designation,
        status=status,
        second_sources=list(second_sources or []),
        note=note,
        source=source,
    )
    bag = assembly.parameter_records.setdefault(_SUPPLY_KEY, {})
    if isinstance(bag, dict):
        # Store the model's own fields, not as_dict: that adds the derived
        # blocking flag, which the model forbids on the way back in.
        bag[instance_id] = record.model_dump(mode="json")
    return record


@gated("lifecycle.check_supply")
def check_supply(assembly: Assembly) -> dict[str, Any]:
    """Which parts are a procurement risk, and which nobody has checked."""

    bag = assembly.parameter_records.get(_SUPPLY_KEY)
    records = {
        key: SupplyRecord.model_validate(value)
        for key, value in (bag or {}).items()
        if isinstance(value, dict)
    }
    placed = {item.instance_id for item in assembly.instances}
    unchecked = sorted(placed - set(records))
    blocking = sorted(key for key, item in records.items() if item.blocking)
    payload = {
        "assembly_id": getattr(assembly, "id", ""),
        "passed": not blocking,
        "records": {key: item.as_dict() for key, item in sorted(records.items())},
        "blocking": blocking,
        "unchecked": unchecked,
        "detail": (
            f"{len(blocking)} part(s) obsolete or on last-time-buy with no "
            f"second source; {len(unchecked)} never checked"
        ),
        "not_included": [
            "stock, price, lead time: Franklin does not query distributors",
            "an unchecked part is not an available one",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


# -- service access ----------------------------------------------------- #


@gated("lifecycle.check_service_access")
def check_service_access(
    assembly: Assembly,
    instance_id: str,
    *,
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    samples: int = 24,
) -> dict[str, Any]:
    """Can this component be withdrawn along ``direction`` without hitting anything?

    Sweeps the part's own collision box along the direction and tests it
    against every other placed instance. A swept-box test, so it is
    conservative: it will occasionally report a blockage a real part could be
    wiggled past, and it will not miss one.
    """

    placements = assembly.solve()
    try:
        target = assembly.instance(instance_id)
    except Exception:
        return {"ok": False, "detail": f"no instance {instance_id!r}"}

    axis = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 0:
        raise ValueError("withdrawal direction must be a non-zero vector")
    axis = axis / norm

    mesh = target.part.collision_mesh().transformed(placements[instance_id])
    low, high = np.asarray(mesh.bounds()[0]), np.asarray(mesh.bounds()[1])
    span = float(np.max(high - low))

    others: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for instance in assembly.instances:
        if instance.instance_id == instance_id:
            continue
        other = instance.part.collision_mesh().transformed(
            placements[instance.instance_id]
        )
        others[instance.instance_id] = (
            np.asarray(other.bounds()[0]),
            np.asarray(other.bounds()[1]),
        )

    # Withdraw by up to three of the part's own longest dimension: far enough
    # to be clear of anything it was nested inside.
    blockers: list[str] = []
    for step in range(1, samples + 1):
        offset = axis * (3.0 * span * step / samples)
        moved_low, moved_high = low + offset, high + offset
        for name, (other_low, other_high) in others.items():
            overlap = np.minimum(moved_high, other_high) - np.maximum(
                moved_low, other_low
            )
            if bool(np.all(overlap > 1e-6)) and name not in blockers:
                blockers.append(name)

    payload = {
        "ok": not blockers,
        "instance_id": instance_id,
        "direction": list(direction),
        "blocked_by": sorted(blockers),
        "withdrawal_m": 3.0 * span,
        "detail": (
            f"{instance_id} withdraws freely"
            if not blockers
            else f"{instance_id} fouls {sorted(blockers)} on the way out"
        ),
        "fidelity": "swept_axis_aligned_box, conservative",
        "not_included": [
            "rotation, articulation, or wiggling the part past an obstruction",
            "tool and hand access, which is a larger envelope than the part",
            "harnesses and anything flexible",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


# -- telemetry ---------------------------------------------------------- #


@gated("physical_agent.hardware.lifecycle.ingest_telemetry")
def ingest_telemetry(
    assembly: Assembly,
    *,
    subject: str,
    quantity: str,
    samples: list[float],
    unit: str,
    content_sha256: str,
    source: str = "",
    aggregate: Literal["mean", "max", "min", "rms"] = "mean",
) -> dict[str, Any]:
    """Fold a running machine's log into the prediction ledger.

    A telemetry stream is many readings of one quantity, which is exactly what
    :func:`ledger.reliability` wants and what a single bench figure can never
    provide. Each sample is recorded as a replicate, so spread survives into
    the verdict rather than being averaged away at the door.

    ``instrumented_run`` requires ``content_sha256`` like any physical method:
    a log with no artifact behind it is a declaration.
    """

    from .ledger import record_measurement, reliability

    if not samples:
        raise ValueError("no samples; an empty stream is not a measurement")
    values = [float(item) for item in samples if math.isfinite(float(item))]
    if not values:
        raise ValueError("every sample was non-finite")

    for value in values:
        record_measurement(
            assembly,
            subject=subject,
            quantity=quantity,
            value=value,
            unit=unit,
            method="instrumented_run",
            content_sha256=content_sha256,
            source=source,
            note=f"telemetry sample, {aggregate} reported",
            replicate=True,
        )
    stats = next(
        (
            item
            for item in reliability(assembly)
            if item.subject == subject and item.quantity == quantity
        ),
        None,
    )
    payload = {
        "ok": True,
        "subject": subject,
        "quantity": quantity,
        "ingested": len(values),
        "reliability": stats.as_dict() if stats else None,
        "not_included": [
            "no outlier rejection: every sample is kept, and spread says so",
            "no time series; order is not retained, only the population",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "BLOCKING_STATUS",
    "HARDNESS_PA",
    "WEAR_COEFFICIENT",
    "LifecycleStatus",
    "SupplyRecord",
    "WearEstimate",
    "archard_wear",
    "check_service_access",
    "check_supply",
    "ingest_telemetry",
    "set_supply_status",
    "sliding_distance_m",
]
