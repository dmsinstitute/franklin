"""Physical closure: the path by which a model can be contradicted, and lose.

Franklin can record what a model expects and what a bench later read. What it
has never had is the *consequence*. A prediction that misses is scored and
filed; the evidence produced by the model that made it stays exactly as valid
as before, the gates that consumed that evidence stay closed, and the design
carries on as though nothing happened. AGENTS.md calls this step "use failures
to update your model of the situation, not just the design", and nothing in the
repository implemented it.

That is the honest reason ``physical_validation`` has been false by
construction rather than by circumstance: not because the world had never been
consulted, but because there was no machinery for the world to *win*.

Two directions, and both matter:

**A disagreement invalidates.** When a measurement contradicts the prediction a
model made, every evidence record resting on that model is marked invalidated,
and every gate that consumed it reopens. The design becomes *less* qualified
than it was five minutes ago, which is the correct direction and the one no
system does by accident.

**An agreement can qualify — under a bar deliberately set high.** A claim earns
``physical_validation`` only when all of it holds:

* a prediction was recorded *before* the measurement existed (the ledger already
  refuses the reverse, which is what makes this checkable rather than trusted);
* the measurement agrees inside the stated tolerance;
* there are at least :data:`MINIMUM_REPLICATES` readings, because one reading is
  an anecdote and the loop asks for the target to be reached *reliably*;
* the method is one that touched hardware — a simulator agreeing with itself
  closes nothing;
* the reading carries a content hash, so the raw record can be found again.

Anything short of all five is refused with the specific reason, and the claim
stays unqualified. There is no argument, no override and no flag.

What this is not: a robot driver. :class:`HardwareAdapter` is the seam where one
would attach, and :class:`BenchAdapter` is a manual-entry backend that carries
provenance properly. Attaching a real machine is a separate binding, and this
module refuses to pretend otherwise.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

#: Methods that involved physical hardware, named from the ledger's own
#: ``MeasurementMethod`` vocabulary rather than a second one invented here.
#: ``simulation`` is pointedly absent: a simulator agreeing with a simulator is
#: a consistency check, not a closure.
PHYSICAL_METHODS = frozenset(
    {"bench_test", "instrumented_run", "inspection", "manufacturer_test_report"}
)

#: One reading is an anecdote. Reliability is a claim about spread.
MINIMUM_REPLICATES = 3

ClosureVerdict = Literal["closed", "contradicted", "insufficient", "open"]


class ClosureError(ValueError):
    """A closure that cannot be granted, with the reason it cannot."""


# ------------------------------------------------------------------ #
# The hardware seam
# ------------------------------------------------------------------ #


class HardwareAdapter(Protocol):
    """Where a real machine would attach.

    Deliberately tiny. Franklin's job is not to be a fieldbus; it is to be the
    thing that knows what a reading *means* once it arrives. An EtherCAT or
    ROS 2 binding implements this and nothing else changes.
    """

    name: str
    physical: bool

    def read(self, subject: str, quantity: str) -> dict[str, Any]:
        """Return ``{value, unit, uncertainty, content_sha256, source}``."""


class BenchAdapter:
    """Manual bench entry, with provenance rather than a bare number.

    The point is the hash. A measurement typed in from a photograph of a dial
    gauge is a real measurement and can close a claim; the same number typed in
    from memory cannot be distinguished from a guess later. Requiring the raw
    record's hash is what keeps those apart, and it is why this backend exists
    instead of letting callers pass floats straight into the ledger.
    """

    name = "bench"
    physical = True

    def __init__(self, readings: dict[tuple[str, str], dict[str, Any]]) -> None:
        self._readings = readings

    def read(self, subject: str, quantity: str) -> dict[str, Any]:
        record = self._readings.get((subject, quantity))
        if record is None:
            raise ClosureError(
                f"bench has no reading for {subject!r}/{quantity!r}"
            )
        if not record.get("content_sha256"):
            raise ClosureError(
                f"{subject!r}/{quantity!r} has no content_sha256; a reading "
                "without a raw record cannot be told from a guess later"
            )
        return record


class SimulatedAdapter:
    """A simulator standing in for hardware, and saying so.

    Exists so the closure machinery can be exercised and tested without a
    bench. ``physical`` is false, so a claim read through it is refused at the
    method gate — which is the behaviour under test as much as any other.
    """

    name = "simulated"
    physical = False

    def __init__(self, readings: dict[tuple[str, str], dict[str, Any]]) -> None:
        self._readings = readings

    def read(self, subject: str, quantity: str) -> dict[str, Any]:
        record = self._readings.get((subject, quantity))
        if record is None:
            raise ClosureError(f"no simulated reading for {subject}/{quantity}")
        return record


# ------------------------------------------------------------------ #
# Dependency: which evidence rests on which model
# ------------------------------------------------------------------ #


class ModelDependency(BaseModel):
    """A claim that one evidence record rests on one predicted quantity.

    This edge is the whole mechanism. Without it a contradicted prediction has
    nowhere to propagate, and the ledger is a scoreboard rather than a control
    loop.
    """

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    subject: str
    quantity: str
    note: str = ""

    @property
    def key(self) -> str:
        return f"{self.subject}::{self.quantity}"


def _bag(assembly: Any) -> dict[str, Any]:
    store = assembly.parameter_records.setdefault(
        "physical_closure", {"dependencies": [], "closures": [], "invalidated": {}}
    )
    store.setdefault("dependencies", [])
    store.setdefault("closures", [])
    store.setdefault("invalidated", {})
    return store


def declare_dependency(
    assembly: Any, *, evidence_id: str, subject: str, quantity: str, note: str = ""
) -> ModelDependency:
    """State that a piece of evidence rests on a predicted quantity."""

    dependency = ModelDependency(
        evidence_id=evidence_id, subject=subject, quantity=quantity, note=note
    )
    bag = _bag(assembly)
    bag["dependencies"] = [
        row for row in bag["dependencies"]
        if not (row["evidence_id"] == evidence_id
                and row["subject"] == subject
                and row["quantity"] == quantity)
    ]
    bag["dependencies"].append(dependency.model_dump(mode="json"))
    return dependency


def list_dependencies(assembly: Any) -> list[ModelDependency]:
    return [ModelDependency.model_validate(row) for row in _bag(assembly)["dependencies"]]


# ------------------------------------------------------------------ #
# Closure
# ------------------------------------------------------------------ #


class Closure(BaseModel):
    """One claim, and whether the physical world has settled it."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    verdict: ClosureVerdict
    expected: float | None = None
    measured: float | None = None
    unit: str = ""
    tolerance: float = 0.0
    error: float | None = None
    replicates: int = 0
    method: str = ""
    physical_method: bool = False
    content_sha256: str = ""
    reasons: list[str] = Field(default_factory=list)
    #: True only for a verdict of ``closed`` that met every condition.
    physical_validation: bool = False

    @property
    def key(self) -> str:
        return f"{self.subject}::{self.quantity}"


@gated("closure.evaluate_closure")
def evaluate_closure(assembly: Any, *, subject: str, quantity: str) -> Closure:
    """Decide whether the world has settled one predicted quantity.

    Every refusal names its own reason. "Not validated" with no cause is the
    kind of verdict that gets argued with and then overridden; "two replicates,
    three required" is one somebody can act on.
    """

    from .ledger import list_measurements, list_predictions

    predictions = {
        f"{p.subject}::{p.quantity}": p for p in list_predictions(assembly)
    }
    readings = [
        m for m in list_measurements(assembly)
        if m.subject == subject and m.quantity == quantity
    ]
    key = f"{subject}::{quantity}"
    prediction = predictions.get(key)

    reasons: list[str] = []
    if prediction is None:
        reasons.append("no prediction was recorded before the measurement")
    if not readings:
        return Closure(
            subject=subject, quantity=quantity, verdict="open",
            reasons=[*reasons, "no measurement has been taken"],
        )

    mean = sum(item.value for item in readings) / len(readings)
    method = readings[0].method
    physical = method in PHYSICAL_METHODS
    hashed = all(bool(item.content_sha256) for item in readings)

    if prediction is None:
        return Closure(
            subject=subject, quantity=quantity, verdict="insufficient",
            measured=mean, unit=readings[0].unit, replicates=len(readings),
            method=method, physical_method=physical, reasons=reasons,
        )

    error = abs(mean - prediction.expected)
    agrees = error <= prediction.tolerance

    if not agrees:
        # The interesting outcome. A model has been contradicted by the world,
        # and what follows is not a note in a report — it is invalidation.
        return Closure(
            subject=subject, quantity=quantity, verdict="contradicted",
            expected=prediction.expected, measured=mean, unit=prediction.unit,
            tolerance=prediction.tolerance, error=error,
            replicates=len(readings), method=method, physical_method=physical,
            content_sha256=readings[0].content_sha256,
            reasons=[
                f"measured {mean:.6g} against predicted {prediction.expected:.6g} "
                f"{prediction.unit}, outside a tolerance of {prediction.tolerance:.6g}"
            ],
        )

    if len(readings) < MINIMUM_REPLICATES:
        reasons.append(
            f"{len(readings)} replicate(s); {MINIMUM_REPLICATES} required, "
            "because reliability is a claim about spread"
        )
    if not physical:
        reasons.append(
            f"method {method!r} did not touch hardware; a simulator agreeing "
            "with itself closes nothing"
        )
    if not hashed:
        reasons.append("a reading is missing content_sha256")

    if reasons:
        return Closure(
            subject=subject, quantity=quantity, verdict="insufficient",
            expected=prediction.expected, measured=mean, unit=prediction.unit,
            tolerance=prediction.tolerance, error=error,
            replicates=len(readings), method=method, physical_method=physical,
            reasons=reasons,
        )

    return Closure(
        subject=subject, quantity=quantity, verdict="closed",
        expected=prediction.expected, measured=mean, unit=prediction.unit,
        tolerance=prediction.tolerance, error=error,
        replicates=len(readings), method=method, physical_method=True,
        content_sha256=readings[0].content_sha256,
        physical_validation=True,
        reasons=["prediction preceded measurement, agreed within tolerance, "
                 f"{len(readings)} physical replicates, hashed"],
    )


@gated("physical_agent.hardware.closure.close_the_loop")
def close_the_loop(assembly: Any) -> dict[str, Any]:
    """Evaluate every predicted quantity and apply the consequences.

    This is the step the loop was missing. Contradictions invalidate the
    evidence that rested on the contradicted model and reopen the gates that
    consumed it; closures record which claims the world has actually settled.
    """

    from .evidence import list_evidence
    from .ledger import list_measurements, list_predictions

    predictions = list_predictions(assembly)
    measured_keys = {
        f"{m.subject}::{m.quantity}" for m in list_measurements(assembly)
    }
    dependencies = list_dependencies(assembly)
    evidence = {item.id: item for item in list_evidence(assembly)}

    closures: list[Closure] = []
    for prediction in predictions:
        key = f"{prediction.subject}::{prediction.quantity}"
        if key not in measured_keys:
            continue
        closures.append(
            evaluate_closure(
                assembly, subject=prediction.subject, quantity=prediction.quantity
            )
        )

    contradicted = {item.key for item in closures if item.verdict == "contradicted"}
    invalidated: dict[str, dict[str, Any]] = {}
    reopened_gates: set[str] = set()
    for dependency in dependencies:
        if dependency.key not in contradicted:
            continue
        record = evidence.get(dependency.evidence_id)
        if record is None:
            continue
        invalidated[dependency.evidence_id] = {
            "evidence_id": dependency.evidence_id,
            "kind": record.kind,
            "contradicted_by": dependency.key,
            "gates_reopened": list(record.gates),
            "note": (
                "the model this evidence rests on was contradicted by "
                "measurement; the evidence does not survive it"
            ),
        }
        reopened_gates.update(record.gates)

    bag = _bag(assembly)
    bag["closures"] = [item.model_dump(mode="json") for item in closures]
    bag["invalidated"] = invalidated

    settled = [item for item in closures if item.verdict == "closed"]
    return {
        "schema": "franklin.physical_closure.v1",
        "evaluated": len(closures),
        "closed": [item.key for item in settled],
        "contradicted": sorted(contradicted),
        "insufficient": [
            {"key": item.key, "reasons": item.reasons}
            for item in closures if item.verdict == "insufficient"
        ],
        "invalidated_evidence": list(invalidated.values()),
        "reopened_gates": sorted(reopened_gates),
        # The only place in Franklin where this can be true, and only for the
        # specific claims that earned it. Never a property of the design.
        "physically_validated_claims": [item.key for item in settled],
        "physical_validation": False,
        "note": (
            "physical_validation is granted per claim, never to a design. A "
            "closed claim means one quantity was predicted, then measured on "
            "hardware, and agreed."
        ),
    }


def invalidated_evidence(assembly: Any) -> dict[str, dict[str, Any]]:
    """Evidence currently invalidated by a contradicted model."""

    return dict(_bag(assembly)["invalidated"])


def take_reading(
    assembly: Any,
    adapter: HardwareAdapter,
    *,
    subject: str,
    quantity: str,
    replicate: bool = True,
) -> dict[str, Any]:
    """Pull one reading through an adapter and file it in the ledger.

    The adapter supplies provenance; the ledger supplies the integrity rule
    that a prediction cannot be entered afterwards. Neither is useful alone.
    """

    from .ledger import record_measurement

    reading = adapter.read(subject, quantity)
    method = "bench_test" if getattr(adapter, "physical", False) else "simulation"
    measurement = record_measurement(
        assembly,
        subject=subject,
        quantity=quantity,
        value=float(reading["value"]),
        unit=str(reading.get("unit", "")),
        method=reading.get("method", method),
        uncertainty=float(reading.get("uncertainty", 0.0)),
        content_sha256=str(reading.get("content_sha256", "")),
        source=str(reading.get("source", adapter.name)),
        replicate=replicate,
    )
    return {
        "ok": True,
        "adapter": adapter.name,
        "physical": bool(getattr(adapter, "physical", False)),
        "subject": subject,
        "quantity": quantity,
        "value": measurement.value,
        "unit": measurement.unit,
    }


def closure_report(assembly: Any) -> dict[str, Any]:
    """What the physical world has and has not settled about this design."""

    stored = [Closure.model_validate(row) for row in _bag(assembly)["closures"]]
    by_verdict: dict[str, list[str]] = {}
    for item in stored:
        by_verdict.setdefault(item.verdict, []).append(item.key)
    return {
        "schema": "franklin.closure_report.v1",
        "claims": len(stored),
        "by_verdict": by_verdict,
        "invalidated_evidence": list(invalidated_evidence(assembly).values()),
        "digest": hashlib.sha256(
            json.dumps(
                [item.model_dump(mode="json") for item in stored],
                sort_keys=True, separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "physical_validation": False,
    }
