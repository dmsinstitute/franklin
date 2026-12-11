"""Predictions, measurements, and what disagreement between them implies.

Franklin could check a design against a model and it could check a design
against a simulator. It could not check a *model* against reality, because
nothing carried a prediction forward to meet a measurement. That is the open
circuit in the loop: search and constraint reasoning were present, empirical
correction was not.

Three types close it.

:class:`Prediction`
    What a model says will happen, recorded *before* the answer is known. The
    ordering is enforced, not requested: :func:`record_prediction` refuses a
    subject/quantity that already has a measurement. A prediction written after
    the fact is not a prediction, and allowing one would make every score in
    this module meaningless.

:class:`Measurement`
    What actually happened. ``measured`` requires a ``content_sha256`` of the
    source record, the same rule the rest of the evidence system uses — a
    number with no artifact behind it is a declaration.

:class:`Reconciliation`
    The two together: signed error, whether it fell inside the tolerance the
    prediction claimed, and — the part that matters — which model said it.

The last field is what makes this more than a scoreboard. Predictions carry a
``basis``: the model, correlation, or assumption that produced them. When a
measurement contradicts a prediction, every *other* prediction resting on the
same basis is now suspect, whether or not anyone has measured it yet.
:func:`models_in_question` walks that back, so one bench test invalidates the
right set of numbers instead of one.

What this module deliberately does not do is set ``physical_validation``. A
measurement of one quantity on one specimen is not qualification of a design,
and the guards elsewhere in the codebase that pin that flag false are correct.
What a measurement does is move *that quantity* to ``measured`` and put the
model that missed it on notice.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

#: Where a measurement came from. ``simulation`` is included on purpose: a
#: simulator is an independent oracle and disagreeing with it is informative,
#: but it is never confused with a physical result.
MeasurementMethod = Literal[
    "bench_test",
    "instrumented_run",
    "inspection",
    "manufacturer_test_report",
    "simulation",
]

#: Methods that involve a real artifact. Only these can move a quantity to
#: ``measured``; a simulation result stays ``estimated`` however good it is.
PHYSICAL_METHODS: frozenset[str] = frozenset(
    {"bench_test", "instrumented_run", "inspection", "manufacturer_test_report"}
)

#: Default relative tolerance for "the prediction held", when one is not given.
#: 10% is loose on purpose: this is a check on whether the *model* is roughly
#: right, not an acceptance test on the part.
DEFAULT_TOLERANCE = 0.10

_LEDGER_KEY = "prediction_ledger"


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _key(subject: str, quantity: str) -> str:
    return f"{subject}::{quantity}"


class Prediction(BaseModel):
    """What a model expects, written down before the answer is known."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    expected: float
    unit: str
    #: The model, correlation, standard clause, or assumption that produced
    #: this number. Free text, but it is the join key for
    #: :func:`models_in_question`, so be consistent: two predictions from the
    #: same model must spell it the same way.
    basis: str
    #: Relative tolerance within which the prediction counts as held.
    tolerance: float = DEFAULT_TOLERANCE
    note: str = ""

    @model_validator(mode="after")
    def _valid(self) -> Prediction:
        if not self.subject.strip() or not self.quantity.strip():
            raise ValueError("a prediction needs a subject and a quantity")
        if not self.basis.strip():
            raise ValueError(
                "a prediction needs a basis: which model produced it. Without "
                "one a disagreement cannot be traced to anything, and this "
                "ledger's whole purpose is that traceability"
            )
        if not math.isfinite(self.expected):
            raise ValueError("expected must be finite")
        if not self.unit.strip():
            raise ValueError("state the unit; SI at the boundary")
        if not 0.0 < self.tolerance < 10.0:
            raise ValueError("tolerance is a relative fraction in (0, 10)")
        return self

    @property
    def key(self) -> str:
        return _key(self.subject, self.quantity)


class Measurement(BaseModel):
    """What actually happened, with the artifact that says so."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    value: float
    unit: str
    method: MeasurementMethod
    #: Half-width of the measurement uncertainty, same unit. Zero means it was
    #: not characterised, which is worth knowing and is not the same as exact.
    uncertainty: float = 0.0
    #: Hash of the source record: log, report, scan, capture. Required for any
    #: physical method — the existing rule everywhere else in Franklin.
    content_sha256: str = ""
    source: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _valid(self) -> Measurement:
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if not self.unit.strip():
            raise ValueError("state the unit; SI at the boundary")
        if self.uncertainty < 0 or not math.isfinite(self.uncertainty):
            raise ValueError("uncertainty is a non-negative half-width")
        if self.method in PHYSICAL_METHODS and not self.content_sha256:
            raise ValueError(
                f"method={self.method!r} is a physical result and requires "
                "content_sha256 of the source record. Do not invent one: a "
                "measurement with no artifact behind it is a declaration, and "
                "should be recorded as such"
            )
        return self

    @property
    def key(self) -> str:
        return _key(self.subject, self.quantity)

    @property
    def evidence_status(self) -> str:
        """What this measurement lets the quantity claim."""

        return "measured" if self.method in PHYSICAL_METHODS else "estimated"


class Reconciliation(BaseModel):
    """One prediction met by one measurement."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    unit: str
    basis: str
    expected: float
    observed: float
    tolerance: float
    method: MeasurementMethod
    uncertainty: float = 0.0

    @property
    def error(self) -> float:
        """Signed absolute error, observed minus expected."""

        return self.observed - self.expected

    @property
    def relative_error(self) -> float:
        if self.expected == 0.0:
            return math.inf if self.observed != 0.0 else 0.0
        return (self.observed - self.expected) / abs(self.expected)

    @property
    def held(self) -> bool:
        """Whether the prediction survived, allowing for measurement spread."""

        slack = self.tolerance * abs(self.expected) + self.uncertainty
        return abs(self.error) <= slack

    @property
    def direction(self) -> str:
        """Which way the model was wrong — the half that decides urgency.

        A model that over-predicts a capability is dangerous; one that
        under-predicts it is merely wasteful. Naming the direction means a
        reader does not have to work out the sign convention per quantity.
        """

        if self.held:
            return "held"
        return "optimistic" if self.expected > self.observed else "conservative"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "error": self.error,
                "relative_error": self.relative_error,
                "held": self.held,
                "direction": self.direction,
            }
        )
        return payload


class LedgerReport(BaseModel):
    """The whole ledger, scored."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str = ""
    predictions: list[Prediction] = Field(default_factory=list)
    measurements: list[Measurement] = Field(default_factory=list)
    reconciliations: list[Reconciliation] = Field(default_factory=list)
    #: Predictions with no measurement yet: the open questions.
    unmet: list[str] = Field(default_factory=list)
    #: Measurements with no prediction: a missed chance to test the model, and
    #: reported rather than hidden so the habit is visible.
    unpredicted: list[str] = Field(default_factory=list)
    physical_validation: bool = False
    fidelity: str = "recorded_predictions_and_measurements"

    @property
    def held_count(self) -> int:
        return sum(1 for item in self.reconciliations if item.held)

    @property
    def missed(self) -> list[Reconciliation]:
        return [item for item in self.reconciliations if not item.held]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["reconciliations"] = [item.as_dict() for item in self.reconciliations]
        payload["held_count"] = self.held_count
        payload["missed_count"] = len(self.missed)
        payload["artifact_sha256"] = _sha256(payload)
        return payload


class SuspectModel(BaseModel):
    """A basis a measurement has contradicted, and what else rests on it."""

    model_config = ConfigDict(extra="forbid")

    basis: str
    #: Reconciliations that failed, in the words of this basis.
    contradicted_by: list[str] = Field(default_factory=list)
    #: The worst relative error seen against this basis.
    worst_relative_error: float = 0.0
    direction: str = "held"
    #: Predictions on the same basis that nobody has measured. These are the
    #: point of the type: they have not failed, but they are now resting on a
    #: model that has, so they should not be treated as settled.
    unverified_dependents: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _bag(assembly: Assembly) -> dict[str, Any]:
    bag = assembly.parameter_records.get(_LEDGER_KEY)
    if not isinstance(bag, dict):
        bag = {"predictions": [], "measurements": []}
        assembly.parameter_records[_LEDGER_KEY] = bag
    bag.setdefault("predictions", [])
    bag.setdefault("measurements", [])
    return bag


def list_predictions(assembly: Assembly) -> list[Prediction]:
    return [Prediction.model_validate(row) for row in _bag(assembly)["predictions"]]


def list_measurements(assembly: Assembly) -> list[Measurement]:
    return [Measurement.model_validate(row) for row in _bag(assembly)["measurements"]]


@gated("ledger.record_prediction")
def record_prediction(
    assembly: Assembly,
    *,
    subject: str,
    quantity: str,
    expected: float,
    unit: str,
    basis: str,
    tolerance: float = DEFAULT_TOLERANCE,
    note: str = "",
) -> Prediction:
    """Record what a model expects, before the answer is known.

    Refuses if this subject/quantity has already been measured. That is the
    whole integrity of the ledger: a prediction entered after the measurement
    scores perfectly and teaches nothing, and there is no way to tell the two
    apart later from the stored record.
    """

    prediction = Prediction(
        subject=subject,
        quantity=quantity,
        expected=expected,
        unit=unit,
        basis=basis,
        tolerance=tolerance,
        note=note,
    )
    bag = _bag(assembly)
    measured = {_key(row["subject"], row["quantity"]) for row in bag["measurements"]}
    if prediction.key in measured:
        raise ValueError(
            f"{prediction.key} has already been measured; a prediction "
            "recorded after the fact is not a prediction. Record it against a "
            "quantity that is still open, or start a new subject"
        )
    bag["predictions"] = [
        row
        for row in bag["predictions"]
        if _key(row["subject"], row["quantity"]) != prediction.key
    ]
    bag["predictions"].append(prediction.model_dump(mode="json"))
    return prediction


@gated("ledger.record_measurement")
def record_measurement(
    assembly: Assembly,
    *,
    subject: str,
    quantity: str,
    value: float,
    unit: str,
    method: MeasurementMethod,
    uncertainty: float = 0.0,
    content_sha256: str = "",
    source: str = "",
    note: str = "",
    replicate: bool = False,
) -> Measurement:
    """Record what actually happened.

    ``replicate=True`` appends a repeat rather than replacing the previous
    reading. Repeats are what let :func:`reliability` say anything: one
    measurement is an anecdote, and step 8 of the loop asks for the target to
    be reached *reliably*, which is a statement about spread rather than about
    a single number.
    """

    measurement = Measurement(
        subject=subject,
        quantity=quantity,
        value=value,
        unit=unit,
        method=method,
        uncertainty=uncertainty,
        content_sha256=content_sha256,
        source=source,
        note=note,
    )
    bag = _bag(assembly)
    if not replicate:
        bag["measurements"] = [
            row
            for row in bag["measurements"]
            if _key(row["subject"], row["quantity"]) != measurement.key
        ]
    bag["measurements"].append(measurement.model_dump(mode="json"))
    return measurement


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


class Reliability(BaseModel):
    """Whether a quantity has been shown to hold, not merely to have held once."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    unit: str
    runs: int
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float
    #: Relative spread. The number that decides whether "it works" is a claim
    #: about the machine or about one afternoon.
    coefficient_of_variation: float = 0.0
    #: Runs needed before spread means anything. Below this the verdict is
    #: ``insufficient`` rather than pass or fail.
    required_runs: int = 3

    @property
    def verdict(self) -> str:
        if self.runs < self.required_runs:
            return "insufficient"
        return "repeatable" if self.coefficient_of_variation <= 0.10 else "scattered"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["verdict"] = self.verdict
        return payload


@gated("physical_agent.hardware.ledger.reliability")
def reliability(assembly: Assembly, *, required_runs: int = 3) -> list[Reliability]:
    """Spread per measured quantity, so "reliably" can be a number.

    A single reading gives ``insufficient``: it is not evidence of
    repeatability and should not be allowed to look like it.
    """

    grouped: dict[tuple[str, str], list[Measurement]] = {}
    for item in list_measurements(assembly):
        grouped.setdefault((item.subject, item.quantity), []).append(item)

    out: list[Reliability] = []
    for (subject, quantity), items in sorted(grouped.items()):
        values = [item.value for item in items]
        mean = sum(values) / len(values)
        spread = _stdev(values)
        out.append(
            Reliability(
                subject=subject,
                quantity=quantity,
                unit=items[0].unit,
                runs=len(values),
                mean=mean,
                standard_deviation=spread,
                minimum=min(values),
                maximum=max(values),
                coefficient_of_variation=(spread / abs(mean)) if mean else 0.0,
                required_runs=required_runs,
            )
        )
    return out


@gated("physical_agent.hardware.ledger.reconcile")
def reconcile(assembly: Assembly) -> LedgerReport:
    """Score every prediction that has since been measured."""

    predictions = list_predictions(assembly)
    measurements = list_measurements(assembly)
    # With repeats, score the prediction against the mean: a prediction is a
    # claim about the process, not about whichever run happened to be logged
    # last.
    grouped: dict[str, list[Measurement]] = {}
    for item in measurements:
        grouped.setdefault(item.key, []).append(item)
    by_key: dict[str, Measurement] = {}
    for key, items in grouped.items():
        if len(items) == 1:
            by_key[key] = items[0]
            continue
        mean = sum(item.value for item in items) / len(items)
        spread = _stdev([item.value for item in items])
        by_key[key] = items[0].model_copy(
            update={
                "value": mean,
                # Repeat scatter is a real uncertainty and belongs in the
                # tolerance the prediction is judged against.
                "uncertainty": max(max(i.uncertainty for i in items), spread),
                "note": f"mean of {len(items)} repeats (sd {spread:.4g})",
            }
        )

    reconciliations: list[Reconciliation] = []
    unmet: list[str] = []
    for prediction in predictions:
        observed = by_key.get(prediction.key)
        if observed is None:
            unmet.append(prediction.key)
            continue
        if observed.unit != prediction.unit:
            raise ValueError(
                f"{prediction.key}: predicted in {prediction.unit!r} and "
                f"measured in {observed.unit!r}. Normalise to SI at the "
                "boundary rather than comparing across units"
            )
        reconciliations.append(
            Reconciliation(
                subject=prediction.subject,
                quantity=prediction.quantity,
                unit=prediction.unit,
                basis=prediction.basis,
                expected=prediction.expected,
                observed=observed.value,
                tolerance=prediction.tolerance,
                method=observed.method,
                uncertainty=observed.uncertainty,
            )
        )
    predicted_keys = {item.key for item in predictions}
    unpredicted = sorted(
        item.key for item in measurements if item.key not in predicted_keys
    )
    return LedgerReport(
        assembly_id=getattr(assembly, "id", ""),
        predictions=predictions,
        measurements=measurements,
        reconciliations=reconciliations,
        unmet=sorted(unmet),
        unpredicted=unpredicted,
    )


@gated("physical_agent.hardware.ledger.models_in_question")
def models_in_question(assembly: Assembly) -> list[SuspectModel]:
    """Which models a measurement has contradicted, and what else rests on them.

    This is the back-propagation step, and the reason a prediction carries a
    basis at all. Measuring one quantity does not only settle that quantity: it
    is a test of whatever model produced the number. When the model fails,
    every other prediction standing on it is unsettled too — including the ones
    that look fine because nobody has measured them.

    Sorted worst-first by relative error, so the model that is most wrong is
    the one you read first.
    """

    report = reconcile(assembly)
    by_basis: dict[str, list[Reconciliation]] = {}
    for item in report.reconciliations:
        by_basis.setdefault(item.basis, []).append(item)

    unmeasured_by_basis: dict[str, list[str]] = {}
    for prediction in report.predictions:
        if prediction.key in set(report.unmet):
            unmeasured_by_basis.setdefault(prediction.basis, []).append(prediction.key)

    suspects: list[SuspectModel] = []
    for basis, items in by_basis.items():
        missed = [item for item in items if not item.held]
        if not missed:
            continue
        worst = max(missed, key=lambda item: abs(item.relative_error))
        suspects.append(
            SuspectModel(
                basis=basis,
                contradicted_by=sorted(f"{i.subject}::{i.quantity}" for i in missed),
                worst_relative_error=worst.relative_error,
                direction=worst.direction,
                unverified_dependents=sorted(unmeasured_by_basis.get(basis, [])),
            )
        )
    suspects.sort(key=lambda item: -abs(item.worst_relative_error))
    return suspects


@gated("physical_agent.hardware.ledger.ledger_summary")
def ledger_summary(assembly: Assembly) -> dict[str, Any]:
    """Ledger plus back-propagation, as one payload for a tool result."""

    report = reconcile(assembly)
    suspects = models_in_question(assembly)
    payload = report.as_dict()
    payload["models_in_question"] = [item.as_dict() for item in suspects]
    payload["reliability"] = [item.as_dict() for item in reliability(assembly)]
    payload["not_included"] = [
        "physical_validation: a measured quantity is not a qualified design",
        "repeat spread is reported, but no distribution is assumed and no "
        "confidence interval is claimed",
    ]
    return payload


__all__ = [
    "DEFAULT_TOLERANCE",
    "PHYSICAL_METHODS",
    "LedgerReport",
    "Measurement",
    "MeasurementMethod",
    "Prediction",
    "Reconciliation",
    "Reliability",
    "SuspectModel",
    "ledger_summary",
    "list_measurements",
    "list_predictions",
    "models_in_question",
    "reconcile",
    "record_measurement",
    "record_prediction",
    "reliability",
]
