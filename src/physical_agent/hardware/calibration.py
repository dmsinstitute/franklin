"""Fit a model to what was measured, and version the result.

:mod:`ledger` detects that a model is wrong and says which other predictions
rest on it. It stops there, which leaves the last step of the loop — *use
failures to update the world model* — as something a person does by editing a
constant. This module does the update.

The shape is deliberately narrow. A caller supplies the model's free parameters
and a function that predicts a subject's value from them; the fit minimises
squared error against the measurements already in the ledger for that basis.
What comes back is not just fitted numbers but whether fitting *helped*, and by
how much, because a fit that does not reduce error is a fit that should be
rejected rather than adopted.

Four guards, each protecting against a specific way calibration lies:

**Underdetermined fits are refused.** Fewer measurements than free parameters
means the residual can be driven to zero by construction. Two free parameters
and two points is not a calibration, it is an interpolation, so at least one
more measurement than parameter is required.

**A fit that does not improve is not adopted.** The report carries RMS before
and after and an ``improved`` flag; :func:`apply_calibration` refuses to write
a model back when the error grew.

**Fitting is not validation.** A calibrated model predicts its own training
points well by construction. ``held_out_rms`` is reported when there are enough
points to keep one back, and that is the number worth reading.

**Old predictions are not rescored.** Adopting a calibration bumps the model
version and the basis string, so predictions made under the old model keep
their original basis and their original verdict. Retroactively improving a past
score is how a model that never worked comes to look like it always did.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

_MODEL_KEY = "calibrated_models"

#: Points must exceed free parameters by at least this much before a fit is
#: attempted. One spare point is the minimum that makes a residual meaningful.
MIN_SURPLUS_POINTS = 1


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class CalibrationPoint(BaseModel):
    """One measured subject the fit is trying to reproduce."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    quantity: str
    observed: float
    unit: str
    predicted_before: float
    predicted_after: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class CalibrationReport(BaseModel):
    """What the fit did, and whether it should be believed."""

    model_config = ConfigDict(extra="forbid")

    basis: str
    ok: bool = False
    problems: list[str] = Field(default_factory=list)
    parameters_before: dict[str, float] = Field(default_factory=dict)
    parameters_after: dict[str, float] = Field(default_factory=dict)
    points: list[CalibrationPoint] = Field(default_factory=list)
    rms_before: float = 0.0
    rms_after: float = 0.0
    #: RMS on a point kept out of the fit. ``None`` when there were too few
    #: points to hold one back, which is itself worth seeing.
    held_out_rms: float | None = None
    held_out_subject: str = ""
    version: int = 1
    physical_validation: bool = False
    fidelity: str = "least_squares_fit_to_recorded_measurements"

    @property
    def improved(self) -> bool:
        return self.ok and self.rms_after < self.rms_before

    @property
    def calibrated_basis(self) -> str:
        """The basis string predictions should use from now on."""

        return f"{self.basis}@v{self.version}"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["points"] = [item.as_dict() for item in self.points]
        payload["improved"] = self.improved
        payload["calibrated_basis"] = self.calibrated_basis
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _models(assembly: Assembly) -> dict[str, Any]:
    bag = assembly.parameter_records.get(_MODEL_KEY)
    if not isinstance(bag, dict):
        bag = {}
        assembly.parameter_records[_MODEL_KEY] = bag
    return bag


def get_calibration(assembly: Assembly, basis: str) -> dict[str, Any] | None:
    """The adopted calibration for a basis, if one has been accepted."""

    entry = _models(assembly).get(basis)
    return dict(entry) if isinstance(entry, dict) else None


@gated("physical_agent.hardware.calibration.calibrate")
def calibrate(
    assembly: Assembly,
    *,
    basis: str,
    parameters: Mapping[str, float],
    predict: Callable[[dict[str, float], str], float],
    bounds: Mapping[str, tuple[float, float]] | None = None,
    hold_out: bool = True,
) -> CalibrationReport:
    """Fit ``parameters`` so ``predict`` reproduces the measured subjects.

    ``predict(params, subject)`` returns the model's value for one subject
    under a trial parameter set. The fit runs over every subject that has both
    a prediction on this ``basis`` and a measurement.
    """

    from scipy.optimize import least_squares

    from .ledger import reconcile

    names = sorted(parameters)
    report = CalibrationReport(
        basis=basis, parameters_before={k: float(parameters[k]) for k in names}
    )
    if not names:
        report.problems.append("no free parameters to fit")
        return report

    matched = [
        item for item in reconcile(assembly).reconciliations if item.basis == basis
    ]
    if not matched:
        report.problems.append(
            f"no measured subject predicted on basis {basis!r}; record a "
            "prediction and then measure it before fitting"
        )
        return report
    if len(matched) < len(names) + MIN_SURPLUS_POINTS:
        report.problems.append(
            f"{len(matched)} measured point(s) against {len(names)} free "
            "parameter(s). A fit needs at least one more point than parameter, "
            "otherwise the residual goes to zero by construction and the "
            "result is an interpolation wearing a calibration's clothes"
        )
        return report

    fitting = list(matched)
    held = None
    if hold_out and len(matched) > len(names) + MIN_SURPLUS_POINTS:
        # Keep back the median point rather than an extreme one: holding out
        # the largest value tests extrapolation, which is a different question.
        fitting = sorted(matched, key=lambda item: item.observed)
        held = fitting.pop(len(fitting) // 2)

    subjects = [item.subject for item in fitting]
    observed = np.array([item.observed for item in fitting], dtype=float)
    start = np.array([float(parameters[name]) for name in names], dtype=float)

    def residual(values: np.ndarray) -> np.ndarray:
        trial = {name: float(value) for name, value in zip(names, values, strict=True)}
        return np.array(
            [predict(trial, subject) for subject in subjects], dtype=float
        ) - observed

    before = residual(start)
    report.rms_before = float(np.sqrt(np.mean(before**2)))

    if bounds:
        low = [bounds.get(name, (-np.inf, np.inf))[0] for name in names]
        high = [bounds.get(name, (-np.inf, np.inf))[1] for name in names]
        limits: tuple[Any, Any] = (low, high)
    else:
        limits = (-np.inf, np.inf)

    try:
        solution = least_squares(residual, start, bounds=limits)
    except Exception as exc:
        report.problems.append(f"the fit did not converge: {type(exc).__name__}: {exc}")
        return report

    fitted = {
        name: float(value) for name, value in zip(names, solution.x, strict=True)
    }
    after = residual(solution.x)
    report.parameters_after = fitted
    report.rms_after = float(np.sqrt(np.mean(after**2)))

    report.points = [
        CalibrationPoint(
            subject=item.subject,
            quantity=item.quantity,
            observed=item.observed,
            unit=item.unit,
            predicted_before=item.expected,
            predicted_after=float(predict(fitted, item.subject)),
        )
        for item in fitting
    ]

    if held is not None:
        report.held_out_subject = held.subject
        error = float(predict(fitted, held.subject)) - held.observed
        report.held_out_rms = abs(error)
        report.points.append(
            CalibrationPoint(
                subject=held.subject,
                quantity=held.quantity,
                observed=held.observed,
                unit=held.unit,
                predicted_before=held.expected,
                predicted_after=float(predict(fitted, held.subject)),
            )
        )

    existing = get_calibration(assembly, basis)
    report.version = int(existing.get("version", 1)) + 1 if existing else 1
    report.ok = True
    return report


@gated("calibration.apply_calibration")
def apply_calibration(assembly: Assembly, report: CalibrationReport) -> dict[str, Any]:
    """Adopt a fit, if it earned adoption.

    Refuses a fit that did not reduce error. A calibration that makes the model
    worse is information — it usually means the model has the wrong *form*, not
    the wrong constants — but it is not something to write back.
    """

    if not report.ok:
        raise ValueError(
            f"cannot adopt a failed calibration: {'; '.join(report.problems)}"
        )
    if not report.improved:
        raise ValueError(
            f"the fit did not reduce error (RMS {report.rms_before:.6g} -> "
            f"{report.rms_after:.6g}). A model that cannot be improved by "
            "fitting its constants usually has the wrong form; changing the "
            "numbers anyway would hide that"
        )
    entry = {
        "basis": report.basis,
        "version": report.version,
        "calibrated_basis": report.calibrated_basis,
        "parameters": report.parameters_after,
        "rms_before": report.rms_before,
        "rms_after": report.rms_after,
        "held_out_rms": report.held_out_rms,
        "point_count": len(report.points),
        "fidelity": report.fidelity,
        "physical_validation": False,
    }
    _models(assembly)[report.basis] = entry
    return dict(entry)


@gated("physical_agent.hardware.calibration.stale_predictions")
def stale_predictions(assembly: Assembly, basis: str) -> list[str]:
    """Predictions still resting on a superseded version of a model.

    Adopting a calibration does not rewrite history: predictions keep the basis
    they were made under. What it does mean is that those predictions were made
    with constants nobody believes any more, and this says which.
    """

    from .ledger import list_predictions

    entry = get_calibration(assembly, basis)
    if entry is None:
        return []
    current = str(entry.get("calibrated_basis") or basis)
    return sorted(
        item.key
        for item in list_predictions(assembly)
        if item.basis in {basis, *(f"{basis}@v{n}" for n in range(1, int(entry["version"])))}
        and item.basis != current
    )


@gated("physical_agent.hardware.calibration.rederive")
def rederive(
    assembly: Assembly,
    *,
    basis: str,
    predict: Callable[[dict[str, float], str], float],
) -> dict[str, Any]:
    """Re-issue predictions for a basis under its adopted calibration.

    Adopting a fit corrected the model; it did not correct anything the model
    had already said. ``stale_predictions`` names those, and until now nothing
    acted on the list — so a design carried numbers derived from constants
    nobody believed any more, and the ledger went on scoring them against the
    old basis.

    This re-predicts each stale subject with the fitted parameters and records
    it under the *calibrated* basis. Old predictions are left exactly where
    they are: their verdicts were honestly earned under the model of the day,
    and rewriting them would erase the evidence that the model needed fixing.
    """

    from .ledger import list_predictions, record_prediction

    entry = get_calibration(assembly, basis)
    if entry is None:
        return {
            "ok": False,
            "basis": basis,
            "detail": (
                f"no adopted calibration for {basis!r}; run calibrate and "
                "apply_calibration first"
            ),
        }

    parameters = {k: float(v) for k, v in (entry.get("parameters") or {}).items()}
    calibrated = str(entry.get("calibrated_basis") or basis)
    stale = stale_predictions(assembly, basis)
    existing = {item.key for item in list_predictions(assembly)}

    reissued: list[dict[str, Any]] = []
    skipped: list[str] = []
    for key in stale:
        subject, _, quantity = key.partition("::")
        old = next(
            (item for item in list_predictions(assembly) if item.key == key), None
        )
        if old is None:
            continue
        try:
            value = float(predict(parameters, subject))
        except Exception as exc:
            skipped.append(f"{key}: {type(exc).__name__}: {exc}")
            continue

        # A prediction cannot be recorded against a subject that has already
        # been measured — that rule is what makes the ledger mean anything, and
        # re-derivation does not get an exemption. Report those instead.
        if key in existing and any(
            item.subject == subject and item.quantity == quantity
            for item in _measured(assembly)
        ):
            reissued.append(
                {
                    "key": key,
                    "was": old.expected,
                    "now": value,
                    "recorded": False,
                    "detail": (
                        "already measured, so the corrected value is reported "
                        "rather than recorded as a new prediction"
                    ),
                }
            )
            continue
        try:
            record_prediction(
                assembly,
                subject=subject,
                quantity=quantity,
                expected=value,
                unit=old.unit,
                basis=calibrated,
                tolerance=old.tolerance,
                note=f"re-derived from {basis} after calibration",
            )
            reissued.append(
                {"key": key, "was": old.expected, "now": value, "recorded": True}
            )
        except ValueError as exc:
            reissued.append(
                {"key": key, "was": old.expected, "now": value,
                 "recorded": False, "detail": str(exc)}
            )

    return {
        "ok": True,
        "basis": basis,
        "calibrated_basis": calibrated,
        "parameters": parameters,
        "reissued": reissued,
        "skipped": skipped,
        "detail": (
            f"{sum(1 for item in reissued if item['recorded'])} prediction(s) "
            f"re-issued under {calibrated}; "
            f"{sum(1 for item in reissued if not item['recorded'])} reported only"
        ),
        "not_included": [
            "old predictions keep their original basis and verdict; a model "
            "that needed fixing should stay visible as one that did",
        ],
    }


def _measured(assembly: Assembly) -> list[Any]:
    from .ledger import list_measurements

    return list_measurements(assembly)


@gated("physical_agent.hardware.calibration.calibration_summary")
def calibration_summary(assembly: Assembly) -> dict[str, Any]:
    models = _models(assembly)
    payload: dict[str, Any] = {
        "assembly_id": getattr(assembly, "id", ""),
        "models": {name: dict(entry) for name, entry in models.items()},
        "stale_predictions": {
            name: stale_predictions(assembly, name) for name in models
        },
        "physical_validation": False,
        "not_included": [
            "no model-form search: only the constants you name are fitted",
            "a calibrated model is still estimated evidence",
            "fit quality on training points is not validation; read held_out_rms",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


@gated("calibration.fit_quality")
def fit_quality(report: CalibrationReport) -> str:
    """A sentence a reader can act on, rather than two RMS numbers."""

    if not report.ok:
        return "; ".join(report.problems)
    if not report.improved:
        return (
            f"fitting made it worse ({report.rms_before:.4g} -> "
            f"{report.rms_after:.4g}): the model probably has the wrong form"
        )

    held = (
        f"; held-out error {report.held_out_rms:.4g} on {report.held_out_subject}"
        if report.held_out_rms is not None
        else "; no point held back, so this is training error only"
    )

    # A residual at machine precision means the parameters solved the points
    # exactly, which happens when there are barely more points than free
    # parameters. Reporting that as "180000000000x better" reads as a
    # spectacular result when it is the opposite: an exact fit through too few
    # points says nothing about whether the model is right.
    if report.rms_after <= max(1e-9 * max(report.rms_before, 1.0), 1e-12):
        points = len(report.points)
        free = len(report.parameters_after)
        surplus = points - free
        verdict = (
            "that is algebra rather than evidence — with this few points the "
            "residual goes to zero whatever the model is"
            if surplus <= 1
            else f"with {surplus} spare point(s) that is real support for the "
            "model's form, though it also means the data carried no noise"
        )
        return (
            f"fit is exact to machine precision on {points} point(s) with "
            f"{free} free parameter(s): {verdict}{held}"
        )

    factor = report.rms_before / report.rms_after
    return (
        f"RMS {report.rms_before:.4g} -> {report.rms_after:.4g} "
        f"({factor:.1f}x better){held}"
    )


__all__ = [
    "MIN_SURPLUS_POINTS",
    "CalibrationPoint",
    "CalibrationReport",
    "apply_calibration",
    "calibrate",
    "calibration_summary",
    "rederive",
    "fit_quality",
    "get_calibration",
    "stale_predictions",
]
