"""What happens when you build a thousand of them.

Every number Franklin carries is a nominal. The bore is 10.000 mm, the motor's
torque constant is 0.021 N·m/A, the modulus of the printed part is 1.65 GPa.
Not one of those is what comes out of a factory. The bore is 10.000 to 10.015
if it is H7 and somebody honoured the drawing. The torque constant is whatever
the magnet grade and the winding count happened to be that shift, commonly
±10%. The printed modulus depends on the machine, the spool and the humidity,
and ±20% is optimistic.

A design verified at nominal is a design verified for a build that will never
exist. That is the specific way careful engineering still ships failures: every
check passes, the margins look adequate, and then eight percent of units are
out of specification because three tolerances stacked the wrong way at once and
nobody asked what the distribution looked like.

This propagates declared variation through whatever evaluation is given to it
and reports the thing that actually matters, which is **yield** — what fraction
of real builds meet every requirement — together with which input is
responsible for the failures.

The tie to evidence
-------------------
Franklin already grades every value: ``missing``, ``estimated``, ``declared``,
``manufacturer``, ``measured``. That ladder has until now been a statement about
confidence with no consequence attached. Here it has one, because the width of
a distribution follows from it: a ``measured`` value carries the scatter that
was measured, a ``manufacturer`` value carries the datasheet tolerance, and an
``estimated`` value carries a band wide enough to be embarrassing — which is
the correct representation of a number somebody guessed.

That makes the cost of weak evidence computable. "Measuring this would raise
predicted yield from 71% to 96%" is an argument for going to the bench, and it
is the argument the evidence ladder was always implying without ever making.

What it is not
--------------
Not a substitute for measurement: the distributions in are assumptions, and the
yield out inherits them. Not a reliability model: this is variation at build
time, not wear, corrosion or fatigue over a life. And not a correlation model
unless correlations are declared — two dimensions cut on the same machine in
the same setup are not independent, and treating them as independent
under-predicts the stack.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Relative half-width implied by each rung of the evidence ladder, as a
#: fraction of the nominal, when nothing better is declared. These are
#: deliberately not flattering: the point of the ladder is that a guess is
#: wider than a measurement, and a band narrow enough to be comfortable would
#: defeat the exercise.
EVIDENCE_SPREAD: dict[str, float] = {
    "measured": 0.02,
    "manufacturer": 0.05,
    "declared": 0.10,
    "estimated": 0.25,
    "missing": 0.50,
}

#: Standard deviations across a bilateral tolerance band for a process that is
#: centred and capable. Cpk 1.33 means the band is eight sigma wide, which is
#: what a controlled process delivers and what a tolerance means when a
#: supplier is holding it rather than sorting to it.
CAPABLE_SIGMA_ACROSS_BAND = 8.0

#: Sample size below which a yield figure is theatre. At 200 samples the
#: standard error on a 95% yield is about 1.5 points, which is enough to act
#: on; below it the number moves more than the design does.
MINIMUM_SAMPLES = 200


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Varying(BaseModel):
    """One input that is not the number written on the drawing."""

    model_config = ConfigDict(extra="forbid")

    name: str
    nominal: float
    #: ``normal`` for a controlled process, ``uniform`` for a tolerance nobody
    #: is centring within, ``triangular`` for a hand-fitted assembly.
    #: ``uniform`` is the conservative default for a bought part, because a
    #: supplier sorting to a band puts parts at the edges, not the middle.
    distribution: Literal["normal", "uniform", "triangular"] = "normal"
    #: Symmetric half-width in the value's own unit. Takes precedence over
    #: everything below it.
    tolerance: float | None = None
    #: Asymmetric limits, as an ISO fit gives them: (lower, upper) offsets.
    limits: tuple[float, float] | None = None
    #: Fall back to the evidence ladder when no tolerance is known. This is
    #: the common case and the interesting one.
    evidence: str = "estimated"
    unit: str = ""
    #: Inputs sharing a group are perfectly correlated — two bores line-bored
    #: in one setup, or two parts from the same batch of stock. Independence
    #: is the assumption that makes a stack look tighter than it is.
    group: str = ""

    def band(self) -> tuple[float, float]:
        """Lower and upper offsets from the nominal."""

        if self.limits is not None:
            return float(self.limits[0]), float(self.limits[1])
        if self.tolerance is not None:
            return -abs(self.tolerance), abs(self.tolerance)
        if self.evidence not in EVIDENCE_SPREAD:
            raise ValueError(
                f"{self.name!r} has evidence {self.evidence!r}, which is not a "
                f"rung of the ladder ({sorted(EVIDENCE_SPREAD)}). A value with "
                "no tolerance and no evidence grade has no distribution and "
                "cannot be sampled"
            )
        half = abs(self.nominal) * EVIDENCE_SPREAD[self.evidence]
        return -half, half

    @gated("physical_agent.hardware.variation.Varying.draw")
    def draw(self, unit_sample: np.ndarray) -> np.ndarray:
        """Map uniform [0,1) draws onto this input's distribution.

        Taking the uniform draws as an argument rather than generating them is
        what makes correlation groups possible: two inputs handed the same
        draws move together, which is what parts from one setup actually do.
        """

        low, high = self.band()
        if self.distribution == "uniform":
            return self.nominal + low + unit_sample * (high - low)

        if self.distribution == "triangular":
            mode = 0.5
            left = unit_sample < mode
            values = np.empty_like(unit_sample)
            values[left] = np.sqrt(unit_sample[left] * mode)
            values[~left] = 1.0 - np.sqrt((1.0 - unit_sample[~left]) * (1.0 - mode))
            return self.nominal + low + values * (high - low)

        # Normal, with the band read as the capable process width.
        from scipy.stats import norm

        centre = self.nominal + (low + high) / 2.0
        sigma = (high - low) / CAPABLE_SIGMA_ACROSS_BAND
        clipped = np.clip(unit_sample, 1e-9, 1.0 - 1e-9)
        return centre + sigma * norm.ppf(clipped)


class Limit(BaseModel):
    """A requirement the built unit has to meet."""

    model_config = ConfigDict(extra="forbid")

    name: str
    sense: Literal["at_most", "at_least"]
    limit: float
    unit: str = ""

    def satisfied(self, values: np.ndarray) -> np.ndarray:
        return (
            values <= self.limit if self.sense == "at_most" else values >= self.limit
        )


class VariationReport(BaseModel):
    """Yield, and what is costing it."""

    model_config = ConfigDict(extra="forbid")

    samples: int
    yield_fraction: float
    #: Binomial standard error on the yield, so a reader can tell a real
    #: difference from sampling noise.
    yield_standard_error: float
    nominal_passes: bool
    #: Per limit: failure rate, the distribution of the measured value, and
    #: the process capability index where it is meaningful.
    limits: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: Per input: how much of the failure it explains, and what the yield
    #: would be if that input were pinned at nominal.
    contributions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: The single most valuable measurement to go and take.
    worst_offender: str = ""
    evaluation_failures: int = 0
    warnings: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "the distributions themselves, which are assumptions unless "
            "somebody measured them; the yield is only as good as they are",
            "wear, corrosion, creep and fatigue: this is variation at build "
            "time, not over a life",
            "correlations that were not declared, and unmodelled correlation "
            "always makes a stack look tighter than it is",
            "assembly effects that are not in the evaluation, which is most "
            "of what goes wrong on a real line",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.variation.propagate")
def propagate(
    evaluate: Callable[[dict[str, float]], dict[str, float]],
    inputs: list[Varying],
    limits: list[Limit],
    *,
    samples: int = 512,
    seed: int = 0,
    batch: bool = False,
) -> VariationReport:
    """Build the design ``samples`` times on paper and count how many work.

    ``evaluate`` is called once per sample with perturbed inputs and returns
    the same named measurements the limits refer to. Set ``batch`` when it can
    take arrays instead, which for a cheap analytic model is a hundred times
    faster and for a solver is usually not available.
    """

    if not inputs:
        raise ValueError("nothing varies; there is nothing to propagate")
    if not limits:
        raise ValueError(
            "propagating variation with no limit gives a cloud of numbers and "
            "no verdict. Name what the unit has to meet"
        )

    warnings: list[str] = []
    if samples < MINIMUM_SAMPLES:
        warnings.append(
            f"{samples} samples puts roughly "
            f"{100 * math.sqrt(0.25 / samples):.1f} points of standard error on "
            f"the yield. Below {MINIMUM_SAMPLES} the number moves more than the "
            "design does; treat it as a smoke test rather than a yield"
        )

    rng = np.random.default_rng(seed)

    # Correlated inputs share their uniform draws. Two bores line-bored in one
    # setup move together, and pretending otherwise is the single most common
    # way a tolerance stack comes out optimistic.
    groups: dict[str, np.ndarray] = {}
    draws: dict[str, np.ndarray] = {}
    for item in inputs:
        if item.group:
            if item.group not in groups:
                groups[item.group] = rng.random(samples)
            draws[item.name] = groups[item.group]
        else:
            draws[item.name] = rng.random(samples)

    columns = {item.name: item.draw(draws[item.name]) for item in inputs}

    measured, failures = _evaluate_all(evaluate, columns, inputs, samples, batch)
    if failures:
        warnings.append(
            f"{failures} of {samples} sampled builds could not be evaluated and "
            "are counted as failures. A combination that cannot even be "
            "modelled is not a passing unit"
        )

    valid = np.ones(samples, dtype=bool)
    for name, values in measured.items():
        valid &= np.isfinite(values)

    passing = valid.copy()
    limit_detail: dict[str, dict[str, Any]] = {}
    for limit in limits:
        if limit.name not in measured:
            raise ValueError(
                f"the evaluation never returned {limit.name!r}, so that limit "
                "cannot be checked. Returning it is how the limit gets applied"
            )
        values = measured[limit.name]
        ok = limit.satisfied(values) & valid
        passing &= ok
        finite = values[valid]
        mean = float(np.mean(finite)) if len(finite) else math.nan
        sigma = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
        capability = None
        if sigma > 0:
            distance = (
                limit.limit - mean if limit.sense == "at_most" else mean - limit.limit
            )
            capability = distance / (3.0 * sigma)
        limit_detail[limit.name] = {
            "limit": limit.limit,
            "unit": limit.unit,
            "sense": limit.sense,
            "failure_fraction": float(1.0 - ok.sum() / samples),
            "mean": mean,
            "sigma": sigma,
            "p05": float(np.percentile(finite, 5)) if len(finite) else math.nan,
            "p95": float(np.percentile(finite, 95)) if len(finite) else math.nan,
            "worst": (
                float(np.max(finite))
                if limit.sense == "at_most" and len(finite)
                else float(np.min(finite))
                if len(finite)
                else math.nan
            ),
            "capability_cpk": capability,
            "detail": _capability_note(capability, limit),
        }

    achieved = float(passing.sum() / samples)

    # What each input costs, measured by pinning it at nominal and rerunning.
    # More expensive than a correlation coefficient and far more useful: it
    # answers "what would I gain by controlling this", which is the decision.
    contributions: dict[str, dict[str, Any]] = {}
    for item in inputs:
        pinned = dict(columns)
        pinned[item.name] = np.full(samples, item.nominal)
        pinned_measured, _ = _evaluate_all(
            evaluate, pinned, inputs, samples, batch
        )
        pinned_pass = np.ones(samples, dtype=bool)
        for name, values in pinned_measured.items():
            pinned_pass &= np.isfinite(values)
        for limit in limits:
            if limit.name in pinned_measured:
                pinned_pass &= limit.satisfied(pinned_measured[limit.name])
        recovered = float(pinned_pass.sum() / samples) - achieved
        low, high = item.band()
        contributions[item.name] = {
            "yield_if_controlled": float(pinned_pass.sum() / samples),
            "yield_recovered": recovered,
            "band": [low, high],
            "band_source": (
                "declared limits"
                if item.limits is not None
                else "declared tolerance"
                if item.tolerance is not None
                else f"the evidence ladder at {item.evidence!r}"
            ),
            "evidence": item.evidence,
            "unit": item.unit,
            "group": item.group,
        }

    ranked = sorted(
        contributions.items(), key=lambda pair: pair[1]["yield_recovered"], reverse=True
    )
    offender = ranked[0][0] if ranked and ranked[0][1]["yield_recovered"] > 0.005 else ""

    nominal_measured, _ = _evaluate_all(
        evaluate,
        {item.name: np.array([item.nominal]) for item in inputs},
        inputs,
        1,
        batch,
    )
    nominal_ok = all(
        bool(limit.satisfied(nominal_measured[limit.name])[0])
        for limit in limits
        if limit.name in nominal_measured
    )

    report = VariationReport(
        samples=samples,
        yield_fraction=achieved,
        yield_standard_error=math.sqrt(max(achieved * (1 - achieved), 0.0) / samples),
        nominal_passes=nominal_ok,
        limits=limit_detail,
        contributions=dict(ranked),
        worst_offender=offender,
        evaluation_failures=failures,
        warnings=warnings,
    )

    if nominal_ok and achieved < 0.99:
        report.warnings.append(
            f"the nominal design passes every check and {(1 - achieved):.1%} of "
            "sampled builds do not. This is the gap a nominal-only "
            "verification cannot see, and it is where a design that looked "
            "finished starts failing on the line"
        )
    if offender:
        detail = contributions[offender]
        if detail["band_source"].startswith("the evidence ladder"):
            report.warnings.append(
                f"the yield is dominated by {offender!r}, whose spread is not "
                "a tolerance anybody declared — it comes from the evidence "
                f"grade {detail['evidence']!r}. Measuring it would take the "
                f"yield from {achieved:.1%} to about "
                f"{detail['yield_if_controlled']:.1%}, and that is the "
                "strongest argument available for going to the bench"
            )

    unmodelled = [item.name for item in inputs if not item.group]
    if len(unmodelled) == len(inputs) and len(inputs) > 2:
        report.warnings.append(
            "every input was treated as independent. If any of them share a "
            "machine, a setup or a batch they do not vary independently, and "
            "an independent stack is always the optimistic one"
        )

    return report


def _evaluate_all(
    evaluate: Callable[[dict[str, float]], dict[str, float]],
    columns: dict[str, np.ndarray],
    inputs: list[Varying],
    samples: int,
    batch: bool,
) -> tuple[dict[str, np.ndarray], int]:
    """Run the model over every sample, tolerating individual failures."""

    if batch:
        result = evaluate({name: values for name, values in columns.items()})
        return (
            {
                str(name): np.asarray(values, dtype=float)
                for name, values in result.items()
            },
            0,
        )

    gathered: dict[str, list[float]] = {}
    failures = 0
    for index in range(samples):
        point = {name: float(values[index]) for name, values in columns.items()}
        try:
            output = evaluate(point)
        except Exception:
            failures += 1
            output = {}
        for name in set(gathered) | set(output):
            gathered.setdefault(name, [math.nan] * index)
        for name, series in gathered.items():
            value = output.get(name, math.nan)
            series.append(float(value) if value is not None else math.nan)
    return (
        {name: np.asarray(series, dtype=float) for name, series in gathered.items()},
        failures,
    )


def _capability_note(capability: float | None, limit: Limit) -> str:
    if capability is None:
        return (
            "the measured value did not vary across the sample, so this limit "
            "either does not depend on anything that varies or the evaluation "
            "is not seeing the variation"
        )
    if capability >= 1.67:
        return (
            f"Cpk {capability:.2f}: comfortable. This limit is not what will "
            "cost yield"
        )
    if capability >= 1.33:
        return (
            f"Cpk {capability:.2f}: capable by the usual standard, roughly "
            "sixty parts per million outside"
        )
    if capability >= 1.0:
        return (
            f"Cpk {capability:.2f}: marginal. About one in a thousand outside, "
            "and any drift in the process makes it worse fast"
        )
    return (
        f"Cpk {capability:.2f}: not capable. This limit will be missed often "
        "enough to need sorting, and sorting is a cost that never goes away"
    )


def from_fits(assembly: Any, evidence: str = "declared") -> list[Varying]:
    """Build the varying inputs from the ISO 286 fits a design already declares.

    A design that has been dimensioned has already stated its tolerances. Asking
    for them again is how a variation study gets skipped, so this reads them.
    """

    from .fits import analyse_fits

    inputs: list[Varying] = []
    try:
        analysis = analyse_fits(assembly)
    except Exception:
        return inputs

    for item in getattr(analysis, "fits", []):
        if not getattr(item, "declared", False):
            continue
        nominal = float(getattr(item, "nominal_m", 0.0) or 0.0)
        if nominal <= 0:
            continue
        hole = getattr(item, "hole_tolerance_m", None)
        shaft = getattr(item, "shaft_tolerance_m", None)
        for role, tolerance in (("hole", hole), ("shaft", shaft)):
            if not tolerance:
                continue
            inputs.append(
                Varying(
                    name=f"{getattr(item, 'id', 'fit')}_{role}",
                    nominal=nominal,
                    tolerance=float(tolerance) / 2.0,
                    distribution="normal",
                    evidence=evidence,
                    unit="m",
                )
            )
    return inputs


__all__ = [
    "CAPABLE_SIGMA_ACROSS_BAND",
    "EVIDENCE_SPREAD",
    "MINIMUM_SAMPLES",
    "Limit",
    "VariationReport",
    "Varying",
    "from_fits",
    "propagate",
]
