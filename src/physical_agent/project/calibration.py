"""Fitting models to measurements, and knowing when the fit means nothing.

Franklin can ingest a measurement and compare it to a prediction. That closes
half the loop: it tells you the model is wrong. This closes the other half — it
adjusts the model's parameters until it agrees with the data, and reports how
much that agreement is worth.

The reporting is the hard part and it is where most calibration goes wrong. A
least-squares fit always succeeds. It returns parameters for any data, including
data that contains no information about those parameters, and the returned
numbers look exactly like good ones. Three checks stand between a fit and a
claim:

*Identifiability.* If two parameters affect the prediction the same way, the
data cannot separate them, and the fit will report a confident split that is an
artefact of the starting point. Measured by the conditioning of the sensitivity
matrix, and refused when it is degenerate.

*Coverage.* A contact model fitted to three points at one velocity says nothing
about any other velocity. The fitted range is recorded and becomes the
applicability of every claim built on it.

*Residual structure.* A fit whose residuals are randomly scattered is a model
with noise; one whose residuals have a trend is a model with the wrong shape,
and no amount of parameter adjustment fixes it. The second case is reported as
a structural mismatch rather than a successful calibration.

Only a fit passing all three raises evidence to ``calibrated``. That is one rung
above ``simulated`` and two below ``tested`` — a calibrated model is a model
that has been shown to agree with reality over a stated range, which is worth
more than a model nobody checked and less than a measurement of the article.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

#: Below this the sensitivity matrix is treated as degenerate: the data cannot
#: separate the parameters, whatever the optimiser returns.
MIN_CONDITION = 1e-6

#: A residual correlation above this against any input means the model has the
#: wrong shape, not the wrong parameters.
MAX_RESIDUAL_CORRELATION = 0.6


@dataclass
class Parameter:
    """One thing being fitted, and the range it is physically allowed."""

    name: str
    initial: float
    lower: float
    upper: float
    unit: str = ""
    note: str = ""

    def clamp(self, value: float) -> float:
        return min(max(value, self.lower), self.upper)

    @property
    def at_bound(self) -> Callable[[float], bool]:
        span = self.upper - self.lower
        return lambda v: (abs(v - self.lower) < 1e-6 * span
                          or abs(v - self.upper) < 1e-6 * span)


@dataclass
class Observation:
    """One measurement: the conditions it was taken under and what came out."""

    inputs: dict[str, float]
    measured: float
    unit: str = ""
    replicate: int = 1
    note: str = ""


@dataclass
class Model:
    """A predictor with fittable parameters."""

    name: str
    predict: Callable[[dict[str, float], dict[str, float]], float]
    parameters: list[Parameter]
    quantity: str = ""
    note: str = ""


# --------------------------------------------------------------------- #
# the models worth calibrating first
# --------------------------------------------------------------------- #


def _contact_predict(inputs: dict[str, float],
                     theta: dict[str, float]) -> float:
    """Tangential force from normal load and slip speed.

    Stribeck plus viscous: static breakaway falling to a kinetic value with
    speed, plus a linear term. It is the smallest model that reproduces the
    thing that actually matters in simulation — that a joint is harder to start
    than to keep moving.
    """

    normal = inputs["normal_force_n"]
    speed = abs(inputs.get("slip_speed_m_s", 0.0))
    static = theta["mu_static"]
    kinetic = theta["mu_kinetic"]
    stribeck = max(theta["stribeck_speed_m_s"], 1e-6)
    viscous = theta["viscous_ns_m"]

    mu = kinetic + (static - kinetic) * math.exp(-(speed / stribeck) ** 2)
    return mu * normal + viscous * speed


CONTACT_MODEL = Model(
    name="stribeck_contact",
    predict=_contact_predict,
    quantity="tangential_force_n",
    parameters=[
        Parameter("mu_static", 0.35, 0.05, 1.20,
                  note="breakaway coefficient"),
        Parameter("mu_kinetic", 0.25, 0.02, 1.00,
                  note="sliding coefficient; must come out below mu_static or "
                       "the model has been fitted backwards"),
        Parameter("stribeck_speed_m_s", 0.01, 1e-4, 0.5,
                  note="speed at which static decays to kinetic"),
        Parameter("viscous_ns_m", 5.0, 0.0, 500.0,
                  note="linear damping"),
    ],
    note=("identifying mu_static needs data near zero slip speed; without it "
          "the exponential is unconstrained and the fit will invent one"))


def _actuator_predict(inputs: dict[str, float],
                      theta: dict[str, float]) -> float:
    """Shaft torque from current, speed and winding temperature.

    Three loss mechanisms with different signatures: a temperature-dependent
    torque constant, a speed-proportional viscous loss, and a constant Coulomb
    term. They are separable only if the data spans speed and temperature.
    """

    current = inputs["current_a"]
    speed = inputs.get("speed_rad_s", 0.0)
    temperature = inputs.get("winding_c", 25.0)

    kt = theta["kt_nm_a"] * (1.0 + theta["kt_alpha_per_c"]
                             * (temperature - 25.0))
    return (kt * current
            - theta["viscous_nms_rad"] * speed
            - theta["coulomb_nm"] * math.tanh(speed / 0.05))


ACTUATOR_MODEL = Model(
    name="actuator_torque",
    predict=_actuator_predict,
    quantity="shaft_torque_nm",
    parameters=[
        Parameter("kt_nm_a", 0.35, 0.01, 5.0, unit="N*m/A",
                  note="torque constant at 25 °C"),
        Parameter("kt_alpha_per_c", -0.0011, -0.005, 0.0, unit="1/K",
                  note="magnet temperature coefficient; positive would mean a "
                       "motor that gets stronger when hot"),
        Parameter("viscous_nms_rad", 0.002, 0.0, 0.5,
                  note="speed-proportional loss"),
        Parameter("coulomb_nm", 0.02, 0.0, 2.0,
                  note="speed-independent loss"),
    ],
    note=("kt_alpha is only identifiable from data spanning temperature; a "
          "bench run at one temperature cannot see it and the fit will return "
          "whatever it started with"))


MODELS = {m.name: m for m in (CONTACT_MODEL, ACTUATOR_MODEL)}


# --------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------- #


def _residuals(model: Model, theta: dict[str, float],
               data: Sequence[Observation]) -> list[float]:
    return [model.predict(o.inputs, theta) - o.measured for o in data]


def _sum_squares(values: Sequence[float]) -> float:
    return sum(v * v for v in values)


def _jacobian(model: Model, theta: dict[str, float],
              data: Sequence[Observation],
              names: Sequence[str]) -> list[list[float]]:
    """Sensitivity of each residual to each parameter."""

    rows: list[list[float]] = []
    base = _residuals(model, theta, data)
    for index in range(len(data)):
        rows.append([0.0] * len(names))
    for column, name in enumerate(names):
        step = max(abs(theta[name]) * 1e-5, 1e-9)
        shifted = dict(theta)
        shifted[name] = theta[name] + step
        moved = _residuals(model, shifted, data)
        for index in range(len(data)):
            rows[index][column] = (moved[index] - base[index]) / step
    return rows


def _condition(jacobian: list[list[float]], names: Sequence[str]) -> float:
    """A scale-free measure of how separable the parameters are.

    Uses the Gram matrix's determinant against the product of its diagonal:
    one when the parameter effects are orthogonal, zero when two of them are
    indistinguishable in this data.
    """

    size = len(names)
    if not jacobian or size == 0:
        return 0.0
    gram = [[sum(row[i] * row[j] for row in jacobian) for j in range(size)]
            for i in range(size)]
    diagonal = 1.0
    for i in range(size):
        diagonal *= gram[i][i]
    if diagonal <= 0:
        return 0.0

    work = [row[:] for row in gram]
    determinant = 1.0
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot][column]) < 1e-300:
            return 0.0
        if pivot != column:
            work[column], work[pivot] = work[pivot], work[column]
            determinant = -determinant
        determinant *= work[column][column]
        for row in range(column + 1, size):
            factor = work[row][column] / work[column][column]
            for k in range(column, size):
                work[row][k] -= factor * work[column][k]
    return abs(determinant) / diagonal


def _correlation(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n < 3:
        return 0.0
    mean_a, mean_b = sum(a) / n, sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    if var_a <= 0 or var_b <= 0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def fit(model: Model, data: Sequence[Observation], *,
        iterations: int = 300) -> dict[str, Any]:
    """Fit the model and report whether the fit is worth anything.

    Levenberg–Marquardt, which is the standard choice and not the interesting
    part. The checks after it are.
    """

    if len(data) < len(model.parameters) + 1:
        return {
            "ok": False, "model": model.name,
            "reason": (f"{len(data)} observation(s) for "
                       f"{len(model.parameters)} parameter(s). A fit needs "
                       "more data than unknowns or it interpolates rather "
                       "than identifies."),
        }

    names = [p.name for p in model.parameters]
    bounds = {p.name: p for p in model.parameters}
    theta = {p.name: p.initial for p in model.parameters}

    damping = 1e-3
    cost = _sum_squares(_residuals(model, theta, data))
    for _ in range(iterations):
        jacobian = _jacobian(model, theta, data, names)
        residual = _residuals(model, theta, data)

        size = len(names)
        gram = [[sum(row[i] * row[j] for row in jacobian) for j in range(size)]
                for i in range(size)]
        gradient = [-sum(row[i] * r for row, r in zip(jacobian, residual))
                    for i in range(size)]
        for i in range(size):
            gram[i][i] *= (1.0 + damping)

        try:
            step = _solve(gram, gradient)
        except ZeroDivisionError:
            break

        candidate = {name: bounds[name].clamp(theta[name] + step[i])
                     for i, name in enumerate(names)}
        candidate_cost = _sum_squares(_residuals(model, candidate, data))
        if candidate_cost < cost:
            improvement = (cost - candidate_cost) / max(cost, 1e-30)
            theta, cost = candidate, candidate_cost
            damping = max(damping * 0.5, 1e-9)
            if improvement < 1e-10:
                break
        else:
            damping *= 4.0
            if damping > 1e9:
                break

    return _assess(model, theta, data, cost, names, bounds)


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(rhs)
    work = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot][column]) < 1e-300:
            raise ZeroDivisionError
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column] / work[column][column]
            for k in range(column, size + 1):
                work[row][k] -= factor * work[column][k]
    return [work[i][size] / work[i][i] for i in range(size)]


def _assess(model: Model, theta: dict[str, float], data: Sequence[Observation],
            cost: float, names: Sequence[str],
            bounds: dict[str, Parameter]) -> dict[str, Any]:
    """Decide whether this fit may be believed, and say why not when it may not."""

    residual = _residuals(model, theta, data)
    measured = [o.measured for o in data]
    mean = sum(measured) / len(measured)
    total = sum((m - mean) ** 2 for m in measured)
    r_squared = 1.0 - cost / total if total > 0 else 0.0
    rms = math.sqrt(cost / len(data))

    jacobian = _jacobian(model, theta, data, names)
    condition = _condition(jacobian, names)

    problems: list[str] = []
    warnings: list[str] = []

    if condition < MIN_CONDITION:
        problems.append(
            f"the parameters are not separable in this data (conditioning "
            f"{condition:.2e}). Two or more of them affect the prediction the "
            "same way here, so the split between them is an artefact of where "
            "the optimiser started, not a property of the machine. Vary the "
            "conditions the data was taken under.")

    for name in names:
        parameter = bounds[name]
        if parameter.at_bound(theta[name]):
            problems.append(
                f"{name} settled on its {'lower' if theta[name] <= parameter.lower + 1e-9 else 'upper'} "
                f"bound ({theta[name]:.4g}). A parameter pinned to a limit "
                "means the model cannot reach the data from inside its "
                "physically allowed range — the shape is wrong, not the value.")

    # Residual structure against every input the data varies.
    inputs = sorted({key for o in data for key in o.inputs})
    for key in inputs:
        column = [o.inputs.get(key, 0.0) for o in data]
        if len(set(column)) < 3:
            continue
        correlation = _correlation(column, residual)
        if abs(correlation) > MAX_RESIDUAL_CORRELATION:
            problems.append(
                f"the residuals correlate with {key} at {correlation:+.2f}. "
                "The error is structured, not scattered, which means the model "
                "has the wrong shape over this range. Fitting it harder will "
                "not help.")

    coverage = {
        key: {"min": min(o.inputs.get(key, 0.0) for o in data),
              "max": max(o.inputs.get(key, 0.0) for o in data),
              "distinct": len({o.inputs.get(key, 0.0) for o in data})}
        for key in inputs
    }
    for key, span in coverage.items():
        if span["distinct"] < 3:
            warnings.append(
                f"{key} takes only {span['distinct']} distinct value(s); "
                "anything the model says about its effect is extrapolation")

    replicates = min((o.replicate for o in data), default=1)
    if replicates < 2:
        warnings.append(
            "no replicates: the scatter in this data cannot be separated from "
            "the model's error, so the residual is an upper bound on both")

    ok = not problems and r_squared > 0.8
    if not problems and r_squared <= 0.8:
        problems.append(
            f"R² is {r_squared:.3f}. The model explains less of the variation "
            "than it leaves unexplained; calibrating it does not make it "
            "usable.")

    return {
        "schema": "franklin.calibration.v1",
        "ok": ok,
        "model": model.name,
        "quantity": model.quantity,
        "parameters": {k: round(v, 8) for k, v in theta.items()},
        "initial": {p.name: p.initial for p in model.parameters},
        "r_squared": r_squared,
        "rms_residual": rms,
        "observations": len(data),
        "conditioning": condition,
        "coverage": coverage,
        "problems": problems,
        "warnings": warnings,
        "confidence": "calibrated" if ok else "assumed",
        "applicability": _applicability(coverage),
        "verdict": (
            f"fitted {len(theta)} parameter(s), R² {r_squared:.4f}, RMS "
            f"{rms:.4g}"
            if ok else
            "the fit is not usable: " + " ".join(problems)),
    }


def _applicability(coverage: dict[str, dict[str, float]]) -> str:
    if not coverage:
        return "no input conditions recorded"
    spans = ", ".join(
        f"{key} {span['min']:.4g}–{span['max']:.4g}"
        for key, span in sorted(coverage.items()))
    return (f"fitted over {spans}. Outside that range the model is "
            "extrapolating and its parameters were never tested there.")


# --------------------------------------------------------------------- #
# from a project's test results
# --------------------------------------------------------------------- #


#: Which twin option each fitted parameter supplies. This is the write-back:
#: without it a calibration produces a report and changes no prediction.
WRITES_BACK: dict[str, dict[str, str]] = {
    "actuator_torque": {
        "kt_nm_a": "torque_constant_nm_a",
        "kt_alpha_per_c": "kt_temperature_coefficient",
    },
    "stribeck_contact": {
        "mu_kinetic": "joint_friction_coefficient",
        "viscous_ns_m": "joint_viscous_ns_m",
    },
}


def apply_to_options(result: dict[str, Any],
                     options: dict[str, Any]) -> dict[str, Any]:
    """Fold a calibration into the options the coupled twin reads.

    Refuses to write back a fit that did not pass its own checks. A parameter
    from an unidentifiable fit is worse than the default it would replace: the
    default is a stated assumption, and the fitted value looks like evidence.
    """

    updated = dict(options)
    if not result.get("ok"):
        return {**updated, "_calibration": {
            "applied": False,
            "why": ("the fit did not pass its checks, so its parameters are "
                    "not written back: " + result.get("verdict", "")[:160])}}

    mapping = WRITES_BACK.get(result["model"], {})
    applied = {}
    for parameter, option in mapping.items():
        value = result["parameters"].get(parameter)
        if value is None:
            continue
        applied[option] = {"from": updated.get(option), "to": value}
        updated[option] = value

    updated["_calibration"] = {
        "applied": bool(applied), "model": result["model"],
        "parameters": applied,
        "confidence": result["confidence"],
        "applicability": result["applicability"],
        "why": ("these values came from measurement rather than from a "
                "datasheet, so predictions built on them are `calibrated` "
                "within the fitted range and `assumed` outside it"),
    }
    return updated


def _conditions(test: Any) -> dict[str, float]:
    """The numeric conditions a measurement was taken under.

    ``TestResult.conditions`` is free text because a rig note is free text. A
    fit needs numbers, so both forms are accepted: JSON, or ``k=v`` pairs. Text
    that parses as neither yields nothing rather than a guess — a calibration
    against invented conditions is worse than one that refuses.
    """

    raw = (getattr(test, "conditions", "") or "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return {k: float(v) for k, v in parsed.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
    found: dict[str, float] = {}
    for chunk in raw.replace(";", ",").split(","):
        if "=" not in chunk:
            continue
        key, _, value = chunk.partition("=")
        try:
            found[key.strip()] = float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return found


def calibrate_from_tests(project: Any, model_name: str, *,
                         input_fields: dict[str, str] | None = None
                         ) -> dict[str, Any]:
    """Fit a model to the measurements already recorded on a project.

    The fitted parameters are recorded as an analysis at ``calibrated``
    confidence when the fit passes its checks, and at ``assumed`` when it does
    not — because a failed calibration is still information about the model,
    and discarding it loses the fact that somebody looked.
    """

    from .verification import record_analysis

    model = MODELS.get(model_name)
    if model is None:
        return {"ok": False,
                "reason": f"no model {model_name!r}; known: {sorted(MODELS)}"}

    observations = []
    for test in project.tests:
        if test.quantity != model.quantity:
            continue
        recorded = _conditions(test)
        conditions = {}
        for key, source in (input_fields or {}).items():
            value = getattr(test, source, recorded.get(source))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                conditions[key] = float(value)
        if not input_fields:
            conditions = dict(recorded)
        observations.append(Observation(
            inputs=conditions or {"index": float(len(observations))},
            measured=test.measured, unit=test.unit,
            replicate=test.replicate))

    if not observations:
        return {"ok": False, "model": model_name,
                "reason": (f"no test results for {model.quantity!r}; "
                           "calibration needs measurements of the quantity the "
                           "model predicts")}

    result = fit(model, observations)
    analysis = record_analysis(
        project, name=f"calibration: {model_name}", domain="mechanical",
        method="calibration", addresses=[], inputs=[],
        results=result.get("parameters", {}),
        assumptions=[f"fitted to {len(observations)} observation(s)",
                     *result.get("warnings", [])],
        applicability=result.get("applicability", ""),
        confidence=result.get("confidence", "assumed"),
        status="ran" if result["ok"] else "failed_to_run",
        reason="" if result["ok"] else result["verdict"])
    return {**result, "analysis": analysis.id}
