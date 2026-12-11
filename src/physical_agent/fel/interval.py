"""Interval arithmetic, and the sensitivity information a bound needs to be useful.

The specification asks for interval arithmetic because ``bounded`` is one of the
three assurance levels allowed to back a safety requirement, and a level that
cannot be computed is decoration. What makes an interval result trustworthy is
not the arithmetic — that part is easy — but the two things around it:

*Dependency.* ``x - x`` is zero for every ``x``, but naive interval subtraction
gives ``[-w, w]``. This module tracks which input each interval came from and
cancels shared terms in the linear part, so a bound is not needlessly wide in
exactly the cases engineers care about (a difference of two tolerances on the
same dimension). Where cancellation cannot be established it does *not* pretend:
the result is the wide interval, and it says so.

*Sensitivity.* A bound that fails is a question — which input do I tighten? Each
result carries the partial contribution of every input, so the answer is in the
result rather than requiring a second sweep.

Distributions are deliberately not accepted here. Converting a normal to
``mean ± 3σ`` and running it through interval arithmetic produces something that
looks like a guarantee and is not one; the model layer refuses it and so does
this one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import FelError, Value


@dataclass(frozen=True)
class Interval:
    """A guaranteed enclosure with first-order dependency tracking.

    ``centre`` and ``linear`` form an affine form: the value is
    ``centre + Σ linear[k]·ε_k + [-residual, residual]`` with each ``ε_k`` in
    ``[-1, 1]``. Shared ``ε`` symbols cancel, which is what makes ``x - x``
    come out exactly zero.
    """

    centre: float
    linear: dict[str, float] = field(default_factory=dict)
    residual: float = 0.0
    dimension: str = "1"

    # -- construction --------------------------------------------------- #

    @classmethod
    def exact(cls, value: float, dimension: str = "1") -> Interval:
        return cls(centre=value, dimension=dimension)

    @classmethod
    def symmetric(cls, centre: float, half_width: float, symbol: str,
                  dimension: str = "1") -> Interval:
        """A named uncertain input. The name is what lets it cancel later."""

        return cls(centre=centre, linear={symbol: half_width},
                   dimension=dimension)

    @classmethod
    def between(cls, low: float, high: float, symbol: str,
                dimension: str = "1") -> Interval:
        if high < low:
            raise FelError(f"interval bounds are inverted: [{low}, {high}]")
        return cls.symmetric((low + high) / 2.0, (high - low) / 2.0, symbol,
                             dimension)

    @classmethod
    def from_value(cls, value: Value, symbol: str) -> Interval:
        """Lift a Core IR value, refusing the kinds that are not enclosures."""

        if value.kind == "distribution":
            raise FelError(
                f"{symbol!r} is a distribution; interval arithmetic would turn "
                "a statement about a population into one about every instance. "
                "Declare an interval if a worst-case bound is what you need."
            )
        low, high = value.bounds_si()
        if low == high:
            return cls.exact(low, value.dimension)
        return cls.between(low, high, symbol, value.dimension)

    # -- the enclosure -------------------------------------------------- #

    @property
    def width(self) -> float:
        return 2.0 * (sum(abs(v) for v in self.linear.values()) + self.residual)

    @property
    def low(self) -> float:
        return self.centre - self.width / 2.0

    @property
    def high(self) -> float:
        return self.centre + self.width / 2.0

    @property
    def bounds(self) -> tuple[float, float]:
        return (self.low, self.high)

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    # -- arithmetic ----------------------------------------------------- #

    def _combine(self, other: Interval, sign: float) -> Interval:
        if self.dimension != other.dimension:
            raise FelError(
                f"cannot add {self.dimension} to {other.dimension}; the "
                "expression has no meaning, not merely the wrong value"
            )
        linear = dict(self.linear)
        for symbol, coefficient in other.linear.items():
            linear[symbol] = linear.get(symbol, 0.0) + sign * coefficient
        linear = {k: v for k, v in linear.items() if v != 0.0}
        return Interval(self.centre + sign * other.centre, linear,
                        self.residual + other.residual, self.dimension)

    def __add__(self, other: Interval | float) -> Interval:
        return self._combine(_lift(other, self.dimension), 1.0)

    def __sub__(self, other: Interval | float) -> Interval:
        return self._combine(_lift(other, self.dimension), -1.0)

    def __neg__(self) -> Interval:
        return Interval(-self.centre, {k: -v for k, v in self.linear.items()},
                        self.residual, self.dimension)

    def __mul__(self, other: Interval | float) -> Interval:
        if isinstance(other, (int, float)):
            factor = float(other)
            return Interval(self.centre * factor,
                            {k: v * factor for k, v in self.linear.items()},
                            self.residual * abs(factor), self.dimension)
        # First-order product, with everything that is not first-order pushed
        # into the residual so the enclosure stays sound rather than merely
        # plausible. Three things land there: each operand's existing residual
        # scaled by the other's centre, and the second-order cross term. Drop
        # the scaled residuals — as an earlier version of this did — and an
        # exact operand silently erases the other's remainder, which is how an
        # enclosure stops enclosing.
        linear = {k: v * other.centre for k, v in self.linear.items()}
        for symbol, coefficient in other.linear.items():
            linear[symbol] = linear.get(symbol, 0.0) + coefficient * self.centre
        self_span = sum(abs(v) for v in self.linear.values())
        other_span = sum(abs(v) for v in other.linear.values())
        residual = (
            abs(self.centre) * other.residual
            + abs(other.centre) * self.residual
            + (self_span + self.residual) * (other_span + other.residual)
        )
        return Interval(self.centre * other.centre, linear, residual,
                        _multiply_dimension(self.dimension, other.dimension))

    __rmul__ = __mul__

    def __truediv__(self, other: Interval | float) -> Interval:
        if isinstance(other, (int, float)):
            return self * (1.0 / float(other))
        if other.contains(0.0):
            raise FelError(
                "the divisor's interval contains zero, so the quotient is "
                "unbounded; tighten the divisor or state the guard explicitly"
            )
        return self * other.reciprocal()

    def reciprocal(self) -> Interval:
        if self.contains(0.0):
            raise FelError("reciprocal of an interval containing zero")
        if self.contains(0.0):
            raise FelError("reciprocal of an interval containing zero")
        # 1/x is monotone away from zero, so the exact image of the enclosure is
        # just the endpoints swapped. Using that instead of a Taylor remainder
        # matters enormously on wide inputs: for [0.2, 0.8] the second-order
        # bound is over five times the value itself and the result straddles
        # zero, which is sound and useless. `_monotone` keeps the linear part
        # for sensitivity and takes the exact range for the width.
        return _monotone(self, lambda x: 1.0 / x,
                         lambda x: -1.0 / (x ** 2),
                         _invert_dimension(self.dimension))

    def power(self, exponent: float) -> Interval:
        if self.low <= 0.0 and exponent != int(exponent):
            raise FelError(
                "a fractional power of an interval that reaches zero or below "
                "is not real-valued over the whole enclosure"
            )
        if exponent == 0.0:
            return Interval.exact(1.0, "1")
        # Monotone on an enclosure that does not straddle zero; for even
        # integer powers over a straddling enclosure the minimum is at zero,
        # which `_monotone` handles by including it as a candidate.
        return _monotone(self, lambda x: x ** exponent,
                         lambda x: exponent * x ** (exponent - 1),
                         _power_dimension(self.dimension, exponent))

    def sqrt(self) -> Interval:
        return self.power(0.5)

    # -- reporting ------------------------------------------------------ #

    def sensitivity(self) -> list[dict[str, Any]]:
        """Which input is responsible for how much of the width.

        This is the part that makes a failed bound actionable: the caller does
        not have to run a sweep to learn that one tolerance owns 80% of the
        spread.
        """

        total = sum(abs(v) for v in self.linear.values()) + self.residual
        if total == 0.0:
            return []
        rows = [
            {"input": symbol, "half_width": abs(coefficient),
             "share": abs(coefficient) / total,
             "direction": "increases" if coefficient > 0 else "decreases"}
            for symbol, coefficient in self.linear.items()
        ]
        if self.residual > 0.0:
            rows.append({
                "input": "(nonlinear remainder)",
                "half_width": self.residual,
                "share": self.residual / total,
                "direction": "either",
            })
        return sorted(rows, key=lambda row: -row["share"])

    def report(self) -> dict[str, Any]:
        return {
            "centre": self.centre,
            "low": self.low,
            "high": self.high,
            "width": self.width,
            "dimension": self.dimension,
            "sensitivity": self.sensitivity(),
            "sound": math.isfinite(self.residual),
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"[{self.low:.6g}, {self.high:.6g}]{self.dimension}"


def _monotone(source: Interval, function: Callable[[float], float],
              derivative: Callable[[float], float],
              dimension: str) -> Interval:
    """Apply a smooth scalar function using its exact image of the enclosure.

    The affine form's job is dependency tracking, and it does that well for
    sums and products. For a curved unary function it is the wrong tool: the
    second-order remainder grows with the square of the input width and quickly
    exceeds the value itself. But such a function's exact image over an interval
    is cheap when it is monotone — evaluate the endpoints — so this takes the
    exact width and keeps the affine coefficients only for their *direction*,
    which is what sensitivity reporting needs.

    The result is both sound and tight: sound because the exact image is the
    true range, tight because no remainder term is invented.
    """

    candidates = [source.low, source.high]
    # A stationary point inside the enclosure (x=0 for even powers) is an
    # extremum and has to be a candidate or the image is understated.
    if source.low < 0.0 < source.high:
        candidates.append(0.0)
    try:
        images = [function(x) for x in candidates]
    except (ZeroDivisionError, ValueError, OverflowError) as exc:
        raise FelError(
            f"the function is not defined across [{source.low:g}, "
            f"{source.high:g}]: {exc}"
        ) from exc
    low, high = min(images), max(images)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise FelError(
            f"the image of [{source.low:g}, {source.high:g}] is unbounded"
        )

    centre = 0.5 * (low + high)
    required = 0.5 * (high - low)
    slope = derivative(source.centre)
    linear = {k: v * slope for k, v in source.linear.items()}
    span = sum(abs(v) for v in linear.values())
    # Whatever width the exact image needs beyond the linear part becomes the
    # residual. If the linear part is already wider, keep it — that is still a
    # valid enclosure, just not the tightest one.
    return Interval(centre, linear, max(0.0, required - span), dimension)


def _lift(value: Interval | float, dimension: str) -> Interval:
    if isinstance(value, Interval):
        return value
    return Interval.exact(float(value), dimension)


# --- dimension bookkeeping -------------------------------------------- #
#
# Intervals carry the dimension symbol the model layer produced. Full symbolic
# combination lives in `units.py`; here the aim is only to notice a mismatch,
# so products and powers are recorded structurally and compared as text.


def _multiply_dimension(left: str, right: str) -> str:
    if left == "1":
        return right
    if right == "1":
        return left
    return f"({left})·({right})"


def _invert_dimension(symbol: str) -> str:
    return "1" if symbol == "1" else f"1/({symbol})"


def _power_dimension(symbol: str, exponent: float) -> str:
    if symbol == "1":
        return "1"
    if exponent == 1.0:
        return symbol
    return f"({symbol})^{exponent:g}"


# --- worst-case evaluation over a design ------------------------------- #


def worst_case(expression: Any, inputs: dict[str, Value]) -> dict[str, Any]:
    """Evaluate a callable over lifted inputs and report the enclosure.

    ``expression`` receives a mapping of name to :class:`Interval` and returns
    one. Refusals from the lifting step — a distribution where a bound was
    needed — surface as the result rather than as an exception, so a caller
    assembling a coverage report gets the reason in the row.
    """

    lifted: dict[str, Interval] = {}
    for name, value in inputs.items():
        try:
            lifted[name] = Interval.from_value(value, name)
        except FelError as exc:
            return {"ok": False, "reason": str(exc), "input": name,
                    "assurance": "unresolved"}
    try:
        result = expression(lifted)
    except FelError as exc:
        return {"ok": False, "reason": str(exc), "assurance": "unresolved"}

    report = result.report()
    report["ok"] = True
    # An enclosure with an infinite remainder is not a bound. Saying so is the
    # difference between `bounded` meaning something and not.
    report["assurance"] = "bounded" if report["sound"] else "unresolved"
    if not report["sound"]:
        report["reason"] = (
            "the nonlinear remainder is unbounded over this enclosure, so the "
            "result encloses nothing useful"
        )
    return report
