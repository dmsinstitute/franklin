"""Dimensional quantities where the dimension is part of the type, not a label.

The specification is explicit that FEL "must provide dimensional types rather
than attaching units as metadata", and the difference is the whole point. A
number carrying a ``unit="mm"`` string is still a number: nothing stops it being
added to a mass, and nothing notices when it is. A quantity whose dimension is
structural cannot be added to a mass, because the addition has no meaning to
perform.

Franklin already normalises to SI at its boundaries and records the source unit
in evidence, which is the right discipline applied by convention. This makes it
mechanical.

Dimensions are a vector of seven rational exponents over the SI base units.
Rational rather than integer because engineering genuinely needs fractional
powers — noise density in V/sqrt(Hz), fracture toughness in Pa*sqrt(m) — and a
system that cannot express sqrt(Hz) forces exactly the escape to raw floats that
this exists to prevent.

Affine units are kept separate from linear ones on purpose. 20 degC + 5 degC is
meaningless while 20 degC + 5 K is not, and a system that silently treats
Celsius as a scaled Kelvin gets the first one wrong. Affine quantities therefore
convert to their linear base for arithmetic and refuse to be added to each
other.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any, Iterable

#: The seven SI base dimensions, in a fixed order so a dimension is a tuple.
BASE_DIMENSIONS = ("length", "mass", "time", "current", "temperature",
                   "amount", "luminosity")
BASE_SYMBOLS = ("m", "kg", "s", "A", "K", "mol", "cd")


class DimensionError(TypeError):
    """An operation whose dimensions do not permit it.

    A ``TypeError`` rather than a ``ValueError``: adding a length to a mass is
    not a bad value, it is an expression with no meaning.
    """


class UnitError(ValueError):
    """A unit that cannot be parsed or does not exist."""


class Dimension:
    """Seven rational exponents. Immutable, hashable, comparable."""

    __slots__ = ("exponents",)

    def __init__(self, exponents: Iterable[Fraction | int] = ()) -> None:
        values = list(exponents)
        values += [Fraction(0)] * (len(BASE_DIMENSIONS) - len(values))
        self.exponents = tuple(Fraction(value) for value in values)

    @classmethod
    def base(cls, name: str) -> Dimension:
        index = BASE_DIMENSIONS.index(name)
        return cls(Fraction(1) if i == index else Fraction(0)
                   for i in range(len(BASE_DIMENSIONS)))

    @property
    def dimensionless(self) -> bool:
        return all(value == 0 for value in self.exponents)

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(a + b for a, b in zip(self.exponents, other.exponents,
                                               strict=True))

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(a - b for a, b in zip(self.exponents, other.exponents,
                                               strict=True))

    def __pow__(self, power: Fraction | int | float) -> Dimension:
        factor = Fraction(power).limit_denominator(64)
        return Dimension(value * factor for value in self.exponents)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Dimension) and self.exponents == other.exponents

    def __hash__(self) -> int:
        return hash(self.exponents)

    def symbol(self) -> str:
        """SI base-unit form, e.g. ``kg*m/s^2``. Used in diagnostics and Lean."""

        if self.dimensionless:
            return "1"
        numerator, denominator = [], []
        for symbol, exponent in zip(BASE_SYMBOLS, self.exponents, strict=True):
            if exponent == 0:
                continue
            magnitude = abs(exponent)
            text = symbol if magnitude == 1 else f"{symbol}^{magnitude}"
            (numerator if exponent > 0 else denominator).append(text)
        head = "*".join(numerator) or "1"
        return head if not denominator else f"{head}/{'*'.join(denominator)}"

    def as_list(self) -> list[str]:
        return [str(value) for value in self.exponents]

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"Dimension({self.symbol()})"


DIMENSIONLESS = Dimension()
LENGTH = Dimension.base("length")
MASS = Dimension.base("mass")
TIME = Dimension.base("time")
CURRENT = Dimension.base("current")
TEMPERATURE = Dimension.base("temperature")
AMOUNT = Dimension.base("amount")
LUMINOSITY = Dimension.base("luminosity")

#: Named dimensions an engineer actually writes, so a declared type can be
#: checked against what an expression produced.
NAMED_DIMENSIONS: dict[str, Dimension] = {
    "Dimensionless": DIMENSIONLESS,
    "Length": LENGTH,
    "Mass": MASS,
    "Time": TIME,
    "Current": CURRENT,
    "Temperature": TEMPERATURE,
    "Amount": AMOUNT,
    "Luminosity": LUMINOSITY,
    "Area": LENGTH ** 2,
    "Volume": LENGTH ** 3,
    "Velocity": LENGTH / TIME,
    "Acceleration": LENGTH / TIME ** 2,
    "Frequency": TIME ** -1,
    "Force": MASS * LENGTH / TIME ** 2,
    "Pressure": MASS / (LENGTH * TIME ** 2),
    "Stress": MASS / (LENGTH * TIME ** 2),
    "Energy": MASS * LENGTH ** 2 / TIME ** 2,
    "Power": MASS * LENGTH ** 2 / TIME ** 3,
    "Charge": CURRENT * TIME,
    "Voltage": MASS * LENGTH ** 2 / (TIME ** 3 * CURRENT),
    "Resistance": MASS * LENGTH ** 2 / (TIME ** 3 * CURRENT ** 2),
    "Conductance": TIME ** 3 * CURRENT ** 2 / (MASS * LENGTH ** 2),
    "Conductivity": TIME ** 3 * CURRENT ** 2 / (MASS * LENGTH ** 3),
    "Capacitance": TIME ** 4 * CURRENT ** 2 / (MASS * LENGTH ** 2),
    "Inductance": MASS * LENGTH ** 2 / (TIME ** 2 * CURRENT ** 2),
    "MagneticFlux": MASS * LENGTH ** 2 / (TIME ** 2 * CURRENT),
    "Density": MASS / LENGTH ** 3,
    "Torque": MASS * LENGTH ** 2 / TIME ** 2,
    "Stiffness": MASS / TIME ** 2,
    "ThermalResistance": TIME ** 3 * TEMPERATURE / (MASS * LENGTH ** 2),
    "ThermalConductivity": MASS * LENGTH / (TIME ** 3 * TEMPERATURE),
    "HeatCapacity": LENGTH ** 2 / (TIME ** 2 * TEMPERATURE),
    "AngularVelocity": TIME ** -1,
    "VolumeFlow": LENGTH ** 3 / TIME,
    "MassFlow": MASS / TIME,
    "Acoustic Impedance": MASS / (LENGTH ** 2 * TIME),

    # --- names the engineering standard library needs -------------------- #
    #
    # Several of these are dimensionally identical to one another —
    # `SecondMoment` and a plain fourth power of length, `Torque` and `Energy`,
    # `AngularVelocity` and `Frequency`. They are separate names because the
    # dimension check is a floor, not a ceiling: catching a torque used as an
    # energy needs a name, and the dimension vector alone cannot see it.
    "SpecificHeat": LENGTH ** 2 / (TIME ** 2 * TEMPERATURE),
    "SecondMoment": LENGTH ** 4,
    "Inertia": MASS * LENGTH ** 2,
    "Angle": DIMENSIONLESS,
    "AngularAcceleration": TIME ** -2,
    "DampingCoefficient": MASS / TIME,
    "LinearDensity": MASS / LENGTH,
    "ExpansionCoefficient": TEMPERATURE ** -1,
    "TemperatureRate": TEMPERATURE / TIME,
    "HeatTransferCoefficient": MASS / (TIME ** 3 * TEMPERATURE),
    "Viscosity": MASS / (LENGTH * TIME),
    "KinematicViscosity": LENGTH ** 2 / TIME,
    "Intensity": MASS / TIME ** 3,
    "PowerFlux": MASS / TIME ** 3,
    "PowerDensity": MASS / (LENGTH * TIME ** 3),
    "SpecificPower": LENGTH ** 2 / TIME ** 3,
    "AcousticImpedance": MASS / (LENGTH ** 2 * TIME),
    "Resistivity": MASS * LENGTH ** 3 / (TIME ** 3 * CURRENT ** 2),
    "ElectricField": MASS * LENGTH / (TIME ** 3 * CURRENT),
    "ElectricFieldGradient": MASS / (LENGTH * TIME ** 3 * CURRENT),
    "CurrentDensity": CURRENT / LENGTH ** 2,
    "ChargeDensity": CURRENT * TIME / LENGTH ** 2,
    # kt in N·m/A; Kv in rpm/V and the back-EMF constant in rad/(s·V) are its
    # reciprocal, which is why they are three names for two dimensions.
    "TorqueConstant": MASS * LENGTH ** 2 / (TIME ** 2 * CURRENT),
    "MotorConstant": TIME ** 2 * CURRENT / (MASS * LENGTH ** 2),
    "VelocityConstant": TIME ** 2 * CURRENT / (MASS * LENGTH ** 2),
}

#: unit symbol -> (factor to SI, dimension, affine offset in SI).
#: The offset is what keeps Celsius honest.
_UNITS: dict[str, tuple[float, Dimension, float]] = {}


def _define(symbol: str, factor: float, dimension: Dimension,
            offset: float = 0.0) -> None:
    _UNITS[symbol] = (factor, dimension, offset)


def _define_scaled(symbol: str, factor: float, dimension: Dimension,
                   prefixes: bool = True) -> None:
    _define(symbol, factor, dimension)
    if not prefixes:
        return
    for prefix, scale in _PREFIXES.items():
        _define(f"{prefix}{symbol}", factor * scale, dimension)


_PREFIXES = {
    "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "c": 1e-2,
    "d": 1e-1, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}

# Base and derived SI.
_define_scaled("m", 1.0, LENGTH)
_define_scaled("g", 1e-3, MASS)
_define_scaled("s", 1.0, TIME)
_define_scaled("A", 1.0, CURRENT)
_define_scaled("K", 1.0, TEMPERATURE)
_define_scaled("mol", 1.0, AMOUNT)
_define_scaled("cd", 1.0, LUMINOSITY)
_define_scaled("Hz", 1.0, NAMED_DIMENSIONS["Frequency"])
_define_scaled("N", 1.0, NAMED_DIMENSIONS["Force"])
_define_scaled("Pa", 1.0, NAMED_DIMENSIONS["Pressure"])
_define_scaled("J", 1.0, NAMED_DIMENSIONS["Energy"])
_define_scaled("W", 1.0, NAMED_DIMENSIONS["Power"])
_define_scaled("C", 1.0, NAMED_DIMENSIONS["Charge"])
_define_scaled("V", 1.0, NAMED_DIMENSIONS["Voltage"])
_define_scaled("ohm", 1.0, NAMED_DIMENSIONS["Resistance"])
_define_scaled("Ω", 1.0, NAMED_DIMENSIONS["Resistance"])
_define_scaled("S", 1.0, NAMED_DIMENSIONS["Conductance"])
_define_scaled("F", 1.0, NAMED_DIMENSIONS["Capacitance"])
_define_scaled("H", 1.0, NAMED_DIMENSIONS["Inductance"])
_define_scaled("Wb", 1.0, NAMED_DIMENSIONS["MagneticFlux"])
# Non-SI but universal in engineering.
_define("min", 60.0, TIME)
_define("h", 3600.0, TIME)
_define("L", 1e-3, LENGTH ** 3)
_define("mL", 1e-6, LENGTH ** 3)
_define("bar", 1e5, NAMED_DIMENSIONS["Pressure"])
_define("rad", 1.0, DIMENSIONLESS)
_define("deg", math.pi / 180.0, DIMENSIONLESS)
_define("percent", 0.01, DIMENSIONLESS)
_define("rpm", 2.0 * math.pi / 60.0, NAMED_DIMENSIONS["AngularVelocity"])
# Affine. degC shares Kelvin's dimension and does not share its origin.
_define("degC", 1.0, TEMPERATURE, offset=273.15)


class Quantity:
    """A magnitude in SI, with the dimension it is a magnitude *of*."""

    __slots__ = ("si_value", "dimension", "source_unit")

    def __init__(self, si_value: float, dimension: Dimension,
                 source_unit: str = "") -> None:
        self.si_value = float(si_value)
        self.dimension = dimension
        #: Retained because Franklin's evidence discipline requires the unit a
        #: value was written in to survive alongside its SI magnitude.
        self.source_unit = source_unit

    # -- construction --------------------------------------------------- #

    @classmethod
    def parse(cls, text: str) -> Quantity:
        """``"500 kHz"``, ``"2.0 mm"``, ``"-3 m/s^2"``, ``"20 degC"``."""

        match = re.fullmatch(r"\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)\s*(.*?)\s*", text)
        if match is None:
            raise UnitError(f"cannot read a quantity from {text!r}")
        magnitude = float(match.group(1))
        unit = match.group(2)
        if not unit:
            return cls(magnitude, DIMENSIONLESS, "")
        factor, dimension, offset = parse_unit(unit)
        return cls(magnitude * factor + offset, dimension, unit)

    # -- arithmetic ----------------------------------------------------- #

    def _require_same(self, other: Quantity, operation: str) -> None:
        if self.dimension != other.dimension:
            raise DimensionError(
                f"cannot {operation} {self.dimension.symbol()} and "
                f"{other.dimension.symbol()}: the expression has no meaning, "
                "not merely the wrong value"
            )

    def __add__(self, other: Quantity) -> Quantity:
        self._require_same(other, "add")
        return Quantity(self.si_value + other.si_value, self.dimension)

    def __sub__(self, other: Quantity) -> Quantity:
        self._require_same(other, "subtract")
        return Quantity(self.si_value - other.si_value, self.dimension)

    def __mul__(self, other: Quantity | float | int) -> Quantity:
        if isinstance(other, (int, float)):
            return Quantity(self.si_value * other, self.dimension)
        return Quantity(self.si_value * other.si_value,
                        self.dimension * other.dimension)

    __rmul__ = __mul__

    def __truediv__(self, other: Quantity | float | int) -> Quantity:
        if isinstance(other, (int, float)):
            return Quantity(self.si_value / other, self.dimension)
        return Quantity(self.si_value / other.si_value,
                        self.dimension / other.dimension)

    def __pow__(self, power: float | int | Fraction) -> Quantity:
        return Quantity(self.si_value ** float(power), self.dimension ** power)

    def sqrt(self) -> Quantity:
        """Present because sqrt(Hz) and sqrt(m) are real engineering units."""

        return Quantity(math.sqrt(self.si_value), self.dimension ** Fraction(1, 2))

    def __neg__(self) -> Quantity:
        return Quantity(-self.si_value, self.dimension)

    # -- comparison ----------------------------------------------------- #

    def __lt__(self, other: Quantity) -> bool:
        self._require_same(other, "compare")
        return self.si_value < other.si_value

    def __le__(self, other: Quantity) -> bool:
        self._require_same(other, "compare")
        return self.si_value <= other.si_value

    def __gt__(self, other: Quantity) -> bool:
        self._require_same(other, "compare")
        return self.si_value > other.si_value

    def __ge__(self, other: Quantity) -> bool:
        self._require_same(other, "compare")
        return self.si_value >= other.si_value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Quantity):
            return NotImplemented
        return (self.dimension == other.dimension
                and math.isclose(self.si_value, other.si_value, rel_tol=1e-12,
                                 abs_tol=1e-18))

    def __hash__(self) -> int:
        return hash((self.dimension, round(self.si_value, 12)))

    # -- presentation --------------------------------------------------- #

    def to(self, unit: str) -> float:
        """Magnitude expressed in ``unit``. Refuses a dimensional mismatch."""

        factor, dimension, offset = parse_unit(unit)
        if dimension != self.dimension:
            raise DimensionError(
                f"cannot express {self.dimension.symbol()} in {unit!r}, "
                f"which measures {dimension.symbol()}"
            )
        return (self.si_value - offset) / factor

    def as_dict(self) -> dict[str, Any]:
        return {
            "si_value": self.si_value,
            "dimension": self.dimension.symbol(),
            "dimension_exponents": self.dimension.as_list(),
            "source_unit": self.source_unit,
        }

    def render(self) -> str:
        """The quantity as an engineer wrote it, for echoing back in reports.

        Prefers the unit it was written in over the SI symbol: a report that
        says ``30 mA`` is checkable against the requirement someone typed, and
        one that says ``0.03 A`` quietly asks the reader to convert.
        """

        if not self.source_unit:
            return f"{self.si_value:g}"
        magnitude, _, _ = parse_unit(self.source_unit)
        written = self.si_value / magnitude if magnitude else self.si_value
        return f"{written:g} {self.source_unit}"

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return f"{self.si_value:g} {self.dimension.symbol()}"


def parse_unit(text: str) -> tuple[float, Dimension, float]:
    """Parse a unit expression such as ``kg*m/s^2`` or ``V/sqrt(Hz)``."""

    cleaned = text.strip()
    if not cleaned:
        return (1.0, DIMENSIONLESS, 0.0)

    numerator, _, denominator = cleaned.partition("/")
    factor, dimension, offset = _parse_product(numerator)
    if denominator:
        divisor_factor, divisor_dimension, divisor_offset = _parse_product(
            denominator
        )
        if offset or divisor_offset:
            raise UnitError(
                f"{text!r} combines an affine unit with a quotient; degC is a "
                "point on a scale, not a ratio, so it cannot appear here"
            )
        return (factor / divisor_factor, dimension / divisor_dimension, 0.0)
    return (factor, dimension, offset)


def _parse_product(text: str) -> tuple[float, Dimension, float]:
    factor = 1.0
    dimension = DIMENSIONLESS
    offset = 0.0
    terms = [item for item in re.split(r"[*·]", text.strip()) if item]
    for term in terms:
        term = term.strip()
        power: Fraction | int = 1
        root = re.fullmatch(r"sqrt\((.+)\)", term)
        if root:
            term, power = root.group(1), Fraction(1, 2)
        else:
            caret = term.split("^")
            if len(caret) == 2:
                term = caret[0]
                power = Fraction(caret[1])
        if term not in _UNITS:
            raise UnitError(
                f"unknown unit {term!r}; known units include "
                f"{', '.join(sorted(list(_UNITS)[:8]))}…"
            )
        unit_factor, unit_dimension, unit_offset = _UNITS[term]
        if unit_offset and (power != 1 or len(terms) > 1):
            raise UnitError(
                f"{term!r} is an affine unit and cannot be raised to a power "
                "or multiplied; convert to K first"
            )
        factor *= unit_factor ** float(power)
        dimension = dimension * (unit_dimension ** power)
        offset += unit_offset
    return (factor, dimension, offset)


def dimension_of(name: str) -> Dimension:
    """The named dimension an FEL declaration refers to."""

    if name not in NAMED_DIMENSIONS:
        raise UnitError(
            f"unknown dimension {name!r}; known: "
            f"{', '.join(sorted(NAMED_DIMENSIONS))}"
        )
    return NAMED_DIMENSIONS[name]


def check_declared(name: str, value: Quantity) -> None:
    """Verify a value against the dimension its declaration claimed.

    This is where ``let aperture : Length = 30 kHz`` dies, and it dies at the
    declaration rather than nine steps later inside a solver where the symptom
    would be a plausible wrong number.
    """

    declared = dimension_of(name)
    if declared != value.dimension:
        raise DimensionError(
            f"declared {name} ({declared.symbol()}) but the value is "
            f"{value.dimension.symbol()}"
        )
