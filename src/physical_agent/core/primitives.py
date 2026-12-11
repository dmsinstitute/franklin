"""Deterministic values, unit normalization, and content hashing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class UnitError(ValueError):
    """Raised when a physical value uses an unknown or mismatched unit."""


# unit -> (quantity, scale to SI, offset after scaling, SI unit)
_UNITS: dict[str, tuple[str, float, float, str]] = {
    "m": ("length", 1.0, 0.0, "m"),
    "cm": ("length", 0.01, 0.0, "m"),
    "mm": ("length", 0.001, 0.0, "m"),
    "um": ("length", 1e-6, 0.0, "m"),
    "µm": ("length", 1e-6, 0.0, "m"),
    "μm": ("length", 1e-6, 0.0, "m"),
    "kg": ("mass", 1.0, 0.0, "kg"),
    "g": ("mass", 0.001, 0.0, "kg"),
    "s": ("time", 1.0, 0.0, "s"),
    "ms": ("time", 0.001, 0.0, "s"),
    "a": ("current", 1.0, 0.0, "A"),
    "v": ("voltage", 1.0, 0.0, "V"),
    "n": ("force", 1.0, 0.0, "N"),
    "kn": ("force", 1000.0, 0.0, "N"),
    "n*m": ("torque", 1.0, 0.0, "N*m"),
    "nm": ("torque", 1.0, 0.0, "N*m"),
    "pa": ("pressure", 1.0, 0.0, "Pa"),
    "kpa": ("pressure", 1000.0, 0.0, "Pa"),
    "mpa": ("pressure", 1_000_000.0, 0.0, "Pa"),
    "j": ("energy", 1.0, 0.0, "J"),
    "hz": ("frequency", 1.0, 0.0, "Hz"),
    "rad": ("angle", 1.0, 0.0, "rad"),
    "deg": ("angle", math.pi / 180.0, 0.0, "rad"),
    "°": ("angle", math.pi / 180.0, 0.0, "rad"),
    "rad/s": ("angular_speed", 1.0, 0.0, "rad/s"),
    "rpm": ("angular_speed", 2.0 * math.pi / 60.0, 0.0, "rad/s"),
    "m/s": ("speed", 1.0, 0.0, "m/s"),
    "mm/s": ("speed", 0.001, 0.0, "m/s"),
    "w": ("power", 1.0, 0.0, "W"),
    "k": ("temperature", 1.0, 0.0, "K"),
    "c": ("temperature", 1.0, 273.15, "K"),
    "°c": ("temperature", 1.0, 273.15, "K"),
    "degc": ("temperature", 1.0, 273.15, "K"),
    "%": ("ratio", 0.01, 0.0, "1"),
    "1": ("ratio", 1.0, 0.0, "1"),
}


def normalize_unit(value: float, unit: str, quantity: str) -> tuple[float, str]:
    """Return an SI value/unit while validating the declared quantity."""

    key = unit.strip().lower().replace("·", "*").replace(" ", "")
    try:
        unit_quantity, multiplier, offset, si_unit = _UNITS[key]
    except KeyError as exc:
        raise UnitError(f"unsupported unit: {unit!r}") from exc
    if unit_quantity != quantity:
        raise UnitError(
            f"unit {unit!r} measures {unit_quantity}, not declared quantity {quantity!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise UnitError("physical values must be finite")
    normalized = number * multiplier + offset
    if not math.isfinite(normalized):
        raise UnitError("normalized physical values must be finite")
    return normalized, si_unit


class UnitValue(BaseModel):
    """A source physical value with a deterministic SI projection."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    value: float
    unit: str = Field(min_length=1)
    quantity: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unit(self) -> "UnitValue":
        normalize_unit(self.value, self.unit, self.quantity)
        return self

    @property
    def si_value(self) -> float:
        return normalize_unit(self.value, self.unit, self.quantity)[0]

    @property
    def si_unit(self) -> str:
        return normalize_unit(self.value, self.unit, self.quantity)[1]

    def as_si(self) -> dict[str, float | str]:
        return {"value": self.si_value, "unit": self.si_unit, "quantity": self.quantity}


def _canonical(value: Any) -> Any:
    if isinstance(value, BaseModel):
        # Python mode preserves sets so the canonicalizer can sort them itself.
        return _canonical(value.model_dump(mode="python", by_alias=False, exclude_none=False))
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("canonical mappings require string keys")
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_canonical(item) for item in value),
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ),
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical payloads cannot contain non-finite floats")
        return 0.0 if value == 0 else value
    return value


def canonical_json(value: Any) -> str:
    """Serialize supported data with stable ordering and no incidental whitespace."""

    return json.dumps(
        _canonical(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def content_hash(value: Any) -> str:
    """Return the SHA-256 of a canonical JSON representation."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_hash(path: str | Path) -> str:
    """Hash a file without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
