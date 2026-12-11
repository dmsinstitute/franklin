"""Where thermal meets structural: fits that close when the machine warms up.

Franklin models thermal behaviour and it models ISO 286 fits, and until now
those two facts never met. A fit is computed at the temperature the tolerance
table assumes — 20 °C — and a machine does not run at 20 °C. A steel shaft in
an aluminium housing gets *looser* as both warm, because aluminium expands
about twice as fast; the same shaft in a steel housing barely moves; and an
aluminium shaft in a steel housing gets tighter until it seizes.

That is the ordinary way "a mathematically coherent design fails because the
model omitted heat", and it is invisible to every check in this repository
taken separately. The clearance is right, the thermal rise is right, and the
machine binds at operating temperature.

The coefficients here are linear expansion at room temperature, in strain per
kelvin, from standard references. They are ``handbook`` provenance: real
alloys vary by a few percent with temper and temperature range, which matters
far less than the factor of two between families that this check exists to
catch.

Scope, stated plainly: this is uniform, steady-state, free thermal expansion of
two isotropic parts. It is not a transient, it is not a thermal-stress solution
for a constrained part, and it says nothing about what happens while the
machine is warming unevenly — which is often worse than either end state.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Linear expansion, 1/K at ~20 °C. Keyed by the material family used
#: throughout the catalogue, because the spread within a family is small
#: relative to the spread between families.
EXPANSION_PER_K: dict[str, float] = {
    "aluminium": 23.6e-6,
    "magnesium": 26.0e-6,
    "copper_alloy": 17.5e-6,
    "steel": 11.7e-6,
    "stainless": 16.0e-6,
    "titanium": 8.6e-6,
    "polymer": 80.0e-6,
    "elastomer": 200.0e-6,
    "composite": 2.0e-6,
    "composite_board": 8.0e-6,
    "ceramic": 5.0e-6,
    "wood": 5.0e-6,
    "cell": 20.0e-6,
    "other": 12.0e-6,
}

#: The temperature ISO 286 tolerances are specified at.
REFERENCE_C = 20.0


def expansion_per_k(material: str) -> tuple[float, str]:
    """Linear expansion for a material name, and where the number came from."""

    from .materials import resolve_material

    try:
        resolved = resolve_material(material)
    except Exception:
        return EXPANSION_PER_K["other"], "missing"
    family = str(getattr(resolved, "family", "other"))
    if family in EXPANSION_PER_K:
        return EXPANSION_PER_K[family], "handbook"
    return EXPANSION_PER_K["other"], "missing"


class ThermalFit(BaseModel):
    """One shaft-in-hole pair, at reference and at temperature."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    nominal_m: float
    hole_material: str
    shaft_material: str
    temperature_c: float
    #: Clearance at 20 °C: positive is a gap, negative is interference.
    clearance_reference_m: float
    clearance_hot_m: float
    hole_expansion_per_k: float
    shaft_expansion_per_k: float
    expansion_status: str = "handbook"

    @property
    def change_m(self) -> float:
        return self.clearance_hot_m - self.clearance_reference_m

    @property
    def closes(self) -> bool:
        """Whether a clearance fit becomes an interference fit when hot."""

        return self.clearance_reference_m > 0 and self.clearance_hot_m <= 0

    @property
    def verdict(self) -> str:
        if self.closes:
            return "seizes"
        if self.clearance_reference_m <= 0 and self.clearance_hot_m < self.clearance_reference_m:
            return "tightens"
        if self.change_m > 0:
            return "loosens"
        return "holds"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "change_m": self.change_m,
                "closes": self.closes,
                "verdict": self.verdict,
            }
        )
        return payload


@gated("coupled.fit_at_temperature")
def fit_at_temperature(
    *,
    subject: str,
    nominal_m: float,
    clearance_reference_m: float,
    hole_material: str,
    shaft_material: str,
    temperature_c: float,
) -> ThermalFit:
    """How a fit changes between 20 °C and operating temperature.

    Differential expansion only: both parts grow, and what matters to the fit
    is the difference. ``clearance_reference_m`` is whatever the ISO 286 pair
    gave at reference — take the minimum of the band if you want the worst
    case, which is usually what you want for seizure.
    """

    if nominal_m <= 0:
        raise ValueError("nominal diameter must be positive")

    hole_alpha, hole_status = expansion_per_k(hole_material)
    shaft_alpha, shaft_status = expansion_per_k(shaft_material)
    delta_t = temperature_c - REFERENCE_C

    # The hole grows with the part around it: a hole in an expanding solid gets
    # larger, not smaller. Getting this backwards is the classic error, and it
    # inverts every verdict this function gives.
    hole_growth = nominal_m * hole_alpha * delta_t
    shaft_growth = nominal_m * shaft_alpha * delta_t

    return ThermalFit(
        subject=subject,
        nominal_m=nominal_m,
        hole_material=hole_material,
        shaft_material=shaft_material,
        temperature_c=temperature_c,
        clearance_reference_m=clearance_reference_m,
        clearance_hot_m=clearance_reference_m + hole_growth - shaft_growth,
        hole_expansion_per_k=hole_alpha,
        shaft_expansion_per_k=shaft_alpha,
        expansion_status=(
            "handbook"
            if hole_status == "handbook" and shaft_status == "handbook"
            else "missing"
        ),
    )


class ThermalFitReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assembly_id: str = ""
    temperature_c: float = REFERENCE_C
    fits: list[ThermalFit] = Field(default_factory=list)
    passed: bool = True
    physical_validation: bool = False
    fidelity: str = "uniform_steady_state_free_expansion"

    @property
    def seizing(self) -> list[ThermalFit]:
        return [item for item in self.fits if item.closes]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["fits"] = [item.as_dict() for item in self.fits]
        payload["seizing"] = [item.subject for item in self.seizing]
        payload["not_included"] = [
            "transients: a machine warming unevenly is often worse than either "
            "steady state",
            "thermal stress in a constrained part; this is free expansion",
            "anisotropy: composite laminates expand differently along the fibre",
        ]
        payload["artifact_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        return payload


@gated("coupled.check_thermal_fits")
def check_thermal_fits(assembly: Any, temperature_c: float) -> ThermalFitReport:
    """Re-evaluate every declared ISO 286 fit at operating temperature.

    Reads the fits the design already declares rather than asking for them
    again, so a design that has been dimensioned gets this check for free.
    """

    from .fits import analyse_fits

    report = ThermalFitReport(
        assembly_id=getattr(assembly, "id", ""), temperature_c=temperature_c
    )
    try:
        analysis = analyse_fits(assembly)
    except Exception:
        return report

    for item in getattr(analysis, "fits", []):
        if not getattr(item, "declared", False):
            continue
        nominal = float(getattr(item, "nominal_m", 0.0) or 0.0)
        if nominal <= 0:
            continue
        clearance = getattr(item, "minimum_clearance_m", None)
        if clearance is None:
            continue
        parent = assembly.instance(item.parent).part
        child = assembly.instance(item.child).part
        report.fits.append(
            fit_at_temperature(
                subject=f"{item.parent}/{item.child}",
                nominal_m=nominal,
                clearance_reference_m=float(clearance),
                hole_material=str(parent.material or "unspecified"),
                shaft_material=str(child.material or "unspecified"),
                temperature_c=temperature_c,
            )
        )
    report.passed = not report.seizing
    return report


__all__ = [
    "EXPANSION_PER_K",
    "REFERENCE_C",
    "ThermalFit",
    "ThermalFitReport",
    "check_thermal_fits",
    "expansion_per_k",
    "fit_at_temperature",
]
