"""Thermal parameters for a motor that publishes none.

:mod:`actuator_thermal` needs six numbers per motor: a torque constant, a
winding resistance, two thermal resistances and two heat capacities. Not one
grounded record in Franklin carries the last four. So the model runs, is
correct, and is unusable — a human has to derive four numbers by hand before
any motor can be checked, which is the same "peak rating but no continuous
rating" gap moved one layer up rather than closed.

This closes it, by deriving what is missing from what *is* published: mass,
outer dimensions, and the winding resistance and torque constant that a motor
datasheet does state.

The derivation is physical, not a lookup:

**Heat capacities** come from mass and material split. A brushless outrunner is
roughly a fifth copper, half electrical steel and the rest aluminium and
magnet; the winding node is the copper, the housing node is everything else.
Specific heats are handbook values.

**Housing to ambient** comes from the outer surface area and a natural
convection coefficient. A motor is a small cylinder in still air, and the
coefficient for that is a narrow range — which is why this is the more
trustworthy of the two resistances.

**Winding to housing** comes from a slot-liner conduction path: the stator
bore area, a liner thickness, and the conductivity of impregnated slot
insulation. This is the least certain number here by a wide margin, because it
depends on how well the motor was potted, and a badly impregnated motor can be
twice as bad.

Every derived value is returned as ``estimated`` with the relation named, and
:func:`thermal_evidence` records it in the evidence ledger as such. A derived
thermal resistance is not a measured one and must never be allowed to look like
it: the honest use of this module is to make a design *checkable* now, and to be
superseded by a thermal test later. :func:`measurement_plan` says what that test
would be, because the point of an estimate is to be replaced.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Specific heat, J/kg.K.
SPECIFIC_HEAT: dict[str, float] = {
    "copper": 385.0,
    "electrical_steel": 460.0,
    "aluminium": 900.0,
    "magnet": 460.0,
}

#: Mass fractions of a brushless outrunner. Rough, and stated so somebody with
#: a teardown can replace them.
MASS_FRACTION: dict[str, float] = {
    "copper": 0.22,
    "electrical_steel": 0.48,
    "aluminium": 0.22,
    "magnet": 0.08,
}

#: Natural convection from a small cylinder in still air, W/m^2.K. Forced air
#: over a flying motor is several times this and is not assumed.
NATURAL_CONVECTION_W_M2K = 9.0

#: Thermal conductivity of impregnated slot insulation, W/m.K. The single most
#: uncertain quantity here: a well-potted motor reaches 0.6, a dry-wound one
#: barely 0.15.
SLOT_INSULATION_W_MK = 0.30

#: Slot liner plus impregnation thickness, metres.
SLOT_LINER_M = 0.00035


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class ThermalEstimate(BaseModel):
    """Derived thermal parameters, with how each was arrived at."""

    model_config = ConfigDict(extra="forbid")

    part_number: str = ""
    mass_kg: float
    diameter_m: float
    length_m: float
    winding_to_housing_k_w: float
    housing_to_ambient_k_w: float
    winding_capacity_j_k: float
    housing_capacity_j_k: float
    surface_area_m2: float
    evidence: str = "estimated"
    relations: dict[str, str] = Field(default_factory=dict)
    uncertainty: dict[str, str] = Field(default_factory=dict)

    @property
    def steady_rise_per_watt_k(self) -> float:
        return self.winding_to_housing_k_w + self.housing_to_ambient_k_w

    @property
    def thermal_time_constants_s(self) -> tuple[float, float]:
        return (
            self.winding_capacity_j_k * self.winding_to_housing_k_w,
            self.housing_capacity_j_k * self.housing_to_ambient_k_w,
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        fast, slow = self.thermal_time_constants_s
        payload.update(
            {
                "steady_rise_per_watt_k": self.steady_rise_per_watt_k,
                "winding_time_constant_s": fast,
                "housing_time_constant_s": slow,
            }
        )
        payload["not_included"] = [
            "forced convection: a motor in a slipstream runs far cooler and "
            "this assumes still air",
            "mounting conduction: a motor bolted to an aluminium boom loses "
            "heat through the mount, which this ignores and which is "
            "conservative",
            "radiation, which matters above about 100 C",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("thermal_estimation.estimate_thermal_model")
def estimate_thermal_model(
    *,
    mass_kg: float,
    diameter_m: float,
    length_m: float,
    part_number: str = "",
    convection_w_m2k: float = NATURAL_CONVECTION_W_M2K,
    slot_conductivity_w_mk: float = SLOT_INSULATION_W_MK,
) -> ThermalEstimate:
    """Derive the four missing thermal parameters from published geometry.

    Mass and outer dimensions are on every motor record already. That is enough
    for capacities and for the outer convection path; the slot path needs an
    assumption about impregnation, which is stated rather than buried.
    """

    if mass_kg <= 0 or diameter_m <= 0 or length_m <= 0:
        raise ValueError("mass, diameter and length must be positive")

    # Heat capacities from the material split.
    copper_mass = mass_kg * MASS_FRACTION["copper"]
    winding_capacity = copper_mass * SPECIFIC_HEAT["copper"]
    housing_capacity = sum(
        mass_kg * MASS_FRACTION[name] * SPECIFIC_HEAT[name]
        for name in ("electrical_steel", "aluminium", "magnet")
    )

    # Outer convection: curved surface plus the two ends.
    radius = diameter_m / 2.0
    surface = 2.0 * math.pi * radius * length_m + 2.0 * math.pi * radius**2
    housing_to_ambient = 1.0 / max(convection_w_m2k * surface, 1e-9)

    # Slot conduction: the stator bore is roughly 60% of the outer diameter on
    # an outrunner, and the liner is the whole resistance.
    bore_area = math.pi * (diameter_m * 0.60) * length_m * 0.75
    winding_to_housing = SLOT_LINER_M / max(
        slot_conductivity_w_mk * bore_area, 1e-9
    )

    return ThermalEstimate(
        part_number=part_number,
        mass_kg=mass_kg,
        diameter_m=diameter_m,
        length_m=length_m,
        winding_to_housing_k_w=winding_to_housing,
        housing_to_ambient_k_w=housing_to_ambient,
        winding_capacity_j_k=winding_capacity,
        housing_capacity_j_k=housing_capacity,
        surface_area_m2=surface,
        relations={
            "winding_capacity_j_k": (
                f"{MASS_FRACTION['copper']:.0%} of {mass_kg * 1000:.0f} g as "
                f"copper at {SPECIFIC_HEAT['copper']:.0f} J/kg.K"
            ),
            "housing_capacity_j_k": (
                "steel, aluminium and magnet fractions at their specific heats"
            ),
            "housing_to_ambient_k_w": (
                f"1 / (h.A) with h = {convection_w_m2k:.0f} W/m^2.K natural "
                f"convection over {surface * 1e4:.0f} cm^2"
            ),
            "winding_to_housing_k_w": (
                f"{SLOT_LINER_M * 1e6:.0f} um slot liner at "
                f"{slot_conductivity_w_mk:.2f} W/m.K over "
                f"{bore_area * 1e4:.0f} cm^2 of bore"
            ),
        },
        uncertainty={
            "winding_to_housing_k_w": (
                "the least certain value here: it depends on how well the "
                "motor was impregnated, and a dry-wound one is twice as bad. "
                "Treat a design that only passes on this number as unproven"
            ),
            "housing_to_ambient_k_w": (
                "still air. A motor in a propeller slipstream is several times "
                "better, so this is conservative for a flying machine and "
                "right for a stalled one"
            ),
            "mass_fractions": (
                "a generic outrunner split; a teardown or a manufacturer "
                "figure supersedes it"
            ),
        },
    )


def thermal_model_from_record(record: dict[str, Any]) -> ThermalEstimate | None:
    """Derive a thermal model from a grounded component record.

    Reads the bounding box and mass that every motor record publishes. Returns
    ``None`` when the record has neither, rather than inventing a size.
    """

    mass = record.get("mass_kg")
    bbox = record.get("bounding_box_m") or (record.get("geometry") or {}).get(
        "bounding_box_m"
    )
    if not mass or not bbox or len(bbox) < 3:
        return None
    diameter = float(max(bbox[0], bbox[1]))
    length = float(bbox[2])
    return estimate_thermal_model(
        mass_kg=float(mass),
        diameter_m=diameter,
        length_m=length,
        part_number=str(record.get("part_number") or ""),
    )


@gated("thermal_estimation.build_thermal_model")
def build_thermal_model(
    estimate: ThermalEstimate,
    *,
    torque_constant_nm_a: float,
    resistance_ohm: float,
    maximum_winding_c: float = 155.0,
    gearbox_efficiency: float = 1.0,
) -> Any:
    """Assemble a runnable :class:`actuator_thermal.ThermalModel`.

    The two electrical parameters still have to come from the datasheet — they
    are published, and deriving them from geometry would be inventing what is
    already stated.
    """

    from .actuator_thermal import ThermalModel

    return ThermalModel(
        torque_constant_nm_a=torque_constant_nm_a,
        resistance_ohm=resistance_ohm,
        winding_to_housing_k_w=estimate.winding_to_housing_k_w,
        housing_to_ambient_k_w=estimate.housing_to_ambient_k_w,
        winding_capacity_j_k=estimate.winding_capacity_j_k,
        housing_capacity_j_k=estimate.housing_capacity_j_k,
        maximum_winding_c=maximum_winding_c,
        gearbox_efficiency=gearbox_efficiency,
    )


def thermal_evidence(assembly: Any, instance_id: str, estimate: ThermalEstimate) -> Any:
    """Record the derivation in the evidence ledger, as an estimate.

    Deliberately ``estimated`` and never higher. A thermal resistance derived
    from a bounding box is a plausible number, and a design that passes only
    because of it has not been shown to work — it has been shown not to fail
    under an assumption about potting quality.
    """

    from .evidence import EvidenceRecord, attach_evidence

    return attach_evidence(
        assembly,
        EvidenceRecord(
            id=f"thermal_model:{instance_id}",
            kind="thermal_soak",
            status="estimated",
            subject=instance_id,
            value=estimate.steady_rise_per_watt_k,
            unit="K/W",
            source=(
                "derived from published mass and bounding box by "
                "thermal_estimation.estimate_thermal_model"
            ),
            note=estimate.uncertainty["winding_to_housing_k_w"],
        ),
    )


def measurement_plan(estimate: ThermalEstimate) -> dict[str, Any]:
    """The test that would replace these estimates with measurements.

    An estimate exists to be superseded. Saying exactly how turns a disclaimer
    into a piece of work somebody can schedule.
    """

    fast, slow = estimate.thermal_time_constants_s
    return {
        "subject": estimate.part_number or "motor",
        "procedure": [
            "Instrument the winding with a thermocouple or use the winding "
            "resistance itself as the sensor: copper rises 0.393% per kelvin, "
            "which is the standard method and needs no extra hardware.",
            "Apply a constant DC current that produces a known loss, with the "
            "rotor locked so no mechanical power leaves.",
            f"Log until steady, which the estimate puts at about "
            f"{slow * 5 / 60:.0f} minutes.",
            "The steady rise divided by the applied loss is the total thermal "
            "resistance, replacing both estimated resistances at once.",
            f"The initial slope gives the winding capacity; the estimate puts "
            f"the winding time constant at {fast:.0f} s, so sample at least "
            "ten times faster than that.",
        ],
        "replaces": [
            "winding_to_housing_k_w",
            "housing_to_ambient_k_w",
            "winding_capacity_j_k",
            "housing_capacity_j_k",
        ],
        "raises_evidence_to": "measured",
        "note": (
            "Record the result with record_measurement; the ledger will then "
            "score this estimate against it and put the derivation on notice "
            "if it was wrong"
        ),
    }


__all__ = [
    "MASS_FRACTION",
    "NATURAL_CONVECTION_W_M2K",
    "SLOT_INSULATION_W_MK",
    "SLOT_LINER_M",
    "SPECIFIC_HEAT",
    "ThermalEstimate",
    "build_thermal_model",
    "estimate_thermal_model",
    "measurement_plan",
    "thermal_evidence",
    "thermal_model_from_record",
]
