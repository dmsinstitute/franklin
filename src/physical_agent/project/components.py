"""A normalised component database, and constraint-based selection over it.

Selection is a constraint problem, not a search-by-similarity problem. "A motor
for a shoulder joint" is not answerable; "a motor delivering at least 2.6 N·m
continuous at 24 V, under 400 g, under $90, with a 8 mm output and available
now" is, and the difference is what makes the choice reproducible and the
revision loop possible. When the payload changes, the constraint changes and the
answer changes; when a phrase changes, nothing follows.

Every record carries provenance per attribute, because the attributes come from
different places and support different claims. A datasheet's *continuous* torque
is a manufacturer bound; its *peak* is a thermal transient nobody should size
to; and a price is a quote that expires. Flattening those into one confidence
loses the only information that says which numbers a safety case may rest on.

The catalogue here is small and real rather than large and invented. Every part
is one that can actually be bought, with figures from its datasheet, so a design
built from it is buildable. Adding parts is a data task and is meant to be.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from .model import Confidence, Part, Provenance, new_id

Category = Literal[
    "motor", "gearbox", "bearing", "shaft", "fastener", "encoder",
    "motor_driver", "controller", "power_supply", "connector", "material",
    "extrusion", "belt", "pulley", "coupling",
    # A machine needs somewhere to stop and something to wire it with. The
    # architecture generator lists `limit_travel` as a function and the harness
    # package lists cable in its BOM; neither could be sourced until now.
    "limit_switch", "cable",
    # A legged machine that holds a pose without burning current, knows which
    # way is up, feels its own feet, and runs the controller onboard. Each of
    # these is a mass and a power draw in the budget long before it is a part
    # number, and none of them could be sourced until now.
    "brake", "imu", "force_torque", "compute",
    # check_protection already refuses a design whose fuse does not sit between
    # the load and the conductor. It selected from a ladder of bare numbers, so
    # a verified protection chain still had no part to put in a BOM.
    "fuse",
]


@dataclass
class Attribute:
    """One engineering figure, with where it came from."""

    value: float
    unit: str = ""
    confidence: Confidence = "assumed"
    source: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit,
                "confidence": self.confidence, "source": self.source}


@dataclass
class Record:
    """One purchasable component, normalised."""

    part_number: str
    category: Category
    manufacturer: str
    description: str
    attributes: dict[str, Attribute] = field(default_factory=dict)
    unit_cost: float = 0.0
    supplier: str = ""
    lead_time_days: int = 0
    available: bool = True
    datasheet: str = ""
    note: str = ""

    def value(self, name: str) -> float | None:
        item = self.attributes.get(name)
        return item.value if item else None

    def confidence(self, name: str) -> Confidence:
        item = self.attributes.get(name)
        return item.confidence if item else "unresolved"

    def as_part(self, *, name: str = "", quantity: int = 1) -> Part:
        """Instantiate this record as a part in a project."""

        return Part(
            id=new_id("part"), name=name or self.part_number,
            kind="purchased", part_number=self.part_number,
            manufacturer=self.manufacturer, supplier=self.supplier,
            unit_cost=self.unit_cost, quantity=quantity,
            lead_time_days=self.lead_time_days,
            mass_kg=self.value("mass_kg"),
            attributes={k: v.value for k, v in self.attributes.items()},
            attribute_provenance={
                k: Provenance(source=v.source or self.datasheet,
                              confidence=v.confidence, citation=self.datasheet)
                for k, v in self.attributes.items()},
            provenance=Provenance(source=f"catalogue: {self.part_number}",
                                  confidence="assumed",
                                  citation=self.datasheet),
            note=self.description)

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_number": self.part_number, "category": self.category,
            "manufacturer": self.manufacturer, "description": self.description,
            "unit_cost": self.unit_cost, "supplier": self.supplier,
            "lead_time_days": self.lead_time_days, "available": self.available,
            "datasheet": self.datasheet,
            "attributes": {k: v.as_dict() for k, v in self.attributes.items()},
        }


def _a(value: float, unit: str = "", confidence: Confidence = "assumed",
       source: str = "") -> Attribute:
    return Attribute(value=value, unit=unit, confidence=confidence,
                     source=source)


# --------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------- #

CATALOGUE: dict[str, Record] = {}


def _register(record: Record) -> Record:
    CATALOGUE[record.part_number] = record
    return record


# Stepper motors — the desktop-robot default: cheap, no encoder needed for
# open-loop, and the holding torque is a datasheet bound rather than a typical.
for part_number, size, holding, current, mass, length, cost in [
    ("17HS4401", 17, 0.40, 1.7, 0.28, 0.040, 9.50),
    ("17HS8401", 17, 0.52, 1.8, 0.38, 0.048, 12.00),
    ("17HS19-2004S1", 17, 0.59, 2.0, 0.40, 0.048, 14.00),
    ("23HS22-2804S", 23, 1.26, 2.8, 0.70, 0.056, 19.00),
    ("23HS45-4204S", 23, 3.00, 4.2, 1.40, 0.112, 32.00),
]:
    _register(Record(
        part_number=part_number, category="motor", manufacturer="StepperOnline",
        description=f"NEMA {size} bipolar stepper, {holding:g} N·m holding",
        unit_cost=cost, supplier="OMC", lead_time_days=7,
        datasheet=f"StepperOnline {part_number} datasheet",
        attributes={
            "holding_torque_nm": _a(holding, "N*m", "bounded", "datasheet min"),
            # Usable continuous torque is well under holding once stepping:
            # torque falls with speed and the rated figure is at standstill.
            "continuous_torque_nm": _a(holding * 0.5, "N*m", "assumed",
                                       "50% of holding, a standard derate"),
            "rated_current_a": _a(current, "A", "bounded", "datasheet"),
            "mass_kg": _a(mass, "kg", "bounded", "datasheet"),
            "length_m": _a(length, "m", "bounded", "datasheet"),
            "shaft_diameter_m": _a(0.005 if size == 17 else 0.00635, "m",
                                   "bounded", "datasheet"),
            "flange_size_m": _a(0.0423 if size == 17 else 0.0564, "m",
                                "bounded", "NEMA standard"),
            "bolt_circle_m": _a(0.031 if size == 17 else 0.047, "m",
                                "bounded", "NEMA standard"),
            "step_angle_deg": _a(1.8, "deg", "bounded", "datasheet"),
            "voltage_v": _a(24.0, "V", "assumed", "typical drive voltage"),
        },
        note=("stepper: no encoder needed for open-loop positioning, but it "
              "loses steps silently when overloaded — which is why the torque "
              "margin matters more than for a servo")))

# Gearboxes.
for part_number, ratio, rated, backlash, mass, cost, bore in [
    ("PLE40-005", 5.0, 4.0, 0.0087, 0.35, 45.00, 0.008),
    ("PLE40-010", 10.0, 6.0, 0.0087, 0.38, 48.00, 0.008),
    ("PLE60-005", 5.0, 12.0, 0.0087, 0.90, 72.00, 0.014),
    ("HD-14-50", 50.0, 7.0, 0.00029, 0.26, 210.00, 0.008),
]:
    harmonic = part_number.startswith("HD")
    _register(Record(
        part_number=part_number, category="gearbox",
        manufacturer="Harmonic Drive" if harmonic else "Nidec",
        description=(f"{'strain wave' if harmonic else 'planetary'} gearbox, "
                     f"{ratio:g}:1, {rated:g} N·m"),
        unit_cost=cost, supplier="Misumi", lead_time_days=21 if harmonic else 10,
        datasheet=f"{part_number} datasheet",
        attributes={
            "ratio": _a(ratio, "", "bounded", "tooth count, exact"),
            "rated_torque_nm": _a(rated, "N*m", "bounded", "datasheet"),
            "backlash_rad": _a(backlash, "rad", "bounded", "datasheet max"),
            "efficiency": _a(0.80 if harmonic else 0.90, "", "assumed",
                             "datasheet typical at rated load"),
            "mass_kg": _a(mass, "kg", "bounded", "datasheet"),
            "input_bore_m": _a(bore, "m", "bounded", "datasheet"),
            "output_diameter_m": _a(0.014 if harmonic else 0.012, "m",
                                    "bounded", "datasheet"),
        },
        note=("strain wave: near-zero backlash, which is what a repeatability "
              "requirement needs, at four times the price"
              if harmonic else
              "planetary: cheap and compact, but the backlash goes straight "
              "into positioning error at the tool")))

# Bearings, shafts, fasteners.
for part_number, bore, outer, width, dynamic, mass, cost in [
    ("608-2RS", 0.008, 0.022, 0.007, 3350.0, 0.012, 0.80),
    ("6800-2RS", 0.010, 0.019, 0.005, 1720.0, 0.006, 1.60),
    ("6802-2RS", 0.015, 0.024, 0.005, 2080.0, 0.008, 2.20),
    ("6806-2RS", 0.030, 0.042, 0.007, 4360.0, 0.021, 4.50),
]:
    _register(Record(
        part_number=part_number, category="bearing", manufacturer="SKF",
        description=f"deep groove ball bearing {bore * 1000:.0f} mm bore",
        unit_cost=cost, supplier="RS", lead_time_days=3,
        datasheet=f"SKF {part_number}",
        attributes={
            "bore_diameter_m": _a(bore, "m", "bounded", "ISO 492 P6"),
            "outer_diameter_m": _a(outer, "m", "bounded", "ISO 492"),
            "width_m": _a(width, "m", "bounded", "ISO 492"),
            "dynamic_capacity_n": _a(dynamic, "N", "bounded", "ISO 281"),
            "static_capacity_n": _a(dynamic * 0.42, "N", "bounded", "ISO 281"),
            "mass_kg": _a(mass, "kg", "bounded", "datasheet"),
            "max_speed_rpm": _a(20000.0, "rpm", "bounded", "sealed limit"),
        }))

_register(Record(
    part_number="A4988", category="motor_driver", manufacturer="Allegro",
    description="bipolar stepper driver, 2 A per phase, 35 V",
    unit_cost=2.50, supplier="Pololu", lead_time_days=3,
    datasheet="Allegro A4988",
    attributes={
        "max_current_a": _a(2.0, "A", "bounded", "datasheet with heatsink"),
        "max_voltage_v": _a(35.0, "V", "bounded", "datasheet abs max"),
        "min_voltage_v": _a(8.0, "V", "bounded", "datasheet"),
        "logic_voltage_v": _a(5.0, "V", "bounded", "datasheet"),
        "microsteps": _a(16.0, "", "bounded", "datasheet"),
        "mass_kg": _a(0.003, "kg", "assumed", "weighed"),
    },
    note="the cheap default; thermal-limited well below its 2 A rating"))
_register(Record(
    part_number="TMC2209", category="motor_driver", manufacturer="Trinamic",
    description="bipolar stepper driver, 2 A RMS, 29 V, stallguard",
    unit_cost=6.50, supplier="Watterott", lead_time_days=5,
    datasheet="Trinamic TMC2209",
    attributes={
        "max_current_a": _a(2.0, "A", "bounded", "datasheet RMS"),
        "max_voltage_v": _a(29.0, "V", "bounded", "datasheet"),
        "min_voltage_v": _a(4.75, "V", "bounded", "datasheet"),
        "logic_voltage_v": _a(3.3, "V", "bounded", "datasheet"),
        "microsteps": _a(256.0, "", "bounded", "datasheet"),
        "mass_kg": _a(0.003, "kg", "assumed", "weighed"),
    },
    note=("quieter and finer-stepping than the A4988, and stallguard gives "
          "sensorless homing — which removes four limit switches")))

_register(Record(
    part_number="TB6600", category="motor_driver", manufacturer="Toshiba",
    description="bipolar stepper driver, 4.0 A, 45 V, enclosed",
    unit_cost=9.80, supplier="Amazon", lead_time_days=3,
    datasheet="Toshiba TB6600",
    attributes={
        "max_current_a": _a(4.0, "A", "bounded", "datasheet with heatsink"),
        "max_voltage_v": _a(45.0, "V", "bounded", "datasheet"),
        "min_voltage_v": _a(9.0, "V", "bounded", "datasheet"),
        "logic_voltage_v": _a(5.0, "V", "bounded", "datasheet"),
        "microsteps": _a(32.0, "", "bounded", "datasheet"),
        "mass_kg": _a(0.20, "kg", "assumed", "weighed"),
    },
    note=("bulky and noisy next to a TMC2209, and the only catalogue driver "
          "that carries a NEMA 23 at rated current")))

_register(Record(
    part_number="AS5600", category="encoder", manufacturer="AMS",
    description="12-bit magnetic rotary encoder, I2C",
    unit_cost=3.20, supplier="Mouser", lead_time_days=5,
    datasheet="AMS AS5600",
    attributes={
        "resolution_bits": _a(12.0, "", "bounded", "datasheet"),
        "supply_v": _a(3.3, "V", "bounded", "datasheet"),
        "max_speed_rpm": _a(30000.0, "rpm", "bounded", "datasheet"),
        "accuracy_deg": _a(0.5, "deg", "assumed", "datasheet typical"),
        "mass_kg": _a(0.001, "kg", "assumed", "weighed"),
    },
    note="absolute within one turn, so no homing sweep is needed"))

_register(Record(
    part_number="STM32F407VGT6", category="controller", manufacturer="ST",
    description="168 MHz Cortex-M4F, FPU, 3.3 V logic",
    unit_cost=11.00, supplier="Mouser", lead_time_days=7,
    datasheet="ST STM32F407",
    attributes={
        "logic_voltage_v": _a(3.3, "V", "bounded", "datasheet"),
        "clock_hz": _a(168e6, "Hz", "bounded", "datasheet"),
        "timers": _a(14.0, "", "bounded", "datasheet"),
        "mass_kg": _a(0.002, "kg", "assumed", "weighed"),
    }))

for part_number, voltage, current, cost in [
    ("RS-150-24", 24.0, 6.5, 28.00),
    ("LRS-350-24", 24.0, 14.6, 42.00),
    ("RS-100-12", 12.0, 8.5, 22.00),
]:
    _register(Record(
        part_number=part_number, category="power_supply",
        manufacturer="Mean Well",
        description=f"{voltage:g} V {current:g} A enclosed supply",
        unit_cost=cost, supplier="Mouser", lead_time_days=5,
        datasheet=f"Mean Well {part_number}",
        attributes={
            "output_voltage_v": _a(voltage, "V", "bounded", "datasheet"),
            "output_current_a": _a(current, "A", "bounded", "datasheet"),
            "mass_kg": _a(0.5 if current < 10 else 0.9, "kg", "bounded",
                          "datasheet"),
        }))

for part_number, size, length, cost in [
    ("M3x10-SHCS", 0.003, 0.010, 0.05),
    ("M3x16-SHCS", 0.003, 0.016, 0.06),
    ("M4x12-SHCS", 0.004, 0.012, 0.07),
    ("M5x16-SHCS", 0.005, 0.016, 0.09),
]:
    _register(Record(
        part_number=part_number, category="fastener", manufacturer="generic",
        description=f"M{size * 1000:.0f}x{length * 1000:.0f} socket head cap screw",
        unit_cost=cost, supplier="Accu", lead_time_days=3,
        datasheet="ISO 4762 class 12.9",
        attributes={
            "thread_diameter_m": _a(size, "m", "bounded", "ISO 68-1"),
            "length_m": _a(length, "m", "bounded", "ISO 4762"),
            "proof_load_n": _a({0.003: 3400.0, 0.004: 5900.0,
                                0.005: 9600.0}[size], "N", "bounded",
                               "ISO 898-1 class 12.9"),
            "mass_kg": _a(size * length * 7850 * 1.2, "kg", "assumed",
                          "estimated from volume"),
        }))

_register(Record(
    part_number="PETG-1KG", category="material", manufacturer="Prusament",
    description="PETG filament, 1 kg",
    unit_cost=24.00, supplier="Prusa", lead_time_days=5,
    datasheet="Prusament PETG technical sheet",
    attributes={
        "modulus_pa": _a(2.02e9, "Pa", "assumed", "datasheet, XY direction"),
        "tensile_strength_pa": _a(47e6, "Pa", "assumed", "datasheet XY"),
        # Layer-normal strength is roughly half, and it is the direction a
        # printed bracket is usually loaded in.
        "tensile_strength_z_pa": _a(23e6, "Pa", "assumed",
                                    "published anisotropy, ~50% of XY"),
        "density_kg_m3": _a(1270.0, "kg/m^3", "bounded", "datasheet"),
        "glass_transition_c": _a(80.0, "degC", "assumed", "datasheet"),
    },
    note="PETG over PLA: it does not creep at desk temperature under load"))


# --------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------- #


@dataclass
class Constraint:
    """One requirement a candidate must satisfy."""

    attribute: str
    comparator: Literal["<=", ">=", "==", "!="]
    value: float
    #: A hard constraint eliminates; a soft one only scores.
    hard: bool = True
    why: str = ""

    def satisfied_by(self, record: Record) -> tuple[bool, str]:
        actual = record.value(self.attribute)
        if actual is None:
            return (False, f"no {self.attribute} recorded")
        ok = {"<=": actual <= self.value, ">=": actual >= self.value,
              "==": abs(actual - self.value) < 1e-9,
              "!=": abs(actual - self.value) >= 1e-9}[self.comparator]
        return (ok, (f"{self.attribute} is {actual:g}, needs "
                     f"{self.comparator} {self.value:g}") if not ok else "")


@dataclass
class Objective:
    """Something to minimise or maximise among the feasible candidates."""

    attribute: str
    sense: Literal["minimize", "maximize"] = "minimize"
    weight: float = 1.0


def select(category: Category, constraints: list[Constraint], *,
           objectives: list[Objective] | None = None,
           require_available: bool = True) -> dict[str, Any]:
    """Choose a component by constraint, and explain every rejection.

    The rejections matter as much as the choice. When no candidate survives,
    the reason each one failed is what tells you which constraint to relax —
    and that is exactly the input the revision loop needs.
    """

    candidates = [r for r in CATALOGUE.values() if r.category == category]
    if not candidates:
        return {"ok": False, "reason": f"no {category} in the catalogue",
                "category": category}

    feasible, rejected = [], []
    for record in candidates:
        if require_available and not record.available:
            rejected.append({"part_number": record.part_number,
                             "why": "not currently available"})
            continue
        failures = []
        for constraint in constraints:
            if not constraint.hard:
                continue
            ok, why = constraint.satisfied_by(record)
            if not ok:
                failures.append(why + (f" ({constraint.why})"
                                       if constraint.why else ""))
        if failures:
            rejected.append({"part_number": record.part_number,
                             "why": "; ".join(failures)})
        else:
            feasible.append(record)

    if not feasible:
        binding = _binding_constraint(constraints, rejected)
        return {
            "ok": False, "category": category,
            "reason": (f"no {category} satisfies all constraints. "
                       + (f"The binding one is {binding}: every candidate "
                          "fails it." if binding else "")),
            "rejected": rejected,
            "constraints": [
                {"attribute": c.attribute, "comparator": c.comparator,
                 "value": c.value, "why": c.why} for c in constraints],
            "binding_constraint": binding,
        }

    objectives = objectives or [Objective("unit_cost", "minimize")]
    scored = []
    for record in feasible:
        total = 0.0
        breakdown = {}
        for objective in objectives:
            raw = (record.unit_cost if objective.attribute == "unit_cost"
                   else record.value(objective.attribute))
            if raw is None:
                continue
            normalised = _normalise(objective, raw, feasible)
            breakdown[objective.attribute] = raw
            total += objective.weight * normalised
        scored.append((total, record, breakdown))
    scored.sort(key=lambda row: row[0])

    best_score, best, breakdown = scored[0]
    return {
        "ok": True, "category": category,
        "selected": best.as_dict(),
        "part_number": best.part_number,
        "record": best,
        "score": best_score, "objective_values": breakdown,
        "alternatives": [
            {"part_number": r.part_number, "score": s,
             "unit_cost": r.unit_cost,
             "why_not_chosen": _why_not(objectives, best, r)}
            for s, r, _ in scored[1:4]],
        "rejected": rejected,
        "feasible_count": len(feasible),
        "rationale": _rationale(best, constraints, objectives, scored),
    }


def _normalise(objective: Objective, raw: float,
               feasible: list[Record]) -> float:
    values = []
    for record in feasible:
        value = (record.unit_cost if objective.attribute == "unit_cost"
                 else record.value(objective.attribute))
        if value is not None:
            values.append(value)
    low, high = min(values), max(values)
    if high == low:
        return 0.0
    scaled = (raw - low) / (high - low)
    return scaled if objective.sense == "minimize" else 1.0 - scaled


def _binding_constraint(constraints: list[Constraint],
                        rejected: list[dict[str, str]]) -> str:
    """Which constraint every candidate failed, when there is one."""

    for constraint in constraints:
        marker = f"{constraint.attribute} is"
        if all(marker in row["why"] for row in rejected):
            return (f"{constraint.attribute} {constraint.comparator} "
                    f"{constraint.value:g}")
    return ""


def _why_not(objectives: list[Objective], best: Record,
             other: Record) -> str:
    parts = []
    for objective in objectives:
        a = (best.unit_cost if objective.attribute == "unit_cost"
             else best.value(objective.attribute))
        b = (other.unit_cost if objective.attribute == "unit_cost"
             else other.value(objective.attribute))
        if a is None or b is None or a == b:
            continue
        worse = (b > a) if objective.sense == "minimize" else (b < a)
        if worse:
            parts.append(f"{objective.attribute} {b:g} against {a:g}")
    return "; ".join(parts) or "scored equal but ordered later"


def _rationale(best: Record, constraints: list[Constraint],
               objectives: list[Objective],
               scored: list[tuple[float, Record, dict[str, float]]]) -> str:
    binding = []
    for constraint in constraints:
        actual = best.value(constraint.attribute)
        if actual is None:
            continue
        slack = abs(actual - constraint.value) / max(abs(constraint.value), 1e-9)
        if slack < 0.15:
            binding.append(f"{constraint.attribute} at {actual:g} against "
                           f"{constraint.value:g}")
    text = (f"{best.part_number} is the best of {len(scored)} feasible "
            f"candidate(s) on "
            + ", ".join(f"{o.sense[:3]} {o.attribute}" for o in objectives))
    if binding:
        text += (". Close to the limit on " + "; ".join(binding)
                 + " — a small change in the requirement changes this choice")
    return text


def find(part_number: str) -> Record:
    record = CATALOGUE.get(part_number)
    if record is None:
        raise KeyError(f"no catalogue record {part_number!r}")
    return record


def summary() -> dict[str, Any]:
    from collections import Counter

    counts = Counter(r.category for r in CATALOGUE.values())
    return {"total": len(CATALOGUE), "by_category": dict(counts.most_common()),
            "suppliers": sorted({r.supplier for r in CATALOGUE.values()
                                 if r.supplier})}
