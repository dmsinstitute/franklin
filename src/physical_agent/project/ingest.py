"""Getting parts into the catalogue without writing Python.

Franklin already had half of this and the half it had was good. Two hash-pinned
generators (``generate_aerial_catalogue.py``, ``generate_skf_catalogue.py``)
scrape published manufacturer data into 667 records, each carrying the SHA-256
of the page it came from, and ``generate_partdata.py`` expands ISO/DIN grids
without inventing a single vendor SKU. That is the difficult, careful part and
it is done.

What was missing is the other end. Those records feed Franklin's hardware layer
and never reach the catalogue that :mod:`.components` selects from, which was 26
records hand-written as Python literals. Adding a part meant editing source.

This module closes that:

* :func:`from_grounded` pulls the existing 667 records into the selection
  catalogue, mapping each source kind to the confidence it can support;
* :func:`from_table` imports a CSV or JSON with a declared field mapping, so a
  new supplier is a data file rather than a new scraper;
* both run every record through the same normalisation and the same admission
  check, and **quarantine** anything that cannot support selection rather than
  admitting it with holes.

The admission check is the part that earns its place. A record missing the
attribute a constraint reads is worse than an absent record: absent, the
selector says "no candidate"; present-but-holed, it says "rejected: no
continuous_torque_nm recorded" for every query, and the catalogue slowly fills
with parts that can never be chosen.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .components import CATALOGUE, Attribute, Category, Record

# --------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------- #

#: What each kind of source can support. A published datasheet figure is a
#: manufacturer's claim about a population — `assumed` — unless it is stated as
#: a guaranteed limit, which is `bounded`. Nothing here may claim `tested`:
#: that requires a measurement, and no scraper produces one.
SOURCE_CONFIDENCE: dict[str, str] = {
    "real_component": "assumed",
    "published_limit": "bounded",
    "standard": "bounded",
    "estimated": "assumed",
    "measured": "tested",
    "missing": "unresolved",
}

#: Attribute names whose published figure is a guaranteed limit rather than a
#: typical, and therefore admissible as `bounded`. Standards-derived dimensions
#: and ISO capacities are the clear cases.
GUARANTEED = {
    "bore_diameter_m", "bore_a_m", "bore_b_m",
    "outer_diameter_m", "width_m", "thread_diameter_m",
    "dynamic_capacity_n", "static_capacity_n", "proof_load_n",
    "flange_size_m", "bolt_circle_m", "ratio", "max_voltage_v",
    "max_current_a",
}


# --------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------- #

#: Source spellings to the canonical attribute names the selector reads. This
#: table is why a new supplier does not need a new scraper: the mapping is the
#: only thing that differs between sources, and it is data.
CANONICAL: dict[str, str] = {
    # mass and geometry
    "mass": "mass_kg", "weight_kg": "mass_kg", "weight": "mass_kg",
    "bore": "bore_diameter_m", "bore_m": "bore_diameter_m",
    "bore_a": "bore_a_m", "bore_b": "bore_b_m",
    "bore_mm": "bore_diameter_m", "d": "bore_diameter_m",
    "outer": "outer_diameter_m", "outer_mm": "outer_diameter_m",
    "od": "outer_diameter_m", "outside_diameter_m": "outer_diameter_m",
    "width": "width_m", "width_mm": "width_m", "b": "width_m",
    "length": "length_m", "length_mm": "length_m",
    "shaft_diameter": "shaft_diameter_m", "shaft": "shaft_diameter_m",
    # electrical
    "voltage": "voltage_v", "nominal_voltage_v": "voltage_v",
    "rated_voltage_v": "voltage_v",
    "current": "rated_current_a", "rated_current": "rated_current_a",
    "max_continuous_current_a": "rated_current_a",
    "resistance_ohm": "winding_resistance_ohm",
    "kv_rpm_per_v": "kv_rpm_per_v", "kv": "kv_rpm_per_v",
    "capacity_ah": "capacity_ah", "typical_capacity_ah": "capacity_ah",
    # mechanical
    "holding_torque": "holding_torque_nm",
    "continuous_torque": "continuous_torque_nm",
    "rated_torque": "rated_torque_nm",
    "dynamic_load_rating_n": "dynamic_capacity_n",
    "basic_dynamic_load_rating_n": "dynamic_capacity_n",
    "static_load_rating_n": "static_capacity_n",
    "gear_ratio": "ratio", "reduction": "ratio",
    "backlash": "backlash_rad",
    "backlash_arcmin": "backlash_rad", "backlash_arcsec": "backlash_rad",
    "lost_motion_arcmin": "backlash_rad",
    "max_speed": "max_speed_rpm", "limiting_speed_rpm": "max_speed_rpm",
}

#: Unit suffixes in a source column name, and the factor to SI. Applied only
#: when the canonical name is SI and the source name says otherwise, so a
#: column already in metres is not scaled again.
_SCALE: list[tuple[str, float, str]] = [
    ("_mm", 1e-3, "_m"), ("_g", 1e-3, "_kg"), ("_rpm", 1.0, "_rpm"),
    ("_deg", 0.017453292519943295, "_rad"), ("_kn", 1e3, "_n"),
    # Gearbox backlash is published in arcminutes and arcseconds, never in
    # radians. Without these, 140 reducers carried a lost-motion figure and
    # not one of them could answer a precision query.
    ("_arcmin", 2.908882086657216e-4, "_rad"),
    ("_arcsec", 4.84813681109536e-6, "_rad"),
    ("_mnm", 1e-3, "_nm"), ("_wh", 1.0, "_wh"),
    # Materials are published in GPa and MPa; a modulus imported as 69 Pa
    # instead of 69 GPa makes every deflection nine orders out and still looks
    # like a number.
    ("_gpa", 1e9, "_pa"), ("_mpa", 1e6, "_pa"), ("_kpa", 1e3, "_pa"),
]


def canonical_name(raw: str) -> str:
    """Map a source field name onto the selector's vocabulary."""

    key = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return CANONICAL.get(key, key)


def scale_to_si(raw: str) -> float:
    """The factor converting a column's own units to SI, from its name.

    Read from the *source* column name, never from the canonical target. That
    distinction is the whole correctness of the importer: a column called
    `Mass_g` maps to `mass_kg`, and asking the target for a unit suffix finds
    `_kg` and applies no factor — which imported a 1 kg motor as 1000 kg and a
    6.35 mm shaft as 6.35 m, silently, with no field left to reveal it.
    """

    lowered = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    for suffix, factor, _ in _SCALE:
        if factor != 1.0 and lowered.endswith(suffix):
            return factor
    return 1.0


def normalise(raw: str, value: float, *,
              target: str | None = None) -> tuple[str, float]:
    """Canonical name and SI magnitude for one source field.

    ``target`` is the canonical name when a mapping declares one; the scale is
    read from ``raw``, which is the column carrying the unit.

    A target that *keeps* the source's unit suffix is the author saying "leave
    this in the unit it is published in" — ``accuracy_deg -> accuracy_deg``.
    Converting there while keeping the name is the bug: the value moves, the
    name does not, and everything reading it is out by the factor. Not
    converting is self-consistent either way, and naming the target in SI
    (``modulus_gpa -> modulus_pa``) is how the conversion is asked for.
    """

    name = target or canonical_name(raw)
    factor = scale_to_si(raw)
    if factor != 1.0 and _suffix(name) == _suffix(raw):
        factor = 1.0
    return (name, value * factor)


def _suffix(name: str) -> str:
    lowered = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    for suffix, factor, _ in _SCALE:
        if factor != 1.0 and lowered.endswith(suffix):
            return suffix
    return ""


def _si_suffix(suffix: str) -> str:
    return {"_mm": "_m", "_g": "_kg", "_gpa": "_pa", "_mpa": "_pa",
            "_kpa": "_pa", "_kn": "_n", "_mnm": "_nm",
            "_deg": "_rad"}.get(suffix, "_si")


# --------------------------------------------------------------------- #
# admission
# --------------------------------------------------------------------- #

#: The *minimum* that makes a record usable at all — not the union of
#: everything a query might ask.
#:
#: The distinction cost 560 records to learn. Requiring a load rating on every
#: bearing quarantined the entire SKF import, because that generator
#: deliberately extracts only the boundary dimensions it can cross-check
#: against the imperial columns. A dimension-only bearing is genuinely useful:
#: it answers fit, interference and shaft-diameter questions. It simply cannot
#: answer a load question, and the selector already says so clearly when a load
#: constraint is applied.
REQUIRED: dict[str, tuple[str, ...]] = {
    "motor": ("mass_kg",),
    "gearbox": ("ratio",),
    "bearing": ("bore_diameter_m", "outer_diameter_m", "width_m"),
    "motor_driver": ("max_current_a", "max_voltage_v"),
    "power_supply": ("output_voltage_v", "output_current_a"),
    "encoder": ("resolution_bits", "counts_per_rev"),
    "controller": ("logic_voltage_v", "timers"),
    "fastener": ("thread_diameter_m", "length_m"),
    "material": ("density_kg_m3",),
    # A coupling is selected by the two bores it joins; without both it cannot
    # answer the only question anyone asks of one.
    "coupling": ("bore_a_m", "bore_b_m"),
    "shaft": ("shaft_diameter_m", "length_m"),
    "belt": ("pitch_m", "width_m", "pitch_length_m"),
    "pulley": ("pitch_m", "teeth", "bore_diameter_m"),
    "extrusion": ("section_width_m", "section_height_m"),
    "connector": ("circuits", "rated_current_a"),
    "limit_switch": ("rated_current_a",),
    "cable": ("conductor_area_mm2", "ampacity_a"),
    # A brake is chosen by what it holds with no power applied. Its *dynamic*
    # rating is a different and much smaller number, and confusing the two is
    # how a brake gets specified that cannot hold the pose it was bought for.
    "brake": ("static_holding_torque_nm", "voltage_v"),
    "imu": ("gyro_range_dps", "accel_range_g"),
    "force_torque": ("force_range_n", "torque_range_nm"),
    "compute": ("power_w", "voltage_v"),
    "fuse": ("rated_current_a", "interrupt_rating_a"),
}

#: What extra attributes unlock which kind of query. Reported by :func:`audit`
#: so the catalogue's real coverage is visible: 567 bearings that can be fitted
#: and one that can be loaded is a very different catalogue from 568 bearings.
CAPABILITY: dict[str, dict[str, tuple[str, ...]]] = {
    "bearing": {
        "fit": ("bore_diameter_m", "outer_diameter_m", "width_m"),
        "load": ("dynamic_capacity_n",),
        "speed": ("max_speed_rpm",),
    },
    "motor": {
        "packaging": ("mass_kg", "flange_size_m|bolt_circle_m"),
        "torque": ("continuous_torque_nm",),
        "electrical": ("rated_current_a", "voltage_v"),
    },
    "gearbox": {
        "ratio": ("ratio",),
        "torque": ("rated_torque_nm",),
        "precision": ("backlash_rad",),
    },
    "power_supply": {
        "sizing": ("output_voltage_v", "output_current_a"),
    },
    "coupling": {
        "fit": ("bore_a_m", "bore_b_m"),
        "torque": ("rated_torque_nm",),
        "packaging": ("length_m", "outer_diameter_m", "mass_kg"),
    },
    "shaft": {
        "fit": ("shaft_diameter_m", "length_m"),
        "strength": ("tensile_strength_pa",),
    },
    "belt": {
        "fit": ("pitch_m", "width_m", "pitch_length_m"),
        "load": ("allowable_tension_n",),
    },
    "pulley": {
        "fit": ("pitch_m", "teeth", "bore_diameter_m"),
        "ratio": ("pitch_diameter_m",),
    },
    "extrusion": {
        "fit": ("section_width_m", "section_height_m", "slot_width_m"),
        "stiffness": ("second_moment_cm4", "modulus_pa"),
        "mass": ("mass_per_length_kg_m",),
    },
    "connector": {
        "electrical": ("circuits", "rated_current_a", "max_voltage_v"),
        "wire": ("wire_awg_min", "wire_awg_max"),
    },
    "limit_switch": {
        "electrical": ("rated_current_a", "max_voltage_v"),
        "precision": ("repeatability_m",),
    },
    "cable": {
        "sizing": ("conductor_area_mm2", "ampacity_a"),
        "routing": ("bend_radius_m", "outer_diameter_m"),
    },
    "material": {
        "structural": ("modulus_pa", "density_kg_m3"),
        "printed": ("tensile_strength_z_pa", "glass_transition_c"),
    },
    "encoder": {
        "resolution": ("resolution_bits", "counts_per_rev"),
        "accuracy": ("accuracy_deg",),
    },
    "controller": {
        "logic": ("logic_voltage_v",),
        "axes": ("timers",),
    },
    "brake": {
        "holding": ("static_holding_torque_nm",),
        "electrical": ("voltage_v", "coil_power_w"),
        "packaging": ("mass_kg", "outer_diameter_m", "bore_diameter_m"),
        "response": ("engage_time_s", "release_time_s"),
    },
    "imu": {
        "range": ("gyro_range_dps", "accel_range_g"),
        # Bias instability is what decides how long dead reckoning survives
        # between corrections. Without it an IMU cannot be chosen for state
        # estimation, only for "there is an IMU".
        "drift": ("gyro_bias_instability_deg_hr",),
        "rate": ("output_rate_hz",),
    },
    "force_torque": {
        "range": ("force_range_n", "torque_range_nm"),
        "resolution": ("force_resolution_n",),
        "packaging": ("mass_kg", "outer_diameter_m"),
    },
    "compute": {
        "throughput": ("compute_tops",),
        "power": ("power_w", "voltage_v"),
        "packaging": ("mass_kg", "length_m"),
    },
    "fuse": {
        "rating": ("rated_current_a", "max_voltage_v"),
        # A fuse that cannot interrupt the fault it sees will arc instead of
        # opening, which is worse than no fuse: the design believes it is
        # protected.
        "interrupting": ("interrupt_rating_a",),
    },
}

#: Synonyms that are only unambiguous once the category is known.
#:
#: A global CANONICAL entry cannot express these, and adding one would break
#: more than it fixed. ``rated_torque_nm`` is a motor's continuous rating and
#: *also* the gearbox's own required attribute; folding it into
#: ``continuous_torque_nm`` everywhere would make every gearbox unselectable.
#: The ambiguity is genuinely category-dependent, so the resolution has to be.
#:
#: This mattered more than it looks. Nine real quasi-direct-drive actuators
#: were in the catalogue and invisible to every torque query, because their
#: datasheets say ``rated_torque_nm`` and the selector asked for
#: ``continuous_torque_nm``. Not one of them was missing; the vocabulary was.
CATEGORY_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    "motor": (
        ("rated_torque_nm", "continuous_torque_nm"),
        ("continuous_current_a", "rated_current_a"),
        ("pcd_m", "bolt_circle_m"),
    ),
    "bearing": (
        ("basic_static_load_rating_n", "static_capacity_n"),
        ("basic_dynamic_load_rating_n", "dynamic_capacity_n"),
    ),
    "gearbox": (
        ("pcd_m", "bolt_circle_m"),
    ),
    "motor_driver": (
        ("continuous_current_a", "max_current_a"),
    ),
    # A round part's envelope diameter *is* its outer diameter. The importer
    # records the box as `envelope_diameter_m` for everything that is not a
    # bearing, which is right in general and hides the obvious in these cases.
    "force_torque": (
        ("force_xy_max_n", "force_range_n"),
        ("torque_xy_max_nm", "torque_range_nm"),
        ("envelope_diameter_m", "outer_diameter_m"),
    ),
    "brake": (
        ("envelope_diameter_m", "outer_diameter_m"),
    ),
    "power_supply": (
        ("voltage_v", "output_voltage_v"),
        ("published_discharge_current_a", "output_current_a"),
    ),
}


def apply_category_derivations(category: str,
                              attributes: dict[str, Attribute]) -> None:
    """Compute an attribute the selector needs from ones the datasheet gives.

    Strictly definitional or published-relation only. An absolute encoder's
    counts per revolution *is* two to the resolution in bits — that is what the
    bits mean, not an estimate of them. A pack's continuous current *is* its
    capacity times the discharge rate the manufacturer prints beside it.

    Nothing here may invent a figure that needs a test to know. The temptation
    is to derive a load rating from a bore diameter because it would fill the
    column; a derived number carries the authority of its inputs and none of
    its own, and a bore knows nothing about steel.
    """

    def derive(target: str, value: float, sources: tuple[str, ...],
               how: str) -> None:
        if target in attributes or not all(s in attributes for s in sources):
            return
        rank = {"unresolved": 0, "assumed": 1, "bounded": 2, "tested": 3}
        worst = min(sources, key=lambda s: rank.get(attributes[s].confidence, 0))
        attributes[target] = Attribute(
            value=value,
            confidence=attributes[worst].confidence,
            source=f"derived: {how} [{attributes[worst].source[:80]}]")

    if category == "encoder" and "resolution_bits" in attributes:
        bits = attributes["resolution_bits"].value
        derive("counts_per_rev", float(2 ** int(bits)), ("resolution_bits",),
               "2**resolution_bits, the definition of an absolute count")

    if category == "motor_driver" and "max_series_cells" in attributes:
        # A drive rated "12S" is rated to the pack that many lithium cells make
        # at full charge. 4.2 V/cell is the charge termination voltage of the
        # chemistry, not a guess about this drive.
        derive("max_voltage_v", attributes["max_series_cells"].value * 4.2,
               ("max_series_cells",),
               "max_series_cells * 4.2 V, lithium charge termination")

    if category == "power_supply":
        if ("capacity_ah" in attributes
                and "published_discharge_rate_c" in attributes):
            derive("output_current_a",
                   attributes["capacity_ah"].value
                   * attributes["published_discharge_rate_c"].value,
                   ("capacity_ah", "published_discharge_rate_c"),
                   "capacity_ah * published continuous discharge rate")


def apply_category_aliases(category: str,
                           attributes: dict[str, Attribute]) -> None:
    """Fill a category's canonical name from its published synonym.

    Only fills what is absent: a record that publishes both keeps its own
    figure for each, because a manufacturer distinguishing the two means
    something by it.
    """

    for source, target in CATEGORY_ALIASES.get(category, ()):
        if source in attributes and target not in attributes:
            attributes[target] = attributes[source]


#: Franklin's grounded-record ``kind`` to the selector's ``Category``.
#:
#: A kind absent from this table is *skipped*, not quarantined — the record is
#: well-formed and the selector simply has nowhere to put it. That silence is
#: why the IMUs and force/torque sensors already in the catalogue could never
#: be selected: nothing was wrong with them, and nothing said so.
KIND_TO_CATEGORY: dict[str, Category] = {
    "brushless_motor": "motor", "stepper_motor": "motor",
    "gear_motor": "motor", "servo": "motor",
    "frameless_motor": "motor", "integrated_joint_actuator": "motor",
    "strain_wave_gearset": "gearbox", "planetary_gearhead": "gearbox",
    "cycloidal_reducer": "gearbox",
    "ball_bearing": "bearing", "tapered_roller_bearing": "bearing",
    "angular_contact_bearing": "bearing", "crossed_roller_bearing": "bearing",
    "thrust_bearing": "bearing", "needle_roller_bearing": "bearing",
    "thin_section_bearing": "bearing", "spherical_plain_bearing": "bearing",
    "electronic_speed_controller": "motor_driver", "servo_drive": "motor_driver",
    "battery_cell": "power_supply", "battery_pack": "power_supply",
    "dc_dc_converter": "power_supply",
    "flight_controller": "controller", "encoder": "encoder",
    "ring_encoder": "encoder", "absolute_encoder": "encoder",
    # A humanoid stops being buildable without these, and none of them had a
    # home before now.
    "holding_brake": "brake",
    "imu": "imu",
    "ft_sensor": "force_torque",
    "onboard_computer": "compute",
    "connector": "connector", "wire": "cable", "cable_carrier": "cable",
    "limit_switch": "limit_switch", "structural_material": "material",
    "shaft": "shaft", "coupling": "coupling", "extrusion": "extrusion",
    "belt": "belt", "pulley": "pulley", "fuse": "fuse",
}


@dataclass
class Report:
    """What an import admitted, and what it turned away."""

    source: str
    admitted: list[str] = field(default_factory=list)
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "franklin.ingest.v1",
            "source": self.source,
            "admitted": len(self.admitted), "parts": self.admitted[:40],
            "quarantined": self.quarantined,
            "skipped": self.skipped[:20],
            "replaced": self.replaced,
            "ok": bool(self.admitted),
            "verdict": (
                f"{len(self.admitted)} part(s) admitted"
                + (f", {len(self.quarantined)} quarantined for missing "
                   "attributes" if self.quarantined else "")
                + (f", {len(self.skipped)} skipped" if self.skipped else "")),
            "note": (
                "a quarantined record is not in the catalogue. Admitting one "
                "with holes would make the selector reject it on every query "
                "with a message about a missing attribute, which reads like a "
                "constraint problem and is a data problem."),
        }


def satisfies(record: Record, requirement: str) -> bool:
    """Does one entry of REQUIRED/CAPABILITY hold for this record?

    An entry may name alternatives with ``|``. Two manufacturers can answer the
    same question with different words and both be right: a NEMA stepper
    publishes a square ``flange_size_m``, a frameless torque motor publishes the
    ``bolt_circle_m`` it is mounted on, and "can this be packaged?" is answered
    by either. Insisting on one spelling does not raise the standard, it just
    hides every part that uses the other one.
    """

    return any(record.value(name) is not None
               for name in requirement.split("|"))


def _admit(record: Record, report: Report, *, replace: bool) -> bool:
    required = REQUIRED.get(record.category, ())
    missing = [name for name in required if not satisfies(record, name)]
    if missing:
        report.quarantined.append({
            "part_number": record.part_number,
            "category": record.category,
            "missing": missing,
            "why": (f"a {record.category} is selected against {list(required)}; "
                    f"this record has no {missing}")})
        return False
    if record.part_number in CATALOGUE:
        if not replace:
            report.skipped.append({"part_number": record.part_number,
                                   "why": "already in the catalogue"})
            return False
        report.replaced.append(record.part_number)
    CATALOGUE[record.part_number] = record
    report.admitted.append(record.part_number)
    return True


# --------------------------------------------------------------------- #
# from Franklin's grounded records
# --------------------------------------------------------------------- #


def from_grounded(*, categories: list[str] | None = None,
                  replace: bool = False,
                  workspace: str | None = None) -> dict[str, Any]:
    """Import the hash-pinned grounded records into the selection catalogue.

    These already carry the SHA-256 of the manufacturer page they came from,
    which is the strongest provenance in the system — so the import preserves
    the citation rather than flattening it to a source name.
    """

    from ..hardware.grounded_catalogue import load_grounded_components

    report = Report(source="grounded catalogue")
    wanted = set(categories or [])

    for payload in load_grounded_components(workspace):
        kind = payload.get("kind") or ""
        category = KIND_TO_CATEGORY.get(kind)
        if category is None:
            report.skipped.append({"part_number": payload.get("component_id",
                                                              "?"),
                                   "why": f"no selector category for {kind!r}"})
            continue
        if wanted and category not in wanted:
            continue

        provenance = payload.get("provenance") or {}
        status = payload.get("status") or "real_component"
        base = SOURCE_CONFIDENCE.get(status, "assumed")
        citation = provenance.get("content_hash", "")
        source = (provenance.get("record_source", "")[:160]
                  or "Franklin grounded catalogue")

        attributes: dict[str, Attribute] = {}

        def put(
            raw: str,
            value: Any,
            *,
            target: dict[str, Attribute] = attributes,
            confidence: str = base,
            source_text: str = source,
            citation_hash: str = citation,
        ) -> None:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return
            name, magnitude = normalise(raw, float(value))
            target[name] = Attribute(
                value=magnitude, confidence=(
                    "bounded" if name in GUARANTEED and confidence != "unresolved"
                    else confidence),
                source=(
                    f"{source_text} [{citation_hash[:12]}]"
                    if citation_hash
                    else source_text
                ),
            )

        if payload.get("mass_kg") is not None:
            put("mass_kg", payload["mass_kg"])
        for key, value in (payload.get("performance") or {}).items():
            put(key, value)
        box = payload.get("bounding_box_m") or []
        if len(box) == 3:
            if category == "bearing":
                # A bearing's envelope is [outer, outer, width]; recording the
                # largest as a "length" loses both dimensions that matter.
                put("outer_diameter_m", max(box[0], box[1]))
                put("width_m", min(box))
            else:
                put("length_m", max(box))
                put("envelope_diameter_m", max(box[0], box[1]))
        for interface in payload.get("interfaces") or []:
            for key, value in (interface.get("parameters") or {}).items():
                put(key, value)
        apply_category_aliases(category, attributes)
        apply_category_derivations(category, attributes)

        record = Record(
            part_number=payload.get("part_number")
            or payload.get("component_id", "?"),
            category=category,
            manufacturer=payload.get("manufacturer") or "unknown",
            description=f"{kind} from the grounded catalogue",
            attributes=attributes,
            unit_cost=0.0,
            supplier="",
            datasheet=(payload.get("source_urls") or [""])[0],
            # A commodity specified by a standard is buyable by that
            # specification — AWG10 silicone wire is orderable from anyone. A
            # `estimated` row is not: it is a size that exists with ratings
            # nobody published, and it must not reach a purchase order.
            available=status in {"real_component", "standard",
                                 "published_limit", "measured"},
            note=((payload.get("uncertainty") or {}).get("notes") or "")[:300])
        _admit(record, report, replace=replace)

    return report.as_dict()


# --------------------------------------------------------------------- #
# from a table
# --------------------------------------------------------------------- #


@dataclass
class Mapping:
    """How one supplier's columns map onto the catalogue's fields.

    This is the whole vendor-agnostic mechanism. A new supplier needs a mapping
    and a file, not a new scraper — and the mapping is small enough to be
    reviewed, which a scraper is not.
    """

    category: Category
    part_number: str
    manufacturer: str = ""
    description: str = ""
    unit_cost: str = ""
    supplier: str = ""
    lead_time_days: str = ""
    datasheet: str = ""
    #: Source column -> canonical attribute. Omitted columns are ignored.
    attributes: dict[str, str] = field(default_factory=dict)
    #: Confidence for every imported attribute unless GUARANTEED says otherwise.
    confidence: str = "assumed"
    #: Columns whose published value is a guaranteed limit for this supplier.
    guaranteed: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Mapping:
        """Build a mapping, ignoring underscore-prefixed annotations.

        The generated template carries `_required`, `_optional` and `_note` to
        explain itself. Rejecting them means the template this tool prints
        cannot be filled in and fed back to it, which is the one workflow it
        exists for.
        """

        fields = {
            k: v
            for k, v in payload.items()
            if not k.startswith("_") and k != "schema"
        }
        unknown = set(fields) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"unknown mapping field(s) {sorted(unknown)}; a mapping may "
                f"declare {sorted(cls.__dataclass_fields__)}. Prefix a key "
                "with `_` to annotate without it being read.")
        fields["guaranteed"] = tuple(fields.get("guaranteed", ()))
        return cls(**fields)


def from_table(path: Any, mapping: Mapping, *,
               replace: bool = False) -> dict[str, Any]:
    """Import parts from a CSV or JSON file under a declared mapping."""

    target = Path(path)
    report = Report(source=str(target))
    if not target.is_file():
        report.skipped.append({"part_number": "-",
                               "why": f"{target} does not exist"})
        return report.as_dict()

    rows = _rows(target)
    for row in rows:
        part_number = str(row.get(mapping.part_number, "")).strip()
        if not part_number:
            report.skipped.append({"part_number": "-",
                                   "why": (f"no value in the "
                                           f"{mapping.part_number!r} column, "
                                           "so this row names no part")})
            continue

        attributes: dict[str, Attribute] = {}
        for column, canonical in mapping.attributes.items():
            raw = row.get(column)
            number = _number(raw)
            if number is None:
                continue
            # Scale from the column's name, name it from the mapping.
            name, magnitude = normalise(column, number, target=canonical)
            guaranteed = (name in GUARANTEED
                          or column in mapping.guaranteed)
            attributes[name] = Attribute(
                value=magnitude,
                confidence="bounded" if guaranteed else mapping.confidence,
                source=f"{target.name}:{column}")

        record = Record(
            part_number=part_number,
            category=mapping.category,
            manufacturer=str(row.get(mapping.manufacturer, "")).strip()
            or "unknown",
            description=str(row.get(mapping.description, "")).strip(),
            attributes=attributes,
            unit_cost=_number(row.get(mapping.unit_cost)) or 0.0,
            supplier=str(row.get(mapping.supplier, "")).strip(),
            lead_time_days=int(_number(row.get(mapping.lead_time_days)) or 0),
            datasheet=str(row.get(mapping.datasheet, "")).strip(),
            note=f"imported from {target.name}")
        _admit(record, report, replace=replace)

    return report.as_dict()


def _rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        return payload if isinstance(payload, list) else [payload]
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()
                if line.strip()]
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


# --------------------------------------------------------------------- #
# auditing what is in the catalogue
# --------------------------------------------------------------------- #


#: Where declarative supplier tables live. Each `<name>.mapping.json` is paired
#: with a `<name>.csv` / `.json` / `.jsonl` beside it.
TABLES_DIR = (Path(__file__).resolve().parents[3]
              / "components" / "catalogue" / "tables")


def load_tables(directory: Any = None, *,
                replace: bool = False) -> dict[str, Any]:
    """Import every declared supplier table in a directory.

    Discovery is by the mapping file, not the data file: a CSV with no mapping
    is somebody's spreadsheet, and guessing its columns is how a catalogue
    acquires a part whose bore is actually its price.
    """

    root = Path(directory or TABLES_DIR)
    if not root.is_dir():
        return {"ok": True, "imported": [], "total": len(CATALOGUE),
                "note": f"no table directory at {root}"}

    reports = []
    for mapping_path in sorted(root.glob("*.mapping.json")):
        stem = mapping_path.name[:-len(".mapping.json")]
        data = next((root / f"{stem}{suffix}"
                     for suffix in (".csv", ".json", ".jsonl")
                     if (root / f"{stem}{suffix}").is_file()), None)
        if data is None:
            reports.append({"source": stem, "ok": False,
                            "verdict": ("a mapping with no data file beside "
                                        "it")})
            continue
        try:
            mapping = Mapping.from_dict(json.loads(mapping_path.read_text()))
        except (ValueError, json.JSONDecodeError) as error:
            reports.append({"source": stem, "ok": False,
                            "verdict": f"unusable mapping: {error}"})
            continue
        reports.append(from_table(data, mapping, replace=replace))

    return {
        "ok": all(r.get("ok", False) for r in reports) if reports else True,
        "imported": reports, "total": len(CATALOGUE),
        "verdict": (f"{len(reports)} table(s); catalogue holds "
                    f"{len(CATALOGUE)} part(s)"),
    }


_BOOTSTRAPPED = False


def bootstrap(*, grounded: bool = True, tables: bool = True) -> dict[str, Any]:
    """Populate the catalogue once, idempotently.

    Called by the agent surface and the reference project so a fresh process
    has the full catalogue without every caller remembering to import it.
    """

    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return {"ok": True, "already": True, "total": len(CATALOGUE)}
    result: dict[str, Any] = {"ok": True, "total": 0}
    if grounded:
        result["grounded"] = from_grounded()
    if tables:
        result["tables"] = load_tables()
    result["total"] = len(CATALOGUE)
    _BOOTSTRAPPED = True
    return result


def audit(*, for_confidence: str = "bounded") -> dict[str, Any]:
    """Which catalogued parts can support a claim at this confidence.

    The question that matters before committing to a part, asked across the
    whole catalogue: a design that needs a bounded torque claim can only use
    the parts whose torque figure is a guaranteed limit, and that is usually
    far fewer than the catalogue suggests.
    """

    from .model import CONFIDENCE_RANK

    wanted = CONFIDENCE_RANK.get(for_confidence, 0)
    rows = []
    for record in sorted(CATALOGUE.values(), key=lambda r: r.part_number):
        required = REQUIRED.get(record.category, ())
        weak = [name for name in required
                if max((CONFIDENCE_RANK.get(record.confidence(alternative), 0)
                        for alternative in name.split("|")), default=0) < wanted]
        rows.append({
            "part_number": record.part_number, "category": record.category,
            "adequate": not weak, "weak_attributes": weak,
            "priced": record.unit_cost > 0,
            "sourced": bool(record.supplier)})

    coverage: dict[str, dict[str, int]] = {}
    for category, capabilities in CAPABILITY.items():
        members = [r for r in CATALOGUE.values() if r.category == category]
        coverage[category] = {"records": len(members)}
        for capability, needed in capabilities.items():
            coverage[category][capability] = sum(
                1 for r in members
                if all(satisfies(r, n) for n in needed))

    adequate = [r for r in rows if r["adequate"]]
    unpriced = [r for r in rows if not r["priced"]]
    return {
        "schema": "franklin.catalogue_audit.v1",
        "total": len(rows),
        "adequate_for": for_confidence,
        "adequate": len(adequate),
        "capability_coverage": coverage,
        "rows": [r for r in rows if not r["adequate"]][:30],
        "unpriced": len(unpriced),
        "verdict": (
            f"{len(adequate)} of {len(rows)} catalogued part(s) can support a "
            f"{for_confidence!r} claim"
            + (f"; {len(unpriced)} have no price and cannot enter a cost "
               "rollup" if unpriced else "")),
    }


def summary() -> dict[str, Any]:
    from collections import Counter

    counts = Counter(r.category for r in CATALOGUE.values())
    priced = sum(1 for r in CATALOGUE.values() if r.unit_cost > 0)
    return {
        "total": len(CATALOGUE),
        "by_category": dict(counts.most_common()),
        "priced": priced,
        "unpriced": len(CATALOGUE) - priced,
        "sources": sorted({(r.datasheet.split("/")[2]
                            if r.datasheet.startswith("http") else
                            (r.datasheet or "hand-entered"))
                           for r in CATALOGUE.values()})[:10],
    }
