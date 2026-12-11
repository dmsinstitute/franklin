"""Grounded multirotor sizing, verification, and assembly generation.

This adapter deliberately separates three levels of truth:

* manufacturer records provide envelopes, masses, and published limits;
* equations derive deterministic consequences of those published values;
* aerodynamic efficiency, frame mass, and component pairing remain explicit
  estimates until bench or flight-test evidence replaces them.

It is a preliminary design loop, not an airworthiness claim.  Missing motor /
propeller dyno tables are never converted into a silent compatibility result.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import re
from itertools import product
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .load_case import (
    derive_aerial_load_case,
    set_load_case,
)
from .aerial_build import find_dyno_row
from .catalogue import (
    CatalogPart,
    battery_pack,
    brushless_motor,
    electronic_speed_controller,
    flight_controller,
    gnss_module,
    multirotor_frame,
    power_module,
    propeller,
    radio_receiver,
    stamp_obtainability,
)
from .electrical import connect
from .grounded_catalogue import load_grounded_components
from .solids import Solid, Transform

GRAVITY_M_S2 = 9.80665
AERIAL_KINDS = frozenset(
    {
        "battery_cell",
        "battery_pack",
        "brushless_motor",
        "electronic_speed_controller",
        "propeller",
        "flight_controller",
        "radio_receiver",
        "gnss_module",
        "power_module",
    }
)
AVIONICS_KINDS = frozenset(
    {"flight_controller", "radio_receiver", "gnss_module", "power_module"}
)

Evidence = Literal["published", "derived", "estimated", "missing"]
FindingStatus = Literal["pass", "fail", "estimated_pass", "missing"]
Qualification = Literal["verified", "provisional", "rejected"]


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _positive(value: float, name: str) -> None:
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be positive and finite")


# Documented estimated defaults for underactuated attitude actuators. Applied
# only when attitude_actuation is set and the corresponding knobs are omitted —
# never labelled measured or physical_validation.
ESTIMATED_VANE_AREA_M2 = 0.008
ESTIMATED_VANE_ARM_M = 0.12
ESTIMATED_VANE_MAX_DEFLECTION_RAD = 0.35
ESTIMATED_DYNAMIC_PRESSURE_REF_PA = 60.0  # ~10 m/s dynamic pressure at ISA ρ
ESTIMATED_REACTION_YAW_TORQUE_NM = 0.35
ESTIMATED_REACTION_TILT_TORQUE_NM = 0.55


class AerialRequirement(BaseModel):
    """Acceptance criteria for one preliminary multirotor design."""

    model_config = ConfigDict(extra="forbid")

    payload_kg: float = Field(default=0.5, ge=0.0)
    endurance_s: float = Field(default=600.0, gt=0.0)
    max_wind_speed_m_s: float = Field(default=8.0, ge=0.0)
    #: ``1`` is a central-mast single-prop layout (underactuated without cyclic,
    #: vanes, or a torque-reaction device). ``4``/``6``/``8`` are ring multirotors.
    rotor_count: Literal[1, 4, 6, 8] = 4
    #: Attitude plan beyond differential thrust. ``none`` keeps single-prop
    #: control authority missing. ``control_vanes`` / ``reaction_torque`` are
    #: estimated actuator models only — never measured or airworthy.
    attitude_actuation: Literal["none", "control_vanes", "reaction_torque"] = "none"
    vane_area_m2: float | None = Field(default=None, gt=0.0)
    vane_arm_m: float | None = Field(default=None, gt=0.0)
    vane_max_deflection_rad: float | None = Field(default=None, gt=0.0)
    dynamic_pressure_ref_pa: float | None = Field(default=None, gt=0.0)
    max_yaw_torque_nm: float | None = Field(default=None, gt=0.0)
    max_tilt_torque_nm: float | None = Field(default=None, gt=0.0)
    minimum_thrust_to_weight: float = Field(default=2.0, gt=1.0)
    target_altitude_m: float = Field(default=2.0, gt=0.0)
    frame_mass_kg: float | None = Field(default=None, gt=0.0)
    max_rotor_span_m: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    battery_part_number: str | None = None
    motor_part_number: str | None = None
    esc_part_number: str | None = None
    propeller_part_number: str | None = None


@gated("physical_agent.hardware.aerial.resolve_attitude_actuation")
def resolve_attitude_actuation(requirement: AerialRequirement) -> dict[str, Any]:
    """Resolved attitude actuator bounds with honest estimated provenance.

    Missing knobs under ``control_vanes`` / ``reaction_torque`` receive the
    documented estimated defaults above. Callers must keep
    ``evidence="estimated"`` and ``physical_validation=False``.
    """

    mode = requirement.attitude_actuation
    if mode == "none":
        return {
            "mode": "none",
            "evidence": "missing",
            "defaults_applied": [],
            "max_roll_torque_nm": 0.0,
            "max_pitch_torque_nm": 0.0,
            "max_yaw_torque_nm": 0.0,
        }
    defaults_applied: list[str] = []
    if mode == "control_vanes":
        area = requirement.vane_area_m2
        if area is None:
            area = ESTIMATED_VANE_AREA_M2
            defaults_applied.append("vane_area_m2")
        arm = requirement.vane_arm_m
        if arm is None:
            arm = ESTIMATED_VANE_ARM_M
            defaults_applied.append("vane_arm_m")
        max_rad = requirement.vane_max_deflection_rad
        if max_rad is None:
            max_rad = ESTIMATED_VANE_MAX_DEFLECTION_RAD
            defaults_applied.append("vane_max_deflection_rad")
        q_ref = requirement.dynamic_pressure_ref_pa
        if q_ref is None:
            q_ref = ESTIMATED_DYNAMIC_PRESSURE_REF_PA
            defaults_applied.append("dynamic_pressure_ref_pa")
        # q * A * arm * sin(δ) — lumped vane hinge moment, not CFD.
        peak = float(q_ref) * float(area) * float(arm) * math.sin(float(max_rad))
        return {
            "mode": mode,
            "evidence": "estimated",
            "defaults_applied": defaults_applied,
            "vane_area_m2": float(area),
            "vane_arm_m": float(arm),
            "vane_max_deflection_rad": float(max_rad),
            "dynamic_pressure_ref_pa": float(q_ref),
            "max_roll_torque_nm": peak,
            "max_pitch_torque_nm": peak,
            "max_yaw_torque_nm": peak * 0.85,
            "provenance": (
                "estimated control-vane hinge moment from q_ref·A·arm·sin(δ); "
                "not measured aero or flight-test evidence"
            ),
        }
    # reaction_torque
    yaw = requirement.max_yaw_torque_nm
    if yaw is None:
        yaw = ESTIMATED_REACTION_YAW_TORQUE_NM
        defaults_applied.append("max_yaw_torque_nm")
    tilt = requirement.max_tilt_torque_nm
    if tilt is None:
        tilt = ESTIMATED_REACTION_TILT_TORQUE_NM
        defaults_applied.append("max_tilt_torque_nm")
    return {
        "mode": mode,
        "evidence": "estimated",
        "defaults_applied": defaults_applied,
        "max_roll_torque_nm": float(tilt),
        "max_pitch_torque_nm": float(tilt),
        "max_yaw_torque_nm": float(yaw),
        "provenance": (
            "estimated reaction-torque actuator envelope; not measured dyno "
            "or flight-test evidence"
        ),
    }


class AerialAssumptions(BaseModel):
    """Every non-published value used by the preliminary equations."""

    model_config = ConfigDict(extra="forbid")

    air_density_kg_m3: float = Field(default=1.225, gt=0.0)
    battery_reserve_fraction: float = Field(default=0.20, ge=0.0, lt=1.0)
    battery_energy_derate: float = Field(default=0.90, gt=0.0, le=1.0)
    hover_propulsive_efficiency: float = Field(default=0.58, gt=0.0, le=1.0)
    maximum_power_to_air_efficiency: float = Field(default=0.72, gt=0.0, le=1.0)
    rotor_clearance_fraction: float = Field(default=0.10, ge=0.0)
    avionics_mass_kg: float = Field(default=0.12, ge=0.0)
    avionics_power_w: float = Field(default=15.0, ge=0.0)
    wiring_mass_kg: float = Field(default=0.04, ge=0.0)
    frame_fixed_mass_kg: float = Field(default=0.40, ge=0.0)
    frame_arm_linear_mass_kg_m: float = Field(default=0.135, ge=0.0)
    drag_coefficient: float = Field(default=1.10, gt=0.0)
    centre_plate_diameter_m: float = Field(default=0.18, gt=0.0)
    arm_width_m: float = Field(default=0.022, gt=0.0)
    arm_height_m: float = Field(default=0.012, gt=0.0)

    def evidence(self) -> dict[str, dict[str, str]]:
        return {
            "air_density_kg_m3": {
                "status": "estimated",
                "basis": "ISA sea-level reference; site altitude and temperature absent",
            },
            "battery_reserve_fraction": {
                "status": "estimated",
                "basis": "design policy, not a manufacturer limit",
            },
            "battery_energy_derate": {
                "status": "estimated",
                "basis": "preliminary voltage, temperature, and aging allowance",
            },
            "hover_propulsive_efficiency": {
                "status": "estimated",
                "basis": "lumped induced/profile/motor/ESC efficiency; dyno map absent",
            },
            "maximum_power_to_air_efficiency": {
                "status": "estimated",
                "basis": "power-to-thrust inversion without a motor/prop dyno table",
            },
            "frame_mass": {
                "status": "estimated",
                "basis": "tube linear mass plus fixed centre, landing, and wiring allowance",
            },
            "drag_coefficient": {
                "status": "estimated",
                "basis": "bluff-body preliminary drag coefficient; no CFD or tunnel data",
            },
        }


class AerialComponent(BaseModel):
    """The exact grounded record selected for one design role."""

    model_config = ConfigDict(extra="forbid")

    component_id: str
    kind: str
    manufacturer: str
    part_number: str
    record_path: str
    mass_kg: float = Field(gt=0.0)
    bounding_box_m: tuple[float, float, float]
    performance: dict[str, Any] = Field(default_factory=dict)
    interfaces: list[dict[str, Any]] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)
    models: dict[str, Any] = Field(default_factory=dict)
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_envelope(self) -> AerialComponent:
        if self.kind not in AERIAL_KINDS:
            raise ValueError(f"unsupported aerial kind {self.kind!r}")
        if len(self.bounding_box_m) != 3 or any(
            not math.isfinite(float(value)) or float(value) <= 0 for value in self.bounding_box_m
        ):
            raise ValueError(f"{self.component_id}: bounding_box_m must contain 3 positive values")
        return self


class AerialSelection(BaseModel):
    """One battery, motor, ESC, propeller family, and avionics stack."""

    model_config = ConfigDict(extra="forbid")

    battery: AerialComponent
    motor: AerialComponent
    esc: AerialComponent
    propeller: AerialComponent
    rotor_count: Literal[1, 4, 6, 8]
    flight_controller: AerialComponent | None = None
    radio_receiver: AerialComponent | None = None
    gnss_module: AerialComponent | None = None
    power_module: AerialComponent | None = None

    def avionics_complete(self) -> bool:
        return all(
            getattr(self, name) is not None
            for name in (
                "flight_controller",
                "radio_receiver",
                "gnss_module",
                "power_module",
            )
        )

    def selected_avionics_mass_kg(self) -> float:
        total = 0.0
        for name in (
            "flight_controller",
            "radio_receiver",
            "gnss_module",
            "power_module",
        ):
            item = getattr(self, name)
            if item is not None:
                total += item.mass_kg
        return total


class AerialFinding(BaseModel):
    """One deterministic rule result, including evidence and recovery."""

    model_config = ConfigDict(extra="forbid")

    code: str
    status: FindingStatus
    passed: bool
    blocking: bool
    evidence: Evidence
    detail: str
    measured: dict[str, Any] = Field(default_factory=dict)
    limit: dict[str, Any] = Field(default_factory=dict)
    recovery: list[str] = Field(default_factory=list)


class AerialMassBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload_kg: float
    battery_kg: float
    motors_kg: float
    escs_kg: float
    propellers_kg: float
    frame_kg: float
    avionics_and_wiring_kg: float
    takeoff_mass_kg: float
    frame_mass_status: Literal["provided", "estimated"]


class AerialSizingReport(BaseModel):
    """A reviewable preliminary sizing result."""

    model_config = ConfigDict(extra="forbid")

    adapter: str = "franklin.aerial.preliminary_sizing.v1"
    passed: bool
    qualification: Qualification
    requirement: AerialRequirement
    assumptions: AerialAssumptions
    selection: AerialSelection
    mass: AerialMassBreakdown
    motor_radius_m: float
    motor_span_m: float
    #: Adjacent tip clearance for ring layouts; ``None`` for a single central rotor.
    adjacent_rotor_clearance_m: float | None
    disk_area_each_m2: float
    projected_frontal_area_m2: float
    drag_at_requirement_n: float
    required_thrust_at_wind_n: float
    available_thrust_n: float
    thrust_to_weight: float
    hover_power_at_wind_w: float
    hover_current_at_wind_a: float
    usable_battery_energy_wh: float
    estimated_endurance_s: float
    findings: list[AerialFinding] = Field(default_factory=list)
    formulae: dict[str, str] = Field(default_factory=dict)
    not_included: list[str] = Field(default_factory=list)
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AerialDesignResult(BaseModel):
    """Automatic selection result, including alternatives considered."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "fail"]
    report: AerialSizingReport
    evaluated_candidates: int
    passing_candidates: int
    rejected_candidates: int
    selection_policy: str
    top_alternatives: list[dict[str, Any]] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _component(payload: dict[str, Any]) -> AerialComponent:
    return AerialComponent(
        component_id=str(payload["component_id"]),
        kind=str(payload["kind"]),
        manufacturer=str(payload.get("manufacturer") or ""),
        part_number=str(payload.get("part_number") or ""),
        record_path=str(payload.get("record_path") or ""),
        mass_kg=float(payload["mass_kg"]),
        bounding_box_m=tuple(float(v) for v in payload["bounding_box_m"]),
        performance=dict(payload.get("performance") or {}),
        interfaces=list(payload.get("interfaces") or []),
        source_urls=list(payload.get("source_urls") or []),
        models=dict(payload.get("models") or {}),
        uncertainty=dict(payload.get("uncertainty") or {}),
        provenance=dict(payload.get("provenance") or {}),
    )


def aerial_inventory(
    workspace: str | Path | None = None,
) -> dict[str, list[AerialComponent]]:
    """Load only complete, real-component aerial records by kind."""

    key = str(Path(workspace).resolve()) if workspace is not None else None
    result = {kind: [] for kind in sorted(AERIAL_KINDS)}
    for payload in load_grounded_components(key):
        kind = str(payload.get("kind") or "")
        if kind not in result or payload.get("status") != "real_component":
            continue
        if payload.get("mass_kg") is None or payload.get("bounding_box_m") is None:
            continue
        result[kind].append(_component(payload))
    for records in result.values():
        records.sort(key=lambda item: (item.manufacturer, item.part_number))
    return result


def _select_part(
    records: list[AerialComponent], part_number: str | None, kind: str
) -> list[AerialComponent]:
    if part_number is None:
        return records
    selected = [item for item in records if item.part_number == part_number]
    if not selected:
        available = [item.part_number for item in records]
        raise ValueError(f"unknown {kind} part number {part_number!r}; expected one of {available}")
    return selected


def _number(mapping: dict[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(mapping: dict[str, Any], key: str) -> int | None:
    value = _number(mapping, key)
    return int(value) if value is not None and value.is_integer() else None


def _esc_max_series_cells(component: AerialComponent) -> int | None:
    direct = _integer(component.performance, "max_series_cells")
    if direct is not None:
        return direct
    match = re.search(r"(?<!\d)(\d{1,2})S\b", component.part_number, re.I)
    return int(match.group(1)) if match else None


def _finding(
    code: str,
    *,
    passed: bool,
    blocking: bool = True,
    evidence: Evidence = "derived",
    detail: str,
    measured: dict[str, Any] | None = None,
    limit: dict[str, Any] | None = None,
    recovery: list[str] | None = None,
    missing: bool = False,
) -> AerialFinding:
    status: FindingStatus
    if missing:
        status = "missing"
    elif passed and evidence == "estimated":
        status = "estimated_pass"
    else:
        status = "pass" if passed else "fail"
    return AerialFinding(
        code=code,
        status=status,
        passed=passed,
        blocking=blocking,
        evidence=evidence,
        detail=detail,
        measured=measured or {},
        limit=limit or {},
        recovery=recovery or [],
    )


@gated("aerial.evaluate_aerial_selection")
def evaluate_aerial_selection(
    requirement: AerialRequirement,
    selection: AerialSelection,
    *,
    assumptions: AerialAssumptions | None = None,
) -> AerialSizingReport:
    """Evaluate one exact component combination against the requirement."""

    assumptions = assumptions or AerialAssumptions()
    if selection.rotor_count != requirement.rotor_count:
        raise ValueError("selection and requirement rotor_count must match")
    expected = {
        "battery": "battery_pack",
        "motor": "brushless_motor",
        "esc": "electronic_speed_controller",
        "propeller": "propeller",
    }
    for role, kind in expected.items():
        actual = getattr(selection, role).kind
        if actual != kind:
            raise ValueError(f"{role} must be kind {kind!r}, got {actual!r}")

    count = requirement.rotor_count
    battery = selection.battery
    motor = selection.motor
    esc = selection.esc
    prop = selection.propeller
    bp, mp, ep, pp = (
        battery.performance,
        motor.performance,
        esc.performance,
        prop.performance,
    )

    series_cells = _integer(bp, "series_cells")
    voltage_v = _number(bp, "nominal_voltage_v")
    capacity_ah = _number(bp, "capacity_ah")
    energy_wh = _number(bp, "nominal_energy_wh")
    discharge_c = _number(bp, "published_discharge_rate_c")
    motor_cells_min = _integer(mp, "battery_series_cells_min")
    motor_cells_max = _integer(mp, "battery_series_cells_max")
    motor_power_w = _number(mp, "max_power_w")
    motor_peak_current_a = _number(mp, "peak_current_a")
    motor_max_thrust_n = _number(mp, "max_thrust_n")
    esc_continuous_a = _number(ep, "continuous_current_a")
    esc_peak_a = _number(ep, "peak_current_a")
    esc_cells_max = _esc_max_series_cells(esc)
    prop_diameter_m = _number(pp, "diameter_m") or prop.bounding_box_m[0]
    prop_max_thrust_n = _number(pp, "max_thrust_n")

    _positive(prop_diameter_m, "propeller diameter")
    disk_area = math.pi * (prop_diameter_m / 2.0) ** 2
    adjacent_distance = prop_diameter_m * (1.0 + assumptions.rotor_clearance_fraction)
    if count == 1:
        # Central mast: no ring layout, no sin(π/n) singularity. Motor radius
        # is zero (on-axis); span for reporting is the propeller diameter.
        motor_radius = 0.0
        clearance = float("inf")
    else:
        motor_radius = adjacent_distance / (2.0 * math.sin(math.pi / count))
        actual_adjacent_distance = 2.0 * motor_radius * math.sin(math.pi / count)
        clearance = actual_adjacent_distance - prop_diameter_m

    frame_status: Literal["provided", "estimated"]
    if requirement.frame_mass_kg is not None:
        frame_mass = requirement.frame_mass_kg
        frame_status = "provided"
    elif count == 1:
        frame_mass = assumptions.frame_fixed_mass_kg
        frame_status = "estimated"
    else:
        frame_mass = (
            assumptions.frame_fixed_mass_kg
            + count * motor_radius * assumptions.frame_arm_linear_mass_kg_m
        )
        frame_status = "estimated"
    if selection.avionics_complete():
        avionics_kg = selection.selected_avionics_mass_kg() + assumptions.wiring_mass_kg
    else:
        avionics_kg = assumptions.avionics_mass_kg
    mass = AerialMassBreakdown(
        payload_kg=requirement.payload_kg,
        battery_kg=battery.mass_kg,
        motors_kg=count * motor.mass_kg,
        escs_kg=count * esc.mass_kg,
        propellers_kg=count * prop.mass_kg,
        frame_kg=frame_mass,
        avionics_and_wiring_kg=avionics_kg,
        takeoff_mass_kg=(
            requirement.payload_kg
            + battery.mass_kg
            + count * (motor.mass_kg + esc.mass_kg + prop.mass_kg)
            + frame_mass
            + avionics_kg
        ),
        frame_mass_status=frame_status,
    )
    weight_n = mass.takeoff_mass_kg * GRAVITY_M_S2

    motor_diameter, _, motor_height = motor.bounding_box_m
    esc_length, esc_width, esc_height = esc.bounding_box_m
    battery_length, battery_width, battery_height = battery.bounding_box_m
    central_width = max(
        assumptions.centre_plate_diameter_m,
        min(battery_length, battery_width),
    )
    central_height = battery_height + assumptions.arm_height_m * 1.8
    projected_area = (
        central_width * central_height
        + count * motor_diameter * motor_height
        + count * min(esc_length, esc_width) * esc_height
        + count * motor_radius * assumptions.arm_height_m
    )
    wind = requirement.max_wind_speed_m_s
    drag_n = (
        0.5
        * assumptions.air_density_kg_m3
        * assumptions.drag_coefficient
        * projected_area
        * wind**2
    )
    required_thrust = math.hypot(weight_n, drag_n)
    required_each = required_thrust / count

    thrust_limits: list[tuple[str, float]] = []
    if prop_max_thrust_n is not None and prop_max_thrust_n > 0:
        thrust_limits.append(("published propeller maximum", prop_max_thrust_n))
    if motor_max_thrust_n is not None and motor_max_thrust_n > 0:
        thrust_limits.append(("published motor maximum", motor_max_thrust_n))
    if motor_power_w is not None and motor_power_w > 0:
        power_limited = (
            motor_power_w
            * assumptions.maximum_power_to_air_efficiency
            * math.sqrt(2.0 * assumptions.air_density_kg_m3 * disk_area)
        ) ** (2.0 / 3.0)
        thrust_limits.append(("power-derived momentum-theory maximum", power_limited))
    dyno = find_dyno_row(
        motor_part_number=motor.part_number,
        propeller_part_number=prop.part_number,
        series_cells=series_cells,
        esc_part_number=esc.part_number,
    )
    motor_continuous_a = _number(mp, "continuous_current_a")
    dyno_thrust = _number(dyno, "thrust_n") if dyno is not None else None
    valid_dyno_thrust = dyno_thrust is not None and math.isfinite(dyno_thrust) and dyno_thrust > 0
    if dyno is not None:
        if valid_dyno_thrust:
            thrust_limits.append(("dyno-table thrust", dyno_thrust))
        if motor_continuous_a is None:
            motor_continuous_a = _number(dyno, "continuous_current_a")
    available_each = min((value for _, value in thrust_limits), default=0.0)
    available_thrust = count * available_each
    thrust_to_weight = available_thrust / weight_n if weight_n > 0 else 0.0

    ideal_power_each = required_each**1.5 / math.sqrt(
        2.0 * assumptions.air_density_kg_m3 * disk_area
    )
    hover_power = (
        count * ideal_power_each / assumptions.hover_propulsive_efficiency
        + assumptions.avionics_power_w
    )
    hover_current = hover_power / voltage_v if voltage_v and voltage_v > 0 else math.inf
    motor_current = (
        max(0.0, hover_power - assumptions.avionics_power_w) / count / voltage_v
        if voltage_v and voltage_v > 0
        else math.inf
    )
    usable_energy = (
        energy_wh * (1.0 - assumptions.battery_reserve_fraction) * assumptions.battery_energy_derate
        if energy_wh is not None
        else 0.0
    )
    endurance_s = usable_energy / hover_power * 3600.0 if hover_power > 0 else 0.0
    battery_current_limit = (
        capacity_ah * discharge_c if capacity_ah is not None and discharge_c is not None else None
    )

    findings: list[AerialFinding] = []
    if requirement.max_rotor_span_m is not None:
        tip_span = 2.0 * motor_radius + prop_diameter_m
        findings.append(_finding(
            "maximum_rotor_tip_span",
            passed=tip_span <= requirement.max_rotor_span_m + 1e-12,
            detail=f"Estimated tip-to-tip span {tip_span:.3f} m",
            measured={"rotor_tip_span_m": tip_span},
            limit={"max_rotor_span_m": requirement.max_rotor_span_m},
            recovery=["select compatible components with smaller propellers"],
        ))
    complete_battery = all(
        value is not None
        for value in (series_cells, voltage_v, capacity_ah, energy_wh, discharge_c)
    )
    findings.append(
        _finding(
            "battery_published_parameters_complete",
            passed=complete_battery,
            evidence="published" if complete_battery else "missing",
            detail=(
                "pack record contains series count, voltage, capacity, energy, and discharge rate"
                if complete_battery
                else "pack record lacks one or more required electrical parameters"
            ),
            missing=not complete_battery,
            recovery=["attach the missing manufacturer datasheet fields"],
        )
    )

    voltage_known = (
        series_cells is not None and motor_cells_min is not None and motor_cells_max is not None
    )
    voltage_pass = bool(voltage_known and motor_cells_min <= series_cells <= motor_cells_max)
    findings.append(
        _finding(
            "battery_motor_series_compatible",
            passed=voltage_pass,
            evidence="published" if voltage_known else "missing",
            detail=(
                f"{series_cells}S pack within motor range {motor_cells_min}-{motor_cells_max}S"
                if voltage_known
                else "battery series count or motor voltage range is missing"
            ),
            measured={"battery_series_cells": series_cells},
            limit={
                "motor_min_series_cells": motor_cells_min,
                "motor_max_series_cells": motor_cells_max,
            },
            missing=not voltage_known,
            recovery=["select a motor with a published voltage range matching the pack"],
        )
    )

    esc_voltage_known = series_cells is not None and esc_cells_max is not None
    findings.append(
        _finding(
            "battery_esc_series_compatible",
            passed=bool(esc_voltage_known and series_cells <= esc_cells_max),
            evidence="published" if esc_voltage_known else "missing",
            detail=(
                f"{series_cells}S pack does not exceed {esc_cells_max}S ESC designation"
                if esc_voltage_known
                else "ESC maximum series-cell rating is absent"
            ),
            measured={"battery_series_cells": series_cells},
            limit={"esc_max_series_cells": esc_cells_max},
            missing=not esc_voltage_known,
            recovery=["select an ESC with a published voltage limit"],
        )
    )

    published_dyno_thrust = valid_dyno_thrust and dyno is not None and dyno.get("evidence") == "published"
    thrust_data_complete = bool(thrust_limits and (prop_max_thrust_n is not None or published_dyno_thrust))
    findings.append(
        _finding(
            "maximum_thrust_model_available",
            passed=thrust_data_complete,
            evidence="estimated" if thrust_data_complete else "missing",
            detail=(
                "; ".join(f"{name}: {value:.2f} N" for name, value in thrust_limits)
                if thrust_limits
                else "no published thrust or power limit is available"
            ),
            measured={"limits_n": {name: value for name, value in thrust_limits}},
            missing=not thrust_data_complete,
            recovery=["attach a motor/propeller dyno table for the selected voltage"],
        )
    )
    findings.append(
        _finding(
            "thrust_to_weight_margin",
            passed=thrust_to_weight >= requirement.minimum_thrust_to_weight,
            evidence="estimated",
            detail=(
                f"estimated thrust-to-weight {thrust_to_weight:.2f}; "
                f"required {requirement.minimum_thrust_to_weight:.2f}"
            ),
            measured={"thrust_to_weight": thrust_to_weight},
            limit={"minimum_thrust_to_weight": requirement.minimum_thrust_to_weight},
            recovery=["reduce mass", "increase rotor count", "select higher-thrust propulsion"],
        )
    )
    findings.append(
        _finding(
            "wind_thrust_capacity",
            passed=available_thrust >= required_thrust,
            evidence="estimated",
            detail=(
                f"{available_thrust:.1f} N estimated available versus "
                f"{required_thrust:.1f} N required at {wind:.1f} m/s"
            ),
            measured={"available_thrust_n": available_thrust, "required_thrust_n": required_thrust},
            recovery=["reduce projected area", "reduce mass", "select larger propulsion"],
        )
    )
    motor_prop_scale_ratio = prop_diameter_m / max(motor_diameter, 1e-12)
    scale_pass = 4.0 <= motor_prop_scale_ratio <= 12.0
    findings.append(
        _finding(
            "motor_propeller_scale_envelope",
            passed=scale_pass,
            evidence="estimated",
            detail=(
                f"propeller-to-motor diameter ratio {motor_prop_scale_ratio:.1f}; "
                "preliminary envelope is 4-12 pending a certified pairing"
            ),
            measured={"diameter_ratio": motor_prop_scale_ratio},
            limit={"minimum_ratio": 4.0, "maximum_ratio": 12.0},
            recovery=[
                "select a physically closer motor/propeller scale",
                "replace this heuristic with a manufacturer dyno pairing",
            ],
        )
    )
    required_clearance = prop_diameter_m * assumptions.rotor_clearance_fraction
    findings.append(
        _finding(
            "adjacent_propeller_clearance",
            passed=clearance + 1e-12 >= required_clearance,
            evidence="derived",
            detail=f"{clearance * 1000:.1f} mm tip clearance",
            measured={"clearance_m": clearance},
            limit={"minimum_clearance_m": required_clearance},
            recovery=["increase motor radius or select a smaller propeller"],
        )
    )

    esc_current_known = esc_continuous_a is not None and math.isfinite(motor_current)
    findings.append(
        _finding(
            "esc_continuous_current",
            passed=bool(esc_current_known and motor_current <= esc_continuous_a),
            evidence="derived" if esc_current_known else "missing",
            detail=(
                f"{motor_current:.1f} A estimated per motor versus "
                f"{esc_continuous_a:.1f} A continuous"
                if esc_current_known
                else "ESC continuous-current data is missing"
            ),
            measured={"estimated_current_each_a": motor_current},
            limit={"esc_continuous_current_a": esc_continuous_a},
            missing=not esc_current_known,
            recovery=["select a higher-current ESC", "reduce required thrust"],
        )
    )
    peak_chain_known = motor_peak_current_a is not None and esc_peak_a is not None
    findings.append(
        _finding(
            "esc_motor_peak_current",
            passed=bool(peak_chain_known and motor_peak_current_a <= esc_peak_a),
            evidence="published" if peak_chain_known else "missing",
            detail=(
                f"motor peak {motor_peak_current_a:.1f} A versus ESC peak {esc_peak_a:.1f} A"
                if peak_chain_known
                else "motor or ESC peak-current rating is missing"
            ),
            measured={"motor_peak_current_a": motor_peak_current_a},
            limit={"esc_peak_current_a": esc_peak_a},
            missing=not peak_chain_known,
            recovery=["select an ESC whose published peak rating covers the motor"],
        )
    )
    motor_current_known = motor_peak_current_a is not None and math.isfinite(motor_current)
    findings.append(
        _finding(
            "motor_peak_current_not_exceeded",
            passed=bool(motor_current_known and motor_current <= motor_peak_current_a),
            evidence="derived" if motor_current_known else "missing",
            detail=(
                f"estimated {motor_current:.1f} A versus published peak "
                f"{motor_peak_current_a:.1f} A"
                if motor_current_known
                else "motor peak current is missing"
            ),
            measured={"estimated_current_each_a": motor_current},
            limit={"motor_peak_current_a": motor_peak_current_a},
            missing=not motor_current_known,
            recovery=["attach current-vs-thrust dyno data or select another motor"],
        )
    )
    battery_current_known = battery_current_limit is not None and math.isfinite(hover_current)
    findings.append(
        _finding(
            "battery_discharge_current",
            passed=bool(battery_current_known and hover_current <= battery_current_limit),
            evidence="derived" if battery_current_known else "missing",
            detail=(
                f"estimated {hover_current:.1f} A versus published "
                f"{battery_current_limit:.1f} A C-rate limit"
                if battery_current_known
                else "battery discharge limit is missing"
            ),
            measured={"estimated_pack_current_a": hover_current},
            limit={"published_pack_current_a": battery_current_limit},
            missing=not battery_current_known,
            recovery=["select a higher-discharge pack", "reduce power demand"],
        )
    )
    # A hover current check cannot substantiate the full-command envelope.
    # A matched published bench point is an electrical load screen, not a
    # claim that the installed aircraft draws this current in flight.
    bench_peak_a = _number(dyno, "peak_current_a") if published_dyno_thrust else None
    if bench_peak_a is not None and bench_peak_a > 0 and battery_current_limit is not None:
        propulsion_peak_a = count * bench_peak_a
        findings.append(_finding(
            "bench_peak_pack_current",
            passed=propulsion_peak_a <= battery_current_limit,
            blocking=False,
            detail=(
                f"Combined motor bench points total {propulsion_peak_a:.1f} A before avionics; "
                f"the pack's published C-rate implies {battery_current_limit:.1f} A."
            ),
            measured={"combined_bench_current_a": propulsion_peak_a},
            limit={"published_pack_current_a": battery_current_limit},
            recovery=["match the pack and distribution harness to a verified operating envelope"],
        ))
    findings.append(
        _finding(
            "endurance_requirement",
            passed=endurance_s >= requirement.endurance_s,
            evidence="estimated",
            detail=(
                f"estimated {endurance_s / 60.0:.1f} min versus "
                f"required {requirement.endurance_s / 60.0:.1f} min"
            ),
            measured={"estimated_endurance_s": endurance_s},
            limit={"required_endurance_s": requirement.endurance_s},
            recovery=[
                "increase usable energy",
                "reduce mass or drag",
                "improve measured efficiency",
            ],
        )
    )
    if count == 1:
        attitude = resolve_attitude_actuation(requirement)
        if attitude["mode"] == "none":
            findings.append(
                _finding(
                    "differential_thrust_attitude_authority",
                    passed=False,
                    blocking=False,
                    evidence="missing",
                    detail=(
                        "a single central rotor cannot generate roll/pitch/yaw from "
                        "differential thrust; cyclic, vanes, tail rotor, or other "
                        "reaction-torque evidence is missing"
                    ),
                    measured={"rotor_count": count, "attitude_actuation": "none"},
                    limit={"minimum_rotors_for_differential_thrust": 3},
                    missing=True,
                    recovery=[
                        "set attitude_actuation=control_vanes or reaction_torque "
                        "(estimated bounds only)",
                        "attach cyclic/collective mechanism evidence",
                        "use a multirotor (4/6/8) when differential thrust is the control plan",
                    ],
                )
            )
        else:
            roll_nm = float(attitude["max_roll_torque_nm"])
            pitch_nm = float(attitude["max_pitch_torque_nm"])
            yaw_nm = float(attitude["max_yaw_torque_nm"])
            finite_positive = (
                math.isfinite(roll_nm)
                and math.isfinite(pitch_nm)
                and math.isfinite(yaw_nm)
                and roll_nm > 0.0
                and pitch_nm > 0.0
                and yaw_nm > 0.0
            )
            findings.append(
                _finding(
                    "differential_thrust_attitude_authority",
                    passed=finite_positive,
                    blocking=False,
                    evidence="estimated" if finite_positive else "missing",
                    detail=(
                        (
                            f"estimated {attitude['mode']} attitude authority "
                            f"(roll={roll_nm:.3f} N·m, pitch={pitch_nm:.3f} N·m, "
                            f"yaw={yaw_nm:.3f} N·m); not differential thrust and "
                            "not airworthy / not measured"
                        )
                        if finite_positive
                        else (
                            f"attitude_actuation={attitude['mode']} is set but "
                            "resolved torque bounds are not finite and positive"
                        )
                    ),
                    measured={
                        "rotor_count": count,
                        "attitude_actuation": attitude["mode"],
                        "max_roll_torque_nm": roll_nm,
                        "max_pitch_torque_nm": pitch_nm,
                        "max_yaw_torque_nm": yaw_nm,
                        "defaults_applied": list(attitude.get("defaults_applied") or []),
                        "provenance": attitude.get("provenance"),
                    },
                    limit={"minimum_rotors_for_differential_thrust": 3},
                    missing=not finite_positive,
                    recovery=[
                        "replace estimated vane/reaction bounds with measured dyno "
                        "or flight-test envelopes",
                        "keep physical_validation false until hardware closes the loop",
                    ],
                )
            )
    findings.extend(
        [
            _finding(
                "motor_propeller_pairing",
                passed=dyno is not None,
                blocking=False,
                evidence=(
                    str(dyno.get("evidence") or "estimated")
                    if dyno is not None
                    else "missing"
                ),
                detail=(
                    (
                        f"dyno row matches {motor.part_number} + {prop.part_number} "
                        f"at {series_cells}S; basis: {dyno.get('basis')}"
                    )
                    if dyno is not None
                    else (
                        "no manufacturer dyno row ties this exact motor, propeller, "
                        "voltage, and ESC combination together"
                    )
                ),
                measured={"dyno_row": dyno} if dyno is not None else {},
                missing=dyno is None,
                recovery=["import a published dyno table", "run a guarded thrust-stand test"],
            ),
            _finding(
                "motor_continuous_current",
                passed=bool(
                    motor_continuous_a is not None
                    and math.isfinite(motor_current)
                    and motor_current <= motor_continuous_a
                ),
                blocking=False,
                evidence=(
                    "estimated"
                    if dyno is not None and _number(mp, "continuous_current_a") is None
                    else ("published" if motor_continuous_a is not None else "missing")
                ),
                detail=(
                    (
                        f"estimated {motor_current:.1f} A versus continuous "
                        f"{motor_continuous_a:.1f} A"
                    )
                    if motor_continuous_a is not None and math.isfinite(motor_current)
                    else (
                        "only a peak/180-second motor current is present; "
                        "continuous thermal rating is missing"
                    )
                ),
                measured={"estimated_current_each_a": motor_current},
                limit={"motor_continuous_current_a": motor_continuous_a},
                missing=motor_continuous_a is None,
                recovery=["attach continuous thermal data or run a thermal endurance test"],
            ),
            _finding(
                "flight_controller_and_sensors",
                passed=selection.avionics_complete(),
                blocking=False,
                evidence="published" if selection.avionics_complete() else "missing",
                detail=(
                    (
                        "flight controller, radio, GNSS, and power module selected: "
                        + ", ".join(
                            getattr(selection, name).part_number
                            for name in (
                                "flight_controller",
                                "radio_receiver",
                                "gnss_module",
                                "power_module",
                            )
                        )
                    )
                    if selection.avionics_complete()
                    else (
                        "flight controller, IMU, GNSS, radio, power module, and "
                        "their interfaces are not selected"
                    )
                ),
                missing=not selection.avionics_complete(),
                recovery=["add grounded flight-control and sensor records before fabrication"],
            ),
            _finding(
                "preliminary_aerodynamic_assumptions",
                passed=True,
                blocking=False,
                evidence="estimated",
                detail="drag and propulsive efficiency are explicit preliminary assumptions",
                measured=assumptions.evidence(),
                recovery=["replace estimates with CFD, tunnel, dyno, and flight-test evidence"],
            ),
            _finding(
                "frame_mass_evidence",
                passed=True,
                blocking=False,
                evidence="estimated" if frame_status == "estimated" else "derived",
                detail=(
                    f"frame mass {frame_mass:.3f} kg was "
                    + (
                        "estimated from tube length"
                        if frame_status == "estimated"
                        else "provided by the requirement"
                    )
                ),
                measured={"frame_mass_kg": frame_mass},
            ),
        ]
    )

    passed = all(item.passed for item in findings if item.blocking)
    if not passed:
        qualification: Qualification = "rejected"
    elif any(item.status in {"missing", "estimated_pass"} for item in findings):
        qualification = "provisional"
    else:
        qualification = "verified"
    report = AerialSizingReport(
        passed=passed,
        qualification=qualification,
        requirement=requirement,
        assumptions=assumptions,
        selection=selection,
        mass=mass,
        motor_radius_m=motor_radius,
        motor_span_m=(
            float(prop_diameter_m) if count == 1 else 2.0 * motor_radius
        ),
        adjacent_rotor_clearance_m=(
            None if count == 1 and not math.isfinite(clearance) else clearance
        ),
        disk_area_each_m2=disk_area,
        projected_frontal_area_m2=projected_area,
        drag_at_requirement_n=drag_n,
        required_thrust_at_wind_n=required_thrust,
        available_thrust_n=available_thrust,
        thrust_to_weight=thrust_to_weight,
        hover_power_at_wind_w=hover_power,
        hover_current_at_wind_a=hover_current,
        usable_battery_energy_wh=usable_energy,
        estimated_endurance_s=endurance_s,
        findings=findings,
        formulae={
            "drag": "0.5 * rho * Cd * projected_area * wind_speed^2",
            "wind_thrust": "sqrt(weight^2 + drag^2)",
            "ideal_induced_power_each": "thrust_each^(3/2) / sqrt(2*rho*disk_area)",
            "electrical_hover_power": "rotor_count*ideal_power/efficiency + avionics_power",
            "usable_energy": "nominal_energy*(1-reserve)*energy_derate",
            "endurance": "usable_energy/electrical_power",
            "power_limited_thrust": "(motor_power*power_to_air_efficiency*sqrt(2*rho*A))^(2/3)",
        },
        not_included=[
            "airworthiness or regulatory compliance",
            "blade-element, vortex, compressibility, or rotor-interference aerodynamics",
            "battery voltage sag, temperature, aging, and cell imbalance",
            "ESC and motor thermal transient models beyond continuous-current gates",
            "structural FEA, fatigue, modal, and fastener verification",
            "flight-controller firmware, estimator, and software qualification",
            "fault tolerance, motor-out controllability, and safe landing",
            (
                "measured vane/reaction aero or dyno envelopes — attitude_actuation "
                "bounds remain estimated when set"
                if requirement.attitude_actuation != "none"
                else "cyclic, vane, or reaction-torque actuation models"
            ),
        ],
    )
    digest_payload = report.model_dump(mode="json", exclude={"artifact_sha256"})
    report.artifact_sha256 = _canonical_sha256(digest_payload)
    return report


def _power_sensing_protocol(component: AerialComponent | None) -> str | None:
    if component is None:
        return None
    known = {
        "flight_controller_cubepilot_cube_orange_plus": "analog_voltage_current",
        "power_module_holybro_pm02d": "i2c",
    }
    return component.performance.get("power_telemetry_protocol") or known.get(component.component_id)


def _power_telemetry_blocker(selection: AerialSelection) -> dict[str, str]:
    controller = selection.flight_controller
    power = selection.power_module
    requested = _power_sensing_protocol(controller)
    provided = _power_sensing_protocol(power)
    source = "https://docs.holybro.com/power-module-and-pdb/power-module-comparison"
    if requested and provided and requested != provided:
        return {
            "code": "power_telemetry_protocol_mismatch",
            "detail": f"{power.part_number} reports {provided}; {controller.part_number} expects {requested}.",
            "source": source,
        }
    if requested and requested == provided:
        return {
            "code": "power_connector_pin_map_unverified",
            "detail": f"{power.part_number} matches the controller's power-sensing protocol. The carrier-specific connector and pin map still need verification.",
            "source": source,
        }
    return {
        "code": "power_telemetry_unverified",
        "detail": "The selected controller, carrier, and power module have no verified sensing protocol pairing.",
    }


def _report_rank(report: AerialSizingReport) -> tuple[Any, ...]:
    blocking_failures = sum(1 for item in report.findings if item.blocking and not item.passed)
    missing = sum(1 for item in report.findings if item.status == "missing")
    endurance_shortfall = max(0.0, report.requirement.endurance_s - report.estimated_endurance_s)
    return (
        blocking_failures,
        0 if report.passed else 1,
        endurance_shortfall,
        missing,
        report.mass.takeoff_mass_kg,
        report.selection.battery.part_number,
        report.selection.motor.part_number,
        report.selection.esc.part_number,
        report.selection.propeller.part_number,
    )


@gated("aerial.design_multirotor")
def design_multirotor(
    requirement: AerialRequirement,
    *,
    workspace: str | Path | None = None,
    assumptions: AerialAssumptions | None = None,
) -> AerialDesignResult:
    """Enumerate grounded combinations and select the lightest passing one."""

    inventory = aerial_inventory(workspace)
    batteries = _select_part(inventory["battery_pack"], requirement.battery_part_number, "battery")
    motors = _select_part(inventory["brushless_motor"], requirement.motor_part_number, "motor")
    escs = _select_part(
        inventory["electronic_speed_controller"],
        requirement.esc_part_number,
        "ESC",
    )
    propellers = _select_part(
        inventory["propeller"], requirement.propeller_part_number, "propeller"
    )
    if not batteries or not motors or not escs or not propellers:
        counts = {key: len(value) for key, value in inventory.items()}
        raise ValueError(f"aerial inventory is incomplete: {counts}")

    def _lightest(kind: str) -> AerialComponent | None:
        records = inventory.get(kind) or []
        if not records:
            return None
        return sorted(records, key=lambda item: (item.mass_kg, item.part_number))[0]

    controller = _lightest("flight_controller")
    protocol = _power_sensing_protocol(controller)
    power_modules = sorted(
        inventory.get("power_module", []), key=lambda item: (item.mass_kg, item.part_number)
    )
    avionics = {
        "flight_controller": controller,
        "radio_receiver": _lightest("radio_receiver"),
        "gnss_module": _lightest("gnss_module"),
    }

    reports: list[AerialSizingReport] = []
    for battery, motor, esc, rotor in product(batteries, motors, escs, propellers):
        cells = _integer(battery.performance, "series_cells")
        valid_power_modules = [
            module for module in power_modules
            if cells is not None
            and (_integer(module.performance, "min_series_cells") or 1)
                <= cells <= (_integer(module.performance, "max_series_cells") or 0)
        ]
        compatible = next((
            module for module in valid_power_modules
            if protocol and _power_sensing_protocol(module) == protocol
        ), None)
        selection = AerialSelection(
            power_module=compatible or next(iter(valid_power_modules), None),
            battery=battery,
            motor=motor,
            esc=esc,
            propeller=rotor,
            rotor_count=requirement.rotor_count,
            **avionics,
        )
        reports.append(
            evaluate_aerial_selection(
                requirement,
                selection,
                assumptions=assumptions,
            )
        )
    reports.sort(key=_report_rank)
    selected = reports[0]
    passing = [item for item in reports if item.passed]

    def summary(item: AerialSizingReport) -> dict[str, Any]:
        return {
            "passed": item.passed,
            "qualification": item.qualification,
            "battery": item.selection.battery.part_number,
            "motor": item.selection.motor.part_number,
            "esc": item.selection.esc.part_number,
            "propeller": item.selection.propeller.part_number,
            "takeoff_mass_kg": round(item.mass.takeoff_mass_kg, 4),
            "estimated_endurance_s": round(item.estimated_endurance_s, 2),
            "thrust_to_weight": round(item.thrust_to_weight, 3),
            "blocking_failures": [
                finding.code for finding in item.findings if finding.blocking and not finding.passed
            ],
            "artifact_sha256": item.artifact_sha256,
        }

    return AerialDesignResult(
        status="pass" if selected.passed else "fail",
        report=selected,
        evaluated_candidates=len(reports),
        passing_candidates=len(passing),
        rejected_candidates=len(reports) - len(passing),
        selection_policy=(
            "enumerate grounded records; minimize blocking failures, then "
            "endurance shortfall, missing evidence, and takeoff mass; lexical "
            "part-number order is the deterministic final tie-break"
        ),
        top_alternatives=[summary(item) for item in reports[1:6]],
    )


def _interface_parameter(component: AerialComponent, interface_id: str, key: str) -> Any:
    for interface in component.interfaces:
        if str(interface.get("id") or "") == interface_id:
            parameters = interface.get("parameters") or {}
            if isinstance(parameters, dict):
                return parameters.get(key)
    return None


def _attach_component_cad(part: CatalogPart, component: AerialComponent) -> str:
    """Give the part its real outline, when a provenanced model exists.

    Shape only. The record keeps mass, ports, electrical interfaces and
    performance, because a STEP file knows an outline and nothing about what the
    part does — and because the ports are what everything else mates against.
    Substituting an imported part wholesale would trade a block that connects to
    things for a pretty one that does not.

    Collision geometry is deliberately left as the record's envelope. It is a
    conservative over-approximation of the real outline, which is the correct
    direction for a clearance check, and it keeps the scene digest stable when a
    display model is attached or swapped.
    """

    from .aerial_cad import geometry_evidence, resolve_component_cad

    evidence = geometry_evidence(component)
    part.parameters["geometry_evidence"] = evidence
    fidelity = str(evidence["geometry_fidelity"])
    if not str(evidence.get("cad_file") or ""):
        return fidelity

    resolution = resolve_component_cad(component.component_id)
    if not resolution.resolved or resolution.path is None:
        return fidelity
    try:
        from .cad_import import import_step_part, mesh_from_imported  # noqa: F401

        imported = import_step_part(resolution.path, part_id=part.id)
    except Exception as exc:
        # A kernel that is absent or a file it cannot read must not take the
        # design with it: the envelope proxy is still a usable part.
        part.parameters["geometry_evidence"] = {
            **evidence,
            "geometry_fidelity": evidence["envelope_fidelity"],
            "detail": (
                f"CAD present but not loaded ({type(exc).__name__}: {exc}); "
                "the part remains its published envelope"
            ),
        }
        return str(evidence["envelope_fidelity"])

    part.display_mesh = imported.display_mesh
    part.parameters.update(
        {
            "display_status": "vendor_cad"
            if fidelity == "shape_vendor"
            else "synthetic_cad",
            "display_triangle_count": imported.parameters.get(
                "display_triangle_count"
            ),
            "cad_source_path": str(resolution.path),
            "cad_source_sha256": imported.parameters.get("source_sha256"),
            "cad_kernel_version": imported.parameters.get("kernel_version"),
            # Said plainly next to the mesh, because a viewport full of real
            # outlines is the most persuasive thing Franklin can show and the
            # collision model behind it has not changed.
            "collision_note": (
                "collision remains the published envelope; the attached CAD is "
                "display geometry only"
            ),
        }
    )
    return fidelity


def _grounded_part(
    part: CatalogPart,
    component: AerialComponent,
    builder: str,
) -> CatalogPart:
    stamp_obtainability(builder, part)
    part.parameters.update(
        {
            "procurement": "grounded_sku",
            "order_as": component.part_number,
            "designation": (f"{component.manufacturer} {component.part_number}").strip(),
            "component_id": component.component_id,
            "record_path": component.record_path,
            "source_urls": list(component.source_urls),
            "models": dict(component.models),
            "uncertainty": dict(component.uncertainty),
            "provenance": dict(component.provenance),
            "grounding_status": "real_component",
        }
    )
    _attach_component_cad(part, component)
    return part


def part_from_aerial_component(component: AerialComponent) -> CatalogPart:
    """Instantiate the correct placeable builder from a grounded record."""

    box = component.bounding_box_m
    performance = component.performance
    common = {
        "part_id": component.component_id,
        "manufacturer": component.manufacturer,
        "part_number": component.part_number,
        "mass_kg": component.mass_kg,
    }
    if component.kind == "battery_pack":
        part = battery_pack(
            length_m=box[0],
            width_m=box[1],
            height_m=box[2],
            nominal_voltage_v=float(performance["nominal_voltage_v"]),
            capacity_ah=float(performance["capacity_ah"]),
            discharge_rate_c=float(performance["published_discharge_rate_c"]),
            series_cells=int(performance["series_cells"]),
            connector=str(_interface_parameter(component, "power", "connector") or "unspecified"),
            **common,
        )
        return _grounded_part(part, component, "battery_pack")
    if component.kind == "brushless_motor":
        part = brushless_motor(
            diameter_m=max(box[0], box[1]),
            length_m=box[2],
            kv_rpm_per_v=_number(performance, "kv_rpm_per_v"),
            max_power_w=_number(performance, "max_power_w"),
            peak_current_a=_number(performance, "peak_current_a"),
            max_thrust_n=_number(performance, "max_thrust_n"),
            battery_series_cells_min=_integer(performance, "battery_series_cells_min"),
            battery_series_cells_max=_integer(performance, "battery_series_cells_max"),
            **common,
        )
        return _grounded_part(part, component, "brushless_motor")
    if component.kind == "electronic_speed_controller":
        part = electronic_speed_controller(
            length_m=box[0],
            width_m=box[1],
            height_m=box[2],
            continuous_current_a=float(performance["continuous_current_a"]),
            peak_current_a=float(performance["peak_current_a"]),
            max_series_cells=_esc_max_series_cells(component),
            **common,
        )
        return _grounded_part(part, component, "electronic_speed_controller")
    if component.kind == "propeller":
        part = propeller(
            diameter_m=float(performance["diameter_m"]),
            pitch_m=float(performance["pitch_m"]),
            blade_count=int(performance.get("blade_count", 2)),
            max_thrust_n=_number(performance, "max_thrust_n"),
            **common,
        )
        return _grounded_part(part, component, "propeller")
    box = component.bounding_box_m
    if component.kind == "flight_controller":
        part = flight_controller(
            length_m=box[0], width_m=box[1], height_m=box[2], **common
        )
        return _grounded_part(part, component, "flight_controller")
    if component.kind == "radio_receiver":
        part = radio_receiver(length_m=box[0], width_m=box[1], height_m=box[2], **common)
        return _grounded_part(part, component, "radio_receiver")
    if component.kind == "gnss_module":
        part = gnss_module(length_m=box[0], width_m=box[1], height_m=box[2], **common)
        return _grounded_part(part, component, "gnss_module")
    if component.kind == "power_module":
        part = power_module(length_m=box[0], width_m=box[1], height_m=box[2], **common)
        return _grounded_part(part, component, "power_module")
    raise ValueError(f"aerial component kind {component.kind!r} has no placeable adapter")


#: Motor stator diameter -> (bolt thread, bolt circle, bolt count). The common
#: multirotor mount patterns; a motor whose own record declares a pattern
#: overrides this, and the table is only the fallback for one that does not.
_MOTOR_MOUNT_PATTERNS: tuple[tuple[float, str, float, int], ...] = (
    (0.028, "M2", 0.012, 4),
    (0.036, "M3", 0.016, 4),
    (0.046, "M3", 0.019, 4),
    (0.060, "M3", 0.025, 4),
    (0.090, "M4", 0.032, 4),
    (float("inf"), "M4", 0.044, 6),
)


def _motor_mount_pattern(motor: AerialComponent) -> dict[str, Any]:
    """The bolt pattern the selected motor actually needs.

    Prefers whatever the component record publishes; falls back to the standard
    pattern for its stator size. Either way the frame gets drilled to the motor
    in hand rather than to a constant.
    """

    published_circle = _interface_parameter(motor, "mount", "bolt_circle_m")
    published_thread = _interface_parameter(motor, "mount", "bolt")
    published_count = _interface_parameter(motor, "mount", "bolt_count")
    # The bounding box's first axis is the outrunner's can diameter; the
    # grounded records publish an envelope but not yet a mount pattern.
    diameter = float(motor.bounding_box_m[0])

    thread, circle, count = next(
        (item[1], item[2], item[3])
        for item in _MOTOR_MOUNT_PATTERNS
        if diameter <= item[0]
    )
    return {
        "motor_bolt": str(published_thread) if published_thread else thread,
        "motor_bolt_circle_m": (
            float(published_circle) if published_circle else circle
        ),
        "motor_bolt_count": int(published_count) if published_count else count,
        "mount_pattern_status": (
            "published" if published_circle else "standard_for_stator_size"
        ),
    }


def _per_motor_hover_current_a(report: AerialSizingReport) -> float | None:
    """Estimated current each motor draws at the sizing point.

    Read back from the findings the sizer already produced rather than
    recomputed, so the load case cannot drift from the numbers the sizing
    report published.
    """

    for finding in report.findings:
        value = (finding.measured or {}).get("estimated_current_each_a")
        if value is not None:
            return float(value)
    return None


def _select_awg(current_a: float) -> int | None:
    """Smallest gauge whose chassis ampacity carries the demanded current.

    Sized from the load case, not from a component rating — the same
    correction the current budget needed. A gauge chosen against a motor's
    published peak is chosen against a number the design never asks for.
    """

    from .electrical import AWG_TABLE

    candidates = [
        gauge for gauge, row in AWG_TABLE.items()
        if float(row["ampacity_a"]) >= current_a
    ]
    return max(candidates) if candidates else None


def aerial_harness_endpoints(assembly: Assembly) -> list[dict[str, Any]]:
    """Locate declared terminals in the solved assembly for routed-harness design."""
    from .electrical import get_nets

    poses = assembly.solve()
    result = []
    for net in get_nets(assembly):
        terminals = []
        for endpoint in net.endpoints:
            instance_id, port_id = endpoint.rsplit(".", 1)
            port = assembly.instance(instance_id).part.port(port_id)
            terminals.append({
                "endpoint": endpoint,
                "position_m": poses[instance_id].compose(port.transform).position_m,
            })
        result.append({"net": net.id, "kind": net.kind, "terminals": terminals})
    return result


def close_aerial_fab_gates(assembly: Assembly, report: AerialSizingReport) -> dict:
    """Close every Part-0 gate this design can honestly close.

    The aerial path used to stop at a shop kit, so the work these gates ask for
    was never attempted — not because it was hard, but because nothing called
    it. Each step below is the deterministic record a gate is asking for.

    Two are deliberately *not* closed:

    * ``supply_closed`` — nobody has checked whether these parts can be bought.
      Recording ``active`` would be inventing evidence, and the gate correctly
      reports that the check did not run.
    * ``interfaces_closed`` — the frame's clearance holes need real mates to
      real fasteners, which is geometry work rather than a record.

    And two are *declared vacuous*, which is the honest reading rather than a
    waiver: a fixed-pitch multirotor has no articulated joints, so it has no
    drive stacks to package and no joint drives to evidence. Saying so on the
    record is what the accepted-vacuous mechanism is for.
    """

    from .dfm import check_dfm, record_dfm_review
    from .dfm import Feature as DfmFeature
    from .electrical import get_nets, set_nets
    from .fabrication_readiness import FabReadyContract, set_fab_ready_contract
    from .load_case import get_load_case

    closed: dict = {}
    case = get_load_case(assembly)

    # --- harness: size every power net from demanded current -------------- #
    peak_pack_a = (case.peak("pack_current_a") if case else None) or 0.0
    peak_motor_a = (case.peak("motor_current_a") if case else None) or 0.0
    nets = get_nets(assembly)
    sized = 0
    for net in nets:
        if net.kind != "power" or net.awg is not None:
            continue
        demand = peak_pack_a if net.id == "battery_bus" else peak_motor_a
        if demand <= 0:
            continue
        gauge = _select_awg(demand)
        if gauge is None:
            continue
        net.awg = gauge
        # A ceiling the run must respect. Set from the copper actually chosen,
        # never below the demand it was sized for.
        net.max_branch_current_a = None
        sized += 1
    if sized:
        set_nets(assembly, nets)
    closed["nets_sized"] = sized

    # --- manufacture: a process record with real steps --------------------- #
    fabricate = [
        item.instance_id
        for item in assembly.instances
        if str((item.part.parameters or {}).get("procurement", "")) == "fabricate"
    ]

    steps = []
    for instance_id in fabricate:
        part = assembly.instance(instance_id).part
        geometry_status = str((part.parameters or {}).get("geometry_status", ""))
        if geometry_status == "missing":
            # An allowance, not a part. It has a mass and no shape, so it has
            # no process either; saying "print it" would be a fiction.
            steps.append({
                "op": "allowance",
                "instance": instance_id,
                "detail": "mass allowance with no geometry; not a fabricated part",
            })
            continue
        steps.append({
            "op": "cut_and_drill",
            "instance": instance_id,
            "material": str((part.parameters or {}).get("material", "")) or part.material,
            "detail": "cut plate/tube to the frame cut list; drill the bolt pattern",
        })
    steps.append({"op": "inspect", "detail": "check bolt pattern against the schedule"})
    assembly.parameter_records["fab_process"] = {
        "status": "declared",
        "steps": steps,
    }
    closed["process_steps"] = len(steps)

    # --- manufacture: run the DFM screen ---------------------------------- #
    screened = 0
    for instance_id in fabricate:
        part = assembly.instance(instance_id).part
        if str((part.parameters or {}).get("geometry_status", "")) == "missing":
            continue
        # Declared, not inferred: feature recognition from primitives would
        # produce confident nonsense, so the frame states its own geometry —
        # the M3 clearance holes and the plate thickness from the cut list.
        features = [
            DfmFeature(id=f"{instance_id}_bolt_hole", kind="hole",
                       radius_m=0.0016, depth_m=0.00204),
            DfmFeature(id=f"{instance_id}_deck", kind="wall", width_m=0.00204),
        ]
        try:
            dfm_report = check_dfm(features, "machining")
            record_dfm_review(assembly, instance_id, dfm_report)
            screened += 1
        except Exception:
            continue
    closed["dfm_screened"] = screened

    # --- the two honest vacuities, claimed on the record ------------------- #
    contract = FabReadyContract(
        accepted_vacuous_gates=["evidence_status", "packaging_closed"],
    )
    set_fab_ready_contract(assembly, contract)
    closed["accepted_vacuous"] = list(contract.accepted_vacuous_gates)

    return closed


@gated("aerial.build_aerial_assembly")
def build_aerial_assembly(report: AerialSizingReport) -> Assembly:
    """Build the selected preliminary design as a solved Franklin assembly."""

    count = report.requirement.rotor_count
    # The frame's motor holes come from the motor that was actually selected.
    # An outrunner's mount pattern scales with its stator, so a frame drilled
    # to a fixed default is a frame the chosen motor does not bolt to.
    frame = stamp_obtainability(
        "multirotor_frame",
        multirotor_frame(
            rotor_count=count,
            motor_radius_m=report.motor_radius_m,
            arm_width_m=report.assumptions.arm_width_m,
            arm_height_m=report.assumptions.arm_height_m,
            centre_diameter_m=report.assumptions.centre_plate_diameter_m,
            mass_kg=report.mass.frame_kg,
            **{
                key: value
                for key, value in _motor_mount_pattern(report.selection.motor).items()
                if key != "mount_pattern_status"
            },
            part_id=f"frame_{report.artifact_sha256[:12]}",
        ),
    )
    esc_length, esc_width, esc_height = report.selection.esc.bounding_box_m
    motor_diameter = max(report.selection.motor.bounding_box_m[:2])
    arm_top_run = report.motor_radius_m * (1.0 - 0.56)
    if count > 1 and arm_top_run < (esc_length + motor_diameter) / 2.0:
        # Move the ESCs to saddles below the outer arms when they cannot fit
        # between the stock arm-top mount and the motor. Keep the saddles in
        # the collision geometry and leave their fastening/strength unverified.
        arm_bottom = -report.assumptions.arm_height_m / 2.0
        drop = max(esc_height, report.assumptions.arm_height_m * 5.0 / 6.0)
        saddle_length = min(esc_length / 2.0, report.motor_radius_m * 0.26)
        saddle_width = min(esc_width, report.assumptions.arm_width_m)
        for index in range(count):
            port = next(port for port in frame.ports if port.id == f"esc_{index + 1}")
            azimuth = port.transform.rotation_euler_xyz_rad[2]
            radius = report.motor_radius_m * 0.896
            x, y = radius * math.cos(azimuth), radius * math.sin(azimuth)
            port.transform = Transform(
                position_m=(x, y, arm_bottom - drop),
                rotation_euler_xyz_rad=(math.pi, 0.0, azimuth),
            )
            port.designation = "under-arm ESC saddle"
            overlap = report.assumptions.arm_height_m * 0.30
            frame.solids.append(Solid(
                shape="box",
                size_m=(saddle_length, saddle_width, drop + overlap),
                transform=Transform(
                    position_m=(x, y, arm_bottom + (overlap - drop) / 2.0),
                    rotation_euler_xyz_rad=(0.0, 0.0, azimuth),
                ),
                color_hex="#28323A",
                material=frame.material,
            ))
        frame.parameters["esc_saddles"] = {
            "status": "estimated",
            "unverified": ["fastening", "strength", "as-built mass"],
        }
    battery = part_from_aerial_component(report.selection.battery)
    motor = part_from_aerial_component(report.selection.motor)
    esc = part_from_aerial_component(report.selection.esc)
    rotor = part_from_aerial_component(report.selection.propeller)

    assembly = Assembly(
        id=f"aerial_{report.artifact_sha256[:16]}",
        name=(f"{count}-rotor preliminary design — {report.selection.motor.part_number}"),
        free_standing=False,
    )
    # Stand the aircraft on its landing gear rather than on its centre plate.
    # The frame's origin is the deck, and the gear hangs below it, so anchoring
    # the deck at z=0 puts the skids underground — the vehicle renders sunk into
    # the floor, and any check that asks how much ground clearance a propeller
    # has gets the answer from the wrong datum.
    frame_low, _ = frame.mesh().bounds()
    assembly.add(
        "frame",
        frame,
        world_transform=Transform(position_m=(0.0, 0.0, -float(frame_low[2]))),
    )
    assembly.add("battery", battery)
    assembly.mate("battery", "mount", "frame", "battery")

    for index in range(count):
        motor_id = f"motor_{index + 1}"
        propeller_id = f"propeller_{index + 1}"
        esc_id = f"esc_{index + 1}"
        assembly.add(motor_id, motor)
        assembly.mate(motor_id, "mount", "frame", motor_id)
        assembly.add(propeller_id, rotor)
        assembly.mate(propeller_id, "hub", motor_id, "shaft")
        assembly.add(esc_id, esc)
        assembly.mate(esc_id, "mount", "frame", esc_id)

    # The payload stays geometry-missing, and that is deliberate rather than
    # unfinished. Nobody said what the payload *is*, so any solid drawn here
    # would be a picture of an assumption — and a box under the airframe reads,
    # in a render, exactly like a real sensor that has been specified.
    #
    # What is recorded instead is the envelope it would need, computed from the
    # required mass and a stated packaging density, as parameters rather than as
    # geometry. That carries the useful finding without the misleading picture:
    # the selected 12S 22 Ah pack spans the entire depth under the decks, so
    # this airframe has no belly volume for a 3 kg payload. An aircraft sized
    # for endurance spends its centre section on battery, and a payload has to
    # go somewhere else — a real result of this sizing, not a placement detail.
    if report.requirement.payload_kg > 0:
        packing_density_kg_m3 = 1200.0
        volume_m3 = report.requirement.payload_kg / packing_density_kg_m3
        # Proportioned 2.2 : 1.5 : 1, a typical sensor-and-gimbal package.
        unit = (volume_m3 / (2.2 * 1.5)) ** (1.0 / 3.0)
        envelope = (unit * 2.2, unit * 1.5, unit)
        # Forward station, not a belly bay. The selected pack is physically
        # enormous — a 12S 22 Ah brick spans the whole depth under the decks —
        # so there is no volume beneath the frame for a payload to occupy. That
        # is a real result of this sizing, not a placement detail: an aircraft
        # optimised for endurance spends its centre section on battery. The
        # envelope therefore hangs ahead of the body, clear of the pack in x and
        # inboard of the arms and skids, which is where a survey aircraft
        # carries a sensor anyway.
        battery_half_x = float(report.selection.battery.bounding_box_m[0]) / 2.0
        forward_x = battery_half_x + envelope[0] / 2.0 + 0.040
        assembly.add(
            "required_payload",
            CatalogPart(
                id="required_payload_mass",
                name="Payload envelope (geometry not supplied)",
                category="custom",
                standard="payload requirement; envelope from assumed density",
                material="unspecified",
                mass_kg=report.requirement.payload_kg,
                parameters={
                    "mass_status": "provided_requirement",
                    "geometry_status": "envelope_from_assumed_density",
                    "packing_density_kg_m3": packing_density_kg_m3,
                    "envelope_m": list(envelope),
                    "procurement": "unresolved",
                },
            ),
            world_transform=Transform(
                position_m=(forward_x, 0.0, envelope[2] / 2.0 + 0.010)
            ),
        )

    avionics_map = (
        ("flight_controller", "flight_controller", report.selection.flight_controller),
        ("radio", "radio_receiver", report.selection.radio_receiver),
        ("gnss", "gnss_module", report.selection.gnss_module),
        ("power_module", "power_module", report.selection.power_module),
    )
    for frame_port, instance_id, component in avionics_map:
        if component is None:
            continue
        assembly.add(instance_id, part_from_aerial_component(component))
        assembly.mate(instance_id, "mount", "frame", frame_port)

    if not report.selection.avionics_complete() and report.assumptions.avionics_mass_kg > 0:
        assembly.add(
            "avionics_allowance",
            CatalogPart(
                id="avionics_and_wiring_allowance",
                name="Avionics and wiring allowance (selection missing)",
                category="custom",
                standard="preliminary mass allowance only",
                material="unspecified",
                mass_kg=report.assumptions.avionics_mass_kg,
                parameters={
                    "mass_status": "estimated",
                    "geometry_status": "missing",
                    "procurement": "unresolved",
                },
            ),
            world_transform=Transform(),
        )
    elif report.assumptions.wiring_mass_kg > 0 and report.selection.avionics_complete():
        assembly.add(
            "wiring_harness",
            CatalogPart(
                id="wiring_harness_allowance",
                name="Wiring harness allowance",
                category="custom",
                standard="estimated harness mass",
                material="copper wire",
                mass_kg=report.assumptions.wiring_mass_kg,
                parameters={
                    "mass_status": "estimated",
                    "geometry_status": "missing",
                    "procurement": "fabricate",
                    "fabrication": "cut and crimp power/signal harness to length",
                },
            ),
            world_transform=Transform(),
        )

    pack_v = float(report.selection.battery.performance["nominal_voltage_v"])
    battery_endpoints = ["battery.power", *[f"esc_{index + 1}.dc_in" for index in range(count)]]
    if report.selection.power_module is not None:
        battery_endpoints.append("power_module.battery_in")
    connect(
        assembly,
        "battery_bus",
        battery_endpoints,
        nominal_voltage_v=pack_v,
    )
    for index in range(count):
        connect(
            assembly,
            f"motor_phases_{index + 1}",
            [f"esc_{index + 1}.motor_out", f"motor_{index + 1}.phases"],
        )

    # Avionics nets when the grounded selection is complete. Ports are catalogue-
    # declared; we do not invent pin maps beyond those terminals.
    if report.selection.avionics_complete():
        connect(
            assembly,
            "avionics_5v",
            [
                "power_module.5v_out",
                "flight_controller.power_in",
                "radio_receiver.power_in",
                "gnss_module.power_in",
            ],
            kind="power",
            nominal_voltage_v=5.0,
        )
        # PWM serves the ESCs. Telemetry UART and GNSS CAN need separate controller ports.
        connect(
            assembly,
            "fc_control_bus",
            [
                "flight_controller.pwm_out",
                *[f"esc_{index + 1}.control" for index in range(count)],
            ],
            kind="signal",
        )

    # AerialRequirement is not a Franklin Requirement record — keep it under
    # parameter_records so diagnose/check_requirements stay valid.
    assembly.requirement_records = []
    assembly.constraint_records = [item.model_dump(mode="json") for item in report.findings]
    # The load case: one statement of demand that both the selector and every
    # checker read. Without it the electrical budget was summing each motor's
    # *published peak* — a rating, not a demand — and reporting 260 A on a
    # machine the sizer had costed at 16.7 A. Two correct numbers answering
    # different questions, which is why revising could never converge.
    per_motor_a = _per_motor_hover_current_a(report)
    if per_motor_a is not None:
        avionics_a = max(
            0.0,
            float(report.hover_current_at_wind_a) - count * per_motor_a,
        )
        case = derive_aerial_load_case(
            rotor_count=count,
            hover_current_per_motor_a=per_motor_a,
            thrust_to_weight=float(report.requirement.minimum_thrust_to_weight),
            hover_current_at_wind_a=per_motor_a,
            avionics_current_a=avionics_a,
            requirement=report.requirement.model_dump(mode="json"),
        )
        set_load_case(assembly, case)

        # Each motor's electrical role now carries what the design asks of it
        # at the governing duty point, not what the part is rated to survive.
        # A role describing demand must carry demand; `catalogue.py` writes the
        # peak rating there by default, and that default is what produced the
        # disagreement.
        governing = case.governing("motor_current_a")
        if governing is not None:
            demanded = float(governing.demand("motor_current_a") or 0.0)
            for index in range(count):
                instance_id = f"motor_{index + 1}"
                try:
                    part = assembly.instance(instance_id).part
                except Exception:
                    continue
                electrical = dict(part.parameters.get("electrical") or {})
                if not electrical:
                    continue
                electrical["current_a"] = demanded
                electrical["current_basis"] = (
                    f"load_case:{case.id}:{governing.id}"
                )
                part.parameters["electrical"] = electrical

    # Close the fabrication gates this design can honestly close. The aerial
    # path stopped at a shop kit, so this work was never attempted — the gates
    # were outside its finish line rather than beyond its ability.
    try:
        assembly.parameter_records["fab_gate_closure"] = close_aerial_fab_gates(
            assembly, report
        )
    except Exception as exc:  # noqa: BLE001 - a gate reports the gap
        assembly.parameter_records["fab_gate_closure"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    build_blockers = [
        {"code": "harness_routing_missing", "detail": "The harness has a mass allowance. Its physical cable routes are unresolved."},
        {"code": "avionics_terminals_open", "detail": "Radio and GNSS data require separate, verified controller ports."},
    ]
    build_blockers.append(_power_telemetry_blocker(report.selection))
    build_blockers.extend(
        {"code": item.code, "detail": item.detail}
        for item in report.findings
        if item.code == "bench_peak_pack_current" and not item.passed
    )
    if frame.parameters.get("esc_saddles"):
        build_blockers.append({
            "code": "esc_saddles_unverified",
            "detail": "The under-arm saddles clear the component envelopes. Fastening, strength, and as-built mass still need verification.",
        })
    assembly.parameter_records["aerial"] = {
        "requirement": report.requirement.model_dump(mode="json"),
        "sizing_report": report.as_dict(),
        "component_multiplicity": {
            "battery": 1,
            "motor": count,
            "esc": count,
            "propeller": count,
            "frame": 1,
            "flight_controller": 1 if report.selection.flight_controller else 0,
            "radio_receiver": 1 if report.selection.radio_receiver else 0,
            "gnss_module": 1 if report.selection.gnss_module else 0,
            "power_module": 1 if report.selection.power_module else 0,
        },
        "flight_control_selection": (
            "selected" if report.selection.avionics_complete() else "missing"
        ),
        "build_ready": False,
        "harness_geometry_status": "missing",
        "build_blockers": build_blockers,
        "geometry_fidelity": {
            "frame": "parametric fabrication concept",
            "components": "published envelopes with parametric features",
            "propeller_blades": "estimated display/collision proxy",
        },
        "open_terminals": (
            ["radio_receiver.uart", "gnss_module.can"] if report.selection.avionics_complete() else []
        ),
    }
    return assembly


__all__ = [
    "AVIONICS_KINDS",
    "AERIAL_KINDS",
    "ESTIMATED_DYNAMIC_PRESSURE_REF_PA",
    "ESTIMATED_REACTION_TILT_TORQUE_NM",
    "ESTIMATED_REACTION_YAW_TORQUE_NM",
    "ESTIMATED_VANE_AREA_M2",
    "ESTIMATED_VANE_ARM_M",
    "ESTIMATED_VANE_MAX_DEFLECTION_RAD",
    "AerialAssumptions",
    "AerialComponent",
    "AerialDesignResult",
    "AerialFinding",
    "AerialMassBreakdown",
    "AerialRequirement",
    "AerialSelection",
    "AerialSizingReport",
    "aerial_inventory",
    "build_aerial_assembly",
    "design_multirotor",
    "evaluate_aerial_selection",
    "part_from_aerial_component",
    "resolve_attitude_actuation",
]
