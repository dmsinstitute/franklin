"""Tendon, transmission, tactile, and grasp evidence for arbitrary end effectors.

Digits are ordinary articulated links; this module adds the mechanics that make
such a chain an end effector.  A tendon group has a physical motor/spool,
measured route points, joint moment arms, tension capacity, and optional cable
stiffness.  Tactile patches become compliant collision solids on named links.
The resulting actuation program emits fixed tendons into MJCF with the supplied
moment-arm coefficients.

Routing contact, capstan loss, tactile calibration, and grasp qualification are
reported explicitly.  A geometric opposing-patch check is useful design
evidence, not a claim that an object was grasped.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections import Counter
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .actuation_program import (
    ActuationProgramSpec,
    CablePointSpec,
    CableRouteSpec,
    JointActuationSpec,
    RotaryActuatorSpec,
    TransmissionStageSpec,
    compile_actuation_program,
)
from .assembly import Assembly
from .catalogue import CatalogPart, Port
from .hands import GraspContact, grasp_quality, pinch_force_required
from .solids import Solid, Transform

Vector3 = tuple[float, float, float]
EvidenceStatus = Literal["manufacturer", "measured", "estimated", "declared", "missing"]


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _unit(value: Vector3, field: str) -> Vector3:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain three finite values")
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        raise ValueError(f"{field} cannot be zero")
    return tuple(float(item) for item in array / norm)  # type: ignore[return-value]


def _vector(value: Vector3, field: str) -> Vector3:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain three finite SI values")
    return tuple(float(item) for item in array)  # type: ignore[return-value]


def _x_for_z(z_axis: Vector3) -> Vector3:
    z = np.asarray(_unit(z_axis, "z_axis"), dtype=float)
    trial = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(z, trial))) > 0.85:
        trial = np.array([0.0, 0.0, 1.0])
    x = trial - z * float(np.dot(trial, z))
    x /= np.linalg.norm(x)
    return tuple(float(item) for item in x)  # type: ignore[return-value]


class TendonJointSpec(BaseModel):
    """One joint's contribution to tendon length and available moment."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    moment_arm_m: float
    direction: Literal[-1, 1] = 1
    maximum_angle_rad: float | None = None
    #: An authored design load at the joint output.  It is compared with the
    #: route's conservative post-capstan tendon effort; leaving it absent does
    #: not turn available actuator torque into a claim about a task load.
    required_joint_torque_nm: float | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_joint(self) -> TendonJointSpec:
        if not math.isfinite(self.moment_arm_m) or self.moment_arm_m <= 0.0:
            raise ValueError("moment_arm_m must be positive and finite")
        if self.maximum_angle_rad is not None and (
            not math.isfinite(self.maximum_angle_rad) or self.maximum_angle_rad <= 0.0
        ):
            raise ValueError("maximum_angle_rad must be positive and finite")
        if self.required_joint_torque_nm is not None and (
            not math.isfinite(self.required_joint_torque_nm)
            or self.required_joint_torque_nm <= 0.0
        ):
            raise ValueError("required_joint_torque_nm must be positive and finite")
        return self


class TendonGroupSpec(BaseModel):
    """One physical motor/spool sharing cable tension across multiple joints."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    mount_link: str
    mount_position_m: Vector3
    mount_axis: Vector3
    motor_radius_m: float
    motor_length_m: float
    motor_mass_kg: float | None = None
    motor_rated_torque_nm: float
    motor_peak_torque_nm: float | None = None
    motor_continuous_torque_nm: float | None = None
    capability_status: EvidenceStatus
    continuous_torque_status: EvidenceStatus = "missing"
    manufacturer: str = ""
    part_number: str = ""
    source_urls: list[str] = Field(default_factory=list)
    spool_radius_m: float
    spool_width_m: float
    reduction_ratio: float = 1.0
    efficiency: float = 0.85
    cable_diameter_m: float
    cable_rated_tension_n: float | None = None
    cable_capacity_status: EvidenceStatus = "missing"
    pretension_n: float | None = None
    axial_stiffness_n_m: float | None = None
    route_status: EvidenceStatus
    route_points: list[CablePointSpec] = Field(min_length=2)
    joints: list[TendonJointSpec] = Field(min_length=2)
    capstan_friction_mu: float | None = None
    capstan_evidence_status: EvidenceStatus = "missing"
    #: One radius for every interior route point.  A polyline's corner alone
    #: has no physical radius, so it cannot prove minimum-bend compliance.
    route_bend_radii_m: list[float] = Field(default_factory=list)
    minimum_bend_radius_m: float | None = None
    bend_radius_status: EvidenceStatus = "missing"
    note: str = ""

    @model_validator(mode="after")
    def _valid_group(self) -> TendonGroupSpec:
        self.mount_position_m = _vector(self.mount_position_m, "mount_position_m")
        self.mount_axis = _unit(self.mount_axis, "mount_axis")
        for value, field in (
            (self.motor_radius_m, "motor_radius_m"),
            (self.motor_length_m, "motor_length_m"),
            (self.motor_rated_torque_nm, "motor_rated_torque_nm"),
            (self.spool_radius_m, "spool_radius_m"),
            (self.spool_width_m, "spool_width_m"),
            (self.reduction_ratio, "reduction_ratio"),
            (self.cable_diameter_m, "cable_diameter_m"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError("efficiency must be in (0, 1]")
        duplicates = [
            joint
            for joint, count in Counter(item.joint for item in self.joints).items()
            if count > 1
        ]
        if duplicates:
            raise ValueError(f"tendon group {self.id!r} repeats joints {duplicates}")
        if self.continuous_torque_status == "missing":
            if self.motor_continuous_torque_nm is not None:
                raise ValueError("continuous torque supplied with missing status")
        elif self.motor_continuous_torque_nm is None:
            raise ValueError("continuous torque status needs a torque value")
        if self.capstan_evidence_status == "missing":
            if self.capstan_friction_mu is not None:
                raise ValueError("capstan friction supplied with missing status")
        elif self.capstan_friction_mu is None:
            raise ValueError("capstan evidence status needs capstan_friction_mu")
        if self.cable_capacity_status == "missing":
            if self.cable_rated_tension_n is not None:
                raise ValueError("cable rated tension supplied with missing status")
        elif self.cable_rated_tension_n is None:
            raise ValueError("cable capacity status needs cable_rated_tension_n")
        if self.cable_rated_tension_n is not None and (
            not math.isfinite(self.cable_rated_tension_n) or self.cable_rated_tension_n <= 0.0
        ):
            raise ValueError("cable_rated_tension_n must be positive and finite")
        expected_bends = len(self.route_points) - 2
        if self.route_bend_radii_m and len(self.route_bend_radii_m) != expected_bends:
            raise ValueError("route_bend_radii_m must name every interior route point")
        if any(not math.isfinite(item) or item <= 0.0 for item in self.route_bend_radii_m):
            raise ValueError("route_bend_radii_m must contain positive finite values")
        if self.bend_radius_status == "missing":
            if self.minimum_bend_radius_m is not None:
                raise ValueError("minimum bend radius supplied with missing status")
        elif self.minimum_bend_radius_m is None:
            raise ValueError("bend radius status needs minimum_bend_radius_m")
        if self.minimum_bend_radius_m is not None and (
            not math.isfinite(self.minimum_bend_radius_m) or self.minimum_bend_radius_m <= 0.0
        ):
            raise ValueError("minimum_bend_radius_m must be positive and finite")
        return self


class TactilePatchSpec(BaseModel):
    """Compliant contact pad and tactile sensing location on one link."""

    model_config = ConfigDict(extra="forbid")

    id: str
    link: str
    position_m: Vector3
    normal: Vector3
    size_m: tuple[float, float]
    thickness_m: float
    stiffness_n_m: float
    damping_n_s_m: float
    friction_mu: float | None = None
    #: Maximum commanded normal force at this contact.  It must come from a
    #: declared force path or a measurement; pad geometry alone cannot supply
    #: an object-holding claim.
    maximum_normal_force_n: float | None = None
    normal_force_status: EvidenceStatus = "missing"
    geometry_status: EvidenceStatus = "declared"
    calibration_status: EvidenceStatus = "missing"
    calibration_sha256: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_patch(self) -> TactilePatchSpec:
        self.position_m = _vector(self.position_m, "position_m")
        self.normal = _unit(self.normal, "normal")
        width, height = (float(item) for item in self.size_m)
        if width <= 0.0 or height <= 0.0:
            raise ValueError("tactile size_m must be positive")
        self.size_m = (width, height)
        for value, field in (
            (self.thickness_m, "thickness_m"),
            (self.stiffness_n_m, "stiffness_n_m"),
            (self.damping_n_s_m, "damping_n_s_m"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if self.friction_mu is not None and (
            not math.isfinite(self.friction_mu) or self.friction_mu < 0.0
        ):
            raise ValueError("friction_mu must be non-negative and finite")
        if self.maximum_normal_force_n is not None and (
            not math.isfinite(self.maximum_normal_force_n)
            or self.maximum_normal_force_n <= 0.0
        ):
            raise ValueError("maximum_normal_force_n must be positive and finite")
        if self.normal_force_status == "missing":
            if self.maximum_normal_force_n is not None:
                raise ValueError(
                    "maximum_normal_force_n needs a non-missing normal_force_status"
                )
        elif self.maximum_normal_force_n is None:
            raise ValueError("normal_force_status needs maximum_normal_force_n")
        if self.calibration_status == "measured" and not self.calibration_sha256:
            raise ValueError("measured tactile calibration requires calibration_sha256")
        return self


class GraspScreenSpec(BaseModel):
    """One explicitly authored object-holding load case for arbitrary pads.

    This is a quasi-static design screen, not a simulation or a successful
    grasp trial.  Contact locations remain the pad locations from the solved
    assembly; the object centre, payload, acceleration, and safety factor are
    authored inputs so a compiler never invents the thing to be grasped.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    tactile_patch_ids: list[str]
    object_center_m: Vector3
    object_mass_kg: float
    acceleration_m_s2: float = 0.0
    safety_factor: float = 2.0
    #: A pinch can be enough for its stated gravity load even if it does not
    #: resist every 6-D wrench.  Set this only where force closure is a real
    #: requirement of the task.
    require_force_closure: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _valid_screen(self) -> GraspScreenSpec:
        if len(self.tactile_patch_ids) < 2:
            raise ValueError("a grasp screen needs at least two tactile patches")
        duplicate = [
            item
            for item, count in Counter(self.tactile_patch_ids).items()
            if count > 1
        ]
        if duplicate:
            raise ValueError(f"grasp screen repeats tactile patches {duplicate}")
        self.object_center_m = _vector(self.object_center_m, "object_center_m")
        for value, field in (
            (self.object_mass_kg, "object_mass_kg"),
            (self.safety_factor, "safety_factor"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if not math.isfinite(self.acceleration_m_s2) or self.acceleration_m_s2 < 0.0:
            raise ValueError("acceleration_m_s2 must be non-negative and finite")
        return self


class EndEffectorProgramSpec(BaseModel):
    """General tendon/tactile program; no hand morphology is embedded."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    tendon_groups: list[TendonGroupSpec] = Field(default_factory=list)
    tactile_patches: list[TactilePatchSpec] = Field(default_factory=list)
    grasp_screens: list[GraspScreenSpec] = Field(default_factory=list)
    opposing_normal_dot_max: float = -0.5
    maximum_opposed_gap_m: float = 0.20
    require_actuation_coverage: bool = True
    #: Makes successful static screen(s) an explicit compiler requirement.
    #: It still never upgrades to physical grasp qualification.
    require_grasp_screen_pass: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _valid_program(self) -> EndEffectorProgramSpec:
        ids = (
            [item.id for item in self.tendon_groups]
            + [item.id for item in self.tactile_patches]
            + [item.id for item in self.grasp_screens]
        )
        duplicates = [item for item, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate end-effector ids {duplicates}")
        joints = [joint.joint for group in self.tendon_groups for joint in group.joints]
        repeated = [item for item, count in Counter(joints).items() if count > 1]
        if repeated:
            raise ValueError(f"joints appear in multiple tendon groups {repeated}")
        if not -1.0 <= self.opposing_normal_dot_max < 0.0:
            raise ValueError("opposing_normal_dot_max must be in [-1, 0)")
        if self.maximum_opposed_gap_m <= 0.0:
            raise ValueError("maximum_opposed_gap_m must be positive")
        return self

    @property
    def content_sha256(self) -> str:
        return _hash(self.model_dump(mode="json"))


def _motor_part(group: TendonGroupSpec) -> CatalogPart:
    motor_length = group.motor_length_m
    spool_offset = motor_length / 2.0 + group.spool_width_m / 2.0
    return CatalogPart(
        id=f"tendon_motor_{group.id}",
        name=group.name,
        category="actuation",
        standard=(
            f"{group.manufacturer} {group.part_number}".strip()
            or "agent-specified tendon motor and spool"
        ),
        material="carbon steel",
        mass_kg=group.motor_mass_kg,
        solids=[
            Solid(
                shape="cylinder",
                radius_m=group.motor_radius_m,
                height_m=motor_length,
                color_hex="#343A40",
                material="carbon steel",
            ),
            Solid(
                shape="cylinder",
                radius_m=group.spool_radius_m,
                height_m=group.spool_width_m,
                transform=Transform(position_m=(0.0, 0.0, spool_offset)),
                color_hex="#B8C0C8",
                material="6061-T6 aluminium",
            ),
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=Transform(
                    position_m=(0.0, 0.0, -motor_length / 2.0),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
            ),
            Port(
                id="cable_exit",
                kind="face",
                transform=Transform(position_m=(0.0, 0.0, spool_offset)),
            ),
        ],
        parameters={
            "builder": "generated_tendon_motor",
            "manufacturer": group.manufacturer or "missing",
            "part_number": group.part_number or "missing",
            "source_urls": group.source_urls,
            "rated_torque_nm": group.motor_rated_torque_nm,
            "continuous_torque_nm": group.motor_continuous_torque_nm,
            "continuous_torque_status": group.continuous_torque_status,
            "spool_radius_m": group.spool_radius_m,
            "spool_width_m": group.spool_width_m,
            "geometry_status": "constructive_shell",
            "tolerance_status": "missing",
            "load_rating_status": group.capability_status,
        },
    )


def _attach_tendon_motor(candidate: Assembly, group: TendonGroupSpec) -> str:
    mount = candidate.instance(group.mount_link)
    port_id = f"tendon_mount_{group.id}"
    if any(port.id == port_id for port in mount.part.ports):
        raise ValueError(f"duplicate tendon mount port {group.mount_link}.{port_id}")
    frame = Transform.from_basis(
        _x_for_z(group.mount_axis), group.mount_axis, group.mount_position_m
    )
    mount.part.ports.append(
        Port(
            id=port_id,
            kind="face",
            transform=frame,
            parameters={"generated_for": group.id, "interface_class": "tendon_motor_mount"},
        )
    )
    motor_id = f"tendon_motor_{group.id}"
    candidate.add(motor_id, _motor_part(group))
    candidate.mate(motor_id, "mount", group.mount_link, port_id, joint="fixed")
    return motor_id


def _apply_tactile_patch(candidate: Assembly, patch: TactilePatchSpec) -> dict[str, Any]:
    instance = candidate.instance(patch.link)
    transform = Transform.from_basis(
        _x_for_z(patch.normal), patch.normal, patch.position_m
    ).compose(Transform(position_m=(0.0, 0.0, patch.thickness_m / 2.0)))
    instance.part.solids.append(
        Solid(
            shape="box",
            size_m=(patch.size_m[0], patch.size_m[1], patch.thickness_m),
            transform=transform,
            color_hex="#2CC6A0",
            material="silicone rubber",
        )
    )
    records = instance.part.parameters.setdefault("tactile_patches", [])
    record = {
        **patch.model_dump(mode="json"),
        "compliance_model": "linear_normal_estimate",
        "physical_validation": False,
    }
    records.append(record)
    return record


def _opposed_patch_pairs(
    assembly: Assembly,
    patches: list[TactilePatchSpec],
    *,
    normal_dot_max: float,
    maximum_gap_m: float,
) -> list[dict[str, Any]]:
    placements = assembly.solve()
    world: list[tuple[TactilePatchSpec, np.ndarray, np.ndarray]] = []
    for patch in patches:
        transform = placements[patch.link]
        rotation = np.asarray(transform.matrix)[:3, :3]
        point = (np.asarray(transform.matrix) @ np.array([*patch.position_m, 1.0], dtype=float))[:3]
        normal = rotation @ np.asarray(patch.normal, dtype=float)
        world.append((patch, point, normal / np.linalg.norm(normal)))
    pairs: list[dict[str, Any]] = []
    for index, (left, left_point, left_normal) in enumerate(world):
        for right, right_point, right_normal in world[index + 1 :]:
            if left.link == right.link:
                continue
            dot = float(np.dot(left_normal, right_normal))
            gap = float(np.linalg.norm(right_point - left_point))
            if dot <= normal_dot_max and gap <= maximum_gap_m:
                pairs.append(
                    {
                        "patch_a": left.id,
                        "patch_b": right.id,
                        "normal_dot": dot,
                        "gap_m": gap,
                        "status": "geometric_opposition_only",
                    }
                )
    return pairs


def _world_patch_contacts(
    assembly: Assembly,
    patches: list[TactilePatchSpec],
) -> dict[str, tuple[TactilePatchSpec, np.ndarray, np.ndarray]]:
    """Resolve authored pad geometry into the solved assembly frame."""

    placements = assembly.solve()
    contacts: dict[str, tuple[TactilePatchSpec, np.ndarray, np.ndarray]] = {}
    for patch in patches:
        transform = placements.get(patch.link)
        if transform is None:
            raise ValueError(f"tactile patch {patch.id!r} references {patch.link!r}")
        matrix = np.asarray(transform.matrix, dtype=float)
        point = matrix @ np.array([*patch.position_m, 1.0], dtype=float)
        normal = matrix[:3, :3] @ np.asarray(patch.normal, dtype=float)
        contacts[patch.id] = (patch, point[:3], normal / np.linalg.norm(normal))
    return contacts


def _grasp_screen(
    assembly: Assembly,
    patches: list[TactilePatchSpec],
    screen: GraspScreenSpec,
    opposed_pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Screen one authored object-holding case against pad force evidence.

    The screen deliberately separates three claims: geometric opposition,
    frictional payload capacity, and all-wrench force closure.  The first two
    can establish a useful quasi-static design bound; none establishes a
    successful grasp, calibration, or a physical validation result.
    """

    world = _world_patch_contacts(assembly, patches)
    selected: list[tuple[TactilePatchSpec, np.ndarray, np.ndarray]] = []
    missing: list[dict[str, Any]] = []
    for patch_id in screen.tactile_patch_ids:
        item = world.get(patch_id)
        if item is None:
            missing.append(
                {
                    "code": "grasp_patch_unknown",
                    "screen": screen.id,
                    "patch": patch_id,
                    "required_for": "contact geometry and force screen",
                }
            )
            continue
        patch, _point, _normal = item
        selected.append(item)
        if patch.geometry_status == "missing":
            missing.append(
                {
                    "code": "tactile_contact_geometry_missing",
                    "screen": screen.id,
                    "patch": patch.id,
                    "required_for": "contact location and normal",
                }
            )
        if patch.friction_mu is None or patch.friction_mu <= 0.0:
            missing.append(
                {
                    "code": "tactile_friction_missing",
                    "screen": screen.id,
                    "patch": patch.id,
                    "required_for": "frictional payload capacity",
                }
            )
        if (
            patch.maximum_normal_force_n is None
            or patch.normal_force_status == "missing"
        ):
            missing.append(
                {
                    "code": "contact_normal_force_missing",
                    "screen": screen.id,
                    "patch": patch.id,
                    "required_for": "force-limited payload capacity",
                }
            )

    selected_ids = {item[0].id for item in selected}
    opposing = [
        pair
        for pair in opposed_pairs
        if {str(pair["patch_a"]), str(pair["patch_b"])}.issubset(selected_ids)
    ]
    causes: list[str] = []
    if len(selected) != len(screen.tactile_patch_ids):
        causes.append("grasp_patch_unknown")
    if missing:
        causes.extend(sorted({str(item["code"]) for item in missing}))
    if not opposing:
        causes.append("no_geometrically_opposed_contact_pair")

    contacts: list[GraspContact] = []
    if not missing and len(selected) == len(screen.tactile_patch_ids):
        centre = np.asarray(screen.object_center_m, dtype=float)
        for patch, point, normal in selected:
            contacts.append(
                GraspContact(
                    id=patch.id,
                    position_m=tuple(float(value) for value in point - centre),
                    normal=tuple(float(value) for value in normal),
                    friction=float(patch.friction_mu),
                    maximum_normal_force_n=float(patch.maximum_normal_force_n),
                )
            )

    quality: dict[str, Any] | None = None
    hold: dict[str, Any] | None = None
    force_capacity: list[dict[str, Any]] = []
    if contacts:
        quality = grasp_quality(contacts)
        # ``pinch_force_required`` uses a common friction coefficient.  Taking
        # the weakest declared pad is conservative until a full contact-force
        # allocation is available.
        weakest_friction = min(item.friction for item in contacts)
        hold = pinch_force_required(
            object_mass_kg=screen.object_mass_kg,
            friction=weakest_friction,
            acceleration_m_s2=screen.acceleration_m_s2,
            safety_factor=screen.safety_factor,
            contacts=len(contacts),
        )
        required = float(hold["required_normal_force_n"])
        for contact in contacts:
            margin = contact.maximum_normal_force_n / required
            force_capacity.append(
                {
                    "patch": contact.id,
                    "maximum_normal_force_n": contact.maximum_normal_force_n,
                    "required_normal_force_n": required,
                    "margin": margin,
                    "passed": margin >= 1.0,
                }
            )
        if any(not item["passed"] for item in force_capacity):
            causes.append("contact_normal_force_insufficient")
        if screen.require_force_closure and not quality["force_closure"]:
            causes.append("force_closure_not_achieved")

    evaluated = bool(contacts)
    passed = evaluated and not causes
    return {
        "id": screen.id,
        "tactile_patch_ids": list(screen.tactile_patch_ids),
        "evaluated": evaluated,
        "passed": passed,
        "object": {
            "center_m": list(screen.object_center_m),
            "mass_kg": screen.object_mass_kg,
            "acceleration_m_s2": screen.acceleration_m_s2,
            "safety_factor": screen.safety_factor,
        },
        "opposed_contact_pairs": opposing,
        "force_closure": quality,
        "frictional_hold": hold,
        "contact_force_capacity": force_capacity,
        "causes": list(dict.fromkeys(causes)),
        "missing_evidence": missing,
        "fidelity": "declared_quasistatic_friction_cone_screen",
        "physical_validation": False,
        "not_included": [
            "object geometry intersection and contact reachability",
            "tendon-to-pad normal-force transmission",
            "dynamic slip, impact, rolling, and contact compliance",
            "tactile calibration or a physical grasp trial",
        ],
    }


def _tendon_mechanics(
    assembly: Assembly,
    group: TendonGroupSpec,
    *,
    maximum_tension_n: float,
) -> dict[str, Any]:
    """Screen one actual route for capacity, wrap loss, and bend radius.

    The route remains a piecewise-linear geometric model.  The turn at every
    interior point is therefore a stated proxy for wrap angle, not proof of a
    pulley/tendon contact patch.  That distinction is included in the output;
    the calculation is still useful because a route with a known ``mu`` and
    known bend radii should not discard those numbers before sizing its motor.
    """

    placements = assembly.solve()
    points: list[np.ndarray] = []
    for point in group.route_points:
        transform = placements.get(point.link)
        if transform is None:
            raise ValueError(
                f"tendon route {group.id!r} references missing link {point.link!r}"
            )
        world = transform.matrix @ np.array([*point.position_m, 1.0], dtype=float)
        points.append(world[:3])
    lengths = [
        float(np.linalg.norm(second - first))
        for first, second in zip(points, points[1:], strict=False)
    ]
    turns: list[float] = []
    for first, middle, last in zip(points, points[1:], points[2:], strict=False):
        incoming = middle - first
        outgoing = last - middle
        in_length = float(np.linalg.norm(incoming))
        out_length = float(np.linalg.norm(outgoing))
        if in_length <= 1e-9 or out_length <= 1e-9:
            raise ValueError(f"tendon route {group.id!r} has coincident route points")
        cosine = float(np.clip(np.dot(incoming, outgoing) / (in_length * out_length), -1.0, 1.0))
        turns.append(float(math.acos(cosine)))
    total_turn_rad = sum(turns)
    missing: list[dict[str, Any]] = []
    causes: list[str] = []
    if group.capstan_friction_mu is None:
        capstan_factor = None
        delivered_tension = None
        missing.append(
            {
                "code": "capstan_friction_missing",
                "required_for": "post-wrap tendon effort and joint-load screening",
            }
        )
    else:
        capstan_factor = math.exp(group.capstan_friction_mu * total_turn_rad)
        delivered_tension = maximum_tension_n / capstan_factor

    if group.cable_rated_tension_n is None:
        cable_capacity = {"evaluated": False, "passed": False, "rated_tension_n": None}
        missing.append(
            {
                "code": "cable_capacity_missing",
                "required_for": "tendon tensile safety screen",
            }
        )
    else:
        passed = maximum_tension_n <= group.cable_rated_tension_n
        cable_capacity = {
            "evaluated": True,
            "passed": passed,
            "rated_tension_n": group.cable_rated_tension_n,
            "maximum_tension_n": maximum_tension_n,
            "margin": group.cable_rated_tension_n / maximum_tension_n,
        }
        if not passed:
            causes.append("cable_capacity_exceeded")

    if group.minimum_bend_radius_m is None or not group.route_bend_radii_m:
        bend_radius = {"evaluated": False, "passed": False, "minimum_radius_m": None}
        missing.append(
            {
                "code": "route_bend_radius_missing",
                "required_for": "cable bend-life and routing screen",
            }
        )
    else:
        smallest = min(group.route_bend_radii_m)
        passed = smallest >= group.minimum_bend_radius_m
        bend_radius = {
            "evaluated": True,
            "passed": passed,
            "minimum_radius_m": group.minimum_bend_radius_m,
            "observed_minimum_radius_m": smallest,
            "radii_m": group.route_bend_radii_m,
        }
        if not passed:
            causes.append("minimum_bend_radius_violated")

    joint_capacity: list[dict[str, Any]] = []
    for joint in group.joints:
        required = joint.required_joint_torque_nm
        if required is None:
            joint_capacity.append(
                {
                    "joint": joint.joint,
                    "evaluated": False,
                    "required_joint_torque_nm": None,
                    "reason": "no authored joint output load",
                }
            )
            continue
        required_tension = required / joint.moment_arm_m
        if delivered_tension is None:
            joint_capacity.append(
                {
                    "joint": joint.joint,
                    "evaluated": False,
                    "required_joint_torque_nm": required,
                    "required_tension_n": required_tension,
                    "reason": "capstan friction is missing",
                }
            )
            continue
        passed = required_tension <= delivered_tension
        joint_capacity.append(
            {
                "joint": joint.joint,
                "evaluated": True,
                "passed": passed,
                "required_joint_torque_nm": required,
                "required_tension_n": required_tension,
                "available_tension_n": delivered_tension,
                "available_joint_torque_nm": delivered_tension * joint.moment_arm_m,
            }
        )
        if not passed:
            causes.append(f"joint_torque_insufficient:{joint.joint}")

    unevaluated = [item["joint"] for item in joint_capacity if not item["evaluated"]]
    if unevaluated:
        missing.append(
            {
                "code": "joint_tendon_load_missing",
                "joints": unevaluated,
                "required_for": "tendon joint-output capacity screen",
            }
        )
    complete = not missing
    passed = complete and not causes and all(
        item.get("passed", False) for item in joint_capacity
    )
    return {
        "path_length_m": sum(lengths),
        "segment_lengths_m": lengths,
        "turn_angles_rad": turns,
        "total_turn_rad": total_turn_rad,
        "maximum_motor_side_tension_n": maximum_tension_n,
        "capstan_factor": capstan_factor,
        "conservative_distal_tension_n": delivered_tension,
        "cable_capacity": cable_capacity,
        "bend_radius": bend_radius,
        "joint_capacity": joint_capacity,
        "complete": complete,
        "passed": passed,
        "causes": causes,
        "missing_evidence": missing,
        "fidelity": "estimated_polyline_route_and_capstan_screen",
        "not_included": [
            "pulley groove contact, wear, and derailment",
            "cable fatigue life and termination strength",
            "dynamic friction, compliance hysteresis, and backlash",
            "grasp mechanics or physical validation",
        ],
    }


@gated("end_effector.compile_end_effector_program")
def compile_end_effector_program(
    assembly: Assembly,
    specification: EndEffectorProgramSpec | dict[str, Any],
) -> tuple[Assembly, dict[str, Any]]:
    """Atomically add tendon hardware, tactile solids, and merged actuation."""

    spec = (
        specification
        if isinstance(specification, EndEffectorProgramSpec)
        else EndEffectorProgramSpec.model_validate(specification)
    )
    candidate = assembly.model_copy(deep=True)
    candidate.solve()
    existing_raw = candidate.parameter_records.get("actuation_program")
    existing = (
        ActuationProgramSpec.model_validate(existing_raw["specification"])
        if isinstance(existing_raw, dict) and isinstance(existing_raw.get("specification"), dict)
        else None
    )
    logical_to_compiled = candidate.parameter_records.get("joint_identity_map")
    logical_to_compiled = logical_to_compiled if isinstance(logical_to_compiled, dict) else {}
    target_logical = {joint.joint for group in spec.tendon_groups for joint in group.joints}
    target_compiled = {str(logical_to_compiled.get(joint, joint)) for joint in target_logical}

    old_bindings = [] if existing is None else list(existing.bindings)
    retained_bindings = [
        item
        for item in old_bindings
        if item.joint not in target_logical and item.joint not in target_compiled
    ]
    retained_actuator_ids = {item.actuator for item in retained_bindings}
    retained_stage_ids = {stage for item in retained_bindings for stage in item.stages}
    retained_route_ids = {route for item in retained_bindings for route in item.cable_routes}
    actuators = (
        []
        if existing is None
        else [item for item in existing.actuators if item.id in retained_actuator_ids]
    )
    stages = (
        []
        if existing is None
        else [item for item in existing.stages if item.id in retained_stage_ids]
    )
    routes = (
        []
        if existing is None
        else [item for item in existing.cable_routes if item.id in retained_route_ids]
    )
    bindings = list(retained_bindings)
    group_reports: list[dict[str, Any]] = []

    for group in spec.tendon_groups:
        motor_id = _attach_tendon_motor(candidate, group)
        actuator_id = f"tendon_actuator_{group.id}"
        stage_id = f"tendon_stage_{group.id}"
        route_id = f"tendon_route_{group.id}"
        max_tension = (
            (group.motor_peak_torque_nm or group.motor_rated_torque_nm)
            * group.reduction_ratio
            * group.efficiency
            / group.spool_radius_m
        )
        peak_tension = max_tension + float(group.pretension_n or 0.0)
        mechanics = _tendon_mechanics(
            candidate, group, maximum_tension_n=peak_tension
        )
        actuators.append(
            RotaryActuatorSpec(
                id=actuator_id,
                name=group.name,
                source_instance=motor_id,
                rated_torque_nm=group.motor_rated_torque_nm,
                peak_torque_nm=group.motor_peak_torque_nm,
                continuous_torque_nm=group.motor_continuous_torque_nm,
                continuous_torque_status=group.continuous_torque_status,
                capability_status=group.capability_status,
                mass_kg=group.motor_mass_kg,
                metadata={
                    "manufacturer": group.manufacturer,
                    "part_number": group.part_number,
                    "source_urls": group.source_urls,
                    "spool_radius_m": group.spool_radius_m,
                    "maximum_tendon_tension_n": max_tension,
                    "peak_tendon_tension_n": peak_tension,
                },
            )
        )
        stages.append(
            TransmissionStageSpec(
                id=stage_id,
                kind="rotary_ratio",
                technology="motor_reduction_and_spool",
                domain="rotary",
                ratio=group.reduction_ratio,
                efficiency=group.efficiency,
                capability_status=group.capability_status,
                metadata={"spool_radius_m": group.spool_radius_m},
            )
        )
        routes.append(
            CableRouteSpec(
                id=route_id,
                points=group.route_points,
                diameter_m=group.cable_diameter_m,
                pretension_n=group.pretension_n,
                axial_stiffness_n_m=group.axial_stiffness_n_m,
                route_status=group.route_status,
                metadata={
                    "group": group.id,
                    "capstan_friction_mu": group.capstan_friction_mu,
                    "capstan_evidence_status": group.capstan_evidence_status,
                },
            )
        )
        for index, joint in enumerate(group.joints):
            bindings.append(
                JointActuationSpec(
                    id=f"tendon_binding_{group.id}_{index}",
                    joint=joint.joint,
                    actuator=actuator_id,
                    stages=[stage_id],
                    cable_routes=[route_id],
                    direction=joint.direction,
                    tendon_coefficient=joint.direction * joint.moment_arm_m,
                    joint_effort_limit=max_tension * joint.moment_arm_m,
                    metadata={
                        "moment_arm_m": joint.moment_arm_m,
                        "maximum_angle_rad": joint.maximum_angle_rad,
                    },
                )
            )
        group_reports.append(
            {
                "id": group.id,
                "motor_instance": motor_id,
                "joint_count": len(group.joints),
                "maximum_tendon_tension_n": max_tension,
                "peak_tendon_tension_n": peak_tension,
                "maximum_joint_torques_nm": {
                    item.joint: max_tension * item.moment_arm_m for item in group.joints
                },
                "capstan_status": group.capstan_evidence_status,
                "route_mechanics": mechanics,
            }
        )

    tactile_records = [_apply_tactile_patch(candidate, patch) for patch in spec.tactile_patches]
    if bindings:
        program = ActuationProgramSpec(
            id=f"actuation_with_{spec.id}",
            name=f"Actuation with {spec.name}",
            coverage_required=spec.require_actuation_coverage,
            actuators=actuators,
            stages=stages,
            cable_routes=routes,
            bindings=bindings,
        )
        compiled, actuation = compile_actuation_program(candidate, program)
    else:
        # A tactile-only program is useful and must not require an invented
        # motor.  It changes contact geometry but makes no actuation claim.
        candidate.solve()
        compiled = candidate
        actuation = {
            "ok": True,
            "applicable": False,
            "detail": "tactile-only program; no actuation bindings requested",
        }
    opposing = _opposed_patch_pairs(
        compiled,
        spec.tactile_patches,
        normal_dot_max=spec.opposing_normal_dot_max,
        maximum_gap_m=spec.maximum_opposed_gap_m,
    )
    grasp_screens = [
        _grasp_screen(compiled, spec.tactile_patches, screen, opposing)
        for screen in spec.grasp_screens
    ]
    missing: list[dict[str, Any]] = []
    for group in spec.tendon_groups:
        mechanics = next(
            item["route_mechanics"] for item in group_reports if item["id"] == group.id
        )
        missing.extend(mechanics["missing_evidence"])
        if group.capstan_evidence_status == "missing":
            missing.append(
                {
                    "code": "capstan_friction_missing",
                    "group": group.id,
                    "required_for": "tension loss and backdrivability validation",
                }
            )
        missing.append(
            {
                "code": "tendon_wrap_contact_unvalidated",
                "group": group.id,
                "required_for": "routing wear and derailment qualification",
            }
        )
    for patch in spec.tactile_patches:
        if patch.calibration_status != "measured":
            missing.append(
                {
                    "code": "tactile_calibration_missing",
                    "patch": patch.id,
                    "required_for": "contact force measurement",
                }
            )
    for screen in grasp_screens:
        missing.extend(screen["missing_evidence"])
    grasp_screen_passed = bool(grasp_screens) and all(
        bool(item["passed"]) for item in grasp_screens
    )
    if spec.require_grasp_screen_pass and not grasp_screens:
        missing.append(
            {
                "code": "grasp_screen_missing",
                "required_for": "required quasi-static grasp screen",
            }
        )
    routed_coverage: list[dict[str, Any]] = []
    for group in spec.tendon_groups:
        route_ok = group.route_status != "missing"
        for joint in group.joints:
            routed_coverage.append(
                {
                    "logical_joint": joint.joint,
                    "compiled_joint": str(logical_to_compiled.get(joint.joint, joint.joint)),
                    "group": group.id,
                    "motor_instance": f"tendon_motor_{group.id}",
                    "route_status": group.route_status,
                    "packaged": route_ok,
                    "causes": [] if route_ok else ["tendon_route_status_missing"],
                }
            )
    report = {
        "ok": actuation.get("ok", False)
        and (not spec.require_grasp_screen_pass or grasp_screen_passed),
        "schema": "franklin.end_effector_program.v1",
        "program_id": spec.id,
        "specification_sha256": spec.content_sha256,
        "group_count": len(spec.tendon_groups),
        "tactile_patch_count": len(spec.tactile_patches),
        "groups": group_reports,
        "tendon_mechanics_complete": all(
            item["route_mechanics"]["complete"] for item in group_reports
        ),
        "tendon_mechanics_passed": all(
            item["route_mechanics"]["passed"] for item in group_reports
        ),
        "routed_joint_coverage": routed_coverage,
        "tactile_patches": tactile_records,
        "opposed_patch_pairs": opposing,
        "geometric_grasp_opposition": bool(opposing),
        "grasp_screens": grasp_screens,
        "grasp_screen_requested": bool(spec.grasp_screens),
        "grasp_screen_complete": bool(grasp_screens) and all(
            bool(item["evaluated"]) for item in grasp_screens
        ),
        "grasp_screen_passed": grasp_screen_passed,
        "require_grasp_screen_pass": spec.require_grasp_screen_pass,
        "actuation": actuation,
        "missing_evidence": missing,
        "fidelity": (
            "estimated_tendon_contact_and_quasistatic_grasp_screen"
            if grasp_screens
            else "estimated_tendon_and_compliant_contact"
        ),
        "physical_validation": False,
        "grasp_qualified": False,
    }
    report["artifact_sha256"] = _hash(report)
    compiled.parameter_records["end_effector_program"] = {
        "specification": spec.model_dump(mode="json"),
        "report": report,
    }
    return compiled, report


def end_effector_schema() -> dict[str, Any]:
    return EndEffectorProgramSpec.model_json_schema()


__all__ = [
    "EndEffectorProgramSpec",
    "GraspScreenSpec",
    "TactilePatchSpec",
    "TendonGroupSpec",
    "TendonJointSpec",
    "compile_end_effector_program",
    "end_effector_schema",
]
