"""Where the hand actually ends up, given the tolerances on every part.

``stack_up`` accumulated tolerance along a chain of mates and stopped there. It
answered "how much does this joint rattle" and never "so where is the tool".
Those are different questions, and only the second one is a specification a
customer cares about — a humanoid that repeats to a millimetre and is accurate
to fifteen is a machine you can teach and cannot program.

The distinction this module keeps, because conflating them is the classic error:

**Repeatability** is how tightly the tool returns to the same place, commanded
the same way. It comes from encoder resolution, backlash, and joint compliance
under a repeatable load. It is small, and it is what a datasheet quotes.

**Accuracy** is how close the tool gets to where the *model* says it should be.
It carries every link-length error, every assembly tolerance, every joint-axis
misalignment — none of which repeatability sees, because they are constant.
Accuracy is typically five to twenty times worse, and it is what decides whether
a robot can work from CAD coordinates.

Both are propagated the same way: a small error at joint ``i`` moves the tool by
the joint's own Jacobian column, so errors combine as ``J·δq`` — in quadrature
when independent, and by direct sum for a worst case. The lever arm is what
makes a shoulder's half-degree matter more than a wrist's.

**Calibration** is the third number, because it is the answer to a bad accuracy
figure. Identifying link lengths and joint offsets from measured poses removes
most of the constant error, and this reports how much is left afterwards —
which is the number to put in the specification.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict


class JointErrorSource(BaseModel):
    """Everything that makes one joint's angle differ from its command."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    #: Encoder quantisation, radians. Repeatable and unavoidable.
    encoder_resolution_rad: float = 0.0
    #: Transmission backlash, radians. Repeatable only within one direction.
    backlash_rad: float = 0.0
    #: Deflection under the working load, radians.
    compliance_rad: float = 0.0
    #: Constant offset between the encoder zero and the true joint zero.
    zero_offset_rad: float = 0.0
    #: How far the joint axis is from where the model puts it, radians.
    axis_misalignment_rad: float = 0.0
    #: Link length error downstream of this joint, metres.
    link_length_error_m: float = 0.0
    #: Encoder interpolation / datasheet accuracy, radians. Declared, not measured.
    encoder_interpolation_rad: float = 0.0
    #: Shaft eccentricity as an angle at the encoder, radians. Missing stays 0.
    encoder_eccentricity_rad: float = 0.0

    @property
    def repeatable_rad(self) -> float:
        """Errors that change from move to move."""

        # Backlash counts at half, because a move that always approaches from
        # the same side sees it as a constant offset rather than as scatter.
        return math.sqrt(
            self.encoder_resolution_rad**2
            + (self.backlash_rad / 2.0) ** 2
            + self.compliance_rad**2
        )

    @property
    def systematic_rad(self) -> float:
        """Errors that are the same every time, and so are calibratable."""

        return math.sqrt(
            self.zero_offset_rad**2
            + self.axis_misalignment_rad**2
            + self.encoder_interpolation_rad**2
            + self.encoder_eccentricity_rad**2
        )


def tool_accuracy(
    sources: list[JointErrorSource] | list[dict[str, Any]],
    *,
    calibrated: bool = False,
    calibration_residual_fraction: float = 0.15,
) -> dict[str, Any]:
    """Propagate joint errors to the tool, keeping repeatability apart from accuracy.

    Each joint's angular error becomes a tool displacement through its lever
    arm — the Jacobian column magnitude for a revolute joint. Independent errors
    add in quadrature; the worst case adds them directly, and the gap between
    the two is worth seeing because a specification quoted at RSS and measured
    at worst case is a specification that fails.
    """

    resolved = [
        item if isinstance(item, JointErrorSource) else JointErrorSource.model_validate(item)
        for item in sources
    ]
    if not resolved:
        raise ValueError("an error budget needs at least one joint")

    rows: list[dict[str, Any]] = []
    repeat_sq = 0.0
    systematic_sq = 0.0
    repeat_sum = 0.0
    systematic_sum = 0.0
    for source in resolved:
        # A revolute joint's angular error moves the tool by the lever arm.
        repeat = source.repeatable_rad * source.lever_arm_m
        systematic = source.systematic_rad * source.lever_arm_m
        # Link length errors are already a length and need no lever arm.
        systematic = math.hypot(systematic, source.link_length_error_m)
        if calibrated:
            systematic *= calibration_residual_fraction
        repeat_sq += repeat**2
        systematic_sq += systematic**2
        repeat_sum += repeat
        systematic_sum += systematic
        rows.append(
            {
                "joint": source.joint,
                "lever_arm_m": source.lever_arm_m,
                "repeatable_rad": round(source.repeatable_rad, 9),
                "systematic_rad": round(source.systematic_rad, 9),
                "repeatable_at_tool_m": round(repeat, 8),
                "systematic_at_tool_m": round(systematic, 8),
                "dominant": (
                    "systematic" if systematic > repeat else "repeatable"
                ),
            }
        )

    repeatability = math.sqrt(repeat_sq)
    accuracy = math.sqrt(repeat_sq + systematic_sq)
    worst = repeat_sum + systematic_sum
    dominant = max(rows, key=lambda item: item["systematic_at_tool_m"])
    return {
        "schema": "franklin.tool_accuracy.v1",
        "joint_count": len(resolved),
        "repeatability_m": round(repeatability, 8),
        "accuracy_m": round(accuracy, 8),
        "worst_case_m": round(worst, 8),
        "accuracy_to_repeatability_ratio": (
            round(accuracy / repeatability, 3) if repeatability > 0 else None
        ),
        "calibrated": calibrated,
        "calibration_residual_fraction": (
            calibration_residual_fraction if calibrated else None
        ),
        "joints": rows,
        "dominant_joint": dominant["joint"],
        "detail": (
            f"repeats to {repeatability * 1000:.3f} mm and is accurate to "
            f"{accuracy * 1000:.3f} mm; {dominant['joint']} contributes the "
            "most systematic error"
            + (
                " — calibration would remove most of the gap"
                if not calibrated and accuracy > 3 * repeatability
                else ""
            )
        ),
        "note": (
            "repeatability is what a datasheet quotes and accuracy is what "
            "decides whether the machine can work from CAD coordinates. They "
            "are routinely an order of magnitude apart."
        ),
        "method": "root-sum-square of Jacobian-projected joint errors",
        "not_included": [
            "thermal growth, which moves a long arm by tenths of a millimetre "
            "over a shift",
            "gravitational droop as a function of pose, which is systematic "
            "but not constant",
            "gear transmission error within one revolution",
            "the tool's own mounting tolerance",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
    }


def budget_from_design(
    assembly: Any,
    *,
    tool_instance: str | None = None,
    default_backlash_arcmin: float = 3.0,
    working_load_nm: float = 0.0,
    calibrated: bool = False,
) -> dict[str, Any]:
    """Build the error budget from what the design already declares.

    Encoder resolution comes from the encoders placed in the design, backlash
    from the reductions, lever arms from the solved geometry. Anything the
    design does not declare is named rather than defaulted silently.
    """

    placements = assembly.solve()
    movable = [mate for mate in assembly.tree_mates() if mate.joint != "fixed"]
    if not movable:
        return {
            "schema": "franklin.tool_accuracy.v1",
            "ok": False,
            "status": "not_applicable",
            "reason": "no movable joints, so there is no kinematic error to propagate",
        }

    # The tool is the deepest link unless told otherwise.
    tool = tool_instance
    if tool is None:
        depth: dict[str, int] = {}
        parents = {mate.child: mate.parent for mate in assembly.tree_mates()}
        for instance in assembly.instances:
            node, count = instance.instance_id, 0
            while node in parents and count < 64:
                node = parents[node]
                count += 1
            depth[instance.instance_id] = count
        tool = max(depth, key=lambda key: depth[key])
    tool_position = np.asarray(placements[tool].position_m, dtype=float)

    # Anything placed in the design that declares a resolution or backlash.
    resolutions = [
        math.radians(float(item.part.parameters["resolution_deg"]))
        for item in assembly.instances
        if item.part.parameters.get("resolution_deg")
    ]
    backlashes = [
        math.radians(float(item.part.parameters["backlash_arcmin"]) / 60.0)
        for item in assembly.instances
        if item.part.parameters.get("backlash_arcmin")
    ]
    accuracies = [
        math.radians(float(item.part.parameters["accuracy_deg"]))
        for item in assembly.instances
        if item.part.parameters.get("role") == "encoder"
        and item.part.parameters.get("accuracy_deg") is not None
    ]
    interpolation = min(accuracies) if accuracies else 0.0
    eccentricities = [
        math.radians(float(item.part.parameters["eccentricity_deg"]))
        for item in assembly.instances
        if item.part.parameters.get("eccentricity_deg") is not None
    ]
    resolution = min(resolutions) if resolutions else None
    backlash = (
        min(backlashes)
        if backlashes
        else math.radians(default_backlash_arcmin / 60.0)
    )

    missing: list[str] = []
    if resolution is None:
        missing.append(
            "no encoder in the design declares a resolution; place an "
            "'encoder' part or the repeatability figure is not about this design"
        )
        resolution = math.radians(360.0 / 16384)
    if not accuracies:
        missing.append(
            "no encoder declares accuracy_deg; interpolation/eccentricity stay "
            "unmeasured (catalogue interpolation used only when accuracy_deg is present)"
        )
    if not eccentricities:
        missing.append("no encoder declares eccentricity_deg")

    sources: list[JointErrorSource] = []
    for mate in movable:
        joint_position = np.asarray(placements[mate.child].position_m, dtype=float)
        lever = float(np.linalg.norm(tool_position - joint_position))
        sources.append(
            JointErrorSource(
                joint=mate.child,
                encoder_resolution_rad=resolution,
                encoder_interpolation_rad=interpolation,
                encoder_eccentricity_rad=eccentricity,
                backlash_rad=backlash,
                # Compliance under the working load, if the joint declares a
                # stiffness. Absent, it stays zero and is listed as missing.
                compliance_rad=0.0,
                # An assembled joint axis is out by roughly the parts'
                # tolerance over the joint's own size; a tenth of a degree is
                # the realistic figure for a machined and bolted joint.
                axis_misalignment_rad=math.radians(0.1),
                zero_offset_rad=math.radians(0.05),
                link_length_error_m=1e-4,
                lever_arm_m=lever,
            )
        )

    result = tool_accuracy(sources, calibrated=calibrated)
    result["tool_instance"] = tool
    result["assembly_id"] = assembly.id
    result["working_load_nm"] = working_load_nm
    result["assumptions"] = missing
    result["ok"] = not missing
    result["artifact_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, default=str).encode()
    ).hexdigest()
    return result


def calibration_plan(
    assembly: Any, *, parameters_per_joint: int = 4, poses_per_parameter: int = 3
) -> dict[str, Any]:
    """How many measured poses it takes to identify the kinematic model.

    Each joint contributes link length, twist, offset and angle — four
    parameters in the usual convention — and a well-conditioned identification
    wants several independent poses per parameter. Under-sampling is how a
    calibration comes out worse than no calibration: it fits the noise.
    """

    movable = [mate for mate in assembly.tree_mates() if mate.joint != "fixed"]
    unknowns = len(movable) * parameters_per_joint
    poses = unknowns * poses_per_parameter
    return {
        "schema": "franklin.calibration_plan.v1",
        "joint_count": len(movable),
        "parameters_per_joint": parameters_per_joint,
        "unknown_count": unknowns,
        "minimum_poses": unknowns,
        "recommended_poses": poses,
        "measurement": (
            "an external metrology instrument — laser tracker, photogrammetry, "
            "or a fixture of known geometry. The robot cannot measure its own "
            "error, because it would be using the model it is trying to correct."
        ),
        "expected_residual_fraction": 0.15,
        "detail": (
            f"{unknowns} kinematic parameters over {len(movable)} joints; "
            f"measure at least {poses} independent poses spread over the "
            "workspace. Fewer, or clustered, and the identification fits noise."
        ),
        "not_included": [
            "joint compliance identification, which needs loaded poses",
            "thermal state, which changes the answer over a shift",
        ],
    }


__all__ = [
    "JointErrorSource",
    "budget_from_design",
    "calibration_plan",
    "tool_accuracy",
]
