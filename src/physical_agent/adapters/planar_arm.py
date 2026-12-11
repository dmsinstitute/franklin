"""Deterministic planar 2-DOF arm verification and analytic scene synthesis.

This adapter evaluates forward-reach feasibility with joint limits. It is not
an IK solver claim for arbitrary 3D robots; unresolved: no dynamics, no motor
sizing evidence, no CadQuery meshes unless a later adapter supplies them.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from physical_agent.agent.design import (
    DesignFinding,
    DesignGoal,
    DesignParameters,
    DesignProposal,
)
from physical_agent.adapters.cad import AnalyticCadAdapter, CadPartRequest
from physical_agent.adapters.types import Vector3


def _distance_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def planar_workspace_radii(params: DesignParameters) -> tuple[float, float]:
    """Return (r_min, r_max) for a planar 2R arm ignoring joint limits."""

    l1 = float(params.l1_m)
    l2 = float(params.l2_m)
    return (abs(l1 - l2), l1 + l2)


def solve_planar_ik(
    params: DesignParameters,
    *,
    base_m: Sequence[float],
    target_m: Sequence[float],
) -> dict[str, Any] | None:
    """Closed-form planar IK in the XY plane. Returns None if unreachable."""

    dx = float(target_m[0]) - float(base_m[0])
    dy = float(target_m[1]) - float(base_m[1])
    r = math.hypot(dx, dy)
    l1 = float(params.l1_m)
    l2 = float(params.l2_m)
    if r > l1 + l2 + 1e-9 or r < abs(l1 - l2) - 1e-9:
        return None
    cos_q2 = (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    q2 = math.acos(cos_q2)
    q1 = math.atan2(dy, dx) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    limit = math.radians(float(params.joint_limit_deg))
    if abs(q1) > limit + 1e-9 or abs(q2) > limit + 1e-9:
        # Try elbow-down configuration.
        q2_alt = -q2
        q1_alt = math.atan2(dy, dx) - math.atan2(
            l2 * math.sin(q2_alt), l1 + l2 * math.cos(q2_alt)
        )
        if abs(q1_alt) <= limit + 1e-9 and abs(q2_alt) <= limit + 1e-9:
            q1, q2 = q1_alt, q2_alt
        else:
            return {
                "reachable_ignoring_limits": True,
                "within_joint_limits": False,
                "q1_rad": q1,
                "q2_rad": q2,
                "limit_rad": limit,
            }
    return {
        "reachable_ignoring_limits": True,
        "within_joint_limits": True,
        "q1_rad": q1,
        "q2_rad": q2,
        "limit_rad": limit,
    }


def verify_planar_arm_proposal(
    goal: DesignGoal | Mapping[str, Any],
    proposal: DesignProposal | Mapping[str, Any],
) -> dict[str, Any]:
    """Deterministic reach / bound checks for a planar arm proposal."""

    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    typed = (
        proposal
        if isinstance(proposal, DesignProposal)
        else DesignProposal.model_validate(proposal)
    )
    params = typed.parameters
    findings: list[DesignFinding] = []

    for name, length in (("l1_m", params.l1_m), ("l2_m", params.l2_m)):
        if length < typed_goal.min_link_length_m - 1e-12:
            findings.append(
                DesignFinding(
                    code="link_too_short",
                    status="fail",
                    subject=name,
                    detail=f"{name} below min_link_length_m",
                    evidence={"length_m": length, "min_m": typed_goal.min_link_length_m},
                )
            )
        elif length > typed_goal.max_link_length_m + 1e-12:
            findings.append(
                DesignFinding(
                    code="link_too_long",
                    status="fail",
                    subject=name,
                    detail=f"{name} above max_link_length_m",
                    evidence={"length_m": length, "max_m": typed_goal.max_link_length_m},
                )
            )
        else:
            findings.append(
                DesignFinding(
                    code="link_within_bounds",
                    status="pass",
                    subject=name,
                    detail="link length within authored bounds",
                    evidence={"length_m": length},
                )
            )

    r_min, r_max = planar_workspace_radii(params)
    target_r = _distance_xy(typed_goal.target_m, typed_goal.base_m)
    ik = solve_planar_ik(params, base_m=typed_goal.base_m, target_m=typed_goal.target_m)
    if ik is None:
        findings.append(
            DesignFinding(
                code="target_unreachable",
                status="fail",
                subject="end_effector",
                detail="target outside planar 2R workspace annulus",
                evidence={
                    "target_radius_m": target_r,
                    "r_min_m": r_min,
                    "r_max_m": r_max,
                },
            )
        )
    elif not ik.get("within_joint_limits", False):
        findings.append(
            DesignFinding(
                code="target_unreachable",
                status="fail",
                subject="joint_limits",
                detail="analytic IK solution violates joint_limit_deg",
                evidence=ik,
            )
        )
    else:
        findings.append(
            DesignFinding(
                code="target_reachable",
                status="pass",
                subject="end_effector",
                detail="target inside workspace and joint limits",
                evidence={
                    "target_radius_m": target_r,
                    "r_min_m": r_min,
                    "r_max_m": r_max,
                    **ik,
                },
            )
        )

    passed = all(item.status == "pass" for item in findings)
    return {
        "schema_version": "1.0",
        "adapter": "planar_2dof_arm",
        "passed": passed,
        "seed": typed.seed,
        "proposal_sha256": typed.proposal_sha256,
        "findings": [item.model_dump(mode="json") for item in findings],
        "assumptions": [
            "Planar 2R kinematics in the XY plane; Z is display-only.",
            "Closed-form IK is analytic; not a claim of motor torque feasibility.",
            "Link/base geometry is generative analytic solids, not measured hardware.",
        ],
    }


def _pose_points(
    goal: DesignGoal,
    params: DesignParameters,
    q1: float,
    q2: float,
) -> dict[str, list[float]]:
    base = [float(goal.base_m[0]), float(goal.base_m[1]), float(goal.base_m[2])]
    j1 = list(base)
    j2 = [
        base[0] + params.l1_m * math.cos(q1),
        base[1] + params.l1_m * math.sin(q1),
        base[2],
    ]
    ee = [
        j2[0] + params.l2_m * math.cos(q1 + q2),
        j2[1] + params.l2_m * math.sin(q1 + q2),
        base[2],
    ]
    return {"base": base, "joint1": j1, "joint2": j2, "ee": ee}


def build_planar_arm_scene(
    goal: DesignGoal | Mapping[str, Any],
    proposal: DesignProposal | Mapping[str, Any],
    *,
    verification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an analytic viewer scene for a planar arm proposal."""

    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    typed = (
        proposal
        if isinstance(proposal, DesignProposal)
        else DesignProposal.model_validate(proposal)
    )
    params = typed.parameters
    ik = None
    if verification:
        for finding in verification.get("findings") or []:
            if finding.get("code") == "target_reachable" and finding.get("status") == "pass":
                ik = finding.get("evidence") or {}
                break
    if ik is None:
        solved = solve_planar_ik(
            params, base_m=typed_goal.base_m, target_m=typed_goal.target_m
        )
        if solved and solved.get("within_joint_limits"):
            ik = solved
        else:
            ik = {"q1_rad": math.radians(35.0), "q2_rad": math.radians(-40.0)}
    points = _pose_points(typed_goal, params, float(ik["q1_rad"]), float(ik["q2_rad"]))
    section = float(params.link_section_m)
    base_size = [float(v) for v in params.base_size_m]

    def link_box(start: list[float], end: list[float], color: str, object_id: str, kind: str):
        mid = [0.5 * (start[i] + end[i]) for i in range(3)]
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        radius = 0.5 * section
        # Axis-aligned envelope that contains the oriented link cylinder.
        mins = [min(start[i], end[i]) - radius for i in range(3)]
        maxs = [max(start[i], end[i]) + radius for i in range(3)]
        size = [maxs[i] - mins[i] for i in range(3)]
        center = [0.5 * (mins[i] + maxs[i]) for i in range(3)]
        return {
            "id": object_id,
            "kind": kind,
            "label": object_id.replace("_", " "),
            "color_hex": color,
            "geometry": {"primitive": "box", "bounding_box_m": size},
            "pose": {"position_m": center},
            "support": {"kind": "attached", "object_id": "arm_base", "clearance_m": 0.35},
            "display": [
                {
                    "primitive": "cylinder",
                    "center_m": mid,
                    "axis": [
                        (end[0] - start[0]) or 1e-6,
                        (end[1] - start[1]),
                        0.0,
                    ],
                    "radius_m": radius,
                    "length_m": max(length, 1e-4),
                    "color_hex": color,
                }
            ],
        }

    objects = [
        {
            "id": "arm_base",
            "kind": "structural_base",
            "label": "Arm base",
            "color_hex": "#30363A",
            "geometry": {"primitive": "box", "bounding_box_m": base_size},
            "pose": {
                "position_m": [
                    points["base"][0],
                    points["base"][1],
                    0.5 * base_size[2],
                ]
            },
            "support": {"kind": "workspace_surface"},
            "display": [
                {
                    "primitive": "box",
                    "center_m": [
                        points["base"][0],
                        points["base"][1],
                        0.5 * base_size[2],
                    ],
                    "size_m": base_size,
                    "color_hex": "#30363A",
                }
            ],
        },
        link_box(points["joint1"], points["joint2"], "#66737A", "arm_link_1", "arm_link"),
        link_box(points["joint2"], points["ee"], "#89946B", "arm_link_2", "arm_link"),
        {
            "id": "arm_joint_1",
            "kind": "revolute_joint",
            "label": "Shoulder joint",
            "color_hex": "#B3A06A",
            "geometry": {"primitive": "box", "bounding_box_m": [section, section, section]},
            "pose": {"position_m": points["joint1"]},
            "support": {"kind": "object", "object_id": "arm_base"},
            "display": [
                {
                    "primitive": "cylinder",
                    "center_m": points["joint1"],
                    "axis": [0.0, 0.0, 1.0],
                    "radius_m": 0.6 * section,
                    "length_m": section,
                    "color_hex": "#B3A06A",
                }
            ],
        },
        {
            "id": "arm_joint_2",
            "kind": "revolute_joint",
            "label": "Elbow joint",
            "color_hex": "#B3A06A",
            "geometry": {"primitive": "box", "bounding_box_m": [section, section, section]},
            "pose": {"position_m": points["joint2"]},
            "support": {"kind": "attached", "object_id": "arm_link_1", "clearance_m": 0.05},
            "display": [
                {
                    "primitive": "cylinder",
                    "center_m": points["joint2"],
                    "axis": [0.0, 0.0, 1.0],
                    "radius_m": 0.55 * section,
                    "length_m": section,
                    "color_hex": "#B3A06A",
                }
            ],
        },
        {
            "id": "end_effector",
            "kind": "end_effector",
            "label": "End effector",
            "color_hex": "#C75B3C",
            "geometry": {
                "primitive": "box",
                "bounding_box_m": [1.2 * section, 1.2 * section, 1.2 * section],
            },
            "pose": {"position_m": points["ee"]},
            "support": {"kind": "attached", "object_id": "arm_link_2", "clearance_m": 0.05},
            "display": [
                {
                    "primitive": "box",
                    "center_m": points["ee"],
                    "size_m": [1.2 * section, 1.2 * section, 1.2 * section],
                    "color_hex": "#C75B3C",
                }
            ],
        },
        {
            "id": "design_target",
            "kind": "design_target",
            "label": "Design target",
            "color_hex": "#D7F24A",
            "geometry": {"primitive": "box", "bounding_box_m": [0.02, 0.02, 0.02]},
            "pose": {"position_m": list(typed_goal.target_m)},
            "support": {"kind": "workspace_surface"},
            "display": [
                {
                    "primitive": "box",
                    "center_m": list(typed_goal.target_m),
                    "size_m": [0.02, 0.02, 0.02],
                    "color_hex": "#D7F24A",
                }
            ],
        },
    ]

    return {
        "schema_version": "1.0",
        "scene_id": f"planar_arm_{typed.design_id}",
        "seed": typed.seed,
        "frame": "bench_world",
        "representation": "analytic_aabb",
        "visualization": {
            "profile": "mechanical_concept_v2",
            "fidelity": "estimated",
            "source_unit": "m",
            "assumptions": [
                "Motor housing, bearing caps, fasteners, cable routing, and gripper details are estimated for visualization only.",
                "Link centerlines and joint locations are derived from the verified analytic kinematics.",
                "Manufacturing geometry remains the hashed analytic CAD artifacts, not the display mesh.",
            ],
        },
        "description": (
            "Generative planar 2-DOF arm review scene from a design session proposal."
        ),
        "camera": {
            "eye_m": [0.45, -0.55, 0.35],
            "target_m": [0.12, 0.0, 0.08],
            "up": [0.0, 0.0, 1.0],
        },
        "workspace_surface": {
            "id": "workbench",
            "kind": "table",
            "label": "Design bench",
            "z_m": 0.0,
            "center_m": [0.12, 0.0, 0.0],
            "size_m": [0.7, 0.55],
            "thickness_m": 0.04,
            "color_hex": "#777A73",
        },
        "drive_train": {
            "id": "planar_arm_chain",
            "motor_id": "arm_joint_1",
            "drive_pulley_id": "arm_joint_1",
            "idler_id": "arm_joint_2",
            "belt_id": "arm_link_1",
            "clamp_id": "arm_link_2",
            "carriage_id": "end_effector",
            "shaft_axis": [0.0, 0.0, 1.0],
            "idler_axis": [0.0, 0.0, 1.0],
            "drive_pitch_radius_m": 0.01,
            "idler_radius_m": 0.01,
            "belt_cut_length_m": float(params.l1_m + params.l2_m + 0.2),
            "belt_spans_m": [
                {
                    "id": "link1_span",
                    "start_m": points["joint1"],
                    "end_m": points["joint2"],
                },
                {
                    "id": "link2_span",
                    "start_m": points["joint2"],
                    "end_m": points["ee"],
                },
            ],
        },
        "scene_objects": objects,
    }


def generate_arm_cad_artifacts(
    proposal: DesignProposal,
    output_dir: str,
) -> list[dict[str, Any]]:
    """Generate hashed analytic STL artifacts for custom arm links."""

    adapter = AnalyticCadAdapter()
    params = proposal.parameters
    artifacts = []
    for part_id, length in (
        ("arm_link_1", params.l1_m),
        ("arm_link_2", params.l2_m),
    ):
        # Reuse bracket-like L or simple box via frame kind with link dimensions.
        request = CadPartRequest(
            part_id=part_id,
            part_kind="frame",
            dimensions_m=Vector3(float(length), float(params.link_section_m), float(params.link_section_m)),
            seed=proposal.seed,
            source_revision="design-planar-arm-v1",
            parameters={"role": "arm_link", "length_m": float(length)},
        )
        artifact = adapter.generate(request)
        stl_path, manifest_path = artifact.write_to(output_dir)
        artifacts.append(
            {
                "part_id": part_id,
                "backend": artifact.backend,
                "mesh": stl_path.name,
                "mesh_sha256": artifact.mesh_sha256,
                "dimension_manifest": manifest_path.name,
            }
        )
    return artifacts


__all__ = [
    "build_planar_arm_scene",
    "generate_arm_cad_artifacts",
    "planar_workspace_radii",
    "solve_planar_ik",
    "verify_planar_arm_proposal",
]
