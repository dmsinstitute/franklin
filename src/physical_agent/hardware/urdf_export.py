"""URDF of the live Studio assembly.

Authored machines already compile to MJCF. This writes the same mate tree as
URDF so a ROS 2 / MoveIt toolchain can consume the geometry. Collision is the
instance AABB; inertial tensors are brick estimates from that box. That is
estimated, not a calibrated plant, and not xacro.

``physical_validation`` stays false. This is a handoff, not a robot runtime.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .assembly import Assembly

SCHEMA_ID = "franklin.urdf_export.v1"


def _xml_text(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    )


def _rpy(matrix: np.ndarray) -> tuple[float, float, float]:
    """XYZ intrinsic Euler from a 4×4 pose. Matches Franklin ``Transform``."""

    r = matrix[:3, :3]
    sy = math.sqrt(float(r[0, 0]) ** 2 + float(r[1, 0]) ** 2)
    if sy > 1e-9:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        pitch = math.atan2(-float(r[2, 0]), sy)
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        roll = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        pitch = math.atan2(-float(r[2, 0]), sy)
        yaw = 0.0
    return (roll, pitch, yaw)


def _box_inertial(mass: float, size: tuple[float, float, float]) -> tuple[float, float, float]:
    sx, sy, sz = size
    ixx = mass * (sy * sy + sz * sz) / 12.0
    iyy = mass * (sx * sx + sz * sz) / 12.0
    izz = mass * (sx * sx + sy * sy) / 12.0
    return (ixx, iyy, izz)


def _link_box(instance: Any) -> tuple[float, float, float]:
    mesh = instance.part.mesh()
    low, high = mesh.bounds()
    return (
        max(float(high[0] - low[0]), 1e-6),
        max(float(high[1] - low[1]), 1e-6),
        max(float(high[2] - low[2]), 1e-6),
    )


@gated("physical_agent.hardware.urdf_export.export_assembly_urdf")
def export_assembly_urdf(
    assembly: Assembly,
    path: str | Path,
    *,
    poses: dict[str, float] | None = None,
    xacro: bool = False,
) -> dict[str, Any]:
    """Write a URDF of the live mate tree. Estimated collision boxes."""

    if not assembly.instances:
        raise ValueError("empty assembly; nothing to export as URDF")

    placements = assembly.solve(poses)
    tree = list(assembly.tree_mates())
    children = {mate.child for mate in tree}
    roots = [item.instance_id for item in assembly.instances if item.instance_id not in children]
    if not roots:
        raise ValueError("mate tree has no root; cannot emit a URDF")

    robot = ET.Element("robot", {"name": assembly.id or "franklin_assembly"})
    ET.SubElement(robot, "link", {"name": "world"})

    for instance in assembly.instances:
        size = _link_box(instance)
        mass = float(instance.part.estimated_mass_kg() or 0.0)
        if mass <= 0.0:
            mass = 1e-6
        ixx, iyy, izz = _box_inertial(mass, size)
        link = ET.SubElement(robot, "link", {"name": instance.instance_id})
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", {"value": f"{mass:.9g}"})
        ET.SubElement(
            inertial,
            "inertia",
            {
                "ixx": f"{ixx:.9g}",
                "ixy": "0",
                "ixz": "0",
                "iyy": f"{iyy:.9g}",
                "iyz": "0",
                "izz": f"{izz:.9g}",
            },
        )
        for tag in ("visual", "collision"):
            node = ET.SubElement(link, tag)
            geometry = ET.SubElement(node, "geometry")
            ET.SubElement(
                geometry,
                "box",
                {"size": " ".join(f"{v:.9g}" for v in size)},
            )

    world_joint = ET.SubElement(
        robot, "joint", {"name": "world_mount", "type": "fixed"}
    )
    ET.SubElement(world_joint, "parent", {"link": "world"})
    ET.SubElement(world_joint, "child", {"link": roots[0]})
    root_pose = placements[roots[0]].matrix
    xyz = root_pose[:3, 3]
    rpy = _rpy(root_pose)
    ET.SubElement(
        world_joint,
        "origin",
        {
            "xyz": " ".join(f"{float(v):.9g}" for v in xyz),
            "rpy": " ".join(f"{v:.9g}" for v in rpy),
        },
    )

    revolute = 0
    prismatic = 0
    fixed = 1
    for mate in tree:
        kind = mate.joint if mate.joint in {"revolute", "prismatic", "fixed"} else "fixed"
        if kind == "revolute":
            revolute += 1
        elif kind == "prismatic":
            prismatic += 1
        else:
            fixed += 1
            kind = "fixed"
        joint = ET.SubElement(
            robot, "joint", {"name": f"{mate.parent}__{mate.child}", "type": kind}
        )
        ET.SubElement(joint, "parent", {"link": mate.parent})
        ET.SubElement(joint, "child", {"link": mate.child})
        parent_T = placements[mate.parent].matrix
        child_T = placements[mate.child].matrix
        relative = np.linalg.inv(parent_T) @ child_T
        ET.SubElement(
            joint,
            "origin",
            {
                "xyz": " ".join(f"{float(v):.9g}" for v in relative[:3, 3]),
                "rpy": " ".join(f"{v:.9g}" for v in _rpy(relative)),
            },
        )
        axis = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}.get(
            str(getattr(mate, "joint_axis", "z") or "z"), "0 0 1"
        )
        if kind in {"revolute", "prismatic"}:
            ET.SubElement(joint, "axis", {"xyz": axis})
            limits = mate.limits
            if limits == (0.0, 0.0):
                limits = (-math.pi, math.pi) if kind == "revolute" else (0.0, 1.0)
            ET.SubElement(
                joint,
                "limit",
                {
                    "lower": f"{float(limits[0]):.9g}",
                    "upper": f"{float(limits[1]):.9g}",
                    "effort": "0",
                    "velocity": "0",
                },
            )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = _xml_text(robot)
    target.write_text(text, encoding="utf-8")
    ET.parse(target)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    extra_roots = [name for name in roots[1:]]
    xacro_path = None
    xacro_sha = None
    if xacro:
        xacro_path, xacro_sha = _write_xacro_wrapper(target, assembly.id or "franklin_assembly")
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "format": "urdf",
        "path": str(target.resolve()),
        "sha256": digest,
        "bytes": len(text.encode("utf-8")),
        "xacro_path": xacro_path,
        "xacro_sha256": xacro_sha,
        "link_count": len(assembly.instances),
        "joint_count": len(tree) + 1,
        "revolute": revolute,
        "prismatic": prismatic,
        "fixed": fixed,
        "extra_roots": extra_roots,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Live mate-tree URDF. Collision/visual are instance AABBs; inertia "
            "is a brick estimate. Optional xacro is a property wrapper around "
            "the same estimated URDF, not a ROS 2 package or MoveIt config."
        ),
    }


def _write_xacro_wrapper(urdf_path: Path, robot_name: str) -> tuple[str, str]:
    """Emit a xacro that includes the URDF. Not a ROS package."""

    target = urdf_path.with_suffix(".urdf.xacro")
    text = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="{robot_name}">\n'
        '  <xacro:property name="franklin_estimated" value="true"/>\n'
        f'  <xacro:include filename="{urdf_path.name}"/>\n'
        "</robot>\n"
    )
    target.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(target.resolve()), digest


__all__ = ["SCHEMA_ID", "export_assembly_urdf"]
