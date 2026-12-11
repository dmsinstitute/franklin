"""The bounded capability surface exposed to a planner.

This is the contract an external model will be given in Week 3.  It is a typed
catalogue, not free-form shell access: a planner may only emit operations whose
``kind`` appears here, and every emitted operation is validated against the
schema before anything is actuated.

The catalogue is generated from the operation classes themselves, so a tool
description can never drift from the code that executes it.
"""

from __future__ import annotations

from typing import Any

from physical_agent.sim.scene import BlockMoveScene
from physical_agent.sim.state import ObservedState

from .operations import OPERATION_TYPES, build_operation

TOOL_DESCRIPTIONS: dict[str, str] = {
    "move_tcp": (
        "Drive the tool-centre point to a Cartesian target inside the gantry "
        "workspace. Fails if the target is out of range or the servo stalls."
    ),
    "set_gripper": (
        "Command a gripper aperture in metres. Set expect_force_closure when "
        "closing onto an object, so a stalled servo counts as a grasp."
    ),
    "grasp_block": (
        "Align above the block at its measured pose, descend, close, and lift. "
        "Fails if the approach is obstructed or the object does not rise."
    ),
    "place_block": (
        "Carry a held object to a target XY at transit height, lower, release, "
        "and retreat. Requires the object to be held."
    ),
}


def capability_catalogue() -> list[dict[str, Any]]:
    """Typed tool definitions, including declared failure and recovery modes."""

    catalogue: list[dict[str, Any]] = []
    for kind, model in sorted(OPERATION_TYPES.items()):
        schema = model.model_json_schema()
        defaults = model.model_construct()
        catalogue.append(
            {
                "name": kind,
                "description": TOOL_DESCRIPTIONS.get(kind, model.__doc__ or ""),
                "input_schema": schema,
                "failure_modes": list(getattr(defaults, "failure_modes", ()) or ()),
                "recovery_options": list(
                    getattr(defaults, "recovery_options", ()) or ()
                ),
            }
        )
    return catalogue


def scene_capabilities(scene: BlockMoveScene) -> dict[str, Any]:
    """Static, machine-readable limits a planner must respect."""

    manifest = scene.as_manifest()
    return {
        "workspace_m": manifest["workspace_m"],
        "container_interior_bounds_m": manifest["container_interior_bounds_m"],
        "gripper": {
            "maximum_opening_m": scene.finger_open_m,
            "pad_center_offset_m": scene.pad_center_offset_m,
        },
        "object": {
            "body": "block",
            "half_extent_m": scene.block_half_extent_m,
            "mass_kg": scene.block_mass_kg,
        },
        "heights_m": {
            "transit_tcp_z": scene.transit_tcp_z_m,
            "table_top_z": 0.0,
            "container_floor_z": scene.container_floor_z_m,
        },
    }


def observation_digest(observed: ObservedState) -> dict[str, Any]:
    """The sensing tool: a compact readout of measured state."""

    return {
        "sim_time_s": observed.sim_time_s,
        "tcp_position_m": list(observed.tcp_position_m),
        "gripper_opening_m": observed.gripper.opening_m,
        "gripper_pads_loaded": observed.gripper.both_pads_in_contact,
        "bodies": {
            name: {
                "position_m": list(body.pose.position_m),
                "speed_m_s": body.speed_m_s,
            }
            for name, body in sorted(observed.bodies.items())
        },
        "contacts": [
            {"a": item.geom_a, "b": item.geom_b, "normal_force_n": item.normal_force_n}
            for item in observed.contacts
        ],
    }


def validate_plan(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reject anything outside the catalogue before it can reach the engine."""

    if not plan:
        raise ValueError("a plan must contain at least one operation")
    return [build_operation(dict(item)).model_dump(mode="json") for item in plan]


__all__ = [
    "capability_catalogue",
    "observation_digest",
    "scene_capabilities",
    "validate_plan",
]
