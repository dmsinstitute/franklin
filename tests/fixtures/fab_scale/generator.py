"""Generate a large free-standing multi-limb graph via the articulated IR."""

from __future__ import annotations

import math
from typing import Any

from physical_agent.hardware.articulated_structure import compile_articulated_structure
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.electrical import connect
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.solids import Solid, Transform


def _solid(size: tuple[float, float, float], color: str = "#8A93A0") -> dict:
    return {
        "shape": "box",
        "size_m": list(size),
        "position_m": [0.0, 0.0, 0.0],
        "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        "color_hex": color,
    }


def _link(link_id: str, size: tuple[float, float, float]) -> dict:
    return {
        "id": link_id,
        "name": link_id.replace("_", " "),
        "material": "6061-T6 aluminium",
        "solids": [_solid(size)],
        "sites": [],
    }


def _x_axis(z_axis: tuple[float, float, float]) -> list[float]:
    return [0.0, 0.0, 1.0] if abs(z_axis[0]) > 0.8 else [1.0, 0.0, 0.0]


def _site(
    site_id: str,
    position: tuple[float, float, float],
    z_axis: tuple[float, float, float],
) -> dict:
    return {
        "id": site_id,
        "position_m": list(position),
        "x_axis": _x_axis(z_axis),
        "z_axis": list(z_axis),
    }


def fab_scale_structure_spec(
    *,
    limb_count: int = 4,
    segments_per_limb: int = 3,
    fixture_id: str = "fab_scale_multi_limb",
) -> dict[str, Any]:
    """Trunk + N radial limbs through the morphology-neutral physical IR.

    Default stress class is humanoid-scale in DoF order of magnitude when
    ``limb_count=4``, ``segments_per_limb=3`` (1 trunk joint + 12 limb joints).
    No anthropometry table and no product template.
    """

    if limb_count < 1:
        raise ValueError("limb_count must be >= 1")
    if segments_per_limb < 1:
        raise ValueError("segments_per_limb must be >= 1")

    link_map: dict[str, dict] = {}
    joints: list[dict] = []

    def add_link(link_id: str, size: tuple[float, float, float]) -> None:
        link_map[link_id] = _link(link_id, size)

    def connect(
        parent: str,
        child: str,
        parent_position: tuple[float, float, float],
        child_position: tuple[float, float, float],
        axis: tuple[float, float, float],
        *,
        limits: tuple[float, float] = (-1.2, 1.2),
    ) -> None:
        parent_site = f"to_{child}"
        child_site = f"from_{parent}"
        link_map[parent]["sites"].append(_site(parent_site, parent_position, axis))
        link_map[child]["sites"].append(
            _site(child_site, child_position, tuple(-v for v in axis))
        )
        joints.append(
            {
                "id": f"j_{parent}_{child}",
                "parent": parent,
                "parent_site": parent_site,
                "child": child,
                "child_site": child_site,
                "kind": "revolute",
                "limits": list(limits),
                "pose": 0.0,
            }
        )

    add_link("base_pad", (0.28, 0.28, 0.04))
    add_link("trunk", (0.22, 0.16, 0.45))
    connect(
        "base_pad",
        "trunk",
        (0.0, 0.0, 0.02),
        (0.0, 0.0, -0.225),
        (0.0, 0.0, 1.0),
    )

    for index in range(limb_count):
        angle = (2.0 * math.pi * index) / limb_count
        radial = (math.cos(angle), math.sin(angle), 0.0)
        # Prefer cardinal axes so site frames stay well-conditioned.
        if abs(radial[0]) >= abs(radial[1]):
            axis = (1.0 if radial[0] >= 0 else -1.0, 0.0, 0.0)
        else:
            axis = (0.0, 1.0 if radial[1] >= 0 else -1.0, 0.0)
        attach = (0.12 * axis[0], 0.12 * axis[1], 0.05)
        parent = "trunk"
        for seg in range(segments_per_limb):
            child = f"limb_{index}_seg_{seg}"
            length = 0.28 if seg == 0 else 0.24
            add_link(child, (length, 0.07, 0.07))
            parent_tip = (
                (0.12 if seg == 0 else length / 2.0) * axis[0],
                (0.12 if seg == 0 else length / 2.0) * axis[1],
                0.05 if seg == 0 else 0.0,
            )
            if seg > 0:
                prev_len = float(link_map[parent]["solids"][0]["size_m"][0])
                parent_tip = (prev_len / 2.0 * axis[0], prev_len / 2.0 * axis[1], 0.0)
            elif parent == "trunk":
                parent_tip = attach
            child_root = (-length / 2.0 * axis[0], -length / 2.0 * axis[1], 0.0)
            connect(parent, child, parent_tip, child_root, axis)
            parent = child

    return {
        "id": fixture_id,
        "name": "Fab-scale multi-limb free-standing fixture",
        "description": (
            "Test-only large free-standing articulated graph for fab-gate "
            "stress. Morphology-neutral IR; not a product template; not a "
            "locomotion claim."
        ),
        "root_link": "base_pad",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.02],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": True,
        "links": list(link_map.values()),
        "joints": joints,
    }


def _electrical_stub(
    part_id: str, role: str, *, voltage_v: float, **fields: Any
) -> CatalogPart:
    electrical = {"role": role, "voltage_v": voltage_v, **fields}
    return CatalogPart(
        id=part_id,
        name=part_id,
        category="hardware",
        standard="fab-scale fixture stub",
        material="ABS",
        solids=[Solid(shape="box", size_m=(0.04, 0.03, 0.02))],
        ports=[
            Port(id="pwr", kind="power_out" if role == "source" else "power_in"),
        ],
        parameters={"electrical": electrical},
    )


def instrument_electrical(assembly: Assembly, *, capacity_a: float = 40.0) -> None:
    """Attach a PSU and one load net for harness metrics."""

    assembly.add(
        "fixture_psu",
        _electrical_stub(
            "fixture_psu",
            "source",
            voltage_v=48.0,
            capacity_a=capacity_a,
            continuous_capacity_a=capacity_a * 0.7,
        ),
        world_transform=Transform(position_m=(0.0, 0.35, 0.05)),
    )
    assembly.add(
        "fixture_load",
        _electrical_stub(
            "fixture_bus_load",
            "load",
            voltage_v=48.0,
            current_a=8.0,
        ),
        world_transform=Transform(position_m=(0.15, 0.35, 0.05)),
    )
    connect(
        assembly,
        "fixture_bus",
        ["fixture_psu.pwr", "fixture_load.pwr"],
        kind="power",
        nominal_voltage_v=48.0,
        awg=14,
    )


def instrument_proximal_drives(
    assembly: Assembly, *, mount: bool = True, max_stacks: int = 2
) -> list[dict[str, Any]]:
    """Place a few rotary drive stacks on proximal limb joints."""

    from physical_agent.hardware.drive_stack import add_rotary_drive_stack

    editor = EditSession(assembly)
    stacks: list[dict[str, Any]] = []
    candidates = [
        mate.child
        for mate in assembly.mates
        if mate.joint == "revolute"
        and mate.child.startswith("limb_")
        and "_seg_0" in mate.child
    ]
    for child in candidates[:max_stacks]:
        build_result = add_rotary_drive_stack(
            editor,
            child,
            actuator_builder="hobby_servo",
            gearset_builder="strain_wave_gearset",
            mount=mount,
            name=f"{child}_stack",
        )
        stacks.append(build_result.as_dict())
    return stacks


def build_fab_scale_fixture(
    *,
    limb_count: int = 4,
    segments_per_limb: int = 3,
    with_electrical: bool = True,
    with_drives: bool = True,
    mount_drives: bool = True,
    fixture_id: str = "fab_scale_multi_limb",
) -> tuple[Assembly, dict[str, Any]]:
    """Compile the fixture and optionally instrument electrical / drives."""

    spec = fab_scale_structure_spec(
        limb_count=limb_count,
        segments_per_limb=segments_per_limb,
        fixture_id=fixture_id,
    )
    assembly, report = compile_articulated_structure(spec)
    meta: dict[str, Any] = {
        "structure": report,
        "spec_sha256": assembly.parameter_records.get(
            "articulated_structure", {}
        ).get("content_sha256"),
        "limb_count": limb_count,
        "segments_per_limb": segments_per_limb,
        "fixture_class": "humanoid_scale_dof_stress",
        "locomotion_claim": False,
        "physical_validation": False,
    }
    if with_electrical:
        instrument_electrical(assembly)
        meta["electrical"] = True
    if with_drives:
        meta["drive_stacks"] = instrument_proximal_drives(
            assembly, mount=mount_drives
        )
    assembly.parameter_records["fab_scale_fixture"] = meta
    return assembly, meta
