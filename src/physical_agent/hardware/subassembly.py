"""Subassemblies: promote a nested design into a placeable module.

Franklin assemblies are flat at the solve boundary. A subassembly can be:

* a *frozen envelope* — promoted ``CatalogPart`` with provenance, or
* a *live nested module* — the same envelope plus ``Instance.nested_assembly``
  so internals stay editable and ``flatten_assembly`` can inline them.

This is not XCAF product structure. Flatten rebases child transforms and mates
into the host; enter/exit on the editor swaps which assembly is live.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly, Instance, Mate
from .catalogue import CatalogPart, Port
from .document import AssemblyDocument, load_document
from .solids import Mesh, Solid, Transform, combine


class PromotedPort(BaseModel):
    """A port lifted from a child instance into the subassembly frame."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source_instance: str
    source_port: str
    kind: str
    designation: str = ""
    transform: Transform = Field(default_factory=Transform)
    parameters: dict[str, Any] = Field(default_factory=dict)


class SubassemblyManifest(BaseModel):
    """Provenance for a promoted module."""

    model_config = ConfigDict(extra="forbid")

    module_id: str
    name: str
    source_document_id: str | None = None
    source_path: str | None = None
    source_sha256: str | None = None
    instance_count: int
    mate_count: int
    promoted_ports: list[str] = Field(default_factory=list)
    envelope_m: list[float] = Field(default_factory=list)
    note: str = (
        "Flattened envelope of a nested assembly. When "
        "Instance.nested_assembly is set, internals are editable via "
        "enter_subassembly; otherwise open the source document."
    )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class FlattenReport(BaseModel):
    """What ``flatten_assembly`` produced."""

    model_config = ConfigDict(extra="forbid")

    assembly: Assembly
    expanded_instances: list[str] = Field(default_factory=list)
    skipped_envelope_ports: list[str] = Field(default_factory=list)
    content_sha256: str = ""
    fidelity: str = "estimated"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"assembly"})
        payload["instance_count"] = len(self.assembly.instances)
        payload["mate_count"] = len(self.assembly.mates)
        return payload


def _local_placements(assembly: Assembly) -> dict[str, Transform]:
    """Solve with the first anchored instance (or first instance) at identity."""

    if not assembly.instances:
        raise ValueError("cannot promote an empty assembly")
    working = assembly.model_copy(deep=True)
    anchors = [
        item for item in working.instances if item.world_transform is not None
    ]
    if not anchors:
        working.instances[0].world_transform = Transform()
    elif len(anchors) > 1:
        # Rebase so the first anchor becomes the local origin.
        origin = anchors[0].world_transform
        assert origin is not None
        inv = Transform.from_matrix(np.linalg.inv(origin.matrix))
        for item in working.instances:
            if item.world_transform is not None:
                item.world_transform = inv.compose(item.world_transform)
    return working.solve()


@gated("physical_agent.hardware.subassembly.rebase_nested_to_local")
def rebase_nested_to_local(assembly: Assembly) -> Assembly:
    """Copy of ``assembly`` with its primary anchor at the local identity."""

    working = assembly.model_copy(deep=True)
    anchors = [
        item for item in working.instances if item.world_transform is not None
    ]
    if not working.instances:
        return working
    if not anchors:
        working.instances[0].world_transform = Transform()
        return working
    origin = anchors[0].world_transform
    assert origin is not None
    inv = Transform.from_matrix(np.linalg.inv(origin.matrix))
    for item in working.instances:
        if item.world_transform is not None:
            item.world_transform = inv.compose(item.world_transform)
    return working


def _rebase_port(port: Port, instance_world: Transform) -> Transform:
    return instance_world.compose(port.transform)


@gated("subassembly.select_ports_for_promotion")
def select_ports_for_promotion(
    assembly: Assembly,
    placements: dict[str, Transform],
    *,
    port_filter: set[str] | None = None,
    kinds: set[str] | None = None,
    limit: int = 64,
) -> list[PromotedPort]:
    """Choose ports to expose on the envelope.

    Default: all face / bolt_pattern / clearance / tapped / tslot ports, capped.
    ``port_filter`` uses ``instance.port`` ids when provided.
    """

    kinds = kinds or {
        "face",
        "bolt_pattern",
        "clearance_hole",
        "tapped_hole",
        "tslot",
        "bore",
        "shaft",
    }
    promoted: list[PromotedPort] = []
    for instance in assembly.instances:
        world = placements[instance.instance_id]
        for port in instance.part.ports:
            key = f"{instance.instance_id}.{port.id}"
            if port_filter is not None and key not in port_filter:
                continue
            if port.kind not in kinds:
                continue
            promoted.append(
                PromotedPort(
                    id=f"{instance.instance_id}__{port.id}",
                    source_instance=instance.instance_id,
                    source_port=port.id,
                    kind=port.kind,
                    designation=port.designation,
                    transform=_rebase_port(port, world),
                    parameters=dict(port.parameters),
                )
            )
            if len(promoted) >= limit:
                return promoted
    return promoted


def _envelope_solid(mesh: Mesh, material: str) -> Solid:
    low, high = mesh.bounds()
    size = (
        float(high[0] - low[0]),
        float(high[1] - low[1]),
        float(high[2] - low[2]),
    )
    centre = (
        0.5 * (low[0] + high[0]),
        0.5 * (low[1] + high[1]),
        0.5 * (low[2] + high[2]),
    )
    return Solid(
        shape="box",
        size_m=size,
        transform=Transform(position_m=centre),
        color_hex="#6C7A89",
        material=material,
    )


@gated("subassembly.promote_assembly")
def promote_assembly(
    assembly: Assembly,
    *,
    module_id: str | None = None,
    name: str | None = None,
    source_document_id: str | None = None,
    source_path: str | None = None,
    source_sha256: str | None = None,
    port_filter: set[str] | None = None,
    keep_child_solids: bool = True,
) -> tuple[CatalogPart, SubassemblyManifest]:
    """Flatten ``assembly`` into a placeable catalogue part + manifest."""

    if not assembly.instances:
        raise ValueError("cannot promote an empty assembly")

    placements = _local_placements(assembly)
    meshes = [
        instance.part.mesh().transformed(placements[instance.instance_id])
        for instance in assembly.instances
    ]
    display = combine(meshes)
    if not display.triangles:
        raise ValueError("promoted assembly produced an empty mesh")

    material = assembly.instances[0].part.material
    solids: list[Solid] = []
    if keep_child_solids:
        for instance in assembly.instances:
            world = placements[instance.instance_id]
            for solid in instance.part.solids:
                solids.append(
                    solid.model_copy(
                        update={"transform": world.compose(solid.transform)}
                    )
                )
    else:
        solids = [_envelope_solid(display, material)]

    promoted_ports = select_ports_for_promotion(
        assembly, placements, port_filter=port_filter
    )
    ports = [
        Port(
            id=item.id,
            kind=item.kind,  # type: ignore[arg-type]
            transform=item.transform,
            designation=item.designation,
            parameters=item.parameters,
        )
        for item in promoted_ports
    ]
    # Always expose envelope faces so the module can be mated even if children
    # had no ports.
    low, high = display.bounds()
    ports.extend(
        [
            Port(
                id="envelope_top",
                kind="face",
                transform=Transform(
                    position_m=(
                        0.5 * (low[0] + high[0]),
                        0.5 * (low[1] + high[1]),
                        float(high[2]),
                    )
                ),
                designation="subassembly top",
            ),
            Port(
                id="envelope_bottom",
                kind="face",
                transform=Transform(
                    position_m=(
                        0.5 * (low[0] + high[0]),
                        0.5 * (low[1] + high[1]),
                        float(low[2]),
                    ),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                designation="subassembly bottom",
            ),
        ]
    )

    module = module_id or f"sub_{assembly.id}"
    label = name or f"Subassembly {assembly.name}"
    low_l, high_l = display.bounds()
    envelope = [
        round(float(high_l[i] - low_l[i]), 5) for i in range(3)
    ]
    content = hashlib.sha256(
        json.dumps(
            {
                "assembly": assembly.model_dump(mode="json"),
                "ports": [item.model_dump(mode="json") for item in promoted_ports],
            },
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()

    part = CatalogPart(
        id=module,
        name=label,
        category="structure",
        standard="subassembly",
        material=material,
        solids=solids,
        ports=ports,
        display_mesh=display,
        parameters={
            "module_id": module,
            "source_assembly_id": assembly.id,
            "source_document_id": source_document_id,
            "source_path": source_path,
            "source_sha256": source_sha256 or content,
            "instance_count": len(assembly.instances),
            "mate_count": len(assembly.mates),
            "promoted_ports": [item.id for item in promoted_ports],
            "envelope_m": envelope,
            "display_status": "tessellated",
            "display_triangle_count": display.triangle_count,
            "collision_status": "estimated",
            "collision_note": (
                "Collision uses child solids or the envelope AABB, not a "
                "separate subassembly contact model"
            ),
            "nested_editable": True,
        },
    )
    manifest = SubassemblyManifest(
        module_id=module,
        name=label,
        source_document_id=source_document_id,
        source_path=source_path,
        source_sha256=source_sha256 or content,
        instance_count=len(assembly.instances),
        mate_count=len(assembly.mates),
        promoted_ports=[item.id for item in promoted_ports],
        envelope_m=envelope,
    )
    return part, manifest


@gated("subassembly.promote_document")
def promote_document(
    path: str | Path,
    *,
    module_id: str | None = None,
    port_filter: set[str] | None = None,
) -> tuple[CatalogPart, SubassemblyManifest, AssemblyDocument]:
    """Load a design document and promote it to a placeable module."""

    document = load_document(path)
    part, manifest = promote_assembly(
        document.assembly,
        module_id=module_id or f"sub_{document.document_id}",
        name=document.assembly.name,
        source_document_id=document.document_id,
        source_path=str(Path(path).resolve()),
        source_sha256=document.content_sha256,
        port_filter=port_filter,
    )
    return part, manifest, document


def _prefix_id(prefix: str, name: str) -> str:
    return f"{prefix}__{name}"


def _map_promoted_port(port_id: str) -> tuple[str, str] | None:
    """``child__port`` → (child, port); synthetic envelope ports → None."""

    if port_id in {"envelope_top", "envelope_bottom"}:
        return None
    if "__" not in port_id:
        return None
    child, port = port_id.split("__", 1)
    return child, port


@gated("physical_agent.hardware.subassembly.flatten_assembly")
def flatten_assembly(assembly: Assembly) -> FlattenReport:
    """Inline live nested assemblies into one flat mate tree.

    External mates that target promoted ``instance__port`` ids are rewritten to
    the rebated child. Synthetic ``envelope_top`` / ``envelope_bottom`` mates
    are skipped and listed — those stay envelope-level only.
    """

    flat = Assembly(
        id=f"{assembly.id}_flat",
        name=assembly.name,
        description=assembly.description,
        free_standing=assembly.free_standing,
        constraint_records=list(assembly.constraint_records),
        requirement_records=list(assembly.requirement_records),
        parameter_records=dict(assembly.parameter_records),
        allowed_contacts=[],
    )
    expanded: list[str] = []
    skipped: list[str] = []
    host_placements = assembly.solve()

    for instance in assembly.instances:
        nested = instance.nested_assembly
        if nested is None:
            flat.instances.append(instance.model_copy(deep=True))
            continue
        local = rebase_nested_to_local(nested)
        local_placements = local.solve()
        expanded.append(instance.instance_id)
        host_world = host_placements[instance.instance_id]
        nested_tree_children = {mate.child for mate in local.tree_mates()}
        for child in local.instances:
            composed = host_world.compose(local_placements[child.instance_id])
            # Anchors of the nested design become world-anchored in the flat
            # view; mated children are remated below.
            is_anchor = child.instance_id not in nested_tree_children
            flat.instances.append(
                Instance(
                    instance_id=_prefix_id(instance.instance_id, child.instance_id),
                    part=child.part.model_copy(deep=True),
                    world_transform=composed if is_anchor else None,
                )
            )
        for mate in local.mates:
            flat.mates.append(
                Mate(
                    child=_prefix_id(instance.instance_id, mate.child),
                    child_port=mate.child_port,
                    parent=_prefix_id(instance.instance_id, mate.parent),
                    parent_port=mate.parent_port,
                    roll_rad=mate.roll_rad,
                    offset_m=mate.offset_m,
                    slide_m=mate.slide_m,
                    joint=mate.joint,
                    joint_axis=mate.joint_axis,
                    limits=mate.limits,
                    pose=mate.pose,
                    role=mate.role,
                )
            )
        for first, second in local.allowed_contacts:
            flat.allow_contact(
                _prefix_id(instance.instance_id, first),
                _prefix_id(instance.instance_id, second),
            )

    expanded_set = set(expanded)

    def remap_endpoint(instance_id: str, port_id: str) -> tuple[str, str] | None:
        if instance_id not in expanded_set:
            return instance_id, port_id
        mapped = _map_promoted_port(port_id)
        if mapped is None:
            skipped.append(f"{instance_id}.{port_id}")
            return None
        child, port = mapped
        return _prefix_id(instance_id, child), port

    for mate in assembly.mates:
        child = remap_endpoint(mate.child, mate.child_port)
        parent = remap_endpoint(mate.parent, mate.parent_port)
        if child is None or parent is None:
            continue
        flat.mates.append(
            Mate(
                child=child[0],
                child_port=child[1],
                parent=parent[0],
                parent_port=parent[1],
                roll_rad=mate.roll_rad,
                offset_m=mate.offset_m,
                slide_m=mate.slide_m,
                joint=mate.joint,
                joint_axis=mate.joint_axis,
                limits=mate.limits,
                pose=mate.pose,
                role=mate.role,
            )
        )
        if mate.child in expanded_set:
            for item in flat.instances:
                if item.instance_id == child[0]:
                    item.world_transform = None

    for first, second in assembly.allowed_contacts:
        if first in expanded_set or second in expanded_set:
            continue
        flat.allow_contact(first, second)

    flat.instances = [
        item
        for item in flat.instances
        if item.instance_id not in expanded_set
    ]

    digest = hashlib.sha256(
        json.dumps(
            flat.model_dump(mode="json"), sort_keys=True, default=str
        ).encode()
    ).hexdigest()
    return FlattenReport(
        assembly=flat,
        expanded_instances=expanded,
        skipped_envelope_ports=sorted(set(skipped)),
        content_sha256=digest,
    )


@gated("physical_agent.hardware.subassembly.refresh_envelope_from_nested")
def refresh_envelope_from_nested(instance: Instance) -> CatalogPart:
    """Re-promote ``nested_assembly`` into the instance's envelope part."""

    if instance.nested_assembly is None:
        raise ValueError(
            f"instance {instance.instance_id!r} has no nested_assembly to refresh"
        )
    part, _manifest = promote_assembly(
        instance.nested_assembly,
        module_id=instance.part.parameters.get("module_id") or instance.part.id,
        name=instance.part.name,
        source_document_id=instance.part.parameters.get("source_document_id"),
        source_path=instance.part.parameters.get("source_path"),
        source_sha256=instance.part.parameters.get("source_sha256"),
    )
    instance.part = part
    return part


@gated("physical_agent.hardware.subassembly.explode_subassembly_instance")
def explode_subassembly_instance(
    instance: Instance,
) -> list[dict[str, Any]]:
    """Describe the provenance of a promoted instance for inspectors."""

    params = instance.part.parameters
    editable = instance.nested_assembly is not None
    return [
        {
            "instance_id": instance.instance_id,
            "module_id": params.get("module_id"),
            "source_document_id": params.get("source_document_id"),
            "source_path": params.get("source_path"),
            "source_sha256": params.get("source_sha256"),
            "instance_count": params.get("instance_count"),
            "promoted_ports": params.get("promoted_ports"),
            "envelope_m": params.get("envelope_m"),
            "editable_here": editable,
            "nested_instance_count": (
                len(instance.nested_assembly.instances)
                if instance.nested_assembly is not None
                else 0
            ),
            "note": (
                "Live nested_assembly is present; use enter_subassembly to edit "
                "internals in place."
                if editable
                else (
                    "Open the source document to edit internals; this instance "
                    "is a frozen envelope."
                )
            ),
        }
    ]


__all__ = [
    "FlattenReport",
    "PromotedPort",
    "SubassemblyManifest",
    "explode_subassembly_instance",
    "flatten_assembly",
    "promote_assembly",
    "promote_document",
    "rebase_nested_to_local",
    "refresh_envelope_from_nested",
    "select_ports_for_promotion",
]
