"""Nested product tree of the live assembly, including nested_assembly.

Studio's instance list is still flat; this is the data the browser is missing.
It does not mutate the design.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from .assembly import Assembly

SCHEMA_ID = "franklin.assembly_tree.v1"


def _node(assembly: Assembly, instance_id: str, children: dict[str, list[str]]) -> dict[str, Any]:
    instance = assembly.instance(instance_id)
    nested = None
    if instance.nested_assembly is not None:
        nested = assembly_tree(instance.nested_assembly)
    return {
        "instance_id": instance_id,
        "part_id": instance.part.id,
        "part_name": instance.part.name,
        "builder": instance.part.parameters.get("builder"),
        "anchored": instance.world_transform is not None,
        "has_nested": instance.nested_assembly is not None,
        "nested": nested,
        "children": [_node(assembly, child, children) for child in children.get(instance_id, [])],
    }


@gated("physical_agent.hardware.assembly_tree.assembly_tree")
def assembly_tree(assembly: Assembly) -> dict[str, Any]:
    """Mate-tree product structure, recursively through nested assemblies."""

    kids: dict[str, list[str]] = {}
    children: set[str] = set()
    for mate in assembly.tree_mates():
        kids.setdefault(mate.parent, []).append(mate.child)
        children.add(mate.child)
    roots = [
        item.instance_id
        for item in assembly.instances
        if item.instance_id not in children
    ]
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "assembly_id": assembly.id,
        "name": assembly.name,
        "instance_count": len(assembly.instances),
        "nest_roots": roots,
        "roots": [_node(assembly, name, kids) for name in roots],
        "fidelity": "computed",
        "physical_validation": False,
    }


__all__ = ["SCHEMA_ID", "assembly_tree"]
