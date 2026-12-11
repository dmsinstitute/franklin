"""Split a Studio AI goal into subcomponents, build each, then combine.

A whole-machine LLM tree often dumps every part at the origin. Building the
required modules separately, then mating their roots, keeps solved pieces when
one fragment fails. Serial-arm / hand+arm / brain-interface goals that name
only that mechanism stay one codesign — splitting them reintroduces N 1-DoF
modules. ``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .assembly import COMPATIBLE_KINDS, Assembly, Instance, Mate
from .morphology_brief import (
    wants_arm_with_hand,
    wants_brain_interface,
    wants_serial_arm,
)
from .solids import Transform

MAX_SUBCOMPONENTS = 4

#: Words that mean a carrier exists besides an arm/hand/brain mechanism.
_CARRIER_TOKENS = (
    "cart", "chassis", "frame", "gantry", "conveyor", "workcell", "cell",
    "table", "bench", "fixture", "base plate", "baseplate", "trolley",
    "platform", "enclosure", "cabinet",
)

_SPLIT = re.compile(
    r"\s+(?:with|and|plus|, then|, and)\s+(?:a |an |the )?",
    re.IGNORECASE,
)


class SubcomponentSpec(BaseModel):
    """One independently constructible module of the requested machine."""

    model_config = ConfigDict(extra="ignore")

    id: str = ""
    title: str = ""
    goal: str = ""
    depends_on: list[str] = Field(default_factory=list)
    parent_id: str = ""
    parent_port: str = ""
    child_port: str = ""
    joint: str = "fixed"

    @model_validator(mode="after")
    def _valid(self) -> SubcomponentSpec:
        ident = _slug(self.id or self.title or self.goal)
        if not ident:
            raise ValueError("subcomponent id must be non-empty")
        self.id = ident
        self.title = (self.title or ident).strip()
        self.goal = (self.goal or self.title).strip()
        if not self.goal:
            raise ValueError("subcomponent goal must be non-empty")
        if self.joint not in {"fixed", "prismatic", "revolute"}:
            self.joint = "fixed"
        return self


class Decomposition(BaseModel):
    """Required subcomponents plus how they attach."""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    source: str = "offline"
    subcomponents: list[SubcomponentSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _cap(self) -> Decomposition:
        if len(self.subcomponents) > MAX_SUBCOMPONENTS:
            self.subcomponents = self.subcomponents[:MAX_SUBCOMPONENTS]
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass
class PieceBuild:
    """One scratch-built fragment. Failure stays failure."""

    spec: SubcomponentSpec
    ok: bool
    assembly: Assembly | None = None
    root_id: str = ""
    kind: str = ""
    error: str = ""
    calls: int = 0
    physical_validation: bool = False


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return "_".join(words[:5]) or ""


def _padded_tokens(goal: str) -> str:
    return f" {re.sub(r'[^a-z0-9]+', ' ', (goal or '').lower())} "


def has_carrier(goal: str) -> bool:
    padded = _padded_tokens(goal)
    return any(f" {token} " in padded for token in _CARRIER_TOKENS)


@gated("physical_agent.hardware.studio_decompose.should_decompose")
def should_decompose(goal: str) -> bool:
    """True when the goal names independently constructible modules."""

    text = (goal or "").strip()
    if not text:
        return False
    if wants_arm_with_hand(text) or wants_brain_interface(text):
        return False
    if wants_serial_arm(text) and not has_carrier(text):
        return False
    return len(decompose_goal(text).subcomponents) >= 2


@gated("physical_agent.hardware.studio_decompose.decompose_goal")
def decompose_goal(goal: str) -> Decomposition:
    """Deterministic split. Does not invent parts the catalogue cannot place."""

    text = (goal or "").strip()
    if not text:
        return Decomposition(summary="", source="offline")
    if wants_arm_with_hand(text) or wants_brain_interface(text):
        return _singleton(text, "mechanism")
    if wants_serial_arm(text) and has_carrier(text):
        carrier, mechanism = _split_carrier_and_mechanism(text)
        return Decomposition(
            summary="carrier plus serial arm",
            source="offline",
            subcomponents=[
                SubcomponentSpec(
                    id="carrier", title="Carrier", goal=carrier,
                ),
                SubcomponentSpec(
                    id="arm",
                    title="Serial arm",
                    goal=mechanism,
                    depends_on=["carrier"],
                    parent_id="carrier",
                ),
            ],
        )
    pieces = [p.strip(" .") for p in _SPLIT.split(text) if p and p.strip()]
    pieces = [p for p in pieces if len(p) >= 4]
    if len(pieces) < 2:
        return _singleton(text, "whole")
    specs: list[SubcomponentSpec] = []
    seen: set[str] = set()
    for index, piece in enumerate(pieces[:MAX_SUBCOMPONENTS]):
        ident = _slug(piece) or f"part_{index}"
        base = ident
        n = 2
        while ident in seen:
            ident = f"{base}_{n}"
            n += 1
        seen.add(ident)
        parent = specs[0].id if index else ""
        specs.append(
            SubcomponentSpec(
                id=ident,
                title=piece[:48],
                goal=piece,
                depends_on=[parent] if parent else [],
                parent_id=parent,
            )
        )
    return Decomposition(
        summary=f"{len(specs)} required subcomponents",
        source="offline",
        subcomponents=specs,
    )


def _singleton(goal: str, ident: str) -> Decomposition:
    return Decomposition(
        summary=goal,
        source="offline",
        subcomponents=[SubcomponentSpec(id=ident, title=goal[:48], goal=goal)],
    )


def _split_carrier_and_mechanism(goal: str) -> tuple[str, str]:
    lowered = goal.lower()
    for token in _CARRIER_TOKENS:
        at = lowered.find(token)
        if at < 0:
            continue
        # Prefer the clause that contains the carrier as the carrier goal.
        parts = [p.strip(" .") for p in _SPLIT.split(goal) if p.strip()]
        carrier = next((p for p in parts if token in p.lower()), token)
        mechanism = next(
            (p for p in parts if p.lower() != carrier.lower()),
            goal,
        )
        if "arm" not in mechanism.lower() and "arm" in goal.lower():
            mechanism = "serial arm from: " + goal
        return carrier, mechanism
    return "support frame", goal


def parse_decomposition(payload: dict[str, Any] | None) -> Decomposition:
    data = dict(payload or {})
    rows = data.get("subcomponents") or data.get("components") or []
    specs: list[SubcomponentSpec] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            specs.append(SubcomponentSpec.model_validate(row))
        except (ValueError, TypeError, KeyError, ValidationError):
            continue
    if not specs:
        return Decomposition(summary=str(data.get("summary") or ""), source="llm")
    seen: set[str] = set()
    unique: list[SubcomponentSpec] = []
    for spec in specs:
        if spec.id in seen:
            continue
        seen.add(spec.id)
        unique.append(spec)
    return Decomposition(
        summary=str(data.get("summary") or ""),
        source="llm",
        subcomponents=unique,
    )


def openai_subcomponents_tool_spec() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "propose_subcomponents",
            "description": (
                "Split a machine goal into independently constructible "
                "subcomponents (frame, drive, gripper, …). Return one "
                "subcomponent when the goal is a single mechanism. Do not "
                "split a serial arm or dextrous hand into per-joint modules. "
                "Do not claim physical_validation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "subcomponents": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "goal": {
                                    "type": "string",
                                    "description": "Prose goal for this module only",
                                },
                                "depends_on": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "parent_id": {"type": "string"},
                                "parent_port": {"type": "string"},
                                "child_port": {"type": "string"},
                                "joint": {
                                    "type": "string",
                                    "enum": ["fixed", "prismatic", "revolute"],
                                },
                            },
                            "required": ["id", "goal"],
                        },
                    },
                },
                "required": ["subcomponents"],
            },
        },
    }


def prefix_assembly(assembly: Assembly, prefix: str) -> Assembly:
    """Rename every instance so two fragments cannot collide when merged."""

    copied = assembly.model_copy(deep=True)
    token = prefix if str(prefix).endswith("__") else f"{prefix}__"
    mapping = {
        item.instance_id: f"{token}{item.instance_id}"
        for item in copied.instances
    }

    def rename(ident: str) -> str:
        return mapping.get(ident, ident)

    for item in copied.instances:
        item.instance_id = rename(item.instance_id)
        if item.nested_assembly is not None:
            item.nested_assembly = prefix_assembly(item.nested_assembly, token)
    for mate in copied.mates:
        mate.parent = rename(mate.parent)
        mate.child = rename(mate.child)
    copied.allowed_contacts = [
        (rename(a), rename(b)) for a, b in copied.allowed_contacts
    ]
    return copied


def assembly_roots(assembly: Assembly) -> list[str]:
    children = {mate.child for mate in assembly.mates if mate.role == "tree"}
    env = {
        item.instance_id
        for item in assembly.instances
        if getattr(item.part, "category", "") == "environment"
    }
    return [
        item.instance_id
        for item in assembly.instances
        if item.instance_id not in children and item.instance_id not in env
    ]


def _instance(assembly: Assembly, ident: str) -> Instance | None:
    for item in assembly.instances:
        if item.instance_id == ident:
            return item
    return None


def _compatible(kind_a: str, kind_b: str) -> bool:
    a, b = str(kind_a), str(kind_b)
    return b in COMPATIBLE_KINDS.get(a, set()) or a in COMPATIBLE_KINDS.get(b, set())


def pick_attach_ports(
    parent: Instance,
    child: Instance,
    *,
    parent_port: str = "",
    child_port: str = "",
) -> tuple[str, str] | None:
    parent_ids = {p.id for p in parent.part.ports}
    child_ids = {p.id for p in child.part.ports}
    if parent_port and child_port and parent_port in parent_ids and child_port in child_ids:
        return parent_port, child_port
    for p_port in parent.part.ports:
        for c_port in child.part.ports:
            if _compatible(p_port.kind, c_port.kind):
                return p_port.id, c_port.id
    return None


@gated("physical_agent.hardware.studio_decompose.combine_pieces")
def combine_pieces(
    pieces: list[PieceBuild],
    decomposition: Decomposition,
) -> tuple[Assembly | None, dict[str, Any]]:
    """Merge successful fragments. Unbuilt pieces stay unmet, not invented."""

    built = [p for p in pieces if p.ok and p.assembly is not None]
    report: dict[str, Any] = {
        "ok": False,
        "built": [p.spec.id for p in built],
        "unmet": [
            {"id": p.spec.id, "error": p.error or "no mutators"}
            for p in pieces if not p.ok
        ],
        "mates": [],
        "offsets": [],
        "physical_validation": False,
    }
    if not built:
        report["error"] = "no subcomponent produced geometry"
        return None, report

    host = Assembly(
        id="decomposed_combine",
        name=decomposition.summary or "combined subcomponents",
    )
    by_id = {p.spec.id: p for p in built}
    for piece in built:
        fragment = piece.assembly
        host.instances.extend(fragment.instances)
        host.mates.extend(fragment.mates)
        host.requirement_records.extend(list(fragment.requirement_records or []))
        host.constraint_records.extend(list(fragment.constraint_records or []))
        host.allowed_contacts.extend(list(fragment.allowed_contacts or []))
        host.parameter_records.update(dict(fragment.parameter_records or {}))

    specs = {s.id: s for s in decomposition.subcomponents}
    parent_piece = built[0]
    for piece in built[1:]:
        spec = specs.get(piece.spec.id, piece.spec)
        parent_id = spec.parent_id or parent_piece.spec.id
        parent = by_id.get(parent_id, parent_piece)
        child_root = piece.root_id or (assembly_roots(piece.assembly) or [""])[0]
        parent_root = parent.root_id or (assembly_roots(parent.assembly) or [""])[0]
        child_inst = _instance(host, child_root)
        parent_inst = _instance(host, parent_root)
        if child_inst is None or parent_inst is None:
            report["unmet"].append(
                {"id": piece.spec.id, "error": "missing root after merge"}
            )
            continue
        ports = pick_attach_ports(
            parent_inst,
            child_inst,
            parent_port=spec.parent_port,
            child_port=spec.child_port,
        )
        if ports is None:
            span = 0.25 * (1 + len(report["offsets"]))
            if child_inst.world_transform:
                pos = list(child_inst.world_transform.position_m)
            else:
                pos = [0.0, 0.0, 0.0]
            pos[0] = float(pos[0]) + span
            child_inst.world_transform = Transform(position_m=tuple(pos))
            report["offsets"].append(
                {"id": piece.spec.id, "root": child_root, "offset_m": span}
            )
            continue
        parent_port, child_port = ports
        host.mates.append(
            Mate(
                child=child_root,
                child_port=child_port,
                parent=parent_root,
                parent_port=parent_port,
                joint=spec.joint if spec.joint in {"fixed", "prismatic", "revolute"} else "fixed",
            )
        )
        child_inst.world_transform = None
        report["mates"].append(
            {
                "child": child_root,
                "parent": parent_root,
                "child_port": child_port,
                "parent_port": parent_port,
            }
        )

    report["ok"] = True
    report["instance_count"] = len(host.instances)
    report["mate_count"] = len(host.mates)
    return host, report


__all__ = [
    "MAX_SUBCOMPONENTS",
    "Decomposition",
    "PieceBuild",
    "SubcomponentSpec",
    "assembly_roots",
    "combine_pieces",
    "decompose_goal",
    "has_carrier",
    "openai_subcomponents_tool_spec",
    "parse_decomposition",
    "pick_attach_ports",
    "prefix_assembly",
    "should_decompose",
]
