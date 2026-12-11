"""LLM design tree: kinds of parts → specific catalogue parts → placement.

Studio AI used to emit one-shot ``mate_parts`` batches. That skipped the
reasoning a machine actually needs. The model must now fill a three-layer
tree; Franklin checks every node against the live catalogue and only then
compiles ``add_part`` / ``mate_parts`` (or an allowlisted compound).

Layers
------
1. **kinds** — what categories of part the machine needs, and why.
2. **selections** — which catalogue builder (or compound) fills each kind.
3. **placements** — parent instance, real ports, joint type, or a world pose.

Invented builders, skipped layers, and ports that are not on the part are
typed faults. ``physical_validation`` is never set here.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .design_session import DesignToolCall

JointType = Literal["fixed", "prismatic", "revolute"]
JointAxis = Literal["x", "y", "z"]

#: Compounds the tree may select *after* listing the kinds they cover.
#: These still place real catalogue geometry; they are not a skip of layer 1.
COMPOUND_TOOLS: frozenset[str] = frozenset(
    {
        "add_linear_axis",
        "add_wrist",
        "add_motor_mount",
        "add_motor_drive",
        "add_revolute_joint",
        "compile_codesign",
        "design_aerial_vehicle",
        "design_brain_interface",
    }
)

_CATALOGUE_CATEGORIES = frozenset(
    {
        "structure",
        "fastener",
        "bearing",
        "linear_motion",
        "transmission",
        "actuation",
        "panel",
        "hardware",
        "printed",
        "imported",
        "electrical",
        "custom",
    }
)


class PartKindNeed(BaseModel):
    """Layer 1: a kind of part the machine needs."""

    model_config = ConfigDict(extra="ignore")

    role: str
    category: str
    why: str = ""
    qty: int = 1

    @model_validator(mode="after")
    def _valid(self) -> PartKindNeed:
        if not self.role.strip():
            raise ValueError("kind role must be non-empty")
        if not self.category.strip():
            raise ValueError("kind category must be non-empty")
        if self.qty < 1:
            raise ValueError("kind qty must be >= 1")
        return self


class PartSelection(BaseModel):
    """Layer 2: which specific part fills a kind."""

    model_config = ConfigDict(extra="ignore")

    role: str
    instance_id: str
    builder: str | None = ""
    compound: str | None = ""
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid(self) -> PartSelection:
        if not self.role.strip():
            raise ValueError("selection role must be non-empty")
        if not self.instance_id.strip():
            raise ValueError("selection instance_id must be non-empty")
        self.builder = self.builder or ""
        self.compound = self.compound or ""
        if not self.builder.strip() and not self.compound.strip():
            raise ValueError("selection needs a catalogue builder or a compound")
        return self


class PartPlacement(BaseModel):
    """Layer 3: where a selected part goes."""

    model_config = ConfigDict(extra="ignore")

    instance_id: str
    parent: str | None = ""
    parent_port: str | None = ""
    child_port: str | None = ""
    joint: JointType = "fixed"
    joint_axis: JointAxis = "z"
    limits: list[float] = Field(default_factory=list)
    position_m: list[float] = Field(default_factory=list)
    rotation_deg: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> PartPlacement:
        if not self.instance_id.strip():
            raise ValueError("placement instance_id must be non-empty")
        self.parent = self.parent or ""
        self.parent_port = self.parent_port or ""
        self.child_port = self.child_port or ""
        if self.parent and (not self.parent_port.strip() or not self.child_port.strip()):
            raise ValueError(
                "mated placement needs parent_port and child_port from the "
                "catalogue ports list"
            )
        if len(self.limits) not in {0, 2}:
            raise ValueError("limits must be empty or [min, max]")
        if len(self.position_m) not in {0, 3}:
            raise ValueError("position_m must be empty or [x, y, z]")
        if len(self.rotation_deg) not in {0, 3}:
            raise ValueError("rotation_deg must be empty or [rx, ry, rz]")
        return self


class DesignTree(BaseModel):
    """Three-layer machine proposal. Empty layers are a defect, not a skip."""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    kinds: list[PartKindNeed] = Field(default_factory=list)
    selections: list[PartSelection] = Field(default_factory=list)
    placements: list[PartPlacement] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class TreeFault(BaseModel):
    """One rejected node. Residual is the catalogue fact that was missing."""

    model_config = ConfigDict(extra="ignore")

    layer: Literal["kinds", "selections", "placements"]
    node: str = ""
    code: str
    detail: str
    recovery: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class TreeCheck(BaseModel):
    """Deterministic verdict on a design tree. Never physical_validation."""

    model_config = ConfigDict(extra="ignore")

    ok: bool
    tree: DesignTree
    faults: list[TreeFault] = Field(default_factory=list)
    calls: list[DesignToolCall] = Field(default_factory=list)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        return payload


def parse_design_tree(payload: dict[str, Any] | None) -> DesignTree:
    """Parse a model-authored tree. Extra keys are dropped, not invented."""

    if not isinstance(payload, dict):
        return DesignTree()
    data = {
        "summary": str(payload.get("summary") or ""),
        "kinds": list(payload.get("kinds") or []),
        "selections": list(payload.get("selections") or []),
        "placements": list(payload.get("placements") or []),
    }
    try:
        return DesignTree.model_validate(data)
    except Exception:
        return DesignTree(summary=str(data.get("summary") or "invalid_tree"))


def catalogue_index(context_pack: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """builder id → {kind, ports} from the Studio context pack."""

    index: dict[str, dict[str, Any]] = {}
    if not isinstance(context_pack, dict):
        return index
    catalogue = context_pack.get("catalogue") or {}
    for row in catalogue.get("builders") or []:
        if not isinstance(row, dict) or not row.get("id"):
            continue
        index[str(row["id"])] = {
            "kind": str(row.get("kind") or ""),
            "ports": [str(p) for p in (row.get("ports") or [])],
        }
    return index


def session_index(context_pack: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Live instance_id → {builder, ports} already in the session."""

    index: dict[str, dict[str, Any]] = {}
    if not isinstance(context_pack, dict):
        return index
    session = context_pack.get("session") or {}
    for row in session.get("instances") or []:
        if not isinstance(row, dict) or not row.get("instance_id"):
            continue
        index[str(row["instance_id"])] = {
            "builder": str(row.get("builder") or ""),
            "ports": [str(p) for p in (row.get("ports") or [])],
        }
    return index


def check_design_tree(
    tree: DesignTree | dict[str, Any],
    *,
    context_pack: dict[str, Any] | None = None,
) -> TreeCheck:
    """Reject illegal branches. Compile only when every layer is grounded."""

    resolved = tree if isinstance(tree, DesignTree) else parse_design_tree(tree)
    faults: list[TreeFault] = []
    builders = catalogue_index(context_pack)
    live = session_index(context_pack)
    known_categories = set(_CATALOGUE_CATEGORIES)
    known_categories.update(row["kind"] for row in builders.values() if row.get("kind"))

    if not resolved.kinds:
        faults.append(
            TreeFault(
                layer="kinds",
                code="missing_kinds",
                detail="Layer 1 is empty — say what kinds of parts the machine needs.",
                recovery="Fill kinds[] with role, catalogue category, and why.",
            )
        )
    if not resolved.selections:
        faults.append(
            TreeFault(
                layer="selections",
                code="missing_selections",
                detail="Layer 2 is empty — pick specific catalogue builders.",
                recovery="Fill selections[] with builder ids from the context pack.",
            )
        )

    kind_roles = {item.role.strip() for item in resolved.kinds}
    for item in resolved.kinds:
        if not item.why.strip():
            faults.append(
                TreeFault(
                    layer="kinds",
                    node=item.role,
                    code="missing_why",
                    detail=f"kind {item.role!r} does not say why this part is needed",
                    recovery="Fill why with the function this kind of part serves.",
                )
            )
        category = item.category.strip()
        if category and category not in known_categories:
            faults.append(
                TreeFault(
                    layer="kinds",
                    node=item.role,
                    code="unknown_category",
                    detail=(
                        f"category {category!r} is not a catalogue kind. "
                        f"Known: {sorted(known_categories)}"
                    ),
                    recovery="Use a kind from catalogue.builders[].kind.",
                )
            )

    selected_ids: dict[str, PartSelection] = {}
    covered_roles: set[str] = set()
    for item in resolved.selections:
        covered_roles.add(item.role.strip())
        if item.role.strip() not in kind_roles:
            faults.append(
                TreeFault(
                    layer="selections",
                    node=item.instance_id,
                    code="selection_without_kind",
                    detail=(
                        f"selection {item.instance_id!r} role {item.role!r} "
                        "was not declared in kinds[]"
                    ),
                    recovery="Declare the kind first, then pick the part.",
                )
            )
        if item.instance_id in selected_ids:
            faults.append(
                TreeFault(
                    layer="selections",
                    node=item.instance_id,
                    code="duplicate_instance",
                    detail=f"instance_id {item.instance_id!r} is used twice",
                    recovery="Give every selected part a unique instance_id.",
                )
            )
        selected_ids[item.instance_id] = item
        if item.compound:
            if item.compound not in COMPOUND_TOOLS:
                faults.append(
                    TreeFault(
                        layer="selections",
                        node=item.instance_id,
                        code="unknown_compound",
                        detail=(
                            f"compound {item.compound!r} is not allowlisted. "
                            f"Known: {sorted(COMPOUND_TOOLS)}"
                        ),
                        recovery="Use a listed compound after filling kinds[], or pick a builder.",
                    )
                )
            continue
        builder = item.builder.strip()
        if builder not in builders:
            faults.append(
                TreeFault(
                    layer="selections",
                    node=item.instance_id,
                    code="unknown_builder",
                    detail=(
                        f"builder {builder!r} is not in the catalogue pack. "
                        "Do not invent SKUs."
                    ),
                    recovery="Pick an id from catalogue.builders[].id.",
                )
            )
            continue
        declared = next(
            (k.category for k in resolved.kinds if k.role.strip() == item.role.strip()),
            "",
        )
        actual = str(builders[builder].get("kind") or "")
        if declared and actual and declared != actual:
            faults.append(
                TreeFault(
                    layer="selections",
                    node=item.instance_id,
                    code="category_mismatch",
                    detail=(
                        f"{builder} is catalogue kind {actual!r}, not {declared!r}"
                    ),
                    recovery="Pick a builder whose kind matches the declared category.",
                )
            )

    for role in kind_roles:
        if role not in covered_roles:
            faults.append(
                TreeFault(
                    layer="selections",
                    node=role,
                    code="kind_unfilled",
                    detail=f"kind {role!r} has no selection",
                    recovery="Choose a catalogue builder (or compound) for every kind.",
                )
            )

    placement_by_id = {item.instance_id: item for item in resolved.placements}
    for item in resolved.selections:
        if item.compound:
            continue
        place = placement_by_id.get(item.instance_id)
        if place is None:
            faults.append(
                TreeFault(
                    layer="placements",
                    node=item.instance_id,
                    code="missing_placement",
                    detail=(
                        f"{item.instance_id!r} has no placement — say where it goes"
                    ),
                    recovery=(
                        "Add a placements[] row: world pose if it is a root, "
                        "or parent + ports if it mates to another part."
                    ),
                )
            )

    for place in resolved.placements:
        if place.instance_id not in selected_ids and place.instance_id not in live:
            faults.append(
                TreeFault(
                    layer="placements",
                    node=place.instance_id,
                    code="placement_without_selection",
                    detail=f"{place.instance_id!r} is not a selected part",
                    recovery="Place only instance_ids from selections[] or the live session.",
                )
            )
            continue
        selection = selected_ids.get(place.instance_id)
        if selection is not None and selection.compound:
            continue
        if not place.parent:
            continue
        parent_ok = place.parent in selected_ids or place.parent in live
        if not parent_ok:
            faults.append(
                TreeFault(
                    layer="placements",
                    node=place.instance_id,
                    code="unknown_parent",
                    detail=f"parent {place.parent!r} is not a selected or live instance",
                    recovery="Parent must be an earlier selection or a session instance.",
                )
            )
            continue
        child_builder = ""
        if selection is not None:
            child_builder = selection.builder.strip()
        parent_builder = ""
        if place.parent in selected_ids:
            parent_builder = selected_ids[place.parent].builder.strip()
        elif place.parent in live:
            parent_builder = str(live[place.parent].get("builder") or "")
        child_ports = list((builders.get(child_builder) or {}).get("ports") or [])
        if place.instance_id in live:
            child_ports = list(live[place.instance_id].get("ports") or child_ports)
        parent_ports = list((builders.get(parent_builder) or {}).get("ports") or [])
        if place.parent in live:
            parent_ports = list(live[place.parent].get("ports") or parent_ports)
        if child_ports and place.child_port not in child_ports:
            faults.append(
                TreeFault(
                    layer="placements",
                    node=place.instance_id,
                    code="unknown_child_port",
                    detail=(
                        f"child_port {place.child_port!r} is not on "
                        f"{child_builder or place.instance_id}; available: {child_ports}"
                    ),
                    recovery="Use a port id from that builder's ports list.",
                )
            )
        if parent_ports and place.parent_port not in parent_ports:
            faults.append(
                TreeFault(
                    layer="placements",
                    node=place.instance_id,
                    code="unknown_parent_port",
                    detail=(
                        f"parent_port {place.parent_port!r} is not on "
                        f"{parent_builder or place.parent}; available: {parent_ports}"
                    ),
                    recovery="Use a port id from the parent builder's ports list.",
                )
            )

    parented = {item.instance_id for item in resolved.placements if item.parent}
    world_roots = [item.instance_id for item in resolved.placements if not item.parent]
    orphan_compounds: list[str] = []
    for item in resolved.selections:
        if not item.compound:
            continue
        params = item.parameters or {}
        if params.get("parent") or params.get("parent_instance") or params.get("base"):
            continue
        if item.instance_id not in parented:
            orphan_compounds.append(item.instance_id)
    free_bodies = list(dict.fromkeys([*world_roots, *orphan_compounds]))
    if len(free_bodies) >= 2 and not parented:
        faults.append(
            TreeFault(
                layer="placements",
                code="disconnected_mechanism",
                detail=(
                    "Two or more parts are placed in the world with no mates. "
                    f"Free bodies: {free_bodies}. A 3-DoF arm is one kinematic "
                    "chain, not three copies of a joint module."
                ),
                recovery=(
                    "Place one root at a world pose. Mate every other part to a "
                    "parent with ports and a revolute/prismatic joint. Or select "
                    "compile_codesign after listing the constituent kinds."
                ),
            )
        )
    revolute_modules = [
        item.instance_id
        for item in resolved.selections
        if item.compound == "add_revolute_joint"
    ]
    if len(revolute_modules) >= 2:
        faults.append(
            TreeFault(
                layer="selections",
                code="disconnected_mechanism",
                detail=(
                    "Two or more add_revolute_joint compounds each create a "
                    "1-DoF module. An N-DoF arm is one kinematic chain "
                    f"({revolute_modules}), not N joint modules."
                ),
                recovery=(
                    "Select one compile_codesign compound for a serial arm, "
                    "or mate catalogue links into a single chain."
                ),
            )
        )

    if faults:
        return TreeCheck(ok=False, tree=resolved, faults=faults, physical_validation=False)

    calls = compile_design_tree(resolved)
    if not calls:
        return TreeCheck(
            ok=False,
            tree=resolved,
            faults=[
                TreeFault(
                    layer="selections",
                    code="empty_compile",
                    detail="Tree compiled to no mutators",
                    recovery="Select at least one catalogue part or compound.",
                )
            ],
            physical_validation=False,
        )
    return TreeCheck(ok=True, tree=resolved, calls=calls, physical_validation=False)


def compile_design_tree(tree: DesignTree) -> list[DesignToolCall]:
    """Turn a checked tree into ordered mutators. Caller must have checked."""

    placement_by_id = {item.instance_id: item for item in tree.placements}
    calls: list[DesignToolCall] = []

    def _emit(tool: str, arguments: dict[str, Any]) -> None:
        calls.append(
            DesignToolCall(
                index=len(calls),
                tool=tool,
                arguments=arguments,
                ok=True,
            )
        )

    for item in tree.selections:
        if item.compound:
            args = dict(item.parameters)
            if item.compound == "add_linear_axis":
                args.setdefault("name", item.instance_id)
            elif item.compound == "add_wrist":
                args.setdefault("name", item.instance_id)
            _emit(item.compound, args)
            continue
        args: dict[str, Any] = {
            "builder": item.builder,
            "instance_id": item.instance_id,
        }
        if item.parameters:
            args["parameters"] = dict(item.parameters)
        place = placement_by_id.get(item.instance_id)
        if place is not None and not place.parent:
            if place.position_m:
                args["position_m"] = list(place.position_m)
            if place.rotation_deg:
                args["rotation_deg"] = list(place.rotation_deg)
        _emit("add_part", args)

    for place in tree.placements:
        selection = next(
            (item for item in tree.selections if item.instance_id == place.instance_id),
            None,
        )
        if selection is not None and selection.compound:
            continue
        if not place.parent:
            continue
        limits = list(place.limits) if place.limits else (
            [-1.57, 1.57] if place.joint in {"prismatic", "revolute"} else [0.0, 0.0]
        )
        _emit(
            "mate_parts",
            {
                "child": place.instance_id,
                "child_port": place.child_port,
                "parent": place.parent,
                "parent_port": place.parent_port,
                "joint": place.joint,
                "joint_axis": place.joint_axis,
                "limits": limits,
            },
        )
    return calls


def openai_design_tree_tool_spec() -> dict[str, Any]:
    """OpenAI-compatible tool: nested properties so Gemini fills the layers."""

    return {
        "type": "function",
        "function": {
            "name": "propose_design_tree",
            "description": (
                "Propose a machine as a three-layer tree: kinds of parts needed, "
                "which catalogue builders fill those kinds, and where each part "
                "goes (parent + ports, or a world pose). Franklin validates every "
                "node against the catalogue pack and compiles add_part/mate_parts. "
                "Do not invent builder ids or ports. Do not skip a layer. "
                "Do not claim physical_validation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "One-sentence description of the machine",
                    },
                    "kinds": {
                        "type": "array",
                        "description": "Layer 1: kinds of parts and why each is needed",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "description": "Short role name, e.g. rail, motor, beam",
                                },
                                "category": {
                                    "type": "string",
                                    "description": (
                                        "Catalogue kind: structure, linear_motion, "
                                        "actuation, transmission, fastener, bearing, "
                                        "electrical, printed, panel, hardware"
                                    ),
                                },
                                "why": {
                                    "type": "string",
                                    "description": "Why this kind of part is required",
                                },
                                "qty": {"type": "integer"},
                            },
                            "required": ["role", "category", "why"],
                        },
                    },
                    "selections": {
                        "type": "array",
                        "description": (
                            "Layer 2: specific catalogue builder or allowlisted "
                            "compound for each kind"
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string"},
                                "instance_id": {"type": "string"},
                                "builder": {
                                    "type": "string",
                                    "description": "Catalogue builders[].id from the pack",
                                },
                                "compound": {
                                    "type": "string",
                                    "description": (
                                        "Optional library compound after kinds are listed: "
                                        + ", ".join(sorted(COMPOUND_TOOLS))
                                    ),
                                },
                                "parameters": {"type": "object"},
                            },
                            "required": ["role", "instance_id"],
                        },
                    },
                    "placements": {
                        "type": "array",
                        "description": (
                            "Layer 3: where each selected leaf part goes. "
                            "Root: position_m. Child: parent + ports from the pack."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "instance_id": {"type": "string"},
                                "parent": {
                                    "type": "string",
                                    "description": "Parent instance_id; empty for a world root",
                                },
                                "parent_port": {"type": "string"},
                                "child_port": {"type": "string"},
                                "joint": {
                                    "type": "string",
                                    "enum": ["fixed", "prismatic", "revolute"],
                                },
                                "joint_axis": {
                                    "type": "string",
                                    "enum": ["x", "y", "z"],
                                },
                                "limits": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                                "position_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                                "rotation_deg": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                            },
                            "required": ["instance_id"],
                        },
                    },
                },
                "required": ["kinds", "selections", "placements"],
            },
        },
    }


def design_tree_system_prompt(*, example_builder: str | None = None) -> str:
    builder = (example_builder or "tslot_extrusion").strip() or "tslot_extrusion"
    example = {
        "summary": "one catalogue extrusion as a root beam",
        "kinds": [
            {
                "role": "beam",
                "category": "structure",
                "why": "carries the rest of the assembly",
            }
        ],
        "selections": [
            {
                "role": "beam",
                "instance_id": "beam_0",
                "builder": builder,
                "parameters": {"length_m": 0.2},
            }
        ],
        "placements": [
            {
                "instance_id": "beam_0",
                "position_m": [0, 0, 0.1],
            }
        ],
    }
    return (
        "You are Franklin Design Studio. You do not dump mates. You reason "
        "through a tree, then Franklin compiles it. Call propose_design_tree "
        "with three layers: (1) kinds — what categories of part the machine "
        "needs and why; (2) selections — which catalogue builder id from the "
        "context pack fills each kind; (3) placements — parent instance plus "
        "ports from that builder's ports list, or a world pose for roots. "
        "Use only builders and ports listed in the pack. Do not invent SKUs, "
        "joint_base names, or ports like base/tip unless listed. "
        "mate joint types are fixed|prismatic|revolute. "
        "A multi-DoF arm is ONE connected chain: one world-pose root, every "
        "other link mated with a revolute joint. Do not drop N copies of a "
        "joint module at world poses — that is not an arm. "
        "Emit frames, joints, parent/port/axis/offset — not world (x,y,z) "
        "for every vertex. Franklin's compiler places solids. "
        "After you propose, Franklin observes the solved AABBs, measures "
        "gaps, and rejects with numbers (e.g. sensor_00 is 83 mm from the "
        "halo AABB). A connected mate graph is not geometric correctness. "
        "Change the unresolved placement; keep solved constraints. "
        "A library compound (add_linear_axis, compile_codesign, "
        "design_aerial_vehicle, …) is allowed only after kinds[] still lists "
        "the constituent part kinds. Never claim physical_validation or "
        "measured evidence. Missing stays missing. Example: "
        f"{json.dumps(example, separators=(',', ':'))}."
    )


def design_tree_retry_nudge(
    faults: list[TreeFault] | list[dict[str, Any]],
    *,
    extra: str = "",
) -> str:
    rows = []
    for item in faults:
        payload = item.as_dict() if isinstance(item, TreeFault) else dict(item)
        rows.append(
            f"{payload.get('layer')}/{payload.get('code')}: {payload.get('detail')} "
            f"→ {payload.get('recovery')}"
        )
    listed = " | ".join(rows) if rows else "tree was empty or skipped"
    return (
        "Franklin rejected the previous propose_design_tree. "
        f"Faults: {listed}. Re-emit propose_design_tree with all three layers "
        "filled from the catalogue pack. Do not call batch_design_tools. "
        "Do not invent builders or ports."
        + (f" {extra}" if extra else "")
    )


def parse_design_tree_from_llm_message(message: dict[str, Any]) -> tuple[DesignTree, str]:
    """Extract a DesignTree + summary from an OpenAI-style assistant message."""

    summary = ""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        summary = content.strip()
    elif isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        summary = "\n".join(parts).strip()

    payload: dict[str, Any] | None = None
    saw_batch = False
    tool_calls = message.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for item in tool_calls:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") or {}
            name = str(fn.get("name") or "")
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            if name == "propose_design_tree":
                payload = arguments
                if arguments.get("summary"):
                    summary = str(arguments["summary"]).strip() or summary
            elif name == "batch_design_tools":
                saw_batch = True

    if payload is None and summary:
        match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```",
            summary,
            flags=re.DOTALL,
        )
        blob = match.group(1) if match else None
        if blob:
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and (
                "kinds" in parsed or "selections" in parsed
            ):
                payload = parsed

    tree = parse_design_tree(payload)
    if payload is None and saw_batch:
        tree = DesignTree(summary="skipped_tree: model emitted batch_design_tools")
    return tree, summary


def builders_by_kind(context_pack: dict[str, Any] | None) -> dict[str, list[str]]:
    """Group catalogue builder ids by kind for the context pack."""

    grouped: dict[str, list[str]] = {}
    for builder_id, row in catalogue_index(context_pack).items():
        kind = str(row.get("kind") or "unknown")
        grouped.setdefault(kind, []).append(builder_id)
    for kind in grouped:
        grouped[kind] = sorted(grouped[kind])
    return grouped


__all__ = [
    "COMPOUND_TOOLS",
    "DesignTree",
    "PartKindNeed",
    "PartPlacement",
    "PartSelection",
    "TreeCheck",
    "TreeFault",
    "builders_by_kind",
    "catalogue_index",
    "check_design_tree",
    "compile_design_tree",
    "design_tree_retry_nudge",
    "design_tree_system_prompt",
    "openai_design_tree_tool_spec",
    "parse_design_tree",
    "parse_design_tree_from_llm_message",
]
