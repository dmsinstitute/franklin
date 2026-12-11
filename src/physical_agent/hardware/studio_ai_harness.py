"""Studio AI mini-harness — catalogue-grounded design trees.

The LLM does **not** talk to the live MCP server. It must fill
``propose_design_tree`` (kinds of parts → specific builders → placement).
Franklin checks every node against the catalogue pack, compiles
``add_part`` / ``mate_parts``, dry-runs them as one ``DesignTranscript``, and
stages a digest-gated Apply. Verifiers still decide; ``physical_validation``
stays false.

Before each Propose / Build LLM turn, :func:`build_ai_context_pack` injects an
inventory-first pack (tools, catalogue builders grouped by kind, session
state, constraints) so the model works from Franklin's real placeables rather
than inventing SKUs.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .design_session import DesignToolCall
from .proposal_apply import APPLY_MUTATORS

#: Curated mutators the LLM may batch. Subset of ``APPLY_MUTATORS`` — omit
#: waiver / HIL / evidence stampers that would greenwash missing data.
BATCHABLE_DESIGN_TOOLS: frozenset[str] = frozenset(
    {
        "add_part",
        "place_instance",
        "mate_parts",
        "unmate_part",
        "remove_instance",
        "declare_drive",
        "add_revolute_joint",
        "attach_to_joint",
        "add_motor_drive",
        "add_motor_mount",
        "add_linear_axis",
        "add_wrist",
        "set_joint",
        "place_part_at",
        "set_requirements",
        "apply_morphology_contract",
        "compile_articulated_structure",
        "compile_codesign",
        "compile_actuation_program",
        "add_rotary_drive_stack",
        "add_joint_module",
    }
) & APPLY_MUTATORS

#: Compact keyword hints for allowlisted batch tools (not full JSON Schema).
BATCH_TOOL_ARG_HINTS: dict[str, str] = {
    "add_part": "builder, parameters?, instance_id?, position_m?, rotation_deg?",
    "place_instance": "instance_id, position_m?, rotation_deg?",
    "mate_parts": (
        "child, child_port, parent, parent_port, "
        "joint?=fixed|prismatic|revolute (type, not a name like joint_base), "
        "joint_axis?=x|y|z, limits?, offset_m?, roll_deg?, role? — ports MUST "
        "be ids from the builder's ports list in the context pack (never invent "
        "base/tip)"
    ),
    "unmate_part": "instance_id",
    "remove_instance": "instance_id",
    "declare_drive": "joint, motor, transmission?, …",
    "add_revolute_joint": "name, parent, parent_port?, limits?, …",
    "attach_to_joint": "joint_name, child, child_port?, …",
    "add_motor_drive": "joint_name, frame?, ratio?, …",
    "add_motor_mount": "parent, frame?, …",
    "add_linear_axis": "travel_m?, rail_series?, name?, …",
    "add_wrist": "name?, forearm_length_m?, parent?, …",
    "set_joint": "instance_id, value",
    "place_part_at": "builder or instance + world pose",
    "set_requirements": "requirements: [{id,kind,…}]",
    "apply_morphology_contract": "contract dict",
    "compile_articulated_structure": "specification (structure IR)",
    "compile_codesign": "specification (CoDesignSpec source)",
    "compile_actuation_program": "specification (actuation program IR)",
    "add_rotary_drive_stack": "joint + stack fields",
    "add_joint_module": "module / joint packaging fields",
}

#: Keys that must be present and non-empty for a call to dry-run without
#: KeyError. Empty ``arguments: {}`` is always invalid.
BATCH_TOOL_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "add_part": ("builder",),
    "place_instance": ("instance_id",),
    "mate_parts": ("child", "child_port", "parent", "parent_port"),
    "unmate_part": ("instance_id",),
    "remove_instance": ("instance_id",),
    "declare_drive": ("joint", "motor"),
    "add_revolute_joint": ("name", "parent"),
    "attach_to_joint": ("joint_name", "child"),
    "add_motor_drive": ("joint_name",),
    "add_motor_mount": ("parent",),
    "set_joint": ("instance_id", "value"),
    "set_requirements": ("requirements",),
    "apply_morphology_contract": ("contract",),
    "compile_articulated_structure": ("specification",),
    "compile_codesign": ("specification",),
    "compile_actuation_program": ("specification",),
    "add_rotary_drive_stack": ("joint_name",),
    "add_joint_module": ("joint_name",),
}

#: JSON Schema property hints declared inside each tool's ``arguments`` object.
#: Gemini free models leave ``arguments`` as ``{}`` when the schema is only
#: ``{type: object}``; nested ``properties`` + ``required`` fill the keys.
_JS_STRING: dict[str, Any] = {"type": "string"}
_JS_NUMBER: dict[str, Any] = {"type": "number"}
_JS_OBJECT: dict[str, Any] = {"type": "object"}
_JS_NUM_ARRAY: dict[str, Any] = {"type": "array", "items": {"type": "number"}}
_JS_OBJ_ARRAY: dict[str, Any] = {"type": "array", "items": {"type": "object"}}

BATCH_TOOL_ARGUMENT_PROPERTIES: dict[str, dict[str, dict[str, Any]]] = {
    "add_part": {
        "builder": {
            **_JS_STRING,
            "description": "Catalogue builder id from the context pack",
        },
        "instance_id": dict(_JS_STRING),
        "parameters": dict(_JS_OBJECT),
        "position_m": dict(_JS_NUM_ARRAY),
        "rotation_deg": dict(_JS_NUM_ARRAY),
    },
    "place_instance": {
        "instance_id": dict(_JS_STRING),
        "position_m": dict(_JS_NUM_ARRAY),
        "rotation_deg": dict(_JS_NUM_ARRAY),
    },
    "mate_parts": {
        "child": dict(_JS_STRING),
        "child_port": dict(_JS_STRING),
        "parent": dict(_JS_STRING),
        "parent_port": dict(_JS_STRING),
        # Joint *type* for the mate — not an invented name like joint_base.
        "joint": {
            "type": "string",
            "enum": ["fixed", "prismatic", "revolute"],
            "description": (
                "Mate joint type only (fixed|prismatic|revolute). "
                "Not a joint name — do not invent joint_base."
            ),
        },
        "joint_axis": {
            "type": "string",
            "enum": ["x", "y", "z"],
            "description": "Axis for prismatic/revolute mates",
        },
        "limits": dict(_JS_NUM_ARRAY),
        "offset_m": dict(_JS_NUMBER),
        "roll_deg": dict(_JS_NUMBER),
        "role": dict(_JS_STRING),
    },
    "unmate_part": {"instance_id": dict(_JS_STRING)},
    "remove_instance": {"instance_id": dict(_JS_STRING)},
    "declare_drive": {
        "joint": dict(_JS_STRING),
        "motor": dict(_JS_STRING),
        "transmission": dict(_JS_OBJECT),
    },
    "add_revolute_joint": {
        "name": dict(_JS_STRING),
        "parent": dict(_JS_STRING),
        "parent_port": dict(_JS_STRING),
        "limits": dict(_JS_NUM_ARRAY),
    },
    "attach_to_joint": {
        "joint_name": dict(_JS_STRING),
        "child": dict(_JS_STRING),
        "child_port": dict(_JS_STRING),
    },
    "add_motor_drive": {
        "joint_name": dict(_JS_STRING),
        "frame": dict(_JS_STRING),
        "ratio": dict(_JS_NUMBER),
    },
    "add_motor_mount": {
        "parent": dict(_JS_STRING),
        "frame": dict(_JS_STRING),
    },
    "add_linear_axis": {
        "travel_m": dict(_JS_NUMBER),
        "rail_series": dict(_JS_STRING),
        "name": dict(_JS_STRING),
    },
    "add_wrist": {
        "name": dict(_JS_STRING),
        "forearm_length_m": dict(_JS_NUMBER),
        "parent": dict(_JS_STRING),
    },
    "set_joint": {
        "instance_id": dict(_JS_STRING),
        "value": dict(_JS_NUMBER),
    },
    "place_part_at": {
        "builder": dict(_JS_STRING),
        "instance_id": dict(_JS_STRING),
        "position_m": dict(_JS_NUM_ARRAY),
    },
    "set_requirements": {"requirements": dict(_JS_OBJ_ARRAY)},
    "apply_morphology_contract": {"contract": dict(_JS_OBJECT)},
    "compile_articulated_structure": {"specification": dict(_JS_OBJECT)},
    "compile_codesign": {"specification": dict(_JS_OBJECT)},
    "compile_actuation_program": {"specification": dict(_JS_OBJECT)},
    "add_rotary_drive_stack": {
        "joint_name": dict(_JS_STRING),
        "motor": dict(_JS_STRING),
    },
    "add_joint_module": {"joint_name": dict(_JS_STRING)},
}

#: Preferred catalogue builders for few-shot examples (must exist in pack).
_FEW_SHOT_BUILDER_CANDIDATES: tuple[str, ...] = (
    "tslot_extrusion",
    "stepper_motor",
    "printed_bracket",
    "nema17_mount",
)

#: Read/verify / non-batchable mutator names the model may *know about*.
#: Execution of batch_design_tools still enforces BATCHABLE_DESIGN_TOOLS only.
_DESIGN_AWARENESS_EXTRAS: frozenset[str] = frozenset(
    {
        "list_parts",
        "inspect_design",
        "check_requirements",
        "analyse_session",
        "analyse_printability",
        "check_motion",
        "check_design_collisions",
        "verify_design",
        "check_fabrication_readiness",
        "list_adapter_capabilities",
        "diagnose_design",
        "plan_revise",
        "shopping_list_session",
        "build_guide_session",
    }
)

_MAX_BATCH = 12

#: Soft character budget for the catalogue section (Flash-Lite free-tier
#: friendliness). Prefer compressing dimension-table rows over dropping
#: catalogue/printed/machined builders.
_DEFAULT_CATALOGUE_CHAR_BUDGET = 28_000
_DEFAULT_MAX_DIM_TABLE_IDS = 180
_DEFAULT_MAX_INSTANCES = 80
_DEFAULT_MAX_MATES = 80

#: Cache of mate port ids per builder (same source as Studio/MCP mate_parts).
_BUILDER_PORTS_CACHE: dict[str, tuple[str, ...]] = {}


def batchable_tool_names() -> list[str]:
    return sorted(BATCHABLE_DESIGN_TOOLS)


def batchable_tools_with_hints() -> list[dict[str, str]]:
    return [
        {
            "tool": name,
            "args": BATCH_TOOL_ARG_HINTS.get(name, "see MCP schema"),
        }
        for name in batchable_tool_names()
    ]


def design_awareness_tool_names() -> list[str]:
    """Compact inventory of design-relevant names outside the batch allowlist."""

    non_batch_mutators = APPLY_MUTATORS - BATCHABLE_DESIGN_TOOLS
    return sorted(non_batch_mutators | _DESIGN_AWARENESS_EXTRAS)


def argument_schema_for_tool(tool: str) -> dict[str, Any]:
    """JSON Schema for one allowlisted tool's ``arguments`` object."""

    props = {
        key: dict(schema)
        for key, schema in (BATCH_TOOL_ARGUMENT_PROPERTIES.get(tool) or {}).items()
    }
    required = list(BATCH_TOOL_REQUIRED_KEYS.get(tool) or ())
    for key in required:
        props.setdefault(key, dict(_JS_STRING))
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def _batch_call_any_of_variants() -> list[dict[str, Any]]:
    """Per-tool ``anyOf`` variants (enum singleton + nested required args)."""

    variants: list[dict[str, Any]] = []
    for tool in batchable_tool_names():
        variants.append(
            {
                "type": "object",
                "properties": {
                    # Gemini rejects JSON Schema ``const``; use single-value enum.
                    "tool": {"type": "string", "enum": [tool]},
                    "arguments": argument_schema_for_tool(tool),
                },
                "required": ["tool", "arguments"],
            }
        )
    return variants


def openai_batch_tool_spec_flat() -> dict[str, Any]:
    """Fallback mega-schema: one arguments object with all known properties.

    Use when a provider rejects ``anyOf``. Required keys are still enforced
    server-side via :func:`batch_calls_are_valid`. Omit JSON Schema
    ``maxItems`` — Gemini OpenAI-compat rejects it on large tool payloads.
    """

    props: dict[str, dict[str, Any]] = {}
    for tool in batchable_tool_names():
        for key, schema in (BATCH_TOOL_ARGUMENT_PROPERTIES.get(tool) or {}).items():
            props.setdefault(key, dict(schema))
        for key in BATCH_TOOL_REQUIRED_KEYS.get(tool) or ():
            props.setdefault(key, dict(_JS_STRING))
    return {
        "type": "function",
        "function": {
            "name": "batch_design_tools",
            "description": (
                "Emit an ordered batch of Franklin Design Studio MCP mutators "
                f"(≤{_MAX_BATCH} calls). Fill the required argument keys for "
                "each chosen tool (see context pack). Use only catalogue "
                "builder IDs from the context pack. Do not invent measured "
                "evidence or set physical_validation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Short plain-language summary of the batch",
                    },
                    "calls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {
                                    "type": "string",
                                    "enum": batchable_tool_names(),
                                },
                                "arguments": {
                                    "type": "object",
                                    "properties": props,
                                    "description": (
                                        "Keyword arguments; include required "
                                        "keys for the chosen tool"
                                    ),
                                },
                            },
                            "required": ["tool", "arguments"],
                        },
                    },
                },
                "required": ["calls"],
            },
        },
    }


def openai_batch_tool_spec() -> dict[str, Any]:
    """One OpenAI-compatible tool that carries an ordered call batch.

    Declares nested ``arguments`` properties + ``required`` per tool via
    ``anyOf`` so Gemini free models fill real keys (open ``{type: object}``
    yields hollow ``{}``). Omit JSON Schema ``maxItems`` — Gemini OpenAI-compat
    rejects it on this payload; :func:`validate_tool_batch` still caps length.
    """

    return {
        "type": "function",
        "function": {
            "name": "batch_design_tools",
            "description": (
                "Emit an ordered batch of Franklin Design Studio MCP mutators. "
                "Franklin will dry-run the whole batch as one proposal; the user "
                "must Apply. Only use allowlisted tools listed in the context "
                "pack. Fill every required argument key for each tool. Use only "
                "catalogue builder IDs from the context pack — do not invent "
                "SKUs. Do not invent measured evidence or set "
                "physical_validation. Prefer compact batches "
                f"(≤{_MAX_BATCH} calls). Known tools: "
                + ", ".join(batchable_tool_names())
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Short plain-language summary of the batch",
                    },
                    "calls": {
                        "type": "array",
                        "items": {"anyOf": _batch_call_any_of_variants()},
                    },
                },
                "required": ["calls"],
            },
        },
    }


def design_batch_system_prompt(*, example_builder: str | None = None) -> str:
    builder = (example_builder or "tslot_extrusion").strip() or "tslot_extrusion"
    example = (
        '{"summary":"place one catalogue extrusion",'
        '"calls":[{"tool":"add_part","arguments":{"builder":"'
        + builder
        + '","instance_id":"rail_0","parameters":{"length_m":0.2},'
        '"position_m":[0,0,0.1]}}]}'
    )
    return (
        "You are Franklin Design Studio. Design by calling batch_design_tools "
        "with an ordered list of MCP mutators. You propose only — Franklin "
        "dry-runs and the user Applies. Use only builders and tools listed in "
        "the per-build context pack. Do not invent catalogue IDs or SKUs. "
        "Assembly rules: create parts (add_part / place / compile_*) before "
        "mates; mate_parts.joint must be fixed, prismatic, or revolute — never "
        "an invented name like joint_base; joint names must come from "
        "mate_parts / add_revolute_joint / compile_codesign outputs you define "
        "in earlier calls in the same batch; only reference instances you "
        "create earlier. For mate_parts / attach_to_joint / add_revolute_joint, "
        "use only port ids listed on each builder's ports (or session instance "
        "ports) in the context pack — do not invent ports like base or tip "
        "unless listed. For multi-DOF arms / robot arms when compile_codesign "
        "is in the allowlist, prefer compile_codesign (or add_linear_axis / "
        "add_part+mate with real ports) over inventing joint graphs. For "
        "revolute/prismatic mates set non-zero limits (e.g. [-1.57,1.57]); "
        "(0,0) is treated as fixed. Never "
        "claim physical_validation, fab_ready, or measured evidence. Missing "
        "stays missing. Every call MUST have a non-empty arguments object with "
        "the real required keys (e.g. add_part needs builder from the "
        "catalogue). Hollow calls like {\"tool\":\"add_part\",\"arguments\":{}} "
        "are rejected. Example of a valid batch_design_tools payload: "
        f"{example}. "
        "If the goal is a dextrous hand with arm, prefer compile_codesign with "
        "a branched architecture_intent (arm→palm→fingers) plus set_requirements "
        "for grasp/reach/payload when stated. "
        "Geometry contract: one world-pose root; mate every other body; "
        "consecutive AABB gaps must be small. Do not dump N copies at the "
        "origin. Franklin's geometry judge measures the scene and returns "
        "typed residuals — those numbers are authoritative, not your "
        "description. If you cannot form valid tool "
        "arguments, return an empty calls array and explain in summary."
    )


def pick_example_builder(context_pack: dict[str, Any] | None = None) -> str:
    """Choose a real catalogue builder id from the pack for few-shot prompts."""

    builders: list[str] = []
    if isinstance(context_pack, dict):
        catalogue = context_pack.get("catalogue") or {}
        for row in catalogue.get("builders") or []:
            if isinstance(row, dict) and row.get("id"):
                builders.append(str(row["id"]))
    for candidate in _FEW_SHOT_BUILDER_CANDIDATES:
        if candidate in builders:
            return candidate
    if builders:
        return builders[0]
    return _FEW_SHOT_BUILDER_CANDIDATES[0]


def few_shot_batch_example(context_pack: dict[str, Any] | None = None) -> dict[str, Any]:
    """Filled few-shot batch using a real builder id from the context pack."""

    builder = pick_example_builder(context_pack)
    args: dict[str, Any] = {
        "builder": builder,
        "instance_id": "example_part_0",
        "position_m": [0.0, 0.0, 0.1],
    }
    if builder == "tslot_extrusion":
        args["parameters"] = {"length_m": 0.2}
    return {
        "summary": f"Place one {builder} from the catalogue inventory.",
        "calls": [
            {
                "tool": "add_part",
                "arguments": args,
            }
        ],
    }


def hollow_batch_retry_nudge(context_pack: dict[str, Any] | None = None) -> str:
    """Stricter user nudge after a hollow / invalid batch_design_tools reply."""

    builder = pick_example_builder(context_pack)
    example = {
        "tool": "add_part",
        "arguments": {
            "builder": builder,
            "instance_id": "rail_0",
        },
    }
    return (
        "Your previous batch_design_tools call had empty or incomplete "
        "arguments. arguments must be non-empty objects with real catalogue "
        "builder IDs from the context pack; example: "
        f"{json.dumps(example, separators=(',', ':'))}. "
        "Re-emit batch_design_tools with filled arguments only, or return "
        "calls: [] if you cannot."
    )


def looks_like_mate_port_error(error: str | None) -> bool:
    """True when a dry-run fault is an unknown / invented mate port id."""

    text = str(error or "")
    lower = text.lower()
    if "has no port" in lower:
        return True
    if "no port" in lower and "available:" in lower:
        return True
    return False


def looks_like_unknown_joint_type_error(error: str | None) -> bool:
    """True when mate_parts got an invented joint name as the joint *type*."""

    text = str(error or "")
    lower = text.lower()
    return "unknown joint" in lower and (
        "expected fixed" in lower or "prismatic" in lower or "revolute" in lower
    )


def dry_run_fault_text(preview: dict[str, Any] | None) -> str | None:
    """Extract the first actionable dry-run fault string from a preview."""

    if not isinstance(preview, dict) or preview.get("ok"):
        return None
    for row in preview.get("errors") or []:
        if not isinstance(row, dict):
            continue
        err = str(row.get("error") or "").strip()
        if err:
            tool = row.get("tool")
            if tool:
                return f"{tool}: {err}"
            return err
    top = str(preview.get("error") or "").strip()
    return top or None


def dry_run_port_fault_text(preview: dict[str, Any] | None) -> str | None:
    """Extract a mate-port fault from a dry-run preview, if any."""

    fault = dry_run_fault_text(preview)
    if fault and looks_like_mate_port_error(fault):
        return fault
    return None


def mate_port_retry_nudge(
    error: str,
    context_pack: dict[str, Any] | None = None,
) -> str:
    """Nudge after dry-run failed on an invalid mate port name."""

    examples: list[str] = []
    if isinstance(context_pack, dict):
        catalogue = context_pack.get("catalogue") or {}
        for row in catalogue.get("builders") or []:
            if not isinstance(row, dict):
                continue
            ports = row.get("ports")
            builder_id = row.get("id")
            if builder_id and isinstance(ports, list) and ports:
                examples.append(f"{builder_id}:{list(ports)[:8]}")
            if len(examples) >= 6:
                break
    sample = "; ".join(examples) if examples else "see catalogue.builders[].ports"
    return (
        "Franklin dry-run rejected the previous batch because a mate used an "
        f"unknown port: {error}. Fix child_port/parent_port to ids from each "
        "builder's ports list in the context pack (examples: "
        f"{sample}). Do not invent base/tip unless listed. Re-emit "
        "batch_design_tools with corrected mate_parts only."
    )


def dry_run_fault_retry_nudge(
    error: str,
    context_pack: dict[str, Any] | None = None,
) -> str:
    """One-shot fault-aware nudge after a non-hollow llm_tool_batch dry-run fail."""

    if looks_like_mate_port_error(error):
        return mate_port_retry_nudge(error, context_pack)
    extra = ""
    lower = str(error or "").lower()
    if "geometry_judge" in lower or any(
        code in lower
        for code in ("parts_pile", "multiple_world_roots", "mated_bodies_separated")
    ):
        return (
            "Franklin's geometry judge rejected the previous layout with a "
            f"measured residual: {error}. A connected mate graph is not "
            "enough. Emit one world-pose root and mate every other body so "
            "consecutive AABB gaps are ≤ 50 mm. Do not drop N copies at the "
            "origin. Change the unresolved placement; keep solved constraints. "
            "Re-emit propose_design_tree. Do not claim physical_validation."
        )
    if "travel limits" in lower or "(0, 0)" in lower:
        extra = (
            " For revolute/prismatic mates set non-zero limits "
            "(e.g. limits:[-1.57,1.57]); (0,0) is treated as fixed. "
        )
    return (
        "Franklin dry-run rejected the previous design tree: "
        f"{error}. Re-emit propose_design_tree. Keep kinds → selections → "
        "placements. Only reference instance_ids you selected; prefer "
        "catalogue builders and ports from the pack; a compound "
        "(add_linear_axis / compile_codesign / design_aerial_vehicle) is "
        "allowed only after kinds[] lists the constituent parts. "
        "mate joint must be fixed, prismatic, or revolute. "
        "Do not call batch_design_tools. Do not invent joint_base."
        f"{extra}"
    )


def mate_ports_for_builder(builder: str) -> list[str]:
    """Return mate port ids for a catalogue/printed/machined builder.

    Same underlying part definitions Studio and MCP ``mate_parts`` resolve.
    Results are cached; unknown builders yield an empty list.
    """

    name = (builder or "").strip()
    if not name or name.startswith("spec:"):
        return []
    cached = _BUILDER_PORTS_CACHE.get(name)
    if cached is not None:
        return list(cached)
    ports = _resolve_builder_ports(name)
    _BUILDER_PORTS_CACHE[name] = tuple(ports)
    return list(ports)


def _resolve_builder_ports(builder: str) -> list[str]:
    try:
        from .catalogue import CATALOGUE, SAMPLE_ARGUMENTS
        from .machined import MACHINED
        from .printed import PRINTED_PARTS
    except Exception:
        return []
    try:
        if builder in MACHINED:
            part = MACHINED[builder]()
        elif builder in CATALOGUE:
            part = CATALOGUE[builder](**SAMPLE_ARGUMENTS.get(builder, {}))
        elif builder in PRINTED_PARTS:
            part = PRINTED_PARTS[builder]().part
        else:
            return []
        return [item.id for item in (part.ports or [])]
    except Exception:
        return []


def coerce_call_arguments(row: dict[str, Any]) -> dict[str, Any]:
    """Resolve per-call args from nested ``arguments`` or legacy ``arguments_json``.

    Preference order:
    1. Non-empty nested ``arguments`` object (current schema)
    2. Non-empty ``arguments_json`` string → ``json.loads`` → dict (compat)
    3. Empty dict (hollow)
    """

    arguments = row.get("arguments")
    if isinstance(arguments, dict) and arguments:
        return dict(arguments)

    raw_json = row.get("arguments_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and parsed:
            return dict(parsed)
        return {}

    if isinstance(arguments, dict):
        return {}
    return {}


def call_has_required_arguments(tool: str, arguments: dict[str, Any] | None) -> bool:
    """True when arguments are a non-empty object covering known required keys."""

    if not isinstance(arguments, dict) or not arguments:
        return False
    required = BATCH_TOOL_REQUIRED_KEYS.get(tool)
    if not required:
        # Tools without an explicit key list still need at least one real arg.
        return any(v is not None and v != "" and v != [] and v != {} for v in arguments.values())
    for key in required:
        if key not in arguments:
            return False
        value = arguments[key]
        if value is None or value == "" or value == [] or value == {}:
            return False
    return True


def batch_calls_are_valid(calls: list[DesignToolCall]) -> tuple[bool, str]:
    """Return (ok, reason). Hollow / missing-required-arg batches are not ok."""

    if not calls:
        return False, "empty_batch"
    for call in calls:
        if not call_has_required_arguments(call.tool, call.arguments):
            return (
                False,
                f"hollow_or_incomplete_arguments:{call.tool}",
            )
    return True, "ok"


def filter_valid_tool_batch(
    calls: list[DesignToolCall],
) -> tuple[list[DesignToolCall], list[str]]:
    """Keep only calls with required args; return (kept, drop_reasons)."""

    kept: list[DesignToolCall] = []
    dropped: list[str] = []
    for call in calls:
        if call_has_required_arguments(call.tool, call.arguments):
            kept.append(
                DesignToolCall(
                    index=len(kept),
                    tool=call.tool,
                    arguments=dict(call.arguments),
                    ok=True,
                )
            )
        else:
            dropped.append(f"{call.tool}:missing_required_args")
    return kept, dropped


def parse_batch_from_llm_message(message: dict[str, Any]) -> tuple[list[DesignToolCall], str]:
    """Extract DesignToolCalls + summary from an OpenAI-style assistant message."""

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

    raw_calls: list[dict[str, Any]] = []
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
            if name == "batch_design_tools":
                nested = arguments.get("calls")
                if isinstance(nested, list):
                    raw_calls.extend(
                        row for row in nested if isinstance(row, dict)
                    )
                if arguments.get("summary"):
                    summary = str(arguments["summary"]).strip() or summary
            elif name in BATCHABLE_DESIGN_TOOLS:
                raw_calls.append({"tool": name, "arguments": arguments})

    # Fallback: fenced JSON in content
    if not raw_calls and summary:
        match = re.search(
            r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```",
            summary,
            flags=re.DOTALL,
        )
        blob = match.group(1) if match else None
        if blob:
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("calls"), list):
                raw_calls.extend(
                    row for row in parsed["calls"] if isinstance(row, dict)
                )
                if parsed.get("summary"):
                    summary = str(parsed["summary"]).strip() or summary
            elif isinstance(parsed, list):
                raw_calls.extend(row for row in parsed if isinstance(row, dict))

    return validate_tool_batch(raw_calls), summary


def validate_tool_batch(raw_calls: list[dict[str, Any]]) -> list[DesignToolCall]:
    """Keep only allowlisted tools; cap length; assign indices.

    Resolves nested ``arguments`` (preferred) or legacy ``arguments_json``.
    Does **not** drop hollow arguments — callers must use
    :func:`batch_calls_are_valid` / :func:`filter_valid_tool_batch` before
    treating a batch as ``llm_tool_batch``.
    """

    out: list[DesignToolCall] = []
    for row in raw_calls:
        if len(out) >= _MAX_BATCH:
            break
        tool = str(row.get("tool") or "").strip()
        if tool not in BATCHABLE_DESIGN_TOOLS:
            continue
        arguments = coerce_call_arguments(row)
        out.append(
            DesignToolCall(
                index=len(out),
                tool=tool,
                arguments=arguments,
                ok=True,
            )
        )
    return out


def _compact_envelope_mm(values: list[float] | None) -> list[float] | None:
    if not values:
        return None
    return [round(float(v), 1) for v in values[:3]]


def _catalogue_inventory(
    *,
    max_chars: int,
    max_dim_table_ids: int,
) -> dict[str, Any]:
    """Compact list_parts-style inventory for the LLM context pack."""

    from .editor import builder_specs

    specs = builder_specs()
    builders: list[dict[str, Any]] = []
    dim_specs: list[Any] = []
    for spec in specs:
        if spec.builder.startswith("spec:"):
            dim_specs.append(spec)
            continue
        builders.append(
            {
                "id": spec.builder,
                "kind": spec.category,
                "src": spec.source,
                "env_mm": _compact_envelope_mm(spec.envelope_mm),
                "params": [p.name for p in spec.parameters[:6]],
                # Mate port ids from the same part definitions mate_parts uses.
                "ports": mate_ports_for_builder(spec.builder),
            }
        )

    by_category: dict[str, dict[str, Any]] = {}
    for spec in dim_specs:
        bucket = by_category.setdefault(
            spec.category, {"count": 0, "example_ids": []}
        )
        bucket["count"] += 1

    # Fill example ids round-robin across categories so no category is starved.
    remaining = max(0, int(max_dim_table_ids))
    categories = sorted(by_category)
    dim_included = 0
    if remaining and categories:
        # First pass: up to 3 examples per category.
        for cat in categories:
            if remaining <= 0:
                break
            take = min(3, remaining, by_category[cat]["count"])
            if take <= 0:
                continue
            examples = [
                s.builder
                for s in dim_specs
                if s.category == cat
            ][:take]
            by_category[cat]["example_ids"] = examples
            remaining -= len(examples)
            dim_included += len(examples)
        # Second pass: fill leftover budget from largest categories.
        if remaining > 0:
            for cat in sorted(
                categories, key=lambda c: by_category[c]["count"], reverse=True
            ):
                if remaining <= 0:
                    break
                have = set(by_category[cat]["example_ids"])
                extras = [
                    s.builder
                    for s in dim_specs
                    if s.category == cat and s.builder not in have
                ][:remaining]
                if not extras:
                    continue
                by_category[cat]["example_ids"].extend(extras)
                remaining -= len(extras)
                dim_included += len(extras)

    dim_total = len(dim_specs)
    truncated = dim_included < dim_total

    catalogue: dict[str, Any] = {
        "builders": builders,
        "dimension_table": {
            "note": (
                "Dimension-table rows use builder id prefix 'spec:'. "
                "Prefer catalogue/printed builders when possible; do not invent ids."
            ),
            "by_category": {
                cat: {
                    "count": by_category[cat]["count"],
                    "example_ids": by_category[cat]["example_ids"],
                }
                for cat in categories
            },
        },
        "counts": {
            "builders_total": len(builders),
            "builders_included": len(builders),
            "dimension_table_total": dim_total,
            "dimension_table_ids_included": dim_included,
            "list_parts_total": len(specs),
        },
        "truncated": truncated,
        "sourcing": {
            "status": "unsourced",
            "note": (
                "standard designations and nominal dimensions only; "
                "no manufacturer, part number, or availability"
            ),
        },
    }

    # If still over budget, shrink dimension-table examples first (never empty
    # the placeable builders list).
    encoded = json.dumps(catalogue, sort_keys=True, default=str, separators=(",", ":"))
    if len(encoded) > max_chars and dim_included > 0:
        # Drop examples until under budget or none left.
        for cat in categories:
            by_category[cat]["example_ids"] = []
        dim_included = 0
        catalogue["dimension_table"]["by_category"] = {
            cat: {"count": by_category[cat]["count"], "example_ids": []}
            for cat in categories
        }
        catalogue["counts"]["dimension_table_ids_included"] = 0
        catalogue["truncated"] = True
        catalogue["truncation_note"] = (
            f"dimension_table example ids omitted to stay within "
            f"{max_chars} char catalogue budget; category counts retained"
        )
        encoded = json.dumps(
            catalogue, sort_keys=True, default=str, separators=(",", ":")
        )

    if len(encoded) > max_chars and builders:
        # Last resort: keep builder ids + kind + ports (still non-empty).
        # Ports stay even under budget pressure — inventing mate sites is worse
        # than omitting envelope/params.
        slim = [
            {
                "id": row["id"],
                "kind": row["kind"],
                "src": row.get("src"),
                "ports": list(row.get("ports") or []),
            }
            for row in builders
        ]
        catalogue["builders"] = slim
        catalogue["truncated"] = True
        catalogue["truncation_note"] = (
            catalogue.get("truncation_note")
            or "builder rows compressed to id/kind/src/ports under catalogue budget"
        )
        catalogue["counts"]["builders_included"] = len(slim)

    catalogue["counts"]["catalogue_chars"] = len(
        json.dumps(catalogue, sort_keys=True, default=str, separators=(",", ":"))
    )
    return catalogue


def _session_state(
    editor: Any | None,
    *,
    digests: dict[str, str] | None,
    instance_ids: list[str] | None,
    max_instances: int,
    max_mates: int,
) -> dict[str, Any]:
    digests = dict(digests or {})
    instances_out: list[dict[str, Any]] = []
    mates_out: list[dict[str, Any]] = []
    joints_out: list[dict[str, Any]] = []
    requirements: list[dict[str, Any]] = []
    ids = list(instance_ids or [])

    assembly = getattr(editor, "assembly", None) if editor is not None else None
    if assembly is not None:
        ids = [item.instance_id for item in assembly.instances]
        for item in assembly.instances[:max_instances]:
            instances_out.append(
                {
                    "instance_id": item.instance_id,
                    "part_id": item.part.id,
                    "builder": item.part.parameters.get("builder"),
                    "kind": item.part.category,
                    "standard": item.part.standard,
                    "ports": [port.id for port in (item.part.ports or [])],
                }
            )
        for mate in assembly.mates[:max_mates]:
            row = {
                "child": mate.child,
                "child_port": mate.child_port,
                "parent": mate.parent,
                "parent_port": mate.parent_port,
                "joint": mate.joint,
                "role": mate.role,
            }
            mates_out.append(row)
            if mate.joint != "fixed":
                joints_out.append(
                    {
                        **row,
                        "joint_axis": mate.joint_axis,
                        "limits": list(mate.limits),
                        "pose": mate.pose,
                    }
                )
        for req in list(assembly.requirement_records or [])[:40]:
            if isinstance(req, dict):
                requirements.append(
                    {
                        k: req.get(k)
                        for k in ("id", "kind", "value", "op", "unit", "note")
                        if k in req
                    }
                )

    return {
        "digests": digests,
        "instance_ids": ids[:max_instances],
        "instances": instances_out,
        "instances_truncated": len(ids) > max_instances,
        "instance_count": len(ids),
        "mates": mates_out,
        "mates_truncated": (
            len(getattr(assembly, "mates", []) or []) > max_mates
            if assembly is not None
            else False
        ),
        "mate_count": len(getattr(assembly, "mates", []) or [])
        if assembly is not None
        else 0,
        "joints": joints_out,
        "requirements": requirements,
    }


def build_ai_context_pack(
    editor: Any | None,
    goal: str,
    *,
    digests: dict[str, str] | None = None,
    instance_ids: list[str] | None = None,
    max_catalogue_chars: int = _DEFAULT_CATALOGUE_CHAR_BUDGET,
    max_dim_table_ids: int = _DEFAULT_MAX_DIM_TABLE_IDS,
    max_instances: int = _DEFAULT_MAX_INSTANCES,
    max_mates: int = _DEFAULT_MAX_MATES,
) -> dict[str, Any]:
    """Assemble the per-build inventory pack injected into Studio AI LLM turns.

    Always includes placeable catalogue/printed/machined builders. Dimension-
    table ``spec:*`` rows are compressed (category counts + capped examples)
    with ``truncated: true`` when not fully enumerated. Batch execution still
    allowlists mutators; awareness names are informational only.
    """

    session = _session_state(
        editor,
        digests=digests,
        instance_ids=instance_ids,
        max_instances=max_instances,
        max_mates=max_mates,
    )
    catalogue = _catalogue_inventory(
        max_chars=max_catalogue_chars,
        max_dim_table_ids=max_dim_table_ids,
    )
    truncated = bool(catalogue.get("truncated")) or bool(
        session.get("instances_truncated")
    ) or bool(session.get("mates_truncated"))

    pack: dict[str, Any] = {
        "schema": "franklin.studio_ai_context_pack.v1",
        "goal": (goal or "").strip(),
        "session": session,
        "batchable_tools": batchable_tools_with_hints(),
        "other_design_tools": design_awareness_tool_names(),
        "other_design_tools_note": (
            "Informational inventory only — batch_design_tools execution still "
            "enforces the allowlist. Evidence/HIL/waiver stampers are not "
            "batchable from AI mode."
        ),
        "catalogue": catalogue,
        "capabilities": {
            "physical_validation": False,
            "missing_stays_missing": True,
            "ai_mode": (
                "propose_design_tree (kinds → specific parts → placement) → "
                "catalogue check → compile mutators → dry-run → digest-gated Apply"
            ),
            "not_live_mcp_agent": True,
            "notes": [
                "Reason through a tree: kinds of parts, which catalogue "
                "builder fills each kind, where each part goes.",
                "Call propose_design_tree. Do not dump batch_design_tools mates.",
                "Use only builders and tools listed in this pack.",
                "Do not invent catalogue IDs.",
                "placements parent/child ports must be ids from each "
                "builder's ports (or session instance ports).",
                "mate joint is a type (fixed|prismatic|revolute), never "
                "an invented name like joint_base.",
                "A library compound is allowed only after kinds[] lists "
                "the constituent part kinds.",
                "Sim/LLM/fab_ready never promote physical_validation.",
                "Unknown builders are rejected before dry-run.",
                "Observe the live scene; predict the checker; Franklin "
                "measures AABBs. Mate-graph connectedness is not success.",
                "Emit frames/joints/ports, not a vertex soup. Geometry "
                "judge residuals (gap_m, extra_roots) are authoritative.",
            ],
        },
        "max_batch": _MAX_BATCH,
        "truncated": truncated,
        "note": (
            "Inventory-first context. Call propose_design_tree with kinds → "
            "selections → placements. Franklin checks the catalogue and "
            "compiles mutators; the user Applies. Missing evidence stays missing."
        ),
    }
    from .design_tree import COMPOUND_TOOLS, builders_by_kind

    pack["builders_by_kind"] = builders_by_kind(pack)
    pack["design_tree"] = {
        "tool": "propose_design_tree",
        "layers": ["kinds", "selections", "placements"],
        "compounds": sorted(COMPOUND_TOOLS),
        "note": (
            "Fill all three layers. Franklin rejects invented builders, "
            "skipped layers, and ports that are not on the part."
        ),
        "physical_validation": False,
    }
    return pack


def harness_context(
    *,
    goal: str,
    digests: dict[str, str],
    instance_ids: list[str],
    editor: Any | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper — prefer :func:`build_ai_context_pack`."""

    return build_ai_context_pack(
        editor,
        goal,
        digests=digests,
        instance_ids=instance_ids,
    )


def context_pack_summary(pack: dict[str, Any]) -> dict[str, Any]:
    """Small digest of a context pack for proposal responses / tests."""

    catalogue = pack.get("catalogue") or {}
    counts = catalogue.get("counts") or {}
    return {
        "schema": pack.get("schema"),
        "truncated": bool(pack.get("truncated")),
        "batchable_tool_count": len(pack.get("batchable_tools") or []),
        "other_design_tool_count": len(pack.get("other_design_tools") or []),
        "catalogue_builders_included": counts.get("builders_included"),
        "catalogue_builders_total": counts.get("builders_total"),
        "dimension_table_total": counts.get("dimension_table_total"),
        "dimension_table_ids_included": counts.get("dimension_table_ids_included"),
        "list_parts_total": counts.get("list_parts_total"),
        "instance_count": (pack.get("session") or {}).get("instance_count"),
        "physical_validation": False,
    }


__all__ = [
    "BATCHABLE_DESIGN_TOOLS",
    "BATCH_TOOL_ARG_HINTS",
    "BATCH_TOOL_ARGUMENT_PROPERTIES",
    "BATCH_TOOL_REQUIRED_KEYS",
    "argument_schema_for_tool",
    "batch_calls_are_valid",
    "batchable_tool_names",
    "batchable_tools_with_hints",
    "build_ai_context_pack",
    "call_has_required_arguments",
    "coerce_call_arguments",
    "context_pack_summary",
    "design_awareness_tool_names",
    "design_batch_system_prompt",
    "few_shot_batch_example",
    "filter_valid_tool_batch",
    "harness_context",
    "hollow_batch_retry_nudge",
    "looks_like_mate_port_error",
    "looks_like_unknown_joint_type_error",
    "dry_run_fault_text",
    "dry_run_fault_retry_nudge",
    "dry_run_port_fault_text",
    "mate_port_retry_nudge",
    "mate_ports_for_builder",
    "openai_batch_tool_spec",
    "openai_batch_tool_spec_flat",
    "parse_batch_from_llm_message",
    "pick_example_builder",
    "validate_tool_batch",
]
