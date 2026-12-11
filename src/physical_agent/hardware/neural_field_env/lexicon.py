"""Declared semantic lexicon for the neural-field MVP (100–1,000 concepts).

Institute FEL (~39 compiled concepts) is the typed world-model language.
This lexicon adds a workstation-scale concept sheet so the field has
identifiable modes for objects, properties, relations, processes, actions,
goals, and uncertainty. Each row is ``declared``. Compiling the FEL overlay
does not mutate the Institute live seed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from .types import sha256_payload

RepKind = Literal[
    "concept",
    "object",
    "property",
    "relation",
    "causal_relation",
    "process",
    "action",
    "state",
    "goal",
    "preference",
    "uncertainty",
    "composition",
]

_PARENT = {
    "concept": "pattern",
    "object": "system",
    "property": "state",
    "relation": "causal_relation",
    "causal_relation": "causal_relation",
    "process": "action",
    "action": "action",
    "state": "state",
    "goal": "goal",
    "preference": "goal",
    "uncertainty": "uncertainty",
    "composition": "pattern",
}


def _row(ident: str, kind: RepKind, *, means: str | None = None,
         related: tuple[str, ...] = ()) -> dict[str, Any]:
    title = ident.replace("_", " ")
    parent = _PARENT[kind]
    return {
        "id": ident,
        "name": title[:1].upper() + title[1:],
        "kind": kind,
        "parent": parent,
        "means": means or f"{title[:1].upper() + title[1:]} is a {parent}.",
        "related": list(related),
        "evidence": "declared",
    }


def _catalog() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Representation types themselves.
    for kind in _PARENT:
        rows.append(_row(f"kind_{kind}", "concept", means=f"The representation kind {kind} is a pattern."))

    physics_objects = (
        "metal", "copper", "iron", "aluminum", "wood", "stone", "water", "air",
        "spring", "mass", "fluid", "beam", "joint", "wire", "magnet", "coil",
        "tank", "particle", "tracer", "wall", "lever", "wedge", "screw", "pulley",
        "door", "stick", "rock", "rope", "container", "heater", "sensor",
    )
    properties = (
        "temperature", "heat", "length", "expansion", "force", "mass_value",
        "stiffness", "damping", "velocity", "position", "pressure", "density",
        "charge", "potential", "phase", "amplitude", "frequency", "coherence",
        "friction", "hardness", "conductivity", "opacity", "volume", "entropy",
        "energy", "power", "momentum", "strain", "stress", "affinity",
    )
    processes = (
        "heating", "cooling", "melting", "freezing", "flowing", "oscillating",
        "diffusing", "reacting", "colliding", "binding", "decaying", "growing",
        "compressing", "expanding_process", "conducting", "radiating",
        "interfering", "resonating", "folding", "unfolding",
    )
    actions = (
        "observe", "measure", "push", "pull", "heat_action", "wait", "query",
        "ask", "tell", "select", "inhibit", "excite", "experiment", "intervene",
        "seek_information", "open", "close", "attach", "detach", "stir",
    )
    relations = (
        "causes", "prevents", "enables", "part_of", "near", "before", "after",
        "greater_than", "same_as", "opposite", "supports", "blocks",
        "heats", "expands", "attracts", "repels", "affords",
    )
    causal = (
        "heating_causes_expansion",
        "force_causes_acceleration",
        "stiffness_resists_displacement",
        "friction_dissipates_energy",
        "current_causes_field",
        "gradient_causes_flow",
        "affordance_enables_action",
        "observation_updates_belief",
        "error_drives_correction",
        "subgoal_enables_goal",
    )
    states = (
        "hot", "cold", "expanded", "contracted", "open_state", "closed_state",
        "rest", "moving", "stable", "unstable", "metastable", "saturated",
        "empty", "full", "known", "unknown_state", "goal_reached",
    )
    goals = (
        "goal_expanded", "goal_at_rest", "goal_open", "goal_known_rule",
        "goal_low_uncertainty", "goal_match_template", "goal_reach_site",
    )
    preferences = (
        "prefer_few_observations", "prefer_low_energy", "prefer_stable",
        "prefer_true_beliefs", "prefer_short_paths",
    )
    uncertainty = (
        "hidden_rule", "hidden_affordance", "sensor_noise", "model_error",
        "unknown_coupling", "unknown_stiffness",
    )
    composition = (
        "metal_at_temperature", "mass_on_spring", "heat_on_metal",
        "tool_on_object", "agent_in_world", "concept_bound_to_role",
        "oscillator_pair", "bump_pair", "goal_and_constraint",
        "cause_and_effect",
    )
    extra_concepts = (
        "world_model_mode", "working_memory_bump", "long_term_kernel",
        "separatrix", "attractor", "basin", "eigenmode", "heteroclinic_channel",
        "reachable_set", "semantic_input", "drive", "plasticity", "consolidation",
        "susceptibility", "barrier", "metric_g", "manifold_m", "field_u",
        "cognition_per_joule", "learning_efficiency",
    )

    for ident in physics_objects:
        rel = ("metal",) if ident in {"copper", "iron", "aluminum"} else ()
        rows.append(_row(ident, "object", related=rel))
    for ident in properties:
        rows.append(_row(ident, "property"))
    for ident in processes:
        rows.append(_row(ident, "process"))
    for ident in actions:
        rows.append(_row(ident, "action"))
    for ident in relations:
        rows.append(_row(ident, "relation"))
    for ident in causal:
        rows.append(_row(ident, "causal_relation"))
    for ident in states:
        rows.append(_row(ident, "state"))
    for ident in goals:
        rows.append(_row(ident, "goal"))
    for ident in preferences:
        rows.append(_row(ident, "preference"))
    for ident in uncertainty:
        rows.append(_row(ident, "uncertainty"))
    for ident in composition:
        rows.append(_row(ident, "composition"))
    for ident in extra_concepts:
        rows.append(_row(ident, "concept"))

    # Named one-shot experiment pair.
    rows.append(_row(
        "heating_metal",
        "process",
        means="Heating metal is an action.",
        related=("heat", "metal", "heating"),
    ))
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        unique.append(row)
    return unique


@lru_cache(maxsize=1)
def lexicon_rows() -> tuple[dict[str, Any], ...]:
    return tuple(_catalog())


def lexicon_by_id() -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in lexicon_rows()}


def lexicon_stats() -> dict[str, Any]:
    rows = lexicon_rows()
    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    return {
        "n": len(rows),
        "kinds": kinds,
        "digest": sha256_payload({"ids": [r["id"] for r in rows]}),
        "evidence": "declared",
        "physical_validation": False,
    }


def fel_thermo_source() -> str:
    """Small FEL fragment for the heat → expansion experiment."""

    rows = [
        ("heat", "signal"),
        ("metal", "system"),
        ("temperature", "state"),
        ("expansion", "state"),
        ("heating", "action"),
        ("copper", "system"),
    ]
    lines = ["module dms.institute.neural_field_thermo", ""]
    article = {"action": "an", "signal": "a", "system": "a", "state": "a"}
    for ident, parent in rows:
        art = article[parent]
        title = ident[:1].upper() + ident[1:]
        lines.append(f"concept {ident}:")
        lines.append(f"    means: {title} is {art} {parent}.")
        lines.append(f"    {art} {parent}.")
        lines.append("")
    return "\n".join(lines)


def fel_overlay_source() -> str:
    """Controlled FEL that only names already-defined Institute parents."""

    article = {
        "action": "an",
        "uncertainty": "an",
        "information": "an",
        "observation": "an",
        "agent": "an",
        "estimate": "an",
        "error": "an",
        "experiment": "an",
        "abstraction": "an",
        "assumption": "an",
    }
    lines = ["module dms.institute.neural_field_mvp", ""]
    for row in lexicon_rows():
        parent = row["parent"]
        ident = row["id"]
        title = row["name"]
        art = article.get(parent, "a")
        lines.append(f"concept {ident}:")
        lines.append(f"    means: {title} is {art} {parent}.")
        lines.append(f"    {art} {parent}.")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "fel_overlay_source",
    "fel_thermo_source",
    "lexicon_by_id",
    "lexicon_rows",
    "lexicon_stats",
]
