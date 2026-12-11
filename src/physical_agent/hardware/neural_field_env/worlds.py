"""Artificial worlds for causal learning.

A solver is not handed the complete dynamics. It can learn the system
while solving it. Novel-rule worlds are generated from a seed so
memorization of a fixed table cannot win the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .types import FieldEnvError, sha256_payload

WorldKind = Literal[
    "discrete_causal",
    "continuous_physics",
    "tool_use",
    "abstract_semantic",
    "novel_rule",
    "arc_agi3",
]


def _obs(payload: dict[str, Any], *, hidden: bool = False) -> dict[str, Any]:
    data = dict(payload)
    data["hidden_complete_dynamics"] = hidden
    data["physical_validation"] = False
    return data


@dataclass
class ToyWorld:
    kind: WorldKind
    seed: int
    name: str
    state: dict[str, Any]
    hidden: dict[str, Any]
    action_ids: list[str]
    goal: dict[str, Any]
    steps: int = 0
    observations: int = 0
    interventions: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    def available_actions(self) -> list[dict[str, Any]]:
        rows = []
        for ident in self.action_ids:
            kind = "epistemic" if ident.startswith(("measure", "observe", "query", "ask")) else "intervention"
            if ident in {"wait", "select"}:
                kind = "internal"
            rows.append({"id": ident, "kind": kind, "available": True})
        return rows

    def goal_satisfied(self) -> bool:
        for key, value in self.goal.items():
            if self.state.get(key) != value:
                return False
        return True

    def observe(self) -> dict[str, Any]:
        self.observations += 1
        return _obs({"state": dict(self.state), "goal": dict(self.goal), "steps": self.steps})

    def act(self, action_id: str) -> dict[str, Any]:
        if action_id not in self.action_ids:
            raise FieldEnvError(
                "illegal_action",
                f"{action_id!r} is not in A(s)",
                recovery=[f"choose one of {self.action_ids}"],
            )
        self.steps += 1
        kind = "epistemic" if action_id.startswith(("measure", "observe", "query")) else "intervention"
        if kind == "intervention":
            self.interventions += 1
        else:
            self.observations += 1
        result = self._apply(action_id)
        self.log.append({"action": action_id, "kind": kind, "obs": result})
        return _obs({"action": action_id, "kind": kind, **result, "goal_satisfied": self.goal_satisfied()})

    def _apply(self, action_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "seed": self.seed,
            "state": dict(self.state),
            "goal": dict(self.goal),
            "actions": self.available_actions(),
            "steps": self.steps,
            "observations": self.observations,
            "interventions": self.interventions,
            "goal_satisfied": self.goal_satisfied(),
            "digest": sha256_payload({"kind": self.kind, "seed": self.seed, "state": self.state}),
            "true_dynamics_revealed": False,
            "physical_validation": False,
        }


@dataclass
class DiscreteCausalWorld(ToyWorld):
    """Objects with a hidden heating → expansion law."""

    kind: WorldKind = "discrete_causal"
    name: str = "heating_metal"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.state:
            self.state = {
                "material": "metal",
                "heated": False,
                "temperature_high": False,
                "expanded": False,
                "last_measurement": None,
            }
        if not self.hidden:
            self.hidden = {"law": "heat -> temperature_high -> expanded"}
        if not self.action_ids:
            self.action_ids = ["heat_action", "wait", "measure_temperature", "measure_length", "observe"]
        if not self.goal:
            self.goal = {"expanded": True}

    def _apply(self, action_id: str) -> dict[str, Any]:
        if action_id == "heat_action":
            self.state["heated"] = True
            self.state["temperature_high"] = True
            return {"observed": {"heated": True}, "note": "applied heat"}
        if action_id == "wait":
            if self.state["temperature_high"]:
                self.state["expanded"] = True
            return {"observed": {"waited": True}}
        if action_id == "measure_temperature":
            self.state["last_measurement"] = "temperature"
            return {"observed": {"temperature_high": self.state["temperature_high"]}}
        if action_id == "measure_length":
            self.state["last_measurement"] = "length"
            return {"observed": {"expanded": self.state["expanded"]}}
        return {"observed": {k: self.state[k] for k in ("heated", "expanded") if k in self.state}}


@dataclass
class ContinuousPhysicsWorld(ToyWorld):
    """Unit-mass spring. Stiffness is hidden. SI: m, N/m, s."""

    kind: WorldKind = "continuous_physics"
    name: str = "spring_mass"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        k = 4.0 + 6.0 * float(rng.random())
        if not self.hidden:
            self.hidden = {"k_n_per_m": k, "mass_kg": 1.0}
        if not self.state:
            self.state = {"x_m": 0.4, "v_m_s": 0.0, "t_s": 0.0}
        if not self.action_ids:
            self.action_ids = ["push", "observe_position", "wait"]
        if not self.goal:
            self.goal = {"near_rest": True}

    def goal_satisfied(self) -> bool:
        return abs(float(self.state["x_m"])) < 0.08 and abs(float(self.state["v_m_s"])) < 0.12

    def _apply(self, action_id: str) -> dict[str, Any]:
        k = float(self.hidden["k_n_per_m"])
        dt = 0.08
        x = float(self.state["x_m"])
        v = float(self.state["v_m_s"])
        if action_id == "push":
            v -= 0.35
        a = -k * x - 0.4 * v
        v = v + dt * a
        x = x + dt * v
        self.state["x_m"] = x
        self.state["v_m_s"] = v
        self.state["t_s"] = float(self.state["t_s"]) + dt
        if action_id == "observe_position":
            return {"observed": {"x_m": x, "t_s": self.state["t_s"]}, "units": {"x": "m", "t": "s"}}
        return {"observed": {"acted": action_id}}


@dataclass
class ToolUseWorld(ToyWorld):
    """Hidden affordance: the stick opens the door; the rock does not."""

    kind: WorldKind = "tool_use"
    name: str = "door_affordance"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        opener = "stick" if rng.random() > 0.3 else "stick"
        if not self.state:
            self.state = {"door_open": False, "holding": None, "tried": []}
        if not self.hidden:
            self.hidden = {"opens_with": opener}
        if not self.action_ids:
            self.action_ids = ["pick_stick", "pick_rock", "use_held", "observe"]
        if not self.goal:
            self.goal = {"door_open": True}

    def _apply(self, action_id: str) -> dict[str, Any]:
        if action_id == "pick_stick":
            self.state["holding"] = "stick"
            return {"observed": {"holding": "stick"}}
        if action_id == "pick_rock":
            self.state["holding"] = "rock"
            return {"observed": {"holding": "rock"}}
        if action_id == "use_held":
            held = self.state.get("holding")
            self.state["tried"] = list(self.state.get("tried") or []) + [held]
            opened = held == self.hidden["opens_with"]
            self.state["door_open"] = bool(opened)
            return {"observed": {"door_open": self.state["door_open"], "used": held}}
        return {"observed": {"door_open": self.state["door_open"], "holding": self.state.get("holding")}}


@dataclass
class AbstractSemanticWorld(ToyWorld):
    """FEL-only relations, no physical embodiment."""

    kind: WorldKind = "abstract_semantic"
    name: str = "fel_relations"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.state:
            self.state = {"known_relations": [], "query": None, "inferred": []}
        if not self.hidden:
            self.hidden = {"relations": [("heat", "causes", "expansion")]}
        if not self.action_ids:
            self.action_ids = ["query_heat", "query_expansion", "oneshot_insert", "infer"]
        if not self.goal:
            self.goal = {"inferred_contains_expansion": True}

    def goal_satisfied(self) -> bool:
        return "expansion" in (self.state.get("inferred") or [])

    def _apply(self, action_id: str) -> dict[str, Any]:
        if action_id == "oneshot_insert":
            rel = self.hidden["relations"][0]
            known = list(self.state["known_relations"])
            if rel not in known:
                known.append(list(rel))
            self.state["known_relations"] = known
            return {"observed": {"inserted": list(rel)}}
        if action_id == "infer":
            inferred = []
            for a, _r, b in self.state["known_relations"]:
                if a == "heat":
                    inferred.append(b)
            self.state["inferred"] = inferred
            return {"observed": {"inferred": inferred}}
        if action_id == "query_heat":
            self.state["query"] = "heat"
            return {"observed": {"active": "heat"}}
        self.state["query"] = "expansion"
        return {"observed": {"active": "expansion"}}


@dataclass
class NovelRuleWorld(ToyWorld):
    """Procedural hidden transition table over four symbols."""

    kind: WorldKind = "novel_rule"
    name: str = "novel_symbols"
    seed: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    hidden: dict[str, Any] = field(default_factory=dict)
    action_ids: list[str] = field(default_factory=list)
    goal: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        symbols = ["alpha", "beta", "gamma", "delta"]
        perm = rng.permutation(4)
        table = {symbols[i]: symbols[int(perm[i])] for i in range(4)}
        start = symbols[int(rng.integers(0, 4))]
        target = table[start]
        if not self.hidden:
            self.hidden = {"table": table}
        if not self.state:
            self.state = {"symbol": start, "target": target, "seen": []}
        if not self.action_ids:
            self.action_ids = ["probe_alpha", "probe_beta", "probe_gamma", "probe_delta", "commit"]
        if not self.goal:
            self.goal = {"matched": True}

    def goal_satisfied(self) -> bool:
        return bool(self.state.get("matched"))

    def _apply(self, action_id: str) -> dict[str, Any]:
        table: dict[str, str] = self.hidden["table"]
        if action_id == "commit":
            self.state["matched"] = self.state["symbol"] == self.state["target"]
            return {"observed": {"matched": self.state["matched"], "symbol": self.state["symbol"]}}
        probe = action_id.split("_", 1)[1]
        nxt = table[probe]
        self.state["seen"] = list(self.state["seen"]) + [{"from": probe, "to": nxt}]
        # Acting on the current symbol advances it when probed.
        if probe == self.state["symbol"]:
            self.state["symbol"] = nxt
        return {"observed": {"from": probe, "to": nxt}}


def make_world(kind: str, *, seed: int = 0) -> ToyWorld:
    key = (kind or "discrete_causal").strip().lower()
    if key in {"discrete_causal", "heating_metal", "causal"}:
        return DiscreteCausalWorld(seed=seed)
    if key in {"continuous_physics", "spring", "spring_mass"}:
        return ContinuousPhysicsWorld(seed=seed)
    if key in {"tool_use", "tools", "door"}:
        return ToolUseWorld(seed=seed)
    if key in {"abstract_semantic", "fel", "semantic"}:
        return AbstractSemanticWorld(seed=seed)
    if key in {"novel_rule", "novel"}:
        return NovelRuleWorld(seed=seed)
    if key in {"arc_agi3", "arc", "nf01"} or key.startswith(("pr01", "tr01", "bl01", "cl01", "rc01", "in01", "cm01", "nf01")):
        from .arc_agi3 import ArcAgi3World

        name = "nf01" if key in {"arc_agi3", "arc"} else key
        return ArcAgi3World(seed=seed, name=name)
    raise FieldEnvError(
        "unknown_world",
        f"unknown world {kind!r}",
        recovery=["discrete_causal", "continuous_physics", "tool_use",
                  "abstract_semantic", "novel_rule", "arc_agi3"],
    )


__all__ = [
    "AbstractSemanticWorld",
    "ContinuousPhysicsWorld",
    "DiscreteCausalWorld",
    "NovelRuleWorld",
    "ToolUseWorld",
    "ToyWorld",
    "make_world",
]
