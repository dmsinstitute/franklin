"""World constructors. Later: cycles, delays beyond unit, stochastic, hidden."""

from __future__ import annotations

from typing import Any

import numpy as np

from ...types import FieldEnvError
from .causal_graph import CausalWorld


def switch_door_world(seed: int = 0) -> CausalWorld:
    """Spec example: switch→relay, button→door, relay∧door→reward."""

    return CausalWorld(
        names=["X1", "X2", "X3", "X4", "X5"],
        parents={"X1": [], "X2": [], "X3": ["X1"], "X4": ["X2"], "X5": ["X3", "X4"]},
        seed=int(seed),
    )


def chain_world(*, depth: int = 2, seed: int = 0, distractors: int = 1) -> CausalWorld:
    """A→B→C… plus unused distractor roots. Actions should be the first root."""

    names = [chr(ord("A") + i) for i in range(depth + 1)]
    parents = {names[0]: []}
    for i in range(1, len(names)):
        parents[names[i]] = [names[i - 1]]
    for k in range(int(distractors)):
        d = f"D{k}"
        names.append(d)
        parents[d] = []
    return CausalWorld(names=names, parents=parents, seed=int(seed))


def correlation_confound_world(seed: int = 0) -> CausalWorld:
    """C→A, C→B (A correlates with B; do(A)↛B) and D→E (genuine)."""

    return CausalWorld(
        names=["A", "B", "C", "D", "E"],
        parents={"C": [], "D": [], "A": ["C"], "B": ["C"], "E": ["D"]},
        seed=int(seed),
    )


def random_dag_world(
    *,
    n: int = 5,
    max_parents: int = 2,
    seed: int = 0,
    hidden: bool = False,
    cyclic: bool = False,
    stochastic: bool = False,
    continuous: bool = False,
) -> CausalWorld:
    if hidden or cyclic or stochastic or continuous:
        raise FieldEnvError(
            "causal_variant_missing",
            "cycles, stochastic causes, continuous variables, and hidden "
            "variables are not in the initial generator",
            recovery=["use a DAG of binary observed variables"],
        )
    rng = np.random.default_rng(int(seed))
    n = int(max(2, min(12, n)))
    names = [f"X{i+1}" for i in range(n)]
    parents: dict[str, list[str]] = {nm: [] for nm in names}
    for i in range(1, n):
        k = int(rng.integers(0, max_parents + 1))
        if k == 0:
            continue
        pool = list(range(i))
        rng.shuffle(pool)
        parents[names[i]] = [names[j] for j in pool[:k]]
    return CausalWorld(names=names, parents=parents, seed=int(seed))


def later_variants() -> dict[str, str]:
    return {
        "cycles": "missing",
        "delayed_effects_beyond_unit": "missing",
        "stochastic_causes": "missing",
        "continuous_variables": "missing",
        "hidden_variables": "missing",
        "partial_observability": "missing",
    }
