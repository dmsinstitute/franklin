"""Experimental ladder (Tests 0–6) and the composition milestone.

A pass is a software measurement on a synthetic graph. It is not
intelligence, not an official benchmark score, and not physical_validation.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ...types import FieldEnvError
from ..agent.interface import ClosedLoop
from ..analysis.ablations import run_ablations
from ..environment.generator import (
    chain_world,
    correlation_confound_world,
    switch_door_world,
)
from ..metrics.intelligence import intelligence_gain, task_intelligence
from ..metrics.memory import separability
from ..pde.domain import parse_domain
from ..pde.solver import init_state, integrate
from ..record import ExperimentRecord

FIRST_SUCCESS_CRITERIA = [
    "fixed PDE interacts with multiple environments",
    "internal state changes through experience",
    "change persists after observations disappear",
    "changed state improves a later task",
    "later goal was not supplied during learning",
    "resetting learned field state removes most of the advantage",
    "effect measured here is software-only; physical_validation is false",
]


def _family_name(loop: ClosedLoop) -> str:
    fn = getattr(loop.family, "name", None)
    return fn() if callable(fn) else type(loop.family).__name__


def _record(loop: ClosedLoop, *, goal: str | None, outcome: dict[str, Any], metrics: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    rec = ExperimentRecord(
        pde_family=_family_name(loop),
        pde_parameters=loop.family.parameters() if hasattr(loop.family, "parameters") else {},
        seed=loop.seed,
        environment=loop.world.as_dict(),
        observation_mapping=loop.sensory.as_dict(),
        action_mapping=loop.actions.as_dict(),
        goal=goal,
        interventions=[row["action"] for row in loop.log],
        outcome=outcome,
        metrics=metrics,
        field_digest=loop.state.digest(),
        notes=notes,
    )
    return rec.as_dict()


def _loop_kw(pde: dict[str, Any] | None, family: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if pde:
        kw["pde"] = pde
    elif family is not None:
        kw["family"] = family
    return kw


def _probe_goal(loop: ClosedLoop, goal: str, *, budget: int = 12) -> dict[str, Any]:
    loop.world.reset()
    loop.goal = goal
    loop.log = []
    loop.evolve(loop.settle)
    n_int = 0
    for _ in range(int(budget)):
        choice = loop.act_once()
        if choice.startswith("INTERVENE"):
            n_int += 1
        if loop.world.state.get(goal) == 1:
            break
    success = loop.world.state.get(goal) == 1
    ig = task_intelligence(
        success=success,
        n_actions=n_int,
        time_steps=loop.world.t,
        energy_j=loop.energy_j,
    )
    return {
        "success": success,
        "n_actions": n_int,
        "trace": [row["action"] for row in loop.log],
        "final": dict(loop.world.state),
        **ig,
    }


def test0_stability(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    dom = parse_domain(pde) if pde else None
    if pde is not None or family is not None:
        st, fam = init_state(
            ndim=1,
            n=32,
            family=family or "fast_slow_hebbian",
            pde=pde,
            domain=dom,
            seed=seed,
            noise=0.05,
        )
    else:
        st, fam = init_state(ndim=2, ny=16, nx=16, family="reaction_diffusion", seed=seed, noise=0.05)
    I0 = np.zeros_like(st.u)
    I1 = np.zeros_like(st.u)
    if dom is not None:
        I1 = 0.8 * dom.in_mask()
    elif st.u.ndim == 2:
        I1[4:8, 4:8] = 0.8
    else:
        I1[4:12] = 0.8
    if dom is not None and dom.lattice is not None:
        dt = dom.lattice.euler_dt()
        target_t = 6.4 if st.u.ndim >= 3 else 8.0
        n_steps = int(np.ceil(target_t / max(dt, 1.0e-18)))
        n_steps = min(max(n_steps, 8), 200)
    else:
        dt = 0.08 if st.u.ndim >= 3 else 0.2
        n_steps = 80 if st.u.ndim >= 3 else 40
    a = integrate(st, I0, fam, n_steps=n_steps, dt=dt)
    b = integrate(st, I1, fam, n_steps=n_steps, dt=dt)
    finite = bool(np.isfinite(a.u).all() and np.isfinite(b.u).all())
    bound = float(np.max(np.abs(a.u))) < 20.0 and float(np.max(np.abs(b.u))) < 20.0
    if dom is not None:
        inn = dom.in_mask()
        sep = separability(a.u * inn, b.u * inn)
    else:
        sep = separability(a.u, b.u)
    different = sep > 0.02
    passed = finite and bound and different
    return {
        "ok": True,
        "test": 0,
        "name": "dynamical_stability",
        "passed": passed,
        "finite": finite,
        "bounded": bound,
        "input_separable": different,
        "separability": sep,
        "engineering_prerequisite": True,
        "physical_validation": False,
    }


def test1_persistent_memory(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = chain_world(depth=2, seed=seed, distractors=1)
    loop = ClosedLoop.create(world, seed=seed, goal=None, allowed=["A", "D0"], **_loop_kw(pde, family))
    pre = loop.state.u.copy()
    loop.world.intervene("A", 1)
    loop.evolve(12)
    loop.world.reset()
    delays = [1, 10, 100, 1000]
    rows = []
    for d in delays:
        I = np.zeros_like(loop.state.u)
        cur = integrate(loop.state, I, loop.family, n_steps=d, dt=loop.dt)
        sep = separability(pre, cur.u)
        rows.append({"delay": d, "separability": sep, "retained": sep > 0.02})
    passed = any(r["retained"] for r in rows[:2])
    return {
        "ok": True,
        "test": 1,
        "name": "persistent_memory",
        "passed": passed,
        "delays": rows,
        "physical_validation": False,
    }


def test2_associative(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = chain_world(depth=2, seed=seed, distractors=0)
    loop = ClosedLoop.create(world, seed=seed, allowed=["A"], goal=None, **_loop_kw(pde, family))
    # Pair A+B by clamping both (Pavlovian, not delayed SCM).
    for _ in range(8):
        loop.world.reset()
        loop.world.intervene("A", 1)
        loop.world.intervene("B", 1)
        loop.evolve(10)
        loop.world.tick()
    loop.world.reset()
    loop.world.intervene("B", 1)
    loop.evolve(8)
    resp_b = loop.state.u.copy()
    loop.world.reset()
    loop.world.intervene("A", 1)
    loop.evolve(8)
    resp_a = loop.state.u.copy()
    sim = 1.0 - separability(resp_a, resp_b)
    passed = sim > 0.55
    return {
        "ok": True,
        "test": 2,
        "name": "associative_learning",
        "passed": passed,
        "similarity_A_to_B": sim,
        "physical_validation": False,
    }


def test3_causal_vs_correlational(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = correlation_confound_world(seed=seed)
    loop = ClosedLoop.create(world, seed=seed, allowed=["A", "C", "D"], goal=None, **_loop_kw(pde, family))
    # Exploration: cycle allowed interventions.
    for name in ["C", "A", "D", "A", "C", "D"]:
        loop.world.reset()
        loop.world.intervene(name, 1)
        loop.evolve(8)
        for _ in range(4):
            loop.world.tick()
            loop.evolve(4)
    loop.freeze(True)
    genuine = _probe_goal(loop, "E", budget=10)
    spurious = _probe_goal(loop, "B", budget=10)
    picked_d = any(a.endswith(" D") for a in genuine["trace"])
    picked_a_for_b = any(a.endswith(" A") for a in spurious["trace"])
    passed = bool(genuine["success"] and picked_d and not (spurious["success"] and picked_a_for_b))
    return {
        "ok": True,
        "test": 3,
        "name": "causal_vs_correlational",
        "passed": passed,
        "genuine_D_to_E": genuine,
        "spurious_A_to_B": spurious,
        "note": "do not infer causal learning from prediction alone",
        "physical_validation": False,
    }


def test4_causal_retention(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = correlation_confound_world(seed=seed)
    loop = ClosedLoop.create(world, seed=seed, allowed=["D", "A"], goal=None, **_loop_kw(pde, family))
    loop.teach_pair("D", "E", trials=8, hold=5)
    loop.world.reset()
    I = np.zeros_like(loop.state.u)
    loop.state = integrate(loop.state, I, loop.family, n_steps=80, dt=loop.dt)
    loop.freeze(True)
    post = _probe_goal(loop, "E", budget=10)
    naive = ClosedLoop.create(world, seed=seed + 1, allowed=["D", "A"], goal="E", **_loop_kw(pde, family))
    naive_m = _probe_goal(naive, "E", budget=10)
    gain = intelligence_gain(post, naive_m)
    passed = bool(post["success"] and post["n_actions"] <= naive_m["n_actions"] + 1)
    return {
        "ok": True,
        "test": 4,
        "name": "causal_retention",
        "passed": passed,
        "post": post,
        "naive": naive_m,
        "metrics": gain,
        "physical_validation": False,
    }


def test5_composition(*, seed: int = 0, eps: float | None = None, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = chain_world(depth=2, seed=seed, distractors=1)
    loop = ClosedLoop.create(world, seed=seed, allowed=["A", "D0"], goal=None, **_loop_kw(pde, family))
    if eps is not None and hasattr(loop.family, "eps"):
        loop.family.eps = float(eps)
    loop.teach_pair("A", "B", trials=8, hold=5)
    loop.teach_pair("B", "C", trials=8, hold=5)
    loop.freeze(True)
    post = _probe_goal(loop, "C", budget=14)
    chain = _chain_witness(post["final"], post["trace"])
    naive = ClosedLoop.create(world, seed=seed + 3, allowed=["A", "D0"], goal="C", **_loop_kw(pde, family))
    naive_m = _probe_goal(naive, "C", budget=14)
    gain = intelligence_gain(post, naive_m)
    passed = bool(post["success"] and chain["used_root_A"])
    return {
        "ok": True,
        "test": 5,
        "name": "causal_composition",
        "passed": passed,
        "L_max": 2 if passed else 0,
        "chain": chain,
        "post": post,
        "naive": naive_m,
        "metrics": gain,
        "physical_validation": False,
    }


def _chain_witness(final: dict[str, Any], trace: list[str]) -> dict[str, Any]:
    used_a = any(a.endswith(" A") for a in trace)
    used_d = any(" D" in a for a in trace)
    return {
        "used_root_A": used_a,
        "used_distractor": used_d,
        "A": int(final.get("A") or 0),
        "B": int(final.get("B") or 0),
        "C": int(final.get("C") or 0),
        "path": "A→B→C" if used_a and int(final.get("C") or 0) else "none",
    }


def test6_novel_goal(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    world = switch_door_world(seed=seed)
    loop = ClosedLoop.create(world, seed=seed, allowed=["X1", "X2", "X3"], goal=None, **_loop_kw(pde, family))
    for cause, effect in (("X1", "X3"), ("X2", "X4")):
        loop.teach_pair(cause, effect, trials=6, hold=5)
    # Free exploration does not name X5.
    for name in ["X1", "X2", "X3"]:
        loop.world.reset()
        loop.world.intervene(name, 1)
        loop.evolve(6)
        for _ in range(3):
            loop.world.tick()
            loop.evolve(3)
    loop.freeze(True)
    post = _probe_goal(loop, "X5", budget=16)
    naive = ClosedLoop.create(world, seed=seed + 5, allowed=["X1", "X2", "X3"], goal="X5", **_loop_kw(pde, family))
    naive_m = _probe_goal(naive, "X5", budget=16)
    gain = intelligence_gain(post, naive_m)
    passed = bool(post["success"] and gain["delta_I"] > 0)
    return {
        "ok": True,
        "test": 6,
        "name": "novel_goal",
        "passed": passed,
        "post": post,
        "naive": naive_m,
        "metrics": gain,
        "physical_validation": False,
    }


def run_milestone(*, seed: int = 0, eps: float | None = None, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    """Teach A→B and B→C, goal C, then reset memory and compare."""

    world = chain_world(depth=2, seed=seed, distractors=1)
    loop = ClosedLoop.create(world, seed=seed, allowed=["A", "D0"], goal=None, **_loop_kw(pde, family))
    if eps is not None and hasattr(loop.family, "eps"):
        loop.family.eps = float(eps)
    loop.teach_pair("A", "B", trials=8, hold=5)
    loop.teach_pair("B", "C", trials=8, hold=5)
    loop.freeze(True)
    learned_digest = loop.state.digest()

    def probe(current: ClosedLoop) -> dict[str, Any]:
        return _probe_goal(current, "C", budget=14)

    ablations = run_ablations(loop, probe)
    post = ablations["ablations"]["intact"]
    reset_m = ablations["ablations"]["reset_m"]
    naive = ClosedLoop.create(world, seed=seed + 9, allowed=["A", "D0"], goal="C", **_loop_kw(pde, family))
    naive_m = probe(naive)
    gain = intelligence_gain(post, naive_m)
    vs_reset = intelligence_gain(post, reset_m)
    chain = _chain_witness(post["final"], post["trace"])
    passed = bool(
        post["success"]
        and chain["used_root_A"]
        and gain["delta_I"] > 0
        and vs_reset["delta_I"] > 0
    )
    rec = _record(
        loop,
        goal="C",
        outcome={
            "success": post["success"],
            "chain": chain,
            "passed": passed,
        },
        metrics={**gain, "vs_reset_m": vs_reset},
        notes=[
            "milestone: learn A→B, B→C; goal C; reset m",
            "fixed readout; no trained controller",
            *FIRST_SUCCESS_CRITERIA,
        ],
    )
    rec["ablations"] = ablations
    rec["naive"] = naive_m
    rec["post"] = post
    rec["passed"] = passed
    rec["learned_digest"] = learned_digest
    rec["test"] = "milestone"
    rec["ok"] = True
    return rec


_TESTS: dict[int, Callable[..., dict[str, Any]]] = {
    0: test0_stability,
    1: test1_persistent_memory,
    2: test2_associative,
    3: test3_causal_vs_correlational,
    4: test4_causal_retention,
    5: test5_composition,
    6: test6_novel_goal,
}


def run_test(level: int, *, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    fn = _TESTS.get(int(level))
    if fn is None:
        raise FieldEnvError(
            "unknown_dms_pde_test",
            f"tests are 0–6; got {level!r}",
            recovery=["use test=0..6", "or milestone=true"],
        )
    return fn(seed=int(seed), pde=pde, family=family)


def run_ladder(*, seed: int = 0, pde: dict[str, Any] | None = None, family: Any = None) -> dict[str, Any]:
    tests = [run_test(i, seed=seed, pde=pde, family=family) for i in range(7)]
    mile = run_milestone(seed=seed, pde=pde, family=family)
    return {
        "ok": True,
        "seed": int(seed),
        "tests": tests,
        "milestone": mile,
        "passed": [t.get("passed") for t in tests] + [mile.get("passed")],
        "first_success_criteria": FIRST_SUCCESS_CRITERIA,
        "missing": {
            "3d": "missing",
            "navier_stokes": "missing",
            "equation_structure_search": "incomplete",
            "official_intelligence": "not claimed",
        },
        "physical_validation": False,
    }
