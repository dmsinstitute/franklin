"""The ladder's selection logic, exercised with stub backends.

Stubs rather than the real levels: the property under test is *which* backend
gets chosen and why, and running a particle integration to find out would make
these tests slow and would couple them to physics that is still moving.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.core.question import Question  # noqa: E402
from franklin_nano.core.system import Geometry, Medium, NanoSystem  # noqa: E402
from franklin_nano.simulation.ladder import Ladder, Level  # noqa: E402


class Stub:
    def __init__(
        self,
        name,
        level,
        produces,
        requires=(),
        cost=1.0,
        sigma=0.05,
        available=True,
        reason="",
    ):
        self.name = name
        self.level = level
        self._produces = frozenset(produces)
        self._requires = frozenset(requires)
        self._cost = cost
        self._sigma = sigma
        self._available = available
        self._reason = reason
        self.ran = False

    def produces(self):
        return self._produces

    def requires(self):
        return self._requires

    def availability(self):
        return (True, "") if self._available else (False, self._reason)

    def cost_seconds(self, system, question):
        return self._cost

    def expected_sigma(self, system, question):
        return self._sigma

    def run(self, system, question, inputs):
        self.ran = True
        return {name: 1.0 for name in self._produces}


@pytest.fixture
def system():
    return NanoSystem(
        name="stub",
        geometry=Geometry(extent_m=(1e-6, 1e-6, 1e-6)),
        medium=Medium(name="water"),
    )


def test_cheapest_adequate_backend_wins(system):
    cheap = Stub("cheap", Level.SURROGATE, {"x"}, cost=0.1, sigma=0.08)
    dear = Stub("dear", Level.PARTICLE, {"x"}, cost=100.0, sigma=0.01)
    plan = Ladder([cheap, dear]).plan(system, Question("x", tolerance=0.10))
    assert [step.backend for step in plan.steps] == ["cheap"]


def test_a_backend_too_coarse_for_the_tolerance_is_not_chosen(system):
    coarse = Stub("coarse", Level.SURROGATE, {"x"}, cost=0.1, sigma=0.30)
    fine = Stub("fine", Level.PARTICLE, {"x"}, cost=100.0, sigma=0.01)
    plan = Ladder([coarse, fine]).plan(system, Question("x", tolerance=0.02))
    assert [step.backend for step in plan.steps] == ["fine"]
    assert plan.within_tolerance


def test_overkill_is_charged_for(system):
    """Equal cost, wildly different precision: the one that matches wins.

    Without the penalty these tie and the winner is whichever was registered
    first, which is how a planner ends up routinely running the deep level for
    questions that never needed it.
    """

    matched = Stub("matched", Level.CONTINUUM, {"x"}, cost=1.0, sigma=0.09)
    excessive = Stub("excessive", Level.ELECTRONIC, {"x"}, cost=1.0, sigma=0.0001)
    ladder = Ladder([excessive, matched])
    plan = ladder.plan(system, Question("x", tolerance=0.10))
    assert [step.backend for step in plan.steps] == ["matched"]


def test_prerequisites_are_chained_in_order(system):
    producer = Stub("producer", Level.PARTICLE, {"traj"}, cost=5.0)
    consumer = Stub("consumer", Level.REDUCED, {"mc"}, requires={"traj"}, cost=0.1)
    plan = Ladder([producer, consumer]).plan(system, Question("mc"))
    assert [step.backend for step in plan.steps] == ["producer", "consumer"]
    assert plan.total_cost_seconds == pytest.approx(5.1)


def test_an_already_known_input_is_not_recomputed(system):
    producer = Stub("producer", Level.PARTICLE, {"traj"}, cost=5.0)
    consumer = Stub("consumer", Level.REDUCED, {"mc"}, requires={"traj"}, cost=0.1)
    ladder = Ladder([producer, consumer])
    plan = ladder.plan(system, Question("mc"), have=frozenset({"traj"}))
    assert [step.backend for step in plan.steps] == ["consumer"]
    assert plan.total_cost_seconds == pytest.approx(0.1)


def test_unavailable_backend_makes_the_plan_unsatisfiable_with_a_reason(system):
    missing = Stub(
        "dft", Level.ELECTRONIC, {"band_gap"}, available=False, reason="no engine"
    )
    plan = Ladder([missing]).plan(system, Question("band_gap"))
    assert not plan.satisfiable
    assert "unavailable" in plan.reason or "no backend" in plan.reason
    assert any("no engine" in row for row in plan.rejected)


def test_an_unsatisfiable_plan_refuses_to_execute(system):
    missing = Stub("dft", Level.ELECTRONIC, {"band_gap"}, available=False, reason="x")
    ladder = Ladder([missing])
    plan = ladder.plan(system, Question("band_gap"))
    with pytest.raises(RuntimeError, match="unsatisfiable"):
        ladder.execute(plan, system)


def test_a_dependency_cycle_terminates(system):
    """Two backends that each need the other must not recurse forever."""

    left = Stub("left", Level.REDUCED, {"a"}, requires={"b"})
    right = Stub("right", Level.SURROGATE, {"b"}, requires={"a"})
    plan = Ladder([left, right]).plan(system, Question("a"))
    assert not plan.satisfiable


def test_execute_threads_results_forward(system):
    producer = Stub("producer", Level.PARTICLE, {"traj"})
    consumer = Stub("consumer", Level.REDUCED, {"mc"}, requires={"traj"})
    ladder = Ladder([producer, consumer])
    plan = ladder.plan(system, Question("mc"))
    results = ladder.execute(plan, system)
    assert producer.ran and consumer.ran
    assert "traj" in results and "mc" in results
