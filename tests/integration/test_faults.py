"""One vocabulary for everything wrong with a design.

The tests that matter here are about the report *not* being trusted more than
it deserves. A verifier that crashed, a check that never ran, and a design that
is genuinely sound must not produce the same verdict — and a scored loop built
on this would otherwise learn to break the verifier rather than fix the robot.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.faults import (
    FAULT_CODES,
    Fault,
    FaultReport,
    diff_faults,
    faults_from_mission,
    verify,
)
from physical_agent.hardware.requirements import Requirement, set_requirements
from physical_agent.hardware.samples import build_sample, robot_arm
from physical_agent.hardware.solids import Transform

pytestmark = pytest.mark.slow


def _clashing() -> Assembly:
    """Two extrusions in the same place, and an impossible mass budget."""

    assembly = Assembly(id="clash", name="clash", free_standing=False)
    assembly.add(
        "base", build("tslot_extrusion", length_m=0.3),
        world_transform=Transform(position_m=(0.0, 0.0, 0.15)),
    )
    assembly.add(
        "clash", build("tslot_extrusion", length_m=0.3),
        world_transform=Transform(position_m=(0.004, 0.0, 0.15)),
    )
    set_requirements(
        assembly, [Requirement(id="impossible", kind="mass_max_kg", value=0.001)]
    )
    return assembly


# --- the vocabulary is closed ----------------------------------------------- #


def test_an_unregistered_code_is_refused() -> None:
    """Consumers rely on the code set, so a checker cannot invent one."""

    with pytest.raises(ValueError, match="unknown fault code"):
        Fault(code="vibes_are_off")


def test_every_registered_code_documents_itself() -> None:
    for code, spec in FAULT_CODES.items():
        assert code.islower() and " " not in code, f"{code} is not a stable slug"
        assert spec["means"], f"{code} has no explanation"
        assert "unit" in spec


def test_every_code_a_checker_emits_is_registered() -> None:
    """The guard is only worth having if the adapters actually go through it."""

    report = verify(_clashing())
    assert report.faults
    for fault in report.faults:
        assert fault.code in FAULT_CODES


# --- a report that did not check everything must not read as clean ---------- #


def test_skipped_checks_are_recorded_and_the_report_says_it_is_incomplete() -> None:
    report = verify(build_sample("robot-arm"), include_motion=False)
    assert not report.complete
    names = {item.check for item in report.skipped}
    assert {"motion", "sizing"} <= names
    # Not requested is not the same as failed.
    assert not report.errored_checks


def test_a_verifier_that_crashed_does_not_pass() -> None:
    """The one failure mode a scored loop must not have.

    An instance that is neither anchored nor mated makes ``solve`` raise, so
    ``analyse`` cannot run. Collecting no interference faults from a check that
    never happened must not read as "no interference".

    With ``include_motion=True`` (verify default), motion also consumes
    ``solve()`` and errors the same way — both must show as errored checks.
    """

    assembly = Assembly(id="broken", name="broken", free_standing=False)
    assembly.add("base", build("hex_nut", size="M5"), world_transform=Transform())
    assembly.add("floating", build("hex_nut", size="M5"))

    report = verify(assembly)
    errored = [item.check for item in report.errored_checks]
    assert "analyse" in errored
    assert "motion" in errored
    assert not report.passed
    assert any(
        "neither anchored nor mated" in item.reason for item in report.errored_checks
    )


def test_a_sound_design_passes_with_nothing_errored() -> None:
    report = verify(build_sample("desk"))
    assert report.passed
    assert not report.errored_checks
    assert "integrity" in report.checks_run and "analyse" in report.checks_run
    assert "motion" in report.checks_run
    assert not any(s.check == "motion" for s in report.skipped)


# --- faults carry numbers, not adjectives ----------------------------------- #


def test_faults_carry_measured_against_required() -> None:
    report = verify(_clashing())
    codes = report.by_code()
    assert codes.get("interference_static") == 1
    assert codes.get("requirement_unmet") == 1

    clash = next(f for f in report.faults if f.code == "interference_static")
    assert clash.instances == ["base", "clash"]
    assert clash.measured > clash.required, "an overlap must exceed the tolerance"
    assert clash.unit == "m^3"

    mass = next(f for f in report.faults if f.code == "requirement_unmet")
    assert mass.measured > 0.001
    assert mass.residual == pytest.approx(mass.measured - 0.001, rel=1e-9)


@pytest.mark.parametrize(
    ("comparator", "measured", "required", "expected"),
    [
        ("<=", 5.0, 2.0, 3.0),   # over a ceiling by 3
        ("<=", 1.0, 2.0, 0.0),   # inside it: no residual
        (">=", 1.0, 4.0, 3.0),   # under a floor by 3
        ("==", 1.0, 4.0, 3.0),
        ("", 1.0, 4.0, None),    # no comparator, no shaped signal
    ],
)
def test_the_residual_is_the_shaped_signal(
    comparator: str, measured: float, required: float, expected: float | None
) -> None:
    """Pass/fail gives an optimiser nothing to descend; the residual does."""

    fault = Fault(
        code="travel_short", measured=measured, required=required,
        comparator=comparator,
    )
    assert fault.residual == expected


def test_a_fault_with_no_numbers_has_no_residual() -> None:
    assert Fault(code="mate_open").residual is None


# --- replay and diff --------------------------------------------------------- #


def test_the_fingerprint_is_stable_across_runs() -> None:
    """A replay that drifts must be visible, not merely suspected."""

    first = verify(_clashing())
    second = verify(_clashing())
    assert first.fingerprint == second.fingerprint
    assert first.by_code() == second.by_code()


def test_a_different_design_fingerprints_differently() -> None:
    assert verify(_clashing()).fingerprint != verify(
        build_sample("desk")
    ).fingerprint


def test_a_diff_says_whether_the_fix_worked() -> None:
    """The question after an edit is not "does it pass" but "did my fix work"."""

    from physical_agent.hardware.mission import Mission, Waypoint, run_mission

    mission = Mission(id="reach", waypoints=[
        Waypoint(id="out", subject="tool", target_m=(0.30, 0.0, 0.42),
                 tolerance_m=0.004),
    ])

    def report(arm: Assembly) -> FaultReport:
        outcome = run_mission(arm, mission, duration_s=1.2, samples=2000)
        return FaultReport(
            assembly_id=arm.id, passed=outcome.passed,
            faults=faults_from_mission(outcome), checks_run=["mission"],
        )

    before = report(robot_arm())
    # Stock residual is ~127 mm; upper=0.46 / forearm=0.18 still leaves ~9 mm
    # (workspace edge). Forearm 0.30 closes the waypoint inside tolerance.
    after = report(robot_arm(upper_arm_m=0.46, forearm_m=0.30))

    assert before.by_code() == {"unreachable": 1}
    unreachable = before.faults[0]
    assert unreachable.residual > 0.1, "the arm reaches about 208 mm"

    delta = diff_faults(before, after)
    assert delta["fixed"] == [{"code": "unreachable", "instances": []}]
    assert delta["introduced"] == []
    assert delta["passed_before"] is False and delta["passed_after"] is True
    assert delta["fingerprint_before"] != delta["fingerprint_after"]


def test_a_fix_that_breaks_something_else_is_not_hidden() -> None:
    """The case a pass bit hides completely."""

    before = FaultReport(
        assembly_id="x", passed=False,
        faults=[Fault(code="unreachable", instances=["tool"],
                      measured=0.2, required=0.0, comparator="<=")],
    )
    after = FaultReport(
        assembly_id="x", passed=False,
        faults=[Fault(code="interference_static", instances=["a", "b"],
                      measured=1e-5, required=2e-8, comparator="<=")],
    )
    delta = diff_faults(before, after)
    assert [item["code"] for item in delta["fixed"]] == ["unreachable"]
    assert [item["code"] for item in delta["introduced"]] == ["interference_static"]


def test_a_partial_improvement_is_reported_as_movement() -> None:
    """Same fault, smaller residual: progress a fixed/introduced split misses."""

    def at(distance: float) -> FaultReport:
        return FaultReport(
            assembly_id="x",
            faults=[Fault(code="unreachable", instances=["tool"],
                          measured=distance, required=0.0, comparator="<=")],
        )

    delta = diff_faults(at(0.20), at(0.05))
    assert delta["fixed"] == [] and delta["introduced"] == []
    assert delta["unchanged"] == ["unreachable"]
    moved = delta["moved"][0]
    assert moved["closed_by"] == pytest.approx(0.15)


def test_the_fingerprint_survives_a_fresh_process() -> None:
    """Same-process reruns can share caches; replay has to hold across runs.

    Mass properties come from a seeded Monte Carlo sampler, so this is the
    check that the seeding is real rather than an accident of ordering. If it
    ever fails, anything scoring designs on this report is chasing noise.
    """

    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        from physical_agent.hardware.assembly import Assembly
        from physical_agent.hardware.catalogue import build
        from physical_agent.hardware.solids import Transform
        from physical_agent.hardware.requirements import (
            Requirement, set_requirements,
        )
        from physical_agent.hardware.faults import verify

        a = Assembly(id="clash", name="clash", free_standing=False)
        a.add("base", build("tslot_extrusion", length_m=0.3),
              world_transform=Transform(position_m=(0, 0, 0.15)))
        a.add("clash", build("tslot_extrusion", length_m=0.3),
              world_transform=Transform(position_m=(0.004, 0, 0.15)))
        set_requirements(
            a, [Requirement(id="m", kind="mass_max_kg", value=0.001)]
        )
        print(verify(a).fingerprint)
        """
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            check=True,
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(digests) == 1, f"fingerprint drifted between processes: {digests}"
    assert digests == {verify(_clashing()).fingerprint}
