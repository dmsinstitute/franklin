"""Design → document → build guide → simulation, end to end.

Covers the pieces that make the design layer usable software rather than a
modelling script: saving and diffing a design, sequencing a build, sweeping a
parameter, compiling to MJCF, and serving it all over HTTP.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build, panel
from physical_agent.hardware.document import (
    diff,
    list_documents,
    load_document,
    new_document,
    save_document,
)
from physical_agent.hardware.mjcf import compile_assembly, simulate_assembly
from physical_agent.hardware.samples import SAMPLES, build_sample, desk
from physical_agent.hardware.sequence import (
    build_guide_markdown,
    build_order,
    plan_build,
)
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.variants import sweep

pytestmark = pytest.mark.slow


# --- documents ------------------------------------------------------------ #


def test_a_design_round_trips_through_disk(tmp_path: Path) -> None:
    original = build_sample("chair")
    document = new_document(original, author="test")
    path = save_document(document, tmp_path)

    restored = load_document(path)
    assert restored.content_sha256 == document.content_sha256
    assert restored.assembly.manifest()["size_m"] == original.manifest()["size_m"]
    # Geometry survives exactly, not approximately.
    assert restored.assembly.mesh().content_sha256 == (
        original.mesh().content_sha256
    )


def test_documents_are_discoverable_in_a_workspace(tmp_path: Path) -> None:
    for name in ("desk", "chair"):
        save_document(new_document(build_sample(name)), tmp_path)
    assert {item.stem for item in list_documents(tmp_path)} == {
        "sample_desk", "sample_chair"
    }


def test_a_content_hash_ignores_metadata_but_not_geometry() -> None:
    first = new_document(desk(), author="a", notes="one")
    second = new_document(desk(), author="b", notes="two")
    wider = new_document(desk(width_m=1.4))

    assert first.content_sha256 == second.content_sha256
    assert wider.content_sha256 != first.content_sha256


def test_diff_names_what_changed() -> None:
    before = new_document(desk())
    after = new_document(desk(width_m=1.4))
    result = diff(before, after)

    assert result.identical is False
    assert result.changed_instances, "wider desk changes its members"
    assert "placement" in result.changed_instances[0]["fields"] or (
        "geometry" in result.changed_instances[0]["fields"]
    )
    assert "changed" in result.summary()


def test_diff_of_an_unchanged_design_is_empty() -> None:
    result = diff(new_document(desk()), new_document(desk()))
    assert result.identical is True
    assert result.summary() == "no change"


def test_diff_reports_added_and_removed_parts() -> None:
    base = Assembly(id="base", name="Base")
    base.add("beam", build("tslot_extrusion", length_m=0.2),
             world_transform=Transform())
    extended = base.model_copy(deep=True)
    extended.add("plate", panel(0.1, 0.1, 0.01, part_id="panel_small"),
                 world_transform=Transform(position_m=(0.0, 0.0, 0.2)))

    result = diff(new_document(base), new_document(extended))
    assert result.added_instances == ["plate"]
    assert result.removed_instances == []


# --- build sequencing ------------------------------------------------------ #


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_build_order_places_anchors_before_dependants(name: str) -> None:
    assembly = build_sample(name)
    waves = build_order(assembly)
    seen: set[str] = set()
    parents = {mate.child: mate.parent for mate in assembly.mates}
    for wave in waves:
        for instance in wave:
            parent = parents.get(instance)
            assert parent is None or parent in seen
        seen |= set(wave)
    assert seen == {item.instance_id for item in assembly.instances}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_fastener_is_reachable(name: str) -> None:
    plan = plan_build(build_sample(name))
    assert plan.passed, [item.detail for item in plan.blocked]


def test_a_buried_fastener_is_reported_with_its_blocker() -> None:
    """The check has to be able to fail, or it proves nothing."""

    assembly = Assembly(id="buried", name="Buried fastener")
    assembly.add("beam", build("tslot_extrusion", length_m=0.2),
                 world_transform=Transform())
    assembly.add("screw", build("socket_head_screw", size="M5", length_m=0.012))
    assembly.mate("screw", "thread", "beam", "end_b")
    assembly.add("cover", panel(0.08, 0.08, 0.006, part_id="panel_cover"),
                 world_transform=Transform(position_m=(0.0, 0.0, 0.135)))

    plan = plan_build(assembly)
    assert plan.passed is False
    blocked = plan.blocked[0]
    assert blocked.instance_id == "screw"
    assert "cover" in blocked.blocked_by


def test_build_guide_lists_steps_parts_and_the_caveat() -> None:
    assembly = build_sample("desk")
    guide = build_guide_markdown(assembly)

    assert "# Desk" in guide
    assert "## Sequence" in guide
    assert "### Step 1." in guide
    assert "## Fastener access" in guide
    assert "Type this" in guide
    assert "Shopping list" in guide
    assert "Nothing here has been built" in guide
    for item in assembly.rollup():
        assert item["name"] in guide


# --- parametric sweeps ----------------------------------------------------- #


def test_a_sweep_finds_where_a_desk_stops_working() -> None:
    report = sweep(
        desk, "width_m", [0.9, 1.2, 1.8, 2.4], design="desk"
    )
    band = report.feasible_range

    assert band is not None, "a 0.9 m desk should pass"
    assert band[1] < 2.4, "a 2.4 m desk on 2020 rails should sag past L/360"
    failures = {
        failure
        for item in report.results
        if not item.passed
        for failure in item.failures
    }
    assert "deflection" in failures


def test_sweep_results_are_monotonic_in_deflection() -> None:
    report = sweep(desk, "width_m", [0.9, 1.2, 1.5], design="desk")
    values = [item.worst_deflection_m for item in report.results]
    assert values == sorted(values)


def test_sweep_markdown_states_the_feasible_range() -> None:
    text = sweep(desk, "width_m", [0.9, 1.5], design="desk").to_markdown()
    assert "Feasible from" in text or "No evaluated value" in text
    assert "PASS" in text


def test_an_empty_sweep_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        sweep(desk, "width_m", [])


# --- MJCF compile and simulate --------------------------------------------- #


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_design_compiles_and_stands(name: str) -> None:
    assembly = build_sample(name)
    result = simulate_assembly(assembly, duration_s=1.5)
    assert result.compile_report.geom_count >= 4
    if not assembly.free_standing:
        # A module that bolts to a bench is not asked to stand on a floor.
        # Dropping it and demanding it stay upright tests nothing about it.
        return
    assert result.upright, f"{name} tipped over at rest"
    assert result.settled


def test_compilation_declares_its_approximations() -> None:
    _, report = compile_assembly(build_sample("chair"), samples=20_000)
    assert report.exact_geom_count > 0
    # Tubes and cones have no MuJoCo primitive and must be declared.
    assert set(report.approximated) <= {"tube", "cone", "wedge"}
    assert report.mass_kg > 0


def test_simulation_discriminates_a_push_that_tips_it() -> None:
    """A physics test that never fails is not a test."""

    standing = simulate_assembly(build_sample("chair"), duration_s=2.0)
    pushed = simulate_assembly(
        build_sample("chair"), duration_s=2.0, lateral_push_n=60.0
    )
    assert standing.upright is True
    assert pushed.upright is False
    assert pushed.tilt_deg > standing.tilt_deg + 10


def test_simulation_reports_scope_rather_than_implying_certification() -> None:
    payload = simulate_assembly(build_sample("desk"), duration_s=1.0).as_dict()
    assert payload["physical_validation"] is False
    assert "welded" in payload["scope_note"]
    assert payload["backend"] == "mujoco"


# --- the studio app --------------------------------------------------------- #
#
# The workspace app is now an interactive editor, covered end to end in
# test_design_editor.py: palette, add/place/mate/remove, live design rules,
# save, and the guide and simulate pages. The read-only routes these tests used
# to exercise no longer exist.
