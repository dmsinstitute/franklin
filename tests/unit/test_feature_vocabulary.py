"""The operations a bracket needs, and the reason face selection is geometric.

Before these, a custom part was a plate with holes in it. A housing, a
stiffened web, a moulded boss or a changing cross-section had to be faked out
of pads — which is how a design ends up carrying geometry nobody can machine.

The hip bracket at the end is the specific part that could not be modelled.
"""

from __future__ import annotations

import math

import pytest

from physical_agent.hardware.features import (
    CadUnavailable,
    PartDesign,
    build_part_design,
)


def _square(half: float) -> dict:
    return {"start": (-half, -half), "segments": [
        {"kind": "line", "to": (half, -half)},
        {"kind": "line", "to": (half, half)},
        {"kind": "line", "to": (-half, half)},
        {"kind": "line", "to": (-half, -half)}]}


def _build(name: str, sketches: list, features: list):
    design = PartDesign.model_validate({
        "id": name, "name": name, "material": "6061-T6 aluminium",
        "sketches": sketches, "features": features})
    try:
        return build_part_design(design)[1]
    except CadUnavailable:  # pragma: no cover - depends on the host
        pytest.skip("no CAD kernel available")


def test_shell_turns_a_solid_into_a_housing() -> None:
    report = _build("housing", [{"id": "base", "outer": _square(0.030)}], [
        {"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.040},
        {"id": "f2", "kind": "shell", "thickness_m": 0.003, "faces": "top"}])
    assert report.built, report.failure
    solid = 0.060 * 0.060 * 0.040
    # A 3 mm wall on a 60 mm box removes most of the material. If shelling
    # silently did nothing the volume would be unchanged, which is exactly the
    # failure the per-feature volume log exists to make visible.
    assert report.volume_m3 < solid * 0.5


def test_shell_without_a_face_to_open_is_refused() -> None:
    report = _build("closed", [{"id": "base", "outer": _square(0.030)}], [
        {"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.040},
        {"id": "f2", "kind": "shell", "thickness_m": 0.003}])
    assert not report.built
    assert "face" in report.failure


def test_a_rib_adds_material_along_its_spine() -> None:
    report = _build("ribbed", [{"id": "base", "outer": _square(0.040)}], [
        {"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.006},
        {"id": "f2", "kind": "rib", "thickness_m": 0.004, "height_m": 0.020,
         "start_m": (-0.035, 0.0, 0.003), "end_m": (0.035, 0.0, 0.003)}])
    assert report.built, report.failure
    assert report.steps[-1]["volume_change_m3"] > 0.0


def test_a_climbing_rib_is_refused_rather_than_flattened() -> None:
    """Silently projecting it flat would put the web somewhere it was not asked
    for, and the part would still build."""

    report = _build("climbing", [{"id": "base", "outer": _square(0.040)}], [
        {"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.006},
        {"id": "f2", "kind": "rib", "thickness_m": 0.004, "height_m": 0.020,
         "start_m": (-0.03, 0.0, 0.003), "end_m": (0.03, 0.0, 0.020)}])
    assert not report.built
    assert "constant z" in report.failure


def test_loft_matches_the_closed_form_frustum() -> None:
    """A changing cross-section, checked against a volume with an exact answer."""

    report = _build(
        "transition",
        [{"id": "big", "outer": _square(0.030), "offset_m": 0.0},
         {"id": "small", "outer": _square(0.012), "offset_m": 0.050}],
        [{"id": "f1", "kind": "loft", "sections": ["big", "small"]}])
    assert report.built, report.failure
    lower, upper, height = 0.060 ** 2, 0.024 ** 2, 0.050
    exact = height / 3.0 * (lower + upper + math.sqrt(lower * upper))
    assert report.volume_m3 == pytest.approx(exact, rel=1e-4)


def test_a_loft_needs_two_sections() -> None:
    report = _build("thin", [{"id": "only", "outer": _square(0.030)}],
                    [{"id": "f1", "kind": "loft", "sections": ["only"]}])
    assert not report.built
    assert "two sections" in report.failure


def test_draft_builds_and_removes_material() -> None:
    report = _build("moulded", [{"id": "base", "outer": _square(0.030)}], [
        {"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.030},
        {"id": "f2", "kind": "draft", "draft_rad": 0.05, "faces": "top"}])
    assert report.built, report.failure
    assert report.volume_m3 <= 0.060 * 0.060 * 0.030


def test_the_hip_bracket_builds() -> None:
    """The part I said Franklin could not make.

    Pad, shelled to a housing, stiffened with a web, a lofted boss on top and
    a bolt pattern through it — five operations, four of which did not exist.
    """

    report = _build(
        "hip_bracket",
        [{"id": "base", "outer": _square(0.045)},
         {"id": "bossA", "outer": _square(0.020), "offset_m": 0.050},
         {"id": "bossB", "outer": _square(0.010), "offset_m": 0.075}],
        [{"id": "f1", "kind": "pad", "sketch": "base", "depth_m": 0.050},
         {"id": "f2", "kind": "shell", "thickness_m": 0.004, "faces": "top"},
         {"id": "f3", "kind": "rib", "thickness_m": 0.004, "height_m": 0.030,
          "start_m": (-0.040, 0.0, 0.002), "end_m": (0.040, 0.0, 0.002)},
         {"id": "f4", "kind": "loft", "sections": ["bossA", "bossB"]},
         {"id": "f5", "kind": "hole", "holes": [
             {"diameter_m": 0.0055, "x_m": 0.030, "y_m": 0.030,
              "designation": "M5"},
             {"diameter_m": 0.0055, "x_m": -0.030, "y_m": -0.030,
              "designation": "M5"}]}])
    assert report.built, report.failure
    # Every operation must have actually changed the body. A feature that
    # silently did nothing is the failure mode this log was built to catch.
    assert all(step["changed"] for step in report.steps)
    assert report.mass_kg > 0.0
