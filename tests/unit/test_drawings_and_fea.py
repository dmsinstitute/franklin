"""Documents a shop can quote from, and a solve that applies to a frame.

The two claims under test:

* a positional tolerance is *arithmetic* on the clearance the fastener has, not
  a number picked to look tight — and getting it wrong is the commonest reason
  a first article does not assemble;
* a frame finite element solve reproduces the closed-form answers exactly where
  a closed form exists, and keeps equilibrium where one does not. Without the
  first, nobody should believe the second.
"""

from __future__ import annotations

import math

import pytest

from physical_agent.hardware.articulated_structure import (
    compile_articulated_structure,
)
from physical_agent.hardware.catalogue import resolve_material
from physical_agent.hardware.drawing import assembly_drawings, part_drawing
from physical_agent.hardware.fea import (
    Member,
    NodalLoad,
    Node,
    Section,
    Support,
    solve_frame,
)
from physical_agent.hardware.gdt import (
    Datum,
    FeatureControlFrame,
    ToleranceScheme,
    bonus_tolerance,
    check_tolerances,
    positional_tolerance,
    scheme_for_bolt_pattern,
    set_schemes,
)

ALUMINIUM = "6061-T6 aluminium"
E_ALUMINIUM = resolve_material(ALUMINIUM).youngs_modulus_pa


def _bolted_plates() -> object:
    def plate(pid: str, name: str, thickness: float, kind: str) -> dict:
        radius = (0.0045 if kind == "clearance_hole" else 0.0033) / 2
        solids: list[dict] = [
            {
                "shape": "box", "size_m": [0.12, 0.08, thickness],
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            }
        ]
        for x, y in ((0.045, 0.03), (-0.045, 0.03), (0.045, -0.03), (-0.045, -0.03)):
            solids.append(
                {
                    "shape": "cylinder", "radius_m": radius, "height_m": 0.05,
                    "position_m": [x, y, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                    "operation": "cut", "designation": "M4", "hole_kind": kind,
                }
            )
        return {
            "id": pid, "name": name, "material": ALUMINIUM, "solids": solids,
            "geometry_status": "constructive_shell",
            "mass_kg": 0.25, "mass_status": "measured",
            "sites": [
                {
                    "id": "top", "position_m": [0, 0, thickness / 2],
                    "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                },
                {
                    "id": "bottom", "position_m": [0, 0, -thickness / 2],
                    "x_axis": [1, 0, 0], "z_axis": [0, 0, -1],
                },
            ],
        }

    assembly, _ = compile_articulated_structure(
        {
            "id": "s", "name": "Bolted bracket", "root_link": "lower",
            "free_standing": False,
            "root_transform": {
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            },
            "links": [
                plate("lower", "Lower plate", 0.012, "tapped_hole"),
                plate("upper", "Upper plate", 0.008, "clearance_hole"),
            ],
            "joints": [
                {
                    "id": "j", "parent": "lower", "parent_site": "top",
                    "child": "upper", "child_site": "bottom",
                    "kind": "revolute", "limits": [-1, 1], "pose": 0.0,
                }
            ],
        }
    )
    return assembly


# -- tolerances ------------------------------------------------------------- #


def test_positional_tolerance_is_the_clearance_arithmetic() -> None:
    floating = positional_tolerance(0.0045, 0.004)
    assert floating["total_tolerance_m"] == pytest.approx(0.0005)
    assert floating["tolerance_m"] == pytest.approx(0.00025)
    assert floating["case"] == "floating_fastener"

    fixed = positional_tolerance(0.0045, 0.004, fixed_fastener=True)
    assert fixed["tolerance_m"] == pytest.approx(0.00025)
    assert fixed["case"] == "fixed_fastener"


def test_a_fastener_that_does_not_fit_gets_no_tolerance() -> None:
    result = positional_tolerance(0.004, 0.005)
    assert result["assemblable"] is False
    assert result["tolerance_m"] == 0.0
    assert "does not pass" in result["detail"]


def test_bonus_tolerance_is_the_departure_from_maximum_material() -> None:
    """Free tolerance a shop is owed, and scraps parts without."""

    at_mmc = bonus_tolerance(0.0045, 0.0045)
    assert at_mmc["bonus_m"] == 0.0
    assert "no bonus" in at_mmc["detail"]

    larger = bonus_tolerance(0.00462, 0.0045)
    assert larger["bonus_m"] == pytest.approx(0.00012)


def test_a_form_control_cannot_reference_a_datum() -> None:
    """Flatness is a property of the surface, not of where it is."""

    frame = FeatureControlFrame(
        feature="face", characteristic="flatness", tolerance_m=0.0001,
        datums=["A"],
    )
    assert any("form control" in item for item in frame.validate_frame())


def test_a_location_control_needs_a_datum() -> None:
    frame = FeatureControlFrame(
        feature="holes", characteristic="position", tolerance_m=0.00025,
    )
    assert any("primary datum" in item for item in frame.validate_frame())


def test_a_material_modifier_on_a_form_control_is_refused() -> None:
    frame = FeatureControlFrame(
        feature="face", characteristic="flatness", tolerance_m=0.0001,
        material_condition="MMC",
    )
    assert any("cannot take a material-condition" in item for item in frame.validate_frame())


def test_an_unknown_characteristic_is_refused_not_drawn() -> None:
    frame = FeatureControlFrame(
        feature="face", characteristic="squareness", tolerance_m=0.0001,
    )
    assert any("unknown characteristic" in item for item in frame.validate_frame())


def test_a_frame_references_only_datums_the_part_defines() -> None:
    scheme = ToleranceScheme(
        part_id="p",
        datums=[Datum(label="A", feature="face")],
        frames=[
            FeatureControlFrame(
                feature="holes", characteristic="position",
                tolerance_m=0.00025, datums=["A", "B"],
            )
        ],
    )
    problems = scheme.validate_scheme()
    assert any("does not define" in item for item in problems)


def test_a_generated_scheme_renders_as_a_feature_control_frame() -> None:
    scheme = scheme_for_bolt_pattern("p", "4x M4", 0.0045, 0.004, fixed_fastener=True)
    assert scheme.validate_scheme() == []
    rendered = scheme.frames[0].render()
    assert rendered == "│⌖│⌀0.25Ⓜ│A│B│C│"


def test_check_tolerances_names_fabricated_parts_without_a_scheme() -> None:
    assembly = _bolted_plates()
    report = check_tolerances(assembly)
    assert set(report["fabricated_parts_without_a_scheme"]) == {"lower", "upper"}

    set_schemes(
        assembly,
        [scheme_for_bolt_pattern("s.upper", "4x M4", 0.0045, 0.004, fixed_fastener=True)],
    )
    report = check_tolerances(assembly)
    assert report["ok"] is True
    assert "lower" in report["fabricated_parts_without_a_scheme"]
    assert "upper" not in report["fabricated_parts_without_a_scheme"]


# -- drawings --------------------------------------------------------------- #


def test_a_drawing_has_three_views_a_hole_table_and_a_title_block() -> None:
    drawing = part_drawing(_bolted_plates(), "upper", sheet="A3")
    svg = drawing["svg"]
    for view in ("FRONT", "TOP", "RIGHT"):
        assert f'data-view="{view}"' in svg
    assert drawing["hole_count"] == 4
    assert drawing["hole_table"][0]["quantity"] == 4
    assert "HOLES" in svg
    assert "MATERIAL" in svg and "PROJECTION" in svg
    assert "third angle" in svg
    # The drawing must say what it is not.
    assert "Not a released manufacturing drawing" in svg


def test_a_drawing_carries_the_parts_tolerance_frames() -> None:
    assembly = _bolted_plates()
    set_schemes(
        assembly,
        [scheme_for_bolt_pattern("s.upper", "4x M4", 0.0045, 0.004, fixed_fastener=True)],
    )
    drawing = part_drawing(assembly, "upper")
    assert drawing["has_tolerance_scheme"]
    assert "TOLERANCES" in drawing["svg"]
    assert "⌖" in drawing["svg"]


def test_the_scale_is_a_ratio_somebody_uses() -> None:
    drawing = part_drawing(_bolted_plates(), "upper", sheet="A4")
    assert drawing["scale"] in (10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)


def test_holes_are_drawn_on_the_view_their_axis_runs_into() -> None:
    """On the other views they would be hidden lines this drawing does not do."""

    drawing = part_drawing(_bolted_plates(), "upper")
    # The holes run along Z, so they are circles on TOP and nowhere else.
    top = drawing["svg"].split('data-view="TOP"')[1].split("</g>")[0]
    front = drawing["svg"].split('data-view="FRONT"')[1].split("</g>")[0]
    assert top.count('class="hole"') == 4
    assert front.count('class="hole"') == 0


def test_bought_parts_get_no_drawing() -> None:
    """You order a bearing by designation; a drawing of one invites a mistake."""

    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.samples import build_sample

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    catalogue = assembly_drawings(session.assembly)
    reasons = " ".join(item["reason"] for item in catalogue["skipped"])
    assert catalogue["skipped"]
    assert "ordered by designation" in reasons


# -- finite elements -------------------------------------------------------- #


def _cantilever(roll_rad: float, load_n: float = 500.0, length_m: float = 1.0) -> dict:
    section = Section.rectangle("bar", 0.02, 0.04)
    return solve_frame(
        [
            Node(id="a", position_m=(0, 0, 0)),
            Node(id="b", position_m=(length_m, 0, 0)),
        ],
        [
            Member(
                id="m", node_a="a", node_b="b", section="bar",
                material=ALUMINIUM, roll_rad=roll_rad,
            )
        ],
        [section],
        [Support.encastre("a")],
        [NodalLoad(node="b", force_n=(0, 0, -load_n))],
    )


def test_the_solver_reproduces_the_cantilever_closed_form_exactly() -> None:
    """If it cannot match a formula, nothing it says about a frame is credible."""

    section = Section.rectangle("bar", 0.02, 0.04)
    load, length = 500.0, 1.0

    # Local y comes off global Z, so at zero roll a vertical load bends the
    # section the weak way and uses Iz.
    weak = _cantilever(0.0)
    assert abs(weak["displacements"]["b"][2]) == pytest.approx(
        load * length**3 / (3 * E_ALUMINIUM * section.inertia_z_m4), rel=1e-9
    )

    strong = _cantilever(math.pi / 2)
    assert abs(strong["displacements"]["b"][2]) == pytest.approx(
        load * length**3 / (3 * E_ALUMINIUM * section.inertia_y_m4), rel=1e-9
    )
    # The strong axis is four times stiffer for this 1:2 rectangle.
    assert abs(weak["displacements"]["b"][2]) == pytest.approx(
        4.0 * abs(strong["displacements"]["b"][2]), rel=1e-9
    )


def test_the_root_moment_is_the_load_times_the_span() -> None:
    result = _cantilever(0.0, load_n=500.0, length_m=1.0)
    assert abs(result["reactions"]["a"][4]) == pytest.approx(500.0, rel=1e-9)


def test_euler_critical_load_matches_the_closed_form() -> None:
    section = Section.rectangle("bar", 0.02, 0.04)
    result = solve_frame(
        [Node(id="a", position_m=(0, 0, 0)), Node(id="b", position_m=(0, 0, 1.0))],
        [Member(id="c", node_a="a", node_b="b", section="bar", material=ALUMINIUM)],
        [section],
        [Support.encastre("a")],
        [NodalLoad(node="b", force_n=(0, 0, -2000.0))],
    )
    member = result["members"][0]
    smallest = min(section.inertia_y_m4, section.inertia_z_m4)
    assert member["euler_critical_n"] == pytest.approx(
        math.pi**2 * E_ALUMINIUM * smallest / 1.0**2, rel=1e-6
    )
    assert member["axial_n"] == pytest.approx(-2000.0, rel=1e-6)


def test_a_statically_indeterminate_frame_keeps_equilibrium() -> None:
    """A portal frame: the load path a cantilever formula cannot represent."""

    tube = Section.round_tube("t", 0.025, 0.002)
    result = solve_frame(
        [
            Node(id="l", position_m=(0, 0, 0)),
            Node(id="lt", position_m=(0, 0, 0.6)),
            Node(id="rt", position_m=(0.8, 0, 0.6)),
            Node(id="r", position_m=(0.8, 0, 0)),
        ],
        [
            Member(id="left", node_a="l", node_b="lt", section="t", material=ALUMINIUM),
            Member(id="beam", node_a="lt", node_b="rt", section="t", material=ALUMINIUM),
            Member(id="right", node_a="rt", node_b="r", section="t", material=ALUMINIUM),
        ],
        [tube],
        [Support.encastre("l"), Support.encastre("r")],
        [NodalLoad(node="lt", force_n=(400.0, 0, 0))],
    )
    horizontal = result["reactions"]["l"][0] + result["reactions"]["r"][0]
    vertical = result["reactions"]["l"][2] + result["reactions"]["r"][2]
    assert horizontal == pytest.approx(-400.0, abs=1e-6)
    assert vertical == pytest.approx(0.0, abs=1e-6)
    # Both legs share the load; neither carries it alone.
    utilisations = {item["member"]: item["utilisation"] for item in result["members"]}
    assert utilisations["left"] > 0 and utilisations["right"] > 0


def test_a_round_tube_is_symmetric_and_a_rectangle_is_not() -> None:
    tube = Section.round_tube("t", 0.025, 0.002)
    assert tube.inertia_y_m4 == pytest.approx(tube.inertia_z_m4)
    # A closed circular tube is the one case where J really is polar.
    assert tube.torsion_constant_m4 == pytest.approx(2.0 * tube.inertia_y_m4)

    bar = Section.rectangle("r", 0.02, 0.04)
    assert bar.inertia_y_m4 != pytest.approx(bar.inertia_z_m4)
    # A solid rectangle's torsion constant is below its polar second moment,
    # and the gap widens as the section gets thinner: using the polar value on
    # an open section overstates torsional stiffness badly.
    polar = bar.inertia_y_m4 + bar.inertia_z_m4
    assert bar.torsion_constant_m4 < polar

    strip = Section.rectangle("s", 0.001, 0.050)
    strip_polar = strip.inertia_y_m4 + strip.inertia_z_m4
    assert strip.torsion_constant_m4 < 0.4 * strip_polar
    assert (
        strip.torsion_constant_m4 / strip_polar
        < bar.torsion_constant_m4 / polar
    )


def test_a_wall_thicker_than_the_tube_is_refused() -> None:
    with pytest.raises(ValueError, match="no bore"):
        Section.round_tube("t", 0.010, 0.006)


def test_an_unrestrained_frame_is_refused_rather_than_solved() -> None:
    with pytest.raises(ValueError, match="unrestrained"):
        solve_frame(
            [Node(id="a", position_m=(0, 0, 0)), Node(id="b", position_m=(1, 0, 0))],
            [Member(id="m", node_a="a", node_b="b", section="s", material=ALUMINIUM)],
            [Section.rectangle("s", 0.02, 0.02)],
            [],
            [NodalLoad(node="b", force_n=(0, 0, -100.0))],
        )


def test_a_material_with_no_modulus_is_refused_not_guessed() -> None:
    with pytest.raises(ValueError, match="no Young's modulus"):
        solve_frame(
            [Node(id="a", position_m=(0, 0, 0)), Node(id="b", position_m=(1, 0, 0))],
            [Member(id="m", node_a="a", node_b="b", section="s", material="unobtainium")],
            [Section.rectangle("s", 0.02, 0.02)],
            [Support.encastre("a")],
            [NodalLoad(node="b", force_n=(0, 0, -100.0))],
        )


def test_an_overstressed_member_is_reported_with_the_numbers() -> None:
    result = _cantilever(0.0, load_n=40000.0)
    assert result["ok"] is False
    member = result["members"][0]
    assert member["utilisation"] > 1.0
    assert any("MPa against an allowable" in item for item in member["problems"])


def test_the_report_says_what_it_does_not_model() -> None:
    result = _cantilever(0.0)
    excluded = " ".join(result["not_included"])
    assert "solid or shell elements" in excluded
    assert "plasticity" in excluded
    assert "semi-rigid joints" in excluded
    assert result["fidelity"] == "estimated"
    assert result["physical_validation"] is False
