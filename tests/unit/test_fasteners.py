"""Fasteners derived from holes: what to buy, how long, and how tight.

``build_guide`` used to emit ``fasteners: []`` for every design Franklin could
produce, truthfully — there were no fastener instances because there were no
real holes. The tests here are that a modelled hole now produces an orderable
screw with a length measured from the stack, and that the cases where it cannot
are reported rather than guessed.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.articulated_structure import (
    compile_articulated_structure,
)
from physical_agent.hardware.fasteners import (
    THREADS,
    derive_bolt_patterns,
    fastener_schedule,
    recommended_torque_nm,
    select_fastener,
    thread_for_clearance,
)

M4_CLEARANCE_NORMAL = 0.0045
M4_TAP_DRILL = 0.0033


def _plate(
    link_id: str,
    name: str,
    thickness_m: float,
    hole_kind: str,
    *,
    material: str = "6061-T6 aluminium",
) -> dict:
    radius = (M4_CLEARANCE_NORMAL if hole_kind == "clearance_hole" else M4_TAP_DRILL) / 2
    solids: list[dict] = [
        {
            "shape": "box", "size_m": [0.12, 0.08, thickness_m],
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        }
    ]
    for x, y in ((0.045, 0.03), (-0.045, 0.03), (0.045, -0.03), (-0.045, -0.03)):
        solids.append(
            {
                "shape": "cylinder", "radius_m": radius, "height_m": 0.05,
                "position_m": [x, y, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                "operation": "cut", "designation": "M4", "hole_kind": hole_kind,
            }
        )
    return {
        "id": link_id, "name": name, "material": material, "solids": solids,
        "geometry_status": "constructive_shell",
        "sites": [
            {
                "id": "top", "position_m": [0, 0, thickness_m / 2],
                "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
            },
            {
                "id": "bottom", "position_m": [0, 0, -thickness_m / 2],
                "x_axis": [1, 0, 0], "z_axis": [0, 0, -1],
            },
        ],
    }


def _bolted(lower_thickness_m: float = 0.012, **kwargs) -> object:
    spec = {
        "id": "plates", "name": "Bolted plates", "root_link": "lower",
        "free_standing": False,
        "root_transform": {
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        },
        "links": [
            _plate("lower", "Lower", lower_thickness_m, "tapped_hole", **kwargs),
            _plate("upper", "Upper", 0.008, "clearance_hole"),
        ],
        "joints": [
            {
                "id": "j1", "parent": "lower", "parent_site": "top",
                "child": "upper", "child_site": "bottom",
                "kind": "fixed", "limits": [0, 0], "pose": 0.0,
            }
        ],
    }
    assembly, _report = compile_articulated_structure(spec)
    return assembly


def test_a_modelled_hole_becomes_a_bolt_pattern() -> None:
    patterns = derive_bolt_patterns(_bolted())
    assert len(patterns) == 4
    pattern = patterns[0]
    assert set(pattern.instances) == {"lower", "upper"}
    assert pattern.thread == "M4"
    assert pattern.tapped_far_side is True


def test_the_screw_enters_from_the_clearance_side() -> None:
    """Head end first is a physical claim, not an artefact of sort order."""

    pattern = derive_bolt_patterns(_bolted())[0]
    assert pattern.instances[0] == "upper"
    assert pattern.instances[-1] == "lower"
    assert pattern.holes[0].kind == "clearance_hole"
    assert pattern.holes[-1].kind == "tapped_hole"


def test_grip_is_measured_from_the_parts_not_from_the_cutter() -> None:
    """The hole is modelled 50 mm long through 8 mm of plate.

    Trusting the cutter's own length specified a screw three times too long.
    """

    pattern = derive_bolt_patterns(_bolted())[0]
    assert pattern.grip_m == pytest.approx(0.008, abs=1e-4)
    assert pattern.far_side_thickness_m == pytest.approx(0.012, abs=1e-4)


def test_the_selected_screw_is_a_real_length() -> None:
    pattern = derive_bolt_patterns(_bolted())[0]
    selection = select_fastener(pattern)
    assert selection.specified
    # 8 mm grip + 6 mm engagement (1.5xD in aluminium) rounds up to 14.
    assert selection.length_m == pytest.approx(0.014)
    assert selection.engagement_m == pytest.approx(0.006)
    assert selection.nuts == 0  # tapped far side needs no nut
    assert selection.washers == 1


def test_a_tapped_hole_too_shallow_to_hold_thread_is_refused() -> None:
    """Known failure: 4 mm of aluminium cannot develop 1.5xD of M4."""

    pattern = derive_bolt_patterns(_bolted(lower_thickness_m=0.004))[0]
    selection = select_fastener(pattern)
    assert not selection.specified
    problem = " ".join(selection.problems)
    assert "6.0 mm of M4 thread" in problem
    assert "helical insert" in problem


def test_a_softer_material_needs_more_engagement() -> None:
    """Thread engagement is a property of what it is tapped into.

    M4 needs 1.5 diameters in aluminium and 2.5 in a printed polymer, so the
    same joint in PETG takes a longer screw — and in a plate too thin for the
    thread it takes none at all.
    """

    aluminium = select_fastener(derive_bolt_patterns(_bolted())[0])
    plastic = select_fastener(derive_bolt_patterns(_bolted(material="PETG"))[0])
    assert plastic.required_engagement_diameters == 2.5
    assert aluminium.required_engagement_diameters == 1.5
    assert plastic.engagement_m > aluminium.engagement_m
    assert plastic.length_m > aluminium.length_m
    assert plastic.specified, "12 mm of PETG is enough for 2.5xD of M4"

    thin = select_fastener(
        derive_bolt_patterns(_bolted(lower_thickness_m=0.008, material="PETG"))[0]
    )
    assert not thin.specified, "8 mm of PETG is not enough for 10 mm of thread"


def test_torque_is_computed_from_the_thread_and_the_grade() -> None:
    """Not a lookup of somebody's table: the calculation, with its inputs."""

    computed = recommended_torque_nm("M4", "12.9", condition="dry")
    spec = THREADS["M4"]
    expected = 0.20 * spec.nominal_diameter_m * 0.75 * spec.stress_area_m2 * 970e6
    # The result is rounded for reporting; the formula is what is under test.
    assert computed["torque_nm"] == pytest.approx(expected, rel=1e-3)
    assert computed["status"] == "computed"
    assert computed["uncertainty_fraction"] == 0.25
    assert "not measured on this joint" in computed["scope"]


def test_a_softer_grade_and_lubrication_both_lower_the_torque() -> None:
    strong = recommended_torque_nm("M6", "12.9", condition="dry")["torque_nm"]
    weak = recommended_torque_nm("M6", "8.8", condition="dry")["torque_nm"]
    lubricated = recommended_torque_nm("M6", "12.9", condition="lubricated")[
        "torque_nm"
    ]
    assert weak < strong
    assert lubricated < strong


def test_an_unknown_grade_is_missing_rather_than_defaulted() -> None:
    result = recommended_torque_nm("M6", "not-a-grade")
    assert result["torque_nm"] is None
    assert result["status"] == "missing"


def test_clearance_diameters_resolve_to_the_right_fit_class() -> None:
    close = thread_for_clearance(0.0043)
    normal = thread_for_clearance(0.0045)
    assert close is not None and close[0].designation == "M4" and close[1] == "close"
    assert normal is not None and normal[1] == "normal"
    assert thread_for_clearance(0.0071) is None


def test_the_schedule_rolls_identical_callouts_into_one_order_line() -> None:
    schedule = fastener_schedule(_bolted())
    assert schedule["pattern_count"] == 4
    assert schedule["specified_count"] == 4
    assert len(schedule["order_lines"]) == 1
    line = schedule["order_lines"][0]
    assert line["quantity"] == 4
    assert line["thread"] == "M4"
    assert line["torque_status"] == "computed"


def test_the_build_guide_stops_saying_there_are_no_fasteners() -> None:
    from physical_agent.hardware.sequence import build_guide_markdown

    guide = build_guide_markdown(_bolted())
    assert "## Hardware" in guide
    assert "M4x14" in guide
    # The screws go in at the step that completes the joint, once, not once
    # per part they pass through.
    assert guide.count("Fit 4× **M4x14 12.9 socket head cap screw**") == 1


def test_derived_hardware_reaches_the_shopping_list() -> None:
    from physical_agent.hardware.sourcing import shopping_list

    order = shopping_list(_bolted())["order"]
    texts = [item["type_this"] for item in order]
    assert any("M4x14mm socket head cap screw" in item for item in texts)
    assert any("plain washer" in item for item in texts)
    for line in order:
        # The shopping-list contract: what you read is what you paste.
        assert line["type_this"] == line["order_as"]


def test_set_fastener_torque_binds_to_a_derived_pattern() -> None:
    """There is no fastener instance to name, so the pattern is the joint."""

    from physical_agent.hardware.assembly_traveler import set_fastener_torque

    assembly = _bolted()
    spec = set_fastener_torque(assembly, "bolt_001", 4.2, source="measured")
    assert spec.torque_nm == 4.2
    assert assembly.parameter_records["fastener_torque"]["bolt_001"]["torque_nm"] == 4.2


def test_set_fastener_torque_still_rejects_a_name_that_is_neither() -> None:
    from physical_agent.hardware.assembly_traveler import set_fastener_torque

    with pytest.raises(KeyError, match="unknown instance or bolt pattern"):
        set_fastener_torque(_bolted(), "not_a_thing", 4.2)


def test_a_hole_of_no_standard_size_is_reported_not_rounded() -> None:
    spec = {
        "id": "odd", "name": "Odd", "root_link": "plate", "free_standing": False,
        "root_transform": {
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        },
        "links": [
            {
                "id": "plate", "name": "Plate", "material": "6061-T6 aluminium",
                "geometry_status": "constructive_shell",
                "solids": [
                    {
                        "shape": "box", "size_m": [0.05, 0.05, 0.01],
                        "position_m": [0, 0, 0],
                        "rotation_euler_xyz_rad": [0, 0, 0],
                    },
                    {
                        "shape": "cylinder", "radius_m": 0.0037, "height_m": 0.05,
                        "position_m": [0, 0, 0],
                        "rotation_euler_xyz_rad": [0, 0, 0],
                        "operation": "cut", "designation": "unknown",
                    },
                ],
                "sites": [],
            }
        ],
        "joints": [],
    }
    assembly, _ = compile_articulated_structure(spec)
    schedule = fastener_schedule(assembly)
    assert schedule["specified_count"] == 0
    problem = " ".join(schedule["unspecified"][0]["problems"])
    assert "matches no clearance or tapping-drill size" in problem


def test_bolt_pattern_ports_expand_into_fastener_schedule() -> None:
    """bolt_pattern with diameter/spacing/count yields ISO order lines."""

    from physical_agent.hardware.assembly import Assembly, Instance
    from physical_agent.hardware.catalogue import CatalogPart, Port
    from physical_agent.hardware.solids import Solid, Transform

    flange = CatalogPart(
        id="flange",
        name="pattern flange",
        category="structure",
        standard="test bolt pattern flange",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.06, 0.06, 0.008))],
        ports=[
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=Transform(position_m=(0.0, 0.0, 0.004)),
                designation="4 x M3 on 40 mm square",
                parameters={
                    "hole_diameter_m": 0.0034,
                    "spacing_m": 0.040,
                    "count": 4,
                },
            )
        ],
    )
    assembly = Assembly(
        id="pattern_only",
        name="pattern_only",
        instances=[
            Instance(
                instance_id="flange",
                part=flange,
                world_transform=Transform(),
            )
        ],
    )
    schedule = fastener_schedule(assembly)
    assert schedule["specified_count"] >= 1
    assert schedule["order_lines"]
    assert all(
        "M" in str(line.get("designation") or "") for line in schedule["order_lines"]
    )


def test_a_designation_on_an_additive_primitive_is_refused() -> None:
    """A hole is something you take out; a boss is not a hole."""

    from pydantic import ValidationError

    from physical_agent.hardware.articulated_structure import StructureSolidSpec

    with pytest.raises(ValidationError, match="not a hole"):
        StructureSolidSpec.model_validate(
            {
                "shape": "cylinder", "radius_m": 0.002, "height_m": 0.01,
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                "designation": "M4",
            }
        )
