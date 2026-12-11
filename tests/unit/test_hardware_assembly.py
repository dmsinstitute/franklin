from __future__ import annotations

import math

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.printed import (
    PrintProfile,
    build_printed,
    corner_gusset,
)
from physical_agent.hardware.samples import SAMPLES, build_sample
from physical_agent.hardware.solids import Transform

# --- mating -------------------------------------------------------------- #


def _two_extrusions() -> Assembly:
    assembly = Assembly(id="pair", name="Two extrusions")
    assembly.add(
        "base",
        build("tslot_extrusion", length_m=0.200),
        world_transform=Transform(),
    )
    assembly.add("cap", build("tslot_extrusion", length_m=0.100))
    return assembly


def test_a_mate_places_the_child_against_the_parent_port() -> None:
    assembly = _two_extrusions()
    assembly.mate("cap", "end_a", "base", "end_b")
    placements = assembly.solve()

    # base spans z in [-0.1, 0.1]; the cap sits on its +z end.
    assert placements["cap"].position_m[2] == pytest.approx(0.15, abs=1e-9)
    assert placements["base"].position_m == pytest.approx((0.0, 0.0, 0.0))


def test_offset_and_slide_move_along_the_mating_frame() -> None:
    assembly = _two_extrusions()
    assembly.mate("cap", "end_a", "base", "end_b", offset_m=0.01)
    assert assembly.solve()["cap"].position_m[2] == pytest.approx(0.16, abs=1e-9)

    slid = _two_extrusions()
    slid.mate("cap", "end_a", "base", "end_b", slide_m=(0.02, 0.0))
    assert slid.solve()["cap"].position_m[0] == pytest.approx(0.02, abs=1e-9)


def test_an_assembly_needs_exactly_one_anchor() -> None:
    assembly = Assembly(id="floating", name="Floating")
    assembly.add("a", build("tslot_extrusion", length_m=0.1))
    with pytest.raises(ValueError, match="no anchored instance"):
        assembly.solve()


def test_an_unmated_unanchored_instance_is_rejected() -> None:
    assembly = _two_extrusions()
    with pytest.raises(ValueError, match="neither anchored nor mated"):
        assembly.solve()


def test_a_mate_cycle_is_reported_not_looped_forever() -> None:
    assembly = Assembly(id="cycle", name="Cycle")
    assembly.add(
        "root", build("tslot_extrusion", length_m=0.1),
        world_transform=Transform(),
    )
    assembly.add("a", build("tslot_extrusion", length_m=0.1))
    assembly.add("b", build("tslot_extrusion", length_m=0.1))
    assembly.mate("a", "end_a", "b", "end_b")
    assembly.mate("b", "end_a", "a", "end_b")
    with pytest.raises(ValueError, match="unresolvable mate cycle"):
        assembly.solve()


def test_an_instance_cannot_have_two_parents() -> None:
    assembly = _two_extrusions()
    assembly.add(
        "other", build("tslot_extrusion", length_m=0.1),
        world_transform=Transform(position_m=(1.0, 0.0, 0.0)),
    )
    assembly.mate("cap", "end_a", "base", "end_b")
    assembly.mate("cap", "end_b", "other", "end_a")
    with pytest.raises(ValueError, match="role='closure'"):
        assembly.solve()


def test_a_closure_mate_is_not_a_second_tree_parent() -> None:
    assembly = _two_extrusions()
    assembly.add(
        "other", build("tslot_extrusion", length_m=0.1),
        world_transform=Transform(position_m=(1.0, 0.0, 0.0)),
    )
    assembly.mate("cap", "end_a", "base", "end_b")
    assembly.mate("cap", "end_b", "other", "end_a", role="closure")
    placements = assembly.solve()
    assert "cap" in placements
    assert len(assembly.closure_mates()) == 1


def test_duplicate_instance_ids_are_rejected() -> None:
    assembly = _two_extrusions()
    with pytest.raises(ValueError, match="duplicate instance id"):
        assembly.add("base", build("tslot_extrusion", length_m=0.1))


# --- interface checking ---------------------------------------------------- #


def test_mismatched_threads_are_caught() -> None:
    """An M5 screw does not go into an M3 tapped hole."""

    assembly = Assembly(id="threads", name="Threads")
    assembly.add(
        "nut", build("hex_nut", size="M3"), world_transform=Transform()
    )
    assembly.add("screw", build("socket_head_screw", size="M5", length_m=0.010))
    assembly.mate("screw", "thread", "nut", "face")

    findings = assembly.check_interfaces()
    thread_checks = [
        item for item in findings if item.code == "thread_designations_match"
    ]
    assert thread_checks and not thread_checks[0].passed
    assert thread_checks[0].measured == {"parent": "M3", "child": "M5"}


def test_matching_threads_pass() -> None:
    assembly = Assembly(id="threads_ok", name="Threads")
    assembly.add(
        "nut", build("hex_nut", size="M5"), world_transform=Transform()
    )
    assembly.add("screw", build("socket_head_screw", size="M5", length_m=0.010))
    assembly.mate("screw", "thread", "nut", "face")
    assert all(item.passed for item in assembly.check_interfaces())


def test_incompatible_port_kinds_are_caught() -> None:
    """A shaft does not mate to a T-slot."""

    assembly = Assembly(id="kinds", name="Kinds")
    assembly.add(
        "beam", build("tslot_extrusion", length_m=0.1),
        world_transform=Transform(),
    )
    assembly.add("motor", build("stepper_motor"))
    assembly.mate("motor", "shaft", "beam", "slot_xp")

    kinds = [
        item for item in assembly.check_interfaces()
        if item.code == "port_kinds_compatible"
    ]
    assert kinds and not kinds[0].passed


def test_a_shaft_mates_to_a_bore() -> None:
    assembly = Assembly(id="drive", name="Drive")
    assembly.add(
        "motor", build("stepper_motor"), world_transform=Transform()
    )
    assembly.add("pulley", build("gt2_pulley", teeth=20, bore_m=0.005))
    assembly.mate("pulley", "bore", "motor", "shaft")
    assert all(item.passed for item in assembly.check_interfaces())

    # The pulley lands on the shaft, not at the motor's origin.
    assert assembly.solve()["pulley"].position_m[2] > 0.04


# --- printed parts ---------------------------------------------------------- #


def test_printed_generators_pass_their_own_process_rules() -> None:
    for name in ("corner_gusset", "cable_clip", "motor_mount_plate", "foot_pad"):
        printed = build_printed(name)
        assert printed.printable, [
            item.name for item in printed.checks if not item.passed
        ]
        assert printed.part.category == "printed"
        assert printed.estimated_print_mass_kg() > 0


def test_a_thin_wall_fails_the_printability_check() -> None:
    """Below two perimeters a wall is not a wall."""

    printed = corner_gusset(thickness_m=0.0005)
    assert printed.printable is False
    failed = {item.name for item in printed.checks if not item.passed}
    assert "wall_thickness" in failed
    assert "wall_is_nozzle_multiple" in failed


def test_a_part_too_large_for_the_machine_fails() -> None:
    printed = corner_gusset(leg_m=0.400)
    assert printed.printable is False
    assert "fits_build_volume" in {
        item.name for item in printed.checks if not item.passed
    }


def test_a_coarser_nozzle_changes_the_verdict() -> None:
    """Printability is a property of the part *and* the machine."""

    thin = 0.0012
    fine = PrintProfile(nozzle_diameter_m=0.0004, minimum_wall_m=0.0008)
    coarse = PrintProfile(nozzle_diameter_m=0.0008, minimum_wall_m=0.0016)
    assert corner_gusset(thickness_m=thin, profile=fine).printable is True
    assert corner_gusset(thickness_m=thin, profile=coarse).printable is False


def test_print_report_marks_mass_as_estimated() -> None:
    report = build_printed("foot_pad").report()
    assert report["mass_status"].startswith("estimated")
    assert report["physical_validation"] is False


def test_unknown_printed_generator_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown printed part"):
        build_printed("warp_core")


# --- samples ----------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_resolves_and_passes_its_interfaces(name: str) -> None:
    assembly = build_sample(name)
    manifest = assembly.manifest()
    assert manifest["interface_checks"]["passed"], manifest["interface_checks"]
    assert manifest["instance_count"] >= 4
    assert assembly.mesh().triangle_count > 20
    assert manifest["total_cost"] is None
    assert manifest["total_cost_status"] == "missing"


def test_desk_matches_its_nominal_dimensions() -> None:
    assembly = build_sample("desk")
    width, depth, height = assembly.manifest()["size_m"]
    assert width == pytest.approx(1.200, abs=0.001)
    assert depth == pytest.approx(0.600, abs=0.001)
    assert height == pytest.approx(0.720, abs=0.001)


def test_desk_gussets_brace_the_rail_without_entering_it() -> None:
    """Gussets tuck under the rail: at the joint, not in it and not at the foot.

    Two ways this has been wrong. The slide sign put them at the ankles, and
    once raised they were embedded inside the rail, which the interference
    checker caught.
    """

    from physical_agent.hardware.printed import corner_gusset
    from physical_agent.hardware.samples import PROFILE_SIZE_M

    assembly = build_sample("desk")
    placements = assembly.solve()
    rail_z = placements["rail_front"].position_m[2]
    rail_underside = rail_z - PROFILE_SIZE_M / 2
    gusset_leg = corner_gusset().part.parameters["leg_m"]

    for corner in ("front_left", "front_right", "back_left", "back_right"):
        gusset_z = placements[f"gusset_{corner}"].position_m[2]
        assert gusset_z + gusset_leg == pytest.approx(rail_underside, abs=0.006), (
            "the gusset's top should meet the underside of the rail"
        )
        assert gusset_z > rail_z - 0.15, "not down at the foot"


def test_desk_feet_reach_the_floor() -> None:
    placements = build_sample("desk").solve()
    for corner in ("front_left", "back_right"):
        assert placements[f"foot_{corner}"].position_m[2] == pytest.approx(
            0.0, abs=1e-6
        )


def test_chair_seat_is_at_sitting_height() -> None:
    assembly = build_sample("chair")
    seat_z = assembly.solve()["seat"].position_m[2]
    assert 0.40 < seat_z < 0.47
    # The back rises above the seat.
    assert assembly.solve()["back"].position_m[2] > seat_z


def test_samples_share_the_catalogue_with_the_machine() -> None:
    """Furniture and the gantry are made of the same parts."""

    def part_ids(name: str) -> set[str]:
        return {item.part.id for item in build_sample(name).instances}

    assert part_ids("desk") & part_ids("gantry-frame"), (
        "a physical IDE should build furniture and machines from one catalogue"
    )


def test_rollup_groups_identical_parts() -> None:
    rollup = build_sample("desk").rollup()
    screws = [item for item in rollup if item["part_id"].startswith("screw_")]
    assert screws and screws[0]["quantity"] == 8
    assert all(item["sourcing"]["status"] == "unsourced" for item in rollup)


def test_unknown_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown sample"):
        build_sample("spaceship")


def test_rotated_mates_do_not_deform_geometry() -> None:
    """Volume is invariant under the mate solver's transforms."""

    assembly = build_sample("chair")
    total_parts = sum(
        item.part.mesh().volume_m3() for item in assembly.instances
    )
    assert assembly.mesh().volume_m3() == pytest.approx(total_parts, rel=1e-6)
    assert not math.isnan(assembly.mass_kg())
