from __future__ import annotations

import json
import math

import pytest

from physical_agent.hardware.catalogue import (
    BEARINGS,
    CATALOGUE,
    LINEAR_GUIDES,
    NEMA_FRAMES,
    SOCKET_HEAD_CAP_SCREW,
    build,
    catalogue_index,
)
from physical_agent.hardware.solids import Solid, Transform

# --- solid kernel ------------------------------------------------------ #


def test_box_volume_is_exact() -> None:
    mesh = Solid(shape="box", size_m=(0.02, 0.03, 0.04)).mesh()
    assert mesh.volume_m3() == pytest.approx(0.02 * 0.03 * 0.04, rel=1e-9)


def test_cylinder_volume_converges_to_analytic() -> None:
    mesh = Solid(
        shape="cylinder", radius_m=0.01, height_m=0.05, segments=256
    ).mesh()
    assert mesh.volume_m3() == pytest.approx(math.pi * 0.01**2 * 0.05, rel=1e-3)


def test_tube_volume_is_the_annulus() -> None:
    mesh = Solid(
        shape="tube", radius_m=0.02, inner_radius_m=0.01, height_m=0.01,
        segments=256,
    ).mesh()
    expected = math.pi * (0.02**2 - 0.01**2) * 0.01
    assert mesh.volume_m3() == pytest.approx(expected, rel=1e-3)


def test_tube_rejects_impossible_radii() -> None:
    with pytest.raises(ValueError, match="inner_radius_m"):
        Solid(
            shape="tube", radius_m=0.01, inner_radius_m=0.02, height_m=0.01
        ).mesh()


def test_transform_round_trips_through_a_matrix() -> None:
    original = Transform(
        position_m=(0.1, -0.2, 0.3), rotation_euler_xyz_rad=(0.3, -0.4, 0.5)
    )
    restored = Transform.from_matrix(original.matrix)
    assert restored.position_m == pytest.approx(original.position_m)
    assert restored.rotation_euler_xyz_rad == pytest.approx(
        original.rotation_euler_xyz_rad
    )


def test_transform_moves_geometry_without_deforming_it() -> None:
    solid = Solid(shape="box", size_m=(0.02, 0.02, 0.02))
    moved = solid.mesh().transformed(
        Transform(position_m=(1.0, 0.0, 0.0), rotation_euler_xyz_rad=(0.0, 0.4, 0.0))
    )
    assert moved.volume_m3() == pytest.approx(solid.mesh().volume_m3(), rel=1e-9)
    low, high = moved.bounds()
    assert low[0] > 0.9


def test_stl_export_declares_the_triangle_count() -> None:
    import struct

    mesh = Solid(shape="box", size_m=(0.01, 0.01, 0.01)).mesh()
    payload = mesh.to_stl_binary()
    assert struct.unpack("<I", payload[80:84])[0] == mesh.triangle_count
    assert len(payload) == 84 + 50 * mesh.triangle_count


# --- catalogue ---------------------------------------------------------- #


def test_every_catalogue_builder_produces_geometry() -> None:
    from physical_agent.hardware.catalogue import SAMPLE_ARGUMENTS

    for name, builder in CATALOGUE.items():
        part = builder(**SAMPLE_ARGUMENTS.get(name, {}))
        mesh = part.mesh()
        assert mesh.triangle_count > 0, f"{name} produced no geometry"
        assert mesh.volume_m3() > 0, f"{name} has no volume"
        assert part.standard, f"{name} must cite a standard"
        assert part.material


def test_every_catalogue_part_can_be_weighed() -> None:
    """A material with no density silently drops out of every mass rollup."""

    from physical_agent.hardware.catalogue import SAMPLE_ARGUMENTS

    for name, builder in CATALOGUE.items():
        part = builder(**SAMPLE_ARGUMENTS.get(name, {}))
        mass = part.estimated_mass_kg()
        assert mass is not None, f"{name} has no density for {part.material!r}"
        assert 0.0 < mass < 50.0, f"{name} weighs {mass} kg"


def test_the_library_spans_the_subsystems_of_a_machine() -> None:
    """Frame, guidance, transmission, actuation, control, fastening."""

    from physical_agent.hardware.catalogue import SAMPLE_ARGUMENTS

    assert len(CATALOGUE) >= 45
    categories = {
        builder(**SAMPLE_ARGUMENTS.get(name, {})).category
        for name, builder in CATALOGUE.items()
    }
    assert {
        "structure", "fastener", "bearing", "linear_motion",
        "transmission", "actuation", "hardware",
    } <= categories


def test_every_catalogue_builder_is_buyable_or_fabricable() -> None:
    """No placeable part without SKU, published designation, or fabricate path.

    Envelope-only COTS (hobby servo, strain wave, caster, …) stay withdrawn
    until a grounded manufacturer SKU exists — they are not 3D-printable and
    not an honest metal-print upload.
    """

    from physical_agent.hardware.catalogue import (
        FABRICATE_BUILDERS,
        STANDARD_BUILDERS,
        WITHDRAWN_UNTIL_SKU,
    )

    assert not (WITHDRAWN_UNTIL_SKU & set(CATALOGUE))
    for name in CATALOGUE:
        assert name in STANDARD_BUILDERS or name in FABRICATE_BUILDERS, name

    index = {item["builder"]: item for item in catalogue_index()}
    for name, entry in index.items():
        obtain = entry["obtainability"]
        assert obtain in {"sku", "standard", "fabricate"}, name
        if entry["parameters"].get("procurement") == "fabricate":
            assert obtain == "fabricate", name
        elif entry["catalogue_examples"]:
            assert obtain == "sku", name
        else:
            assert obtain == "standard", name
            assert entry["parameters"].get("procurement") == "standard"
            assert entry["parameters"].get("order_as")

    for name in sorted(WITHDRAWN_UNTIL_SKU):
        with pytest.raises(ValueError, match="withdrawn"):
            build(name)


def test_catalogue_index_asserts_no_commercial_data() -> None:
    index = catalogue_index()
    assert len(index) >= 12
    for entry in index:
        assert entry["sourcing"]["status"] == "unsourced"
        assert "envelope_m" in entry
        assert entry["envelope_m"]["size_m"][0] > 0
        assert entry["mass_kg_estimated"] is None or entry["mass_kg_estimated"] > 0
        assert isinstance(entry["ports"], list)
        assert isinstance(entry["catalogue_examples"], list)
        for example in entry["catalogue_examples"]:
            assert example["manufacturer"]
            assert example["part_number"]
            assert example["status"] == "real_component"
            assert example["record_path"].startswith("components/")
            assert (
                "/printer_axis/" in example["record_path"]
                or "/catalogue/" in example["record_path"]
            )
            assert "http" not in json.dumps(example)
    text = json.dumps(index)
    assert "http://" not in text
    assert "https://" not in text
    # Grounded inventory must enrich linear-axis and buyable machine builders.
    by_builder = {item["builder"]: item for item in index}
    assert by_builder["linear_rail"]["catalogue_examples"]
    assert by_builder["stepper_motor"]["catalogue_examples"]
    assert any(
        "HIWIN" in (ex.get("manufacturer") or "")
        for ex in by_builder["linear_rail"]["catalogue_examples"]
    )
    assert by_builder["corner_bracket"]["catalogue_examples"]
    assert by_builder["corner_bracket"]["catalogue_examples"][0]["part_number"] == (
        "HBLFSN5"
    )
    assert by_builder["tee_nut"]["catalogue_examples"][0]["part_number"] == "HNTT5-5"
    assert by_builder["flexible_coupling"]["catalogue_examples"][0][
        "part_number"
    ] == "MH2025-5-8"


def test_screw_geometry_matches_the_iso_head_dimensions() -> None:
    part = build("socket_head_screw", size="M5", length_m=0.016)
    spec = SOCKET_HEAD_CAP_SCREW["M5"]
    low, high = part.mesh().bounds()

    assert high[0] - low[0] == pytest.approx(spec["head_d"], rel=0.02)
    # Head above the flange plus the shank below it.
    assert high[2] - low[2] == pytest.approx(spec["head_h"] + 0.016, rel=0.02)


def test_hex_nut_is_a_six_sided_prism_of_the_right_width() -> None:
    part = build("hex_nut", size="M5")
    low, high = part.mesh().bounds()
    across_corners = HEX_ACROSS_CORNERS = 0.008 / math.cos(math.pi / 6)
    assert high[0] - low[0] == pytest.approx(HEX_ACROSS_CORNERS, rel=0.02)
    assert across_corners > 0.008, "across corners exceeds across flats"


def test_bearing_envelope_matches_its_designation() -> None:
    for designation, spec in BEARINGS.items():
        part = build("ball_bearing", designation=designation)
        low, high = part.mesh().bounds()
        assert high[0] - low[0] == pytest.approx(spec["outer"], rel=0.02)
        assert high[2] - low[2] == pytest.approx(spec["width"], rel=0.02)


def test_extrusion_has_real_slots_not_a_solid_bar() -> None:
    """A T-slot profile is mostly air; a solid bar would be much heavier."""

    part = build("tslot_extrusion", length_m=1.0)
    low, high = part.mesh().bounds()
    assert high[0] - low[0] == pytest.approx(0.020, rel=0.01)
    assert high[2] - low[2] == pytest.approx(1.0, rel=0.001)

    solid_bar_kg = 0.020 * 0.020 * 1.0 * 2700
    assert part.estimated_mass_kg() < solid_bar_kg * 0.75


def test_extrusion_profiles_and_guides_are_distinct() -> None:
    small = build("tslot_extrusion", length_m=0.2, profile="2020")
    large = build("tslot_extrusion", length_m=0.2, profile="3030")
    assert large.mesh().volume_m3() > small.mesh().volume_m3()

    for series, spec in LINEAR_GUIDES.items():
        carriage = build("linear_carriage", series=series)
        low, high = carriage.mesh().bounds()
        assert high[0] - low[0] == pytest.approx(spec["car_l"], rel=0.02)


def test_stepper_envelope_and_shaft_match_the_nema_frame() -> None:
    for frame, spec in NEMA_FRAMES.items():
        part = build("stepper_motor", frame=frame)
        low, high = part.mesh().bounds()
        assert high[0] - low[0] == pytest.approx(spec["frame"], rel=0.02)
        mount = part.port("mount")
        assert mount.parameters["square_spacing_m"] == spec["bolt"]
        shaft = part.port("shaft")
        assert shaft.parameters["diameter_m"] == spec["shaft_d"]


def test_unknown_variants_are_rejected_rather_than_guessed() -> None:
    with pytest.raises(ValueError, match="unknown bearing"):
        build("ball_bearing", designation="not-a-bearing")
    with pytest.raises(ValueError, match="unknown screw size"):
        build("socket_head_screw", size="M99")
    with pytest.raises(ValueError, match="unknown profile"):
        build("tslot_extrusion", length_m=0.1, profile="9999")
    with pytest.raises(ValueError, match="unknown catalogue part"):
        build("teleporter")


def test_extrusion_length_must_be_positive() -> None:
    with pytest.raises(ValueError, match="length must be positive"):
        build("tslot_extrusion", length_m=0.0)


def test_ports_are_addressable_and_report_missing_ones() -> None:
    part = build("tslot_extrusion", length_m=0.2)
    assert part.port("end_a").kind == "tapped_hole"
    with pytest.raises(KeyError, match="has no port"):
        part.port("nonexistent")
