from __future__ import annotations

import math

import pytest

from physical_agent.hardware.analysis import (
    analyse,
    check_buckling,
    check_deflection,
    check_interference,
    check_stability,
)
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.massprops import (
    compute_mass_properties,
    part_mass_properties,
)
from physical_agent.hardware.samples import SAMPLES, build_sample, chair, desk
from physical_agent.hardware.solids import Solid, Transform

# --- mass properties ---------------------------------------------------- #


def test_box_mass_properties_match_the_analytic_solution() -> None:
    solid = Solid(shape="box", size_m=(0.1, 0.2, 0.3), material="PETG")
    result = compute_mass_properties([solid], samples=120_000)

    assert result.volume_m3 == pytest.approx(0.006, rel=0.02)
    assert result.centre_of_mass_m == pytest.approx((0.0, 0.0, 0.0), abs=2e-3)
    analytic_izz = result.mass_kg * (0.1**2 + 0.2**2) / 12
    assert result.inertia_kg_m2[2][2] == pytest.approx(analytic_izz, rel=0.05)
    assert result.relative_standard_error < 0.02


def test_overlapping_solids_are_counted_once() -> None:
    """Summing per-solid volumes double-counts; a union does not."""

    box = Solid(shape="box", size_m=(0.1, 0.1, 0.1), material="PETG")
    twin = box.model_copy(
        update={"transform": Transform(position_m=(0.05, 0.0, 0.0))}
    )
    union = compute_mass_properties([box, twin], samples=120_000)

    naive = box.mesh().volume_m3() + twin.mesh().volume_m3()
    assert union.volume_m3 == pytest.approx(0.0015, rel=0.03)
    assert union.volume_m3 < naive * 0.8


def test_centre_of_mass_shifts_toward_the_denser_material() -> None:
    light = Solid(shape="box", size_m=(0.05, 0.05, 0.05), material="PETG",
                  transform=Transform(position_m=(-0.05, 0.0, 0.0)))
    heavy = Solid(shape="box", size_m=(0.05, 0.05, 0.05),
                  material="carbon steel",
                  transform=Transform(position_m=(0.05, 0.0, 0.0)))
    result = compute_mass_properties([light, heavy], samples=80_000)
    assert result.centre_of_mass_m[0] > 0.03


def test_extrusion_section_matches_the_real_profile() -> None:
    """A 2020 profile is about 160 mm2; a solid bar would be 400."""

    part = build("tslot_extrusion", length_m=1.0)
    result = part_mass_properties(part, samples=150_000)
    section_mm2 = result.volume_m3 * 1e6
    assert 140 < section_mm2 < 190
    assert 0.35 < result.mass_kg < 0.60


def test_mass_properties_reject_too_few_samples() -> None:
    with pytest.raises(ValueError, match="samples below 1000"):
        compute_mass_properties(
            [Solid(shape="box", size_m=(0.1, 0.1, 0.1))], samples=10
        )


# --- interference --------------------------------------------------------- #


def test_overlapping_parts_are_detected() -> None:
    assembly = Assembly(id="clash", name="Clash")
    assembly.add(
        "a", build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(),
    )
    assembly.add(
        "b", build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(position_m=(0.005, 0.0, 0.0)),
    )
    report = check_interference(assembly)
    assert report.passed is False
    assert report.findings[0].penetration_volume_m3 > 1e-7


def test_clearly_separated_parts_do_not_report() -> None:
    assembly = Assembly(id="clear", name="Clear")
    assembly.add(
        "a", build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(),
    )
    assembly.add(
        "b", build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(position_m=(0.5, 0.0, 0.0)),
    )
    report = check_interference(assembly)
    assert report.passed is True
    assert report.findings == []


def test_mated_parts_get_a_larger_tolerance() -> None:
    """A screw shank inside a tapped hole is intended overlap."""

    assembly = Assembly(id="mated", name="Mated")
    assembly.add(
        "nut", build("hex_nut", size="M5"), world_transform=Transform()
    )
    assembly.add("screw", build("socket_head_screw", size="M5", length_m=0.010))
    assembly.mate("screw", "thread", "nut", "face")

    report = check_interference(assembly)
    assert all(item.mated for item in report.findings)
    assert report.passed is True


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_is_free_of_interference(name: str) -> None:
    report = check_interference(build_sample(name))
    assert report.passed, [
        (item.instance_a, item.instance_b, item.penetration_volume_m3)
        for item in report.findings
        if not item.passed
    ]


# --- stability ------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_stands_up(name: str) -> None:
    assembly = build_sample(name)
    report = check_stability(assembly)
    assert report.passed, report.detail
    assert report.applicable is assembly.free_standing
    if not report.applicable:
        # A module that bolts to a bench is not judged on standing, and its
        # margin is reported for information rather than as a verdict.
        assert "mounts to a host structure" in report.detail
        return
    assert report.margin_m > 0
    assert report.tipping_angle_deg > 0


def test_a_mounted_module_is_not_judged_as_furniture() -> None:
    """The rule must be skipped by declaration, not by luck."""

    from physical_agent.hardware.samples import linear_axis

    mounted = check_stability(linear_axis())
    assert mounted.applicable is False
    assert mounted.passed is True

    standing = linear_axis()
    standing.free_standing = True
    verdict = check_stability(standing)
    assert verdict.applicable is True
    assert verdict.passed is False, (
        "the same geometry must fail once it claims to stand on its own"
    )


def test_a_tall_narrow_design_has_a_smaller_margin() -> None:
    wide = check_stability(chair())
    narrow = check_stability(
        chair(width_m=0.20, depth_m=0.20, seat_height_m=0.90)
    )
    assert narrow.margin_m < wide.margin_m
    assert narrow.tipping_angle_deg < wide.tipping_angle_deg


def test_a_design_with_no_base_is_rejected() -> None:
    """A single post has no support polygon to stand on."""

    assembly = Assembly(id="post", name="Post")
    assembly.add(
        "post", build("tslot_extrusion", length_m=1.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.5)),
    )
    report = check_stability(assembly, minimum_margin_m=0.05)
    assert report.passed is False


# --- deflection ------------------------------------------------------------ #


def test_deflection_grows_with_span() -> None:
    """delta scales with L^3 for a fixed total load."""

    small = check_deflection(desk(width_m=0.9))
    large = check_deflection(desk(width_m=1.8))

    def worst(report) -> float:
        return max(item.deflection_m for item in report.findings)

    assert worst(large) > worst(small) * 2


def test_a_heavier_load_deflects_further() -> None:
    light = check_deflection(desk(), applied_load_kg=10)
    heavy = check_deflection(desk(), applied_load_kg=120)
    assert max(i.deflection_m for i in heavy.findings) > max(
        i.deflection_m for i in light.findings
    )
    assert heavy.passed is False, "120 kg on 2020 rails should exceed L/360"


def test_deflection_uses_the_member_material() -> None:
    report = check_deflection(desk())
    assert report.findings
    for item in report.findings:
        assert item.youngs_modulus_pa > 1e9
        assert item.second_moment_m4 > 0
        assert item.limit_m == pytest.approx(item.span_m / 360, rel=1e-6)


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_samples_pass_every_rule(name: str) -> None:
    report = analyse(build_sample(name))
    assert report["passed"], {
        key: value["passed"]
        for key, value in report.items()
        if isinstance(value, dict) and "passed" in value
    }


def test_analysis_never_claims_physical_validation() -> None:
    report = analyse(build_sample("chair"))
    assert report["physical_validation"] is False
    assert report["human_review_status"] == "required"
    assert "rather than a design calculation" in (
        report["deflection"]["scope_note"]
    )
    assert "Euler buckling" in report["buckling"]["scope_note"]
    assert not math.isnan(report["stability"]["margin_m"])


# --- buckling -------------------------------------------------------------- #


def _vertical_post(length_m: float, *, profile: str = "2020") -> Assembly:
    """A single upright extrusion — the buckling known-failure fixture."""

    assembly = Assembly(
        id="post", name=f"post {length_m:.2f} m", free_standing=True
    )
    assembly.add(
        "post",
        build("tslot_extrusion", length_m=length_m, profile=profile),
        world_transform=Transform(position_m=(0.0, 0.0, length_m / 2)),
    )
    return assembly


def test_a_stocky_post_passes_buckling_under_service_load() -> None:
    report = check_buckling(_vertical_post(0.30), applied_load_kg=30.0)
    assert report.findings
    assert report.passed
    assert report.findings[0].utilization < 1.0


def test_a_slender_post_fails_buckling_under_the_same_load() -> None:
    """Known failure: 2.5 m of 2020 under 30 kg exceeds Euler capacity / 3."""

    report = check_buckling(_vertical_post(2.50), applied_load_kg=30.0)
    assert report.findings
    assert report.passed is False
    assert report.findings[0].utilization > 1.0
    assert report.findings[0].applied_load_n > report.findings[0].capacity_n


def test_critical_load_falls_with_length_squared() -> None:
    short = check_buckling(_vertical_post(1.0), applied_load_kg=30.0)
    long = check_buckling(_vertical_post(2.0), applied_load_kg=30.0)
    assert short.findings and long.findings
    # P_cr ∝ 1/L² → doubling length quarters capacity.
    ratio = short.findings[0].critical_load_n / long.findings[0].critical_load_n
    assert ratio == pytest.approx(4.0, rel=0.08)


def test_heavier_load_raises_buckling_utilization() -> None:
    light = check_buckling(_vertical_post(2.0), applied_load_kg=10.0)
    heavy = check_buckling(_vertical_post(2.0), applied_load_kg=80.0)
    assert heavy.findings[0].utilization > light.findings[0].utilization
    assert heavy.passed is False


def test_horizontal_members_are_not_buckling_candidates() -> None:
    """Deflection owns horizontals; buckling must not double-count them."""

    report = check_buckling(desk())
    upright_ids = {item.instance_id for item in report.findings}
    assert all("rail" not in name and "top" not in name for name in upright_ids)
    # Desk legs are short 2020 — they are checked and must still pass.
    assert report.passed


def test_analyse_includes_buckling_in_the_verdict() -> None:
    slender = analyse(_vertical_post(2.50), applied_load_kg=30.0)
    assert slender["buckling"]["passed"] is False
    assert slender["passed"] is False
    stocky = analyse(_vertical_post(0.30), applied_load_kg=30.0)
    assert stocky["buckling"]["passed"] is True
