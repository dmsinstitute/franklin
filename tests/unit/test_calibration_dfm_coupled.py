"""Model calibration, DFM screens, thermal-structural coupling, HDL binding."""

from __future__ import annotations

import hashlib
import math

import pytest

from physical_agent.hardware.calibration import (
    apply_calibration,
    calibrate,
    get_calibration,
)
from physical_agent.hardware.coupled import (
    EXPANSION_PER_K,
    expansion_per_k,
    fit_at_temperature,
)
from physical_agent.hardware.dfm import Feature, check_dfm
from physical_agent.hardware.ledger import (
    record_measurement,
    record_prediction,
    reliability,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hdl.design_bind import bind_joints, render_package

HASH = hashlib.sha256(b"bench log").hexdigest()

_RHO, _AREA = 1.225, 0.1464
_POWER = {"a": 600.0, "b": 900.0, "c": 1200.0, "d": 1400.0}


def _thrust(params: dict, subject: str) -> float:
    return (_POWER[subject] * params["eta"] * math.sqrt(2 * _RHO * _AREA)) ** (2 / 3)


def _loaded(true_eta: float = 0.42, assumed_eta: float = 0.72):
    assembly = build_sample("robot-arm")
    for subject in _POWER:
        record_prediction(
            assembly, subject=subject, quantity="thrust_n",
            expected=_thrust({"eta": assumed_eta}, subject), unit="N",
            basis="momentum_theory",
        )
    for subject in _POWER:
        record_measurement(
            assembly, subject=subject, quantity="thrust_n",
            value=_thrust({"eta": true_eta}, subject), unit="N",
            method="bench_test", content_sha256=HASH,
        )
    return assembly


# -- calibration -------------------------------------------------------- #


def test_calibration_recovers_the_constant_the_measurements_imply() -> None:
    report = calibrate(
        _loaded(), basis="momentum_theory", parameters={"eta": 0.72},
        predict=_thrust, bounds={"eta": (0.05, 1.0)},
    )
    assert report.ok
    assert report.parameters_after["eta"] == pytest.approx(0.42, rel=1e-3)
    assert report.improved
    assert report.rms_after < report.rms_before


def test_a_held_out_point_is_kept_back_so_the_fit_can_be_checked() -> None:
    """Training error on a fitted model is not evidence the model is right."""

    report = calibrate(
        _loaded(), basis="momentum_theory", parameters={"eta": 0.72},
        predict=_thrust, bounds={"eta": (0.05, 1.0)},
    )
    assert report.held_out_subject
    assert report.held_out_rms is not None


def test_an_underdetermined_fit_is_refused() -> None:
    """Two free parameters and two points is interpolation, not calibration."""

    assembly = build_sample("desk")
    record_prediction(
        assembly, subject="x", quantity="q", expected=1.0, unit="N", basis="m",
    )
    record_measurement(
        assembly, subject="x", quantity="q", value=2.0, unit="N", method="simulation",
    )
    report = calibrate(
        assembly, basis="m", parameters={"a": 1.0, "b": 2.0},
        predict=lambda params, subject: params["a"] + params["b"],
    )
    assert not report.ok
    assert "more point than parameter" in report.problems[0]


def test_a_fit_that_does_not_help_is_not_adopted() -> None:
    """A model that cannot be improved by fitting has the wrong form."""

    assembly = _loaded(true_eta=0.42)
    report = calibrate(
        assembly, basis="momentum_theory", parameters={"eta": 0.72},
        predict=_thrust, bounds={"eta": (0.05, 1.0)},
    )
    report.rms_after = report.rms_before + 1.0  # pretend the fit went nowhere
    with pytest.raises(ValueError, match="did not reduce error"):
        apply_calibration(assembly, report)


def test_adopting_a_calibration_versions_it() -> None:
    assembly = _loaded()
    report = calibrate(
        assembly, basis="momentum_theory", parameters={"eta": 0.72},
        predict=_thrust, bounds={"eta": (0.05, 1.0)},
    )
    entry = apply_calibration(assembly, report)
    assert entry["calibrated_basis"] == "momentum_theory@v1"
    assert get_calibration(assembly, "momentum_theory")["parameters"]["eta"] == (
        pytest.approx(0.42, rel=1e-3)
    )


def test_calibrating_a_basis_nobody_measured_is_refused() -> None:
    report = calibrate(
        build_sample("desk"), basis="nothing", parameters={"k": 1.0},
        predict=lambda params, subject: params["k"],
    )
    assert not report.ok
    assert "no measured subject" in report.problems[0]


# -- reliability -------------------------------------------------------- #


def test_one_reading_is_not_evidence_of_repeatability() -> None:
    assembly = build_sample("robot-arm")
    record_measurement(
        assembly, subject="j", quantity="m", value=1.0, unit="kg",
        method="inspection", content_sha256=HASH,
    )
    assert reliability(assembly)[0].verdict == "insufficient"


def test_repeats_give_a_spread_and_a_verdict() -> None:
    assembly = build_sample("robot-arm")
    for value in (1.95, 2.05, 1.90, 2.10):
        record_measurement(
            assembly, subject="j", quantity="t", value=value, unit="N.m",
            method="bench_test", content_sha256=HASH, replicate=True,
        )
    item = reliability(assembly)[0]
    assert item.runs == 4
    assert item.mean == pytest.approx(2.0)
    assert item.verdict == "repeatable"


def test_scatter_is_reported_as_scattered_not_as_a_pass() -> None:
    assembly = build_sample("robot-arm")
    for value in (1.0, 2.0, 3.0):
        record_measurement(
            assembly, subject="j", quantity="t", value=value, unit="N.m",
            method="bench_test", content_sha256=HASH, replicate=True,
        )
    assert reliability(assembly)[0].verdict == "scattered"


# -- DFM ---------------------------------------------------------------- #


def test_a_square_internal_corner_cannot_be_milled() -> None:
    report = check_dfm(
        [Feature(id="p", kind="pocket", depth_m=0.02, width_m=0.012, radius_m=0.0)],
        "machining",
    )
    codes = {item.code for item in report.failures}
    assert "internal_corner_radius" in codes


def test_a_bend_tighter_than_one_thickness_is_rejected() -> None:
    report = check_dfm(
        [Feature(id="b", kind="bend", thickness_m=0.002, radius_m=0.001, width_m=0.02)],
        "sheet_metal",
    )
    failure = next(item for item in report.failures if item.code == "bend_radius")
    assert failure.residual == pytest.approx(-0.001)
    assert failure.recovery


def test_a_face_with_no_draft_will_not_release_from_the_tool() -> None:
    report = check_dfm(
        [Feature(id="f", kind="face", draft_deg=0.0)], "injection_moulding"
    )
    assert not report.passed
    assert "draft" in {item.code for item in report.failures}


def test_a_thick_section_meeting_a_thin_one_is_flagged() -> None:
    report = check_dfm(
        [
            Feature(
                id="s", kind="section_change",
                thickness_m=0.006, adjacent_thickness_m=0.002,
            )
        ],
        "casting",
    )
    failure = next(item for item in report.failures if item.code == "section_ratio")
    assert failure.measured == pytest.approx(3.0)


def test_a_reasonable_part_passes_its_process() -> None:
    report = check_dfm(
        [Feature(id="p", kind="pocket", depth_m=0.010, width_m=0.012, radius_m=0.003)],
        "machining",
    )
    assert report.passed


def test_an_unknown_process_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown process"):
        check_dfm([], "sintering")  # type: ignore[arg-type]


# -- thermal coupling --------------------------------------------------- #


def test_aluminium_expands_about_twice_as_fast_as_steel() -> None:
    assert EXPANSION_PER_K["aluminium"] > 2.0 * EXPANSION_PER_K["titanium"]
    assert expansion_per_k("6061-T6 aluminium")[0] > expansion_per_k("1018 steel")[0]


def test_a_steel_hole_on_an_aluminium_shaft_seizes_when_hot() -> None:
    """The clearance is correct at 20 C and gone at operating temperature."""

    fit = fit_at_temperature(
        subject="bore", nominal_m=0.025, clearance_reference_m=20e-6,
        hole_material="1018 steel", shaft_material="6061-T6 aluminium",
        temperature_c=90.0,
    )
    assert fit.clearance_reference_m > 0
    assert fit.closes
    assert fit.verdict == "seizes"


def test_an_aluminium_hole_on_a_steel_shaft_loosens() -> None:
    fit = fit_at_temperature(
        subject="bore", nominal_m=0.025, clearance_reference_m=20e-6,
        hole_material="6061-T6 aluminium", shaft_material="1018 steel",
        temperature_c=90.0,
    )
    assert fit.verdict == "loosens"
    assert fit.clearance_hot_m > fit.clearance_reference_m


def test_like_on_like_barely_moves() -> None:
    fit = fit_at_temperature(
        subject="bore", nominal_m=0.025, clearance_reference_m=20e-6,
        hole_material="1018 steel", shaft_material="1018 steel",
        temperature_c=90.0,
    )
    assert fit.change_m == pytest.approx(0.0, abs=1e-12)
    assert fit.verdict == "holds"


# -- HDL design binding ------------------------------------------------- #


def test_a_design_binds_its_own_joint_limits_to_the_rtl() -> None:
    report = bind_joints(build_sample("robot-arm"))
    assert report.ok
    assert len(report.joints) == 3
    assert all(item.travel > 0 for item in report.joints)


def test_negative_limits_emit_valid_signed_literals() -> None:
    """``32'sd-148969`` is not SystemVerilog; the sign goes outside."""

    package = render_package(bind_joints(build_sample("robot-arm")))
    assert "-32'sd" in package
    assert "32'sd-" not in package


def test_the_vectors_ask_for_positions_outside_the_limits() -> None:
    """A clamp is only tested by commanding something it must refuse."""

    report = bind_joints(build_sample("robot-arm"))
    outside = [item for item in report.vectors if item["case"] == "above_limit"]
    assert outside
    for item in outside:
        assert item["target_um"] > item["limit_hi_um"]
        assert item["expect_clamped_um"] == item["limit_hi_um"]


def test_a_design_with_no_joints_is_refused_rather_than_bound_empty() -> None:
    report = bind_joints(build_sample("desk"))
    assert not report.ok
    assert "no movable joints" in report.problems[0]
