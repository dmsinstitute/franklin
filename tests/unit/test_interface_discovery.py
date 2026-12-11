"""Transducer search: catalogue, EEG+US+AE models, leaderboard verdicts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "interface"))

from franklin_interface.catalogue import COLUMNS, ROWS, table_payload  # noqa: E402
from franklin_interface.cli import main as interface_main  # noqa: E402
from franklin_interface.models import acoustoelectric as ae_model  # noqa: E402
from franklin_interface.models import eeg as eeg_model  # noqa: E402
from franklin_interface.models import ultrasound as us_model  # noqa: E402
from franklin_interface.program import analyze, catalogue, search  # noqa: E402
from franklin_interface.search.leaderboard import verdict  # noqa: E402
from franklin_interface.search.optimizer import AE_GRID, expand  # noqa: E402


def test_catalogue_is_the_first_artifact():
    payload = table_payload()
    assert payload["physical_validation"] is False
    assert payload["columns"] == list(COLUMNS)
    ids = [row["id"] for row in payload["rows"]]
    assert ids[:7] == [
        "electric",
        "magnetic",
        "ultrasound",
        "acoustoelectric",
        "optical",
        "rf",
        "magnetoelectric",
    ]
    assert "optoelectronic" in ids
    assert "opm" in ids
    assert "electrooptic" in ids
    ae = next(r for r in ROWS if r.id == "acoustoelectric")
    assert "tiny modulation" in ae.main_bottleneck
    assert ae.has_physics_model is True
    assert next(r for r in ROWS if r.id == "magnetic").has_physics_model is False


def test_eeg_has_time_and_loses_space():
    est = eeg_model.estimate()
    assert est.v_scalp_v > 0.0
    assert est.v_scalp_v < est.v_homogeneous_v
    assert est.smear_fwhm_m >= 0.02
    assert est.bandwidth_hz >= 20.0
    assert est.as_dict()["physical_validation"] is False
    assert est.as_dict()["spatial_resolution"] == "limited by volume conduction"


def test_ultrasound_is_tighter_than_eeg_smear_and_cw_heats():
    pulsed = us_model.estimate(duty_cycle=0.01, p_water_pa=1e6, frequency_hz=5e5)
    cw = us_model.estimate(duty_cycle=1.0, p_water_pa=1e6, frequency_hz=5e5)
    eeg = eeg_model.estimate()
    assert pulsed.focal_width_m < eeg.smear_fwhm_m
    assert pulsed.p_brain_pa < pulsed.p_water_pa
    assert pulsed.safety_ok is True
    assert cw.safety_ok is False
    assert pulsed.as_dict()["physical_validation"] is False


def test_neural_passive_ae_is_not_a_keep():
    """The BCI hypothesis must not be promoted if the model says SNR is tiny."""

    report = analyze("acoustoelectric", mode="neural_passive")
    assert report["physical_validation"] is False
    assert report["verdict"] in {"discard", "refine"}
    assert report["verdict"] != "keep"
    snr = report["metrics"]["snr"]
    assert snr < 10.0
    # Broadband EEG-band readout of the AE component is hopeless.
    assert report["metrics"]["snr_broadband"] < 0.01
    # Even scaling the dipole formula up to a typical 20 µV scalp EEG
    # does not rescue neural-passive lock-in in this model.
    detail = report["metrics"]["detail"]
    typical = next(n for n in detail["notes"] if "typical EEG" in n)
    assert "→" in typical


def test_injected_current_is_not_a_neural_decoder():
    neural = analyze("acoustoelectric", mode="neural_passive")
    report = analyze("acoustoelectric", mode="injected_current")
    notes = " ".join(report["metrics"]["detail"]["notes"])
    assert "not a neural decoder" in notes
    assert report["physical_validation"] is False
    assert report["metrics"]["snr"] > neural["metrics"]["snr"]
    assert report["verdict"] != "keep"


def test_search_ranks_and_does_not_claim_validation():
    tiny = {
        "mode": ("neural_passive", "injected_current"),
        "frequency_hz": (5e5,),
        "aperture_m": (0.05,),
        "focal_depth_m": (0.03,),
        "p_water_pa": (1e6,),
        "duty_cycle": (0.01,),
    }
    payload = search(mechanism="acoustoelectric", grid=tiny)
    assert payload["physical_validation"] is False
    assert payload["n_grid"] == 2
    counts = payload["leaderboard"]["counts"]
    assert "keep" not in counts or counts.get("keep", 0) == 0
    neural = [
        row
        for row in payload["leaderboard"]["rows"]
        if row["metrics"]["mode"] == "neural_passive"
    ]
    assert neural
    assert neural[0]["verdict"] in {"discard", "refine"}


def test_catalogue_mechanism_without_model_is_missing():
    report = analyze("magnetic")
    assert report["verdict"] == "missing_model"
    assert report["metrics"]["snr"] is None


def test_verdict_discards_hopeless_snr():
    assert (
        verdict({"snr": 1e-6, "safety_ok": True, "snr_lockin_optimistic": 1e-4})
        == "discard"
    )
    assert verdict({"snr": None}) == "missing_model"
    assert verdict({"snr": 100.0, "safety_ok": False}) == "discard"
    assert verdict({"snr": 100.0, "safety_ok": True}) == "refine"


def test_cli_catalogue_prints_json(capsys):
    code = interface_main(["catalogue"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["rows"]) == 13


def test_default_ae_search_discards_neural_passive():
    payload = search(mechanism="acoustoelectric")
    assert payload["leaderboard"]["counts"].get("keep", 0) == 0
    neural = [
        row
        for row in payload["leaderboard"]["rows"]
        if row["metrics"]["mode"] == "neural_passive"
    ]
    assert neural
    assert {row["verdict"] for row in neural} == {"discard"}
    injected = [
        row
        for row in payload["leaderboard"]["rows"]
        if row["metrics"]["mode"] == "injected_current"
    ]
    assert injected
    assert {row["verdict"] for row in injected} == {"refine"}


def test_default_grid_is_small():
    assert len(expand(AE_GRID)) <= 200


def test_opm_is_scalp_transduction_and_refines():
    report = analyze("opm")
    assert report["physical_validation"] is False
    assert report["verdict"] == "refine"
    assert report["verdict"] != "keep"
    assert report["metrics"]["detail"]["light_enters_brain"] is False
    assert report["metrics"]["snr"] > 1.0
    assert "spin" in " ".join(report["metrics"]["detail"]["notes"]).lower()


def test_pockels_lockin_beats_baseband_thermal():
    report = analyze("electrooptic")
    assert report["metrics"]["detail"]["light_enters_brain"] is False
    assert report["metrics"]["snr"] > report["metrics"]["snr_broadband"]
    assert report["metrics"]["snr_broadband"] < 0.01
    assert report["verdict"] in {"refine", "discard"}
    assert report["verdict"] != "keep"


def test_bulk_faraday_is_discard_and_not_an_opm():
    bulk = analyze("magnetooptic", finesse=1.0)
    assert bulk["verdict"] == "discard"
    notes = " ".join(bulk["metrics"]["detail"]["notes"]).lower()
    assert "not an opm" in notes


def test_photoacoustic_is_through_skull_and_discarded_as_bci():
    report = analyze("photoacoustic")
    assert report["metrics"]["detail"]["light_enters_brain"] is True
    assert report["verdict"] == "discard"


def test_optoelectronic_search_does_not_keep():
    payload = search(mechanism="optoelectronic")
    assert payload["physical_validation"] is False
    assert payload["leaderboard"]["counts"].get("keep", 0) == 0
    opm = [
        row
        for row in payload["leaderboard"]["rows"]
        if row["metrics"].get("effect") == "opm"
    ]
    assert opm
    assert opm[0]["verdict"] == "refine"
    faraday_bulk = [
        row
        for row in payload["leaderboard"]["rows"]
        if row["metrics"].get("effect") == "faraday"
        and float((row["candidate"]["params"]).get("finesse") or 1) <= 1.0
    ]
    assert faraday_bulk
    assert faraday_bulk[0]["verdict"] == "discard"


def test_optical_through_skull_stays_missing():
    report = analyze("optical")
    assert report["verdict"] == "missing_model"


def test_catalogue_function_matches_table():
    assert catalogue()["schema"] == "franklin.interface.catalogue.v2"
