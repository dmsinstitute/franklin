"""Optoelectronic transduction: neural EM → optical property → photodetector.

Not laser → skull → neuron. Search:

    neural quantity × electro/magneto/acousto-optic effect
    × material × resonator geometry × optical readout
"""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS
from franklin_interface.metrics.bandwidth import electrical_bandwidth_hz
from franklin_interface.metrics.manufacturability import score as mfg_score
from franklin_interface.models import electrooptic as eo_model
from franklin_interface.models import magnetooptic as mo_model
from franklin_interface.models import meg as meg_model
from franklin_interface.models import opm as opm_model
from franklin_interface.models import photoacoustic as pa_model
from franklin_interface.models.eeg import SMEAR_FWHM_M

EFFECTS = (
    "opm",
    "pockels",
    "faraday",
    "photoacoustic",
    "acoustooptic",
)


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "optoelectronic")
    return row.as_dict()


def evaluate(**kwargs: Any) -> dict[str, Any]:
    effect = str(kwargs.get("effect", "opm")).strip().lower().replace("-", "_")
    if effect in {"electrooptic", "electro_optic", "resonator", "photonic_resonator"}:
        effect = "pockels"
    if effect in {"magnetooptic", "magneto_optic"}:
        effect = "faraday"
    if effect not in EFFECTS:
        raise ValueError(f"unknown effect {effect!r}; known: {list(EFFECTS)}")

    if effect == "opm":
        est = opm_model.estimate()
        return {
            "mechanism": "optoelectronic",
            "effect": "opm",
            "snr": est.snr,
            "resolution_m": meg_model.smear_m(),
            "depth_m": meg_model.DEFAULT_DISTANCE_M,
            "bandwidth_hz": est.bandwidth_hz,
            "safety_ok": True,
            "safety": {"class": "vapor_cell_laser_contained", "ok": True},
            "manufacturability": mfg_score("opm_vapor_cell"),
            "detail": est.as_dict(),
            "physical_validation": False,
        }

    if effect == "pockels":
        material_id = str(kwargs.get("material", "linbo3"))
        if material_id not in {"linbo3", "eo_polymer"}:
            raise ValueError("pockels needs material linbo3 or eo_polymer")
        finesse = float(kwargs.get("finesse", 1.0))
        est = eo_model.estimate(
            material_id=str(kwargs.get("material", "linbo3")),
            length_m=float(kwargs.get("length_m", eo_model.DEFAULT_LENGTH_M)),
            finesse=max(finesse, 1.0),
            optical_power_w=float(kwargs.get("optical_power_w", eo_model.DEFAULT_POWER_W)),
        )
        mfg = "polymer_film" if est.material_id == "eo_polymer" else "bulk_crystal"
        if finesse > 10.0:
            mfg = "foundry_photonics"
        return {
            "mechanism": "optoelectronic",
            "effect": "pockels",
            "mode": "rf_bias_lockin",
            "snr": est.snr,
            "snr_lockin_optimistic": est.snr_shot,
            "snr_broadband": est.snr_baseband_thermal,
            "resolution_m": SMEAR_FWHM_M,
            "depth_m": 0.0,
            "bandwidth_hz": electrical_bandwidth_hz(),
            "safety_ok": True,
            "safety": {"class": "contained_telecom_laser", "ok": True},
            "manufacturability": mfg_score(mfg),
            "detail": est.as_dict(),
            "physical_validation": False,
        }

    if effect == "faraday":
        material_id = str(kwargs.get("material", "tgg"))
        if material_id != "tgg":
            raise ValueError("faraday needs material tgg")
        finesse = float(kwargs.get("finesse", 1.0))
        est = mo_model.estimate(
            material_id=str(kwargs.get("material", "tgg")),
            length_m=float(kwargs.get("length_m", mo_model.DEFAULT_LENGTH_M)),
            finesse=max(finesse, 1.0),
            optical_power_w=float(kwargs.get("optical_power_w", mo_model.DEFAULT_POWER_W)),
        )
        return {
            "mechanism": "optoelectronic",
            "effect": "faraday",
            "snr": est.snr,
            "resolution_m": meg_model.smear_m(),
            "depth_m": meg_model.DEFAULT_DISTANCE_M,
            "bandwidth_hz": electrical_bandwidth_hz(),
            "safety_ok": True,
            "safety": {"class": "contained_laser", "ok": True},
            "manufacturability": mfg_score("bulk_crystal"),
            "detail": est.as_dict(),
            "physical_validation": False,
        }

    if effect == "photoacoustic":
        est = pa_model.estimate()
        return {
            "mechanism": "optoelectronic",
            "effect": "photoacoustic",
            "snr": est.snr,
            "resolution_m": None,
            "depth_m": None,
            "bandwidth_hz": None,
            "safety_ok": False,
            "safety": {"class": "transcranial_laser", "ok": False},
            "manufacturability": mfg_score("through_skull_laser"),
            "detail": est.as_dict(),
            "physical_validation": False,
        }

    return {
        "mechanism": "optoelectronic",
        "effect": "acoustooptic",
        "snr": None,
        "resolution_m": None,
        "depth_m": None,
        "bandwidth_hz": None,
        "safety_ok": True,
        "safety": {"class": "ultrasound_plus_optics", "ok": True},
        "missing": ["tagged_photon_model", "scalp_array_multiplex"],
        "notes": [
            "two architectures: US tags light in tissue (penetration), "
            "or US multiplexes a scalp optical array (no light in brain)",
            "the second is the one worth searching; no SNR in v0.2",
        ],
        "physical_validation": False,
    }
