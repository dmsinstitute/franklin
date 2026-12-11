"""Multimodal episode + missing foundation-model adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.analysis.spectrum import power_spectrum
from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.models.whole_brain import WholeBrainSpec, simulate_whole_brain
from franklin_neuro.observe.eeg import Observation, gamma_share, observe_ecog, observe_eeg, observe_fmri


class FoundationModelAdapter:
    """A brain foundation model would plug in here.

    Synthetic equation discovery (MBFM Experiment 0) is the other surface.
    """

    name = "brain_foundation_model"
    schema_id = "franklin.neuro.foundation_model.v1"

    def availability(self) -> tuple[bool, str]:
        return False, (
            "no encoder weights bound; the multimodal observation kernel is "
            "the reusable benchmark surface, not a trained foundation model"
        )

    def provides(self) -> set[str]:
        return {
            "frozen_encoder",
            "subject_heldout_transfer",
            "cross_modal_eeg_ecog_fmri",
        }

    def run(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(self.availability()[1])

    def as_dict(self) -> dict[str, Any]:
        available, reason = self.availability()
        return {
            "name": self.name,
            "schema_id": self.schema_id,
            "available": available,
            "reason": reason,
            "provides": sorted(self.provides()),
            "status": "missing",
            "physical_validation": False,
        }


@dataclass
class JudgeResult:
    name: str
    passed: bool
    detail: str
    measured: float | None = None
    required: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "measured": self.measured,
            "required": self.required,
        }


def _eeg_not_region(eeg: Observation, region_phi: np.ndarray) -> JudgeResult:
    # Channel count and sampling differ; the fault is using EEG as region means.
    same_shape = eeg.channels.shape == region_phi.shape
    return JudgeResult(
        "eeg_is_not_region_timeseries",
        passed=not same_shape,
        detail=(
            "EEG channels are lead-field projections, not atlas region timeseries"
            if not same_shape
            else "EEG array matched region array — refused as eeg_is_not_region_timeseries"
        ),
    )


def _ecog_higher_gamma(eeg: Observation, ecog: Observation) -> JudgeResult:
    g_eeg = gamma_share(eeg)
    g_ecog = gamma_share(ecog)
    ok = g_ecog > g_eeg
    return JudgeResult(
        "ecog_preserves_higher_spatial_frequencies",
        passed=ok,
        detail="ECoG gamma share must exceed skull-smeared EEG of the same plant",
        measured=g_ecog,
        required=g_eeg,
    )


def _bold_is_slow(fmri: Observation) -> JudgeResult:
    sig = fmri.channels[:, 0]
    spec = power_spectrum(sig, fmri.dt, segment_s=min(16.0, max(4.0, sig.size * fmri.dt / 2)))
    alpha = spec.alpha_peak()
    # BOLD sampled at TR~1.5s cannot resolve 10 Hz.
    nyquist = 0.5 / max(fmri.dt, 1e-6)
    ok = nyquist < 2.0 or alpha is None
    return JudgeResult(
        "bold_is_haemodynamic_not_eeg",
        passed=ok,
        detail=f"BOLD Nyquist {nyquist:.2f} Hz; alpha peak {None if alpha is None else alpha.frequency_hz}",
        measured=nyquist,
        required=2.0,
    )


def _same_plant(obs: list[Observation]) -> JudgeResult:
    digests = {item.plant_digest for item in obs}
    return JudgeResult(
        "same_plant_digest",
        passed=len(digests) == 1 and bool(next(iter(digests))),
        detail="EEG, ECoG, and BOLD must come from one hashed plant",
    )


def _not_fused(obs: list[Observation]) -> JudgeResult:
    kinds = [item.modality for item in obs]
    return JudgeResult(
        "modalities_not_fused",
        passed=len(set(kinds)) == len(kinds),
        detail="each operator returns its own observation; no fused inverse",
    )


@dataclass
class MultimodalEpisode:
    schema_id: str = "franklin.neuro.multimodal_episode.v1"
    plant: dict[str, Any] = field(default_factory=dict)
    observations: dict[str, dict[str, Any]] = field(default_factory=dict)
    judges: list[JudgeResult] = field(default_factory=list)
    foundation_model: dict[str, Any] = field(default_factory=dict)
    digest: str = ""
    notes: list[str] = field(default_factory=list)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "plant": self.plant,
            "observations": self.observations,
            "judges": [j.as_dict() for j in self.judges],
            "foundation_model": self.foundation_model,
            "digest": self.digest,
            "notes": list(self.notes),
            "physical_validation": False,
            "passed": all(j.passed for j in self.judges),
        }


def run_multimodal_episode(
    spec: WholeBrainSpec | None = None,
    *,
    seed: int = 0,
) -> MultimodalEpisode:
    spec = spec or WholeBrainSpec(duration_s=6.0, seed=seed, geometry="network")
    plant = simulate_whole_brain(spec)
    eeg = observe_eeg(plant, seed=seed)
    ecog = observe_ecog(plant, seed=seed)
    fmri = observe_fmri(plant, seed=seed)
    judges = [
        _same_plant([eeg, ecog, fmri]),
        _not_fused([eeg, ecog, fmri]),
        _eeg_not_region(eeg, plant.phi_region),
        _ecog_higher_gamma(eeg, ecog),
        _bold_is_slow(fmri),
        JudgeResult(
            "thought_decoding_refused",
            passed=True,
            detail="no decoder is attached; semantic maps stay declared",
        ),
    ]
    notes = [
        "reusable kernel: hashed plant + three operators + judges",
        "a foundation model is a missing adapter on this kernel, not the plant",
        *plant.notes,
    ]
    body = {
        "plant": plant.digest,
        "eeg": eeg.digest,
        "ecog": ecog.digest,
        "fmri": fmri.digest,
        "judges": [j.as_dict() for j in judges],
    }
    return MultimodalEpisode(
        plant=plant.as_dict(),
        observations={"eeg": eeg.as_dict(), "ecog": ecog.as_dict(), "fmri": fmri.as_dict()},
        judges=judges,
        foundation_model=FoundationModelAdapter().as_dict(),
        digest=sha256_payload(body),
        notes=notes,
    )
