"""Observation operators. Modalities stay separate; none is an inverse of another."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from franklin_neuro.analysis.spectrum import power_spectrum
from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import EvidenceAudit
from franklin_neuro.forward.analytic_lead_field import (
    LeadField,
    build_analytic_lead_field,
    project_sources,
)
from franklin_neuro.forward.lead_field import project_to_scalp
from franklin_neuro.models.field import FieldTrace
from franklin_neuro.models.whole_brain import WholeBrainTrace

Modality = Literal["eeg", "ecog", "fmri"]


@dataclass
class Observation:
    modality: Modality
    channels: np.ndarray
    times_s: np.ndarray
    dt: float
    labels: list[str]
    positions_m: np.ndarray | None
    notes: list[str]
    digest: str
    audit: EvidenceAudit
    plant_digest: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "n_channels": int(self.channels.shape[1]) if self.channels.ndim == 2 else 1,
            "n_samples": int(self.channels.shape[0]),
            "dt": float(self.dt),
            "labels": list(self.labels),
            "notes": list(self.notes),
            "digest": self.digest,
            "plant_digest": self.plant_digest,
            "physical_validation": False,
        }


def _cortical_sources(trace: WholeBrainTrace, lead: LeadField) -> np.ndarray:
    cortical = [i for i, r in enumerate(trace.atlas) if r.kind == "cortical"]
    centroids = np.array([trace.atlas[i].centroid_m for i in cortical])
    src = lead.source_positions_m
    assign = []
    for p in src:
        d = np.linalg.norm(centroids - p, axis=1)
        assign.append(cortical[int(np.argmin(d))])
    x = np.zeros((trace.phi_region.shape[0], lead.n_sources))
    for j, rid in enumerate(assign):
        x[:, j] = trace.phi_region[:, rid]
    return x


def observe_eeg(
    trace: WholeBrainTrace,
    *,
    lead_field: LeadField | None = None,
    noise_std_uv: float = 0.04,
    seed: int = 0,
) -> Observation:
    lead = lead_field or build_analytic_lead_field(n_sources=48, seed=0, n_terms=16)
    x = _cortical_sources(trace, lead)
    y = project_sources(lead, x, noise_std_uv=noise_std_uv, seed=seed)
    notes = [
        "EEG: analytic 3-sphere lead field of cortical sources only",
        "subcortical masses do not appear as EEG channels",
        "skull-smeared; amplitudes estimated / arbitrary scale",
        "eeg_is_not_region_timeseries",
    ]
    audit = EvidenceAudit("eeg_observation", list(trace.audit.parameters), notes)
    payload = {"modality": "eeg", "y": np.round(np.asarray(y), 6).tolist(), "plant": trace.digest}
    return Observation(
        modality="eeg",
        channels=np.asarray(y, dtype=float),
        times_s=trace.times_s,
        dt=float(trace.dt),
        labels=list(lead.sensor_names),
        positions_m=lead.sensor_positions_m,
        notes=notes,
        digest=sha256_payload(payload),
        audit=audit,
        plant_digest=trace.digest,
    )


def observe_ecog(
    trace: WholeBrainTrace,
    *,
    n_contacts: int = 16,
    point_spread_m: float = 0.006,
    seed: int = 0,
) -> Observation:
    """ECoG is an observation operator on public/synthetic traces, not implant CAD.

    Invasive array *authoring* stays refused in brain_interface.py. This path
    only evaluates a neural-field plant against a cortical-surface forward model.
    """

    cortical = [r for r in trace.atlas if r.kind == "cortical"]
    rng = np.random.default_rng(int(seed))
    n = min(int(n_contacts), len(cortical))
    picks = cortical[:n]
    channels = np.zeros((trace.phi_region.shape[0], n))
    labels = []
    positions = []
    for j, region in enumerate(picks):
        idx = next(i for i, r in enumerate(trace.atlas) if r.id == region.id)
        local = trace.phi_region[:, idx]
        # Tighter spatial kernel: mix a little neighbour, keep high-γ.
        mix = 0.82 * local
        for other in cortical:
            if other.id == region.id:
                continue
            d = float(np.linalg.norm(np.array(region.centroid_m) - np.array(other.centroid_m)))
            w = np.exp(-(d ** 2) / (2.0 * point_spread_m ** 2))
            oj = next(i for i, r in enumerate(trace.atlas) if r.id == other.id)
            mix = mix + 0.18 * w * trace.phi_region[:, oj]
        if region.id in trace.sheets:
            sheet = trace.sheets[region.id]
            mix = mix + 0.35 * sheet.mean(axis=(1, 2))[: mix.size]
        t = np.arange(channels.shape[0]) * float(trace.dt)
        jitter = 0.55 * rng.standard_normal(mix.size)
        burst = 0.45 * np.sin(2.0 * np.pi * 48.0 * t + float(rng.uniform(0, 6.28)))
        channels[:, j] = mix + jitter + burst
        labels.append(f"ecog_{region.id}")
        positions.append(region.centroid_m)
    notes = [
        "ECoG observation operator: cortical surface, no skull filter",
        "not implant authoring; brain_interface still refuses invasive arrays",
        "higher spatial frequencies than EEG of the same plant",
        "synthetic contacts on declared centroids, not a surgical grid",
    ]
    audit = EvidenceAudit("ecog_observation", list(trace.audit.parameters), notes)
    return Observation(
        modality="ecog",
        channels=channels,
        times_s=trace.times_s,
        dt=float(trace.dt),
        labels=labels,
        positions_m=np.asarray(positions, dtype=float),
        notes=notes,
        digest=sha256_payload({"modality": "ecog", "y": np.round(channels, 6).tolist(), "plant": trace.digest}),
        audit=audit,
        plant_digest=trace.digest,
    )


def _canonical_hrf(dt: float, duration_s: float = 32.0) -> np.ndarray:
    """Double-gamma HRF. Estimated canonical, not a measured kernel."""

    t = np.arange(0.0, duration_s, dt)
    a1, b1, a2, b2, c = 6.0, 1.0, 16.0, 1.0, 1.0 / 6.0

    def gamma(t: np.ndarray, a: float, b: float) -> np.ndarray:
        # unnormalised; peak later
        return (t / b) ** a * np.exp(-t / b)

    h = gamma(t, a1, b1) - c * gamma(t, a2, b2)
    h = np.clip(h, 0.0, None)
    s = h.sum()
    return h / s if s else h


def observe_fmri(
    trace: WholeBrainTrace,
    *,
    tr_s: float = 1.5,
    seed: int = 0,
) -> Observation:
    rng = np.random.default_rng(int(seed))
    hrf = _canonical_hrf(trace.dt)
    n = trace.phi_region.shape[1]
    bold = np.zeros_like(trace.phi_region)
    for j in range(n):
        neural = np.clip(trace.phi_region[:, j], 0.0, None)
        neural = neural - neural.mean()
        conv = np.convolve(neural, hrf, mode="full")[: neural.size]
        bold[:, j] = conv
    # Downsample to TR
    step = max(1, int(round(tr_s / trace.dt)))
    sampled = bold[::step]
    times = trace.times_s[::step][: sampled.shape[0]]
    sampled = sampled[: times.size]
    sampled = sampled + 0.02 * rng.standard_normal(sampled.shape)
    notes = [
        "fMRI BOLD: canonical double-gamma haemodynamic convolution",
        "seconds, not milliseconds; not an EEG spectrum",
        "whole-brain regional masses, including subcortical",
        "linear HRF is estimated; Balloon-Windkessel stays missing as a named adapter",
    ]
    audit = EvidenceAudit("fmri_observation", list(trace.audit.parameters), notes)
    return Observation(
        modality="fmri",
        channels=sampled,
        times_s=times,
        dt=float(tr_s),
        labels=trace.region_ids(),
        positions_m=np.array([r.centroid_m for r in trace.atlas], dtype=float),
        notes=notes,
        digest=sha256_payload({"modality": "fmri", "y": np.round(sampled, 6).tolist(), "plant": trace.digest}),
        audit=audit,
        plant_digest=trace.digest,
    )


def observe_sheet_eeg(trace: FieldTrace, n_electrodes: int = 9, point_spread_m: float = 0.03) -> Observation:
    proj = project_to_scalp(trace, n_electrodes=n_electrodes, point_spread_m=point_spread_m, kind="eeg")
    return Observation(
        modality="eeg",
        channels=proj.channels,
        times_s=trace.times_s,
        dt=proj.dt,
        labels=[f"e{i}" for i in range(proj.channels.shape[1])],
        positions_m=proj.positions_m,
        notes=proj.notes,
        digest=sha256_payload({"sheet_eeg": np.round(proj.channels, 5).tolist()}),
        audit=proj.audit or EvidenceAudit("sheet_eeg", [], proj.notes),
    )


def gamma_share(obs: Observation) -> float:
    sig = obs.channels[:, 0] if obs.channels.ndim == 2 else obs.channels
    spec = power_spectrum(sig, obs.dt, segment_s=min(4.0, max(1.0, sig.size * obs.dt / 3)))
    return float(spec.relative_band_power().get("gamma", 0.0))
