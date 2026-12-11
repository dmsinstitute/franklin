"""Corticothalamic loop-delay structural test, with a mandatory null."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from franklin_neuro.analysis.spectrum import power_spectrum
from franklin_neuro.models.corticothalamic import CorticothalamicModel, calibrate_drive, simulate


def _rel_error(targets: Iterable[float], found: Iterable[float]) -> float:
    t = np.asarray(list(targets), dtype=float)
    f = np.asarray(list(found), dtype=float)
    denom = np.clip(np.abs(t), 1e-6, None)
    return float(np.mean(np.abs(f - t) / denom))


@dataclass
class TrackingResult:
    name: str
    targets_hz: list[float]
    found_hz: list[float]
    mean_relative_error: float
    peaks_per_spectrum: float
    min_prominence_db: float = 3.0

    def slope(self) -> float:
        t = np.asarray(self.targets_hz, dtype=float)
        f = np.asarray(self.found_hz, dtype=float)
        if t.size < 2 or float(np.std(t)) < 1e-9:
            return float("nan")
        slope, _ = np.polyfit(t, f, 1)
        return float(slope)

    def as_dict(self) -> dict[str, Any]:
        sl = self.slope()
        return {
            "name": self.name,
            "targets_hz": [float(v) for v in self.targets_hz],
            "found_hz": [float(v) for v in self.found_hz],
            "mean_relative_error": float(self.mean_relative_error),
            "peaks_per_spectrum": float(self.peaks_per_spectrum),
            "slope": None if not np.isfinite(sl) else float(sl),
            "min_prominence_db": float(self.min_prominence_db),
        }


@dataclass
class StructuralTest:
    hypothesis: TrackingResult
    null: TrackingResult
    required_ratio: float = 1.6
    max_peaks_per_spectrum: float = 8.0

    def ratio(self) -> float:
        hyp = max(self.hypothesis.mean_relative_error, 1e-9)
        return float(self.null.mean_relative_error / hyp)

    def supported(self) -> tuple[bool, str]:
        if self.hypothesis.peaks_per_spectrum >= self.max_peaks_per_spectrum:
            return False, (
                "cannot discriminate: spectra are dense, so a peak lands near "
                "any target by construction"
            )
        ratio = self.ratio()
        if ratio < self.required_ratio:
            return False, (
                f"hypothesis/null error ratio {ratio:.2f} is below the "
                f"required {self.required_ratio:.2f}"
            )
        if self.hypothesis.mean_relative_error >= self.null.mean_relative_error:
            return False, "hypothesis is not closer than the fixed-frequency null"
        return True, "alpha tracks 1/t0 better than a matched fixed-frequency null"

    def as_dict(self) -> dict[str, Any]:
        ok, verdict = self.supported()
        return {
            "supported": ok,
            "verdict": verdict,
            "ratio": self.ratio(),
            "required_ratio": self.required_ratio,
            "hypothesis": self.hypothesis.as_dict(),
            "null": self.null.as_dict(),
            "physical_validation": False,
        }


def _nearest_peak_hz(spectrum, target_hz: float) -> tuple[float, int]:
    if not spectrum.peaks:
        return float("nan"), 0
    peak = min(spectrum.peaks, key=lambda p: abs(p.frequency_hz - target_hz))
    return float(peak.frequency_hz), len(spectrum.peaks)


def alpha_tracks_loop_delay(
    model: CorticothalamicModel,
    *,
    delays_s: tuple[float, ...] = (0.070, 0.085, 0.100, 0.120, 0.140, 0.160),
    duration_s: float = 20.0,
    segment_s: float = 4.0,
    seed: int = 1,
) -> StructuralTest:
    from dataclasses import replace as dc_replace

    calibrated, _ = calibrate_drive(model, target_phi_e=10.0)
    targets: list[float] = []
    found: list[float] = []
    n_peaks: list[int] = []
    for i, delay in enumerate(delays_s):
        run = dc_replace(calibrated, t0=float(delay))
        trace = simulate(run, duration_s=duration_s, seed=seed + i)
        spec = power_spectrum(trace.phi_e, trace.dt, segment_s=segment_s)
        target = 1.0 / float(delay)
        freq, count = _nearest_peak_hz(spec, target)
        if not np.isfinite(freq):
            freq = target * 0.5
        targets.append(target)
        found.append(freq)
        n_peaks.append(count)

    hyp = TrackingResult(
        "f = 1/t0",
        targets,
        found,
        _rel_error(targets, found),
        float(np.mean(n_peaks)) if n_peaks else 0.0,
        3.0,
    )
    # Matched null: the same spectra scored against a constant 10 Hz target.
    null_found = []
    for i, delay in enumerate(delays_s):
        run = dc_replace(calibrated, t0=float(delay))
        trace = simulate(run, duration_s=duration_s, seed=seed + i)
        spec = power_spectrum(trace.phi_e, trace.dt, segment_s=segment_s)
        freq, _ = _nearest_peak_hz(spec, 10.0)
        null_found.append(10.0 if not np.isfinite(freq) else freq)
    null_targets = [10.0] * len(delays_s)
    null = TrackingResult(
        "null",
        null_targets,
        null_found,
        _rel_error(null_targets, null_found),
        hyp.peaks_per_spectrum,
        3.0,
    )
    return StructuralTest(hyp, null)
