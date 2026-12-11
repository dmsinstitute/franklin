"""Spectral analysis. Peaks are refused on a constant; 1/f is not a rhythm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

BAND_RANGES: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}
BANDS: tuple[str, ...] = tuple(BAND_RANGES)


@dataclass
class SpectralPeak:
    frequency_hz: float
    prominence_db: float
    band: str
    power: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "frequency_hz": float(self.frequency_hz),
            "prominence_db": float(self.prominence_db),
            "band": self.band,
            "power": float(self.power),
        }


def _band_for(frequency_hz: float) -> str:
    for name, (lo, hi) in BAND_RANGES.items():
        if lo <= frequency_hz < hi:
            return name
    return "out_of_band"


def _welch(signal: np.ndarray, dt: float, segment_s: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(signal, dtype=float).ravel()
    nseg = max(16, int(round(segment_s / dt)))
    nseg = min(nseg, x.size)
    if nseg < 16:
        freqs = np.fft.rfftfreq(x.size, dt)
        window = np.hanning(x.size)
        spec = np.abs(np.fft.rfft((x - x.mean()) * window)) ** 2
        return freqs, spec
    hop = max(1, nseg // 2)
    window = np.hanning(nseg)
    acc = None
    n = 0
    for start in range(0, x.size - nseg + 1, hop):
        chunk = (x[start : start + nseg] - x[start : start + nseg].mean()) * window
        spec = np.abs(np.fft.rfft(chunk)) ** 2
        acc = spec if acc is None else acc + spec
        n += 1
    freqs = np.fft.rfftfreq(nseg, dt)
    return freqs, acc / max(n, 1)


@dataclass
class PowerSpectrum:
    frequencies_hz: np.ndarray
    power: np.ndarray
    aperiodic: np.ndarray
    aperiodic_exponent: float
    peaks: list[SpectralPeak] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dt: float = 0.0
    segment_s: float = 0.0

    def dominant_peak(self) -> SpectralPeak | None:
        in_band = [p for p in self.peaks if p.band in BAND_RANGES]
        if not in_band:
            return None
        return max(in_band, key=lambda p: p.power)

    def alpha_peak(self) -> SpectralPeak | None:
        alphas = [p for p in self.peaks if p.band == "alpha"]
        if not alphas:
            return None
        return max(alphas, key=lambda p: p.prominence_db)

    def relative_band_power(self) -> dict[str, float]:
        freqs = self.frequencies_hz
        power = np.clip(self.power, 0.0, None)
        trap = np.trapezoid if hasattr(np, "trapezoid") else None
        if trap is None:
            trap = np.trapz  # numpy 1.x
        total = float(trap(power, freqs)) or 1.0
        out: dict[str, float] = {}
        for name, (lo, hi) in BAND_RANGES.items():
            mask = (freqs >= lo) & (freqs < hi)
            out[name] = float(trap(power[mask], freqs[mask]) / total) if mask.any() else 0.0
        return out

    def curve(self) -> dict[str, list[float]]:
        eps = 1e-18
        return {
            "frequencies_hz": [float(v) for v in self.frequencies_hz],
            "power_db": [float(10.0 * np.log10(max(v, eps))) for v in self.power],
            "aperiodic_db": [float(10.0 * np.log10(max(v, eps))) for v in self.aperiodic],
        }

    def as_dict(self) -> dict[str, Any]:
        alpha = self.alpha_peak()
        return {
            "aperiodic_exponent": float(self.aperiodic_exponent),
            "n_peaks": len(self.peaks),
            "peaks": [p.as_dict() for p in self.peaks],
            "alpha_peak": None if alpha is None else alpha.as_dict(),
            "relative_band_power": self.relative_band_power(),
            "notes": list(self.notes),
            "dt": float(self.dt),
            "segment_s": float(self.segment_s),
        }


def power_spectrum(
    signal: np.ndarray,
    dt: float,
    segment_s: float = 4.0,
    min_prominence_db: float = 3.0,
) -> PowerSpectrum:
    x = np.asarray(signal, dtype=float).ravel()
    notes: list[str] = []
    if x.size < 8 or not np.isfinite(x).all():
        notes.append("signal too short or non-finite; no spectrum")
        return PowerSpectrum(np.array([0.0]), np.array([0.0]), np.array([0.0]), 0.0, [], notes, dt, segment_s)
    if float(np.std(x)) < 1e-12:
        notes.append("constant signal; no spectrum rather than a spurious peak")
        return PowerSpectrum(np.array([0.0]), np.array([0.0]), np.array([0.0]), 0.0, [], notes, dt, segment_s)

    freqs, power = _welch(x, dt, segment_s)
    usable = freqs > 0.25
    freqs = freqs[usable]
    power = np.clip(power[usable], 1e-18, None)
    if freqs.size < 8:
        notes.append("Welch window left too few frequencies")
        return PowerSpectrum(freqs, power, power, 0.0, [], notes, dt, segment_s)

    logf = np.log(freqs)
    logp = np.log(power)
    slope, intercept = np.polyfit(logf, logp, 1)
    exponent = float(-slope)
    aperiodic = np.exp(intercept + slope * logf)

    residual_db = 10.0 * np.log10(power / np.clip(aperiodic, 1e-18, None))
    peaks: list[SpectralPeak] = []
    for i in range(2, residual_db.size - 2):
        if residual_db[i] <= residual_db[i - 1] or residual_db[i] <= residual_db[i + 1]:
            continue
        floor = max(residual_db[i - 2], residual_db[i + 2], 0.0)
        prominence = float(residual_db[i] - floor)
        if prominence < min_prominence_db:
            continue
        freq = float(freqs[i])
        peaks.append(
            SpectralPeak(
                frequency_hz=freq,
                prominence_db=prominence,
                band=_band_for(freq),
                power=float(power[i]),
            )
        )
    peaks.sort(key=lambda p: p.prominence_db, reverse=True)
    return PowerSpectrum(freqs, power, aperiodic, exponent, peaks, notes, dt, segment_s)
