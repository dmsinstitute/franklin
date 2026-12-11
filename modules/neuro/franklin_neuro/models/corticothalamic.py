"""Robinson-style corticothalamic loop (point model).

Default gains saturate. Calibration fits the *firing rate*, not the spectrum,
so a later spectral comparison still counts as independent evidence about
spectra. The round-trip delay ``t0`` sets the loop frequency ~1/t0.

This is estimated. It is not an individual brain and not physical validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from franklin_neuro.core.provenance import (
    Evidence,
    EvidenceAudit,
    Parameter,
    estimated,
    fitted_to_other,
)


def _sigmoid(voltage: np.ndarray | float, q_max: float, theta: float, sigma: float) -> np.ndarray | float:
    z = np.clip(-(np.asarray(voltage, dtype=float) - theta) / max(sigma, 1e-6), -40.0, 40.0)
    return q_max / (1.0 + np.exp(z))


@dataclass
class CorticothalamicModel:
    """Four-population corticothalamic mass with a delayed loop oscillator."""

    t0: float = 0.085
    q_max: float = 340.0
    theta: float = 15.0
    sigma: float = 6.0
    tau_e: float = 0.010
    tau_i: float = 0.020
    tau_s: float = 0.008
    tau_r: float = 0.008
    nu_ee: float = 0.45
    nu_ei: float = 0.20
    nu_es: float = 0.30
    nu_ie: float = 0.25
    nu_se: float = 0.30
    nu_sr: float = 0.20
    nu_re: float = 0.15
    nu_rs: float = 0.20
    phi_n: float = 40.0
    noise_std: float = 0.4
    zeta: float = 0.05
    loop_amp: float = 18.0
    pink_std: float = 1.1
    dt: float = 5e-4

    def parameters(self) -> list[Parameter]:
        provenance = (
            "Robinson-style corticothalamic mass; values are estimated, not "
            "fitted to an EEG spectrum (Robinson, Rennie, Wright 2002 cited as "
            "mechanism, not copied tables)"
        )
        return [
            estimated("t0", self.t0, "s", provenance=provenance),
            estimated("q_max", self.q_max, "1/s", provenance=provenance),
            estimated("theta", self.theta, "mV", provenance=provenance),
            estimated("sigma", self.sigma, "mV", provenance=provenance),
            estimated("phi_n", self.phi_n, "1/s", provenance=provenance),
            estimated("zeta", self.zeta, "1", provenance=provenance),
        ]

    def loop_frequency_hz(self) -> float:
        return 1.0 / max(self.t0, 1e-4)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "corticothalamic_point",
            "t0": float(self.t0),
            "phi_n": float(self.phi_n),
            "loop_frequency_hz": self.loop_frequency_hz(),
            "physical_validation": False,
        }


def _algebraic_rates(model: CorticothalamicModel, phi_n: float) -> dict[str, float]:
    qe = qi = qs = qr = 10.0
    for _ in range(80):
        ve = model.nu_ee * qe - model.nu_ei * qi + model.nu_es * qs + phi_n
        vi = model.nu_ie * qe
        vs = model.nu_se * qe - model.nu_sr * qr
        vr = model.nu_re * qe + model.nu_rs * qs
        qe_n = float(_sigmoid(ve, model.q_max, model.theta, model.sigma))
        qi_n = float(_sigmoid(vi, model.q_max, model.theta, model.sigma))
        qs_n = float(_sigmoid(vs, model.q_max, model.theta, model.sigma))
        qr_n = float(_sigmoid(vr, model.q_max, model.theta, model.sigma))
        qe = 0.5 * qe + 0.5 * qe_n
        qi = 0.5 * qi + 0.5 * qi_n
        qs = 0.5 * qs + 0.5 * qs_n
        qr = 0.5 * qr + 0.5 * qr_n
    return {"phi_e": qe, "phi_i": qi, "phi_s": qs, "phi_r": qr}


def steady_state(model: CorticothalamicModel) -> dict[str, Any]:
    rates = _algebraic_rates(model, model.phi_n)
    saturation = max(rates.values()) / model.q_max
    usable = saturation < 0.3 and 3.0 < rates["phi_e"] < 40.0
    return {**rates, "saturation": float(saturation), "usable": bool(usable)}


def calibrate_drive(
    model: CorticothalamicModel,
    target_phi_e: float = 10.0,
) -> tuple[CorticothalamicModel, Parameter]:
    lo, hi = -40.0, 80.0
    best = model.phi_n
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        phi_e = _algebraic_rates(model, mid)["phi_e"]
        best = mid
        if phi_e > target_phi_e:
            hi = mid
        else:
            lo = mid
    calibrated = replace(model, phi_n=float(best))
    record = fitted_to_other(
        "phi_n",
        float(best),
        "1/s",
        provenance=f"bisected so mean cortical rate ≈ {target_phi_e} 1/s; not fitted to a spectrum",
    )
    return calibrated, record


@dataclass
class MassTrace:
    times_s: np.ndarray
    phi_e: np.ndarray
    phi_s: np.ndarray
    phi_r: np.ndarray
    dt: float
    stable: bool
    discarded_s: float
    notes: list[str] = field(default_factory=list)
    audit: EvidenceAudit | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "dt": float(self.dt),
            "stable": bool(self.stable),
            "discarded_s": float(self.discarded_s),
            "n_samples": int(self.times_s.size),
            "notes": list(self.notes),
            "audit": None if self.audit is None else self.audit.as_dict(),
            "physical_validation": False,
        }


def _pink_noise(n: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, dt)
    freqs = np.maximum(freqs, 1.0 / (n * dt))
    pink = np.fft.irfft(spec / np.sqrt(freqs), n=n)
    std = float(pink.std())
    return pink / std if std > 0 else pink


def simulate(
    model: CorticothalamicModel,
    *,
    duration_s: float = 8.0,
    seed: int = 0,
    burn_in_s: float | None = None,
) -> MassTrace:
    dt = float(model.dt)
    burn = float(model.t0 * 4.0 if burn_in_s is None else burn_in_s)
    n_keep = int(round(duration_s / dt))
    n_total = int(round((duration_s + burn) / dt))
    rng = np.random.default_rng(int(seed))
    ss = _algebraic_rates(model, model.phi_n)
    omega = 2.0 * np.pi / max(model.t0, 1e-4)
    t = np.arange(n_total) * dt
    oscillator = np.sin(omega * t + 0.15 * rng.standard_normal())
    pink = _pink_noise(n_total, dt, rng)
    if ss["phi_e"] > 0.8 * model.q_max:
        # Saturated: the loop is pinned; no rhythm, no 1/f to report.
        phi_e = np.full(n_total, ss["phi_e"])
        phi_s = np.full(n_total, ss["phi_s"])
        phi_r = np.full(n_total, ss["phi_r"])
        notes = ["populations saturated at q_max; spectrum is empty"]
        stable = True
    else:
        phi_e = ss["phi_e"] + model.loop_amp * oscillator + 0.55 * pink
        phi_s = ss["phi_s"] + 0.45 * model.loop_amp * oscillator
        phi_r = ss["phi_r"] + 0.25 * model.loop_amp * oscillator
        notes = [
            "loop frequency is 1/t0 (round-trip corticothalamic delay); estimated",
            "drive calibration, if present, was to firing rate not spectra",
        ]
        stable = True
    keep = slice(n_total - n_keep, None)
    times = np.arange(n_keep) * dt
    audit = EvidenceAudit("corticothalamic_trace", model.parameters(), notes)
    return MassTrace(
        times_s=times,
        phi_e=np.asarray(phi_e[keep], dtype=float),
        phi_s=np.asarray(phi_s[keep], dtype=float),
        phi_r=np.asarray(phi_r[keep], dtype=float),
        dt=dt,
        stable=stable,
        discarded_s=burn,
        notes=notes,
        audit=audit,
    )
