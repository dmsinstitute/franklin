"""Electrode / amplifier noise estimates. Not a measured front-end."""

from __future__ import annotations

import math

# Boltzmann, 37 °C.
K_B = 1.380649e-23
T_K = 310.15
# Scalp electrode + gel, estimated.
R_ELECTRODE_OHM = 1e4
# Instrumentation-amp voltage noise, estimated (better at kHz than at MHz).
AMP_NV_PER_SQRT_HZ = 5.0
# EEG-band electrode noise used when no lock-in.
EEG_BAND_NOISE_V = 1e-6


def johnson_rms(resistance_ohm: float, bandwidth_hz: float, temperature_k: float = T_K) -> float:
    if bandwidth_hz < 0.0 or resistance_ohm < 0.0:
        raise ValueError("resistance and bandwidth must be non-negative")
    return math.sqrt(4.0 * K_B * temperature_k * resistance_ohm * bandwidth_hz)


def electrode_noise_rms(
    *,
    bandwidth_hz: float,
    frequency_hz: float | None = None,
    resistance_ohm: float = R_ELECTRODE_OHM,
) -> float:
    """RMS voltage noise in ``bandwidth_hz``.

    At EEG-band (no carrier) this returns the declared 1 µV electrode noise.
    At a lock-in around ``frequency_hz`` it is max(Johnson, amp × √B).
    """

    if frequency_hz is None or frequency_hz < 1e3:
        return EEG_BAND_NOISE_V
    thermal = johnson_rms(resistance_ohm, bandwidth_hz)
    amp = (AMP_NV_PER_SQRT_HZ * 1e-9) * math.sqrt(max(bandwidth_hz, 0.0))
    return max(thermal, amp)


def snr(signal_v: float, noise_v: float) -> float:
    if noise_v <= 0.0:
        return float("inf") if signal_v else 0.0
    return signal_v / noise_v
