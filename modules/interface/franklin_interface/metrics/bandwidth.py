"""Temporal bandwidth of a coupling. Carrier ≠ neural information rate."""

from __future__ import annotations

EEG_BAND_HZ = 40.0
# Neural currents are slow compared with a 0.5 MHz lock-in.
NEURAL_BAND_HZ = 200.0


def electrical_bandwidth_hz() -> float:
    return EEG_BAND_HZ


def acoustoelectric_information_bandwidth_hz() -> float:
    """Lock-in can sit at f_US; the recovered neural band is still EEG-like."""

    return NEURAL_BAND_HZ
