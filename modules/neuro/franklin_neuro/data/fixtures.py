"""Toy hashed recordings. Real EDF/FIF/NIfTI stay missing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def example_records() -> dict[str, dict[str, Any]]:
    dt = 0.004
    t = np.arange(0, 2.0, dt)
    eeg = np.stack(
        [
            np.sin(2 * np.pi * 10 * t) + 0.2 * np.sin(2 * np.pi * 20 * t),
            0.6 * np.sin(2 * np.pi * 10 * t + 0.4),
            0.3 * np.sin(2 * np.pi * 6 * t),
        ]
    )
    bold_t = np.arange(0, 24.0, 1.5)
    hrf = np.exp(-((bold_t - 6.0) ** 2) / 18.0)
    return {
        "eeg": {
            "kind": "eeg",
            "channels": ["Cz", "Pz", "Oz"],
            "dt": dt,
            "payload": {"samples": eeg.tolist()},
            "n_samples": int(eeg.shape[1]),
        },
        "ecog": {
            "kind": "ecog",
            "channels": ["grid_00", "grid_01"],
            "dt": 0.002,
            "payload": {"samples": (np.sin(2 * np.pi * 40 * t[:400])[None, :].repeat(2, 0)).tolist()},
            "n_samples": 400,
        },
        "bold": {
            "kind": "bold",
            "regions": ["l_vis", "r_vis"],
            "dt": 1.5,
            "payload": {
                "region_means": {"l_vis": float(hrf.max()), "r_vis": float(0.8 * hrf.max())},
                "samples": np.stack([hrf, 0.8 * hrf]).tolist(),
            },
            "n_samples": int(hrf.size),
        },
    }
