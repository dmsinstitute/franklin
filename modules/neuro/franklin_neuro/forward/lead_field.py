"""Forward models. SimNIBS stays missing. Gaussian scalp projection is a demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import EvidenceAudit, estimated
from franklin_neuro.models.field import FieldTrace


@dataclass
class ScalpProjection:
    channels: np.ndarray
    positions_m: np.ndarray
    dt: float
    notes: list[str]
    audit: EvidenceAudit | None = None
    kind: str = "eeg"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_channels": int(self.channels.shape[1]),
            "n_samples": int(self.channels.shape[0]),
            "dt": float(self.dt),
            "notes": list(self.notes),
            "physical_validation": False,
        }


def _grid_positions(n: int, extent_m: float) -> np.ndarray:
    k = int(np.ceil(np.sqrt(n)))
    xs = np.linspace(-0.5 * extent_m, 0.5 * extent_m, k)
    ys = np.linspace(-0.5 * extent_m, 0.5 * extent_m, k)
    pts = np.array([(x, y) for y in ys for x in xs], dtype=float)[:n]
    return pts


def project_to_scalp(
    trace: FieldTrace,
    n_electrodes: int = 9,
    point_spread_m: float = 0.03,
    *,
    kind: str = "eeg",
) -> ScalpProjection:
    """Gaussian spatial average of the sheet. Amplitudes are arbitrary units."""

    gy, gx = trace.phi.shape[1], trace.phi.shape[2]
    xs = (np.arange(gx) - 0.5 * (gx - 1)) * trace.dx
    ys = (np.arange(gy) - 0.5 * (gy - 1)) * trace.dx
    xx, yy = np.meshgrid(xs, ys)
    positions = _grid_positions(int(n_electrodes), max(xs[-1] - xs[0], 0.05))
    sigma = max(float(point_spread_m), 1e-4)
    channels = np.zeros((trace.phi.shape[0], len(positions)))
    for j, (px, py) in enumerate(positions):
        w = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2.0 * sigma ** 2))
        w /= w.sum()
        channels[:, j] = (trace.phi * w[None, :, :]).sum(axis=(1, 2))
    notes = [
        "gaussian_spread spatial average; not a three-sphere lead field",
        "amplitudes are arbitrary (unscaled current density)",
        f"point_spread_m={sigma}",
    ]
    if kind == "eeg":
        notes.append("skull-smeared EEG is not millimetre spike imaging")
    audit = EvidenceAudit("scalp_projection", list(trace.audit.parameters) if trace.audit else [], notes)
    return ScalpProjection(
        channels=channels,
        positions_m=np.asarray(positions, dtype=float),
        dt=float(trace.dt),
        notes=notes,
        audit=audit,
        kind=kind,
    )


class SimnibsLeadFieldAdapter:
    name = "simnibs"
    fidelity = "missing"

    def availability(self) -> tuple[bool, str]:
        return False, (
            "SimNIBS / individual-MRI lead field is not implemented; "
            "source localisation against a subject anatomy stays missing"
        )

    def provides(self) -> set[str]:
        return {"source_localisation", "individual_mri_forward", "tdcs_leadfield"}

    def run(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(self.availability()[1])


def forward_defaults() -> list:
    return [
        estimated("scalp_radius", 0.090, "m", provenance="adult spherical head, estimated"),
        estimated("skull_radius", 0.085, "m", provenance="adult spherical head, estimated"),
        estimated("brain_radius", 0.080, "m", provenance="adult spherical head, estimated"),
        estimated("skull_conductivity_ratio", 0.0125, "1", provenance="standard 1/80 skull:brain, estimated"),
    ]
