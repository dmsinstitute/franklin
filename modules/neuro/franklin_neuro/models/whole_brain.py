"""Whole-brain neural field: atlas + delayed connectome + regional masses.

A cortical sheet is an optional geometry on selected cortical regions, not
the default plant. Subcortical, cerebellar, and brainstem nodes are first-class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import EvidenceAudit, declared, estimated
from franklin_neuro.models.corticothalamic import CorticothalamicModel, calibrate_drive


GeometryKind = Literal["network", "cortical_sheet", "hybrid"]
RegionKind = Literal[
    "cortical",
    "thalamic",
    "striatal",
    "hippocampal",
    "cerebellar",
    "brainstem",
]


@dataclass(frozen=True)
class Region:
    id: str
    name: str
    kind: RegionKind
    hemisphere: str
    centroid_m: tuple[float, float, float]
    sheet: bool = False


def declared_whole_brain_atlas() -> list[Region]:
    """A 16-region declared atlas. Centroids are schematic SI metres, not MRI."""

    def r(rid: str, name: str, kind: RegionKind, hemi: str, xyz: tuple[float, float, float], sheet: bool = False) -> Region:
        return Region(rid, name, kind, hemi, xyz, sheet)

    return [
        r("l_pfc", "left prefrontal", "cortical", "L", (-0.035, 0.055, 0.020), True),
        r("r_pfc", "right prefrontal", "cortical", "R", (0.035, 0.055, 0.020), True),
        r("l_mot", "left motor", "cortical", "L", (-0.040, 0.000, 0.045), True),
        r("r_mot", "right motor", "cortical", "R", (0.040, 0.000, 0.045), True),
        r("l_par", "left parietal", "cortical", "L", (-0.035, -0.040, 0.035), True),
        r("r_par", "right parietal", "cortical", "R", (0.035, -0.040, 0.035), True),
        r("l_occ", "left occipital", "cortical", "L", (-0.025, -0.075, 0.010), True),
        r("r_occ", "right occipital", "cortical", "R", (0.025, -0.075, 0.010), True),
        r("l_tem", "left temporal", "cortical", "L", (-0.055, -0.020, -0.010), True),
        r("r_tem", "right temporal", "cortical", "R", (0.055, -0.020, -0.010), True),
        r("l_thal", "left thalamus", "thalamic", "L", (-0.012, -0.018, 0.008)),
        r("r_thal", "right thalamus", "thalamic", "R", (0.012, -0.018, 0.008)),
        r("l_str", "left striatum", "striatal", "L", (-0.018, 0.012, 0.005)),
        r("r_str", "right striatum", "striatal", "R", (0.018, 0.012, 0.005)),
        r("l_hip", "left hippocampus", "hippocampal", "L", (-0.028, -0.030, -0.018)),
        r("r_hip", "right hippocampus", "hippocampal", "R", (0.028, -0.030, -0.018)),
        r("l_cb", "left cerebellum", "cerebellar", "L", (-0.022, -0.070, -0.035)),
        r("r_cb", "right cerebellum", "cerebellar", "R", (0.022, -0.070, -0.035)),
        r("brainstem", "brainstem", "brainstem", "M", (0.000, -0.048, -0.040)),
    ]


def _distance(a: Region, b: Region) -> float:
    pa, pb = np.asarray(a.centroid_m), np.asarray(b.centroid_m)
    return float(np.linalg.norm(pa - pb))


def declared_connectome(atlas: list[Region], *, conduction_m_s: float = 6.0) -> dict[str, Any]:
    n = len(atlas)
    weights = np.zeros((n, n))
    delays = np.zeros((n, n))
    index = {r.id: i for i, r in enumerate(atlas)}
    for i, src in enumerate(atlas):
        for j, dst in enumerate(atlas):
            if i == j:
                continue
            dist = _distance(src, dst)
            delay = dist / max(conduction_m_s, 0.5)
            w = 0.0
            # Homologue
            if src.name.replace("left", "").replace("right", "") == dst.name.replace("left", "").replace("right", "") and src.hemisphere != dst.hemisphere:
                w = 0.35
            # Cortico-cortical neighbourhood
            if src.kind == "cortical" and dst.kind == "cortical" and dist < 0.08:
                w = max(w, 0.22 * np.exp(-dist / 0.04))
            # Cortico-thalamic
            if {src.kind, dst.kind} == {"cortical", "thalamic"} and src.hemisphere == dst.hemisphere:
                w = max(w, 0.55)
            # Cortico-striatal
            if src.kind == "cortical" and dst.kind == "striatal" and src.hemisphere == dst.hemisphere:
                w = max(w, 0.40)
            # Hippocampal
            if src.kind == "cortical" and dst.kind == "hippocampal" and src.hemisphere == dst.hemisphere:
                w = max(w, 0.28)
            # Cerebellum via brainstem
            if src.kind == "cortical" and dst.kind == "brainstem":
                w = max(w, 0.25)
            if src.kind == "brainstem" and dst.kind == "cerebellar":
                w = max(w, 0.45)
            if src.kind == "cerebellar" and dst.kind == "brainstem":
                w = max(w, 0.35)
            if src.kind == "thalamic" and dst.kind == "brainstem":
                w = max(w, 0.20)
            weights[i, j] = w
            delays[i, j] = delay if w > 0 else 0.0
    # Row-normalise outgoing cortical weights so the network stays bounded.
    for i, src in enumerate(atlas):
        s = weights[i].sum()
        if s > 0:
            weights[i] *= 0.8 / s
    return {
        "weights": weights,
        "delays_s": delays,
        "conduction_m_s": float(conduction_m_s),
        "fidelity": "declared",
        "notes": [
            "toy whole-brain connectome; not DTI, not TVB, not an individual",
            "TVB adapter stays missing",
        ],
        "index": index,
    }


@dataclass
class WholeBrainSpec:
    geometry: GeometryKind = "network"
    sheet_regions: tuple[str, ...] = ()
    sheet_grid: int = 8
    conduction_m_s: float = 6.0
    duration_s: float = 4.0
    dt: float = 5e-4
    seed: int = 0
    target_rate_hz: float = 10.0


@dataclass
class WholeBrainTrace:
    times_s: np.ndarray
    phi_region: np.ndarray
    atlas: list[Region]
    connectome: dict[str, Any]
    geometry: GeometryKind
    dt: float
    stable: bool
    notes: list[str]
    audit: EvidenceAudit
    sheets: dict[str, np.ndarray] = field(default_factory=dict)
    sheet_dx_m: float = 0.008
    model: CorticothalamicModel | None = None
    digest: str = ""

    @property
    def n_regions(self) -> int:
        return len(self.atlas)

    def region_ids(self) -> list[str]:
        return [r.id for r in self.atlas]

    def cortical_activity(self) -> np.ndarray:
        mask = np.array([r.kind == "cortical" for r in self.atlas])
        return self.phi_region[:, mask]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_id": "franklin.neuro.whole_brain_trace.v1",
            "geometry": self.geometry,
            "n_regions": self.n_regions,
            "region_ids": self.region_ids(),
            "region_kinds": {r.id: r.kind for r in self.atlas},
            "n_samples": int(self.times_s.size),
            "dt": float(self.dt),
            "stable": bool(self.stable),
            "sheet_regions": sorted(self.sheets),
            "digest": self.digest,
            "notes": list(self.notes),
            "audit": self.audit.as_dict(),
            "physical_validation": False,
            "missing": ["tvb_connectome", "individual_mri", "folded_cortex", "simnibs"],
        }


def _sheet_kernel(grid: int, dx: float, sigma_m: float) -> np.ndarray:
    ax = (np.arange(grid) - grid // 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * max(sigma_m, dx) ** 2))
    k /= k.sum()
    return k


def simulate_whole_brain(spec: WholeBrainSpec | None = None) -> WholeBrainTrace:
    spec = spec or WholeBrainSpec()
    atlas = declared_whole_brain_atlas()
    conn = declared_connectome(atlas, conduction_m_s=spec.conduction_m_s)
    weights: np.ndarray = conn["weights"]
    delays: np.ndarray = conn["delays_s"]
    n = len(atlas)
    mass, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=spec.target_rate_hz)
    omega = np.array(
        [
            2.0 * np.pi / max(mass.t0 * (1.15 if r.kind != "cortical" else 1.0), 1e-4)
            for r in atlas
        ]
    )
    # Cerebellum / brainstem slightly faster local dynamics (estimated).
    for i, r in enumerate(atlas):
        if r.kind in {"cerebellar", "brainstem"}:
            omega[i] *= 1.35
        if r.kind == "hippocampal":
            omega[i] *= 0.55  # theta-ish

    rng = np.random.default_rng(spec.seed)
    dt = float(spec.dt)
    n_steps = int(round(spec.duration_s / dt))
    max_delay = int(np.ceil(delays.max() / dt)) + 2
    hist = np.zeros((max_delay + n_steps + 1, n))
    x = 0.2 * rng.standard_normal(n)
    v = np.zeros(n)
    pink = np.zeros(n)
    mean_rate = np.full(n, spec.target_rate_hz)
    mean_rate[[i for i, r in enumerate(atlas) if r.kind != "cortical"]] *= 0.7

    sheet_ids = []
    if spec.geometry == "cortical_sheet":
        sheet_ids = [r.id for r in atlas if r.kind == "cortical"]
    elif spec.geometry == "hybrid":
        sheet_ids = list(spec.sheet_regions) or ["l_mot", "r_mot"]
    sheets: dict[str, list[np.ndarray]] = {sid: [] for sid in sheet_ids}
    g = int(spec.sheet_grid)
    dx = 0.008
    k = _sheet_kernel(g, dx, 0.012)
    sheet_state = {sid: 0.15 * rng.standard_normal((g, g)) for sid in sheet_ids}
    sheet_vel = {sid: np.zeros((g, g)) for sid in sheet_ids}

    phi_series = []
    times = []
    stable = True
    notes = [
        "whole-brain neural field: regional masses + delayed declared connectome",
        f"geometry={spec.geometry}",
        "not TVB; TVB adapter missing",
        "not a folded cortex; not individual MRI",
    ]
    if spec.geometry == "cortical_sheet":
        notes.append("cortical_sheet option: every cortical region also carries a local sheet")
    if spec.geometry == "hybrid":
        notes.append(f"hybrid sheets on {sheet_ids}")

    for t_i in range(n_steps):
        coupling = np.zeros(n)
        for i in range(n):
            for j in range(n):
                w = weights[j, i]  # incoming from j
                if w == 0:
                    continue
                lag = int(round(delays[j, i] / dt))
                idx = max_delay + t_i - lag
                coupling[i] += w * hist[idx, j]
        pink += dt * (-pink / 0.09) + np.sqrt(dt) * 0.8 * rng.standard_normal(n)
        acc = -2.0 * mass.zeta * omega * v - omega ** 2 * x + 0.9 * coupling + 0.45 * pink
        v = v + dt * acc
        x = x + dt * v
        phi = mean_rate + mass.loop_amp * x
        hist[max_delay + t_i] = phi
        if t_i % 8 == 0:
            phi_series.append(phi.copy())
            times.append(t_i * dt)
            for sid in sheet_ids:
                rid = next(i for i, r in enumerate(atlas) if r.id == sid)
                s = sheet_state[sid]
                sv = sheet_vel[sid]
                conv = np.fft.ifft2(np.fft.fft2(s) * np.fft.fft2(np.fft.ifftshift(k))).real
                sacc = (
                    -2.0 * mass.zeta * omega[rid] * sv
                    - omega[rid] ** 2 * s
                    + 2.2 * (conv - s)
                    + 0.25 * phi[rid]
                    + 0.4 * rng.standard_normal((g, g))
                )
                sv = sv + dt * sacc
                s = s + dt * sv
                sheet_state[sid] = s
                sheet_vel[sid] = sv
                sheets[sid].append((mean_rate[rid] + mass.loop_amp * s).copy())
        if not np.isfinite(phi).all():
            stable = False
            notes.append("network diverged")
            break

    stacked_sheets = {k: np.stack(v, axis=0) for k, v in sheets.items() if v}
    phi_region = np.stack(phi_series, axis=0) if phi_series else np.zeros((1, n))
    payload = {
        "geometry": spec.geometry,
        "seed": spec.seed,
        "phi": np.round(phi_region, 6).tolist(),
        "weights": np.round(weights, 6).tolist(),
    }
    audit = EvidenceAudit(
        "whole_brain_field",
        mass.parameters()
        + [
            declared("n_regions", float(n), "1", provenance="declared 16-region whole-brain atlas"),
            estimated("conduction_m_s", spec.conduction_m_s, "m/s", provenance="typical myelinated conduction, estimated"),
        ],
        notes,
    )
    return WholeBrainTrace(
        times_s=np.asarray(times, dtype=float),
        phi_region=phi_region,
        atlas=atlas,
        connectome=conn,
        geometry=spec.geometry,
        dt=dt * 8,
        stable=stable,
        notes=notes,
        audit=audit,
        sheets=stacked_sheets,
        sheet_dx_m=dx,
        model=mass,
        digest=sha256_payload(payload),
    )
