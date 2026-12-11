"""Grid search over a coupling. Small on purpose — v0 is a physics screen."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from typing import Any

from franklin_interface.search.candidate import Candidate

# Default AE grid. Keep it tiny so `pa interface-search` is a screen, not a farm.
AE_GRID: dict[str, Sequence[Any]] = {
    "mode": ("neural_passive", "injected_current"),
    "frequency_hz": (2.5e5, 5e5, 1e6),
    "aperture_m": (0.03, 0.05, 0.08),
    "focal_depth_m": (0.02, 0.03, 0.04),
    "p_water_pa": (5e5, 1e6),
    "duty_cycle": (0.01,),
}

# Optoelectronic: neural quantity × effect × material × resonator × readout.
# Invalid material/effect pairs are not generated.
OE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "effect": "opm",
        "material": "rb_vapor",
        "length_m": 0.003,
        "finesse": 1.0,
        "readout": "spin_interrogation",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "pockels",
        "material": "linbo3",
        "length_m": 0.01,
        "finesse": 1.0,
        "readout": "interferometer",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "pockels",
        "material": "linbo3",
        "length_m": 0.01,
        "finesse": 100.0,
        "readout": "interferometer",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "pockels",
        "material": "linbo3",
        "length_m": 0.01,
        "finesse": 1e4,
        "readout": "pdh_resonator",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "pockels",
        "material": "eo_polymer",
        "length_m": 0.01,
        "finesse": 1.0,
        "readout": "interferometer",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "pockels",
        "material": "eo_polymer",
        "length_m": 0.05,
        "finesse": 100.0,
        "readout": "interferometer",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "faraday",
        "material": "tgg",
        "length_m": 0.01,
        "finesse": 1.0,
        "readout": "polarimeter",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "faraday",
        "material": "tgg",
        "length_m": 0.05,
        "finesse": 1e4,
        "readout": "polarimeter",
        "optical_power_w": 1e-3,
    },
    {
        "effect": "photoacoustic",
        "material": "tissue",
        "length_m": 0.0,
        "finesse": 1.0,
        "readout": "ultrasound",
        "optical_power_w": 1e-2,
    },
    {
        "effect": "acoustooptic",
        "material": "scalp_array",
        "length_m": 0.0,
        "finesse": 1.0,
        "readout": "us_tagged_optical",
        "optical_power_w": 1e-3,
    },
)


def expand(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in product(*values)]


def ae_candidates(
    grid: Mapping[str, Sequence[Any]] | None = None,
) -> list[Candidate]:
    rows: list[Candidate] = []
    for params in expand(grid or AE_GRID):
        rows.append(
            Candidate(
                mechanism="acoustoelectric",
                carrier="ultrasound+electric",
                physical_effect="conductivity_modulation",
                frequency_hz=float(params["frequency_hz"]),
                geometry={
                    "aperture_m": params["aperture_m"],
                    "focal_depth_m": params["focal_depth_m"],
                },
                sensor="scalp_electrode_lockin",
                reconstruction="lockin_at_f_us",
                params=params,
            )
        )
    return rows


def iter_ae(grid: Mapping[str, Sequence[Any]] | None = None) -> Iterable[Candidate]:
    return ae_candidates(grid)


def oe_candidates(
    specs: Sequence[Mapping[str, Any]] | None = None,
) -> list[Candidate]:
    rows: list[Candidate] = []
    for params in specs or OE_SPECS:
        rows.append(
            Candidate(
                mechanism="optoelectronic",
                carrier="optical_readout",
                physical_effect=str(params["effect"]),
                frequency_hz=None,
                geometry={
                    "length_m": params["length_m"],
                    "finesse": params["finesse"],
                },
                sensor=str(params["readout"]),
                reconstruction=str(params["readout"]),
                params=dict(params),
            )
        )
    return rows
