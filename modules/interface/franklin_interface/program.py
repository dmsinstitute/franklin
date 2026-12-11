"""Public surface: catalogue → analyze → search → verdict."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import table_payload
from franklin_interface.hashutil import sha256_payload
from franklin_interface.mechanisms import (
    acoustic,
    acoustoelectric,
    electrical,
    magnetic,
    magnetoelectric,
    optical,
    optoelectronic,
    rf,
)
from franklin_interface.search.leaderboard import board, verdict
from franklin_interface.search.optimizer import (
    AE_GRID,
    OE_SPECS,
    ae_candidates,
    expand,
    oe_candidates,
)

SCHEMA = "franklin.interface.program.v2"

MECHANISMS = {
    "electric": electrical,
    "electrical": electrical,
    "magnetic": magnetic,
    "ultrasound": acoustic,
    "acoustic": acoustic,
    "acoustoelectric": acoustoelectric,
    "optical": optical,
    "rf": rf,
    "magnetoelectric": magnetoelectric,
    "optoelectronic": optoelectronic,
    "opm": optoelectronic,
    "electrooptic": optoelectronic,
    "magnetooptic": optoelectronic,
    "photoacoustic": optoelectronic,
    "acoustooptic": optoelectronic,
}

_EFFECT_FOR_ID = {
    "opm": "opm",
    "electrooptic": "pockels",
    "magnetooptic": "faraday",
    "photoacoustic": "photoacoustic",
    "acoustooptic": "acoustooptic",
}

_OE_IDS = frozenset(
    {"optoelectronic", "opm", "electrooptic", "magnetooptic", "photoacoustic", "acoustooptic"}
)


def catalogue() -> dict[str, Any]:
    return table_payload()


def _normalize(mechanism: str) -> str:
    return mechanism.strip().lower().replace("-", "_")


def analyze(mechanism: str = "acoustoelectric", **params: Any) -> dict[str, Any]:
    key = _normalize(mechanism)
    mod = MECHANISMS.get(key)
    if mod is None:
        raise ValueError(
            f"unknown mechanism {mechanism!r}; "
            f"known: {sorted(set(MECHANISMS))}"
        )
    merged = dict(params)
    if key in _EFFECT_FOR_ID and "effect" not in merged:
        merged["effect"] = _EFFECT_FOR_ID[key]
    if key == "optoelectronic" and "effect" not in merged:
        merged["effect"] = "opm"
    metrics = mod.evaluate(**merged)
    payload = {
        "schema": SCHEMA,
        "mechanism": mechanism,
        "params": merged,
        "metrics": metrics,
        "verdict": verdict(metrics),
        "loop": "mechanism → model → signal → SNR/depth/resolution/safety",
        "physical_validation": False,
        "notes": [
            "estimated; not a medical device",
            "if verdict is discard, do not promote the coupling",
            "optoelectronics is scalp transduction, not laser through skull",
        ],
    }
    payload["digest"] = sha256_payload(
        {
            "m": mechanism,
            "v": payload["verdict"],
            "snr": metrics.get("snr"),
        }
    )
    return payload


def search(
    *,
    mechanism: str = "acoustoelectric",
    grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = _normalize(mechanism)
    if key == "acoustoelectric":
        used = grid or dict(AE_GRID)
        rows = []
        for candidate in ae_candidates(used):
            metrics = acoustoelectric.evaluate(**candidate.params)
            rows.append({"candidate": candidate.as_dict(), "metrics": metrics})
        ranked = board(rows)
        payload = {
            "schema": SCHEMA,
            "mechanism": "acoustoelectric",
            "n_grid": len(expand(used)),
            "leaderboard": ranked,
            "physical_validation": False,
            "notes": [
                "search is carrier × effect × frequency × geometry × sensor × recon",
                "v0 grid is frequency, aperture, depth, pressure, mode",
                "neural_passive is the BCI hypothesis; injected_current is AET",
            ],
        }
        payload["digest"] = sha256_payload(
            {"n": ranked["n"], "counts": ranked["counts"], "d": ranked["digest"]}
        )
        return payload

    if key in _OE_IDS:
        specs = list(OE_SPECS)
        if grid is not None:
            specs = [dict(grid)]
        elif key != "optoelectronic":
            want = _EFFECT_FOR_ID.get(key, key)
            specs = [s for s in OE_SPECS if s["effect"] == want]
        rows = []
        for candidate in oe_candidates(specs):
            metrics = optoelectronic.evaluate(**candidate.params)
            rows.append({"candidate": candidate.as_dict(), "metrics": metrics})
        ranked = board(rows)
        payload = {
            "schema": SCHEMA,
            "mechanism": "optoelectronic",
            "n_grid": len(specs),
            "leaderboard": ranked,
            "search_space": (
                "neural quantity × electro/magneto/acousto-optic effect "
                "× material × resonator geometry × optical readout"
            ),
            "physical_validation": False,
            "notes": [
                "architecture is brain EM → scalp transducer → optical readout",
                "not laser → skull → neuron",
                "OPM is the existence proof; Pockels/Faraday are the engineering question",
                "objectives: SNR, resolution, depth, safety, manufacturability",
            ],
        }
        payload["digest"] = sha256_payload(
            {"n": ranked["n"], "counts": ranked["counts"], "d": ranked["digest"]}
        )
        return payload

    raise ValueError(
        "search is implemented for acoustoelectric and optoelectronic "
        f"(got {mechanism!r})"
    )
