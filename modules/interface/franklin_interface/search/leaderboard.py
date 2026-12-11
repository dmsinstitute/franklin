"""Rank candidates by predicted SNR among those that pass the safety screen."""

from __future__ import annotations

from typing import Any

from franklin_interface.hashutil import sha256_payload

DISCARD_SNR = 0.1
KEEP_SNR = 10.0
OPTIMISTIC_REFINE_SNR = 1.0
# v0 models are order-of-magnitude. They may discard or refine, not keep.
ALLOW_KEEP = False


def verdict(metrics: dict[str, Any]) -> str:
    """keep / refine / discard / missing_model.

    SNR ≪ 1 under the stated model is a discard, not a maybe. Optimistic
    lock-in SNR ≥ 1 with realistic SNR still tiny is refine: the math is
    not yet hopeless, the model is still too crude to keep.
    """

    if metrics.get("snr") is None:
        return "missing_model"
    if metrics.get("safety_ok") is False:
        return "discard"
    snr = float(metrics["snr"])
    optimistic = float(metrics.get("snr_lockin_optimistic") or 0.0)
    if snr >= KEEP_SNR and ALLOW_KEEP:
        return "keep"
    if snr >= DISCARD_SNR or optimistic >= OPTIMISTIC_REFINE_SNR:
        return "refine"
    return "discard"


def score(metrics: dict[str, Any]) -> float:
    snr = metrics.get("snr")
    if snr is None or metrics.get("safety_ok") is False:
        return float("-inf")
    res = metrics.get("resolution_m") or 1.0
    # Prefer SNR; millimetre foci beat centimetre smear at equal SNR.
    return float(snr) / max(float(res), 1e-6)


def rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decorated = []
    for row in rows:
        metrics = row.get("metrics") or row
        item = dict(row)
        item["verdict"] = verdict(metrics)
        item["score"] = score(metrics)
        item["physical_validation"] = False
        decorated.append(item)
    decorated.sort(key=lambda r: r["score"], reverse=True)
    return decorated


def board(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = rank(rows)
    counts: dict[str, int] = {}
    for row in ranked:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    payload = {
        "n": len(ranked),
        "counts": counts,
        "rows": ranked,
        "physical_validation": False,
        "notes": [
            "rank is estimated SNR / resolution among safety-ok candidates",
            "discard means the stated model says SNR is hopeless, not that nature is",
        ],
    }
    payload["digest"] = sha256_payload(
        {
            "n": len(ranked),
            "ids": [r.get("candidate", {}).get("id") for r in ranked[:8]],
            "counts": counts,
        }
    )
    return payload
