"""Task intelligence I_G and learning gain ΔI."""

from __future__ import annotations

from typing import Any


def task_intelligence(
    *,
    success: bool,
    n_actions: int,
    time_steps: int = 0,
    energy_j: float = 0.0,
    lambda_t: float = 0.0,
    lambda_e: float = 0.0,
) -> dict[str, Any]:
    """Early metric: 1/(1+N_actions) on success, else 0.

    Full form I_G = V(G) / (C_actions + λt C_time + λe C_energy) is used
    when lambda_t or lambda_e are nonzero. Energy is estimated.
    """

    if not success:
        ig = 0.0
    elif lambda_t == 0.0 and lambda_e == 0.0:
        ig = 1.0 / (1.0 + max(0, int(n_actions)))
    else:
        denom = max(0, int(n_actions)) + lambda_t * max(0, int(time_steps)) + lambda_e * max(0.0, float(energy_j))
        ig = 1.0 / (1.0 + denom)
    return {
        "I_G": ig,
        "success": bool(success),
        "n_actions": int(n_actions),
        "time_steps": int(time_steps),
        "energy_j_estimated": float(energy_j),
        "lambda_t": float(lambda_t),
        "lambda_e": float(lambda_e),
        "physical_validation": False,
    }


def intelligence_gain(post: dict[str, Any], naive: dict[str, Any]) -> dict[str, Any]:
    delta = float(post.get("I_G") or 0.0) - float(naive.get("I_G") or 0.0)
    return {
        "delta_I": delta,
        "post": post,
        "naive": naive,
        "claim": "delta_I>0 on a held-out goal" if delta > 0 else "no measured intelligence gain",
        "physical_validation": False,
    }
