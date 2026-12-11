"""propose → fit → simulate → score → modify."""

from __future__ import annotations

from typing import Any

from physical_agent.model_discovery.active import discriminating_input
from physical_agent.model_discovery.backends import get_backend
from physical_agent.model_discovery.dataset import split_train_heldout
from physical_agent.model_discovery.mutate import drop_smallest_term
from physical_agent.model_discovery.score import score_model, softmax_posterior
from physical_agent.model_discovery.types import CandidateModel, DiscoveryDataset


def discover(
    ds: DiscoveryDataset,
    *,
    backend: str = "sparse_library",
    seed: int = 0,
    train_frac: float = 0.6,
    mutate: bool = True,
) -> dict[str, Any]:
    """Search model structure, fit, simulate held-out, rank an ensemble."""
    train, held = split_train_heldout(ds, train_frac=train_frac)
    start = held.start
    n_steps = max(ds.n_times - start - 1, 1)
    engine = get_backend(backend)
    candidates = engine.propose(ds, train=train, seed=int(seed))
    scored: list[CandidateModel] = []
    for model in candidates:
        scored.append(score_model(model, ds, start=start, n_steps=n_steps))
        if mutate:
            dropped = drop_smallest_term(model)
            if dropped is not None:
                scored.append(score_model(dropped, ds, start=start, n_steps=n_steps))
    scored.sort(key=lambda m: m.score)
    # uniqueness by equation term-sets
    unique: list[CandidateModel] = []
    seen: set[str] = set()
    for m in scored:
        key = repr([(eq.state, tuple(sorted(eq.terms))) for eq in m.equations])
        if key in seen:
            continue
        seen.add(key)
        unique.append(m)
    posterior = softmax_posterior([m.score for m in unique])
    for model, p in zip(unique, posterior):
        model.extras["posterior"] = float(p)
        vmin, vmax = _state_range(ds)
        model.validity = {
            "time_samples": ds.n_times,
            "state_min": vmin,
            "state_max": vmax,
        }
        if ds.metadata.get("synthetic_ground_truth"):
            if model.status == "HELD_OUT_VALIDATED":
                model.status = "SYNTHETICALLY_RECOVERED"
    best = unique[0] if unique else None
    suggestion = None
    if len(unique) >= 2:
        suggestion = discriminating_input(ds, unique[:2], start=start, n_steps=min(8, n_steps))
    return {
        "ok": True,
        "backend": backend,
        "best": None if best is None else best.as_dict(),
        "candidates": [
            {**m.as_dict(), "posterior": float(m.extras.get("posterior", 0.0))}
            for m in unique[:8]
        ],
        "n_candidates": len(unique),
        "suggested_next_experiment": suggestion,
        "physical_validation": False,
        "notes": [
            "Structure search + sparse fit on the supplied series.",
            "Not mechanistic identification unless a known plant recovers.",
        ],
    }


def _state_range(ds: DiscoveryDataset) -> tuple[float, float]:
    vals = []
    for v in ds.observations.values():
        vals.append(float(v.min()))
        vals.append(float(v.max()))
    return (min(vals), max(vals)) if vals else (0.0, 0.0)
