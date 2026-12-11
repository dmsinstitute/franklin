"""Domain applications of the same engine."""

from __future__ import annotations

from physical_agent.model_discovery.priors import priors_for
from physical_agent.model_discovery.program import run_benchmark, run_dataset


def physics(name: str = "oscillator", **kwargs):
    return run_benchmark(name, **kwargs)


def biology(name: str = "lotka_volterra", **kwargs):
    payload = run_benchmark(name, **kwargs)
    payload["priors"] = priors_for("biology")
    return payload


def brain(name: str = "fisher_kpp", **kwargs):
    """Neuroscience domain: neural fields are one family, not assumed.

    fisher_kpp is a 1D reaction-diffusion stand-in. Cartoon A1 is
    ``a1_driven`` on the failure ladder. Whole-brain / multimodal
    recordings are not ingested here.
    """
    payload = run_benchmark(name, **kwargs)
    payload["priors"] = priors_for("neuroscience")
    payload["model_families"] = [
        "ode_networks",
        "graph_systems",
        "pde_fields",
        "delay_systems",
        "stochastic_systems",
        "hybrid",
        "multiscale",
    ]
    payload["notes"] = list(payload.get("notes", [])) + [
        "BFM uses this engine; neural-field equations are not assumed a priori.",
        "No human EEG/fMRI in this domain runner.",
    ]
    return payload


def ai_linear_map(*, seed: int = 0):
    """Treat a small linear discrete system as a dynamical system to discover."""
    import numpy as np

    from physical_agent.model_discovery.dataset import from_timeseries

    a = np.array([[0.8, 0.1], [-0.2, 0.9]])
    z = np.array([1.0, 0.3])
    hist = [z.copy()]
    for _ in range(40):
        z = a @ z
        hist.append(z.copy())
    traj = np.stack(hist, axis=0)
    ds = from_timeseries(
        np.arange(len(traj), dtype=float),
        {"z0": traj[:, 0], "z1": traj[:, 1]},
        metadata={"system": "linear_map", "synthetic_ground_truth": True},
    )
    # dt=1 series: discover treats Euler ∂t; for a map this is approximate.
    payload = run_dataset(ds, seed=int(seed))
    payload["priors"] = priors_for("physics")
    payload["notes"] = list(payload.get("notes", [])) + [
        "AI architecture discovery is the same loop on activation trajectories."
    ]
    return payload
