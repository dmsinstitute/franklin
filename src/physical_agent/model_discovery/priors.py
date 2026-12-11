"""Priors guide search; they are not treated as facts."""

from __future__ import annotations

from typing import Any

PHYSICS = (
    "conservation",
    "dimensional_consistency",
    "symmetry",
    "locality",
    "translational_invariance",
    "hamiltonian_structure",
    "dissipative_dynamics",
)

CONDENSED_MATTER = (
    "order_parameters",
    "landau_potentials",
    "diffusion",
    "gradient_energies",
    "phase_transitions",
    "long_range_interactions",
    "coarse_graining",
)

BIOLOGY = (
    "saturation",
    "feedback",
    "adaptation",
    "diffusion",
    "reaction_networks",
    "homeostasis",
    "multiscale_coupling",
)

NEUROSCIENCE = (
    "excitation_inhibition",
    "delays",
    "plasticity",
    "spatial_heterogeneity",
    "oscillations",
    "modulatory_fields",
    "nonlocal_connectivity",
)

DOMAIN_PRIORS: dict[str, tuple[str, ...]] = {
    "physics": PHYSICS,
    "condensed_matter": CONDENSED_MATTER,
    "biology": BIOLOGY,
    "neuroscience": NEUROSCIENCE,
}


def priors_for(domain: str) -> dict[str, Any]:
    key = str(domain).lower().replace("-", "_")
    names = DOMAIN_PRIORS.get(key, ())
    return {
        "domain": key,
        "priors": list(names),
        "role": "guide_search",
        "treated_as_facts": False,
    }
