"""Interchangeable model-structure search backends.

Each backend returns fitted CandidateModels. They search term *structure*,
not only coefficients of one frozen network.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from physical_agent.model_discovery.fit import fit_sparse
from physical_agent.model_discovery.grammar import pde_term_names, polynomial_term_names
from physical_agent.model_discovery.library import ode_design, pde_design, weak_ode_design, weak_pde_design
from physical_agent.model_discovery.types import CandidateModel, DiscoveryDataset, Equation, equation_latex


def _pde_names(ds: DiscoveryDataset, field: str) -> list[str]:
    return pde_term_names(field, extras=tuple(ds.controls))


def _ode_names(ds: DiscoveryDataset, degree: int = 3) -> list[str]:
    names = polynomial_term_names(ds.state_names(), degree)
    for cname in ds.controls:
        if cname not in names:
            names.append(cname)
    return names


class ModelSearchBackend(Protocol):
    name: str

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        ...


def _ode_models_from_terms(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
    backend: str,
    threshold: float,
    mask: np.ndarray | None = None,
) -> CandidateModel:
    theta, targets, used = ode_design(ds, term_names, train=train)
    eqs = []
    for state, y in targets.items():
        terms = fit_sparse(theta, y, used, threshold=threshold, mask=mask)
        eqs.append(Equation(state, terms, equation_latex(state, terms)))
    return CandidateModel(
        states=list(ds.state_names()),
        equations=eqs,
        kind="ode",
        backend=backend,
        assumptions=["Euler ∂t from series", "strong-form sparse library"],
    )


def _pde_model_from_terms(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
    backend: str,
    threshold: float,
    mask: np.ndarray | None = None,
    field: str = "u",
) -> CandidateModel:
    theta, y, used = pde_design(ds, term_names, train=train, field=field)
    terms = fit_sparse(theta, y, used, threshold=threshold, mask=mask)
    eq = Equation(field, terms, equation_latex(field, terms))
    return CandidateModel(
        states=[field],
        equations=[eq],
        kind="pde_field",
        backend=backend,
        assumptions=["periodic 1D Laplacian", "Euler ∂t"],
    )


class SparseLibrarySearch:
    """SINDy / STLSQ on an explicit library."""

    name = "sparse_library"

    def __init__(self, *, threshold: float = 0.05, degree: int = 3) -> None:
        self.threshold = float(threshold)
        self.degree = int(degree)

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            names = _pde_names(ds, field)
            thresh = min(self.threshold, 0.04)
            return [_pde_model_from_terms(ds, names, train=train, backend=self.name, threshold=thresh, field=field)]
        names = _ode_names(ds, self.degree)
        return [_ode_models_from_terms(ds, names, train=train, backend=self.name, threshold=self.threshold)]


class SymbolicRegression:
    """Greedy forward selection of library terms (symbolic subset search)."""

    name = "symbolic_regression"

    def __init__(self, *, threshold: float = 0.05, max_terms: int = 6) -> None:
        self.threshold = float(threshold)
        self.max_terms = int(max_terms)

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            names = _pde_names(ds, field)
            theta, y, used = pde_design(ds, names, train=train, field=field)
            mask = _forward_select(theta, y, self.max_terms)
            return [_pde_model_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask, field=field)]
        names = _ode_names(ds, 3)
        theta, targets, used = ode_design(ds, names, train=train)
        y = np.concatenate([targets[s] for s in ds.state_names()], axis=0)
        # stack targets: repeat theta
        blocks = [theta] * len(ds.state_names())
        theta_all = np.concatenate(blocks, axis=0)
        mask = _forward_select(theta_all, y, self.max_terms)
        return [_ode_models_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask)]


class EvolutionarySearch:
    """Population of term-masks; mutate; keep lowest training residual."""

    name = "evolutionary"

    def __init__(self, *, pop: int = 10, generations: int = 5, threshold: float = 0.05) -> None:
        self.pop = int(pop)
        self.generations = int(generations)
        self.threshold = float(threshold)

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        rng = np.random.default_rng(int(seed) + 7)
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            names = _pde_names(ds, field)
            theta, y, used = pde_design(ds, names, train=train, field=field)
            mask = _evolve_mask(theta, y, rng, self.pop, self.generations)
            return [_pde_model_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask, field=field)]
        names = _ode_names(ds, 3)
        theta, targets, used = ode_design(ds, names, train=train)
        y = np.concatenate([targets[s] for s in ds.state_names()])
        theta_all = np.concatenate([theta] * len(ds.state_names()), axis=0)
        mask = _evolve_mask(theta_all, y, rng, self.pop, self.generations)
        return [_ode_models_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask)]


class BeamSearch:
    """Beam of term-addition paths."""

    name = "beam"

    def __init__(self, *, beam: int = 3, depth: int = 6, threshold: float = 0.05) -> None:
        self.beam = int(beam)
        self.depth = int(depth)
        self.threshold = float(threshold)

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            names = _pde_names(ds, field)
            theta, y, used = pde_design(ds, names, train=train, field=field)
            mask = _beam_mask(theta, y, self.beam, self.depth)
            return [_pde_model_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask, field=field)]
        names = _ode_names(ds, 3)
        theta, targets, used = ode_design(ds, names, train=train)
        y = np.concatenate([targets[s] for s in ds.state_names()])
        theta_all = np.concatenate([theta] * len(ds.state_names()), axis=0)
        mask = _beam_mask(theta_all, y, self.beam, min(self.depth, len(used)))
        return [_ode_models_from_terms(ds, used, train=train, backend=self.name, threshold=self.threshold, mask=mask)]


class BayesianModelSearch:
    """BIC-scored ensemble over SINDy + term-drop mutations → softmax p(M|D)."""

    name = "bayesian"

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        base = SparseLibrarySearch().propose(ds, train=train, seed=seed)
        models = list(base)
        for eq_i, eq in enumerate(base[0].equations):
            for term in list(eq.terms):
                dropped = CandidateModel(
                    states=list(base[0].states),
                    equations=[
                        Equation(e.state, {k: v for k, v in e.terms.items() if not (i == eq_i and k == term)}, e.latex)
                        for i, e in enumerate(base[0].equations)
                    ],
                    kind=base[0].kind,
                    backend=self.name,
                    assumptions=list(base[0].assumptions) + [f"dropped {term} on {eq.state}"],
                )
                models.append(dropped)
        return models


class GrammarSearch:
    """Build the term catalog from the grammar, then STLSQ."""

    name = "grammar"

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        return SparseLibrarySearch().propose(ds, train=train, seed=seed)


class ProgramSynthesis:
    """Polynomial grammar plus a transcendental term, then STLSQ."""

    name = "program_synthesis"

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        if ds.kind == "pde_field":
            return SparseLibrarySearch().propose(ds, train=train, seed=seed)
        names = _ode_names(ds, 3)
        first = ds.state_names()[0]
        extra = f"sin({first})"
        if extra not in names:
            names = [*names, extra]
        return [_ode_models_from_terms(ds, names, train=train, backend=self.name, threshold=0.05)]


class WeakSindySearch:
    """Weak-SINDy: fit against integrated test functions, not raw ∂t."""

    name = "weak_sindy"

    def __init__(self, *, threshold: float = 0.05) -> None:
        self.threshold = float(threshold)

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            names = _pde_names(ds, field)
            theta, y, used = weak_pde_design(ds, names, train=train, field=field)
            terms = fit_sparse(theta, y, used, threshold=min(self.threshold, 0.04))
            eq = Equation(field, terms, equation_latex(field, terms))
            return [
                CandidateModel(
                    states=[field],
                    equations=[eq],
                    kind="pde_field",
                    backend=self.name,
                    assumptions=[
                        "Weak SINDy: spatial integration by parts + Hanning in time",
                        "rollout still uses strong-form Euler",
                    ],
                )
            ]
        names = _ode_names(ds, 3)
        theta, targets, used = weak_ode_design(ds, names, train=train)
        eqs = []
        for state, y in targets.items():
            terms = fit_sparse(theta, y, used, threshold=self.threshold)
            eqs.append(Equation(state, terms, equation_latex(state, terms)))
        return [
            CandidateModel(
                states=list(ds.state_names()),
                equations=eqs,
                kind="ode",
                backend=self.name,
                assumptions=["weak-SINDy Hanning test functions"],
            )
        ]


class LearnedProposalSearch:
    """Propose term masks using stored motif frequencies when available."""

    name = "learned_proposal"

    def __init__(self, frequencies: dict[str, float] | None = None) -> None:
        self.frequencies = frequencies or {}

    def propose(self, ds: DiscoveryDataset, *, train: slice, seed: int = 0) -> list[CandidateModel]:
        from physical_agent.model_discovery.motifs import frequencies

        rng = np.random.default_rng(int(seed) + 19)
        freq = self.frequencies or frequencies()
        if ds.kind == "pde_field":
            field = ds.state_names()[0]
            used = _pde_names(ds, field)
            p = np.array([freq.get(n, 0.4) for n in used], dtype=float)
            p = np.clip(p, 0.05, 0.95)
            mask = rng.random(len(used)) < p
            if not mask.any():
                mask[int(np.argmax(p))] = True
            return [_pde_model_from_terms(ds, used, train=train, backend=self.name, threshold=0.05, mask=mask, field=field)]
        names = _ode_names(ds, 3)
        used = names
        p = np.array([freq.get(n, 0.35) for n in used], dtype=float)
        p = np.clip(p, 0.05, 0.95)
        mask = rng.random(len(used)) < p
        if not mask.any():
            mask[:] = True
        return [_ode_models_from_terms(ds, used, train=train, backend=self.name, threshold=0.05, mask=mask)]


BACKENDS: dict[str, type] = {
    "sparse_library": SparseLibrarySearch,
    "sindy": SparseLibrarySearch,
    "symbolic_regression": SymbolicRegression,
    "evolutionary": EvolutionarySearch,
    "beam": BeamSearch,
    "bayesian": BayesianModelSearch,
    "grammar": GrammarSearch,
    "program_synthesis": ProgramSynthesis,
    "weak_sindy": WeakSindySearch,
    "sindy_weak": WeakSindySearch,
    "learned_proposal": LearnedProposalSearch,
}


def get_backend(name: str) -> ModelSearchBackend:
    key = str(name).lower().replace("-", "_")
    if key not in BACKENDS:
        raise ValueError(f"unknown backend {name}; known: {sorted(BACKENDS)}")
    return BACKENDS[key]()


def _forward_select(theta: np.ndarray, y: np.ndarray, max_terms: int) -> np.ndarray:
    n = theta.shape[1]
    mask = np.zeros(n, dtype=bool)
    remaining = list(range(n))
    y = np.asarray(y, dtype=float).reshape(-1)
    for _ in range(min(int(max_terms), n)):
        best_i = None
        best_err = float("inf")
        for i in remaining:
            trial = mask.copy()
            trial[i] = True
            xi, *_ = np.linalg.lstsq(theta[:, trial], y, rcond=None)
            err = float(np.mean((theta[:, trial] @ xi - y) ** 2))
            if err < best_err:
                best_err = err
                best_i = i
        if best_i is None:
            break
        mask[best_i] = True
        remaining.remove(best_i)
    return mask


def _evolve_mask(
    theta: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    pop: int,
    generations: int,
) -> np.ndarray:
    n = theta.shape[1]
    y = np.asarray(y, dtype=float).reshape(-1)

    def residual(mask: np.ndarray) -> float:
        if not mask.any():
            return 1e9
        xi, *_ = np.linalg.lstsq(theta[:, mask], y, rcond=None)
        return float(np.mean((theta[:, mask] @ xi - y) ** 2)) + 0.002 * float(mask.sum())

    people = [rng.random(n) < 0.4 for _ in range(int(pop))]
    for i, p in enumerate(people):
        if not p.any():
            people[i][rng.integers(0, n)] = True
    for _ in range(int(generations)):
        scored = sorted(people, key=residual)
        elite = scored[: max(2, len(scored) // 3)]
        nxt = list(elite)
        while len(nxt) < len(people):
            a, b = elite[int(rng.integers(0, len(elite)))], elite[int(rng.integers(0, len(elite)))]
            child = np.where(rng.random(n) < 0.5, a, b)
            flip = rng.random(n) < 0.08
            child = np.logical_xor(child, flip)
            if not child.any():
                child[int(rng.integers(0, n))] = True
            nxt.append(child)
        people = nxt
    return min(people, key=residual)


def _beam_mask(theta: np.ndarray, y: np.ndarray, beam: int, depth: int) -> np.ndarray:
    n = theta.shape[1]
    y = np.asarray(y, dtype=float).reshape(-1)
    beams = [np.zeros(n, dtype=bool)]
    for _ in range(int(depth)):
        cand = []
        for mask in beams:
            for i in range(n):
                if mask[i]:
                    continue
                trial = mask.copy()
                trial[i] = True
                xi, *_ = np.linalg.lstsq(theta[:, trial], y, rcond=None)
                err = float(np.mean((theta[:, trial] @ xi - y) ** 2))
                cand.append((err, trial))
        cand.sort(key=lambda r: r[0])
        beams = [m for _, m in cand[: int(beam)]]
        if not beams:
            break
    return beams[0] if beams else np.ones(n, dtype=bool)
