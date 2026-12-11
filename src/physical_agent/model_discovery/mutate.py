"""Outer search mutations: add/drop terms, optional extra state."""

from __future__ import annotations

from physical_agent.model_discovery.types import CandidateModel, Equation, equation_latex


def drop_smallest_term(model: CandidateModel) -> CandidateModel | None:
    smallest = None
    which = None
    for i, eq in enumerate(model.equations):
        for name, coef in eq.terms.items():
            if smallest is None or abs(coef) < abs(smallest[1]):
                smallest = (name, coef)
                which = i
    if smallest is None or which is None or len(model.equations[which].terms) <= 1:
        return None
    eqs = []
    for i, eq in enumerate(model.equations):
        terms = dict(eq.terms)
        if i == which:
            terms.pop(smallest[0], None)
        eqs.append(Equation(eq.state, terms, equation_latex(eq.state, terms)))
    return CandidateModel(
        states=list(model.states),
        equations=eqs,
        kind=model.kind,
        backend=model.backend + "+mutate",
        assumptions=list(model.assumptions) + [f"dropped {smallest[0]}"],
    )


def add_cubic_self(model: CandidateModel) -> CandidateModel | None:
    """Classic mutation: du/dt += b u³ on the first state if missing."""
    eq = model.equations[0]
    cubic = f"{eq.state}^3"
    if cubic in eq.terms:
        return None
    terms = dict(eq.terms)
    terms[cubic] = 0.0
    new_eq = Equation(eq.state, terms, equation_latex(eq.state, terms))
    rest = [new_eq, *model.equations[1:]]
    return CandidateModel(
        states=list(model.states),
        equations=rest,
        kind=model.kind,
        backend=model.backend + "+cubic",
        assumptions=list(model.assumptions) + ["proposed cubic self-interaction"],
    )
