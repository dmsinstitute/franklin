"""Typed expression trees and a composable equation grammar.

v0.1 uses the grammar as a *library generator* (terms the sparse
search can select). Trees are serializable so later backends can
mutate structure rather than only coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple["Expr | str | float", ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "args": [
                a.as_dict() if isinstance(a, Expr) else a for a in self.args
            ],
        }

    def name(self) -> str:
        if self.op == "var":
            return str(self.args[0])
        if self.op == "const":
            return "1"
        if self.op == "pow":
            base = _name(self.args[0])
            exp = self.args[1]
            return f"{base}^{exp}"
        if self.op == "call":
            fn = str(self.args[0])
            inner = ",".join(_name(a) for a in self.args[1:])
            return f"{fn}({inner})"
        if self.op in {"add", "mul"}:
            sep = "+" if self.op == "add" else "*"
            return sep.join(_name(a) for a in self.args)
        return f"{self.op}({','.join(_name(a) for a in self.args)})"


def _name(node: Expr | str | float) -> str:
    if isinstance(node, Expr):
        return node.name()
    return str(node)


ARITHMETIC = ("add", "sub", "mul", "div", "pow")
FUNCTIONS = ("exp", "log", "sin", "cos", "tanh", "sigmoid", "abs")
DIFF_OPS = ("gradient", "divergence", "laplacian", "curl")
INTEGRAL_OPS = ("local_integral", "nonlocal_kernel", "convolution")
TEMPORAL_OPS = ("delay", "history_integral", "moving_average")
STOCHASTIC_OPS = ("additive_noise", "multiplicative_noise")


def var(name: str) -> Expr:
    return Expr("var", (name,))


def const(value: float = 1.0) -> Expr:
    return Expr("const", (float(value),))


def laplacian(name: str) -> Expr:
    return Expr("call", ("laplacian", var(name)))


def polynomial_term_names(states: list[str], degree: int = 3) -> list[str]:
    """Grammar productions: 1 and monomials up to ``degree``."""
    from itertools import combinations_with_replacement

    names = ["1"]
    for deg in range(1, int(degree) + 1):
        for combo in combinations_with_replacement(states, deg):
            counts: dict[str, int] = {}
            for s in combo:
                counts[s] = counts.get(s, 0) + 1
            parts = []
            for s in states:
                n = counts.get(s, 0)
                if n == 1:
                    parts.append(s)
                elif n > 1:
                    parts.append(f"{s}^{n}")
            names.append("*".join(parts))
    # unique, stable
    seen: list[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return seen


def pde_term_names(field: str = "u", extras: tuple[str, ...] | list[str] = ()) -> list[str]:
    u = field
    names = [
        "1",
        u,
        f"{u}^2",
        f"{u}^3",
        f"laplacian({u})",
        f"{u}_x",
        f"{u}*{u}_x",
        f"{u}*laplacian({u})",
    ]
    for extra in extras:
        if extra and extra not in names:
            names.append(str(extra))
    return names


def neuroscience_term_names(states: list[str]) -> list[str]:
    names = polynomial_term_names(states, degree=3)
    if "u" in states:
        names.extend(["laplacian(u)", "x*laplacian(u)", "u^3"])
    if "u" in states and "W" in states:
        names.append("W*u")
    seen: list[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return seen
