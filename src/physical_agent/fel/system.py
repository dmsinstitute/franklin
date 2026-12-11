"""The system solve: assemble the elaborated equations and solve them.

Elaboration derives what a design implies — effort equalises across a junction,
flow sums to zero at it, and each component contributes its constitutive law.
Those equations existed for a while and nothing consumed them; every adapter
re-derived the topology it needed. This module is what consumes them.

The shape is deliberately domain-agnostic. A junction is a junction whether the
effort is a voltage, a temperature or a pressure, and writing the assembly once
over ``DOMAIN_VARIABLES`` means a thermal network and a resistor ladder are the
same solve. That is the property a multi-domain representation is *for*; a
per-domain solver would have been less code and would have thrown it away.

Two things this refuses to do:

*Guess at an underdetermined system.* Fewer equations than unknowns means the
design does not say enough — a floating node, a missing constitutive law, an
unreferenced port. Least-squares would return a number for it. The number would
be one of infinitely many and nothing would mark it as such, so instead the
solve reports the deficit and which unknowns are unconstrained.

*Silently linearise.* Nonlinear equations are solved by Newton from a declared
start, and a failure to converge is reported as a failure to converge, not as
the last iterate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .expr import Expression, ExpressionError, value_environment
from .model import DOMAIN_VARIABLES, Design, FelError, elaborate

#: Newton settings. Small on purpose: these systems are tens of unknowns, not
#: thousands, and a slow convergence is more likely a bad model than a hard one.
MAX_ITERATIONS = 60
CONVERGENCE = 1e-10
STEP = 1e-7


@dataclass
class SystemEquation:
    """One equation, in a form the assembler can differentiate."""

    label: str
    kind: str
    #: Linear equations carry terms directly; constitutive ones carry an
    #: expression that is evaluated and differentiated numerically.
    terms: dict[str, float] = field(default_factory=dict)
    constant: float = 0.0
    expression: Expression | None = None
    scope: str = ""
    basis: str = ""

    def residual(self, point: dict[str, float],
                 parameters: dict[str, float]) -> float:
        if self.expression is None:
            return sum(coefficient * point.get(name, 0.0)
                       for name, coefficient in self.terms.items()) \
                - self.constant
        environment = {**parameters, **point}
        if self.scope:
            # A component's own equation is written in its local names —
            # `a.voltage`, `resistance` — so the instance prefix is added here
            # rather than requiring every library component to know its own
            # instance name.
            environment.update({
                key.split(".", 1)[1]: value
                for key, value in point.items()
                if key.startswith(f"{self.scope}.")
            })
            environment.update({
                key.split(".", 1)[1]: value
                for key, value in parameters.items()
                if key.startswith(f"{self.scope}.")
            })
        comparison = self.expression.comparison()
        if comparison is None:
            raise FelError(
                f"the constitutive equation {self.expression.source!r} is not "
                "an equation; it needs an `=` so there is a residual to drive "
                "to zero"
            )
        left, operator, right = comparison
        if operator != "==":
            raise FelError(
                f"{self.expression.source!r} is a comparison, not an equation; "
                "a constitutive law must state equality"
            )
        return float(left.evaluate(environment)) - float(
            right.evaluate(environment))

    def variables(self) -> set[str]:
        if self.expression is None:
            return set(self.terms)
        names = self.expression.free_names()
        if self.scope:
            return {f"{self.scope}.{name}" if "." not in name
                    or name.split(".")[0] not in {self.scope} else name
                    for name in names}
        return names


@dataclass
class SystemModel:
    """The assembled system: unknowns, equations, and the knowns feeding it."""

    design: str
    unknowns: list[str] = field(default_factory=list)
    equations: list[SystemEquation] = field(default_factory=list)
    parameters: dict[str, float] = field(default_factory=dict)
    #: Values pinned by the caller — a ground node, a driven input.
    pinned: dict[str, float] = field(default_factory=dict)

    @property
    def free(self) -> list[str]:
        return [name for name in self.unknowns if name not in self.pinned]

    def determinacy(self) -> dict[str, Any]:
        """Whether the system says enough to have one answer.

        Pinning a variable *removes an unknown*; it does not add an equation.
        The distinction matters because network equations are structurally
        rank-deficient by one — the flow-conservation equations sum to zero
        identically, which is Kirchhoff's redundancy — so a raw count of
        equations against unknowns reads a correctly-posed circuit as
        over-constrained. Rank, not count, is what decides, and that is
        measured during the solve.
        """

        equations = len(self.equations)
        unknowns = len(self.free)
        appearing: set[str] = set()
        for equation in self.equations:
            appearing |= equation.variables()
        unconstrained = [name for name in self.free if name not in appearing]
        return {
            "equations": equations, "unknowns": unknowns,
            "pinned": sorted(self.pinned),
            "deficit": unknowns - equations,
            "unconstrained": sorted(unconstrained),
            # Too few equations can never be enough; too many may still be fine
            # if the surplus is redundant, which only rank can tell.
            "ok": equations >= unknowns and not unconstrained,
        }


def build_system(design: Design, *, pinned: dict[str, float] | None = None,
                 parameters: dict[str, float] | None = None) -> SystemModel:
    """Turn a design's elaboration into an assembled system."""

    result = elaborate(design)
    errors = [d for d in result["diagnostics"] if d["severity"] == "error"]
    if errors:
        raise FelError(
            "the design does not elaborate, so there is no system to solve: "
            + "; ".join(d["message"] for d in errors)
        )

    model = SystemModel(
        design=design.name,
        unknowns=[item["name"] for item in result["unknowns"]],
        parameters={**value_environment(design), **(parameters or {})},
        pinned=dict(pinned or {}),
    )

    for index, equation in enumerate(result["equations"]):
        if equation["kind"] == "constitutive":
            try:
                parsed = Expression.parse(equation["relation"].replace("=", "==")
                                          if "==" not in equation["relation"]
                                          else equation["relation"])
            except ExpressionError as error:
                raise FelError(
                    f"{equation['component']}'s equation "
                    f"{equation['relation']!r} does not parse: {error}"
                ) from error
            model.equations.append(SystemEquation(
                label=f"{equation['instance']}#{index}", kind="constitutive",
                expression=parsed, scope=equation["scope"],
                basis=equation["basis"]))
        else:
            model.equations.append(SystemEquation(
                label=f"{equation.get('connection') or equation.get('instance')}"
                      f"#{index}",
                kind=equation["kind"], terms=equation["terms"],
                constant=equation.get("constant", 0.0),
                basis=equation["basis"]))

    return model


def solve_system(design: Design, *, pinned: dict[str, float] | None = None,
                 parameters: dict[str, float] | None = None,
                 start: dict[str, float] | None = None) -> dict[str, Any]:
    """Solve the whole design at once, rather than one quantity at a time."""

    model = build_system(design, pinned=pinned, parameters=parameters)
    determinacy = model.determinacy()
    if not determinacy["ok"]:
        return {
            "ok": False, "design": design.name,
            "reason": _determinacy_reason(determinacy),
            "determinacy": determinacy,
            "note": (
                "an underdetermined system has infinitely many solutions and a "
                "least-squares fit would return one of them without saying so; "
                "the deficit is reported instead"
            ),
        }

    free = model.free
    point = {name: float((start or {}).get(name, 0.0)) for name in free}

    def residuals(values: dict[str, float]) -> list[float]:
        full = {**values, **model.pinned}
        return [equation.residual(full, model.parameters)
                for equation in model.equations]

    # Newton with a numerical Jacobian. The systems are small and the
    # constitutive laws arrive as user expressions, so an analytic derivative
    # would mean differentiating the expression tree — worth doing later, not
    # worth being wrong about now.
    converged = False
    norm = math.inf
    iterations = 0
    for iterations in range(1, MAX_ITERATIONS + 1):
        current = residuals(point)
        norm = max((abs(v) for v in current), default=0.0)
        if norm < CONVERGENCE:
            converged = True
            break

        jacobian: list[list[float]] = []
        for row_index in range(len(current)):
            jacobian.append([0.0] * len(free))
        for column, name in enumerate(free):
            shifted = dict(point)
            step = STEP * max(1.0, abs(point[name]))
            shifted[name] = point[name] + step
            perturbed = residuals(shifted)
            for row_index in range(len(current)):
                jacobian[row_index][column] = (
                    perturbed[row_index] - current[row_index]) / step

        try:
            delta = _solve_least_norm(jacobian, [-v for v in current])
        except FelError as error:
            return {"ok": False, "design": design.name, "reason": str(error),
                    "iterations": iterations, "residual": norm,
                    "determinacy": determinacy}
        for column, name in enumerate(free):
            point[name] += delta[column]

    solution = {**point, **model.pinned}
    if not converged:
        return {
            "ok": False, "design": design.name,
            "reason": (f"Newton did not converge in {MAX_ITERATIONS} "
                       f"iterations; the worst residual is still {norm:.3e}. "
                       "The last iterate is reported as `partial` and is not a "
                       "solution."),
            "partial": solution, "iterations": iterations, "residual": norm,
            "determinacy": determinacy,
        }

    return {
        "ok": True, "design": design.name,
        "solution": solution,
        "iterations": iterations,
        "residual": norm,
        "determinacy": determinacy,
        "by_domain": _group_by_domain(design, solution),
        "assurance": "simulated",
        "note": (
            "solved from the elaborated equations — the same junction laws and "
            "constitutive relations the design declares, with nothing "
            "re-derived per domain"
        ),
    }


def _determinacy_reason(determinacy: dict[str, Any]) -> str:
    parts = []
    deficit = determinacy["deficit"]
    if deficit > 0:
        parts.append(
            f"{deficit} more unknown(s) than equations: the design does not "
            "say enough to have a unique answer. A component with ports and no "
            "`equations` contributes unknowns and no physics, which is the "
            "usual cause."
        )
    elif deficit < 0:
        parts.append(
            f"{-deficit} more equation(s) than unknowns: the design is "
            "over-constrained, so either two constraints say the same thing or "
            "they disagree."
        )
    if determinacy["unconstrained"]:
        parts.append(
            "these unknowns appear in no equation at all: "
            + ", ".join(determinacy["unconstrained"][:8])
        )
    return " ".join(parts) or "the system is not square"


def _solve_least_norm(matrix: list[list[float]],
                      rhs: list[float]) -> list[float]:
    """Solve a possibly over-determined system, revealing its rank.

    Gaussian elimination with column pivoting, counting pivots. A surplus of
    equations is normal and benign when the surplus is redundant — the
    conservation equations of a network always are — so the test that matters
    is whether the rank reaches the number of unknowns, not whether the matrix
    is square. Rank short of that is genuine underdetermination and is refused.
    """

    rows = len(matrix)
    columns = len(matrix[0]) if matrix else 0
    work = [row[:] + [rhs[index]] for index, row in enumerate(matrix)]

    tolerance = 1e-10 * max(
        (abs(v) for row in matrix for v in row), default=1.0)
    pivot_row = 0
    pivot_columns: list[int] = []
    for column in range(columns):
        candidate = max(range(pivot_row, rows),
                        key=lambda r: abs(work[r][column]), default=None)
        if candidate is None or abs(work[candidate][column]) <= tolerance:
            continue
        work[pivot_row], work[candidate] = work[candidate], work[pivot_row]
        for row in range(rows):
            if row == pivot_row:
                continue
            factor = work[row][column] / work[pivot_row][column]
            if factor == 0.0:
                continue
            for k in range(column, columns + 1):
                work[row][k] -= factor * work[pivot_row][k]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == rows:
            break

    if len(pivot_columns) < columns:
        free_columns = [c for c in range(columns) if c not in pivot_columns]
        raise FelError(
            f"the system has rank {len(pivot_columns)} for {columns} unknowns; "
            f"{len(free_columns)} degree(s) of freedom are unconstrained. This "
            "is genuine underdetermination — a floating reference, or a "
            "component contributing ports without a constitutive law — not a "
            "numerical problem."
        )

    # Any rows left below the pivots must be consistent, or the equations
    # disagree with each other rather than merely repeating each other.
    for row in range(len(pivot_columns), rows):
        if abs(work[row][columns]) > 1e-6 * max(1.0, tolerance):
            raise FelError(
                f"the equations are inconsistent: residual "
                f"{work[row][columns]:.3e} remains in a row with no unknowns "
                "left. Two constraints contradict each other."
            )

    solution = [0.0] * columns
    for index, column in enumerate(pivot_columns):
        solution[column] = work[index][columns] / work[index][column]
    return solution


def _group_by_domain(design: Design,
                     solution: dict[str, float]) -> dict[str, Any]:
    """Present the answer the way an engineer reads it: per domain."""

    grouped: dict[str, dict[str, float]] = {}
    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for port in component.ports:
            effort, _, flow, _ = DOMAIN_VARIABLES[port.domain]
            table = grouped.setdefault(port.domain, {})
            for variable in (effort, flow):
                key = f"{instance.name}.{port.name}.{variable}"
                if key in solution:
                    table[key] = solution[key]
    return grouped
