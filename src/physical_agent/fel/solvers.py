"""The solver adapter protocol, and the adapters Phase 1 and 2 call for.

Every adapter implements the same five stages the specification names:

``prepare``   build the solver's own input from the Core IR
``execute``   run it, capturing exactly what was run
``parse``     read the raw output into numbers
``validate``  decide whether the run is trustworthy *at all*
``evidence``  produce an :class:`~physical_agent.fel.model.EvidenceRef`

The split exists because of ``validate``. A solver that converges to the wrong
answer returns success; a mesh too coarse to resolve the stress concentration
returns a number with four significant figures. Separating validation from
parsing forces each adapter to say what would make its own result untrustworthy,
and an adapter that cannot answer that must downgrade its assurance rather than
report the number as if it were settled.

The assurance an adapter may claim is a property of the method, not of the run.
A Monte Carlo sweep cannot produce ``bounded`` however many samples it takes;
interval arithmetic cannot produce ``tested``. Each adapter declares its ceiling
in :attr:`SolverAdapter.max_assurance` and the runner refuses to record more.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from .interval import Interval
from .model import Assurance, Design, EvidenceRef, FelError, Value

# --------------------------------------------------------------------- #
# protocol
# --------------------------------------------------------------------- #


@dataclass
class SolveRequest:
    """What is being asked of a solver."""

    design: Design
    quantity: str
    inputs: dict[str, Value] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def digest(self) -> str:
        payload = {
            "design": self.design.content_sha256(),
            "quantity": self.quantity,
            "inputs": {k: v.model_dump(mode="json") for k, v in
                       sorted(self.inputs.items())},
            "options": self.options,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"),
                       default=_fingerprint).encode()
        ).hexdigest()


def _fingerprint(value: Any) -> str:
    """Render an option that JSON cannot, without collapsing distinct ones.

    Expressions arrive as callables. Hashing one by name would give two
    different lambdas — both called ``<lambda>`` — the same digest, which would
    make the provenance record claim two different solves were the same run.
    So the fingerprint is over the compiled code and its constants, which
    distinguishes ``x/2`` from ``x/3``.
    """

    code = getattr(value, "__code__", None)
    if code is not None:
        body = hashlib.sha256(
            code.co_code + repr(code.co_consts).encode()
            + repr(code.co_names).encode()
        ).hexdigest()[:16]
        return f"<callable {getattr(value, '__qualname__', '?')} {body}>"
    if callable(value):
        return f"<callable {type(value).__name__}>"
    return repr(value)


@dataclass
class SolveResult:
    """A solver's answer plus everything needed to disbelieve it."""

    adapter: str
    quantity: str
    ok: bool
    value: float | None = None
    interval: tuple[float, float] | None = None
    dimension: str = "1"
    assurance: Assurance = "unresolved"
    #: Why the result is or is not trustworthy. Never empty on a failed
    #: validation, and never empty when the assurance was downgraded.
    validation: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter, "quantity": self.quantity, "ok": self.ok,
            "value": self.value, "interval": list(self.interval) if self.interval
            else None,
            "dimension": self.dimension, "assurance": self.assurance,
            "validation": self.validation, "provenance": self.provenance,
            "reason": self.reason,
        }


@runtime_checkable
class SolverAdapter(Protocol):
    """Five stages, one ceiling on what the method can ever establish."""

    name: str
    max_assurance: Assurance

    def available(self) -> tuple[bool, str]: ...
    def prepare(self, request: SolveRequest) -> dict[str, Any]: ...
    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]: ...
    def parse(self, executed: dict[str, Any]) -> dict[str, Any]: ...
    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]: ...


class BaseAdapter:
    """Shared plumbing: run the five stages and build the evidence."""

    name = "base"
    max_assurance: Assurance = "simulated"
    #: Human sentence describing why this method cannot exceed its ceiling.
    ceiling_reason = ""

    def available(self) -> tuple[bool, str]:
        return (True, "")

    # subclasses implement prepare/execute/parse/validate

    def prepare(self, request: SolveRequest) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        return []

    # -- the run -------------------------------------------------------- #

    def solve(self, request: SolveRequest) -> SolveResult:
        ready, why = self.available()
        if not ready:
            return SolveResult(adapter=self.name, quantity=request.quantity,
                               ok=False, reason=why, assurance="unresolved")

        started = time.time()
        try:
            prepared = self.prepare(request)
            executed = self.execute(prepared)
            parsed = self.parse(executed)
        except FelError as exc:
            return SolveResult(adapter=self.name, quantity=request.quantity,
                               ok=False, reason=str(exc), assurance="unresolved")
        except Exception as exc:  # solver crash: a result, not a traceback
            return SolveResult(adapter=self.name, quantity=request.quantity,
                               ok=False, assurance="unresolved",
                               reason=f"{type(exc).__name__}: {exc}")

        checks = self.validate(parsed, request)
        fatal = [c for c in checks if c.get("severity") == "error"]
        downgrades = [c for c in checks if c.get("severity") == "downgrade"]

        assurance: Assurance = self.max_assurance
        if fatal:
            assurance = "unresolved"
        elif downgrades:
            assurance = min(
                (c.get("to", "assumed") for c in downgrades),
                key=lambda level: _RANK.get(level, 0),
            )  # type: ignore[assignment]

        return SolveResult(
            adapter=self.name,
            quantity=request.quantity,
            ok=not fatal,
            value=parsed.get("value"),
            interval=parsed.get("interval"),
            dimension=parsed.get("dimension", "1"),
            assurance=assurance,
            validation=checks,
            raw=parsed,
            provenance=self.provenance(request, prepared, time.time() - started),
            reason="; ".join(c["message"] for c in fatal),
        )

    def provenance(self, request: SolveRequest, prepared: dict[str, Any],
                   seconds: float) -> dict[str, Any]:
        """Enough to re-run this exact solve, or to notice you cannot.

        The specification calls for reproducible solver bundles. Reproducibility
        is a property of the record, so the record carries the tool version and
        the input digest rather than a promise that nothing moved.
        """

        return {
            "adapter": self.name,
            "adapter_version": getattr(self, "version", "1"),
            "request_sha256": request.digest(),
            "seconds": round(seconds, 4),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "max_assurance": self.max_assurance,
            "ceiling_reason": self.ceiling_reason,
        }

    def evidence(self, result: SolveResult, design: Design,
                 under: list[str] | None = None) -> EvidenceRef:
        """Package a result as evidence, citing the assumptions in force."""

        citations: dict[str, int] = {}
        for name in under or []:
            assumption = design.assumption(name)
            if assumption is None:
                raise FelError(
                    f"evidence cites assumption {name!r}, which the design does "
                    "not declare; an uncitable assumption cannot go stale and "
                    "so cannot be tracked"
                )
            citations[name] = assumption.revision
        detail = result.reason or "; ".join(
            c["message"] for c in result.validation) or ""
        return EvidenceRef(
            assurance=result.assurance, source=self.name, under=citations,
            detail=detail,
            content_sha256=hashlib.sha256(
                json.dumps(result.as_dict(), sort_keys=True,
                           default=str).encode()).hexdigest(),
        )


_RANK = {"unresolved": 0, "assumed": 1, "calibrated": 2, "simulated": 3,
         "tested": 4, "bounded": 5, "certified": 6, "proved": 7}


# --------------------------------------------------------------------- #
# 1. symbolic — closed-form manipulation
# --------------------------------------------------------------------- #


class SymbolicAdapter(BaseAdapter):
    """Closed-form evaluation of a declared expression.

    Claims ``proved`` only when the expression is exact arithmetic over exact
    inputs. The moment any input is an interval or a tolerance, the answer is
    about a range and the honest ceiling is ``bounded`` — which the interval
    adapter, not this one, is equipped to establish.
    """

    name = "symbolic"
    max_assurance: Assurance = "proved"
    ceiling_reason = (
        "exact arithmetic over exact inputs is a proof of the arithmetic, and "
        "nothing more — it says nothing about whether the formula models the "
        "physical situation"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        expression = request.options.get("expression")
        if not callable(expression):
            raise FelError(
                "the symbolic adapter needs `expression`, a callable over the "
                "named inputs"
            )
        inexact = [name for name, value in request.inputs.items()
                   if value.kind != "exact"]
        return {"expression": expression,
                "values": {k: v.si_value for k, v in request.inputs.items()},
                "dimension": request.options.get("dimension", "1"),
                "inexact": inexact}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        return {**prepared, "result": prepared["expression"](prepared["values"])}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        return {"value": float(executed["result"]),
                "dimension": executed["dimension"],
                "inexact": executed["inexact"]}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        if not math.isfinite(parsed["value"]):
            checks.append({"severity": "error", "check": "finite",
                           "message": "the expression evaluated to a "
                                      "non-finite number"})
        if parsed["inexact"]:
            checks.append({
                "severity": "downgrade", "to": "simulated", "check": "exactness",
                "message": (
                    f"inputs {sorted(parsed['inexact'])} are not exact, so this "
                    "is a nominal-point evaluation, not a statement about the "
                    "range; run the interval adapter for a bound"
                ),
            })
        return checks


# --------------------------------------------------------------------- #
# 2. interval — worst-case enclosure
# --------------------------------------------------------------------- #


class IntervalAdapter(BaseAdapter):
    """Guaranteed enclosure via affine arithmetic. The source of ``bounded``."""

    name = "interval"
    max_assurance: Assurance = "bounded"
    ceiling_reason = (
        "an enclosure bounds the model's output over the declared input ranges; "
        "it cannot bound error in the model itself"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        expression = request.options.get("expression")
        if not callable(expression):
            raise FelError("the interval adapter needs `expression`")
        lifted: dict[str, Interval] = {}
        for name, value in request.inputs.items():
            lifted[name] = Interval.from_value(value, name)
        return {"expression": expression, "lifted": lifted,
                "dimension": request.options.get("dimension", "1")}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        return {**prepared, "result": prepared["expression"](prepared["lifted"])}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        result: Interval = executed["result"]
        report = result.report()
        return {"value": result.centre, "interval": result.bounds,
                "dimension": result.dimension or executed["dimension"],
                "sensitivity": report["sensitivity"], "sound": report["sound"],
                "width": report["width"]}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        if not parsed["sound"]:
            checks.append({
                "severity": "error", "check": "soundness",
                "message": "the nonlinear remainder is unbounded, so the "
                           "enclosure encloses nothing",
            })
        # A bound wider than the value it bounds is arithmetically correct and
        # practically useless; saying so is cheaper than a design review.
        centre = abs(parsed["value"])
        if centre > 0 and parsed["width"] > 2.0 * centre:
            worst = parsed["sensitivity"][0] if parsed["sensitivity"] else None
            checks.append({
                "severity": "downgrade", "to": "assumed", "check": "tightness",
                "message": (
                    f"the enclosure is wider than ±100% of its centre"
                    + (f"; {worst['input']} contributes {worst['share']:.0%}"
                       if worst else "")
                    + " — sound but too loose to decide anything"
                ),
            })
        return checks


# --------------------------------------------------------------------- #
# 3. SMT — decide a constraint system
# --------------------------------------------------------------------- #


class SmtAdapter(BaseAdapter):
    """Decide satisfiability of linear real constraints.

    Uses ``z3`` when it is installed; otherwise falls back to an exact rational
    Fourier–Motzkin elimination, which is complete for the conjunctions of
    linear inequalities that requirement checking actually produces. The
    fallback is exact — it uses :class:`fractions.Fraction` — so a proof from
    it is a proof, not a floating-point opinion.
    """

    name = "smt"
    max_assurance: Assurance = "proved"
    ceiling_reason = (
        "decides the constraint system as written; whether that system captures "
        "the engineering claim is outside what any decision procedure can see"
    )

    def available(self) -> tuple[bool, str]:
        return (True, "")

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        constraints = request.options.get("constraints")
        if not constraints:
            raise FelError(
                "the SMT adapter needs `constraints`: a list of "
                "(coefficients, operator, bound) with coefficients keyed by "
                "variable name"
            )
        return {"constraints": constraints,
                "variables": sorted({
                    name for coefficients, _, _ in constraints
                    for name in coefficients
                })}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        try:
            import z3  # type: ignore
        except ImportError:
            return {**prepared, "engine": "fourier-motzkin",
                    "satisfiable": _fourier_motzkin(prepared["constraints"],
                                                    prepared["variables"])}
        solver = z3.Solver()
        symbols = {name: z3.Real(name) for name in prepared["variables"]}
        for coefficients, operator, bound in prepared["constraints"]:
            left = z3.Sum([symbols[n] * c for n, c in coefficients.items()])
            solver.add({"<=": left <= bound, ">=": left >= bound,
                        "==": left == bound, "<": left < bound,
                        ">": left > bound}[operator])
        outcome = solver.check()
        return {**prepared, "engine": "z3",
                "satisfiable": outcome == z3.sat,
                "model": str(solver.model()) if outcome == z3.sat else ""}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        return {"value": 1.0 if executed["satisfiable"] else 0.0,
                "dimension": "1", "engine": executed["engine"],
                "satisfiable": executed["satisfiable"],
                "model": executed.get("model", "")}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        expected = request.options.get("expect_unsat", False)
        if expected and parsed["satisfiable"]:
            return [{"severity": "error", "check": "unsat",
                     "message": ("the negated requirement is satisfiable, so "
                                 "the requirement does not hold: "
                                 + (parsed["model"] or "counterexample found"))}]
        return []


def _fourier_motzkin(constraints: list[tuple[dict[str, float], str, float]],
                     variables: list[str]) -> bool:
    """Exact satisfiability for conjunctions of linear inequalities."""

    from fractions import Fraction

    # Normalise everything to `Σ c_i x_i <= b`.
    rows: list[tuple[dict[str, Fraction], Fraction]] = []
    for coefficients, operator, bound in constraints:
        exact = {k: Fraction(str(v)) for k, v in coefficients.items()}
        limit = Fraction(str(bound))
        if operator in {"<=", "<"}:
            rows.append((exact, limit))
        elif operator in {">=", ">"}:
            rows.append(({k: -v for k, v in exact.items()}, -limit))
        elif operator == "==":
            rows.append((exact, limit))
            rows.append(({k: -v for k, v in exact.items()}, -limit))

    remaining = list(variables)
    while remaining:
        variable = remaining.pop()
        upper, lower, free = [], [], []
        for coefficients, limit in rows:
            factor = coefficients.get(variable, Fraction(0))
            if factor == 0:
                free.append((coefficients, limit))
            elif factor > 0:
                upper.append(({k: v / factor for k, v in coefficients.items()},
                              limit / factor))
            else:
                lower.append(({k: v / -factor for k, v in coefficients.items()},
                              limit / -factor))
        combined = list(free)
        for upper_row, upper_limit in upper:
            for lower_row, lower_limit in lower:
                merged: dict[str, Fraction] = {}
                for key in set(upper_row) | set(lower_row):
                    value = upper_row.get(key, Fraction(0)) + \
                            lower_row.get(key, Fraction(0))
                    if value != 0:
                        merged[key] = value
                merged.pop(variable, None)
                combined.append((merged, upper_limit + lower_limit))
        rows = combined

    # Every variable eliminated: satisfiable iff no `0 <= negative` survives.
    return all(limit >= 0 for coefficients, limit in rows if not coefficients)


# --------------------------------------------------------------------- #
# 4. circuit — steady-state linear network
# --------------------------------------------------------------------- #


class CircuitAdapter(BaseAdapter):
    """Modified nodal analysis over the design's electrical connections.

    Reads the topology out of the Core IR rather than taking a separate netlist,
    which is the point: the connections that elaboration already checked for
    domain compatibility are the same ones that become the conductance matrix.
    """

    name = "circuit"
    max_assurance: Assurance = "simulated"
    ceiling_reason = (
        "linear steady state; says nothing about switching, saturation or "
        "temperature drift"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        design = request.design
        nodes: dict[str, int] = {}
        elements: list[dict[str, Any]] = []

        def node_of(endpoint: str) -> int:
            for connection in design.connections:
                if endpoint in connection.endpoints:
                    key = connection.name
                    break
            else:
                key = endpoint
            if key not in nodes:
                nodes[key] = len(nodes)
            return nodes[key]

        ground = request.options.get("ground", "")
        for instance in design.instances:
            component = design.component(instance.component)
            if component is None:
                continue
            electrical = [p for p in component.ports if p.domain == "electrical"]
            if len(electrical) != 2:
                continue
            parameters = {p.name: p for p in component.parameters}
            bound = instance.bindings
            def value_of(name: str) -> float | None:
                if name in bound:
                    return bound[name].si_value
                parameter = parameters.get(name)
                return parameter.value.si_value if parameter and parameter.value \
                    else None

            a = node_of(f"{instance.name}.{electrical[0].name}")
            b = node_of(f"{instance.name}.{electrical[1].name}")
            resistance = value_of("resistance")
            source = value_of("voltage")
            if resistance is not None:
                if resistance <= 0:
                    raise FelError(
                        f"{instance.name}.resistance is {resistance}; a "
                        "non-positive resistance has no steady state"
                    )
                elements.append({"kind": "resistor", "a": a, "b": b,
                                 "value": resistance, "name": instance.name})
            elif source is not None:
                elements.append({"kind": "vsource", "a": a, "b": b,
                                 "value": source, "name": instance.name})
        if not elements:
            raise FelError(
                "no two-terminal electrical elements found; a component "
                "participates if it has exactly two electrical ports and a "
                "`resistance` or `voltage` parameter"
            )
        return {"nodes": nodes, "elements": elements,
                "ground": nodes.get(ground, 0),
                "quantity": request.quantity}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        node_count = len(prepared["nodes"])
        sources = [e for e in prepared["elements"] if e["kind"] == "vsource"]
        size = node_count + len(sources)
        matrix = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size

        for element in prepared["elements"]:
            if element["kind"] != "resistor":
                continue
            conductance = 1.0 / element["value"]
            a, b = element["a"], element["b"]
            matrix[a][a] += conductance
            matrix[b][b] += conductance
            matrix[a][b] -= conductance
            matrix[b][a] -= conductance

        for index, element in enumerate(sources):
            row = node_count + index
            a, b = element["a"], element["b"]
            matrix[row][a] += 1.0
            matrix[row][b] -= 1.0
            matrix[a][row] += 1.0
            matrix[b][row] -= 1.0
            rhs[row] = element["value"]

        ground = prepared["ground"]
        matrix[ground] = [1.0 if i == ground else 0.0 for i in range(size)]
        rhs[ground] = 0.0

        solution = _solve_dense(matrix, rhs)
        return {**prepared, "solution": solution, "node_count": node_count,
                "sources": sources, "matrix": matrix, "rhs": rhs}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        nodes = executed["nodes"]
        solution = executed["solution"]
        voltages = {name: solution[index] for name, index in nodes.items()}
        currents = {
            element["name"]: (solution[element["a"]] - solution[element["b"]])
            / element["value"]
            for element in executed["elements"] if element["kind"] == "resistor"
        }
        for index, element in enumerate(executed["sources"]):
            currents[element["name"]] = -solution[executed["node_count"] + index]

        quantity = executed["quantity"]
        value, dimension = None, "1"
        if quantity in currents:
            value, dimension = currents[quantity], "Current"
        elif quantity in voltages:
            value, dimension = voltages[quantity], "Voltage"
        return {"value": value, "dimension": dimension, "voltages": voltages,
                "currents": currents,
                "residual": _residual(executed["matrix"], solution,
                                      executed["rhs"])}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        if parsed["value"] is None:
            checks.append({
                "severity": "error", "check": "quantity",
                "message": (f"{request.quantity!r} is neither a node nor an "
                            f"element; solved nodes are "
                            f"{sorted(parsed['voltages'])} and elements "
                            f"{sorted(parsed['currents'])}"),
            })
        # Kirchhoff is checked against the assembled system, not assumed from
        # the fact that a linear solve returned.
        if parsed["residual"] > 1e-9:
            checks.append({
                "severity": "error", "check": "kirchhoff",
                "message": (f"nodal residual {parsed['residual']:.3e} — the "
                            "solution does not satisfy the network it came from"),
            })
        return checks


def _solve_dense(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting. Small systems, no numpy."""

    size = len(rhs)
    work = [row[:] + [rhs[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot][column]) < 1e-14:
            raise FelError(
                f"the network matrix is singular at column {column}; a node is "
                "floating or a loop of ideal sources was declared"
            )
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column] / work[column][column]
            if factor == 0.0:
                continue
            for k in range(column, size + 1):
                work[row][k] -= factor * work[column][k]
    return [work[i][size] / work[i][i] for i in range(size)]


def _residual(matrix: list[list[float]], solution: list[float],
              rhs: list[float]) -> float:
    worst = 0.0
    for index, row in enumerate(matrix):
        total = sum(row[k] * solution[k] for k in range(len(solution)))
        worst = max(worst, abs(total - rhs[index]))
    return worst


# --------------------------------------------------------------------- #
# 5. rigid body — statics and equilibrium
# --------------------------------------------------------------------- #


class RigidBodyAdapter(BaseAdapter):
    """Static equilibrium of a planar body under declared loads.

    Checks the equilibrium it solved rather than trusting the solve, and refuses
    an underdetermined support arrangement instead of returning one of the
    infinitely many answers.
    """

    name = "rigid_body"
    max_assurance: Assurance = "simulated"
    ceiling_reason = (
        "rigid statics; no deflection, no dynamics, and no contact compliance"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        loads = request.options.get("loads") or []
        supports = request.options.get("supports") or []
        if not supports:
            raise FelError("static equilibrium needs at least one support")
        unknowns = sum(2 if s.get("kind") == "pin" else 1 for s in supports)
        return {"loads": loads, "supports": supports, "unknowns": unknowns}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        supports, loads = prepared["supports"], prepared["loads"]
        columns: list[tuple[str, str]] = []
        for support in supports:
            if support.get("kind") == "pin":
                columns.append((support["name"], "x"))
            columns.append((support["name"], "y"))

        rows: list[list[float]] = [[], [], []]
        for name, axis in columns:
            support = next(s for s in supports if s["name"] == name)
            rows[0].append(1.0 if axis == "x" else 0.0)
            rows[1].append(1.0 if axis == "y" else 0.0)
            # Moment about the origin: x·Fy − y·Fx.
            rows[2].append(support["position_m"][0] if axis == "y"
                           else -support["position_m"][1])

        rhs = [
            -sum(load["force_n"][0] for load in loads),
            -sum(load["force_n"][1] for load in loads),
            -sum(load["position_m"][0] * load["force_n"][1]
                 - load["position_m"][1] * load["force_n"][0] for load in loads),
        ]
        return {**prepared, "columns": columns, "rows": rows, "rhs": rhs}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        rows, rhs, columns = executed["rows"], executed["rhs"], executed["columns"]
        if len(columns) != 3:
            return {"value": None, "dimension": "Force",
                    "determinacy": len(columns) - 3, "reactions": {}}
        solution = _solve_dense(rows, rhs)
        reactions = {f"{name}_{axis}": solution[index]
                     for index, (name, axis) in enumerate(columns)}
        return {"value": max((abs(v) for v in reactions.values()), default=0.0),
                "dimension": "Force", "reactions": reactions, "determinacy": 0,
                "residual": _residual(rows, solution, rhs)}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        determinacy = parsed["determinacy"]
        if determinacy > 0:
            return [{"severity": "error", "check": "determinacy",
                     "message": (f"statically indeterminate to degree "
                                 f"{determinacy}; rigid statics has no unique "
                                 "answer here — the structural adapter, which "
                                 "models stiffness, does")}]
        if determinacy < 0:
            return [{"severity": "error", "check": "determinacy",
                     "message": (f"a mechanism: {-determinacy} degrees of "
                                 "freedom are unrestrained, so there is no "
                                 "equilibrium to find")}]
        if parsed.get("residual", 0.0) > 1e-7:
            return [{"severity": "error", "check": "equilibrium",
                     "message": f"equilibrium residual {parsed['residual']:.3e}"}]
        return []


# --------------------------------------------------------------------- #
# 6. structural — CalculiX on real geometry
# --------------------------------------------------------------------- #


class StructuralAdapter(BaseAdapter):
    """Finite-element stress and modal analysis, via Franklin's CalculiX deck.

    Downgrades on a mesh that has not been shown to be converged. A single-mesh
    FEA result is a number from one discretisation, and reporting it as if the
    discretisation did not matter is the most common way an FEA number misleads.
    """

    name = "structural"
    max_assurance: Assurance = "simulated"
    version = "calculix"
    ceiling_reason = (
        "a converged FE solution bounds the discretised model, not the part; "
        "material scatter and as-built geometry are outside it"
    )

    def available(self) -> tuple[bool, str]:
        if shutil.which("ccx") is None:
            return (False, "CalculiX (`ccx`) is not on PATH; "
                           "`apt install calculix-ccx` provides it")
        return (True, "")

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        from ..adapters import calculix_deck

        part = request.options.get("part")
        if part is None:
            raise FelError("the structural adapter needs `part` geometry")
        return {"module": calculix_deck, "part": part,
                "load_n": request.options.get("load_n", 0.0),
                "material": request.options.get("material", {}),
                "mesh_sizes": request.options.get(
                    "mesh_sizes_m", [0.004, 0.002]),
                "quantity": request.quantity}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        module = prepared["module"]
        runs = []
        for size in prepared["mesh_sizes"]:
            runs.append(module.solve_part(
                prepared["part"], load_n=prepared["load_n"],
                material=prepared["material"], mesh_size_m=size))
        return {**prepared, "runs": runs}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        runs = executed["runs"]
        key = executed["quantity"]
        if key not in runs[-1]:
            key = "tip_deflection_m"
        if key not in runs[-1]:
            raise FelError(
                f"the CalculiX deck returned no {executed['quantity']!r} and no "
                f"{key!r}; it returned {sorted(runs[-1])}"
            )
        series = [float(run[key]) for run in runs]
        return {"value": series[-1], "dimension": "1", "series": series,
                "mesh_sizes": executed["mesh_sizes"], "runs": runs}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        series = parsed["series"]
        if len(series) < 2:
            return [{"severity": "downgrade", "to": "assumed",
                     "check": "convergence",
                     "message": ("one mesh only; nothing here shows the answer "
                                 "is a property of the part rather than of the "
                                 "discretisation")}]
        finest, previous = series[-1], series[-2]
        if finest == 0.0:
            return [{"severity": "error", "check": "nonzero",
                     "message": "the finest mesh reports exactly zero"}]
        change = abs(finest - previous) / abs(finest)
        tolerance = request.options.get("convergence_tolerance", 0.05)
        if change > tolerance:
            return [{"severity": "downgrade", "to": "assumed",
                     "check": "convergence",
                     "message": (f"refining the mesh moved the answer "
                                 f"{change:.1%} (> {tolerance:.0%}); it has not "
                                 "converged, so the last digit is the mesh's, "
                                 "not the part's")}]
        return [{"severity": "info", "check": "convergence",
                 "message": f"mesh refinement changed the answer {change:.2%}"}]


# --------------------------------------------------------------------- #
# 7. thermal — lumped network, transient and steady
# --------------------------------------------------------------------- #


class ThermalAdapter(BaseAdapter):
    """Lumped-capacitance thermal network with a duty cycle.

    Reuses Franklin's actuator thermal model, including its runaway ceiling:
    an unbounded exponential is real physics and a useless number, so the run
    reports that it diverged rather than a temperature with thirty digits.
    """

    name = "thermal"
    max_assurance: Assurance = "simulated"
    ceiling_reason = (
        "lumped capacitance assumes a uniform node temperature; it cannot see "
        "a hot spot smaller than a node"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        from ..hardware import actuator_thermal

        return {"module": actuator_thermal, "options": request.options,
                "quantity": request.quantity}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        module, options = prepared["module"], prepared["options"]
        model = module.ThermalModel(**options["model"])
        return {**prepared, "result": module.simulate_duty_cycle(
            model, **options["duty"])}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        result = executed["result"]
        key = executed["quantity"]
        return {"value": float(result.get(key, result.get("peak_winding_c", 0.0))),
                "dimension": "Temperature", "result": result}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        result = parsed["result"]
        if result.get("thermal_runaway"):
            return [{"severity": "error", "check": "runaway",
                     "message": (f"thermal runaway at "
                                 f"{result.get('runaway_at_s', 0):.1f} s; the "
                                 "duty cycle has no steady state, so a peak "
                                 "temperature is not a meaningful answer")}]
        return []


# --------------------------------------------------------------------- #
# 8. acoustic — linear propagation and focusing
# --------------------------------------------------------------------- #


class AcousticAdapter(BaseAdapter):
    """Focused-field pressure from a circular aperture, linear regime only.

    Refuses to report a focal pressure once the mechanical index says the field
    is nonlinear, because the linear formula's answer there is not conservative
    — it *understates* the peak, which is the wrong direction for a safety
    argument.
    """

    name = "acoustic"
    max_assurance: Assurance = "simulated"
    ceiling_reason = (
        "linear propagation in a homogeneous medium; no harmonics, no "
        "aberration, no standing waves"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        options = request.options
        for key in ("frequency_hz", "aperture_m", "focal_length_m",
                    "surface_pressure_pa"):
            if key not in options:
                raise FelError(f"the acoustic adapter needs {key!r}")
        return {**options,
                "density_kg_m3": options.get("density_kg_m3", 1000.0),
                "speed_m_s": options.get("speed_m_s", 1540.0),
                "attenuation_db_cm_mhz": options.get(
                    "attenuation_db_cm_mhz", 0.5),
                "quantity": request.quantity}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        frequency = prepared["frequency_hz"]
        radius = prepared["aperture_m"] / 2.0
        focal = prepared["focal_length_m"]
        wavelength = prepared["speed_m_s"] / frequency

        # On-axis focal gain of a spherically focused circular aperture.
        gain = math.pi * radius ** 2 / (wavelength * focal)
        attenuation_db = (prepared["attenuation_db_cm_mhz"]
                          * (focal * 100.0) * (frequency / 1e6))
        transmission = 10.0 ** (-attenuation_db / 20.0)
        pressure = prepared["surface_pressure_pa"] * gain * transmission

        impedance = prepared["density_kg_m3"] * prepared["speed_m_s"]
        intensity = pressure ** 2 / (2.0 * impedance)
        mechanical_index = (pressure / 1e6) / math.sqrt(frequency / 1e6)
        return {**prepared, "focal_pressure_pa": pressure, "gain": gain,
                "intensity_w_m2": intensity,
                "mechanical_index": mechanical_index,
                "transmission": transmission, "wavelength_m": wavelength,
                "focal_width_m": 1.02 * wavelength * focal / (2.0 * radius)}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        key = executed["quantity"]
        mapping = {
            "focal_pressure": ("focal_pressure_pa", "Pressure"),
            "intensity": ("intensity_w_m2", "Intensity"),
            "mechanical_index": ("mechanical_index", "1"),
            "focal_width": ("focal_width_m", "Length"),
        }
        field_name, dimension = mapping.get(key, ("focal_pressure_pa", "Pressure"))
        return {"value": executed[field_name], "dimension": dimension,
                "field": executed}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        field = parsed["field"]
        checks: list[dict[str, Any]] = []
        if field["mechanical_index"] > 1.9:
            checks.append({
                "severity": "error", "check": "linearity",
                "message": (f"mechanical index {field['mechanical_index']:.2f} "
                            "exceeds 1.9; propagation is nonlinear and the "
                            "linear model understates the peak, which is the "
                            "wrong direction for a safety bound"),
            })
        # The far-field formula needs the focus beyond the natural focus.
        rayleigh = (math.pi * (field["aperture_m"] / 2.0) ** 2
                    / field["wavelength_m"])
        if field["focal_length_m"] < rayleigh * 0.5:
            checks.append({
                "severity": "downgrade", "to": "assumed", "check": "near_field",
                "message": (f"the focus at {field['focal_length_m'] * 1000:.1f} "
                            f"mm sits inside the near field "
                            f"(Rayleigh distance {rayleigh * 1000:.1f} mm); the "
                            "on-axis gain formula does not hold there"),
            })
        return checks


# --------------------------------------------------------------------- #
# 9. monte carlo — population statistics, never a bound
# --------------------------------------------------------------------- #


class MonteCarloAdapter(BaseAdapter):
    """Sampled statistics over declared distributions.

    Its ceiling is ``simulated`` and it stays there no matter how many samples
    are taken. Ten million samples of a normal still say nothing about the tail
    beyond where they landed, and the specification's whole reason for
    separating distributions from intervals is that this distinction keeps
    getting lost.
    """

    name = "monte_carlo"
    max_assurance: Assurance = "simulated"
    ceiling_reason = (
        "sampling estimates a population; no sample count converts that into a "
        "statement about every instance, which is what a bound claims"
    )

    def prepare(self, request: SolveRequest) -> dict[str, Any]:
        expression = request.options.get("expression")
        if not callable(expression):
            raise FelError("the Monte Carlo adapter needs `expression`")
        return {"expression": expression, "inputs": request.inputs,
                "samples": int(request.options.get("samples", 20000)),
                "seed": int(request.options.get("seed", 20260731)),
                "quantile": float(request.options.get("quantile", 0.999)),
                "dimension": request.options.get("dimension", "1")}

    def execute(self, prepared: dict[str, Any]) -> dict[str, Any]:
        import random

        rng = random.Random(prepared["seed"])
        draws: list[float] = []
        for _ in range(prepared["samples"]):
            sample = {name: _draw(rng, value)
                      for name, value in prepared["inputs"].items()}
            draws.append(float(prepared["expression"](sample)))
        draws.sort()
        return {**prepared, "draws": draws}

    def parse(self, executed: dict[str, Any]) -> dict[str, Any]:
        draws = executed["draws"]
        count = len(draws)
        mean = sum(draws) / count
        variance = sum((d - mean) ** 2 for d in draws) / max(count - 1, 1)
        index = min(count - 1, int(executed["quantile"] * count))
        return {"value": mean, "dimension": executed["dimension"],
                "sigma": math.sqrt(variance), "quantile_value": draws[index],
                "quantile": executed["quantile"], "samples": count,
                "min": draws[0], "max": draws[-1],
                "interval": (draws[0], draws[-1])}

    def validate(self, parsed: dict[str, Any],
                 request: SolveRequest) -> list[dict[str, Any]]:
        # The standard error of the reported quantile, so a caller can see when
        # the tail estimate is noise.
        tail = 1.0 - parsed["quantile"]
        expected_in_tail = tail * parsed["samples"]
        checks = [{
            "severity": "info", "check": "sampling",
            "message": (f"the p{parsed['quantile'] * 100:g} figure rests on "
                        f"~{expected_in_tail:.0f} samples; it is an estimate of "
                        "a quantile, not a bound on the worst case"),
        }]
        if expected_in_tail < 30:
            checks.append({
                "severity": "downgrade", "to": "assumed", "check": "tail",
                "message": (f"only ~{expected_in_tail:.0f} samples fall beyond "
                            f"p{parsed['quantile'] * 100:g}; that tail estimate "
                            "is noise"),
            })
        return checks


def _draw(rng: Any, value: Value) -> float:
    if value.kind == "exact" or value.kind == "calibrated":
        return value.si_value
    if value.kind == "tolerance":
        half = abs(value.plus_minus or 0.0)
        return rng.uniform(value.si_value - half, value.si_value + half)
    if value.kind in {"interval", "constrained"}:
        low, high = value.bounds_si()
        return rng.uniform(low, high)
    if value.kind == "distribution":
        parameters = value.parameters
        name = value.distribution.lower()
        if name in {"normal", "gaussian"}:
            return rng.gauss(parameters.get("p0", value.si_value),
                             parameters.get("p1", 0.0))
        if name == "uniform":
            return rng.uniform(parameters.get("p0", 0.0),
                               parameters.get("p1", 0.0))
        if name in {"lognormal", "log_normal"}:
            return math.exp(rng.gauss(math.log(max(parameters.get("p0", 1.0),
                                                   1e-300)),
                                      parameters.get("p1", 0.0)))
        if name == "weibull":
            return rng.weibullvariate(parameters.get("p0", 1.0),
                                      parameters.get("p1", 1.0))
        raise FelError(f"unknown distribution {value.distribution!r}")
    raise FelError(f"cannot sample a {value.kind!r} value")


# --------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------- #


ADAPTERS: dict[str, Callable[[], BaseAdapter]] = {
    "symbolic": SymbolicAdapter,
    "interval": IntervalAdapter,
    "smt": SmtAdapter,
    "circuit": CircuitAdapter,
    "rigid_body": RigidBodyAdapter,
    "structural": StructuralAdapter,
    "thermal": ThermalAdapter,
    "acoustic": AcousticAdapter,
    "monte_carlo": MonteCarloAdapter,
}


def get_adapter(name: str) -> BaseAdapter:
    factory = ADAPTERS.get(name)
    if factory is None:
        raise FelError(
            f"no adapter named {name!r}; available: {sorted(ADAPTERS)}"
        )
    return factory()


def list_adapters() -> list[dict[str, Any]]:
    rows = []
    for name, factory in sorted(ADAPTERS.items()):
        adapter = factory()
        ready, why = adapter.available()
        rows.append({
            "name": name, "available": ready, "unavailable_reason": why,
            "max_assurance": adapter.max_assurance,
            "ceiling_reason": adapter.ceiling_reason,
        })
    return rows


def solve(adapter_name: str, request: SolveRequest) -> SolveResult:
    return get_adapter(adapter_name).solve(request)
