"""Expressions: the thing that turns a requirement from a label into a claim.

Until now a requirement statement was a string, split on ``<=`` to find a bound.
The subject on the left — ``winding_temperature`` — was bound to nothing. Nothing
could re-evaluate it, notice that a parameter change invalidated it, or express
a ratio like ``stress / yield <= 1/1.5``.

This module gives FEL a real expression language with three properties that
matter more than expressiveness:

*References resolve.* ``m.torque_constant`` names an instance parameter, and
:meth:`Expression.free_names` reports every such reference. That is what lets a
requirement know which parts of the design it depends on, which is in turn what
lets a change invalidate exactly the requirements it touched and no others.

*Dimensions are checked structurally.* ``stress / yield`` is dimensionless and
``stress - yield`` is a pressure; adding a pressure to a dimensionless number is
refused at elaboration rather than producing a plausible number. The check runs
on the expression tree, so it works before any value is known.

*Evaluation is uniform over kinds.* The same tree evaluates over floats, over
:class:`~physical_agent.fel.interval.Interval` for a worst-case bound, and over
sampled values for a distribution. One expression, three assurance levels,
chosen by which environment it is handed — rather than three transcriptions of
the same formula that can drift apart.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .interval import Interval
from .model import FelError, Value
from .units import Dimension, NAMED_DIMENSIONS, Quantity, UnitError, dimension_of

#: Functions an expression may call, and how each transforms a dimension.
#: Most require a dimensionless argument — the logarithm of a pressure is not a
#: quantity — and the table is where that is enforced rather than in the parser.
_FUNCTIONS: dict[str, tuple[Callable[[Any], Any], str]] = {
    "sqrt": (lambda v: v.sqrt() if isinstance(v, Interval) else math.sqrt(v),
             "half"),
    "abs": (abs, "same"),
    "log": (lambda v: math.log(_scalar(v, "log")), "dimensionless"),
    "log10": (lambda v: math.log10(_scalar(v, "log10")), "dimensionless"),
    "exp": (lambda v: math.exp(_scalar(v, "exp")), "dimensionless"),
    "sin": (lambda v: math.sin(_scalar(v, "sin")), "dimensionless"),
    "cos": (lambda v: math.cos(_scalar(v, "cos")), "dimensionless"),
    "tan": (lambda v: math.tan(_scalar(v, "tan")), "dimensionless"),
    "atan": (lambda v: math.atan(_scalar(v, "atan")), "dimensionless"),
}

_COMPARATORS = {
    ast.LtE: "<=", ast.Lt: "<", ast.GtE: ">=", ast.Gt: ">", ast.Eq: "==",
}


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, Interval):
        raise FelError(
            f"{name}() of an interval is not supported; a transcendental of a "
            "range needs its own enclosure rule and guessing one would produce "
            "a bound that is not sound"
        )
    return float(value)


class ExpressionError(FelError):
    """An expression that cannot be parsed, typed or evaluated."""


# --------------------------------------------------------------------- #
# the tree
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Expression:
    """A parsed, dimension-checked expression over design references."""

    source: str
    tree: ast.expr
    #: Units written inline, e.g. the ``398 K`` in ``winding_temperature <= 398 K``.
    literals: dict[str, Quantity]

    # -- construction ---------------------------------------------------- #

    @classmethod
    def parse(cls, source: str) -> Expression:
        """Parse an expression, rewriting ``<number> <unit>`` into a constant.

        Python's grammar has no place for ``398 K``, so unit-bearing literals
        are extracted textually first and replaced by generated identifiers.
        Doing it this way rather than writing a full parser means the operator
        precedence is Python's, which is the precedence every engineer already
        has in their fingers.
        """

        rewritten, literals = _extract_quantities(source)
        # `^` means exponentiation to every engineer and bitwise-xor to Python.
        # Done after literal extraction, so the `^` inside `m/s^2` has already
        # been consumed by the unit parser and is not touched here.
        rewritten = rewritten.replace("^", "**")
        rewritten = _escape_keywords(rewritten)
        try:
            tree = ast.parse(rewritten, mode="eval").body
        except SyntaxError as error:
            raise ExpressionError(
                f"cannot parse {source!r}: {error.msg}"
            ) from error
        _reject_unsupported(tree, source)
        return cls(source=source, tree=tree, literals=literals)

    # -- inspection ------------------------------------------------------ #

    def free_names(self) -> set[str]:
        """Every design reference this expression depends on.

        Dotted references come back joined — ``m.torque_constant`` — because
        that is how the binding environment keys them and how a change to that
        parameter is matched against the requirements that read it.
        """

        # Only maximal references. Walking every Attribute node yields the
        # intermediate `r1.b` alongside `r1.b.voltage`, and the intermediate is
        # not a name anything binds — reporting it makes every dependency check
        # claim a missing reference that was never referenced.
        inner: set[int] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute):
                inner.add(id(node.value))

        found: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute):
                if id(node) in inner:
                    continue
                dotted = _dotted(node)
                if dotted is not None:
                    found.add(dotted)
            elif isinstance(node, ast.Name):
                if node.id in self.literals or node.id in _FUNCTIONS:
                    continue
                if id(node) in inner:
                    continue
                found.add(_unescape(node.id))
        return found

    def comparison(self) -> tuple[Expression, str, Expression] | None:
        """Split a comparison into its two sides, when it is one."""

        node = self.tree
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return None
        operator = _COMPARATORS.get(type(node.ops[0]))
        if operator is None:
            return None
        return (
            Expression(source=_render(node.left, self.literals),
                       tree=node.left, literals=self.literals),
            operator,
            Expression(source=_render(node.comparators[0], self.literals),
                       tree=node.comparators[0], literals=self.literals),
        )

    # -- typing ---------------------------------------------------------- #

    def dimension(self, environment: dict[str, str]) -> Dimension:
        """The dimension this expression has, given the dimensions of its inputs.

        Runs before any value exists, which is the point: a dimensional error is
        a statement about the formula, not about the numbers, and should be
        caught when the formula is written.
        """

        return _dimension_of_node(self.tree, environment, self.literals,
                                  self.source)

    def check(self, environment: dict[str, str]) -> dict[str, Any]:
        """Type the expression and report, rather than raise."""

        missing = sorted(self.free_names() - set(environment))
        if missing:
            return {"ok": False, "code": "unbound_reference",
                    "message": (f"{missing} are not defined in this design; "
                                f"available: {sorted(environment)[:12]}"),
                    "missing": missing}
        try:
            dimension = self.dimension(environment)
        except FelError as error:
            return {"ok": False, "code": "dimension_error",
                    "message": str(error)}
        return {"ok": True, "dimension": dimension.symbol(),
                "depends_on": sorted(self.free_names())}

    # -- evaluation ------------------------------------------------------ #

    def evaluate(self, environment: dict[str, Any]) -> Any:
        """Evaluate over floats, Intervals, or anything with the operators.

        The environment decides the assurance: floats give a nominal point,
        Intervals give a worst-case enclosure. The expression does not know or
        care, which is what keeps the two from drifting apart.
        """

        return _evaluate_node(self.tree, environment, self.literals, self.source)

    def __str__(self) -> str:  # pragma: no cover
        return self.source


# --------------------------------------------------------------------- #
# literal extraction
# --------------------------------------------------------------------- #


def _extract_quantities(source: str) -> tuple[str, dict[str, Quantity]]:
    """Replace ``398 K`` and ``1.2 N*m`` with generated identifiers."""

    import re

    literals: dict[str, Quantity] = {}
    pattern = re.compile(
        r"(?P<number>\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
        r"(?P<unit>(?:\s+|\s*)"
        r"(?:[A-Za-zΩ°µ]+(?:\^-?\d+)?)"
        r"(?:\s*[*/]\s*[A-Za-zΩ°µ]+(?:\^-?\d+)?)*)"
    )

    def replace(match: re.Match[str]) -> str:
        unit = match.group("unit").strip()
        # A bare identifier following a number is only a unit if it parses as
        # one. `2 x` where x is a variable must stay a syntax error rather than
        # silently becoming a quantity.
        text = f"{match.group('number')} {unit}"
        try:
            quantity = Quantity.parse(text)
        except UnitError:
            return match.group(0)
        name = f"_q{len(literals)}"
        literals[name] = quantity
        return name

    return (pattern.sub(replace, source), literals)


def _reject_unsupported(tree: ast.expr, source: str) -> None:
    """Refuse anything that is not arithmetic.

    Expressions arrive from `.fel` files and from agents. Evaluating an
    arbitrary Python tree is an execution primitive, not an arithmetic one, so
    the node types are allow-listed rather than blocked by name.
    """

    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call,
        ast.Name, ast.Attribute, ast.Constant, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
        *_COMPARATORS,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ExpressionError(
                f"{type(node).__name__} is not allowed in an expression "
                f"({source!r}); expressions are arithmetic over design "
                "references, not programs"
            )
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else "?"
            if name not in _FUNCTIONS:
                raise ExpressionError(
                    f"unknown function {name!r}; expressions may call "
                    f"{sorted(_FUNCTIONS)}"
                )


#: Identifiers that Python reserves and engineering does not. A port called
#: `return` on a supply, or a parameter called `class`, is entirely ordinary;
#: borrowing Python's parser must not make those names unusable, so they are
#: renamed on the way in and restored on the way out.
_KEYWORD_PREFIX = "_kw_"


def _escape_keywords(source: str) -> str:
    import keyword
    import re

    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        return f"{_KEYWORD_PREFIX}{word}" if keyword.iskeyword(word) else word

    return re.sub(r"\b[A-Za-z_][A-Za-z_0-9]*\b", replace, source)


def _unescape(name: str) -> str:
    return (name[len(_KEYWORD_PREFIX):] if name.startswith(_KEYWORD_PREFIX)
            else name)


def _dotted(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(_unescape(node.attr))
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(_unescape(node.id))
        return ".".join(reversed(parts))
    return None


def _is_attribute_root(tree: ast.expr, target: ast.Name) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            inner = node
            while isinstance(inner, ast.Attribute):
                inner = inner.value  # type: ignore[assignment]
            if inner is target:
                return True
    return False


def _render(node: ast.expr, literals: dict[str, Quantity] | None = None) -> str:
    """Unparse a subtree, putting unit-bearing literals back as written.

    Without the substitution a requirement's bound reads ``_q0`` in every
    report — the generated name the parser used to get ``398 K`` past Python's
    grammar, which means nothing to a reader.
    """

    try:
        text = ast.unparse(node)
    except Exception:  # pragma: no cover
        return "<expression>"
    for name, quantity in (literals or {}).items():
        text = text.replace(name, quantity.render())
    return text.replace("**", "^").replace(_KEYWORD_PREFIX, "")


# --------------------------------------------------------------------- #
# dimensional typing
# --------------------------------------------------------------------- #

DIMENSIONLESS = NAMED_DIMENSIONS["Dimensionless"]


def _dimension_of_node(node: ast.expr, environment: dict[str, str],
                       literals: dict[str, Quantity], source: str) -> Dimension:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ExpressionError(f"{node.value!r} is not a number")
        return DIMENSIONLESS

    if isinstance(node, ast.Name):
        if node.id in literals:
            return literals[node.id].dimension
        return _lookup_dimension(_unescape(node.id), environment, source)

    if isinstance(node, ast.Attribute):
        dotted = _dotted(node)
        if dotted is None:
            raise ExpressionError(f"cannot resolve an attribute in {source!r}")
        return _lookup_dimension(dotted, environment, source)

    if isinstance(node, ast.UnaryOp):
        return _dimension_of_node(node.operand, environment, literals, source)

    if isinstance(node, ast.BinOp):
        left = _dimension_of_node(node.left, environment, literals, source)
        right = _dimension_of_node(node.right, environment, literals, source)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left != right:
                raise ExpressionError(
                    f"cannot add {left.symbol()} to {right.symbol()} in "
                    f"{source!r}; the expression has no meaning, not merely "
                    "the wrong value"
                )
            return left
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            exponent = _constant_exponent(node.right, literals, source)
            return left ** exponent
        raise ExpressionError(f"unsupported operator in {source!r}")

    if isinstance(node, ast.Compare):
        left = _dimension_of_node(node.left, environment, literals, source)
        right = _dimension_of_node(node.comparators[0], environment, literals,
                                   source)
        if left != right:
            raise ExpressionError(
                f"cannot compare {left.symbol()} with {right.symbol()} in "
                f"{source!r}; a comparison between different dimensions is not "
                "false, it is meaningless"
            )
        return DIMENSIONLESS

    if isinstance(node, ast.Call):
        name = node.func.id  # type: ignore[union-attr]
        _, rule = _FUNCTIONS[name]
        inner = _dimension_of_node(node.args[0], environment, literals, source)
        if rule == "dimensionless":
            if inner != DIMENSIONLESS:
                raise ExpressionError(
                    f"{name}() needs a dimensionless argument but got "
                    f"{inner.symbol()} in {source!r}; the {name} of a physical "
                    "quantity is not a quantity"
                )
            return DIMENSIONLESS
        if rule == "half":
            return inner ** 0.5
        return inner

    raise ExpressionError(f"cannot type {type(node).__name__} in {source!r}")


def _lookup_dimension(name: str, environment: dict[str, str],
                      source: str) -> Dimension:
    if name not in environment:
        raise ExpressionError(
            f"{name!r} in {source!r} is not defined in this design"
        )
    symbol = environment[name]
    if symbol in NAMED_DIMENSIONS:
        return NAMED_DIMENSIONS[symbol]
    try:
        return dimension_of(symbol)
    except UnitError:
        # Environments carry dimension *symbols* like `m^2*kg/s^3`; match by
        # symbol against the named table so both spellings work.
        for dimension in NAMED_DIMENSIONS.values():
            if dimension.symbol() == symbol:
                return dimension
        raise ExpressionError(
            f"{name!r} has dimension {symbol!r}, which is not a known dimension"
        ) from None


def _constant_exponent(node: ast.expr, literals: dict[str, Quantity],
                       source: str) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_constant_exponent(node.operand, literals, source)
    raise ExpressionError(
        f"the exponent in {source!r} must be a constant; a quantity raised to "
        "a varying power has no fixed dimension"
    )


# --------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------- #


def _evaluate_node(node: ast.expr, environment: dict[str, Any],
                   literals: dict[str, Quantity], source: str) -> Any:
    if isinstance(node, ast.Constant):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id in literals:
            return literals[node.id].si_value
        return _lookup_value(_unescape(node.id), environment, source)

    if isinstance(node, ast.Attribute):
        return _lookup_value(_dotted(node), environment, source)

    if isinstance(node, ast.UnaryOp):
        value = _evaluate_node(node.operand, environment, literals, source)
        return -value if isinstance(node.op, ast.USub) else value

    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, environment, literals, source)
        right = _evaluate_node(node.right, environment, literals, source)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            exponent = _constant_exponent(node.right, literals, source)
            if isinstance(left, Interval):
                return left.power(exponent)
            return left ** exponent
        raise ExpressionError(f"unsupported operator in {source!r}")

    if isinstance(node, ast.Compare):
        left = _evaluate_node(node.left, environment, literals, source)
        right = _evaluate_node(node.comparators[0], environment, literals,
                               source)
        operator = _COMPARATORS[type(node.ops[0])]
        return _compare(left, right, operator)

    if isinstance(node, ast.Call):
        name = node.func.id  # type: ignore[union-attr]
        function, _ = _FUNCTIONS[name]
        return function(_evaluate_node(node.args[0], environment, literals,
                                       source))

    raise ExpressionError(f"cannot evaluate {type(node).__name__}")


def _compare(left: Any, right: Any, operator: str) -> Any:
    """Compare, taking the conservative side when either operand is a range.

    An interval satisfies ``<=`` only if its *upper* end does. Comparing centres
    is how a bound that half-fails reads as a pass.
    """

    if isinstance(left, Interval) or isinstance(right, Interval):
        low = left.low if isinstance(left, Interval) else float(left)
        high = left.high if isinstance(left, Interval) else float(left)
        other_low = right.low if isinstance(right, Interval) else float(right)
        other_high = right.high if isinstance(right, Interval) else float(right)
        if operator in {"<=", "<"}:
            return high <= other_low if operator == "<=" else high < other_low
        if operator in {">=", ">"}:
            return low >= other_high if operator == ">=" else low > other_high
        return low == high == other_low == other_high

    if operator == "<=":
        return left <= right
    if operator == "<":
        return left < right
    if operator == ">=":
        return left >= right
    if operator == ">":
        return left > right
    return left == right


def _lookup_value(name: str | None, environment: dict[str, Any],
                  source: str) -> Any:
    if name is None or name not in environment:
        raise ExpressionError(
            f"{name!r} in {source!r} has no value in this environment; "
            f"available: {sorted(environment)[:12]}"
        )
    return environment[name]


# --------------------------------------------------------------------- #
# binding a design into an environment
# --------------------------------------------------------------------- #


def dimension_environment(design: Any) -> dict[str, str]:
    """Every name an expression may refer to, and its dimension symbol.

    Instance parameters appear under both ``m.torque_constant`` and, when
    unambiguous, the bare ``torque_constant``. The bare form is a convenience
    that disappears the moment two instances expose the same name, because a
    silent choice between them is exactly the ambiguity worth refusing.
    """

    from .model import DOMAIN_VARIABLES

    environment: dict[str, str] = {}
    seen_bare: dict[str, int] = {}

    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for parameter in component.parameters:
            value = instance.bindings.get(parameter.name) or parameter.value
            symbol = (value.dimension if value is not None
                      else parameter.quantity)
            environment[f"{instance.name}.{parameter.name}"] = symbol
            seen_bare[parameter.name] = seen_bare.get(parameter.name, 0) + 1

        # Port variables are references too: `r1.b.voltage` is the thing a
        # requirement about a rail actually names. Leaving them out is why
        # requirements could only ever talk about parameters.
        for port in component.ports:
            effort, effort_dim, flow, flow_dim = DOMAIN_VARIABLES[port.domain]
            environment[f"{instance.name}.{port.name}.{effort}"] = effort_dim
            environment[f"{instance.name}.{port.name}.{flow}"] = flow_dim

    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for parameter in component.parameters:
            if seen_bare.get(parameter.name) == 1:
                environment[parameter.name] = environment[
                    f"{instance.name}.{parameter.name}"]

    return environment


def value_environment(design: Any, *, kind: str = "nominal",
                      extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Bind a design's parameters to values of the requested kind.

    ``nominal`` gives floats; ``interval`` gives :class:`Interval` enclosures so
    the same expression produces a worst-case bound. A parameter whose value is
    a distribution has no enclosure and is left out of the interval environment
    rather than silently converted, which makes any expression that needs it
    fail with a reason instead of a number.
    """

    environment: dict[str, Any] = {}
    seen_bare: dict[str, int] = {}

    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for parameter in component.parameters:
            value = instance.bindings.get(parameter.name) or parameter.value
            if value is None:
                continue
            key = f"{instance.name}.{parameter.name}"
            if kind == "interval":
                if value.kind == "distribution":
                    continue
                environment[key] = Interval.from_value(value, key)
            else:
                environment[key] = value.si_value
            seen_bare[parameter.name] = seen_bare.get(parameter.name, 0) + 1

    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for parameter in component.parameters:
            key = f"{instance.name}.{parameter.name}"
            if seen_bare.get(parameter.name) == 1 and key in environment:
                environment[parameter.name] = environment[key]

    environment.update(extra or {})
    return environment
