"""Named parameters, expressions between them, and a rebuild that follows.

A saved design stores literal transforms, so changing the width of a desk means
re-placing every member by hand. ``variants.sweep`` only escapes that because
the samples are Python *functions* — once a design has been saved, nothing can
re-parameterise it.

This module gives a document its own parameters. A parameter is a name with a
value or an expression over other parameters; a binding points a part's build
argument or an instance's placement at one of those expressions. Changing a
parameter recomputes the dependency graph in topological order and rebuilds
only what depends on it.

Expressions are evaluated with a restricted AST walker: arithmetic, comparison,
a fixed set of maths functions, and parameter names. No attribute access, no
calls to anything not in the allow-list, no imports. A design file is data that
arrives from elsewhere, and evaluating it must not be a way to run code.
"""

from __future__ import annotations

from ..harness_gate import gated

import ast
import math
import operator
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Everything an expression may call.
FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan2": math.atan2,
    "radians": math.radians,
    "degrees": math.degrees,
    "floor": math.floor,
    "ceil": math.ceil,
    "hypot": math.hypot,
    "pi": math.pi,
}

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class ExpressionError(ValueError):
    """An expression that cannot be evaluated, explained for a person."""


class Parameter(BaseModel):
    """A named number, or an expression producing one."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | None = None
    expression: str = ""
    unit: str = "m"
    note: str = ""
    minimum: float | None = None
    maximum: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Binding(BaseModel):
    """What a parameter drives."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    #: ``parameter:<name>`` rebuilds the part with that build argument;
    #: ``position:<x|y|z>`` and ``rotation:<x|y|z>`` move it;
    #: ``mate:<offset|roll|pose|slide_x|slide_y>`` drives its mate.
    target: str
    expression: str

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RebuildReport(BaseModel):
    """What a parameter change actually touched."""

    model_config = ConfigDict(extra="forbid")

    changed: dict[str, float] = Field(default_factory=dict)
    resolved: dict[str, float] = Field(default_factory=dict)
    rebuilt_instances: list[str] = Field(default_factory=list)
    moved_instances: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["passed"] = self.passed
        return payload


def _names(expression: str) -> set[str]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"{expression!r}: {exc.msg}") from exc
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS
    }


@gated("physical_agent.hardware.parameters.evaluate")
def evaluate(expression: str, scope: dict[str, float]) -> float:
    """Evaluate one expression against a scope of parameter values."""

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"{expression!r}: {exc.msg}") from exc

    def walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool | int | float):
                return node.value
            raise ExpressionError(f"{node.value!r} is not a number")
        if isinstance(node, ast.Name):
            if node.id in scope:
                return scope[node.id]
            if node.id in FUNCTIONS:
                return FUNCTIONS[node.id]
            raise ExpressionError(
                f"unknown name {node.id!r}; parameters are "
                f"{sorted(scope) or 'none'}"
            )
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            operation = _COMPARE.get(type(node.ops[0]))
            if operation is None:
                raise ExpressionError("unsupported comparison")
            return operation(walk(node.left), walk(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            return walk(node.body) if walk(node.test) else walk(node.orelse)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise ExpressionError(
                    "only these functions may be called: "
                    f"{sorted(k for k, v in FUNCTIONS.items() if callable(v))}"
                )
            if node.keywords:
                raise ExpressionError("keyword arguments are not supported")
            return FUNCTIONS[node.func.id](*[walk(arg) for arg in node.args])
        raise ExpressionError(
            f"{type(node).__name__} is not allowed in a design expression"
        )

    result = walk(tree)
    if isinstance(result, bool):
        return float(result)
    if not isinstance(result, int | float):
        raise ExpressionError(f"{expression!r} did not produce a number")
    return float(result)


def builder_arguments(builder: str) -> set[str]:
    """The keyword arguments a catalogue or printed builder really takes."""

    import inspect

    from .catalogue import CATALOGUE
    from .printed import PRINTED_PARTS

    function = CATALOGUE.get(builder) or PRINTED_PARTS.get(builder)
    if function is None:
        return set()
    return {
        name
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.kind
        in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        and name != "part_id"
    }


def get_parameters(assembly: Assembly) -> list[Parameter]:
    return [
        Parameter.model_validate(item)
        for item in assembly.parameter_records.get("parameters", [])
    ]


def get_bindings(assembly: Assembly) -> list[Binding]:
    return [
        Binding.model_validate(item)
        for item in assembly.parameter_records.get("bindings", [])
    ]


@gated("parameters.set_parameters")
def set_parameters(assembly: Assembly, parameters: list[Parameter]) -> None:
    assembly.parameter_records["parameters"] = [
        item.as_dict() for item in parameters
    ]


@gated("parameters.set_bindings")
def set_bindings(assembly: Assembly, bindings: list[Binding]) -> None:
    assembly.parameter_records["bindings"] = [item.as_dict() for item in bindings]


@gated("parameters.add_parameter")
def add_parameter(assembly: Assembly, parameter: Parameter) -> None:
    existing = [
        item for item in get_parameters(assembly) if item.name != parameter.name
    ]
    set_parameters(assembly, [*existing, parameter])


@gated("physical_agent.hardware.parameters.bind")
def bind(assembly: Assembly, binding: Binding) -> None:
    existing = [
        item
        for item in get_bindings(assembly)
        if not (
            item.instance_id == binding.instance_id
            and item.target == binding.target
        )
    ]
    set_bindings(assembly, [*existing, binding])


@gated("physical_agent.hardware.parameters.resolve")
def resolve(parameters: list[Parameter]) -> dict[str, float]:
    """Evaluate every parameter in dependency order.

    Raises on a cycle rather than iterating to a fixed point: a design whose
    width depends on its own height is a mistake, not a solver problem.
    """

    by_name = {item.name: item for item in parameters}
    scope: dict[str, float] = {}
    pending = list(by_name)
    guard = 0

    def bounded(parameter: Parameter, value: float) -> float:
        # Bounds apply to whatever produced the value. Checking them only on
        # expressions let a literal be set straight through its own limit.
        if parameter.minimum is not None and value < parameter.minimum:
            raise ExpressionError(
                f"parameter {parameter.name!r} = {value:g} is below its "
                f"minimum {parameter.minimum:g}"
            )
        if parameter.maximum is not None and value > parameter.maximum:
            raise ExpressionError(
                f"parameter {parameter.name!r} = {value:g} is above its "
                f"maximum {parameter.maximum:g}"
            )
        return value

    while pending:
        guard += 1
        if guard > len(by_name) + 2:
            raise ExpressionError(
                f"parameters form a cycle: {sorted(pending)}"
            )
        progressed = False
        remaining = []
        for name in pending:
            parameter = by_name[name]
            if not parameter.expression:
                scope[name] = bounded(parameter, float(parameter.value or 0.0))
                progressed = True
                continue
            dependencies = _names(parameter.expression)
            unknown = dependencies - set(by_name)
            if unknown:
                raise ExpressionError(
                    f"parameter {name!r} refers to unknown {sorted(unknown)}"
                )
            if dependencies - set(scope):
                remaining.append(name)
                continue
            scope[name] = bounded(
                parameter, evaluate(parameter.expression, scope)
            )
            progressed = True
        if not progressed and remaining:
            raise ExpressionError(f"parameters form a cycle: {sorted(remaining)}")
        pending = remaining
    return scope


@gated("physical_agent.hardware.parameters.dependents")
def dependents(assembly: Assembly, name: str) -> list[str]:
    """Which instances a change to this parameter would touch."""

    parameters = get_parameters(assembly)
    affected = {name}
    for _ in range(len(parameters) + 1):
        for parameter in parameters:
            if parameter.expression and _names(parameter.expression) & affected:
                affected.add(parameter.name)
    return sorted(
        {
            binding.instance_id
            for binding in get_bindings(assembly)
            if _names(binding.expression) & affected
        }
    )


@gated("physical_agent.hardware.parameters.rebuild")
def rebuild(
    assembly: Assembly, changes: dict[str, float] | None = None
) -> RebuildReport:
    """Apply parameter changes and rebuild everything bound to them."""

    from .editor import make_part

    report = RebuildReport(changed=dict(changes or {}))
    parameters = get_parameters(assembly)
    by_name = {item.name: item for item in parameters}
    for name, value in (changes or {}).items():
        if name not in by_name:
            report.errors.append(f"unknown parameter {name!r}")
            continue
        if by_name[name].expression:
            report.errors.append(
                f"parameter {name!r} is driven by an expression; change what "
                "it depends on instead"
            )
            continue
        by_name[name].value = float(value)
    if report.errors:
        return report

    try:
        scope = resolve(list(by_name.values()))
    except ExpressionError as exc:
        report.errors.append(str(exc))
        return report
    report.resolved = {name: round(value, 9) for name, value in scope.items()}
    set_parameters(assembly, list(by_name.values()))

    mates = {mate.child: mate for mate in assembly.tree_mates()}
    # Group bindings by instance so a part is rebuilt once even when several
    # of its build arguments are driven.
    build_arguments: dict[str, dict[str, float]] = {}
    for binding in get_bindings(assembly):
        try:
            value = evaluate(binding.expression, scope)
        except ExpressionError as exc:
            report.errors.append(f"{binding.instance_id}.{binding.target}: {exc}")
            continue

        kind, _, field = binding.target.partition(":")
        if kind == "parameter":
            build_arguments.setdefault(binding.instance_id, {})[field] = value
        elif kind in {"position", "rotation"}:
            try:
                instance = assembly.instance(binding.instance_id)
            except KeyError as exc:
                report.errors.append(str(exc))
                continue
            axis = {"x": 0, "y": 1, "z": 2}.get(field)
            if axis is None:
                report.errors.append(f"unknown axis {field!r}")
                continue
            current = instance.world_transform
            if current is None:
                report.errors.append(
                    f"{binding.instance_id} is placed by a mate; bind its mate "
                    "instead of its world position"
                )
                continue
            position = list(current.position_m)
            rotation = list(current.rotation_euler_xyz_rad)
            if kind == "position":
                position[axis] = value
            else:
                rotation[axis] = math.radians(value)
            instance.world_transform = current.model_copy(
                update={
                    "position_m": tuple(position),
                    "rotation_euler_xyz_rad": tuple(rotation),
                }
            )
            if binding.instance_id not in report.moved_instances:
                report.moved_instances.append(binding.instance_id)
        elif kind == "mate":
            mate = mates.get(binding.instance_id)
            if mate is None:
                report.errors.append(
                    f"{binding.instance_id} has no mate to drive"
                )
                continue
            if field == "offset":
                mate.offset_m = value
            elif field == "roll":
                mate.roll_rad = math.radians(value)
            elif field == "pose":
                mate.pose = mate.clamped(value)
            elif field == "slide_x":
                mate.slide_m = (value, mate.slide_m[1])
            elif field == "slide_y":
                mate.slide_m = (mate.slide_m[0], value)
            else:
                report.errors.append(f"unknown mate field {field!r}")
                continue
            if binding.instance_id not in report.moved_instances:
                report.moved_instances.append(binding.instance_id)
        else:
            report.errors.append(f"unknown binding target {binding.target!r}")

    for instance_id, arguments in sorted(build_arguments.items()):
        try:
            instance = assembly.instance(instance_id)
        except KeyError as exc:
            report.errors.append(str(exc))
            continue
        builder = instance.part.parameters.get("builder") or instance.part.id
        source = instance.part.parameters.get("builder")
        if source is None:
            report.errors.append(
                f"{instance_id} was not built from a catalogue builder, so its "
                "parameters cannot be re-driven; record 'builder' on the part"
            )
            continue
        # A part's ``parameters`` holds derived values too — a 2020 extrusion
        # records its slot width — and feeding those back in is a TypeError.
        # Only what the builder actually declares may be passed.
        accepted = builder_arguments(str(builder))
        merged = {
            key: value
            for key, value in instance.part.parameters.items()
            if key in accepted and isinstance(value, int | float | str)
        }
        merged.update(
            {key: value for key, value in arguments.items() if key in accepted}
        )
        rejected = sorted(set(arguments) - accepted)
        if rejected:
            report.errors.append(
                f"{instance_id}: {str(builder)!r} takes no {rejected}; "
                f"it accepts {sorted(accepted)}"
            )
            continue
        try:
            rebuilt = make_part(str(builder), merged)
        except Exception as exc:
            report.errors.append(f"{instance_id}: {exc}")
            continue
        rebuilt.parameters["builder"] = source
        instance.part = rebuilt
        report.rebuilt_instances.append(instance_id)

    return report


__all__ = [
    "FUNCTIONS",
    "Binding",
    "ExpressionError",
    "Parameter",
    "RebuildReport",
    "add_parameter",
    "bind",
    "dependents",
    "evaluate",
    "get_bindings",
    "get_parameters",
    "rebuild",
    "resolve",
    "set_bindings",
    "set_parameters",
]
