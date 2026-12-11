"""Write a Core IR design back out as ``.fel`` source.

The parser made ``.fel`` readable by the machine; this makes the machine's
designs readable by a person. Without it the two halves of the workflow cannot
meet: an agent building a design through the MCP surface produces JSON that no
engineer wants to review, and an engineer's ``.fel`` file becomes JSON the moment
anything touches it.

The requirement that shapes everything here is **round-trip fidelity**:
``parse(emit(design))`` must equal ``design``. That is checkable, and
:func:`round_trip` checks it by comparing content hashes rather than by
inspection. A writer that merely produces plausible-looking source is worse than
none, because the corruption it introduces is invisible until somebody reloads a
file and gets a different design.

Where fidelity and readability conflict, fidelity wins and a comment explains
the ugliness.
"""

from __future__ import annotations

import json
from typing import Any

from .model import Assumption, Component, Design, FelError, Requirement, Value
from .units import UnitError, parse_unit

INDENT = "  "


def emit_value(value: Value) -> str:
    """One value in surface syntax, in the unit it was written in."""

    unit = value.unit.strip()

    def render(magnitude: float) -> str:
        if not unit:
            return f"{magnitude:g}"
        try:
            factor, _, offset = parse_unit(unit)
        except UnitError:
            return f"{magnitude:g}"
        written = (magnitude - offset) / factor if factor else magnitude
        return f"{written:g} {unit}"

    if value.kind == "exact" or value.kind == "calibrated":
        return render(value.si_value)

    if value.kind == "tolerance":
        half = value.plus_minus or 0.0
        try:
            factor, _, _ = parse_unit(unit) if unit else (1.0, None, 0.0)
        except UnitError:
            factor = 1.0
        return f"{render(value.si_value)} ± {half / (factor or 1.0):g}" + (
            f" {unit}" if unit else "")

    if value.kind in {"interval", "constrained"}:
        low, high = value.bounds_si()
        try:
            factor, _, offset = parse_unit(unit) if unit else (1.0, None, 0.0)
        except UnitError:
            factor, offset = 1.0, 0.0
        scale = factor or 1.0
        return (f"in [{(low - offset) / scale:g}, {(high - offset) / scale:g}]"
                + (f" {unit}" if unit else ""))

    if value.kind == "distribution":
        arguments = ", ".join(
            f"{v:g}" for _, v in sorted(value.parameters.items()))
        return f"~ {value.distribution}({arguments})"

    raise FelError(f"cannot write a {value.kind!r} value in surface syntax")


def emit_component(component: Component) -> list[str]:
    lines = [f"component {component.name} {{"]
    for parameter in component.parameters:
        text = f"{INDENT}parameter {parameter.name}: {parameter.quantity}"
        if parameter.value is not None:
            rendered = emit_value(parameter.value)
            # `in [...]` and `~ Dist(...)` are constraints and read without an
            # `=`; an exact binding takes one. The parser accepts both forms.
            joiner = "" if rendered.startswith(("in ", "~ ")) else "= "
            text += f" {joiner}{rendered}" if joiner else f" {rendered}"
        lines.append(text)
    for port in component.ports:
        lines.append(f"{INDENT}{port.domain} port {port.name}")
    for equation in component.equations:
        lines.append(f"{INDENT}equation {equation}")
    lines.append("}")
    return lines


def emit_requirement(requirement: Requirement) -> str:
    # The parser derives a requirement's name from the first word of its
    # statement unless an explicit `name:` is given. Omitting the explicit form
    # when the name is not that first word silently renames the requirement on
    # reload — which the round-trip check catches, but only because the name is
    # written here.
    first_word = requirement.statement.split(" ", 1)[0] if requirement.statement \
        else ""
    label = ("" if requirement.name == first_word
             else f"{requirement.name}: ")
    text = f"require {label}{requirement.statement}"
    if requirement.category != "functional":
        text += f" category {requirement.category}"
    if requirement.demands != "simulated":
        text += f" demands {requirement.demands}"
    evidence = requirement.evidence
    if evidence is not None:
        text += f" evidence {evidence.assurance}"
        if evidence.source:
            text += f" by {evidence.source}"
        if evidence.under:
            text += " under [" + ", ".join(sorted(evidence.under)) + "]"
    return text


def emit_assumption(assumption: Assumption) -> str:
    return f"assume {assumption.name} {assumption.statement}"


def emit_compiler_program(program: Any) -> list[str]:
    """Render a typed target-compiler source without copying its schema."""

    def quoted(value: Any) -> str:
        return json.dumps(value)

    def embedded_json(value: Any) -> str:
        return json.dumps(json.dumps(value, sort_keys=True, separators=(",", ":")))
    lines = [f"compile {program.identifier} {{"]
    lines.append(f"{INDENT}compiler = {quoted(program.compiler)}")
    lines.append(f"{INDENT}specification = {embedded_json(program.specification)}")
    if program.requirement_bindings:
        lines.append(f"{INDENT}bindings = {embedded_json(program.requirement_bindings)}")
    if program.note:
        lines.append(f"{INDENT}note = {quoted(program.note)}")
    lines.append("}")
    return lines


def emit_design(design: Design) -> str:
    """The whole design as ``.fel`` source."""

    lines: list[str] = [
        f"# {design.name}",
        f"# Core IR sha256: {design.content_sha256()[:16]}",
        "",
        f"design {design.name}",
        "",
    ]

    for component in design.components:
        lines.extend(emit_component(component))
        lines.append("")

    for instance in design.instances:
        lines.append(f"instance {instance.name}: {instance.component}")
        # Per-instance overrides have no surface form yet; emitting them as a
        # comment keeps the round trip honest about what it dropped rather than
        # letting the value disappear silently.
        for name, value in sorted(instance.bindings.items()):
            lines.append(f"# override {instance.name}.{name} = "
                         f"{emit_value(value)}")
    if design.instances:
        lines.append("")

    for connection in design.connections:
        lines.append("connect " + ", ".join(connection.endpoints))
    if design.connections:
        lines.append("")

    for frame in design.frames:
        lines.append(f"frame {frame.name}")
    for transform in design.transforms:
        translation = ", ".join(f"{v * 1000:g}" for v in transform.translation_m)
        rotation = ", ".join(f"{v:g}" for v in transform.rotation_quaternion)
        lines.extend([
            f"transform {transform.source} -> {transform.target} {{",
            f"{INDENT}translation = [{translation}] mm",
            f"{INDENT}rotation = quat({rotation})",
            "}",
        ])
    if design.frames or design.transforms:
        lines.append("")

    for assumption in design.assumptions:
        lines.append(emit_assumption(assumption))
    if design.assumptions:
        lines.append("")

    for requirement in design.requirements:
        lines.append(emit_requirement(requirement))
    if design.requirements:
        lines.append("")

    if design.objectives:
        lines.append("optimize {")
        for objective in design.objectives:
            line = f"{INDENT}{objective.sense} {objective.name}"
            if objective.weight != 1.0:
                line += f" weight {objective.weight:g}"
            lines.append(line)
        lines.append("}")
        lines.append("")

    for program in design.compiler_programs:
        lines.extend(emit_compiler_program(program))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def round_trip(design: Design) -> dict[str, Any]:
    """Emit, re-parse, and compare content hashes.

    The comparison is on the hash rather than on a visual diff because the
    failure this guards against is a value quietly changing — a unit dropped, a
    tolerance rounded — which reads perfectly well and is exactly wrong.
    """

    from .parser import parse_fel

    source = emit_design(design)
    try:
        reparsed = parse_fel(source, filename=f"<emit:{design.name}>")
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "stage": "reparse", "error": str(error),
                "source": source}

    original = design.content_sha256()
    recovered = reparsed.content_sha256()
    if original == recovered:
        return {"ok": True, "sha256": original, "source": source,
                "note": "emit then parse reproduced the design exactly"}

    return {
        "ok": False, "stage": "compare",
        "original_sha256": original, "recovered_sha256": recovered,
        "differences": _differences(design, reparsed),
        "source": source,
        "note": (
            "the emitted source does not parse back to the same design; the "
            "differences below are what the writer lost or changed"
        ),
    }


def _differences(original: Design, recovered: Design) -> list[str]:
    """A readable account of what the round trip changed."""

    rows: list[str] = []

    def compare(label: str, left: Any, right: Any) -> None:
        if left != right:
            rows.append(f"{label}: {left!r} -> {right!r}")

    compare("name", original.name, recovered.name)
    compare("component names", [c.name for c in original.components],
            [c.name for c in recovered.components])
    compare("instances", [(i.name, i.component) for i in original.instances],
            [(i.name, i.component) for i in recovered.instances])
    compare("connections", [c.endpoints for c in original.connections],
            [c.endpoints for c in recovered.connections])
    # Names as well as statements: a requirement that comes back with the same
    # text under a different name is a different requirement to everything that
    # cites it, and comparing only statements reports no difference at all.
    compare("requirement names", [r.name for r in original.requirements],
            [r.name for r in recovered.requirements])
    compare("requirements", [r.statement for r in original.requirements],
            [r.statement for r in recovered.requirements])
    compare("requirement demands", [r.demands for r in original.requirements],
            [r.demands for r in recovered.requirements])
    compare("requirement categories",
            [r.category for r in original.requirements],
            [r.category for r in recovered.requirements])
    compare("assumption names", [a.name for a in original.assumptions],
            [a.name for a in recovered.assumptions])
    compare("assumptions", [a.statement for a in original.assumptions],
            [a.statement for a in recovered.assumptions])
    compare("component equations",
            [c.equations for c in original.components],
            [c.equations for c in recovered.components])
    compare("objectives", [(o.name, o.sense, o.weight)
                           for o in original.objectives],
            [(o.name, o.sense, o.weight) for o in recovered.objectives])

    for left, right in zip(original.components, recovered.components):
        for a, b in zip(left.parameters, right.parameters):
            if a.value is None or b.value is None:
                if a.value is not b.value:
                    rows.append(f"{left.name}.{a.name}: value presence differs")
                continue
            if abs(a.value.si_value - b.value.si_value) > 1e-12 * max(
                    1.0, abs(a.value.si_value)):
                rows.append(
                    f"{left.name}.{a.name}: {a.value.si_value:g} -> "
                    f"{b.value.si_value:g}")
            if a.value.kind != b.value.kind:
                rows.append(
                    f"{left.name}.{a.name}: kind {a.value.kind} -> "
                    f"{b.value.kind}")
    return rows


def write(design: Design, path: Any) -> dict[str, Any]:
    """Write a design to a ``.fel`` file, refusing if it will not round-trip."""

    from pathlib import Path

    result = round_trip(design)
    if not result["ok"]:
        raise FelError(
            f"refusing to write {path}: the emitted source does not parse back "
            f"to the same design ({'; '.join(result.get('differences', []))
                                    or result.get('error', '')}). Writing it "
            "would silently corrupt the design."
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result["source"])
    return {"ok": True, "path": str(target), "sha256": result["sha256"],
            "bytes": len(result["source"])}
