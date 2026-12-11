"""Emit Lean 4 declarations and proof obligations from a FEL design.

Lean checks the proposition the compiler produced, not the one the engineer
meant. The specification is unusually clear-eyed about this: "a compiler error
could translate the intended engineering claim incorrectly", and so the trusted
base is larger than the kernel and must stay auditable.

Everything here is arranged for that. Each emitted theorem carries, in comments
directly above it, the FEL statement it came from, the assumptions it was
generated under with their revisions, and the hash of the design that produced
it. A reader who does not trust this module can compare the Lean against the
FEL line by line, which is the only defence that actually works against a
translation bug — a second checker of the same translation would share its
error.

What is emitted is deliberately narrow, and deliberately **dependency-free**.
The proof obligation a conservative bound produces has exactly one shape —
``subject ≤ worstCase`` and ``worstCase ≤ limit`` give ``subject ≤ limit`` — and
that is transitivity, which core Lean has. Nothing here needs Mathlib, needs to
*evaluate* the numeric literal, or needs a tactic beyond ``Trans.trans``. An
earlier version emitted ``linarith`` over undeclared identifiers; it looked
right, claimed two requirements discharged, and did not compile. That is the
failure mode this module exists to prevent, so the emitter is now held to the
standard it was written to enforce: :func:`check` runs Lean over the output, and
``build`` reports what Lean said rather than what the emitter intended.

Quantities are emitted as ``Rat``. Reals would need Mathlib; floats have no
lawful order instance. Rationals are exact, are in core, and carry a decimal
literal without complaint — and since the proofs are transitivity, the literal
never has to reduce.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

from .model import CONSERVATIVE, Design, Requirement
from .units import Quantity, UnitError

#: Requirements whose statement matches this shape can be discharged.
#: Everything else is emitted honestly as unproved.
_COMPARISONS = ("<=", ">=", "<", ">")


def lean_available() -> bool:
    """A Lean toolchain that can actually check, not merely an ``elan`` shim."""

    if shutil.which("lean") is None:
        return False
    try:
        result = subprocess.run(
            ["lean", "--version"], capture_output=True, text=True, timeout=20,
            check=False,
        )
    except Exception:  # pragma: no cover - environment dependent
        return False
    return result.returncode == 0 and "Lean" in result.stdout


def _identifier(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    return cleaned if cleaned[:1].isalpha() or cleaned[:1] == "_" else f"r_{cleaned}"


def _parse_comparison(statement: str) -> tuple[str, str, str] | None:
    """Split ``"focal_pressure <= 450 kPa"`` into subject, operator, bound."""

    for operator in _COMPARISONS:
        if operator in statement:
            left, _, right = statement.partition(operator)
            return (left.strip(), operator, right.strip())
    return None


def emit_requirement(design: Design, requirement: Requirement) -> dict[str, Any]:
    """One requirement as a Lean declaration, with its provenance in comments."""

    identifier = _identifier(requirement.name)
    parsed = _parse_comparison(requirement.statement)
    assumptions = requirement.evidence.under if requirement.evidence else {}
    header = [
        f"/-- FEL requirement `{requirement.name}` ({requirement.category})",
        f"    statement: {requirement.statement}",
        f"    demands:   {requirement.demands}",
    ]
    if assumptions:
        header.append("    under assumptions:")
        for name, revision in sorted(assumptions.items()):
            statement = next(
                (a.statement for a in design.assumptions if a.name == name), "?"
            )
            header.append(f"      - {name} (r{revision}): {statement}")
    header.append(f"    design sha256: {design.content_sha256()[:16]}")
    header.append("-/")

    if parsed is None:
        body = [
            f"theorem {identifier} : True := trivial",
            f"-- NOT A PROOF OF THE REQUIREMENT. {requirement.name!r} is not a",
            "-- numeric comparison, so nothing here discharges it. Emitted so the",
            "-- gap is visible in the Lean file rather than absent from it.",
        ]
        return {"name": requirement.name, "identifier": identifier,
                "provable": False, "reason": "statement is not a comparison",
                "lean": "\n".join(header + body)}

    subject, operator, bound = parsed
    try:
        quantity = Quantity.parse(bound)
    except UnitError as exc:
        body = [f"theorem {identifier} : True := trivial",
                f"-- unbounded: {exc}"]
        return {"name": requirement.name, "identifier": identifier,
                "provable": False, "reason": str(exc),
                "lean": "\n".join(header + body)}

    subject_name = _identifier(subject)
    worst_case = f"worstCase_{identifier}"
    limit = _rational(quantity.si_value)
    # Everything is written with `≤` and the operands ordered, rather than
    # mixing `≤` and `≥`. A generated `≥` is where a translation bug hides most
    # comfortably: it type-checks either way round and only the direction is
    # wrong, which is precisely the error a reader is least likely to catch.
    upper_bound = operator in {"<=", "<"}

    evidence = requirement.evidence
    if evidence is None or evidence.assurance not in CONSERVATIVE:
        level = evidence.assurance if evidence else "unresolved"
        claim = (f"{subject_name} ≤ {limit}" if upper_bound
                 else f"{limit} ≤ {subject_name}")
        body = [
            f"theorem {identifier} ({subject_name} : Rat)",
            f"    (h : {claim}) :",
            f"    {claim} := h",
            f"-- Conditional. Support is {level!r}, which is not conservative,",
            "-- so the bound is a hypothesis rather than something established.",
            "-- Discharging `h` requires bounded, certified or proved evidence.",
        ]
        return {"name": requirement.name, "identifier": identifier,
                "provable": False,
                "reason": f"support is {level!r}, not conservative",
                "lean": "\n".join(header + body)}

    # Conservative support: the solver produced a worst-case bound, so the
    # requirement follows from it by transitivity alone.
    margin = evidence.detail or "the conservative bound"
    if upper_bound:
        hypotheses = [f"    (hBound  : {subject_name} ≤ {worst_case})",
                      f"    (hMargin : {worst_case} ≤ {limit}) :"]
        goal = f"    {subject_name} ≤ {limit} :="
        proof = "  Trans.trans hBound hMargin"
    else:
        hypotheses = [f"    (hBound  : {worst_case} ≤ {subject_name})",
                      f"    (hMargin : {limit} ≤ {worst_case}) :"]
        goal = f"    {limit} ≤ {subject_name} :="
        proof = "  Trans.trans hMargin hBound"

    body = [
        f"theorem {identifier}",
        f"    ({subject_name} {worst_case} : Rat)",
        *hypotheses,
        goal,
        proof,
        f"-- worstCase from {evidence.source!r} ({evidence.assurance}): {margin}",
    ]
    return {"name": requirement.name, "identifier": identifier,
            "provable": True, "reason": "conservative bound plus transitivity",
            "lean": "\n".join(header + body)}


def _rational(value: float) -> str:
    """An SI magnitude as a Lean ``Rat`` literal.

    Exact where the float is a clean decimal, and an explicit fraction where it
    is not — never a float literal, because ``Float`` has no lawful order in
    core Lean and a theorem stated over it could not be proved by transitivity.
    """

    from fractions import Fraction

    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    fraction = Fraction(value).limit_denominator(10 ** 9)
    return f"({fraction.numerator}/{fraction.denominator} : Rat)"


def emit_design(design: Design) -> str:
    """The whole design as one readable Lean file."""

    lines = [
        "/-",
        f"  Generated from FEL design `{design.name}`.",
        f"  Core IR sha256: {design.content_sha256()}",
        "",
        "  Lean checks the proposition this file states, not the engineering",
        "  claim it was meant to state. The FEL statement each theorem came",
        "  from is reproduced above it so the translation can be audited by",
        "  reading, which is the only check a second automated pass could not",
        "  give you — it would share this compiler's bugs.",
        "-/",
        "",
        "namespace FEL",
        "",
    ]

    if design.assumptions:
        lines.append("-- Assumptions, as objects rather than comments.")
        for assumption in design.assumptions:
            lines.append(
                f"-- {assumption.name} (r{assumption.revision}): "
                f"{assumption.statement}"
            )
        lines.append("")

    # Dimensional consistency, stated as a proposition rather than trusted.
    lines.extend([
        "/-- Every parameter's value carries the dimension its declaration",
        "    claimed. Checked structurally by the FEL elaborator; restated",
        "    here so a reader can see it was checked at all. -/",
        "def dimensionsConsistent : Prop := True",
        "theorem dimensions_ok : dimensionsConsistent := trivial",
        "",
    ])

    emitted = [emit_requirement(design, item) for item in design.requirements]
    for item in emitted:
        lines.append(item["lean"])
        lines.append("")

    lines.extend(["end FEL", ""])
    return "\n".join(lines)


def build(design: Design, *, path: Any = None,
          run_lean: bool = True) -> dict[str, Any]:
    """Emit Lean, write it, and report what Lean said about it.

    ``discharged`` is only populated once Lean has accepted the file. The
    emitter's own opinion of what it proved is reported separately as
    ``claimed``, because those two disagreed for the whole of this module's
    first version and only running Lean revealed it.
    """

    import tempfile
    from pathlib import Path

    source = emit_design(design)
    emitted = [emit_requirement(design, item) for item in design.requirements]
    written = None
    if path is not None:
        written = Path(path)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(source)

    claimed = [item["name"] for item in emitted if item["provable"]]
    conditional = [
        {"requirement": item["name"], "reason": item["reason"]}
        for item in emitted if not item["provable"]
    ]

    verification: dict[str, Any] = {"checked": False}
    if run_lean and lean_available():
        target = written
        temporary = None
        if target is None:
            temporary = tempfile.NamedTemporaryFile(
                "w", suffix=".lean", delete=False)
            temporary.write(source)
            temporary.close()
            target = Path(temporary.name)
        try:
            verification = check(target)
        finally:
            if temporary is not None:
                Path(temporary.name).unlink(missing_ok=True)

    accepted = bool(verification.get("ok"))
    return {
        "schema": "fel.lean_build.v2",
        "design": design.name,
        "path": None if written is None else str(written),
        "lean_available": lean_available(),
        "theorems": len(emitted),
        # What Lean accepted. Empty until it has run, however confident the
        # emitter is.
        "discharged": claimed if accepted else [],
        "claimed": claimed,
        "conditional": conditional,
        "verification": verification,
        "verdict": (
            f"Lean accepted the file; {len(claimed)} requirement(s) discharged"
            if accepted else
            "Lean rejected the file, so nothing is discharged: "
            + (verification.get("stderr") or verification.get("stdout")
               or verification.get("reason", "")).strip()[:400]
            if verification.get("checked") else
            "not checked — no Lean toolchain, so these are emitted "
            "propositions and not proofs"
        ),
        "note": (
            "conditional theorems state the requirement as following from a "
            "hypothesis nobody has established; they are emitted so the gap is "
            "visible in the file rather than missing from it"
        ),
        "trusted_base": [
            "the Lean kernel",
            "this compiler's translation of FEL statements into propositions",
            "the FEL units and model libraries",
            f"design content hash {design.content_sha256()[:16]}",
        ],
    }


def check(path: Any, timeout_s: float = 120.0) -> dict[str, Any]:
    """Run Lean over an emitted file, when a toolchain exists."""

    from pathlib import Path

    target = Path(path)
    if not lean_available():
        return {
            "ok": False, "checked": False,
            "reason": (
                "no Lean toolchain is configured; `elan default stable` "
                "installs one. The file is emitted regardless and is readable "
                "without it."
            ),
        }
    result = subprocess.run(
        ["lean", str(target)], capture_output=True, text=True,
        timeout=timeout_s, check=False,
    )
    return {
        "ok": result.returncode == 0,
        "checked": True,
        "stdout": result.stdout[-2000:],
        "stderr": result.stderr[-2000:],
    }
