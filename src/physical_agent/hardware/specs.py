"""Loading a compiler specification from a file, and surviving a recompile.

Two small things that between them decide whether the compilers are usable from
an agent at all.

**Specifications are large.** A humanoid's articulated-structure spec is tens of
kilobytes of JSON, and passing it inline means it occupies a tool call, a
transcript entry, and a slice of context every time it is compiled or
recompiled. Every compiler now accepts ``specification_path`` as an alternative
to ``specification``, so the spec can live in a file, be edited with a text
editor, be diffed, and be recompiled by naming it. Without this the only file
channel available was abusing ``replay_design_transcript``.

**Compiling replaces the assembly.** ``compile_codesign`` builds a complete
design and swaps it in, which is right — but it used to take the session's
non-geometric evidence with it. Requirements, nets, homing procedures, fastener
torques, structural loads and waivers are all things the *author* declared
about the design rather than things the morphology spec produces, and losing
them on every recompile is what forced the save-and-reopen dance. They are
carried across here, and anything genuinely dropped is reported rather than
silently discarded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: Parameter records that belong to the author, not to a compiler's output.
#: These survive a recompile because re-declaring them by hand after every
#: structural edit is the reason people stop using a verifier.
AUTHORED_RECORDS: tuple[str, ...] = (
    "requirements",
    "nets",
    "homing",
    "fastener_torque",
    "fastener_schedule",
    "adhesives",
    "structural_loads",
    "structural_waivers",
    "duty_schedule",
    "pin_map",
    "pin_maps",
    "io_maps",
    "control_hdl_bindings",
    "electronics_package",
    "electronics_evaluation",
    "converters",
    "friction_id_evidence",
    "hil_sensor_evidence",
    "parameters",
    "bindings",
    "evidence_ledger",
    "qualification_profile",
    "requirement_evidence_links",
    "design_diagnosis",
    "revise_plan",
    "revise_cycles",
    "revise_apply",
    "structural_fea",
    "structural_honesty",
    "design_campaign",
)


class SpecificationError(ValueError):
    """A specification could not be loaded, with the reason a caller can act on."""


def load_specification(
    specification: dict[str, Any] | None = None,
    specification_path: str | Path | None = None,
    *,
    what: str = "specification",
) -> dict[str, Any]:
    """Resolve a compiler input from either an inline dict or a file path.

    Exactly one must be given. Both is an ambiguity the caller has to resolve —
    guessing which one they meant is how a compiler silently builds the wrong
    thing — and neither is simply a missing argument.
    """

    if specification is not None and specification_path is not None:
        raise SpecificationError(
            f"give either {what} or {what}_path, not both; they would be two "
            "different designs and there is no correct way to pick one"
        )
    if specification is not None:
        if not isinstance(specification, dict):
            raise SpecificationError(f"{what} must be a JSON object")
        return specification
    if specification_path is None:
        raise SpecificationError(
            f"no {what} given; pass {what} inline or {what}_path pointing at a "
            "JSON file"
        )

    path = Path(specification_path).expanduser()
    if not path.is_file():
        raise SpecificationError(f"no {what} file at {path}")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SpecificationError(
            f"{path} is not valid JSON: line {exc.lineno} column {exc.colno}: "
            f"{exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise SpecificationError(
            f"{path} contains a {type(payload).__name__}; a {what} is a JSON "
            "object"
        )
    return payload


def capture_authored_records(assembly: Any) -> dict[str, Any]:
    """Snapshot the records an author declared, before a compiler replaces them."""

    records = getattr(assembly, "parameter_records", {}) or {}
    return {
        key: records[key] for key in AUTHORED_RECORDS if key in records
    }


def restore_authored_records(
    assembly: Any, captured: dict[str, Any]
) -> dict[str, Any]:
    """Put authored evidence back onto a freshly compiled assembly.

    A record the compiler produced for itself wins: if the new design declares
    its own requirements, those are the design's requirements and the old ones
    would be describing a machine that no longer exists. Everything else is
    restored, and the report says which was which.
    """

    records = getattr(assembly, "parameter_records", None)
    if records is None:  # pragma: no cover - every Assembly has them
        return {"restored": [], "kept_from_compiler": [], "dropped": []}
    restored: list[str] = []
    kept: list[str] = []
    for key, value in captured.items():
        if key in records and records[key]:
            kept.append(key)
            continue
        records[key] = value
        restored.append(key)
    return {
        "restored": sorted(restored),
        "kept_from_compiler": sorted(kept),
        "note": (
            "authored evidence (requirements, nets, homing, torques, loads) "
            "carried across the recompile; where the compiler produced its own, "
            "the compiler's wins because it describes the design that now exists"
        ),
    }


__all__ = [
    "AUTHORED_RECORDS",
    "SpecificationError",
    "capture_authored_records",
    "load_specification",
    "restore_authored_records",
]
