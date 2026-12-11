"""The executable bridge between FEL contracts and Franklin co-design.

FEL owns the requirements, evidence and assumptions.  Franklin owns the
constructive geometry, grounded component selection and estimated physical
checks.  This module deliberately joins those responsibilities at one typed
boundary instead of translating a morphology into a second, lossy language.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .bridge import design_from_assembly, ingest_requirement_report
from .evidence import EvidenceGraph, EvidenceNode
from .model import Assumption, CompilerProgram, Design, FelError, Requirement, elaborate

COMPILER_ID = "franklin.codesign.v1"


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def list_programs(design: Design) -> list[dict[str, Any]]:
    """List physical compiler programs embedded in a FEL design."""

    return [
        {
            "identifier": item.identifier,
            "compiler": item.compiler,
            "specification_sha256": _hash(item.specification),
            "requirement_bindings": dict(item.requirement_bindings),
            "note": item.note,
        }
        for item in design.compiler_programs
    ]


def add_program(design: Design, program: CompilerProgram | dict[str, Any]) -> CompilerProgram:
    """Attach or replace a compiler program by stable identifier."""

    resolved = (
        program if isinstance(program, CompilerProgram) else CompilerProgram.model_validate(program)
    )
    existing = design.compiler_program(resolved.identifier)
    if existing is None:
        design.compiler_programs.append(resolved)
    else:
        index = design.compiler_programs.index(existing)
        design.compiler_programs[index] = resolved
    return resolved


def _resolve(design: Design, identifier: str = "") -> tuple[CompilerProgram, Any]:
    from ..hardware.codesign import CoDesignSpec

    programs = [item for item in design.compiler_programs if item.compiler == COMPILER_ID]
    if identifier:
        program = design.compiler_program(identifier)
        if program is None:
            available = [item.identifier for item in programs]
            raise FelError(f"no compiler program {identifier!r}; available: {available}")
    elif len(programs) == 1:
        program = programs[0]
    elif not programs:
        raise FelError(f"no {COMPILER_ID!r} program is embedded in this FEL design")
    else:
        raise FelError(
            "more than one Franklin co-design program is present; name program_id explicitly"
        )
    if program.compiler != COMPILER_ID:
        raise FelError(
            f"compiler program {program.identifier!r} targets {program.compiler!r}, "
            f"not {COMPILER_ID!r}"
        )
    requirement_names = {item.name for item in design.requirements}
    unknown = sorted(set(program.requirement_bindings) - requirement_names)
    if unknown:
        raise FelError(
            f"program {program.identifier!r} binds unknown FEL requirements {unknown}; "
            "declare them before compiling"
        )
    try:
        specification = CoDesignSpec.model_validate(program.specification)
    except ValueError as error:
        raise FelError(f"invalid Franklin co-design specification: {error}") from error
    return program, specification


def _replace_physical_projection(
    design: Design, assembly: Any, program: CompilerProgram
) -> list[str]:
    """Register compiler requirements without duplicating non-FEL CAD state.

    ``CompilerProgram.specification`` is the durable physical source. Franklin
    owns the generated assembly/artifact hash; copying its CAD projection into
    FEL would create a second geometry serialisation which the source language
    cannot faithfully emit. Exact compiler input + output hashes are therefore
    the correspondence, while requirements remain native FEL objects.
    """

    projected = design_from_assembly(assembly, name=design.name)
    projected_ids = {item.name for item in projected.requirements}
    missing_targets = sorted(set(program.requirement_bindings.values()) - projected_ids)
    if missing_targets:
        raise FelError(
            f"program {program.identifier!r} binds requirements the compiled "
            f"machine did not produce: {missing_targets}"
        )

    # The formal contract remains the source of truth. Actual geometry and
    # component topology are regenerated from the embedded co-design source.
    # Matching happens only by exact identifier or explicit binding — never by
    # similar prose.
    bound_targets = set(program.requirement_bindings.values())
    known = {item.name for item in design.requirements}
    added: list[str] = []
    for requirement in projected.requirements:
        if requirement.name in bound_targets or requirement.name in known:
            continue
        # The source syntax has no requirement-note clause. Provenance belongs
        # in generated evidence, so never add a field that `.fel` cannot retain.
        design.requirements.append(requirement.model_copy(update={"note": ""}))
        known.add(requirement.name)
        added.append(requirement.name)
    return added


def _record_model_assumption(
    design: Design, *, program: CompilerProgram, source_sha256: str
) -> str:
    name = f"franklin_codesign_{program.identifier}"
    statement = (
        f"Franklin co design program {program.identifier} at specification "
        f"sha_{_hash(program.specification)} produced FEL source sha_{source_sha256}"
    )
    present = design.assumption(name)
    if present is None:
        design.assumptions.append(Assumption(name=name, statement=statement))
    elif present.statement != statement:
        present.statement = statement
        present.revision += 1
    return name


def _remapped_requirement_report(report: Any, bindings: dict[str, str]) -> dict[str, Any]:
    reverse = {target: source for source, target in bindings.items()}
    payload = (
        report.requirements.as_dict()
        if hasattr(report.requirements, "as_dict")
        else dict(report.requirements)
    )
    rows = []
    for row in payload.get("results", []):
        copied = dict(row)
        copied["id"] = reverse.get(copied.get("id", ""), copied.get("id", ""))
        rows.append(copied)
    return {**payload, "results": rows}


def _coverage_releasable(coverage: dict[str, Any]) -> bool:
    return all(item.get("status") == "satisfied" for item in coverage.get("rows", []))


def _compiler_verification_requirements(
    design: Design, program: CompilerProgram, report: Any
) -> list[str]:
    """Make compiler completion an inspectable claim, not a UI status chip."""

    definitions: tuple[tuple[str, str], ...] = (
        ("converged", "the co design selection rebuild loop converged"),
        ("packaging", "the co design joint packaging check holds"),
        ("structural", "the co design structural gate holds"),
    )
    if report.dynamics.get("requested"):
        definitions += (
            ("dynamics", "the explicitly requested co design dynamic experiment holds"),
        )
    known = {item.name for item in design.requirements}
    added = []
    for suffix, statement in definitions:
        name = f"codesign_{program.identifier}_{suffix}"
        if name in known:
            continue
        design.requirements.append(Requirement(
            name=name,
            statement=statement,
            category="verification",
            demands="assumed",
        ))
        added.append(name)
    return added


def _compiler_verdict_nodes(
    graph: EvidenceGraph,
    report: Any,
    program: CompilerProgram,
) -> list[str]:
    holds = {
        "converged": bool(report.converged),
        "packaging": bool(report.packaging.get("passed")),
        "structural": bool(report.structural.get("passed")),
    }
    if report.dynamics.get("requested"):
        holds["dynamics"] = bool(report.dynamics.get("passed"))
    nodes = []
    model = graph.design.assumption("franklin_model")
    under = {"franklin_model": model.revision} if model is not None else {}
    for suffix, verdict in holds.items():
        requirement = f"codesign_{program.identifier}_{suffix}"
        if requirement not in {item.name for item in graph.design.requirements}:
            continue
        node = graph.add(EvidenceNode(
            identifier=f"franklin.codesign:{program.identifier}:{suffix}",
            kind="solver",
            assurance="assumed",
            source=f"franklin.codesign:{program.identifier}",
            supports=[requirement],
            under=under,
            detail=("estimated co-design compiler verdict; physical validation "
                    "remains false"),
            provenance={"report_sha256": report.artifact_sha256, "verdict": verdict},
            holds=verdict,
        ))
        nodes.append(node.identifier)
    return nodes


def integrate_compiled(
    design: Design,
    program: CompilerProgram,
    assembly: Any,
    report: Any,
    *,
    source_sha256: str,
) -> dict[str, Any]:
    """Attach a completed Franklin compilation to the same FEL design.

    Co-design reports are estimated.  Their requirement evidence therefore
    enters FEL as ``assumed`` rather than being promoted to a simulated,
    bounded, or tested claim merely because a compiler returned a green flag.
    """

    added_requirements = _replace_physical_projection(design, assembly, program)
    added_requirements.extend(_compiler_verification_requirements(design, program, report))
    model_assumption = _record_model_assumption(
        design, program=program, source_sha256=source_sha256
    )
    graph = EvidenceGraph(design).ingest_design()
    ingested = ingest_requirement_report(
        design,
        _remapped_requirement_report(report, program.requirement_bindings),
        graph=graph,
        status="estimated",
        source=f"franklin.codesign:{program.identifier}",
    )
    compiler_nodes = _compiler_verdict_nodes(graph, report, program)
    coverage = graph.coverage()
    result = {
        "schema": "fel.codesign.compile.v1",
        "program_id": program.identifier,
        "compiler": program.compiler,
        "source_fel_sha256": source_sha256,
        "specification_sha256": _hash(program.specification),
        "output_fel_sha256": "",
        "output_design_sha256": report.output_design_sha256,
        "codesign": report.as_dict(),
        "added_requirements": added_requirements,
        "model_assumption": model_assumption,
        "evidence": {key: value for key, value in ingested.items() if key != "graph"},
        "compiler_evidence": compiler_nodes,
        "coverage": coverage,
        "compiler_passed": bool(report.passed),
        "fel_releasable": _coverage_releasable(coverage),
        "fidelity": "estimated_coupled_rigid_body_codesign",
        "physical_validation": False,
        "note": (
            "A compiler pass is not a physical validation. Co-design evidence is "
            "recorded at FEL's assumed level until a bound, validated simulation, "
            "or physical test is attached with its real provenance."
        ),
    }
    result["output_fel_sha256"] = design.content_sha256()
    result["artifact_sha256"] = _hash(result)
    return result


def compile_program(
    design: Design, program_id: str = ""
) -> tuple[Any, dict[str, Any], EvidenceGraph]:
    """Compile one embedded Franklin co-design request into the FEL design."""

    source_sha256 = design.content_sha256()
    elaboration = elaborate(design)
    errors = [row for row in elaboration["diagnostics"] if row["severity"] == "error"]
    if errors:
        raise FelError(
            "FEL design has elaboration errors and cannot drive a physical compiler: "
            + "; ".join(f"{row['code']} at {row['where']}" for row in errors)
        )
    program, specification = _resolve(design, program_id)
    from ..hardware.codesign import compile_codesign

    assembly, report = compile_codesign(specification)
    result = integrate_compiled(
        design, program, assembly, report, source_sha256=source_sha256
    )
    # Rebuild the live graph for callers such as MCP. The result above remains
    # JSON-only, while the registry needs actual evidence nodes for later
    # coverage, release and staleness checks.
    graph = EvidenceGraph(design).ingest_design()
    ingested = ingest_requirement_report(
        design,
        _remapped_requirement_report(report, program.requirement_bindings),
        graph=graph,
        status="estimated",
        source=f"franklin.codesign:{program.identifier}",
    )
    result["compiler_evidence"] = _compiler_verdict_nodes(graph, report, program)
    result["evidence"] = {key: value for key, value in ingested.items() if key != "graph"}
    result["coverage"] = graph.coverage()
    result["fel_releasable"] = _coverage_releasable(result["coverage"])
    result["output_fel_sha256"] = design.content_sha256()
    result["artifact_sha256"] = _hash(
        {key: value for key, value in result.items() if key != "artifact_sha256"}
    )
    return assembly, result, graph


__all__ = [
    "COMPILER_ID",
    "add_program",
    "compile_program",
    "integrate_compiled",
    "list_programs",
]
