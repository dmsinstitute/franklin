"""FEL is the contract/evidence layer around the real co-design compiler."""

from __future__ import annotations

import pytest

from physical_agent.fel.codesign import compile_program
from physical_agent.fel.emit import round_trip
from physical_agent.fel.model import CompilerProgram, Design, FelError, Requirement

from tests.unit.test_codesign_pipeline import _chain_spec, _end_effector_spec


def _spec() -> dict:
    return {
        "id": "fel_generic_chain",
        "name": "FEL generic chain",
        "functional_morphology": _chain_spec(),
        "morphology_contract": {"dof_count_min": 1},
        "drive_policy": {"require_grounded_components": True},
        "end_effector_program": _end_effector_spec(),
        "maximum_iterations": 2,
        "require_packaging_pass": True,
        "random_seed": 71,
    }


def _design(*, bindings: dict[str, str] | None = None) -> Design:
    return Design(
        name="fel_generic_chain",
        requirements=[Requirement(
            name="one_movable_joint",
            statement="the mechanism has at least one movable joint",
            category="functional",
            demands="simulated",
        )],
        compiler_programs=[CompilerProgram(
            identifier="generic_chain",
            compiler="franklin.codesign.v1",
            specification=_spec(),
            requirement_bindings=bindings or {"one_movable_joint": "morph_dof_count"},
        )],
    )


def test_compiler_program_round_trips_as_fel_source() -> None:
    design = _design()

    emitted = round_trip(design)

    assert emitted["ok"] is True
    assert 'compile generic_chain {' in emitted["source"]
    assert '"franklin.codesign.v1"' in emitted["source"]


def test_fel_compiles_codesign_and_preserves_estimated_evidence_honesty() -> None:
    design = _design()

    assembly, result, graph = compile_program(design)

    assert result["compiler_passed"] is True
    assert len(assembly.instances) > 0
    assert result["physical_validation"] is False
    assert result["codesign"]["random_seed"] == 71
    assert result["output_fel_sha256"] == design.content_sha256()
    assert len(result["compiler_evidence"]) == 3
    assert len(graph.nodes) >= 4

    # The morphology verifier passed, but it is only estimated code evidence.
    # FEL therefore refuses to upgrade it to the authored simulated demand.
    row = next(
        item for item in result["coverage"]["rows"]
        if item["requirement"] == "one_movable_joint"
    )
    assert row["status"] == "unsupported"
    assert "weaker" in row["reason"]
    assert result["fel_releasable"] is False


def test_unknown_requirement_binding_refuses_without_mutating_the_fel_design() -> None:
    design = _design(bindings={"not_declared": "morph_dof_count"})
    before = design.content_sha256()

    with pytest.raises(FelError, match="unknown FEL requirements"):
        compile_program(design)

    assert design.content_sha256() == before
