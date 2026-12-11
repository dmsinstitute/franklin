import pytest

from physical_agent.core import (
    AssemblyState,
    Condition,
    Effect,
    Operation,
    ValidationStatus,
    apply_operation,
    evaluate_condition,
)


def operation(
    operation_id: str,
    *,
    preconditions: list[Condition],
    effects: list[Effect],
) -> Operation:
    return Operation(
        id=operation_id,
        description=operation_id.replace("_", " "),
        actor="dual_arm_benchmark_v1",
        preconditions=preconditions,
        effects=effects,
    )


def test_initial_cover_order_exposes_inaccessible_fastener_and_repair_passes() -> None:
    initial = AssemblyState(
        values={"rail": {"fastener_accessible": True, "fasteners_tight": False}}
    )
    cover = operation(
        "install_cable_cover",
        preconditions=[],
        effects=[Effect(path="values.rail.fastener_accessible", value=False)],
    )
    tighten = operation(
        "tighten_rail",
        preconditions=[
            Condition(
                path="values.rail.fastener_accessible",
                value=True,
                code="fastener_inaccessible",
            )
        ],
        effects=[Effect(path="values.rail.fasteners_tight", value=True)],
    )

    covered, cover_record = apply_operation(initial, cover)
    unchanged, failed = apply_operation(covered, tighten)
    assert cover_record.status == ValidationStatus.PASS
    assert failed.status == ValidationStatus.FAIL
    assert failed.checks[0].code == "fastener_inaccessible"
    assert unchanged == covered

    tightened, tighten_record = apply_operation(initial, tighten)
    final, final_cover = apply_operation(tightened, cover)
    assert tighten_record.status == ValidationStatus.PASS
    assert final_cover.status == ValidationStatus.PASS
    assert final.values["rail"]["fasteners_tight"] is True
    assert final.applied_operations == ["tighten_rail", "install_cable_cover"]
    assert tighten_record.before_hash != tighten_record.after_hash
    assert tighten_record.diffs


def test_state_paths_reject_ambiguous_or_reserved_targets() -> None:
    with pytest.raises(ValueError, match="string_pattern_mismatch"):
        Condition(path="values..rail", value=True)
    with pytest.raises(ValueError, match="dunder"):
        Condition(path="values.__class__", value=True)
    with pytest.raises(ValueError, match="effect paths must target"):
        Effect(path="revision", value=99)


def test_condition_type_mismatches_fail_closed_without_executing_code() -> None:
    state = AssemblyState(values={"count": 4, "enabled": True})
    assert not evaluate_condition(
        state,
        Condition(path="values.count", operator="contains", value=4),
    )
    assert not evaluate_condition(
        state,
        Condition(path="values.enabled", operator="eq", value=1),
    )
    assert not evaluate_condition(
        state,
        Condition(path="values.count", operator="lt", value="five"),
    )


def test_effect_path_collision_rolls_back_with_machine_readable_failure() -> None:
    state = AssemblyState(values={"rail": True})
    candidate, record = apply_operation(
        state,
        operation(
            "invalid_nested_write",
            preconditions=[],
            effects=[Effect(path="values.rail.fastener", value="tight")],
        ),
    )
    assert candidate is state
    assert record.status == ValidationStatus.FAIL
    assert record.checks[-1].code == "effect_application_failed"
    assert record.before_hash == record.after_hash


def test_set_membership_effects_are_typed_and_diffed() -> None:
    state = AssemblyState()
    candidate, record = apply_operation(
        state,
        operation(
            "install_rail",
            preconditions=[],
            effects=[
                Effect(
                    path="installed_components",
                    operator="add",
                    value="linear_rail",
                )
            ],
        ),
    )
    assert candidate.installed_components == {"linear_rail"}
    assert record.status == ValidationStatus.PASS
    assert any(item.path == "installed_components" for item in record.diffs)
