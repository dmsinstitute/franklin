"""Assembly compiled to an executable procedure, and run.

The claim worth testing is narrow and specific: this finds faults that a
check on the finished design *cannot*. In the final state every part is exactly
where it belongs and nothing overlaps, so interference is silent by
construction. Whether the part could be brought there past what was already
fitted is a property of the order, not of the geometry — and the test that
proves the difference is the same geometry assembled two ways.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.analysis import analyse
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.faults import FAULT_CODES
from physical_agent.hardware.procedure import (
    GeometricBackend,
    Operation,
    Procedure,
    compile_procedure,
    execute,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform

pytestmark = pytest.mark.slow


# --- the IR ------------------------------------------------------------------ #


def test_a_design_compiles_to_ordered_operations() -> None:
    assembly = build_sample("robot-arm")
    procedure = compile_procedure(assembly)

    assert len(procedure.operations) == len(assembly.instances)
    seen: set[str] = set()
    for operation in procedure.operations:
        # Nothing is fitted before what it attaches to.
        if operation.target:
            assert operation.target in seen, (
                f"{operation.subject} is fitted before its parent "
                f"{operation.target}"
            )
        seen.add(operation.subject)


def test_operations_carry_preconditions_not_prose() -> None:
    procedure = compile_procedure(build_sample("robot-arm"))
    mated = [op for op in procedure.operations if op.target]
    assert mated
    for operation in mated:
        kinds = {condition.kind for condition in operation.preconditions}
        assert "part_present" in kinds
        assert kinds & {"approach_clear", "tool_access"}


def test_the_procedure_fingerprint_is_stable() -> None:
    first = compile_procedure(build_sample("desk"))
    second = compile_procedure(build_sample("desk"))
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != compile_procedure(
        build_sample("robot-arm")
    ).fingerprint


def test_every_code_the_backend_emits_is_in_the_shared_vocabulary() -> None:
    for code in ("approach_blocked", "fastener_blocked", "precondition_unmet"):
        assert code in FAULT_CODES


# --- the check a final-state pass cannot make -------------------------------- #


def _boxed_in(order_first: str) -> Assembly:
    """A peg in a slot with a lid over it. Fitting the lid first traps the peg.

    Both orders produce identical finished geometry — the parts do not overlap
    either way — so interference passes on both. Only one of them can actually
    be built.
    """

    assembly = Assembly(id=f"boxed_{order_first}", name="boxed", free_standing=False)
    assembly.add(
        "base", build("panel", width_m=0.20, depth_m=0.20, thickness_m=0.01,
                      material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    parts = {
        # The peg sits on the base, arriving from above.
        "peg": (
            build("tslot_extrusion", length_m=0.05),
            Transform(position_m=(0.0, 0.0, 0.030)),
        ),
        # The lid is a roof 5 mm over the peg: no overlap, no way past.
        "lid": (
            build("panel", width_m=0.20, depth_m=0.20, thickness_m=0.01,
                  material="6061-T6 aluminium"),
            Transform(position_m=(0.0, 0.0, 0.065)),
        ),
    }
    second = "lid" if order_first == "peg" else "peg"
    for name in (order_first, second):
        part, where = parts[name]
        assembly.add(name, part, world_transform=where)
    return assembly


def test_the_finished_geometry_is_clear_in_both_orders() -> None:
    """The control: interference cannot tell these two apart."""

    for first in ("peg", "lid"):
        report = analyse(_boxed_in(first))
        assert report["interference"]["passed"], (
            "the parts do not overlap in either order; that is the point"
        )


def test_the_procedure_check_depends_on_the_order() -> None:
    """Same geometry, two orders, different verdicts.

    Every instance here is anchored, so ``compile_procedure`` cannot derive an
    order from mates — the operations are written directly, which is also what
    an agent authoring a procedure would do.
    """

    def run(sequence: list[str]) -> list[str]:
        assembly = _boxed_in(sequence[1])
        procedure = Procedure(
            assembly_id=assembly.id,
            operations=[
                Operation(
                    id=f"op{index}", kind="place", subject=name,
                    target="base" if name != "base" else "",
                    approach=(0.0, 0.0, -1.0),
                    preconditions=[
                        {"kind": "approach_clear", "subject": name, "target": "base"}
                    ] if name != "base" else [],
                )
                for index, name in enumerate(sequence)
            ],
        )
        report = execute(procedure, GeometricBackend(assembly), assembly)
        return [f"{f.code}:{'/'.join(f.instances)}" for f in report.faults]

    good = run(["base", "peg", "lid"])
    bad = run(["base", "lid", "peg"])

    assert good == [], f"fitting the peg before the lid is buildable: {good}"
    assert any(item.startswith("approach_blocked:peg") for item in bad), (
        f"fitting the lid first traps the peg, and that must be reported: {bad}"
    )


def test_the_blocking_part_is_named() -> None:
    """'It fouls something' is not actionable; the part to move must be named."""

    assembly = build_sample("linear-axis")
    report = execute(
        compile_procedure(assembly), GeometricBackend(assembly), assembly
    )
    blocked = [f for f in report.faults if f.code == "approach_blocked"]
    assert blocked, "the lead-screw nut cannot arrive radially onto its screw"
    fault = blocked[0]
    assert len(fault.instances) == 2, "the subject and what it hit"
    assert fault.instances[0] == "nut" and fault.instances[1] == "screw"
    assert fault.measured > 0 and fault.unit == "m^3"


def test_a_precondition_out_of_order_is_reported() -> None:
    assembly = build_sample("robot-arm")
    procedure = compile_procedure(assembly)
    # Move the last operation to the front: its parent is now unfitted.
    reordered = Procedure(
        assembly_id=assembly.id,
        operations=[procedure.operations[-1], *procedure.operations[:-1]],
    )
    report = execute(reordered, GeometricBackend(assembly), assembly)
    codes = report.by_code()
    assert codes.get("precondition_unmet", 0) >= 1
    assert not report.passed


def test_an_empty_procedure_does_not_pass() -> None:
    """Nothing to run is not the same as nothing wrong."""

    assembly = build_sample("desk")
    report = execute(Procedure(assembly_id=assembly.id), GeometricBackend(assembly),
                     assembly)
    assert not report.passed
    assert report.errored_checks


def test_execution_reports_every_failing_operation() -> None:
    """An agent wants the whole list, not one round trip per problem."""

    assembly = build_sample("robot-arm")
    procedure = compile_procedure(assembly)
    scrambled = Procedure(
        assembly_id=assembly.id, operations=list(reversed(procedure.operations))
    )
    report = execute(scrambled, GeometricBackend(assembly), assembly)
    assert report.by_code().get("precondition_unmet", 0) > 1


# --- plans an agent wrote, judged against the machine ------------------------ #


def _arm_with_workpiece() -> Assembly:
    """The arm, plus a block inside its envelope and one well outside it."""

    assembly = build_sample("robot-arm")
    # Placed where the arm's own forward kinematics say the tool can be, not
    # at a point that looks plausible. A fixture that guesses at reachability
    # tests the guess.
    from physical_agent.hardware.kinematics import tool_frame

    reachable = tool_frame(
        assembly, "tool", {"turret": 0.0, "upper_arm": 0.3, "forearm": -0.8}
    ).position_m
    assembly.add(
        "block", build("panel", width_m=0.03, depth_m=0.03, thickness_m=0.02,
                       material="6061-T6 aluminium"),
        world_transform=Transform(position_m=tuple(reachable)),
    )
    assembly.add(
        "far_block", build("panel", width_m=0.03, depth_m=0.03, thickness_m=0.02,
                           material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.90, 0.0, 0.42)),
    )
    return assembly


def _plan(assembly: Assembly, operations: list[Operation]) -> Procedure:
    return Procedure(assembly_id=assembly.id, operations=operations)


def test_a_plan_the_machine_can_do_reports_nothing() -> None:
    """A move to a point the arm's own kinematics reach must be clean.

    Deliberately a move rather than a grasp: a grasp also has to be
    collision-free at a standoff, and this arm is tight enough that finding one
    would be testing the fixture rather than the backend.
    """

    from physical_agent.hardware.procedure import KinematicBackend
    from physical_agent.hardware.robotics import reachable_pose

    assembly = _arm_with_workpiece()
    # Ask the solver where it can actually get to, rather than deriving a point
    # from forward kinematics and assuming it is reachable. It often is not:
    # the IK is collision-aware and much of this arm's nominal envelope needs
    # poses where the forearm passes through the column, so a point that FK
    # produces can still be several millimetres outside the *usable* workspace.
    solution = reachable_pose(
        assembly, "tool", (-0.106, 0.004, 0.477), tolerance_m=0.005
    )
    where = tuple(solution.achieved_position_m)
    procedure = _plan(assembly, [
        Operation(id="p1", kind="move", target_m=tuple(where)),
    ])
    report = execute(procedure, KinematicBackend(assembly, tool="tool"), assembly)
    assert report.passed, [f.detail for f in report.faults]


def test_an_out_of_reach_target_says_how_far_short() -> None:
    """'Cannot reach' is not actionable; 596 mm short is."""

    from physical_agent.hardware.procedure import KinematicBackend

    assembly = _arm_with_workpiece()
    procedure = _plan(assembly, [
        Operation(id="p1", kind="move", target_m=(0.80, 0.0, 0.42)),
    ])
    report = execute(procedure, KinematicBackend(assembly, tool="tool"), assembly)

    assert not report.passed
    fault = report.faults[0]
    assert fault.code == "reach_fail"
    assert fault.measured > 0.3, "the arm reaches about 208 mm"
    assert fault.residual == pytest.approx(fault.measured - fault.required)
    assert "tool" in fault.instances


def test_grasping_twice_without_releasing_is_caught() -> None:
    """Bookkeeping the machine would obey and the plan got wrong."""

    from physical_agent.hardware.procedure import KinematicBackend

    assembly = _arm_with_workpiece()
    procedure = _plan(assembly, [
        Operation(id="p1", kind="grasp", subject="block"),
        Operation(id="p2", kind="grasp", subject="block"),
    ])
    report = execute(procedure, KinematicBackend(assembly, tool="tool"), assembly)

    # The bookkeeping fault must appear even though the grasp is also out of
    # reach: a physical failure must not mask a logical one.
    inconsistent = [f for f in report.faults if f.code == "plan_inconsistent"]
    assert inconsistent, [f.detail for f in report.faults]
    assert "while still holding" in inconsistent[0].detail


def test_releasing_nothing_is_caught() -> None:
    from physical_agent.hardware.procedure import KinematicBackend

    assembly = _arm_with_workpiece()
    report = execute(
        _plan(assembly, [Operation(id="p1", kind="release")]),
        KinematicBackend(assembly, tool="tool"), assembly,
    )
    assert [f.code for f in report.faults] == ["plan_inconsistent"]
    assert "nothing held" in report.faults[0].detail


def test_a_part_that_is_not_in_the_design_is_named_not_simulated() -> None:
    """Caught before anything expensive runs, and it lists what does exist."""

    from physical_agent.hardware.procedure import KinematicBackend

    assembly = _arm_with_workpiece()
    report = execute(
        _plan(assembly, [Operation(id="p1", kind="grasp", subject="ghost")]),
        KinematicBackend(assembly, tool="tool"), assembly,
    )
    assert [f.code for f in report.faults] == ["plan_inconsistent"]
    assert "not an instance" in report.faults[0].detail


def test_a_design_fault_and_a_plan_fault_are_different_codes() -> None:
    """One says change the robot, the other says change what you asked it."""

    from physical_agent.hardware.procedure import KinematicBackend

    assembly = _arm_with_workpiece()
    plan_report = execute(
        _plan(assembly, [Operation(id="p1", kind="move", target_m=(0.9, 0.0, 0.42))]),
        KinematicBackend(assembly, tool="tool"), assembly,
    )
    build_report = execute(
        compile_procedure(assembly), GeometricBackend(assembly), assembly
    )
    assert {f.code for f in plan_report.faults} == {"reach_fail"}
    assert "reach_fail" not in {f.code for f in build_report.faults}


# --- the instructions are the deliverable ------------------------------------ #


def test_the_instruction_stream_marks_the_step_that_cannot_be_done() -> None:
    """A fault listed separately from its step is a footnote; attached, it acts."""

    from physical_agent.hardware.procedure import instruction_stream

    stream = instruction_stream(build_sample("linear-axis"))
    assert stream["buildable"] is False
    assert stream["operation_count"] == len(build_sample("linear-axis").instances)
    assert "gripper" in stream["tools_required"]

    blocked = [row for row in stream["operations"] if not row["feasible"]]
    assert [row["subject"] for row in blocked] == ["nut"]
    assert blocked[0]["faults"][0]["code"] == "approach_blocked"
    # And every other step is marked usable rather than left ambiguous.
    assert all(row["feasible"] for row in stream["operations"]
               if row["subject"] != "nut")


def test_a_buildable_design_says_so() -> None:
    from physical_agent.hardware.procedure import instruction_stream

    stream = instruction_stream(build_sample("desk"))
    assert stream["buildable"] is True
    assert stream["faults"] == []


def test_unchecked_output_does_not_claim_a_verdict() -> None:
    """Skipping the check must read as unknown, not as buildable."""

    from physical_agent.hardware.procedure import instruction_stream

    stream = instruction_stream(build_sample("linear-axis"), check=False)
    assert stream["checked"] is False
    assert stream["buildable"] is None
    assert stream["operations"]


def test_both_renderings_come_from_one_compile() -> None:
    """Text and JSON must not be able to disagree about what to do."""

    from physical_agent.hardware.procedure import (
        instruction_stream,
        instructions_markdown,
    )

    assembly = build_sample("linear-axis")
    stream = instruction_stream(assembly)
    text = instructions_markdown(assembly)

    assert stream["fingerprint"] in text
    for row in stream["operations"]:
        assert f"`{row['subject']}`" in text
    assert "⚠" in text, "the blocked step must be visible in the prose too"
    assert "Nothing here has been built" in text
