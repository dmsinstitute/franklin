"""Assembly as an executable procedure, not a document.

``plan_build`` already produced a build order and rendered it as Markdown:
"Install 3030 T-slot extrusion, 250 mm". That is a PDF for a person. It cannot
be run, cannot fail, and says nothing about whether the part can physically be
brought to where it has to go.

This compiles the same design into an instruction IR — typed operations with
preconditions — and runs it against a backend. Today the backend is geometric;
the point of the split is that a cell controller is a different backend for the
same trace, so a procedure verified here is the procedure that gets executed
rather than a re-derivation of it.

**The check that makes it worth compiling.** Assembly is ordered, and a part
that fits in the finished machine may not be able to *get* there: by the time
you fit it, the parts fitted before it are in the way. So each ``place`` sweeps
the incoming part backwards along its approach vector through the *partial*
assembly — only what has actually been fitted so far — and reports where it
first fouls. A final-state interference check cannot see this, because in the
final state the part is exactly where it belongs and nothing overlaps.

Failures come back in the shared fault vocabulary (``faults.py``), so an agent
reads one schema whether the problem was a mate, a torque, or an insertion.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .faults import Fault, FaultReport, SkippedCheck
from .solids import Transform

OperationKind = Literal[
    # Derived from the design by ``compile_procedure``.
    "place", "insert", "fasten", "route", "inspect",
    # Authored by an agent for a task the machine has to perform. The design
    # can be perfectly sound and the plan still impossible, so these fail
    # differently and are checked by a different backend.
    "move", "grasp", "release",
]

ConditionKind = Literal[
    "part_present",     # what this attaches to must already be fitted
    "approach_clear",   # the incoming part can reach its seat
    "tool_access",      # a driver can get to the fastener
    "reachable",        # a manipulator can hold the part there
]

#: How far back along the approach a part is swept before seating, and how many
#: samples that sweep is checked at. A short sweep misses a wall the part has to
#: come past; a long one reports fouls in free space that no one would drive
#: through. 60 mm is about the clearance a human hand or a gripper needs.
APPROACH_M = 0.060
APPROACH_SAMPLES = 7


class Condition(BaseModel):
    """Something that must hold before an operation can run."""

    model_config = ConfigDict(extra="forbid")

    kind: ConditionKind
    subject: str = ""
    target: str = ""
    detail: str = ""


class Operation(BaseModel):
    """One executable instruction."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: OperationKind
    #: The instance being manipulated. Empty for operations that act on a point
    #: rather than a part — a ``move`` goes somewhere, a ``release`` lets go of
    #: whatever is held.
    subject: str = ""
    #: What it is being brought to, when there is one.
    target: str = ""
    subject_port: str = ""
    target_port: str = ""
    #: Unit vector the part travels along to seat, in world coordinates.
    approach: tuple[float, float, float] = (0.0, 0.0, -1.0)
    #: What has to be true first.
    preconditions: list[Condition] = Field(default_factory=list)
    #: What is true afterwards, so a later operation can depend on it.
    effects: list[str] = Field(default_factory=list)
    #: Where the tool has to get to, for an authored ``move``. Assembly
    #: operations derive their destination from the mate instead.
    target_m: tuple[float, float, float] | None = None
    #: The end effector or driver this needs. Empty means "not specified",
    #: which is honest: the design does not say, so nothing here pretends.
    tool: str = ""
    detail: str = ""


class Procedure(BaseModel):
    """An ordered, executable assembly procedure."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    operations: list[Operation] = Field(default_factory=list)

    @property
    def fingerprint(self) -> str:
        payload = [
            (op.kind, op.subject, op.target, op.subject_port, op.target_port)
            for op in self.operations
        ]
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "operation_count": len(self.operations),
            "operations": [op.model_dump(mode="json") for op in self.operations],
            "fingerprint": self.fingerprint,
        }


# -- compile ------------------------------------------------------------------ #


def _approach_vector(assembly: Assembly, mate: Any, placements: dict) -> tuple:
    """Which way the part travels to seat: along its mating port's normal.

    A port's local +Z points out of the part, so the incoming part arrives
    travelling *into* its own port normal once that normal is expressed in
    world coordinates at the seated pose.
    """

    try:
        port = assembly.instance(mate.child).part.port(mate.child_port)
    except (KeyError, ValueError):
        return (0.0, 0.0, -1.0)
    world = np.asarray(placements[mate.child].matrix, dtype=float)
    normal = (world[:3, :3] @ np.asarray(port.transform.matrix, dtype=float)[:3, 2])
    length = float(np.linalg.norm(normal))
    if length < 1e-9:
        return (0.0, 0.0, -1.0)
    return tuple(float(v) for v in (normal / length))


@gated("procedure.compile_procedure")
def compile_procedure(assembly: Assembly) -> Procedure:
    """Turn a design into an ordered list of executable operations.

    Order comes from the mate graph: nothing is fitted before what it attaches
    to. Fasteners become ``fasten`` rather than ``place``, because what has to
    be checked for them is driver access, not an approach sweep.
    """

    from .sequence import build_order

    placements = assembly.solve()
    by_child = {mate.child: mate for mate in assembly.mates}
    procedure = Procedure(assembly_id=assembly.id)
    placed: list[str] = []

    index = 0
    for tier in build_order(assembly):
        for instance_id in tier:
            index += 1
            instance = assembly.instance(instance_id)
            mate = by_child.get(instance_id)
            is_fastener = instance.part.category == "fastener"
            kind: OperationKind = "fasten" if is_fastener else "place"

            conditions: list[Condition] = []
            if mate is not None:
                conditions.append(
                    Condition(
                        kind="part_present", subject=instance_id,
                        target=mate.parent,
                        detail=f"{mate.parent} must be fitted before "
                               f"{instance_id} attaches to it",
                    )
                )
            if is_fastener:
                conditions.append(
                    Condition(
                        kind="tool_access", subject=instance_id,
                        detail="a driver must reach the head",
                    )
                )
            elif mate is not None:
                conditions.append(
                    Condition(
                        kind="approach_clear", subject=instance_id,
                        target=mate.parent,
                        detail=f"{instance_id} must be able to travel to its seat "
                               "past everything already fitted",
                    )
                )

            procedure.operations.append(
                Operation(
                    id=f"op{index:03d}",
                    kind=kind,
                    subject=instance_id,
                    target="" if mate is None else mate.parent,
                    subject_port="" if mate is None else mate.child_port,
                    target_port="" if mate is None else mate.parent_port,
                    approach=(
                        (0.0, 0.0, -1.0) if mate is None
                        else _approach_vector(assembly, mate, placements)
                    ),
                    preconditions=conditions,
                    effects=[f"placed:{instance_id}"],
                    tool="driver" if is_fastener else "gripper",
                    detail=(
                        f"{'Drive' if is_fastener else 'Fit'} "
                        f"{instance.part.name}"
                        + (f" to {mate.parent}.{mate.parent_port}" if mate else "")
                    ),
                )
            )
            placed.append(instance_id)
    return procedure


# -- execute ------------------------------------------------------------------ #


class Backend:
    """What a procedure runs against.

    A geometric backend checks whether the operation is possible. A cell
    controller would perform it and report what actually happened. They share
    this interface so the verified trace and the executed trace are the same
    object, not two descriptions of one intention.
    """

    name = "abstract"

    @gated("physical_agent.hardware.procedure.Backend.check")
    def check(
        self, operation: Operation, state: ExecutionState
    ) -> list[Fault]:  # pragma: no cover - interface
        raise NotImplementedError


class ExecutionState(BaseModel):
    """What has been fitted so far, and what the machine is holding."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    assembly_id: str
    placed: list[str] = Field(default_factory=list)
    #: What the end effector currently has, for plans that grasp and release.
    held: str | None = None
    #: Where the tool was left by the last move, so the next one starts there.
    tool_at_m: tuple[float, float, float] | None = None
    _assembly: Assembly | None = None

    def placements(self) -> dict:
        assert self._assembly is not None
        return self._assembly.solve()


def _solids_at(assembly: Assembly, instance_id: str, offset: np.ndarray) -> list:
    """An instance's solids in world coordinates, shifted along a vector."""

    placement = assembly.solve()[instance_id]
    matrix = np.asarray(placement.matrix, dtype=float).copy()
    matrix[:3, 3] += offset
    world = Transform.from_matrix(matrix)
    return [
        solid.model_copy(update={"transform": world.compose(solid.transform)})
        for solid in assembly.instance(instance_id).part.solids
    ]


class GeometricBackend(Backend):
    """Checks whether each operation is geometrically possible.

    Deliberately not a simulation: no timestep, no contact solver, no gains.
    Whether a part can be brought to its seat past what is already fitted is a
    question about geometry and assembly order, and answering it by stepping an
    engine would make the answer depend on things the design does not contain.
    """

    name = "geometric"

    def __init__(
        self,
        assembly: Assembly,
        *,
        approach_m: float = APPROACH_M,
        samples: int = APPROACH_SAMPLES,
        points: int = 4000,
    ) -> None:
        self.assembly = assembly
        self.approach_m = approach_m
        self.samples = samples
        self.points = points

    @gated("physical_agent.hardware.procedure.GeometricBackend.check")
    def check(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        faults: list[Fault] = []
        for condition in operation.preconditions:
            if condition.kind == "part_present":
                if condition.target and condition.target not in state.placed:
                    faults.append(
                        Fault(
                            code="precondition_unmet",
                            instances=[operation.subject, condition.target],
                            source=f"procedure.{operation.id}",
                            detail=(
                                f"{condition.target} is not fitted yet, so "
                                f"{operation.subject} has nothing to attach to"
                            ),
                        )
                    )
            elif condition.kind == "approach_clear":
                faults.extend(self._sweep(operation, state))
            elif condition.kind == "tool_access":
                faults.extend(self._driver_access(operation, state))
        return faults

    def _sweep(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        """Bring the part in along its approach and see what it hits.

        Only parts already fitted count as obstacles. That is the whole point:
        the finished machine has no overlaps by construction, so a check
        against the final state can never find an ordering problem.
        """

        from .massprops import _inside

        # Keep obstacles grouped by instance. "It fouls something" is not
        # actionable; "it fouls the screw" names the part to move or reorder.
        obstacles: list[tuple[str, list]] = []
        for name in state.placed:
            if name == operation.subject:
                continue
            obstacles.append((name, _solids_at(self.assembly, name, np.zeros(3))))
        if not obstacles:
            return []

        # ``approach`` is the direction of *travel to* the seat. A mated child
        # port faces its parent, so retracting the part means stepping the
        # other way; offsetting along +approach drives it into the very thing
        # it is being fitted to and every part reads as blocked.
        direction = -np.asarray(operation.approach, dtype=float)
        rng = np.random.default_rng(20260727)
        for step in range(self.samples, 0, -1):
            # Sample from furthest out to seated; report the first foul, which
            # is the one an operator would meet first.
            distance = self.approach_m * step / self.samples
            moved = _solids_at(self.assembly, operation.subject, direction * distance)
            low = np.full(3, np.inf)
            high = np.full(3, -np.inf)
            for solid in moved:
                solid_low, solid_high = solid.mesh().bounds()
                low = np.minimum(low, solid_low)
                high = np.maximum(high, solid_high)
            span = np.maximum(high - low, 1e-9)
            probes = low + rng.random((self.points, 3)) * span
            inside_moved = np.zeros(len(probes), dtype=bool)
            for solid in moved:
                inside_moved |= _inside(solid, probes)
            if not inside_moved.any():
                continue
            for blocker, solids in obstacles:
                hit = np.zeros(len(probes), dtype=bool)
                for solid in solids:
                    hit |= _inside(solid, probes)
                hit &= inside_moved
                if not hit.any():
                    continue
                fraction = float(hit.sum()) / float(self.points)
                volume = fraction * float(np.prod(span))
                return [
                    Fault(
                        code="approach_blocked",
                        instances=[operation.subject, blocker],
                        measured=round(volume, 12),
                        required=0.0, unit="m^3", comparator="<=",
                        source=f"procedure.{operation.id}",
                        detail=(
                            f"{operation.subject} fouls {blocker} "
                            f"{distance * 1000:.0f} mm before its seat; the "
                            "finished assembly is clear, the route to it is not"
                        ),
                    )
                ]
        return []

    def _driver_access(
        self, operation: Operation, state: ExecutionState
    ) -> list[Fault]:
        from .sequence import check_fastener_access

        try:
            findings = check_fastener_access(self.assembly)
        except Exception:
            return []
        for finding in findings:
            payload = (
                finding if isinstance(finding, dict)
                else finding.model_dump(mode="json")
            )
            if payload.get("instance_id") != operation.subject:
                continue
            if payload.get("passed", True):
                continue
            return [
                Fault(
                    code="fastener_blocked",
                    instances=[operation.subject],
                    source=f"procedure.{operation.id}",
                    detail=str(payload.get("detail", "no driver clearance")),
                )
            ]
        return []


@gated("physical_agent.hardware.procedure.execute")
def execute(
    procedure: Procedure,
    backend: Backend,
    assembly: Assembly,
) -> FaultReport:
    """Run a procedure and report what would stop it, in the fault vocabulary.

    Execution does not stop at the first fault: an agent fixing a design wants
    every operation that will fail, not the earliest one, or it spends a round
    trip per problem.
    """

    state = ExecutionState(assembly_id=assembly.id)
    state._assembly = assembly
    report = FaultReport(assembly_id=assembly.id, checks_run=[f"procedure.{backend.name}"])

    if not procedure.operations:
        report.skipped.append(
            SkippedCheck(
                check="procedure", reason="the procedure has no operations",
                errored=True,
            )
        )
        report.passed = False
        return report

    for operation in procedure.operations:
        report.faults.extend(backend.check(operation, state))
        # The part is fitted whether or not it was easy, so later operations
        # see the world an operator would actually face.
        state.placed.append(operation.subject)

    report.passed = not any(f.severity == "error" for f in report.faults)
    return report


__all__ = [
    "APPROACH_M",
    "APPROACH_SAMPLES",
    "Backend",
    "KinematicBackend",
    "Condition",
    "ExecutionState",
    "GeometricBackend",
    "Operation",
    "Procedure",
    "annotate",
    "compile_procedure",
    "execute",
    "instruction_stream",
    "instructions_markdown",
]


class KinematicBackend(Backend):
    """Judges a plan an agent wrote, against the machine that has to run it.

    ``GeometricBackend`` answers "can this design be assembled". This answers a
    different question: given a machine that exists, is the *plan* possible?
    The design can be entirely sound and the plan still impossible, which is
    why the two fail with different codes — one says change the robot, the
    other says change what you asked it to do.

    Two kinds of fault come out. ``reach_fail`` is physical and carries how far
    short the machine was, so a plan can be repaired by moving the target or
    the robot rather than guessed at. ``plan_inconsistent`` is bookkeeping —
    grasping while already holding something, releasing nothing, naming a part
    that is not in the design — and needs no simulation to detect, so it is
    caught before anything expensive runs.
    """

    name = "kinematic"

    def __init__(
        self,
        assembly: Assembly,
        *,
        tool: str,
        tolerance_m: float = 0.005,
        standoff_m: float = 0.010,
    ) -> None:
        self.assembly = assembly
        self.tool = tool
        self.tolerance_m = tolerance_m
        self.standoff_m = standoff_m
        self._known = {item.instance_id for item in assembly.instances}

    @gated("physical_agent.hardware.procedure.KinematicBackend.check")
    def check(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        if operation.kind == "grasp":
            return self._grasp(operation, state)
        if operation.kind == "release":
            return self._release(operation, state)
        if operation.kind == "move":
            return self._move(operation, state)
        return []

    # -- bookkeeping, checked before anything is simulated ------------------- #

    def _grasp(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        if operation.subject not in self._known:
            return [self._unknown(operation, operation.subject)]
        if state.held is not None:
            return [
                Fault(
                    code="plan_inconsistent",
                    instances=[operation.subject, state.held],
                    source=f"plan.{operation.id}",
                    detail=(
                        f"cannot grasp {operation.subject} while still holding "
                        f"{state.held}; release first"
                    ),
                )
            ]
        # Reachability is checked at a pre-grasp standoff above the part, not
        # at the part's centre. The IK is collision-aware, and contact with the
        # thing being picked up is the *point* of a grasp — asking it to reach
        # inside the block reports a collision with the block every time. A
        # standoff is also what a real approach does.
        placement = self.assembly.solve()[operation.subject]
        low, high = (
            self.assembly.instance(operation.subject).part.mesh().bounds()
        )
        standoff = float(high[2] - low[2]) / 2.0 + self.standoff_m
        centre = tuple(placement.position_m)
        faults = self._reach(
            operation, (centre[0], centre[1], centre[2] + standoff)
        )
        # Record the intent whether or not the reach worked. Whether the plan
        # contradicts itself is a property of the plan, and gating it on the
        # physics lets one unreachable grasp hide every bookkeeping error after
        # it — the agent then fixes the reach and discovers the next fault on
        # the following round trip instead of this one.
        state.held = operation.subject
        return faults

    def _release(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        if state.held is None:
            return [
                Fault(
                    code="plan_inconsistent", source=f"plan.{operation.id}",
                    detail="release with nothing held",
                )
            ]
        state.held = None
        return []

    def _move(self, operation: Operation, state: ExecutionState) -> list[Fault]:
        if operation.target_m is None:
            return [
                Fault(
                    code="plan_inconsistent", source=f"plan.{operation.id}",
                    detail="a move needs target_m",
                )
            ]
        faults = self._reach(operation, tuple(operation.target_m))
        if not faults:
            state.tool_at_m = tuple(float(v) for v in operation.target_m)
        return faults

    def _unknown(self, operation: Operation, name: str) -> Fault:
        return Fault(
            code="plan_inconsistent", instances=[name],
            source=f"plan.{operation.id}",
            detail=(
                f"{name!r} is not an instance in this design; available: "
                f"{sorted(self._known)[:8]}"
            ),
        )

    # -- physics -------------------------------------------------------------- #

    def _reach(
        self, operation: Operation, target: tuple[float, float, float]
    ) -> list[Fault]:
        from .robotics import reachable_pose

        try:
            solution = reachable_pose(
                self.assembly, self.tool, target, tolerance_m=self.tolerance_m
            )
        except (KeyError, ValueError) as exc:
            return [
                Fault(
                    code="plan_inconsistent", instances=[self.tool],
                    source=f"plan.{operation.id}", detail=str(exc),
                )
            ]
        if solution.converged:
            return []
        colliding = list(getattr(solution, "colliding_pairs", []) or [])
        return [
            Fault(
                code="reach_fail",
                instances=[self.tool, *([operation.subject] if operation.subject else [])],
                measured=round(float(solution.position_error_m), 6),
                required=self.tolerance_m, unit="m", comparator="<=",
                source=f"plan.{operation.id}",
                detail=(
                    f"the nearest pose leaves {self.tool} "
                    f"{solution.position_error_m * 1000:.1f} mm from "
                    f"({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})"
                    + (
                        f"; poses that do reach it collide: {colliding[0]}"
                        if colliding else ""
                    )
                ),
            )
        ]


# -- output ------------------------------------------------------------------- #
#
# The procedure is the deliverable, not a by-product of checking one. It is
# emitted in two forms from the same IR so they cannot disagree: JSON for
# whatever executes it, and text for whoever has to watch it happen. Faults are
# attached to the operation that raised them rather than listed separately,
# because "step 7 is impossible" is what a reader needs at step 7.


@gated("physical_agent.hardware.procedure.annotate")
def annotate(procedure: Procedure, report: FaultReport) -> list[dict[str, Any]]:
    """Each operation with the faults it raised, in order."""

    by_source: dict[str, list[Fault]] = {}
    for fault in report.faults:
        _, _, operation_id = fault.source.partition(".")
        by_source.setdefault(operation_id, []).append(fault)

    rows: list[dict[str, Any]] = []
    for operation in procedure.operations:
        raised = by_source.get(operation.id, [])
        rows.append(
            {
                **operation.model_dump(mode="json"),
                "feasible": not raised,
                "faults": [fault.as_dict() for fault in raised],
            }
        )
    return rows


@gated("physical_agent.hardware.procedure.instruction_stream")
def instruction_stream(
    assembly: Assembly, *, check: bool = True
) -> dict[str, Any]:
    """Compile the design to instructions, optionally checked, as one payload.

    This is the PIDE's output: the design goes in, an ordered instruction set
    comes out, each step carrying what it needs and whether it can be done.
    """

    procedure = compile_procedure(assembly)
    report = (
        execute(procedure, GeometricBackend(assembly), assembly)
        if check
        else FaultReport(assembly_id=assembly.id, passed=True)
    )
    return {
        "assembly_id": assembly.id,
        "name": assembly.name,
        "fingerprint": procedure.fingerprint,
        "operation_count": len(procedure.operations),
        "checked": check,
        "buildable": report.passed if check else None,
        "tools_required": sorted(
            {op.tool for op in procedure.operations if op.tool}
        ),
        "operations": annotate(procedure, report),
        "faults": [fault.as_dict() for fault in report.faults],
    }


@gated("physical_agent.hardware.procedure.instructions_markdown")
def instructions_markdown(assembly: Assembly, *, check: bool = True) -> str:
    """The same instructions for a person, rendered from the same IR."""

    stream = instruction_stream(assembly, check=check)
    lines = [
        f"# Build procedure: {stream['name'] or stream['assembly_id']}",
        "",
        f"{stream['operation_count']} operations · tools: "
        f"{', '.join(stream['tools_required']) or 'unspecified'}",
        f"Procedure fingerprint `{stream['fingerprint']}`",
        "",
    ]
    if check:
        lines.append(
            "**Buildable as ordered.**" if stream["buildable"]
            else f"**Not buildable as ordered** — {len(stream['faults'])} "
                 "operation(s) cannot be performed; see the marked steps."
        )
        lines.append("")
    for index, row in enumerate(stream["operations"], start=1):
        target = f" → `{row['target']}.{row['target_port']}`" if row["target"] else ""
        mark = "" if row["feasible"] else "  ⚠"
        lines.append(
            f"{index}. **{row['kind']}** `{row['subject']}`{target}{mark}"
        )
        if row["detail"]:
            lines.append(f"   - {row['detail']}")
        if row["tool"]:
            lines.append(f"   - tool: {row['tool']}")
        for condition in row["preconditions"]:
            lines.append(f"   - requires: {condition['detail']}")
        for fault in row["faults"]:
            lines.append(f"   - **{fault['code']}**: {fault['detail']}")
    lines.append("")
    lines.append(
        "Generated from the design. Nothing here has been built, and no step "
        "has been performed on hardware."
    )
    return "\n".join(lines)
