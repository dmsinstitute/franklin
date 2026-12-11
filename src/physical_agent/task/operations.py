"""Typed operations: preconditions, effects, checks, failure modes, recovery.

Every operation declares what must be true before it runs, what it does to the
simulator, and how its outcome is measured afterwards.  An operation never
reports its own success — the executor measures state and decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from physical_agent.sim.engine import MuJoCoEngine, SimulationError
from physical_agent.sim.planning import TransitHeightPlanner
from physical_agent.sim.scene import BlockMoveScene
from physical_agent.sim.state import ObservedState

from .objective import CheckResult

#: Geom name of the manipulated object.
BLOCK_GEOM = "block_geom"
PAD_GEOMS = ("finger_left_pad", "finger_right_pad")


def is_holding(observed: ObservedState, geom: str = BLOCK_GEOM) -> bool:
    """Whether both pads are currently in contact with ``geom``."""

    return all(observed.touching(geom, pad) for pad in PAD_GEOMS)


def blocking_contacts(observed: ObservedState, target_geom: str) -> list[str]:
    """Geoms other than the target and the table that the pads are touching."""

    blockers: list[str] = []
    for contact in observed.contacts:
        for pad in PAD_GEOMS:
            other = (
                contact.geom_b
                if contact.geom_a == pad
                else contact.geom_a
                if contact.geom_b == pad
                else None
            )
            if other is not None and other not in {target_geom, "table_top"}:
                blockers.append(other)
    return sorted(set(blockers))


@dataclass
class ExecutionContext:
    """Everything an operation may touch."""

    engine: MuJoCoEngine
    scene: BlockMoveScene


class OperationFailure(Exception):
    """Raised inside ``execute`` with a structured causal code."""

    def __init__(self, code: str, detail: str, evidence: Any = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.evidence = evidence


class Operation(BaseModel):
    """Base class for every bounded action the agent may select."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    operation_id: str = Field(min_length=1)

    #: Declared, documentation-level metadata used by the agent tool schema.
    failure_modes: tuple[str, ...] = ()
    recovery_options: tuple[str, ...] = ()

    # -- lifecycle ----------------------------------------------------- #

    def static_preconditions(self, scene: BlockMoveScene) -> list[CheckResult]:
        """Checks resolvable from the scene alone, before anything is actuated.

        These run as a whole-plan preflight so a plan that cannot possibly
        succeed never moves the robot.  Checks that need measured state belong
        in :meth:`preconditions` instead.
        """

        return []

    def preconditions(
        self, context: ExecutionContext, observed: ObservedState
    ) -> list[CheckResult]:
        raise NotImplementedError

    def execute(self, context: ExecutionContext) -> None:
        raise NotImplementedError

    def postchecks(
        self,
        context: ExecutionContext,
        before: ObservedState,
        after: ObservedState,
    ) -> list[CheckResult]:
        raise NotImplementedError


# --------------------------------------------------------------------- #
# Primitive motion
# --------------------------------------------------------------------- #


class MoveTcp(Operation):
    """Drive the tool-centre point to a Cartesian target."""

    kind: Literal["move_tcp"] = "move_tcp"
    x_m: float
    y_m: float
    z_m: float
    position_tolerance_m: float = Field(default=0.002, gt=0)
    max_steps: int = Field(default=3000, gt=0)
    failure_modes: tuple[str, ...] = (
        "target_outside_workspace",
        "tcp_did_not_reach_target",
    )
    recovery_options: tuple[str, ...] = (
        "choose_a_target_inside_the_workspace",
        "raise_transit_height_and_retry",
    )

    def static_preconditions(self, scene: BlockMoveScene) -> list[CheckResult]:
        return self._workspace_check(scene)

    def _workspace_check(self, scene: BlockMoveScene) -> list[CheckResult]:
        inside = scene.workspace_contains(self.x_m, self.y_m, self.z_m)
        return [
            CheckResult(
                name="target_inside_workspace",
                passed=inside,
                measured={"x_m": self.x_m, "y_m": self.y_m, "z_m": self.z_m},
                expected=scene.as_manifest()["workspace_m"],
                detail="TCP target must lie inside the gantry joint ranges",
            )
        ]

    def preconditions(
        self, context: ExecutionContext, observed: ObservedState
    ) -> list[CheckResult]:
        return self._workspace_check(context.scene)

    def execute(self, context: ExecutionContext) -> None:
        engine = context.engine
        try:
            engine.command(x_m=self.x_m, y_m=self.y_m, z_m=self.z_m)
        except SimulationError as exc:
            raise OperationFailure("target_outside_workspace", str(exc)) from exc

        def reached(state: ObservedState) -> bool:
            tx, ty, tz = state.tcp_position_m
            return (
                abs(tx - self.x_m) <= self.position_tolerance_m
                and abs(ty - self.y_m) <= self.position_tolerance_m
                and abs(tz - self.z_m) <= self.position_tolerance_m
            )

        observed, converged = engine.step_until(reached, max_steps=self.max_steps)
        if not converged:
            tx, ty, tz = observed.tcp_position_m
            raise OperationFailure(
                "tcp_did_not_reach_target",
                "the servo stalled before reaching the commanded pose",
                {
                    "commanded_m": [self.x_m, self.y_m, self.z_m],
                    "measured_m": [tx, ty, tz],
                    "residual_m": [
                        abs(tx - self.x_m),
                        abs(ty - self.y_m),
                        abs(tz - self.z_m),
                    ],
                    "obstructing_contacts": blocking_contacts(observed, BLOCK_GEOM),
                },
            )

    def postchecks(
        self,
        context: ExecutionContext,
        before: ObservedState,
        after: ObservedState,
    ) -> list[CheckResult]:
        tx, ty, tz = after.tcp_position_m
        residual = max(
            abs(tx - self.x_m), abs(ty - self.y_m), abs(tz - self.z_m)
        )
        return [
            CheckResult(
                name="tcp_reached_target",
                passed=residual <= self.position_tolerance_m,
                measured={"residual_m": residual, "position_m": [tx, ty, tz]},
                expected={"tolerance_m": self.position_tolerance_m},
                detail="measured TCP pose matches the commanded pose",
            )
        ]


class SetGripper(Operation):
    """Command a gripper aperture and wait for it to converge or stall."""

    kind: Literal["set_gripper"] = "set_gripper"
    opening_m: float = Field(ge=0.0)
    tolerance_m: float = Field(default=0.0015, gt=0)
    max_steps: int = Field(default=1200, gt=0)
    expect_force_closure: bool = False
    failure_modes: tuple[str, ...] = (
        "opening_outside_gripper_range",
        "gripper_did_not_converge",
        "force_closure_not_achieved",
    )
    recovery_options: tuple[str, ...] = (
        "command_a_wider_opening",
        "reposition_before_closing",
    )

    def static_preconditions(self, scene: BlockMoveScene) -> list[CheckResult]:
        return self._range_check(scene)

    def _range_check(self, scene: BlockMoveScene) -> list[CheckResult]:
        within = 0.0 <= self.opening_m <= scene.finger_open_m
        return [
            CheckResult(
                name="opening_inside_gripper_range",
                passed=within,
                measured=self.opening_m,
                expected={"low": 0.0, "high": scene.finger_open_m},
                detail="commanded aperture must be achievable",
            )
        ]

    def preconditions(
        self, context: ExecutionContext, observed: ObservedState
    ) -> list[CheckResult]:
        return self._range_check(context.scene)

    def execute(self, context: ExecutionContext) -> None:
        engine = context.engine
        try:
            engine.command(gripper_opening_m=self.opening_m)
        except SimulationError as exc:
            raise OperationFailure("opening_outside_gripper_range", str(exc)) from exc

        def settled(state: ObservedState) -> bool:
            if abs(state.gripper.opening_m - self.opening_m) <= self.tolerance_m:
                return True
            # Closing onto an object stalls the servo; that is force closure,
            # not a failure, so stop waiting once both pads are loaded.
            return self.expect_force_closure and state.gripper.both_pads_in_contact

        engine.step_until(settled, max_steps=self.max_steps)

    def postchecks(
        self,
        context: ExecutionContext,
        before: ObservedState,
        after: ObservedState,
    ) -> list[CheckResult]:
        residual = abs(after.gripper.opening_m - self.opening_m)
        converged = residual <= self.tolerance_m
        if self.expect_force_closure:
            return [
                CheckResult(
                    name="force_closure_achieved",
                    passed=after.gripper.both_pads_in_contact,
                    measured={
                        "opening_m": after.gripper.opening_m,
                        "left_pad_contact": after.gripper.left_pad_contact,
                        "right_pad_contact": after.gripper.right_pad_contact,
                    },
                    expected={"both_pads_in_contact": True},
                    detail="both pads must be loaded against the object",
                )
            ]
        return [
            CheckResult(
                name="gripper_reached_opening",
                passed=converged,
                measured={"opening_m": after.gripper.opening_m, "residual_m": residual},
                expected={"opening_m": self.opening_m, "tolerance_m": self.tolerance_m},
                detail="measured aperture matches the command",
            )
        ]


# --------------------------------------------------------------------- #
# Composite manipulation
# --------------------------------------------------------------------- #


class GraspBlock(Operation):
    """Align above the block, descend, close, and confirm a lift."""

    kind: Literal["grasp_block"] = "grasp_block"
    body: str = "block"
    expected_position_m: tuple[float, float, float] | None = None
    position_tolerance_m: float = Field(default=0.01, gt=0)
    squeeze_m: float = Field(default=0.006, gt=0)
    lift_height_m: float = Field(default=0.03, gt=0)
    approach_opening_m: float | None = Field(
        default=None,
        description=(
            "Gripper aperture used while descending. Defaults to fully open; "
            "narrow it to clear obstructions beside the object."
        ),
    )
    failure_modes: tuple[str, ...] = (
        "object_not_at_expected_pose",
        "object_outside_workspace",
        "grasp_blocked_by_collision",
        "grasp_failed_object_not_lifted",
    )
    recovery_options: tuple[str, ...] = (
        "re_observe_and_regrasp_at_measured_pose",
        "clear_the_obstruction_then_retry",
        "approach_from_a_different_offset",
    )

    def preconditions(
        self, context: ExecutionContext, observed: ObservedState
    ) -> list[CheckResult]:
        scene = context.scene
        body = observed.body(self.body)
        x, y, z = body.pose.position_m
        checks: list[CheckResult] = []

        if self.expected_position_m is not None:
            error = max(
                abs(x - self.expected_position_m[0]),
                abs(y - self.expected_position_m[1]),
                abs(z - self.expected_position_m[2]),
            )
            checks.append(
                CheckResult(
                    name="object_at_expected_pose",
                    passed=error <= self.position_tolerance_m,
                    measured={"position_m": [x, y, z], "error_m": error},
                    expected={
                        "position_m": list(self.expected_position_m),
                        "tolerance_m": self.position_tolerance_m,
                    },
                    detail="the plan's assumed object pose must match observation",
                )
            )

        grasp_z = scene.grasp_tcp_z_m(z)
        checks.append(
            CheckResult(
                name="object_inside_workspace",
                passed=scene.workspace_contains(x, y, grasp_z),
                measured={"grasp_tcp_m": [x, y, grasp_z]},
                expected=scene.as_manifest()["workspace_m"],
                detail="the grasp pose must be reachable",
            )
        )
        checks.append(
            CheckResult(
                name="object_at_rest_before_grasp",
                passed=body.speed_m_s <= 0.01,
                measured={"speed_m_s": body.speed_m_s},
                expected={"speed_m_s": 0.01},
                detail="grasping a moving object is not modelled",
            )
        )
        return checks

    def execute(self, context: ExecutionContext) -> None:
        engine = context.engine
        scene = context.scene
        observed = engine.observe()
        x, y, z = observed.body(self.body).pose.position_m
        approach_z = scene.transit_tcp_z_m
        grasp_z = scene.grasp_tcp_z_m(z)
        open_width = (
            scene.finger_open_m
            if self.approach_opening_m is None
            else min(self.approach_opening_m, scene.finger_open_m)
        )
        closed_width = max(
            0.0, 2.0 * scene.block_half_extent_m - self.squeeze_m
        )
        if open_width <= 2.0 * scene.block_half_extent_m:
            raise OperationFailure(
                "approach_aperture_too_narrow",
                "the approach aperture is not wider than the object",
                {
                    "approach_opening_m": open_width,
                    "object_width_m": 2.0 * scene.block_half_extent_m,
                },
            )

        for step in (
            MoveTcp(
                operation_id=f"{self.operation_id}.approach",
                x_m=x,
                y_m=y,
                z_m=approach_z,
            ),
            SetGripper(
                operation_id=f"{self.operation_id}.open", opening_m=open_width
            ),
        ):
            step.execute(context)

        # Descending is where an obstruction beside the object shows up: the
        # pads stall against it. Re-raise that as a grasp-specific cause so the
        # planner can respond to the real reason.
        try:
            MoveTcp(
                operation_id=f"{self.operation_id}.descend",
                x_m=x,
                y_m=y,
                z_m=grasp_z,
            ).execute(context)
        except OperationFailure as failure:
            blockers = blocking_contacts(engine.observe(), BLOCK_GEOM)
            if failure.code == "tcp_did_not_reach_target" and blockers:
                raise OperationFailure(
                    "grasp_blocked_by_collision",
                    "the gripper stalled against an obstruction while descending",
                    {
                        "obstructing_geoms": blockers,
                        "approach_pose_m": [x, y, grasp_z],
                        "approach_opening_m": open_width,
                        "servo_evidence": failure.evidence,
                    },
                ) from failure
            raise

        # A pad touching anything other than the target before closing means
        # the approach is obstructed even if the servo reached its target.
        pre_close = engine.observe()
        blockers = blocking_contacts(pre_close, BLOCK_GEOM)
        if blockers:
            raise OperationFailure(
                "grasp_blocked_by_collision",
                "the gripper contacted an obstruction on approach",
                {
                    "obstructing_geoms": blockers,
                    "approach_pose_m": [x, y, grasp_z],
                    "approach_opening_m": open_width,
                },
            )

        SetGripper(
            operation_id=f"{self.operation_id}.close",
            opening_m=closed_width,
            expect_force_closure=True,
        ).execute(context)

        MoveTcp(
            operation_id=f"{self.operation_id}.lift",
            x_m=x,
            y_m=y,
            z_m=min(grasp_z + self.lift_height_m, scene.slide_z_range_m.high),
        ).execute(context)

        after = engine.observe()
        lifted = after.body(self.body).pose.position_m[2] - z
        if not is_holding(after) or lifted < self.lift_height_m * 0.5:
            raise OperationFailure(
                "grasp_failed_object_not_lifted",
                "the object did not rise with the gripper",
                {
                    "lift_m": lifted,
                    "required_lift_m": self.lift_height_m * 0.5,
                    "pads_loaded": after.gripper.both_pads_in_contact,
                },
            )

    def postchecks(
        self,
        context: ExecutionContext,
        before: ObservedState,
        after: ObservedState,
    ) -> list[CheckResult]:
        rise = (
            after.body(self.body).pose.position_m[2]
            - before.body(self.body).pose.position_m[2]
        )
        return [
            CheckResult(
                name="object_held",
                passed=is_holding(after),
                measured={"both_pads_in_contact": after.gripper.both_pads_in_contact},
                expected={"both_pads_in_contact": True},
                detail="both pads remain loaded against the object",
            ),
            CheckResult(
                name="object_lifted",
                passed=rise >= self.lift_height_m * 0.5,
                measured={"rise_m": rise},
                expected={"minimum_rise_m": self.lift_height_m * 0.5},
                detail="the object moved upward with the tool",
            ),
        ]


class PlaceBlock(Operation):
    """Carry a held object over a target and release it."""

    kind: Literal["place_block"] = "place_block"
    body: str = "block"
    target_xy_m: tuple[float, float]
    release_clearance_m: float = Field(default=0.004, ge=0.0)
    transit_z_m: float | None = Field(
        default=None,
        description=(
            "TCP height for the traverse. Defaults to the scene's nominal "
            "transit height; raise it to clear an obstruction on the path."
        ),
    )
    failure_modes: tuple[str, ...] = (
        "object_not_held",
        "target_outside_workspace",
        "transit_path_blocked",
        "object_not_released",
    )
    recovery_options: tuple[str, ...] = (
        "regrasp_then_retry_placement",
        "choose_a_reachable_release_pose",
        "raise_transit_height_above_the_obstruction",
    )

    def _transit_z_m(self, scene: BlockMoveScene) -> float:
        return (
            scene.transit_tcp_z_m if self.transit_z_m is None else self.transit_z_m
        )

    def _release_tcp_z_m(self, scene: BlockMoveScene) -> float:
        """TCP height at which a carried object is released.

        Derived from the same worst-case carry sag that path checking assumes,
        so the two cannot disagree. Using the nominal grasp offset here would
        command a descent that drives a settled object into the container
        floor.
        """

        return scene.release_tcp_z_m(self.release_clearance_m)

    def static_preconditions(self, scene: BlockMoveScene) -> list[CheckResult]:
        target_x, target_y = self.target_xy_m
        release_z = self._release_tcp_z_m(scene)
        return [
            CheckResult(
                name="release_pose_inside_workspace",
                passed=scene.workspace_contains(target_x, target_y, release_z),
                measured={"release_tcp_m": [target_x, target_y, release_z]},
                expected=scene.as_manifest()["workspace_m"],
                detail="the release pose must be reachable",
            )
        ]

    def preconditions(
        self, context: ExecutionContext, observed: ObservedState
    ) -> list[CheckResult]:
        scene = context.scene
        held = is_holding(observed, BLOCK_GEOM)
        checks = [
            CheckResult(
                name="object_held_before_place",
                passed=held,
                measured={"held": held},
                expected={"held": True},
                detail="placement requires the object to be grasped",
            ),
            *self.static_preconditions(scene),
        ]

        transit_z = self._transit_z_m(scene)
        if not scene.slide_z_range_m.contains(transit_z):
            checks.append(
                CheckResult(
                    name="transit_height_inside_workspace",
                    passed=False,
                    measured={"transit_z_m": transit_z},
                    expected=scene.as_manifest()["workspace_m"]["z"],
                    detail="the commanded transit height must be reachable",
                )
            )
            return checks

        # Sweep the lift -> traverse -> lower path through the engine before
        # actuating, so an obstruction on the route is a rejection rather than
        # a collision discovered by stalling into it.
        planner = TransitHeightPlanner(scene)
        path = planner.check_height(
            observed.tcp_position_m,
            self.target_xy_m,
            transit_z_m=transit_z,
            release_z_m=self._release_tcp_z_m(scene),
            gripper_opening_m=observed.gripper.opening_m,
            block_position_m=observed.body(self.body).pose.position_m,
            carried=held,
        )
        checks.append(
            CheckResult(
                name="transit_path_is_clear",
                passed=path.collision_free,
                measured=path.as_dict(),
                expected={"collision_free": True, "transit_z_m": transit_z},
                detail="the carried object and tool must clear the scene",
            )
        )
        return checks

    def execute(self, context: ExecutionContext) -> None:
        scene = context.scene
        target_x, target_y = self.target_xy_m
        release_z = self._release_tcp_z_m(scene)
        transit_z = self._transit_z_m(scene)
        current = context.engine.observe().tcp_position_m

        for step in (
            MoveTcp(
                operation_id=f"{self.operation_id}.raise",
                x_m=current[0],
                y_m=current[1],
                z_m=transit_z,
            ),
            MoveTcp(
                operation_id=f"{self.operation_id}.traverse",
                x_m=target_x,
                y_m=target_y,
                z_m=transit_z,
            ),
            MoveTcp(
                operation_id=f"{self.operation_id}.lower",
                x_m=target_x,
                y_m=target_y,
                z_m=release_z,
            ),
            SetGripper(
                operation_id=f"{self.operation_id}.release",
                opening_m=scene.finger_open_m,
            ),
            MoveTcp(
                operation_id=f"{self.operation_id}.retreat",
                x_m=target_x,
                y_m=target_y,
                z_m=transit_z,
            ),
        ):
            step.execute(context)

        # Let the object settle so the objective is judged on a resting state.
        context.engine.step(400)

        after = context.engine.observe()
        if is_holding(after, BLOCK_GEOM):
            raise OperationFailure(
                "object_not_released",
                "the object is still held after the release command",
                {"opening_m": after.gripper.opening_m},
            )

    def postchecks(
        self,
        context: ExecutionContext,
        before: ObservedState,
        after: ObservedState,
    ) -> list[CheckResult]:
        x, y, _ = after.body(self.body).pose.position_m
        target_x, target_y = self.target_xy_m
        error = max(abs(x - target_x), abs(y - target_y))
        return [
            CheckResult(
                name="object_released",
                passed=not is_holding(after, BLOCK_GEOM),
                measured={"held": is_holding(after, BLOCK_GEOM)},
                expected={"held": False},
                detail="the gripper let go of the object",
            ),
            CheckResult(
                name="object_near_release_target",
                passed=error <= 0.05,
                measured={"position_xy_m": [x, y], "error_m": error},
                expected={"target_xy_m": [target_x, target_y], "tolerance_m": 0.05},
                detail="the object came to rest near the commanded release pose",
            ),
        ]


OPERATION_TYPES: dict[str, type[Operation]] = {
    "move_tcp": MoveTcp,
    "set_gripper": SetGripper,
    "grasp_block": GraspBlock,
    "place_block": PlaceBlock,
}


def build_operation(payload: dict[str, Any]) -> Operation:
    """Instantiate a typed operation from a plan entry."""

    kind = payload.get("kind")
    if kind not in OPERATION_TYPES:
        raise ValueError(
            f"unknown operation kind {kind!r}; expected one of "
            f"{sorted(OPERATION_TYPES)}"
        )
    return OPERATION_TYPES[kind].model_validate(payload)


__all__ = [
    "BLOCK_GEOM",
    "ExecutionContext",
    "GraspBlock",
    "MoveTcp",
    "Operation",
    "OperationFailure",
    "OPERATION_TYPES",
    "PlaceBlock",
    "SetGripper",
    "blocking_contacts",
    "build_operation",
    "is_holding",
]
