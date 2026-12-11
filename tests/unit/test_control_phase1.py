"""The control subsystem's Phase 1: interfaces, safety, spaces, baseline.

The properties worth pinning are the ones that were wrong at some point while
this was being built, because each was invisible until something measured it:

* the filter is the only route to an actuator, structurally;
* a safety stage may only ever reduce authority;
* limits come from the machine's definition, not from a global default;
* the observation layout has an identity a stored policy can be checked against;
* the task is physically possible — the demonstration spent several iterations
  failing because the surface was outside the finger's reach, then behind its
  starting pose, neither of which any controller could have fixed.
"""

from __future__ import annotations

import numpy as np
import pytest

from physical_agent.control.finger import (CONTINUOUS_TORQUE_NM, FingerRobot,
                                           finger_definition)
from physical_agent.control.interfaces import SafetyResult, SafetyViolation
from physical_agent.control.pid import FingerPID
from physical_agent.control.safety import LimitFilter, SafetyLimits
from physical_agent.control.spaces import (ActionMapper, Normaliser,
                                           ObservationBuilder)


@pytest.fixture(scope="module")
def definition():
    return finger_definition()


# --------------------------------------------------------------------- #
# the filter is not optional
# --------------------------------------------------------------------- #


def test_a_raw_action_cannot_reach_an_actuator() -> None:
    """The safety argument is a type, not a convention.

    `apply_action` takes a SafetyResult, and a learned policy has no way to
    construct one — so "the controller must go through the filter" is enforced
    by the signature rather than by everyone remembering.
    """

    robot = FingerRobot()
    robot.reset(seed=0)
    with pytest.raises(SafetyViolation, match="never passed the filter"):
        robot.apply_action(np.array([0.1, 0.1]))


def test_the_filter_clamps_to_the_actuator_range(definition) -> None:
    filt = LimitFilter(definition, control_hz=500.0)
    robot = FingerRobot()
    result = filt.filter(robot.reset(seed=0), np.array([99.0, -99.0]))
    peak = definition.actuators[0].maximum
    assert result.safe_action[0] <= peak + 1e-9
    assert result.safe_action[1] >= -peak - 1e-9
    assert "actuator_range" in result.violations
    assert result.modified


def test_a_non_finite_command_stops_rather_than_clamping(definition) -> None:
    # NaN survives every arithmetic stage and arrives at the actuator looking
    # like a number, so it is refused rather than filtered.
    filt = LimitFilter(definition, control_hz=500.0)
    robot = FingerRobot()
    result = filt.filter(robot.reset(seed=0), np.array([np.nan, 0.0]))
    assert result.emergency_stop
    assert "non_finite_command" in result.violations
    assert np.all(result.safe_action == 0.0)


def test_the_stop_latches_until_reset(definition) -> None:
    filt = LimitFilter(definition, control_hz=500.0)
    robot = FingerRobot()
    observation = robot.reset(seed=0)
    filt.filter(observation, np.array([np.nan, 0.0]))
    again = filt.filter(observation, np.array([0.01, 0.01]))
    assert again.emergency_stop, "a latched stop must not clear on its own"
    filt.reset()
    assert not filt.filter(observation, np.array([0.01, 0.01])).emergency_stop


def test_a_stage_may_only_narrow(definition) -> None:
    """Composition order is the whole safety argument, so it is checked.

    Each stage is allowed to reduce authority and never to increase it. The
    assertion runs on every step rather than living in a comment.
    """

    from physical_agent.control.safety import _narrowed

    with pytest.raises(AssertionError, match="may only narrow"):
        _narrowed(np.array([0.1]), np.array([0.5]), "test_stage")
    # Reducing is fine, and so is leaving alone.
    _narrowed(np.array([0.5]), np.array([0.1]), "test_stage")
    _narrowed(np.array([0.5]), np.array([0.5]), "test_stage")


def test_the_runaway_limit_comes_from_the_machine(definition) -> None:
    """A finger and a hip are both "a joint"; 40 rad/s means different things.

    The definition already declares the speed limit. A filter that used a
    global default was enforcing a limit belonging to no robot — and on this
    finger it fired on the first real command.
    """

    filt = LimitFilter(definition, SafetyLimits(runaway_velocity=1e9),
                       control_hz=500.0)
    robot = FingerRobot()
    observation = robot.reset(seed=0)
    fast = type(observation)(
        joint_positions=observation.joint_positions,
        joint_velocities=np.array([500.0, 500.0]),
        joint_torques=observation.joint_torques,
        actuator_temperatures=observation.actuator_temperatures,
        contact_forces=observation.contact_forces,
        inertial_state=observation.inertial_state,
        task_features=observation.task_features)
    for _ in range(SafetyLimits().runaway_samples):
        result = filt.filter(fast, np.array([0.01, 0.01]))
    assert result.emergency_stop, (
        "the declared 12 rad/s limit must bind even when the global default "
        "is set absurdly high")


def test_a_hot_actuator_is_held_to_its_continuous_rating(definition) -> None:
    filt = LimitFilter(definition, control_hz=500.0)
    robot = FingerRobot()
    observation = robot.reset(seed=0)
    hot = type(observation)(
        joint_positions=observation.joint_positions,
        joint_velocities=observation.joint_velocities,
        joint_torques=observation.joint_torques,
        actuator_temperatures=np.array([85.0, 85.0]),
        contact_forces=observation.contact_forces,
        inertial_state=observation.inertial_state,
        task_features=observation.task_features)
    result = filt.filter(hot, np.array([0.25, 0.25]))
    assert "thermal_derate" in result.violations
    assert np.all(np.abs(result.safe_action) < CONTINUOUS_TORQUE_NM)


# --------------------------------------------------------------------- #
# spaces
# --------------------------------------------------------------------- #


def test_the_observation_layout_has_an_identity(definition) -> None:
    # A policy run against a layout it was not trained on reads joint velocity
    # out of the temperature channel and produces plausible nonsense. The
    # digest is what a stored model is checked against.
    builder = ObservationBuilder(definition)
    assert builder.layout.size == 16
    assert builder.layout.digest() == ObservationBuilder(definition).layout.digest()
    assert builder.layout.slice_of("contact").start == 8


def test_a_wrong_width_observation_is_refused(definition) -> None:
    builder = ObservationBuilder(definition)
    robot = FingerRobot()
    with pytest.raises(ValueError, match="the robot and the builder disagree"):
        builder.build(robot.reset(seed=0), np.array([0.0]), np.zeros(2))


def test_action_mapping_round_trips(definition) -> None:
    mapper = ActionMapper(definition)
    for value in (-1.0, -0.3, 0.0, 0.42, 1.0):
        normalised = np.array([value, -value])
        engineering = mapper.to_engineering(normalised)
        assert np.allclose(mapper.to_normalised(engineering), normalised)
    assert np.allclose(mapper.to_engineering(np.array([1.0, 1.0])),
                       [a.maximum for a in definition.actuators])


def test_a_frozen_normaliser_stops_moving() -> None:
    normaliser = Normaliser(size=3)
    for _ in range(50):
        normaliser.observe(np.array([1.0, 2.0, 3.0]))
    before = normaliser.mean.copy()
    normaliser.freeze()
    normaliser.observe(np.array([100.0, 100.0, 100.0]))
    assert np.array_equal(normaliser.mean, before), (
        "statistics are part of the model; deployment must not shift them")


# --------------------------------------------------------------------- #
# the task has to be possible
# --------------------------------------------------------------------- #


def test_the_fingertip_can_actually_reach_the_surface() -> None:
    """The demonstration's real bugs were all here, not in the controller.

    First the pad sat at z=0 spanning +/-50 mm while the finger pivots at 80 mm
    and sweeps a 105 mm arc — the tip passed clean over the top. Then the start
    pose put the tip at 102 mm with the wall at 84 mm, so the finger pressed
    the back face all episode. Both read exactly like a controller that cannot
    do the task.
    """

    from physical_agent.control.environment import FingerEnvironment

    environment = FingerEnvironment()
    for seed in range(6):
        environment.reset(seed=seed)
        wall_face = environment.physics.surface_x_m - 0.004
        start_x = environment.robot.tip_position()[0]
        assert start_x < wall_face - 0.008, (
            f"seed {seed}: the tip starts at {start_x * 1000:.1f} mm, on or "
            f"past the {wall_face * 1000:.1f} mm wall face")
        # And the wall is inside the workspace once the finger extends.
        assert wall_face < 0.105, "the surface is outside the finger's reach"


def test_the_inverse_kinematics_puts_the_tip_where_it_says(definition) -> None:
    mapper = ActionMapper(definition)
    controller = FingerPID(definition, mapper)
    for target_x in (0.070, 0.080, 0.090, 0.100):
        pose = controller._pose_for_reach(target_x)
        tip = controller._tip(pose)
        assert abs(tip[0] - target_x) < 1e-9, (
            "solving for radial distance instead of x is only correct when the "
            "tip is at pivot height, which it is not")


# --------------------------------------------------------------------- #
# the baseline
# --------------------------------------------------------------------- #


def test_the_pid_baseline_tracks_force_on_a_known_seed() -> None:
    from physical_agent.control.environment import run_episode

    from physical_agent.control.environment import FingerEnvironment

    environment = FingerEnvironment()
    environment.reset(seed=1)
    controller = FingerPID(environment.robot.definition,
                           ActionMapper(environment.robot.definition))
    result = run_episode(controller, seed=1)
    assert result.touched
    assert result.success, f"baseline regressed: {result.as_dict()}"
    assert result.force_error_n < 0.35


def test_an_episode_reports_what_it_was_run_against() -> None:
    """A success rate whose randomisation was not recorded cannot be reproduced."""

    from physical_agent.control.environment import FingerEnvironment, run_episode

    environment = FingerEnvironment()
    environment.reset(seed=3)
    controller = FingerPID(environment.robot.definition,
                           ActionMapper(environment.robot.definition))
    payload = run_episode(controller, seed=3).as_dict()
    assert payload["schema"] == "franklin.control.episode.v1"
    for key in ("surface_x_m", "friction", "damping", "force_sensor_bias_n",
                "target_force_n", "seed"):
        assert key in payload["physics"]
    assert any("physical validation" in line for line in payload["scope"])
