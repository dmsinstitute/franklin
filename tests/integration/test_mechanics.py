"""Geometric mechanics, checked against things that can disagree with it.

Every quantity here has a closed form, so none of it is verified by looking at
it. Four independent oracles are used, and they are independent on purpose:

* **Schoolbook statics.** A uniform rod hinged at one end and held out
  horizontally needs ``m g L/2``. No Jacobian is involved in that number.
* **The gradient of potential energy.** ``tau_j = dV/dq_j`` by central
  differences of the forward kinematics — same geometry, completely different
  code path from the analytic Jacobian.
* **MuJoCo.** ``qfrc_bias`` at rest is the engine's own gravity term, and
  ``mj_fullM`` its own mass matrix, from an independently built MJCF.
* **Finite differences of the tool frame**, for the Jacobian itself.

The reason this module exists at all is that the previous approach — command a
servo, step until it settles, read the actuator force — measured the experiment
rather than the design. It is worth keeping the two apart in the tests too.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port, build
from physical_agent.hardware.mechanics import (
    GRAVITY_M_S2,
    build_chain,
    gravity_torque,
    jacobian,
    manipulability,
    mass_matrix,
    payload_torque,
    pose_balance,
    potential_energy_j,
    reach_radius,
)
from physical_agent.hardware.motion import motion_axes, pose_grid
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Solid, Transform

pytestmark = pytest.mark.slow

ROD_LENGTH_M = 0.300
ROD_SIDE_M = 0.020


def _rod_part(length_m: float = ROD_LENGTH_M) -> CatalogPart:
    """A uniform bar with a hinge at one end, across its long axis.

    Built by hand because the catalogue cannot express it: every T-slot side
    port sits at the centre of its face, so a link made of extrusion pivots
    about its middle. That is not a limitation of this test.
    """

    return CatalogPart(
        id="rod",
        name="Uniform rod",
        category="custom",
        standard="test fixture",
        material="6061-T6 aluminium",
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, ROD_SIDE_M, ROD_SIDE_M),
                material="6061-T6 aluminium",
            )
        ],
        ports=[
            # At the far end, with +Z across the bar so the hinge axis is
            # perpendicular to it and the rod swings rather than spins.
            Port(
                id="hinge",
                kind="clearance_hole",
                transform=Transform(
                    position_m=(-length_m / 2.0, 0.0, 0.0),
                    rotation_euler_xyz_rad=(-math.pi / 2.0, 0.0, 0.0),
                ),
            ),
        ],
    )


def _anchor_part() -> CatalogPart:
    return CatalogPart(
        id="anchor",
        name="Anchor",
        category="custom",
        standard="test fixture",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.004, 0.004, 0.004))],
        ports=[
            Port(
                id="mount",
                kind="clearance_hole",
                transform=Transform(
                    rotation_euler_xyz_rad=(-math.pi / 2.0, 0.0, 0.0)
                ),
            )
        ],
    )


def _pendulum(length_m: float = ROD_LENGTH_M) -> Assembly:
    assembly = Assembly(id="pendulum", name="Rod on a hinge", free_standing=False)
    assembly.add(
        "anchor", _anchor_part(), world_transform=Transform(position_m=(0, 0, 1.0))
    )
    assembly.add("rod", _rod_part(length_m))
    assembly.mate(
        "rod", "hinge", "anchor", "mount",
        joint="revolute", limits=(-math.pi, math.pi),
    )
    return assembly


# --- closed form ------------------------------------------------------------ #


def test_a_rod_hinged_at_its_end_needs_mgl_over_two() -> None:
    """The one number in statics everybody can check by hand."""

    chain = build_chain(_pendulum(), samples=200_000)
    rod = chain.body("rod")

    # The fixture is what it claims: a uniform bar with its centre at mid-span.
    lever = abs(rod.centre_local_m[0] - (-ROD_LENGTH_M / 2.0))
    assert lever == pytest.approx(ROD_LENGTH_M / 2.0, rel=2e-3)

    peak = max(
        abs(gravity_torque(chain, {"rod": angle})["rod"])
        for angle in np.linspace(-math.pi, math.pi, 721)
    )
    # Exact against the sampled mass and centre; the sampler's own error is
    # bounded by the lever check above.
    assert peak == pytest.approx(rod.mass_kg * GRAVITY_M_S2 * lever, rel=1e-6)
    # And against the textbook figure, to the sampler's accuracy.
    assert peak == pytest.approx(
        rod.mass_kg * GRAVITY_M_S2 * ROD_LENGTH_M / 2.0, rel=5e-3
    )


def test_gravity_torque_follows_a_cosine_through_the_swing() -> None:
    """A hinged rod's holding torque is a pure sinusoid in the joint angle.

    Amplitude ``m g r``, where ``r`` is the distance from the hinge axis to the
    centre of mass measured in the plane the rod swings in. The phase is fitted
    rather than assumed: the sampled centre of mass sits a few microns off the
    bar's geometric axis, which tilts the curve without changing its shape.
    """

    chain = build_chain(_pendulum(), samples=200_000)
    rod = chain.body("rod")
    # Hinge axis is the rod's local y, so the swing plane is x-z.
    offset = np.array(
        [rod.centre_local_m[0] + ROD_LENGTH_M / 2.0, rod.centre_local_m[2]]
    )
    amplitude = rod.mass_kg * GRAVITY_M_S2 * float(np.linalg.norm(offset))

    angles = np.linspace(-math.pi, math.pi, 181)
    measured = np.array(
        [gravity_torque(chain, {"rod": float(a)})["rod"] for a in angles]
    )
    basis = np.column_stack([np.cos(angles), np.sin(angles)])
    coefficients, *_ = np.linalg.lstsq(basis, measured, rcond=None)
    residual = measured - basis @ coefficients

    assert np.max(np.abs(residual)) < amplitude * 1e-9, "not a pure sinusoid"
    assert float(np.hypot(*coefficients)) == pytest.approx(amplitude, rel=1e-9)


def test_a_rod_hinged_at_its_middle_needs_almost_nothing() -> None:
    """Why the arm sample sized out at a 20x margin: balanced links cancel."""

    balanced = _rod_part()
    balanced.ports[0].transform = Transform(
        rotation_euler_xyz_rad=(-math.pi / 2.0, 0.0, 0.0)
    )
    assembly = Assembly(id="balanced", name="Balanced rod", free_standing=False)
    assembly.add(
        "anchor", _anchor_part(), world_transform=Transform(position_m=(0, 0, 1.0))
    )
    assembly.add("rod", balanced)
    assembly.mate(
        "rod", "hinge", "anchor", "mount",
        joint="revolute", limits=(-math.pi, math.pi),
    )

    chain = build_chain(assembly, samples=200_000)
    peak = max(
        abs(gravity_torque(chain, {"rod": angle})["rod"])
        for angle in np.linspace(-math.pi, math.pi, 181)
    )
    at_end = build_chain(_pendulum(), samples=200_000)
    end_peak = max(
        abs(gravity_torque(at_end, {"rod": angle})["rod"])
        for angle in np.linspace(-math.pi, math.pi, 181)
    )
    assert peak < end_peak * 0.02, (
        "a link pivoted about its own centre of mass carries no gravity load; "
        "if this ever fails, the mechanics have stopped seeing the lever arm"
    )


def test_the_catalogue_can_hinge_a_link_at_its_end() -> None:
    """The gap that made the arm sample nonsense, closed with catalogue parts.

    Every T-slot side port sits at the centre of its face, so a link built from
    extrusion pivots about its own middle: the whole three-axis arm sample held
    0.076 N.m at the shoulder because each link balanced on its own pivot, and
    the drives sized out at a meaningless 20x margin. A link carried in a
    pillow block pivots about its end, and the holding torque is the textbook
    ``m g L/2`` — which is the number a drive has to be chosen against.
    """

    from physical_agent.hardware.catalogue import build, linkage_bar

    length_m = 0.200
    assembly = Assembly(
        id="hinged-link", name="Link on a pillow block", free_standing=False
    )
    assembly.add(
        "block", build("pillow_block", designation="UCP205"),
        world_transform=Transform(position_m=(0.0, 0.0, 0.5)),
    )
    assembly.add("link", linkage_bar(length_m))
    assembly.mate(
        "link", "pivot_a", "block", "bore",
        joint="revolute", limits=(-math.pi, math.pi),
    )

    chain = build_chain(assembly, samples=200_000)
    link = chain.body("link")
    peak = max(
        abs(gravity_torque(chain, {"link": angle})["link"])
        for angle in np.linspace(-math.pi, math.pi, 361)
    )
    assert peak == pytest.approx(
        link.mass_kg * GRAVITY_M_S2 * length_m / 2.0, rel=5e-3
    )


# --- against the gradient of potential energy ------------------------------- #


@pytest.mark.parametrize("sample", ["robot-arm", "linear-axis"])
def test_gravity_torque_is_the_gradient_of_potential_energy(sample: str) -> None:
    """Same geometry, different code path: no Jacobian in the finite difference."""

    assembly = build_sample(sample)
    chain = build_chain(assembly)
    if chain.dof == 0:
        pytest.skip(f"{sample} has no joints")
    axes = {axis.instance_id: axis for axis in chain.axes}
    generator = np.random.default_rng(11)

    worst = 0.0
    scale = 0.0
    for _ in range(8):
        pose = {
            name: float(generator.uniform(axis.lower, axis.upper))
            for name, axis in axes.items()
        }
        analytic = gravity_torque(chain, pose)
        for name, axis in axes.items():
            step = max(axis.travel * 1e-4, 1e-6)
            forward = potential_energy_j(chain, pose | {name: pose[name] + step})
            back = potential_energy_j(chain, pose | {name: pose[name] - step})
            numeric = (forward - back) / (2.0 * step)
            worst = max(worst, abs(analytic[name] - numeric))
            scale = max(scale, abs(numeric))
    assert worst < max(scale, 1e-3) * 1e-5, f"worst disagreement {worst:.3e}"


def test_a_payload_at_the_tool_loads_the_joints_that_carry_it() -> None:
    """tau = -J^T W, checked against the change it makes to the gravity load."""

    assembly = build_sample("robot-arm")
    chain = build_chain(assembly)
    pose = {"turret": 0.0, "upper_arm": 0.8, "forearm": -0.4}

    bare = gravity_torque(chain, pose)
    loaded = gravity_torque(chain, pose, payload_kg=2.0, payload_on="tool")
    direct = payload_torque(
        chain, "tool", force_n=(0.0, 0.0, -2.0 * GRAVITY_M_S2), q=pose
    )
    for name in chain.joint_names:
        assert loaded[name] - bare[name] == pytest.approx(direct[name], abs=1e-12)

    # A 2 kg payload on a 2.7 kg arm is not a rounding error.
    assert abs(loaded["upper_arm"]) > abs(bare["upper_arm"]) * 2.0
    # The base yaw axis is vertical, so a vertical force cannot load it.
    assert direct["turret"] == pytest.approx(0.0, abs=1e-12)


# --- against MuJoCo --------------------------------------------------------- #


def test_gravity_torque_agrees_with_the_engine() -> None:
    import mujoco

    from physical_agent.hardware.articulated import compile_articulated

    assembly = build_sample("robot-arm")
    chain = build_chain(assembly)
    model_xml, _, _ = compile_articulated(assembly, samples=20000)
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)

    address = {}
    for axis in chain.axes:
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{axis.instance_id}"
        )
        address[axis.instance_id] = (
            int(model.jnt_qposadr[joint]),
            int(model.jnt_dofadr[joint]),
        )

    generator = np.random.default_rng(5)
    axes = {axis.instance_id: axis for axis in chain.axes}
    worst = 0.0
    for _ in range(10):
        pose = {
            name: float(generator.uniform(axis.lower, axis.upper))
            for name, axis in axes.items()
        }
        analytic = gravity_torque(chain, pose)
        data.qpos[:] = model.qpos0
        for name, (qadr, _dadr) in address.items():
            data.qpos[qadr] = pose[name]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for name, (_qadr, dadr) in address.items():
            worst = max(worst, abs(analytic[name] - float(data.qfrc_bias[dadr])))
    # Both sides sample the same solids with a Monte Carlo integrator, but over
    # different bounding boxes, so they agree to the sampler's noise and not
    # beyond it. Milli-newton-metres on an arm whose loads are tens of them.
    assert worst < 3e-3, f"worst disagreement {worst:.3e} N.m"


def test_the_mass_matrix_agrees_with_the_engine() -> None:
    import mujoco

    from physical_agent.hardware.articulated import compile_articulated

    assembly = build_sample("robot-arm")
    # Both sides estimate inertia by Monte Carlo, so they only agree to the
    # sampler's noise. Measured convergence of the worst diagonal entry:
    # 1.74% at 20k samples, 0.54% at 100k, 0.32% at 400k — i.e. 1/sqrt(N), the
    # signature of sampling rather than of a modelling difference. The
    # sorted-eigenvalue inertia this test caught sat at 10% and did not move
    # with sample count, which is exactly how it was told apart.
    samples = 100_000
    chain = build_chain(assembly, samples=samples)
    model_xml, _, _ = compile_articulated(assembly, samples=samples)
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    full = np.zeros((model.nv, model.nv))

    order = []
    for axis in chain.axes:
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{axis.instance_id}"
        )
        order.append(
            (int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))
        )

    generator = np.random.default_rng(7)
    axes = list(chain.axes)
    for _ in range(5):
        pose = {
            axis.instance_id: float(generator.uniform(axis.lower, axis.upper))
            for axis in axes
        }
        mine = mass_matrix(chain, pose)
        data.qpos[:] = model.qpos0
        for index, axis in enumerate(axes):
            data.qpos[order[index][0]] = pose[axis.instance_id]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        mujoco.mj_fullM(model, data, full)
        theirs = np.array(
            [
                [full[order[i][1], order[j][1]] for j in range(len(axes))]
                for i in range(len(axes))
            ]
        )
        for index in range(len(axes)):
            assert mine[index, index] == pytest.approx(
                theirs[index, index], rel=0.01
            )
    assert np.allclose(mine, mine.T), "the metric must be symmetric"
    assert np.all(np.linalg.eigvalsh(mine) > 0), "and positive definite"


def _vee(skew: np.ndarray) -> np.ndarray:
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


def test_the_mass_matrix_is_the_kinetic_energy_metric() -> None:
    """``1/2 qdot' M qdot`` against the energy of the bodies themselves.

    The exact check, and the one with no Jacobian in it: body velocities come
    from finite-differencing the forward kinematics directly. This is what
    showed the 7% disagreement with MuJoCo was on MuJoCo's side.
    """

    chain = build_chain(build_sample("robot-arm"))
    axes = {axis.instance_id: axis for axis in chain.axes}
    generator = np.random.default_rng(2)
    step = 1e-6

    for _ in range(5):
        pose = {
            name: float(generator.uniform(axis.lower + 0.1, axis.upper - 0.1))
            for name, axis in axes.items()
        }
        rate = generator.normal(size=chain.dof)
        quadratic = 0.5 * float(rate @ mass_matrix(chain, pose) @ rate)

        ahead = {
            name: pose[name] + step * rate[i]
            for i, name in enumerate(chain.joint_names)
        }
        behind = {
            name: pose[name] - step * rate[i]
            for i, name in enumerate(chain.joint_names)
        }
        forward, back, here = (
            chain.frames(ahead), chain.frames(behind), chain.frames(pose)
        )
        energy = 0.0
        for body in chain.bodies:
            name = body.instance_id
            matrices = [
                np.asarray(frame[name].matrix, dtype=float)
                for frame in (forward, back, here)
            ]
            local = np.array([*body.centre_local_m, 1.0])
            velocity = ((matrices[0] @ local)[:3] - (matrices[1] @ local)[:3]) / (
                2.0 * step
            )
            spin = _vee(
                ((matrices[0][:3, :3] - matrices[1][:3, :3]) / (2.0 * step))
                @ matrices[2][:3, :3].T
            )
            inertia = body.inertia_world(matrices[2][:3, :3])
            energy += 0.5 * body.mass_kg * float(velocity @ velocity)
            energy += 0.5 * float(spin @ inertia @ spin)

        assert quadratic == pytest.approx(energy, rel=1e-7)


# --- the Jacobian itself ---------------------------------------------------- #


def test_the_analytic_jacobian_matches_finite_differences() -> None:
    """The screw extraction is exact; this is what proves it."""

    assembly = build_sample("robot-arm")
    chain = build_chain(assembly)
    axes = {axis.instance_id: axis for axis in chain.axes}
    generator = np.random.default_rng(13)

    worst = 0.0
    for _ in range(6):
        pose = {
            name: float(generator.uniform(axis.lower + 0.1, axis.upper - 0.1))
            for name, axis in axes.items()
        }
        analytic = jacobian(chain, "tool", pose)[:3, :]
        for index, name in enumerate(chain.joint_names):
            step = 1e-6
            ahead = np.asarray(
                chain.frames(pose | {name: pose[name] + step})["tool"].position_m
            )
            behind = np.asarray(
                chain.frames(pose | {name: pose[name] - step})["tool"].position_m
            )
            numeric = (ahead - behind) / (2.0 * step)
            worst = max(worst, float(np.abs(analytic[:, index] - numeric).max()))
    assert worst < 1e-6, f"worst disagreement {worst:.3e} m/rad"


def test_the_screw_axis_is_the_same_whatever_step_reads_it() -> None:
    """An exact extraction, not a finite difference that improves as h shrinks."""

    from physical_agent.hardware import mechanics

    assembly = build_sample("robot-arm")
    chain = build_chain(assembly, samples=2000)
    pose = {"turret": 0.3, "upper_arm": 0.2, "forearm": -0.5}

    original = mechanics.SCREW_STEP_RAD
    readings = []
    try:
        for step in (1e-4, 1e-2, 0.2):
            mechanics.SCREW_STEP_RAD = step
            readings.append(chain.screws(pose))
    finally:
        mechanics.SCREW_STEP_RAD = original

    for name in chain.joint_names:
        directions = [np.asarray(item[name].direction) for item in readings]
        points = [np.asarray(item[name].point) for item in readings]
        for other in directions[1:]:
            assert np.allclose(directions[0], other, atol=1e-9)
        for other in points[1:]:
            assert np.allclose(points[0], other, atol=1e-9)


def test_a_joint_that_cannot_move_contributes_nothing() -> None:
    assembly = _pendulum()
    assembly.mates[0].limits = (0.0, 0.0)
    chain = build_chain(assembly, samples=2000)
    screw = chain.screws({})["rod"]
    assert screw.degenerate
    assert gravity_torque(chain)["rod"] == 0.0


# --- reach ------------------------------------------------------------------ #


def test_reach_is_a_radius_not_a_bounding_box_diagonal() -> None:
    """The measurement that let a 208 mm arm claim it was a 400 mm one."""

    from physical_agent.hardware.motion import reach

    assembly = build_sample("robot-arm")
    chain = build_chain(assembly, samples=2000)
    grid = pose_grid(motion_axes(assembly), 7)
    measured = reach_radius(chain, "tool", q_samples=grid)

    assert "turret" in measured["measured_from"]
    assert measured["max_radius_m"] < 0.25
    # The old figure, for contrast: the diagonal of the reachable envelope is
    # about 2 r sqrt(2) for anything on a rotary base, so it flatters by ~3x.
    envelope = reach(assembly, "tool", samples=7)["span_m"]
    assert envelope > measured["max_radius_m"] * 2.5


def test_manipulability_falls_off_at_full_extension() -> None:
    assembly = build_sample("robot-arm")
    chain = build_chain(assembly, samples=2000)
    folded = manipulability(chain, "tool", {"turret": 0.0, "upper_arm": 0.0,
                                            "forearm": -1.5})
    straight = manipulability(chain, "tool", {"turret": 0.0, "upper_arm": 0.0,
                                              "forearm": 0.0})
    assert straight["yoshikawa"] < folded["yoshikawa"], (
        "a chain stretched straight is nearer a singularity than a folded one"
    )
    assert straight["condition"] > folded["condition"]


# --- pose balance (static, estimated) -------------------------------------- #


def _pitching_boom(pose: float, *, base_m: float = 0.16) -> Assembly:
    """Narrow base + long pitching boom with a steel tip mass.

    Upright (pose=0) keeps the CoM over the plate; pitched out (pose≈1.2)
    tips. Locks the pose-aware static criterion without claiming dynamic
    balance or walking.
    """

    assembly = Assembly(id="boom", name="pitching boom", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=base_m,
            depth_m=base_m,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base_plate",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=0.15, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    assembly.add("turret", build("tslot_extrusion", length_m=0.05, profile="2020"))
    assembly.mate("turret", "end_a", "post", "end_b", joint="fixed")
    assembly.add("boom", build("tslot_extrusion", length_m=0.55, profile="2020"))
    assembly.mate(
        "boom",
        "slot_yn",
        "turret",
        "slot_yp",
        joint="revolute",
        limits=(-1.5, 1.5),
        pose=pose,
    )
    assembly.add(
        "tip",
        build(
            "panel",
            width_m=0.06,
            depth_m=0.06,
            thickness_m=0.10,
            material="carbon steel",
            part_id="tip_mass",
        ),
    )
    assembly.mate("tip", "bottom", "boom", "end_b")
    return assembly


def test_an_upright_boom_is_balanced_and_a_pitched_one_is_not() -> None:
    upright = pose_balance(_pitching_boom(0.0), {"boom": 0.0}, samples=8_000)
    pitched = pose_balance(_pitching_boom(1.2), {"boom": 1.2}, samples=8_000)
    assert upright["applicable"] is True
    assert upright["balanced"] is True and upright["passed"] is True
    assert upright["support_margin_m"] > 0.0
    assert pitched["balanced"] is False and pitched["passed"] is False
    assert pitched["support_margin_m"] < 0.0
    assert upright["fidelity"] == "estimated"
    assert "static criterion" in upright["note"]


def test_bolted_down_designs_are_not_judged_for_pose_balance() -> None:
    report = pose_balance(build_sample("robot-arm"), samples=4_000)
    assert report["applicable"] is False
    assert report["passed"] is True


def test_furniture_samples_stay_balanced_at_their_drawn_pose() -> None:
    for name in ("desk", "chair"):
        report = pose_balance(build_sample(name), samples=6_000)
        assert report["balanced"] is True, name
        assert report["passed"] is True, name
