"""Compile an assembly into MJCF and physically test it.

This is the join between the two halves of Franklin. Until now you could design
a thing in ``hardware/`` and separately simulate a robot in ``sim/``, but not
test the thing you designed. ``simulate_assembly`` takes a designed assembly,
compiles it to MJCF, drops it on a floor under gravity, and reports what
happened — whether it stayed upright, how far it moved, how far it tilted.

Approximations are declared rather than hidden. MuJoCo has no tube or wedge
primitive: a bored tube becomes a ring of boxes that leave the bore open (a
convex mesh hull would refill it), and a wedge becomes its bounding box. Every
substitution is counted in the report.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..sim.episode import SimulationEpisode
from ..sim.runtime import MuJoCoRuntime, SimulationTrace
from .assembly import Assembly
from .massprops import compute_mass_properties
from .solids import Solid, Transform

#: Solid shapes MuJoCo represents exactly.
EXACT_SHAPES = {"box", "cylinder", "sphere"}

#: Substitutions applied when MuJoCo has no matching primitive.
SHAPE_SUBSTITUTIONS = {
    "tube": "annulus of boxes (bore open)",
    "cone": "cylinder (taper lost)",
    "wedge": "box (bounding volume)",
}

#: Boxes used to approximate one tube annulus for collision.
TUBE_COLLISION_SEGMENTS = 12


class CompileReport(BaseModel):
    """What the MJCF compiler produced and what it had to approximate."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    geom_count: int
    exact_geom_count: int
    approximated: dict[str, int] = Field(default_factory=dict)
    mass_kg: float
    centre_of_mass_m: tuple[float, float, float]
    #: MuJoCo equality constraints emitted for closure mates.
    closure_equality_count: int = 0
    #: Fixed/spatial tendons emitted from shared actuators / cable coupling.
    tendon_count: int = 0
    dynamics_fidelity: str = "articulated_tree_estimated"
    closure_residual_m: float | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def fidelity(self) -> str:
        return "exact" if not self.approximated else "approximated_primitives"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["fidelity"] = self.fidelity
        payload["substitutions"] = {
            key: SHAPE_SUBSTITUTIONS.get(key, key) for key in self.approximated
        }
        payload["physical_validation"] = False
        return payload


class AssemblySimulation(BaseModel):
    """The measured outcome of standing a designed assembly up under gravity."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    backend: str = "mujoco"
    backend_version: str
    seed: int
    duration_s: float
    drop_height_m: float
    payload_kg: float
    lateral_push_n: float
    settled: bool
    upright: bool
    tilt_deg: float
    horizontal_displacement_m: float
    vertical_drop_m: float
    final_speed_m_s: float
    contact_count: int
    compile_report: CompileReport
    simulation_trace: SimulationTrace | None = None
    simulation_episode: SimulationEpisode | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        payload["scope_note"] = (
            "Rigid-body behaviour of the assembled envelope. Joints are welded, "
            "so this tests standing, tipping, and sliding — not fastener "
            "strength, member deflection, or fatigue."
        )
        return payload


def _quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix to MuJoCo's ``w x y z`` quaternion."""

    trace = float(np.trace(rotation))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale
    return (w, x, y, z)


def _format_geom(
    *,
    index: int,
    kind: str,
    size: tuple[float, ...],
    position: np.ndarray | tuple[float, ...],
    quat: tuple[float, float, float, float],
    rgba: str,
) -> str:
    size_text = " ".join(f"{value:.6f}" for value in size)
    return (
        f'      <geom name="g{index}" type="{kind}" size="{size_text}"\n'
        f'            pos="{float(position[0]):.6f} {float(position[1]):.6f} '
        f'{float(position[2]):.6f}"\n'
        f'            quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} '
        f'{quat[3]:.6f}"\n'
        f'            rgba="{rgba} 1" condim="4" friction="0.9 0.02 0.001"/>'
    )


def _tube_annulus_geoms(
    solid: Solid, world: Transform, start_index: int, rgba: str
) -> list[str]:
    """Approximate a tube as boxes around the mid-radius, leaving the bore open.

    A convex mesh hull of a tube would refill the bore — the opposite of what
    bearings need — so this uses discrete boxes instead.
    """

    outer = float(solid.radius_m or 0.0)
    inner = float(solid.inner_radius_m or 0.0)
    height = float(solid.height_m or 0.0)
    if outer <= 0 or height <= 0:
        raise ValueError("tube needs positive radius_m and height_m")
    if inner <= 0 or inner >= outer:
        placed = world.compose(solid.transform)
        matrix = placed.matrix
        return [
            _format_geom(
                index=start_index,
                kind="cylinder",
                size=(outer, height / 2.0),
                position=matrix[:3, 3],
                quat=_quaternion(matrix[:3, :3]),
                rgba=rgba,
            )
        ]

    segments = TUBE_COLLISION_SEGMENTS
    mid_r = 0.5 * (outer + inner)
    radial = outer - inner
    chord = 2.0 * mid_r * math.sin(math.pi / segments) * 0.92
    half = (radial / 2.0, chord / 2.0, height / 2.0)
    base = world.compose(solid.transform)
    geoms: list[str] = []
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        local = Transform(
            position_m=(
                mid_r * math.cos(angle),
                mid_r * math.sin(angle),
                0.0,
            ),
            rotation_euler_xyz_rad=(0.0, 0.0, angle),
        )
        placed = base.compose(local)
        matrix = placed.matrix
        geoms.append(
            _format_geom(
                index=start_index + index,
                kind="box",
                size=half,
                position=matrix[:3, 3],
                quat=_quaternion(matrix[:3, :3]),
                rgba=rgba,
            )
        )
    return geoms


def _geom_xml(
    solid: Solid, world: Transform, index: int
) -> tuple[list[str], str]:
    """Emit one or more MJCF geoms; return XML list and substitution label."""

    placed = world.compose(solid.transform)
    matrix = placed.matrix
    position = matrix[:3, 3]
    quat = _quaternion(matrix[:3, :3])
    rgba = " ".join(
        f"{int(solid.color_hex[i:i + 2], 16) / 255:.3f}" for i in (1, 3, 5)
    )

    substitution = ""
    if solid.shape == "mesh":
        # MuJoCo takes mesh assets, but only ever collides their convex hull, so
        # a sculpted part with any concavity would collide as something it is
        # not. An oriented box round the triangles is the same lie told more
        # obviously: it over-claims material, which keeps the proxy conservative
        # the way imported STEP already is, and the substitution is recorded so
        # a caller can see the collision body is not the shape.
        #
        # The bounds are taken in the solid's own frame and then placed, so the
        # box follows the part's orientation rather than being axis-aligned to
        # the world — an axis-aligned box round a rotated sculpt is far looser
        # than it needs to be.
        local = solid.faceted
        if local is None or not local.triangles:
            raise ValueError("a mesh solid requires faceted geometry")
        low, high = local.transformed(solid.transform).bounds()
        centre_local = np.array([
            (lo + hi) / 2.0 for lo, hi in zip(low, high, strict=True)
        ] + [1.0])
        kind = "box"
        size = tuple(max((hi - lo) / 2.0, 1e-6)
                     for lo, hi in zip(low, high, strict=True))
        position = (world.matrix @ centre_local)[:3]
        quat = _quaternion(world.matrix[:3, :3])
        substitution = "sculpted_mesh_aabb"
    elif solid.shape == "box":
        kind, size = "box", tuple(value / 2.0 for value in solid.size_m)
    elif solid.shape == "sphere":
        kind, size = "sphere", (solid.radius_m,)
    elif solid.shape == "cylinder":
        kind, size = "cylinder", (solid.radius_m, solid.height_m / 2.0)
    elif solid.shape == "tube":
        if getattr(solid, "bore_clear", True):
            return _tube_annulus_geoms(solid, world, index, rgba), "tube"
        kind = "cylinder"
        size = (solid.radius_m, solid.height_m / 2.0)
        substitution = "tube_filled"
    elif solid.shape == "cone":
        top = solid.top_radius_m if solid.top_radius_m is not None else 0.0
        kind = "cylinder"
        size = ((solid.radius_m + top) / 2.0, solid.height_m / 2.0)
        substitution = "cone"
    elif solid.shape == "wedge":
        sx, sy, sz = solid.size_m
        kind = "box"
        size = (sx / 2.0, sy / 2.0, sz / 2.0)
        # A wedge's local origin sits at its base, not its centre.
        position = (placed.matrix @ np.array([0.0, 0.0, sz / 2.0, 1.0]))[:3]
        substitution = "wedge"
    else:  # pragma: no cover - shapes are a closed set
        raise ValueError(f"cannot compile shape {solid.shape!r} to MJCF")

    return (
        [
            _format_geom(
                index=index,
                kind=kind,
                size=size,
                position=position,
                quat=quat,
                rgba=rgba,
            )
        ],
        substitution,
    )


@gated("mjcf.compile_assembly")
def compile_assembly(
    assembly: Assembly,
    *,
    free: bool = True,
    payload_kg: float = 0.0,
    payload_position_m: tuple[float, float, float] | None = None,
    drop_height_m: float = 0.010,
    samples: int = 40_000,
) -> tuple[str, CompileReport]:
    """Compile the assembly into a standalone MJCF model."""

    placements = assembly.solve()
    geoms: list[str] = []
    approximated: dict[str, int] = {}
    exact = 0
    all_solids: list[Solid] = []

    index = 0
    for instance in assembly.instances:
        # Display-only ground never becomes a collision body.
        if getattr(instance.part, "category", "") == "environment":
            continue
        world = placements[instance.instance_id]
        for solid in instance.part.solids:
            # A cosmetic skin and a press-fit bearing are not contact bodies.
            # This emitter is a second, independent MJCF path from the one in
            # articulated.py, and only that one had been taught the flag — so a
            # solid marked visual-only vanished from the physics model and still
            # produced interference findings here. One flag, two emitters, one
            # of them told.
            if not getattr(solid, "collides", True):
                continue
            xmls, substitution = _geom_xml(solid, world, index)
            geoms.extend(xmls)
            if substitution:
                approximated[substitution] = approximated.get(substitution, 0) + 1
            else:
                exact += 1
            all_solids.append(
                solid.model_copy(
                    update={"transform": world.compose(solid.transform)}
                )
            )
            index += len(xmls)

    properties = compute_mass_properties(all_solids, samples=samples)
    low, _ = assembly.mesh().bounds()
    lift = drop_height_m - low[2]

    joint = '      <freejoint name="assembly_free"/>\n' if free else ""
    payload_xml = ""
    if payload_kg > 0:
        cx, cy, cz = payload_position_m or (
            properties.centre_of_mass_m[0],
            properties.centre_of_mass_m[1],
            assembly.mesh().bounds()[1][2] + 0.05,
        )
        payload_xml = f"""
    <body name="payload" pos="{cx:.6f} {cy:.6f} {cz + lift:.6f}">
      <freejoint name="payload_free"/>
      <geom name="payload" type="box" size="0.09 0.09 0.05"
            mass="{payload_kg}" rgba="0.85 0.35 0.25 1"
            condim="4" friction="1.0 0.05 0.001"/>
    </body>"""

    model = f"""<mujoco model="{assembly.id}">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10" iterations="100"/>
  <worldbody>
    <light name="key" pos="0 -1 2" dir="0 0.4 -1"/>
    <geom name="floor" type="plane" size="5 5 0.1" condim="4"
          friction="0.9 0.02 0.001" rgba="0.22 0.24 0.27 1"/>
    <body name="assembly" pos="0 0 {lift:.6f}">
{joint}{chr(10).join(geoms)}
    </body>{payload_xml}
  </worldbody>
</mujoco>
"""
    report = CompileReport(
        assembly_id=assembly.id,
        geom_count=len(geoms),
        exact_geom_count=exact,
        approximated=approximated,
        mass_kg=properties.mass_kg,
        centre_of_mass_m=properties.centre_of_mass_m,
    )
    return model, report


@gated("mjcf.simulate_assembly")
def simulate_assembly(
    assembly: Assembly,
    *,
    duration_s: float = 2.0,
    drop_height_m: float = 0.010,
    payload_kg: float = 0.0,
    lateral_push_n: float = 0.0,
    upright_tolerance_deg: float = 5.0,
    seed: int = 20260726,
    samples: int = 40_000,
) -> AssemblySimulation:
    """Stand a designed assembly up in MuJoCo and measure what happens.

    Drops it from ``drop_height_m`` onto a floor, optionally places a payload on
    top and pushes it sideways, then reports tilt, displacement, and whether it
    is still upright once motion has stopped.
    """

    import mujoco

    model_xml, report = compile_assembly(
        assembly,
        free=True,
        payload_kg=payload_kg,
        drop_height_m=drop_height_m,
        samples=samples,
    )
    runtime = MuJoCoRuntime(model_xml, adapter="mujoco_welded_assembly_v1")
    runtime.reset(seed=seed)
    model = runtime.model
    data = runtime.data
    runtime.forward()
    runtime.mark_initial_state()

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "assembly")
    start = np.array(data.xpos[body], dtype=float)

    steps = int(duration_s / model.opt.timestep)
    push_steps = int(steps * 0.35) if lateral_push_n > 0 else 0
    for step in range(steps):
        if step < push_steps:
            data.xfrc_applied[body, 0] = lateral_push_n
        else:
            data.xfrc_applied[body, 0] = 0.0
        runtime.step()

    end = np.array(data.xpos[body], dtype=float)
    rotation = np.array(data.xmat[body], dtype=float).reshape(3, 3)
    # Angle between the body's local +Z and world +Z.
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, False
    )
    speed = float(np.linalg.norm(velocity[3:]))

    result = AssemblySimulation(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        seed=seed,
        duration_s=duration_s,
        drop_height_m=drop_height_m,
        payload_kg=payload_kg,
        lateral_push_n=lateral_push_n,
        settled=speed < 0.02,
        upright=tilt <= upright_tolerance_deg,
        tilt_deg=tilt,
        horizontal_displacement_m=float(np.linalg.norm((end - start)[:2])),
        vertical_drop_m=float(start[2] - end[2]),
        final_speed_m_s=speed,
        contact_count=int(data.ncon),
        compile_report=report,
        simulation_trace=runtime.trace(),
    )
    return result.model_copy(
        update={"simulation_episode": SimulationEpisode.from_assembly_simulation(result)}
    )


class ContactPair(BaseModel):
    """One MuJoCo contact between two instance bodies."""

    model_config = ConfigDict(extra="forbid")

    geom_a: str
    geom_b: str
    body_a: str
    body_b: str
    distance_m: float


class AssemblyCollisionReport(BaseModel):
    """Collision state of a design, computed by MuJoCo contact detection."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    backend: str = "mujoco"
    backend_version: str
    collision_free: bool
    contact_count: int
    contacts: list[ContactPair] = Field(default_factory=list)
    first_collision: ContactPair | None = None
    compile_report: CompileReport
    note: str = (
        "Contacts come from mujoco.mj_forward on per-instance free bodies. "
        "Static-static world geoms are not used because MuJoCo omits those "
        "contacts. This is a real engine oracle for the compiled collision "
        "geoms, not a claim about exact B-rep contact."
    )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _insertion_stack_pairs(assembly: Any) -> set[tuple[str, str]]:
    """Pairs that share a bore because one was threaded through the other.

    A shaft runs in a bearing and the bearing sits in a housing, so the shaft
    is inside the housing bore as well -- but only the two adjacent pairs are
    mates, so the housing and the shaft are left to collide. They always do:
    the collision proxy for a modelled part is its bounding box, which has no
    bore in it, so the simulator sees a shaft driven through a solid block and
    reports the joint as jammed.

    Excluding the run is the honest reading. Whether the shaft actually fits is
    decided by ``fit_ok`` on the diameters and by the interference check on the
    real geometry; neither of those is what a box proxy can answer.
    """

    by_child = {mate.child: mate for mate in assembly.tree_mates()}
    holes = {"bore", "clearance_hole", "tapped_hole", "shaft"}
    pairs: set[tuple[str, str]] = set()
    for instance in assembly.instances:
        # Display-only ground never becomes a collision body.
        if getattr(instance.part, "category", "") == "environment":
            continue
        cursor = instance.instance_id
        for _ in range(8):          # depth guard; joint stacks are short
            mate = by_child.get(cursor)
            if mate is None:
                break
            try:
                kind = assembly._port(mate.parent, mate.parent_port).kind
            except Exception:
                break
            if kind not in holes:
                break
            if mate.parent != instance.instance_id:
                pairs.add((mate.parent, instance.instance_id))
            cursor = mate.parent
    return pairs


def _compile_instances_for_collision(
    assembly: Assembly,
    poses: dict[str, float] | None = None,
) -> tuple[str, CompileReport]:
    """Compile each instance as its own fixed body so contacts are reported.

    ``compile_assembly`` welds every geom into one body; MuJoCo does not report
    self-collisions inside a body. Collision checking needs separate bodies.

    ``poses`` selects a configuration via ``assembly.solve(poses)`` without
    mutating stored mate values — required for range-of-motion sweeps.
    """

    placements = assembly.solve(poses)
    bodies: list[str] = []
    approximated: dict[str, int] = {}
    exact = 0
    index = 0

    for instance in assembly.instances:
        # Display-only ground never becomes a collision body.
        if getattr(instance.part, "category", "") == "environment":
            continue
        world = placements[instance.instance_id]
        geoms: list[str] = []
        for solid in instance.part.solids:
            # Visual-only geometry is not a contact body here either.
            if not getattr(solid, "collides", True):
                continue
            xmls, substitution = _geom_xml(solid, world, index)
            for xml in xmls:
                # Force collision participation between instance bodies.
                xml = xml.replace(
                    'condim="4" friction="0.9 0.02 0.001"/>',
                    'condim="4" friction="0.9 0.02 0.001" '
                    'contype="1" conaffinity="1"/>',
                )
                geoms.append(xml)
            if substitution:
                approximated[substitution] = approximated.get(substitution, 0) + 1
            else:
                exact += 1
            index += len(xmls)
        body_name = instance.instance_id
        bodies.append(
            f'    <body name="{body_name}" pos="0 0 0">\n'
            f'      <freejoint name="{body_name}_free"/>\n'
            + "\n".join(geoms)
            + "\n    </body>"
        )

    # Mated parts touch on purpose — that is what a mate is. A carriage rides
    # its rail, a screw sits in its bore, a foot presses on a leg. Reporting
    # those as collisions makes every correct assembly fail, so the declared
    # pairs are excluded and only undeclared overlaps are left to find.
    pairs = {
        (mate.parent, mate.child) for mate in assembly.mates
    } | {tuple(pair) for pair in assembly.allowed_contacts}
    pairs |= _insertion_stack_pairs(assembly)
    exclusions = "\n".join(
        f'    <exclude body1="{first}" body2="{second}"/>'
        for first, second in sorted(pairs)
    )
    contact_block = (
        f"  <contact>\n{exclusions}\n  </contact>\n" if exclusions else ""
    )

    model = f"""<mujoco model="{assembly.id}_collision">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
{chr(10).join(bodies)}
  </worldbody>
{contact_block}</mujoco>
"""
    report = CompileReport(
        assembly_id=assembly.id,
        geom_count=index,
        exact_geom_count=exact,
        approximated=approximated,
        mass_kg=0.0,
        centre_of_mass_m=(0.0, 0.0, 0.0),
    )
    return model, report


@gated("mjcf.check_assembly_collisions")
def check_assembly_collisions(
    assembly: Assembly,
    poses: dict[str, float] | None = None,
) -> AssemblyCollisionReport:
    """Ask MuJoCo whether any two design instances occupy the same space.

    Each instance is a separate fixed body. Contacts are read from ``data.ncon``
    after ``mj_forward`` — no dynamics, no hardcoded pass/fail.

    When ``poses`` is given, the check uses that configuration via
    ``assembly.solve(poses)`` and does not write joint values onto the mates.
    Omitting ``poses`` checks the design's stored (rest / current) pose only.
    """

    import mujoco

    if len(assembly.instances) < 2:
        model_xml, report = _compile_instances_for_collision(assembly, poses=poses)
        return AssemblyCollisionReport(
            assembly_id=assembly.id,
            backend_version=mujoco.__version__,
            collision_free=True,
            contact_count=0,
            contacts=[],
            first_collision=None,
            compile_report=report,
        )

    model_xml, report = _compile_instances_for_collision(assembly, poses=poses)
    runtime = MuJoCoRuntime(model_xml, adapter="mujoco_collision_probe_v1")
    model = runtime.model
    data = runtime.data
    runtime.forward()

    contacts: list[ContactPair] = []
    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        geom_a = contact.geom1
        geom_b = contact.geom2
        body_a = int(model.geom_bodyid[geom_a])
        body_b = int(model.geom_bodyid[geom_b])
        name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a) or ""
        name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b) or ""
        if not name_a or not name_b or name_a == name_b:
            continue
        geom_name_a = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_a))
            or f"g{int(geom_a)}"
        )
        geom_name_b = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_b))
            or f"g{int(geom_b)}"
        )
        contacts.append(
            ContactPair(
                geom_a=geom_name_a,
                geom_b=geom_name_b,
                body_a=name_a,
                body_b=name_b,
                distance_m=float(contact.dist),
            )
        )

    first = contacts[0] if contacts else None
    return AssemblyCollisionReport(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        collision_free=not contacts,
        contact_count=len(contacts),
        contacts=contacts,
        first_collision=first,
        compile_report=report,
    )


__all__ = [
    "EXACT_SHAPES",
    "SHAPE_SUBSTITUTIONS",
    "AssemblyCollisionReport",
    "AssemblySimulation",
    "CompileReport",
    "ContactPair",
    "check_assembly_collisions",
    "compile_assembly",
    "simulate_assembly",
]
