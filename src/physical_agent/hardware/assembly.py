"""Combine catalogue parts into a thing, by mating ports.

An assembly places one instance in the world and then attaches everything else
to it. A mate says "this port of that part meets that port of this one", and the
placement follows from the two port frames — you do not type world coordinates
for every screw.

Mating convention: a port's local ``+Z`` points *out* of its part. Two mated
ports face each other, so the child is rotated 180 degrees about X relative to
the parent port, then optionally rolled about the shared axis and offset along
it.

The mate graph used for placement is a spanning tree (one tree parent per
child). A second attachment that would close a loop is recorded with
``role="closure"`` and solved by ``loop_closure``, not by the wave solver.

Interface compatibility is checked, not assumed: an M5 screw does not go into an
M3 tapped hole, and the checker says so with both designations.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalogue import CatalogPart, Port
from .solids import Mesh, Transform, combine

#: ``__dict__`` slot holding ``(scene fingerprint, scene digest)``. Not a model
#: field and never serialised; see :meth:`Assembly.scene_sha256`.
_SCENE_DIGEST_CACHE = "_scene_digest"

#: Port kinds that may legitimately mate with each other.
COMPATIBLE_KINDS: dict[str, set[str]] = {
    # A clearance hole exists to pass a shank through, and a tapped hole exists
    # to receive one -- so both take a shaft. Leaving `shaft` off these two was
    # a real gap: it made "put this screw in that hole", the most common
    # operation in the catalogue, an incompatible mate.
    "clearance_hole": {"tapped_hole", "clearance_hole", "tslot", "face", "shaft"},
    # A tapped hole is a hole in a face; something bolted to it seats against
    # that face, so a plain face is a valid partner too.
    "tapped_hole": {"clearance_hole", "tapped_hole", "face", "shaft"},
    "tslot": {"clearance_hole", "face", "tslot", "tapped_hole"},
    "face": {"face", "tslot", "clearance_hole", "tapped_hole", "bolt_pattern"},
    "bolt_pattern": {"bolt_pattern", "face"},
    "bore": {"shaft", "bore"},
    "shaft": {"bore", "clearance_hole", "tapped_hole"},
}


class MateFinding(BaseModel):
    """One compatibility observation about a mate."""

    model_config = ConfigDict(extra="forbid")

    mate_index: int
    code: str
    passed: bool
    detail: str
    measured: dict[str, Any] = Field(default_factory=dict)


class Instance(BaseModel):
    """One placed copy of a catalogue part."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part: CatalogPart
    #: Set only for instances anchored directly in world coordinates.
    world_transform: Transform | None = None
    #: Editable nested assembly when this instance is a live subassembly
    #: module rather than a frozen envelope-only promotion. ``solve()`` still
    #: treats the instance as one part; call ``flatten_assembly`` to inline.
    nested_assembly: Assembly | None = None


#: What a mate permits. ``fixed`` is a weld; the other two leave exactly one
#: degree of freedom along or about the shared port axis.
JointKind = Literal["fixed", "prismatic", "revolute"]

#: Spanning-tree mates place geometry; ``closure`` mates close a loop and are
#: solved by ``loop_closure`` rather than by the tree wave solver.
MateRole = Literal["tree", "closure"]


class Mate(BaseModel):
    """Attach ``child.child_port`` to ``parent.parent_port``.

    A mate is rigid unless it declares a joint. ``prismatic`` slides the child
    along the shared port axis and ``revolute`` turns it about that axis, which
    are the only two motions a port pair can physically allow: the ports stay
    coincident either way.

    ``role="closure"`` records a second attachment that would otherwise make
    the mate graph cyclic. The tree solver ignores it; ``solve_closures``
    drives free joint values until the residual is small.
    """

    model_config = ConfigDict(extra="forbid")

    child: str
    child_port: str
    parent: str
    parent_port: str
    roll_rad: float = 0.0
    offset_m: float = 0.0
    #: Lateral shift within the mating plane, for repeated features such as a
    #: row of screws along one extrusion face.
    slide_m: tuple[float, float] = (0.0, 0.0)
    joint: JointKind = "fixed"
    #: Which axis of the mating frame the joint uses. A port's +Z is its
    #: outward normal and its +X runs along the part, so a carriage on a rail
    #: travels along ``x`` while a telescoping tube extends along ``z``.
    #: Revolute joints turn about ``z``: that is the only rotation which keeps
    #: two mated ports coincident and facing.
    joint_axis: Literal["x", "y", "z"] = "z"
    #: Travel limits: metres for prismatic, radians for revolute. Ignored when
    #: the mate is fixed.
    limits: tuple[float, float] = (0.0, 0.0)
    #: Where in that range the joint currently sits.
    pose: float = 0.0
    role: MateRole = "tree"

    @model_validator(mode="after")
    def _check_limits(self) -> Mate:
        low, high = self.limits
        if self.joint != "fixed":
            if high < low:
                raise ValueError(
                    f"mate {self.child!r}: limits {self.limits} are inverted"
                )
            if high == low:
                raise ValueError(
                    f"mate {self.child!r}: a {self.joint} joint with zero travel "
                    "is a fixed mate; say so instead"
                )
            if self.joint == "revolute" and self.joint_axis != "z":
                raise ValueError(
                    f"mate {self.child!r}: a revolute joint turns about z; "
                    f"{self.joint_axis!r} would separate the mated ports"
                )
        return self

    @property
    def travel(self) -> float:
        """Range of motion, in metres or radians."""

        return 0.0 if self.joint == "fixed" else self.limits[1] - self.limits[0]

    def clamped(self, value: float) -> float:
        """A joint value held inside its limits."""

        if self.joint == "fixed":
            return 0.0
        return max(self.limits[0], min(self.limits[1], float(value)))


def _flip_matrix(roll_rad: float, offset_m: float,
                 slide_m: tuple[float, float]) -> np.ndarray:
    """Face the child port back down the parent port's axis."""

    flip = np.eye(4)
    flip[:3, :3] = np.array(
        [
            [math.cos(roll_rad), math.sin(roll_rad), 0.0],
            [math.sin(roll_rad), -math.cos(roll_rad), 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    flip[0, 3] = slide_m[0]
    flip[1, 3] = slide_m[1]
    flip[2, 3] = offset_m
    return flip


def _geometry_mass_kg(part: CatalogPart) -> float | None:
    """What volume × density alone says this part weighs, ignoring declarations.

    Kept cheap on purpose — this runs once per instance in a manifest, so it
    uses the proxy volume (or a short sample when the part has voids) rather
    than the 60,000-sample integral ``part_mass_properties`` uses.
    """

    from .catalogue import material_density_kg_m3

    density = material_density_kg_m3(part.material)
    if density is None:
        return None
    if part.has_subtractive_geometry:
        from .massprops import union_volume_m3

        try:
            return union_volume_m3(part.solids) * density
        except ValueError:
            return None
    return part.collision_mesh().volume_m3() * density


class Assembly(BaseModel):
    """A graph of parts joined by mates."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str = ""
    instances: list[Instance] = Field(default_factory=list)
    mates: list[Mate] = Field(default_factory=list)
    #: Soft geometric constraints (parallel, distance, clearance). Stored as
    #: plain dicts so this module does not import the constraint solver.
    constraint_records: list[dict[str, Any]] = Field(default_factory=list)
    #: Requirements this design is contracted to meet. Stored alongside the
    #: geometry so a design carries its own acceptance criteria: a saved
    #: document is then checkable without anyone remembering what it was for.
    requirement_records: list[dict[str, Any]] = Field(default_factory=list)
    #: Named parameters and the expressions between them.
    parameter_records: dict[str, Any] = Field(default_factory=dict)
    #: Instance pairs that are meant to touch but cannot be expressed as a
    #: spanning-tree mate. Prefer a ``role="closure"`` mate when the second
    #: attachment is a kinematic joint; use this for transmission contacts
    #: (ball nut on screw) that are not loop joints.
    allowed_contacts: list[tuple[str, str]] = Field(default_factory=list)
    #: Whether this design stands on its own. A desk does; a linear axis bolts
    #: to a bench, and judging it by whether its centre of mass sits inside its
    #: own footprint asks the wrong question of it.
    free_standing: bool = True

    # -- construction --------------------------------------------------- #

    @gated("physical_agent.hardware.assembly.Assembly.add")
    def add(
        self,
        instance_id: str,
        part: CatalogPart,
        *,
        world_transform: Transform | None = None,
    ) -> Assembly:
        if any(item.instance_id == instance_id for item in self.instances):
            raise ValueError(f"duplicate instance id {instance_id!r}")
        self.instances.append(
            Instance(
                instance_id=instance_id, part=part, world_transform=world_transform
            )
        )
        return self

    @gated("physical_agent.hardware.assembly.Assembly.mate")
    def mate(
        self,
        child: str,
        child_port: str,
        parent: str,
        parent_port: str,
        *,
        roll_rad: float = 0.0,
        offset_m: float = 0.0,
        slide_m: tuple[float, float] = (0.0, 0.0),
        joint: JointKind = "fixed",
        joint_axis: Literal["x", "y", "z"] = "z",
        limits: tuple[float, float] = (0.0, 0.0),
        pose: float = 0.0,
        role: MateRole = "tree",
    ) -> Assembly:
        self.mates.append(
            Mate(
                child=child,
                child_port=child_port,
                parent=parent,
                parent_port=parent_port,
                roll_rad=roll_rad,
                offset_m=offset_m,
                slide_m=slide_m,
                joint=joint,
                joint_axis=joint_axis,
                limits=limits,
                pose=pose,
                role=role,
            )
        )
        if role == "closure":
            self.allow_contact(child, parent)
        return self

    @gated("physical_agent.hardware.assembly.Assembly.tree_mates")
    def tree_mates(self) -> list[Mate]:
        """Spanning-tree mates used by ``solve`` / motion / articulated MJCF."""

        return [item for item in self.mates if item.role == "tree"]

    @gated("physical_agent.hardware.assembly.Assembly.closure_mates")
    def closure_mates(self) -> list[Mate]:
        """Loop-closing mates; ignored by the tree wave solver."""

        return [item for item in self.mates if item.role == "closure"]

    @gated("physical_agent.hardware.assembly.Assembly.allow_contact")
    def allow_contact(self, first: str, second: str) -> Assembly:
        """Declare that two instances are permitted to touch."""

        self.instance(first)
        self.instance(second)
        pair = (first, second) if first <= second else (second, first)
        if pair not in self.allowed_contacts:
            self.allowed_contacts.append(pair)
        return self

    @gated("physical_agent.hardware.assembly.Assembly.contact_is_allowed")
    def contact_is_allowed(self, first: str, second: str) -> bool:
        pair = (first, second) if first <= second else (second, first)
        return pair in {
            (a, b) if a <= b else (b, a) for a, b in self.allowed_contacts
        }

    # -- lookup ---------------------------------------------------------- #

    @gated("physical_agent.hardware.assembly.Assembly.instance")
    def instance(self, instance_id: str) -> Instance:
        for item in self.instances:
            if item.instance_id == instance_id:
                return item
        raise KeyError(
            f"assembly {self.id!r} has no instance {instance_id!r}; "
            f"available: {[item.instance_id for item in self.instances]}"
        )

    def _port(self, instance_id: str, port_id: str) -> Port:
        return self.instance(instance_id).part.port(port_id)

    # -- solving ---------------------------------------------------------- #

    @gated("physical_agent.hardware.assembly.Assembly.joint_value")
    def joint_value(
        self, mate: Mate, poses: dict[str, float] | None = None
    ) -> float:
        """Where a joint sits: the override if given, else its stored pose."""

        if mate.joint == "fixed":
            return 0.0
        raw = mate.pose if poses is None else poses.get(mate.child, mate.pose)
        return mate.clamped(raw)

    @gated("physical_agent.hardware.assembly.Assembly.solve")
    def solve(
        self, poses: dict[str, float] | None = None
    ) -> dict[str, Transform]:
        """Resolve every instance's world placement.

        Anchored instances come from ``world_transform``; everything else is
        derived from its mate. Raises on a missing anchor or a dependency cycle.

        ``poses`` maps a mated instance id to a joint value, so the same
        assembly can be solved at any configuration without being mutated —
        which is what lets motion analysis sweep a range and put it back.
        """

        placements: dict[str, Transform] = {
            item.instance_id: item.world_transform
            for item in self.instances
            if item.world_transform is not None
        }
        if not placements:
            raise ValueError(
                f"assembly {self.id!r} has no anchored instance; give exactly "
                "one instance a world_transform"
            )

        by_child: dict[str, Mate] = {}
        for mate in self.tree_mates():
            if mate.child in by_child:
                raise ValueError(
                    f"instance {mate.child!r} is mated more than once; an "
                    "instance has one tree parent (use role='closure' for a "
                    "loop joint)"
                )
            by_child[mate.child] = mate

        pending = [
            item.instance_id
            for item in self.instances
            if item.instance_id not in placements
        ]
        progressed = True
        while pending and progressed:
            progressed = False
            remaining: list[str] = []
            for instance_id in pending:
                mate = by_child.get(instance_id)
                if mate is None:
                    raise ValueError(
                        f"instance {instance_id!r} is neither anchored nor mated"
                    )
                if mate.parent not in placements:
                    remaining.append(instance_id)
                    continue
                parent_world = placements[mate.parent].matrix
                parent_port = self._port(mate.parent, mate.parent_port)
                child_port = self._port(mate.child, mate.child_port)
                # A joint is one extra term on the mate it already had: a
                # prismatic joint adds to the offset along the shared axis, a
                # revolute one adds to the roll about it.
                value = self.joint_value(mate, poses)
                roll = mate.roll_rad + (value if mate.joint == "revolute" else 0.0)
                offset = mate.offset_m
                slide = list(mate.slide_m)
                if mate.joint == "prismatic":
                    if mate.joint_axis == "x":
                        slide[0] += value
                    elif mate.joint_axis == "y":
                        slide[1] += value
                    else:
                        offset += value
                matrix = (
                    parent_world
                    @ parent_port.transform.matrix
                    @ _flip_matrix(roll, offset, (slide[0], slide[1]))
                    @ np.linalg.inv(child_port.transform.matrix)
                )
                placements[instance_id] = Transform.from_matrix(matrix)
                progressed = True
            pending = remaining

        if pending:
            raise ValueError(
                f"assembly {self.id!r} has an unresolvable mate cycle involving "
                f"{sorted(pending)}"
            )
        return placements

    # -- checks ------------------------------------------------------------ #

    @gated("physical_agent.hardware.assembly.Assembly.check_interfaces")
    def check_interfaces(self) -> list[MateFinding]:
        """Reject mates whose ports cannot physically join."""

        findings: list[MateFinding] = []
        for index, mate in enumerate(self.mates):
            parent = self._port(mate.parent, mate.parent_port)
            child = self._port(mate.child, mate.child_port)

            allowed = COMPATIBLE_KINDS.get(parent.kind, set())
            kinds_ok = child.kind in allowed
            findings.append(
                MateFinding(
                    mate_index=index,
                    code="port_kinds_compatible",
                    passed=kinds_ok,
                    detail=(
                        f"{mate.parent}.{mate.parent_port} ({parent.kind}) with "
                        f"{mate.child}.{mate.child_port} ({child.kind})"
                    ),
                    measured={"parent_kind": parent.kind, "child_kind": child.kind},
                )
            )

            # Thread and bore designations must agree when both declare one.
            if parent.designation and child.designation:
                threaded = {"clearance_hole", "tapped_hole"}
                if parent.kind in threaded and child.kind in threaded:
                    match = parent.designation == child.designation
                    findings.append(
                        MateFinding(
                            mate_index=index,
                            code="thread_designations_match",
                            passed=match,
                            detail=(
                                f"{parent.designation} against "
                                f"{child.designation}"
                            ),
                            measured={
                                "parent": parent.designation,
                                "child": child.designation,
                            },
                        )
                    )
        return findings

    # -- outputs ------------------------------------------------------------ #

    @gated("physical_agent.hardware.assembly.Assembly.mesh")
    def mesh(self) -> Mesh:
        placements = self.solve()
        return combine(
            item.part.mesh().transformed(placements[item.instance_id])
            for item in self.instances
        )

    @gated("physical_agent.hardware.assembly.Assembly.collision_mesh")
    def collision_mesh(self) -> Mesh:
        """Solids-only mesh for digests and collision-proxy bounds."""

        placements = self.solve()
        return combine(
            item.part.collision_mesh().transformed(placements[item.instance_id])
            for item in self.instances
        )

    def _scene_fingerprint(self) -> str:
        """Cheap key over every input the scene digest is derived from.

        Placement plus part geometry, in instance order, which is precisely
        what ``collision_mesh`` consumes. Costs about 60 ms on a design where
        the digest itself costs seconds, and it reads the live objects rather
        than a revision counter — tools that mutate an assembly in place
        without going through ``EditSession`` are common here, and a counter
        would report those designs as unchanged.

        Instance ids are excluded on purpose: renaming an instance does not
        move a triangle, and the digest it guards would not change either.
        """

        hasher = hashlib.sha256()
        placements = self.solve()
        for item in self.instances:
            hasher.update(repr(placements[item.instance_id].model_dump()).encode())
            hasher.update(item.part.collision_fingerprint().encode())
        return hasher.hexdigest()

    @gated("physical_agent.hardware.assembly.Assembly.scene_sha256")
    def scene_sha256(self) -> str:
        """Digest of the collision-proxy geometry, memoised on the geometry.

        The digest is the same value ``collision_mesh().content_sha256`` has
        always returned — recorded scene hashes must not move — but it is
        computed once per distinct scene rather than once per caller. Sessions
        ask for it on nearly every tool call, several times per call, and on a
        28-instance quadcopter that was 26 s a time.

        The cache holds one entry, keyed by :meth:`_scene_fingerprint`. An
        assembly is edited far more often than it is branched, and a one-entry
        cache cannot go stale in the way a keyed-by-revision one can: the key
        *is* the geometry.

        It lives in ``__dict__`` rather than in a ``PrivateAttr`` because
        pydantic compares private attributes in ``__eq__``, which would make a
        cached assembly unequal to an identical uncached one. Non-field
        ``__dict__`` keys are filtered out of both equality and serialisation,
        so nothing else can see this.
        """

        if not self.instances:
            return hashlib.sha256(b"").hexdigest()
        key = self._scene_fingerprint()
        cached = self.__dict__.get(_SCENE_DIGEST_CACHE)
        if cached is not None and cached[0] == key:
            return cached[1]
        digest = self.collision_mesh().content_sha256
        # Re-key: a solid that stores a recipe instead of triangles tessellates
        # itself on first use and caches the result, so the fingerprint taken
        # before the build describes a state that no longer exists. Storing the
        # post-build key is what makes the *second* call a hit.
        self.__dict__[_SCENE_DIGEST_CACHE] = (self._scene_fingerprint(), digest)
        return digest

    @gated("physical_agent.hardware.assembly.Assembly.bounds")
    def bounds(self) -> tuple[tuple[float, float, float], ...]:
        return self.mesh().bounds()

    @gated("physical_agent.hardware.assembly.Assembly.mass_kg")
    def mass_kg(self) -> float:
        total = 0.0
        for item in self.instances:
            mass = item.part.estimated_mass_kg()
            if mass is not None:
                total += mass
        return total

    @gated("physical_agent.hardware.assembly.Assembly.mass_report")
    def mass_report(self) -> dict[str, Any]:
        """Total mass split by where each instance's number came from.

        A single "estimated mass" figure conceals the one thing a reader needs:
        whether it is the author's declaration or the compiler's guess. When a
        declared mass and the geometry disagree, both appear here — reporting
        the geometry figure over the declaration is wrong, and reporting it
        without saying so is worse.
        """

        by_status: dict[str, dict[str, Any]] = {}
        entries: list[dict[str, Any]] = []
        total = 0.0
        unknown: list[str] = []
        for item in self.instances:
            part = item.part
            mass = part.estimated_mass_kg()
            declared = part.mass_kg
            status = (
                str(part.parameters.get("mass_status") or "declared")
                if declared is not None
                else "estimated_from_geometry_and_material_density"
                if mass is not None
                else "missing"
            )
            if mass is None:
                unknown.append(item.instance_id)
            else:
                total += mass
            bucket = by_status.setdefault(status, {"count": 0, "mass_kg": 0.0})
            bucket["count"] += 1
            bucket["mass_kg"] += mass or 0.0
            geometry_mass = _geometry_mass_kg(part)
            entries.append(
                {
                    "instance_id": item.instance_id,
                    "part_id": part.id,
                    "material": part.material,
                    "mass_kg": mass,
                    "mass_status": status,
                    "declared_mass_kg": declared,
                    "geometry_mass_kg": geometry_mass,
                    "declared_to_geometry_ratio": (
                        declared / geometry_mass
                        if declared is not None and geometry_mass
                        else None
                    ),
                    "density_kg_m3": part.parameters.get("material_density_kg_m3"),
                    "density_status": part.parameters.get(
                        "material_density_status", "missing"
                    ),
                    "inertia_status": part.parameters.get("inertia_status", "derived"),
                }
            )
        for bucket in by_status.values():
            bucket["mass_kg"] = round(bucket["mass_kg"], 6)
        declared_mass = sum(
            item["mass_kg"] or 0.0
            for item in entries
            if item["declared_mass_kg"] is not None
        )
        return {
            "total_mass_kg": round(total, 6),
            "declared_mass_kg": round(declared_mass, 6),
            "estimated_mass_kg": round(total - declared_mass, 6),
            "declared_fraction": (round(declared_mass / total, 4) if total > 0 else None),
            "by_status": by_status,
            "instances_without_mass": unknown,
            "instances": entries,
            "note": (
                "a declared mass_kg always wins over volume x density; the "
                "geometric figure it displaced is reported per part by "
                "massprops.part_mass_properties"
            ),
        }

    @gated("physical_agent.hardware.assembly.Assembly.rollup")
    def rollup(self) -> list[dict[str, Any]]:
        """Group instances into a parts list by catalogue part.

        When a part was placed from a builder that has grounded buyable
        examples, those manufacturer designations are attached as
        ``catalogue_examples`` so a BOM can be sourced against. Sourcing
        itself stays unsourced — no price or cart.
        """

        from .grounded_catalogue import examples_for_builder

        grouped: dict[str, dict[str, Any]] = {}
        for item in self.instances:
            builder = item.part.parameters.get("builder")
            # The placed envelope goes with the lookup so a designation
            # resolved through a family has to be the right *size* as well as
            # the right kind of thing.
            low, high = item.part.mesh().bounds()
            envelope = tuple(high[i] - low[i] for i in range(3))
            examples = (
                examples_for_builder(str(builder), envelope_m=envelope)
                if builder else []
            )
            entry = grouped.setdefault(
                item.part.id,
                {
                    "part_id": item.part.id,
                    "name": item.part.name,
                    "category": item.part.category,
                    "standard": item.part.standard,
                    # The published designation is what someone types into a
                    # search box -- "6001-2RS", "MGN12". For a part that has no
                    # verified example yet it is the entire sourcing handle, so
                    # it belongs on the line rather than only in the spec.
                    "designation": str(
                        item.part.parameters.get("designation", "") or ""
                    ),
                    "material": item.part.material,
                    "builder": builder,
                    # How this part is obtained, and the exact text to order
                    # or search against.
                    "procurement": str(
                        item.part.parameters.get("procurement", "") or ""
                    ),
                    "order_as": str(
                        item.part.parameters.get("order_as", "") or ""
                    ),
                    # How a fabricated part is actually made, when its author
                    # said. Without these the sourcing default assumed a solid
                    # body to print, and sent a wiring harness to a print
                    # service.
                    "fabrication": str(
                        item.part.parameters.get("fabrication", "") or ""
                    ),
                    "geometry_status": str(
                        item.part.parameters.get("geometry_status", "") or ""
                    ),
                    "quantity": 0,
                    "unit_mass_kg": item.part.estimated_mass_kg(),
                    "catalogue_examples": examples,
                    "continuous_torque_nm": item.part.parameters.get(
                        "continuous_torque_nm"
                    ),
                    "continuous_torque_status": str(
                        item.part.parameters.get("continuous_torque_status")
                        or "missing"
                    ),
                    "shaft_diameter_m": _shaft_diameter_m(item.part),
                    "sourcing": {
                        # Grounded means a verified designation exists to shop
                        # against; it never means priced, in stock, or bought.
                        "status": "unsourced",
                        "grounded": bool(examples),
                        "note": (
                            "designation only; no vendor, price, lead time, or "
                            "availability asserted"
                        ),
                    },
                },
            )
            entry["quantity"] += 1

        lines = sorted(grouped.values(), key=lambda entry: entry["part_id"])
        # How each line is obtained, on the line itself: ordered against a
        # verified designation, fabricated from geometry the design already
        # carries, or missing. "Missing" is the only failing state, and saying
        # so beats a status that lumps a printed bracket in with a bearing
        # nobody has identified.
        from .sourcing import classify_line

        for line in lines:
            line["resolution"] = classify_line(line).resolution
        return lines

    @gated("physical_agent.hardware.assembly.Assembly.scene")
    def scene(self) -> dict[str, Any]:
        """A viewer-ready scene: every solid placed in world coordinates."""

        placements = self.solve()
        objects: list[dict[str, Any]] = []
        for item in self.instances:
            world = placements[item.instance_id]
            display = item.part.display_mesh
            if display is not None and display.triangles:
                mesh = display.transformed(world)
                color = (
                    item.part.solids[0].color_hex if item.part.solids else "#7EB6FF"
                )
                material = (
                    item.part.solids[0].material
                    if item.part.solids
                    else item.part.material
                )
                objects.append(
                    {
                        "instance_id": item.instance_id,
                        "part_id": item.part.id,
                        "solid_index": 0,
                        "color_hex": color,
                        "material": material,
                        "vertices": mesh.vertices,
                        "normals": mesh.normals,
                        "triangles": mesh.triangles,
                    }
                )
                continue
            for index, solid in enumerate(item.part.solids):
                mesh = solid.mesh().transformed(world)
                if not mesh.triangles:
                    continue
                objects.append(
                    {
                        "instance_id": item.instance_id,
                        "part_id": item.part.id,
                        "solid_index": index,
                        "color_hex": solid.color_hex,
                        "material": solid.material,
                        "vertices": mesh.vertices,
                        "normals": mesh.normals,
                        "triangles": mesh.triangles,
                    }
                )
        low, high = self.mesh().bounds()
        return {
            "schema_version": "1.0",
            "assembly_id": self.id,
            "name": self.name,
            "description": self.description,
            "length_unit": "m",
            "bounds_m": {"minimum": list(low), "maximum": list(high)},
            "instance_count": len(self.instances),
            "objects": objects,
        }

    @gated("physical_agent.hardware.assembly.Assembly.manifest")
    def manifest(self) -> dict[str, Any]:
        findings = self.check_interfaces()
        low, high = self.mesh().bounds()
        payload = {
            "schema_version": "1.0",
            "assembly_id": self.id,
            "name": self.name,
            "description": self.description,
            "instance_count": len(self.instances),
            "mate_count": len(self.mates),
            "estimated_mass_kg": round(self.mass_kg(), 4),
            "mass_status": "estimated_from_display_solids",
            "mass_provenance": self.mass_report(),
            "bounds_m": {"minimum": list(low), "maximum": list(high)},
            "size_m": [round(hi - lo, 4) for lo, hi in zip(low, high, strict=True)],
            "interface_checks": {
                "passed": all(item.passed for item in findings),
                "findings": [item.model_dump(mode="json") for item in findings],
            },
            "parts": self.rollup(),
            "total_cost": None,
            "total_cost_status": "missing",
            "human_review_status": "required",
        }
        payload["content_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return payload


@gated("physical_agent.hardware.assembly.assemble")
def assemble(
    assembly_id: str,
    name: str,
    *,
    description: str = "",
    instances: Iterable[tuple[str, CatalogPart]] = (),
) -> Assembly:
    result = Assembly(id=assembly_id, name=name, description=description)
    for instance_id, part in instances:
        result.add(instance_id, part)
    return result


def _shaft_diameter_m(part: CatalogPart) -> float | None:
    """Shaft diameter from a shaft port, or ``shaft_d`` parameter when present."""

    for port in part.ports:
        if port.kind != "shaft":
            continue
        diameter = port.parameters.get("diameter_m")
        if diameter is not None:
            return float(diameter)
    shaft_d = part.parameters.get("shaft_d")
    if shaft_d is not None:
        return float(shaft_d)
    return None


__all__ = [
    "COMPATIBLE_KINDS",
    "Assembly",
    "Instance",
    "JointKind",
    "Mate",
    "MateFinding",
    "MateRole",
    "assemble",
]
