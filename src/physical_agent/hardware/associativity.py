"""Geometry that is defined by other geometry, and rebuilds when it moves.

Every custom part in Franklin is currently drawn blind. You place a bracket at
coordinates you worked out by hand, run a checker, discover the datum was wrong,
and try again. That loop is survivable for four tubes on a quadcopter frame —
barely; it took three attempts — and it does not scale to the two hundred
bespoke parts in a humanoid, because each one is defined by neighbours that are
themselves still moving.

What is missing is not a modelling operation. It is the sentence *"this face is
three millimetres off that part's swept envelope"* — a part whose geometry is a
**function of** other parts rather than a set of numbers that happened to agree
with them once.

This module is that function. Three pieces:

**References** name geometry belonging to something else: a port's frame, an
actuator's bolt circle, an instance's envelope, or — the one that matters for a
limb — the envelope a moving part sweeps through its whole range of motion.
Each resolves against the live assembly and hashes what it resolved to.

**Derived specs** build a part from references plus literals. The part is not
stored as geometry; it is stored as the recipe, exactly as
:mod:`physical_agent.hardware.features` stores a feature tree and
:mod:`physical_agent.hardware.sculpt` stores strokes. Geometry is what you get
when you evaluate it.

**A dependency graph** orders rebuilds, refuses cycles, and marks a derived part
stale the moment anything it references changes. That last part is what makes
this associativity rather than a one-time convenience: move the hip actuator and
the thigh shell knows.

Deliberate limits. References resolve to *frames, circles and boxes* — not to
faces of a B-rep, because Franklin has no persistent face identity and a
reference to "face 7" would break the first time a feature was inserted
upstream. Envelopes are axis-aligned in the referenced part's own frame, so a
clearance derived from one is conservative rather than tight. Both are honest
approximations that survive an edit, which a precise reference that silently
rebinds would not.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Vector3 = tuple[float, float, float]

ReferenceKind = Literal[
    "port_frame",
    "bolt_circle",
    "envelope",
    "swept_envelope",
    "mate_axis",
]

DerivedBuilder = Literal[
    "mounting_plate",
    "clearance_shell",
    "spacer",
]

#: Samples taken across a joint's travel when sweeping an envelope. Odd, so the
#: neutral pose is always one of them.
SWEEP_SAMPLES = 9


class AssociativityError(ValueError):
    """A reference that cannot be resolved, or a graph that cannot be ordered."""


# ------------------------------------------------------------------ #
# References
# ------------------------------------------------------------------ #


class Reference(BaseModel):
    """A named piece of somebody else's geometry."""

    model_config = ConfigDict(extra="forbid")

    kind: ReferenceKind
    #: The instance this reference reads.
    instance_id: str
    #: Port id, for ``port_frame`` and ``bolt_circle``.
    port_id: str = ""
    #: Grow the resolved envelope by this much on every side. This is the
    #: "3 mm off that envelope" in the module docstring.
    clearance_m: float = 0.0
    #: For ``swept_envelope``: which mated instance's joint to sweep. Defaults
    #: to the referenced instance itself.
    sweep_instance_id: str = ""

    def token(self) -> str:
        return f"{self.kind}:{self.instance_id}:{self.port_id or '-'}"


class Resolved(BaseModel):
    """What a reference actually pointed at, at one moment."""

    model_config = ConfigDict(extra="forbid")

    kind: ReferenceKind
    origin_m: Vector3 = (0.0, 0.0, 0.0)
    normal: Vector3 = (0.0, 0.0, 1.0)
    minimum_m: Vector3 = (0.0, 0.0, 0.0)
    maximum_m: Vector3 = (0.0, 0.0, 0.0)
    diameter_m: float = 0.0
    hole_count: int = 0
    hole_diameter_m: float = 0.0
    #: How many joint poses were sampled, for a swept envelope.
    samples: int = 0
    evidence: str = "measured"

    def size_m(self) -> Vector3:
        return tuple(
            self.maximum_m[k] - self.minimum_m[k] for k in range(3)
        )  # type: ignore[return-value]

    def content_sha256(self) -> str:
        """Hash of the resolved geometry, quantised to a micron.

        Quantised because a rebuild that moves a face by a float rounding error
        is not a change, and treating it as one would mark half the design
        stale on every solve.
        """

        payload = {
            "kind": self.kind,
            "origin": [round(v * 1e6) for v in self.origin_m],
            "normal": [round(v * 1e6) for v in self.normal],
            "minimum": [round(v * 1e6) for v in self.minimum_m],
            "maximum": [round(v * 1e6) for v in self.maximum_m],
            "diameter": round(self.diameter_m * 1e6),
            "holes": self.hole_count,
            "hole_diameter": round(self.hole_diameter_m * 1e6),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def _instance(assembly: Any, instance_id: str) -> Any:
    found = next(
        (item for item in assembly.instances if item.instance_id == instance_id),
        None,
    )
    if found is None:
        raise AssociativityError(f"no instance {instance_id!r} to reference")
    return found


def _world_bounds(assembly: Any, instance_id: str,
                  poses: dict[str, float] | None = None) -> tuple[Vector3, Vector3]:
    placements = assembly.solve(poses)
    instance = _instance(assembly, instance_id)
    return instance.part.mesh().transformed(placements[instance_id]).bounds()


def _joint_range(assembly: Any, instance_id: str) -> tuple[float, float] | None:
    """Travel limits of the mate that positions this instance, if it has any."""

    mate = next(
        (item for item in assembly.mates if item.child == instance_id), None
    )
    if mate is None or getattr(mate, "joint", "fixed") == "fixed":
        return None
    limits = tuple(float(v) for v in (getattr(mate, "limits", (0.0, 0.0)) or (0.0, 0.0)))
    lower, upper = limits[0], limits[1]
    if upper <= lower:
        return None
    return (lower, upper)


@gated("physical_agent.hardware.associativity.resolve")
def resolve(assembly: Any, reference: Reference) -> Resolved:
    """Read the live assembly and return what this reference points at."""

    if reference.kind == "envelope":
        low, high = _world_bounds(assembly, reference.instance_id)
        pad = reference.clearance_m
        return Resolved(
            kind=reference.kind,
            minimum_m=tuple(v - pad for v in low),  # type: ignore[arg-type]
            maximum_m=tuple(v + pad for v in high),  # type: ignore[arg-type]
            origin_m=tuple((low[k] + high[k]) / 2.0 for k in range(3)),  # type: ignore[arg-type]
        )

    if reference.kind == "swept_envelope":
        # The union of the part's envelope across its joint travel. This is the
        # reference a limb shell is actually defined by: not where the knee is,
        # but everywhere the knee goes.
        target = reference.sweep_instance_id or reference.instance_id
        span = _joint_range(assembly, target)
        low, high = _world_bounds(assembly, reference.instance_id)
        low_list, high_list = list(low), list(high)
        samples = 1
        if span is not None:
            samples = SWEEP_SAMPLES
            for index in range(SWEEP_SAMPLES):
                fraction = index / (SWEEP_SAMPLES - 1)
                value = span[0] + (span[1] - span[0]) * fraction
                try:
                    sample_low, sample_high = _world_bounds(
                        assembly, reference.instance_id, {target: value}
                    )
                except Exception as exc:  # pragma: no cover - solver refusal
                    raise AssociativityError(
                        f"could not sweep {target!r}: {exc}"
                    ) from exc
                for axis in range(3):
                    low_list[axis] = min(low_list[axis], sample_low[axis])
                    high_list[axis] = max(high_list[axis], sample_high[axis])
        pad = reference.clearance_m
        return Resolved(
            kind=reference.kind,
            minimum_m=tuple(v - pad for v in low_list),  # type: ignore[arg-type]
            maximum_m=tuple(v + pad for v in high_list),  # type: ignore[arg-type]
            origin_m=tuple(
                (low_list[k] + high_list[k]) / 2.0 for k in range(3)
            ),  # type: ignore[arg-type]
            samples=samples,
        )

    instance = _instance(assembly, reference.instance_id)
    port = next(
        (item for item in instance.part.ports if item.id == reference.port_id),
        None,
    )
    if port is None:
        raise AssociativityError(
            f"{reference.instance_id!r} has no port {reference.port_id!r}; "
            f"available: {sorted(item.id for item in instance.part.ports)}"
        )
    placements = assembly.solve()
    world = placements[reference.instance_id].compose(port.transform)
    matrix = world.matrix
    origin = tuple(float(v) for v in matrix[:3, 3])
    normal = tuple(float(v) for v in matrix[:3, 2])

    if reference.kind in {"port_frame", "mate_axis"}:
        return Resolved(kind=reference.kind, origin_m=origin, normal=normal)

    # bolt_circle: inherit the pattern rather than re-typing it. A bracket that
    # bolts to an actuator should be defined by that actuator's pattern, so
    # changing the actuator changes the bracket instead of silently misaligning
    # it — which is precisely the failure this module exists to remove.
    parameters = port.parameters or {}
    diameter = float(
        parameters.get("bolt_circle_m")
        or parameters.get("circle_diameter_m")
        or parameters.get("diameter_m")
        or 0.0
    )
    count = int(parameters.get("bolt_count") or parameters.get("count") or 0)
    hole = float(
        parameters.get("hole_diameter_m")
        or parameters.get("clearance_diameter_m")
        or 0.0
    )
    if diameter <= 0.0 or count < 2:
        raise AssociativityError(
            f"port {reference.port_id!r} on {reference.instance_id!r} does not "
            "describe a bolt circle (needs a diameter and at least two bolts)"
        )
    return Resolved(
        kind=reference.kind, origin_m=origin, normal=normal,
        diameter_m=diameter, hole_count=count, hole_diameter_m=hole,
    )


# ------------------------------------------------------------------ #
# Derived parts
# ------------------------------------------------------------------ #


class DerivedSpec(BaseModel):
    """A part defined as a function of references and literals."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    builder: DerivedBuilder
    references: dict[str, Reference] = Field(default_factory=dict)
    parameters: dict[str, float] = Field(default_factory=dict)
    material: str = "6061-T6 aluminium"

    def depends_on(self) -> set[str]:
        sources = {item.instance_id for item in self.references.values()}
        sources |= {
            item.sweep_instance_id
            for item in self.references.values()
            if item.sweep_instance_id
        }
        return sources

    def recipe_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.model_dump(mode="json"), sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


def _build_mounting_plate(spec: DerivedSpec, resolved: dict[str, Resolved]) -> Any:
    """A plate carrying somebody else's bolt pattern."""

    from .catalogue import CatalogPart, Port
    from .solids import Solid, Transform

    circle = resolved["pattern"]
    thickness = float(spec.parameters.get("thickness_m", 0.006))
    margin = float(spec.parameters.get("margin_m", 0.008))
    hole_diameter = circle.hole_diameter_m or float(
        spec.parameters.get("hole_diameter_m", 0.0035)
    )
    outer = circle.diameter_m + 2.0 * margin

    solids = [
        Solid(shape="cylinder", radius_m=outer / 2.0, height_m=thickness,
              material=spec.material, color_hex="#B8C0C9")
    ]
    ports: list[Port] = []
    for index in range(circle.hole_count):
        angle = 2.0 * math.pi * index / circle.hole_count
        x = circle.diameter_m / 2.0 * math.cos(angle)
        y = circle.diameter_m / 2.0 * math.sin(angle)
        solids.append(
            Solid(shape="cylinder", radius_m=hole_diameter / 2.0,
                  height_m=thickness * 3.0, operation="cut",
                  transform=Transform(position_m=(x, y, 0.0)),
                  material=spec.material, color_hex="#B8C0C9")
        )
        ports.append(
            Port(id=f"hole_{index + 1}", kind="clearance_hole",
                 transform=Transform(position_m=(x, y, 0.0)),
                 parameters={"diameter_m": hole_diameter,
                             "hole_status": "modelled",
                             "note": "inherited from referenced bolt circle"})
        )
    return CatalogPart(
        id=spec.part_id, name=f"{spec.part_id} (derived plate)",
        category="custom", standard="derived from a referenced bolt circle",
        material=spec.material, solids=solids, ports=ports,
        parameters={"builder": "derived:mounting_plate",
                    "bolt_circle_m": circle.diameter_m,
                    "bolt_count": circle.hole_count},
    )


def _build_clearance_shell(spec: DerivedSpec, resolved: dict[str, Resolved]) -> Any:
    """A shell that clears an envelope — the thigh-shell case.

    Built as an outer box with the clearance volume cut out of it, so the wall
    is real material and the void is a real absence. The envelope is already
    padded by the reference's ``clearance_m``, which is where "3 mm off that
    part's swept envelope" actually lives.
    """

    from .catalogue import CatalogPart
    from .solids import Solid, Transform

    envelope = resolved["clears"]
    wall = float(spec.parameters.get("wall_m", 0.003))
    inner = envelope.size_m()
    centre = envelope.origin_m
    outer = tuple(inner[k] + 2.0 * wall for k in range(3))

    return CatalogPart(
        id=spec.part_id, name=f"{spec.part_id} (derived shell)",
        category="custom",
        standard="derived: shell clearing a referenced envelope",
        material=spec.material,
        solids=[
            Solid(shape="box", size_m=outer, material=spec.material,
                  color_hex="#C3CAD2",
                  transform=Transform(position_m=centre)),
            Solid(shape="box", size_m=inner, operation="cut",
                  material=spec.material, color_hex="#C3CAD2",
                  transform=Transform(position_m=centre)),
        ],
        parameters={"builder": "derived:clearance_shell",
                    "wall_m": wall,
                    "clears_samples": envelope.samples,
                    "inner_m": list(inner)},
    )


def _build_spacer(spec: DerivedSpec, resolved: dict[str, Resolved]) -> Any:
    """A standoff whose length is the distance between two referenced frames."""

    from .catalogue import CatalogPart
    from .solids import Solid

    start, end = resolved["from"], resolved["to"]
    span = math.dist(start.origin_m, end.origin_m)
    if span <= 0.0:
        raise AssociativityError("spacer endpoints coincide")
    diameter = float(spec.parameters.get("diameter_m", 0.008))
    return CatalogPart(
        id=spec.part_id, name=f"{spec.part_id} (derived spacer)",
        category="custom", standard="derived: spans two referenced frames",
        material=spec.material,
        solids=[Solid(shape="cylinder", radius_m=diameter / 2.0,
                      height_m=span, material=spec.material,
                      color_hex="#C4C6C7")],
        parameters={"builder": "derived:spacer", "length_m": span},
    )


_BUILDERS = {
    "mounting_plate": _build_mounting_plate,
    "clearance_shell": _build_clearance_shell,
    "spacer": _build_spacer,
}


@gated("associativity.build_derived")
def build_derived(assembly: Any, spec: DerivedSpec) -> tuple[Any, dict[str, str]]:
    """Resolve a spec's references and build its part. Returns part and hashes."""

    resolved = {name: resolve(assembly, ref) for name, ref in spec.references.items()}
    builder = _BUILDERS.get(spec.builder)
    if builder is None:
        raise AssociativityError(f"unknown derived builder {spec.builder!r}")
    part = builder(spec, resolved)
    return part, {name: item.content_sha256() for name, item in resolved.items()}


# ------------------------------------------------------------------ #
# The graph
# ------------------------------------------------------------------ #


@gated("physical_agent.hardware.associativity.rebuild_order")
def rebuild_order(specs: list[DerivedSpec]) -> list[str]:
    """Topological order over derived parts, refusing cycles.

    Derived parts can reference other derived parts — a shell around a bracket
    that itself came from an actuator's bolt circle — so the order is not the
    order they were declared in. A cycle is refused rather than iterated,
    because "this part is 3 mm off that one, which is 3 mm off this one" has no
    fixed point and would otherwise rebuild forever.
    """

    produced = {spec.part_id for spec in specs}
    pending = {
        spec.part_id: spec.depends_on() & produced for spec in specs
    }
    ordered: list[str] = []
    while pending:
        ready = sorted(
            name for name, blockers in pending.items() if not blockers
        )
        if not ready:
            raise AssociativityError(
                "cyclic derived-part references: "
                f"{sorted(pending)} cannot be ordered"
            )
        for name in ready:
            ordered.append(name)
            pending.pop(name)
        for blockers in pending.values():
            blockers.difference_update(ready)
    return ordered


def get_derived_specs(assembly: Any) -> list[DerivedSpec]:
    return [
        DerivedSpec.model_validate(item)
        for item in assembly.parameter_records.get("derived_parts", [])
    ]


@gated("associativity.set_derived_specs")
def set_derived_specs(assembly: Any, specs: list[DerivedSpec]) -> None:
    assembly.parameter_records["derived_parts"] = [
        item.model_dump(mode="json") for item in specs
    ]


def save_derived_spec(assembly: Any, spec: DerivedSpec) -> None:
    existing = [
        item for item in get_derived_specs(assembly) if item.part_id != spec.part_id
    ]
    set_derived_specs(assembly, [*existing, spec])


def _reference_state(assembly: Any) -> dict[str, dict[str, str]]:
    return dict(assembly.parameter_records.get("derived_reference_state", {}))


@gated("physical_agent.hardware.associativity.rebuild_derived")
def rebuild_derived(assembly: Any, *, force: bool = False) -> dict[str, Any]:
    """Re-resolve every derived part and refresh the ones whose inputs moved.

    This is the associativity. A derived part is rebuilt when a reference it
    reads resolves to different geometry than it did last time — so moving the
    hip actuator rebuilds the thigh shell, and moving something the shell does
    not reference does not.
    """

    specs = {spec.part_id: spec for spec in get_derived_specs(assembly)}
    if not specs:
        return {"schema": "franklin.derived_rebuild.v1", "derived": 0,
                "rebuilt": [], "unchanged": [], "failed": []}

    previous = _reference_state(assembly)
    order = rebuild_order(list(specs.values()))
    outcome: dict[str, Any] = {
        "schema": "franklin.derived_rebuild.v1",
        "derived": len(specs),
        "order": order,
        "rebuilt": [],
        "unchanged": [],
        "failed": [],
    }
    state: dict[str, dict[str, str]] = {}

    for part_id in order:
        spec = specs[part_id]
        try:
            part, hashes = build_derived(assembly, spec)
        except AssociativityError as exc:
            outcome["failed"].append({"part_id": part_id, "error": str(exc)})
            continue
        state[part_id] = hashes
        was = previous.get(part_id)
        changed = force or was != hashes
        if not changed:
            outcome["unchanged"].append(part_id)
            continue
        replaced = 0
        for instance in assembly.instances:
            if instance.part.id == part_id:
                instance.part = part
                replaced += 1
        outcome["rebuilt"].append({
            "part_id": part_id,
            "instances": replaced,
            "changed_references": sorted(
                name for name, value in hashes.items()
                if not was or was.get(name) != value
            ),
        })

    assembly.parameter_records["derived_reference_state"] = state
    return outcome
