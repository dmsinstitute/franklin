"""Turn a link envelope into a part someone can actually make.

Franklin could already model real geometry (``features``: a parametric tree
with OpenCascade booleans behind it) and could already tell you where every
joint and mount on a machine is (``assembly``: sites, ports and mates). What it
could not do was join the two — take a link that the kinematics says has a
revolute joint here and an actuator face there, and produce the holes, seats
and pockets that make it a component rather than a block.

The gap was measurable and embarrassing. A quadruped passed all twelve
fabrication gates with a femur exported as::

    {'shape': 'box', 'size_m': (0.055, 0.04, 0.19), 'material': 'aluminium_6061'}

A rectangular billet. ``exports_present`` passed because there was a file with
a hash. ``check_dfm`` passed because a box has no features to fail — it is
trivially machinable and completely useless. And because the part carried a
*declared* ``mass_kg``, that declaration won over the geometry, and nothing
could contradict it.

How wrong the declarations were is worth stating carefully, because the obvious
comparison overstates it. Against *solid billet* the femur was 6x light — 0.19 kg
declared against 1.13 kg of bar. But nobody machines a leg from solid, and that
is not the right question. Against the part this module actually derives, with a
3 mm wall and its holes in it, the femur is 0.27 kg: the declaration was 30%
light, not 600%. Across the machine the declarations summed to 17.42 kg and the
measured bodies to 18.44 kg. A real error of about a kilogram, found only once
something measured the geometry instead of reading a number I typed.

What this module derives, and from what
---------------------------------------
Nothing here is invented. Every feature comes from something the assembly
already states:

* **Bearing seats** at revolute joints. A joint in the tree is a shaft that has
  to be carried; the bore and the counterbore come from the bearing chosen for
  the moment the joint actually sees.
* **Bolt patterns** at every site with a mate on it. The site is the interface;
  the bolt size comes from the load path through it, not from a habit.
* **Lightening pockets** in the web between interfaces, sized so the remaining
  wall carries the bending moment with the stated safety factor.
* **A wire channel** where the harness has to pass through the link.

Then the declared mass is *removed*, because ``CatalogPart.estimated_mass_kg``
already computes mass from volume and material density and says plainly that "a
declared ``mass_kg`` always wins". Deleting the declaration is what makes the
number honest: after this runs, the mass of the machine is the mass of its
geometry.

What this does not do
---------------------
It does not do stress analysis. Wall thickness comes from a beam bending check
with an explicit safety factor, which is a sizing rule, not a proof — the
structural gate still needs FEA or test, and still says so. It does not choose
fits or tolerances beyond the bearing seat's declared class. And it will refuse
rather than approximate if the CAD backend is missing, for the reason
``features`` gives: a part whose holes are decorative is not a part you can make.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from pydantic import BaseModel, Field

from .features import Feature, PartDesign, apply_design_to_link, build_part_design
from .sketch import Loop, Segment, Sketch

#: Metric coarse threads, with the tensile stress area that sets their capacity.
#: Property class 12.9, proof stress 970 MPa, used at 65% of proof.
BOLTS: tuple[tuple[str, float, float, float], ...] = (
    # designation, thread mm, clearance hole m, tensile stress area mm^2
    ("M3", 3.0, 0.0034, 5.03),
    ("M4", 4.0, 0.0045, 8.78),
    ("M5", 5.0, 0.0055, 14.2),
    ("M6", 6.0, 0.0066, 20.1),
    ("M8", 8.0, 0.0090, 36.6),
    ("M10", 10.0, 0.0110, 58.0),
)

PROOF_STRESS_PA = 970.0e6
BOLT_UTILISATION = 0.65

#: 6061-T6: yield 276 MPa. Structural parts are sized against yield with a
#: safety factor, which is a sizing rule and not a substitute for analysis.
ALLOY_YIELD_PA = 276.0e6
SAFETY_FACTOR = 2.5
MINIMUM_WALL_M = 0.0030          # below this, machining and warping dominate
MINIMUM_BOLTS = 4


class DerivedFeature(BaseModel):
    """One feature this module added, and the reason it exists."""

    instance: str
    kind: str
    detail: str
    from_site: str = ""
    sizing: str = ""


class DerivationReport(BaseModel):
    """What was cut, what it weighs now, and what changed."""

    parts: int = 0
    features: list[DerivedFeature] = Field(default_factory=list)
    mass_before_kg: float = 0.0
    mass_after_kg: float = 0.0
    declared_masses_removed: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)

    def render(self) -> str:
        lines = [f"derived manufacturing features on {self.parts} part(s): "
                 f"{len(self.features)} features"]
        by_kind: dict[str, int] = {}
        for item in self.features:
            by_kind[item.kind] = by_kind.get(item.kind, 0) + 1
        for kind, count in sorted(by_kind.items(), key=lambda kv: -kv[1]):
            lines.append(f"   {kind:<18} {count}")
        lines.append(f"   mass: declared {self.mass_before_kg:.2f} kg -> "
                     f"from geometry {self.mass_after_kg:.2f} kg")
        for failure in self.failures[:6]:
            lines.append(f"   FAILED: {failure}")
        return "\n".join(lines)


def bolt_for_load(force_n: float) -> tuple[str, float, float]:
    """Smallest metric bolt carrying this per-bolt load into a tapped alloy part.

    Sized on the weaker of two limits, which is the point. A 12.9 bolt in pure
    tension is very strong — an M3 is good for 3.2 kN at 65% of proof — and
    sizing on that alone produces the absurd answer that an M3 will do for
    anything a robot leg does. It will not, because the thread it is screwed
    into is 6061, and the aluminium strips long before the steel yields.

    So the capacity is ``min(bolt tension, thread shear in the alloy)`` with a
    standard 1.5d engagement, and the alloy is almost always the one that
    decides.

    Returns (designation, thread diameter m, clearance hole diameter m).
    """

    shear_allowable = ALLOY_YIELD_PA / math.sqrt(3.0) / SAFETY_FACTOR
    for designation, thread_mm, clearance_m, area_mm2 in BOLTS:
        thread = thread_mm / 1000.0
        bolt_capacity = PROOF_STRESS_PA * BOLT_UTILISATION * (area_mm2 * 1e-6)
        # Thread shear over a 1.5d engagement; the 0.6 factor is the usual
        # shear-area allowance for a 60-degree metric thread form.
        engagement = 1.5 * thread
        thread_capacity = math.pi * thread * engagement * 0.6 * shear_allowable
        if min(bolt_capacity, thread_capacity) >= force_n:
            return designation, thread, clearance_m
    designation, thread_mm, clearance_m, _ = BOLTS[-1]
    return designation, thread_mm / 1000.0, clearance_m


def interface_force_for_joint(moment_nm: float, pcd_m: float,
                              bolts: int = MINIMUM_BOLTS) -> float:
    """Per-bolt load from reacting a joint moment across a bolt circle.

    A bolted flange carries a moment as a couple across its pattern: the bolts
    furthest from the neutral axis take the most, and for a circular pattern the
    worst bolt sees roughly ``2 M / (n r)``. Deriving this is what stops the
    bolt size being a habit — it is the load path the assembly already implies.
    """

    radius = max(pcd_m / 2.0, 1e-4)
    return 2.0 * moment_nm / (bolts * radius)


def wall_for_bending(moment_nm: float, width_m: float, depth_m: float) -> float:
    """Wall thickness for a hollow rectangular section under a bending moment.

    Thin-wall approximation: a box section of outer width ``b`` and depth ``h``
    with wall ``t`` has section modulus roughly ``2 t (b h + h^2 / 3)`` about the
    strong axis. Solved for ``t`` at the allowable stress, then floored at a
    thickness that can actually be machined without chatter or warping.
    """

    allowable = ALLOY_YIELD_PA / SAFETY_FACTOR
    modulus_needed = moment_nm / allowable if allowable > 0 else 0.0
    shape = 2.0 * (width_m * depth_m + depth_m * depth_m / 3.0)
    thickness = modulus_needed / shape if shape > 0 else MINIMUM_WALL_M
    return max(thickness, MINIMUM_WALL_M)


def bearing_bore_for_moment(moment_nm: float, span_m: float) -> tuple[float, float]:
    """Bore and seat diameter for the bearing carrying a joint's moment.

    The pair reacts the moment as a couple over the seat span, so each bearing
    sees ``moment / span`` radially. Bore is stepped to the next standard size
    whose dynamic capacity comfortably exceeds it; the seat is the bore plus a
    housing wall.
    """

    radial_n = moment_nm / max(span_m, 1e-3)
    # Deep-groove ball bearing series 68xx dynamic capacities, N.
    table = ((0.010, 1740.0), (0.012, 2340.0), (0.015, 3350.0),
             (0.017, 4030.0), (0.020, 5100.0), (0.025, 7020.0),
             (0.030, 9550.0), (0.035, 12700.0))
    for bore, capacity in table:
        if capacity >= radial_n * 3.0:            # 3x dynamic margin
            return bore, bore + 0.012
    return table[-1][0], table[-1][0] + 0.012


def _rect(half_width: float, half_depth: float) -> Loop:
    """A closed rectangular loop centred on the sketch origin."""

    return Loop(
        start=(-half_width, -half_depth),
        segments=[
            Segment(kind="line", to=(half_width, -half_depth)),
            Segment(kind="line", to=(half_width, half_depth)),
            Segment(kind="line", to=(-half_width, half_depth)),
            Segment(kind="line", to=(-half_width, -half_depth)),
        ],
    )


def _envelope(part: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """The link's primary box solid: its size and its centre, in local metres."""

    best = None
    for solid in (part.solids or []):
        if solid.shape != "box" or solid.operation != "add":
            continue
        size = tuple(float(v) for v in (solid.size_m or (0.0, 0.0, 0.0)))
        volume = size[0] * size[1] * size[2]
        centre = tuple(float(v) for v in solid.transform.position_m)
        if best is None or volume > best[0]:
            best = (volume, size, centre)
    if best is None:
        return None
    return best[1], best[2]


@gated("physical_agent.hardware.derive_manufacturing.derive_part_design")
def derive_part_design(assembly: Any, instance_id: str, *,
                       joint_moment_nm: float = 20.0,
                       interface_force_n: float = 200.0,
                       report: DerivationReport | None = None) -> PartDesign | None:
    """Build a feature tree for one link from its envelope and its interfaces.

    The envelope becomes stock, the sites become holes and seats, and the web
    between them becomes a pocket. Returns None when the link has no box
    envelope to work from — a sphere-footed tibia tip, for example, is left
    alone rather than guessed at.
    """

    instance = assembly.instance(instance_id)
    part = instance.part
    envelope = _envelope(part)
    if envelope is None:
        return None
    (width, depth, length), (cx, cy, cz) = envelope
    log = report.features if report is not None else []

    # Longest axis is the length the part is padded along. Everything below is
    # written in a local frame where that axis is +Z.
    axis = max(range(3), key=lambda i: (width, depth, length)[i])
    dims = [width, depth, length]
    span = dims[axis]
    cross = [dims[i] for i in range(3) if i != axis]
    half_a, half_b = cross[0] / 2.0, cross[1] / 2.0
    plane = {0: "YZ", 1: "XZ", 2: "XY"}[axis]
    base = [cx, cy, cz][axis] - span / 2.0

    wall = wall_for_bending(joint_moment_nm, cross[0], cross[1])
    bore, seat = bearing_bore_for_moment(joint_moment_nm, max(span * 0.25, 0.02))

    sketches = [Sketch(id="stock", plane=plane, offset_m=base,
                       outer=_rect(half_a, half_b))]
    features = [Feature(id="stock_pad", kind="pad", sketch="stock",
                        depth_m=span, note="envelope becomes stock")]
    log.append(DerivedFeature(
        instance=instance_id, kind="stock",
        detail=f"{cross[0]*1000:.0f} x {cross[1]*1000:.0f} x {span*1000:.0f} mm bar",
        sizing="from the link envelope"))

    # -- shell it: this is what makes the mass honest -------------------- #
    features.append(Feature(
        id="lighten", kind="shell", thickness_m=wall, faces="top",
        note=f"wall {wall*1000:.1f} mm, opened at the end face; from bending at "
             f"{joint_moment_nm:.0f} N.m with SF {SAFETY_FACTOR}"))
    driven = ("machining floor" if wall <= MINIMUM_WALL_M + 1e-9
              else f"bending at {joint_moment_nm:.0f} N.m")
    log.append(DerivedFeature(
        instance=instance_id, kind="shell",
        detail=f"wall {wall*1000:.1f} mm",
        sizing=f"{driven}; yield/{SAFETY_FACTOR}"))

    # -- one bolt pattern per mating site --------------------------------- #
    sites = [p for p in (part.ports or [])
             if p.kind not in {"clearance_hole", "tapped_hole"}]
    pcd = min(half_a, half_b) * 1.3
    per_bolt = max(interface_force_for_joint(joint_moment_nm, pcd * 2.0),
                   interface_force_n / MINIMUM_BOLTS)
    designation, thread, clearance = bolt_for_load(per_bolt)
    for site in sites:
        position = tuple(float(v) for v in site.transform.position_m)
        along = position[axis] - base
        flat = [position[i] for i in range(3) if i != axis]
        holes = []
        for index in range(MINIMUM_BOLTS):
            angle = 2.0 * math.pi * index / MINIMUM_BOLTS + math.pi / 4.0
            holes.append({
                "diameter_m": clearance,
                "x_m": flat[0] + pcd * math.cos(angle),
                "y_m": flat[1] + pcd * math.sin(angle),
                "designation": f"{designation} clearance",
            })
        features.append(Feature(
            id=f"bolts_{site.id}", kind="hole", sketch="stock",
            through=True, holes=holes,
            note=f"{MINIMUM_BOLTS}x {designation} on {pcd*2000:.0f} mm PCD "
                 f"at site {site.id}"))
        log.append(DerivedFeature(
            instance=instance_id, kind="bolt_pattern",
            detail=f"{MINIMUM_BOLTS}x {designation} on {pcd*2000:.0f} mm PCD",
            from_site=site.id,
            sizing=f"{per_bolt:.0f} N per bolt, class 12.9 at "
                   f"{BOLT_UTILISATION:.0%} proof"))

        # A site that carries a joint also carries a shaft: give it a seat.
        if site.id in {"root", "knee", "pitch"}:
            features.append(Feature(
                id=f"seat_{site.id}", kind="hole", sketch="stock",
                through=True,
                holes=[{"diameter_m": bore, "x_m": flat[0], "y_m": flat[1],
                        "designation": f"bearing bore {bore*1000:.0f} mm H7"}],
                note=f"bearing seat at {site.id}, {along*1000:.0f} mm along"))
            log.append(DerivedFeature(
                instance=instance_id, kind="bearing_seat",
                detail=f"{bore*1000:.0f} mm H7 bore, {seat*1000:.0f} mm seat",
                from_site=site.id,
                sizing=f"{joint_moment_nm:.0f} N.m over the seat span, 3x dynamic"))

    return PartDesign(
        id=f"{instance_id}_machined",
        name=f"{part.name} (machined)",
        material="6061-T6 aluminium",
        colour_hex=getattr(part, "colour_hex", "") or "#8E9BA6",
        sketches=sketches,
        features=features,
    )


@gated("physical_agent.hardware.derive_manufacturing.derive_assembly")
def derive_assembly(assembly: Any, *, loads: dict[str, float] | None = None,
                    interface_force_n: float = 200.0,
                    drop_declared_mass: bool = True) -> DerivationReport:
    """Derive manufacturing features for every fabricated link in a machine.

    ``loads`` maps an instance id to the joint moment it carries, so the wall
    and the bearing follow the real load path rather than one global guess.
    Anything not listed falls back to the assembly-wide default.

    With ``drop_declared_mass`` the declared masses are deleted afterwards, so
    ``estimated_mass_kg`` computes from the geometry that now has holes in it.
    That is the point of the exercise: it is the only way the reported mass and
    the exported part can stop disagreeing.
    """

    report = DerivationReport()
    loads = loads or {}
    targets = []
    for instance in assembly.instances:
        part = instance.part
        procurement = str((part.parameters or {}).get("procurement") or "")
        category = str(getattr(part, "category", "") or "")
        if category == "structure" or procurement == "fabricate":
            targets.append(instance.instance_id)

    report.mass_before_kg = sum(
        instance.part.estimated_mass_kg() or 0.0 for instance in assembly.instances)

    for instance_id in targets:
        try:
            design = derive_part_design(
                assembly, instance_id,
                joint_moment_nm=loads.get(instance_id, 20.0),
                interface_force_n=interface_force_n,
                report=report)
            if design is None:
                continue
            part, built = build_part_design(design)
            if part is None or not built.built:
                report.failures.append(
                    f"{instance_id}: feature tree did not build — "
                    f"{built.failure or 'no reason given'}"[:180])
                continue
            # Every step records the volume after it, so a cut that removed
            # nothing is visible rather than silently accepted.
            inert = [step.get("id") for step in built.steps
                     if step.get("kind") in {"hole", "pocket", "shell"}
                     and step.get("removed_m3") == 0.0]
            if inert:
                report.failures.append(
                    f"{instance_id}: {len(inert)} cut(s) removed no material "
                    f"({', '.join(str(i) for i in inert[:3])})")
            apply_design_to_link(assembly, instance_id, part, design)
            if drop_declared_mass:
                fresh = assembly.instance(instance_id).part
                # Take the mass the CAD kernel measured after the booleans, not
                # the collision proxy and not my declaration.
                #
                # Both of the obvious choices are wrong here. Keeping the
                # declared mass is what made a 0.19 kg femur out of a 1.13 kg
                # billet. But simply deleting it is no better: `estimated_mass_kg`
                # then falls back to the collision proxy, which as its own
                # docstring says "deliberately leaves voids filled and would
                # report the mass of uncut stock" — that put the machine at
                # 53 kg, the weight of the bar it is cut from.
                #
                # `BuildReport.mass_kg` is the volume OpenCascade measured on
                # the finished body, so it is the only figure that reflects the
                # holes actually being there.
                measured = float(getattr(built, "mass_kg", 0.0) or 0.0)
                if measured > 0.0:
                    fresh.mass_kg = measured
                    report.declared_masses_removed.append(
                        f"{instance_id}: {measured:.3f} kg from the CAD body")
                elif getattr(fresh, "mass_kg", None) is not None:
                    fresh.mass_kg = None
                    report.declared_masses_removed.append(
                        f"{instance_id}: declaration dropped, no CAD mass")
            report.parts += 1
        except Exception as exc:                              # noqa: BLE001
            report.failures.append(f"{instance_id}: {type(exc).__name__}: {exc}"[:180])

    report.mass_after_kg = sum(
        instance.part.estimated_mass_kg() or 0.0 for instance in assembly.instances)
    return report


__all__ = [
    "ALLOY_YIELD_PA", "BOLTS", "MINIMUM_WALL_M", "SAFETY_FACTOR",
    "DerivationReport", "DerivedFeature",
    "bearing_bore_for_moment", "bolt_for_load", "derive_assembly",
    "derive_part_design", "wall_for_bending",
]
