"""Fasteners derived from hole features: what to buy, how long, how tight.

``build_guide`` used to emit ``fasteners: []`` for every design Franklin could
produce, and it was telling the truth. Holes were decorative, so nothing went
through them; no fastener instance existed, so the BOM had none; and
``set_fastener_torque`` needed an instance id that nothing had ever created.
The result was a build guide that told you which parts to stack and nothing
about what held them together — which is most of what a real procedure is.

Now that link geometry can carry real cuts, a hole is a fact about the design
rather than a picture. This module reads those facts and closes the loop:

**Patterns.** :func:`derive_bolt_patterns` collects hole features from every
part, groups the ones that share an axis into a pattern, and works out which
instances each pattern passes through. That group is the joint — the thing that
gets one fastener callout, one torque, and one line in the BOM.

**Selection.** :func:`select_fastener` turns a pattern into a real part number:
a thread from the hole diameter, a length from the measured grip plus thread
engagement, a nut and washers when the far side is a clearance hole rather than
a tapped one. Lengths come from the standard preferred series, so what is
specified is what a supplier stocks.

**Torque.** :func:`recommended_torque_nm` computes a tightening torque from the
thread's tensile stress area, the property class's proof strength, and a
friction factor — ``T = K·d·F``. The result is stamped ``computed`` with every
input recorded. It is *not* stamped measured, and it is not a substitute for a
joint the author has actually characterised: K varies by a factor of two with
surface finish, and this says so rather than implying a precision it has not
got.

Nothing here invents evidence. A hole with no thread designation and a diameter
matching no clearance series produces an unspecified pattern with a fault, not
a guess.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

HoleFit = Literal["close", "normal", "loose"]


class ThreadSpec(BaseModel):
    """One metric coarse thread, from ISO 261 / ISO 273 / ISO 898-1."""

    model_config = ConfigDict(extra="forbid")

    designation: str
    nominal_diameter_m: float
    pitch_m: float
    #: Tensile stress area, m². This is what carries preload — not the shank.
    stress_area_m2: float
    #: Clearance-hole diameters by fit class, ISO 273.
    clearance_m: dict[str, float]
    #: Tapping drill for a nominal 70-75% thread.
    tap_drill_m: float
    #: Socket-head cap screw head diameter and height, ISO 4762.
    head_diameter_m: float
    head_height_m: float
    #: Hex key across flats.
    drive_size_m: float
    #: Across-flats of the matching hex nut, ISO 4032.
    nut_across_flats_m: float
    nut_height_m: float


def _thread(
    designation: str,
    d_mm: float,
    pitch_mm: float,
    area_mm2: float,
    clearance_mm: tuple[float, float, float],
    tap_mm: float,
    head_d_mm: float,
    head_h_mm: float,
    drive_mm: float,
    nut_af_mm: float,
    nut_h_mm: float,
) -> ThreadSpec:
    return ThreadSpec(
        designation=designation,
        nominal_diameter_m=d_mm / 1000.0,
        pitch_m=pitch_mm / 1000.0,
        stress_area_m2=area_mm2 * 1e-6,
        clearance_m={
            "close": clearance_mm[0] / 1000.0,
            "normal": clearance_mm[1] / 1000.0,
            "loose": clearance_mm[2] / 1000.0,
        },
        tap_drill_m=tap_mm / 1000.0,
        head_diameter_m=head_d_mm / 1000.0,
        head_height_m=head_h_mm / 1000.0,
        drive_size_m=drive_mm / 1000.0,
        nut_across_flats_m=nut_af_mm / 1000.0,
        nut_height_m=nut_h_mm / 1000.0,
    )


#: Metric coarse threads Franklin can specify. Adding a size means adding its
#: real row, not interpolating one.
THREADS: dict[str, ThreadSpec] = {
    item.designation: item
    for item in (
        _thread("M2", 2.0, 0.40, 2.07, (2.2, 2.4, 2.6), 1.60, 3.8, 2.0, 1.5, 4.0, 1.6),
        _thread("M2.5", 2.5, 0.45, 3.39, (2.7, 2.9, 3.1), 2.05, 4.5, 2.5, 2.0, 5.0, 2.0),
        _thread("M3", 3.0, 0.50, 5.03, (3.2, 3.4, 3.6), 2.50, 5.5, 3.0, 2.5, 5.5, 2.4),
        _thread("M4", 4.0, 0.70, 8.78, (4.3, 4.5, 4.8), 3.30, 7.0, 4.0, 3.0, 7.0, 3.2),
        _thread("M5", 5.0, 0.80, 14.2, (5.3, 5.5, 5.8), 4.20, 8.5, 5.0, 4.0, 8.0, 4.7),
        _thread("M6", 6.0, 1.00, 20.1, (6.4, 6.6, 7.0), 5.00, 10.0, 6.0, 5.0, 10.0, 5.2),
        _thread("M8", 8.0, 1.25, 36.6, (8.4, 9.0, 10.0), 6.80, 13.0, 8.0, 6.0, 13.0, 6.8),
        _thread("M10", 10.0, 1.50, 58.0, (10.5, 11.0, 12.0), 8.50, 16.0, 10.0, 8.0, 16.0, 8.4),
        _thread("M12", 12.0, 1.75, 84.3, (13.0, 13.5, 14.5), 10.20, 18.0, 12.0, 10.0, 18.0, 10.8),
    )
}


class PropertyClass(BaseModel):
    """A fastener grade, from ISO 898-1 (steel) or ISO 3506 (stainless)."""

    model_config = ConfigDict(extra="forbid")

    designation: str
    material: str
    proof_strength_pa: float
    yield_strength_pa: float
    tensile_strength_pa: float
    note: str = ""


PROPERTY_CLASSES: dict[str, PropertyClass] = {
    item.designation: item
    for item in (
        PropertyClass(
            designation="8.8", material="carbon steel",
            proof_strength_pa=600e6, yield_strength_pa=640e6,
            tensile_strength_pa=800e6,
            note="the default for a structural machine screw",
        ),
        PropertyClass(
            designation="10.9", material="4140 steel",
            proof_strength_pa=830e6, yield_strength_pa=940e6,
            tensile_strength_pa=1040e6,
            note="alloy steel; needs a matching-grade nut",
        ),
        PropertyClass(
            designation="12.9", material="4140 steel",
            proof_strength_pa=970e6, yield_strength_pa=1100e6,
            tensile_strength_pa=1220e6,
            note="the usual socket-head cap screw grade",
        ),
        PropertyClass(
            designation="A2-70", material="stainless A2",
            proof_strength_pa=450e6, yield_strength_pa=450e6,
            tensile_strength_pa=700e6,
            note="stainless; galls without lubricant, and is weaker than 8.8",
        ),
    )
}

#: Preferred lengths, ISO 888. Specifying anything else means having it made.
STANDARD_LENGTHS_M: tuple[float, ...] = tuple(
    value / 1000.0
    for value in (
        4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40, 45,
        50, 55, 60, 65, 70, 80, 90, 100, 110, 120,
    )
)

#: Nut-factor K in ``T = K·d·F``. Dry steel-on-steel scatters roughly ±25%
#: about 0.20, which is why a computed torque is a starting point and not a
#: specification for a joint that matters.
NUT_FACTORS: dict[str, float] = {
    "dry": 0.20,
    "zinc_plated": 0.20,
    "lubricated": 0.16,
    "anti_seize": 0.13,
    "stainless_dry": 0.24,
}

#: Fraction of proof load a reusable joint is tightened to. 0.75 is the common
#: engineering-handbook figure for a connection meant to come apart again.
PRELOAD_FRACTION_REUSABLE = 0.75

#: Threads must engage at least this many diameters to develop full strength in
#: a tapped hole. 1.0 suits steel; aluminium and plastic need more, which
#: :func:`select_fastener` accounts for by material.
ENGAGEMENT_DIAMETERS: dict[str, float] = {
    "steel": 1.0,
    "stainless": 1.0,
    "aluminium": 1.5,
    "titanium": 1.0,
    "magnesium": 2.0,
    "copper_alloy": 1.5,
    "polymer": 2.5,
    "composite": 2.0,
    "wood": 2.5,
    "other": 2.0,
}


def thread_for_clearance(diameter_m: float) -> tuple[ThreadSpec, HoleFit] | None:
    """Which thread a clearance hole of this diameter is meant to pass.

    Matched against the real ISO 273 series rather than by rounding, so a 4.5 mm
    hole is an M4 normal fit and a 4.3 mm hole is an M4 close fit — a
    distinction that decides whether the joint can be shimmed into alignment.
    """

    best: tuple[float, ThreadSpec, HoleFit] | None = None
    for thread in THREADS.values():
        for fit, value in thread.clearance_m.items():
            error = abs(value - diameter_m)
            # A tenth of a millimetre is tighter than any drill tolerance and
            # looser than the gap between adjacent series entries.
            if error > 1e-4:
                continue
            if best is None or error < best[0]:
                best = (error, thread, fit)  # type: ignore[assignment]
    if best is None:
        return None
    return best[1], best[2]  # type: ignore[return-value]


def thread_for_tapped(diameter_m: float) -> ThreadSpec | None:
    """Which thread a tapping drill of this diameter is for."""

    for thread in THREADS.values():
        if abs(thread.tap_drill_m - diameter_m) <= 1e-4:
            return thread
    return None


class HoleFeature(BaseModel):
    """One hole in one instance, located in the world."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    port_id: str
    kind: Literal["clearance_hole", "tapped_hole"]
    diameter_m: float
    designation: str = ""
    position_m: tuple[float, float, float]
    axis: tuple[float, float, float]
    #: Material of the part the hole is in, for thread-engagement rules.
    material: str = ""
    #: How deep the hole runs through this part along its own axis.
    depth_m: float = 0.0


class BoltPattern(BaseModel):
    """A set of co-axial holes through a stack of parts: one fastener joint."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Instances the fastener passes through, ordered head end first.
    instances: list[str]
    holes: list[HoleFeature]
    thread: str = ""
    fit: str = ""
    #: Total thickness the fastener must span before it starts engaging.
    grip_m: float = 0.0
    #: True when the last hole is tapped, so no nut is needed.
    tapped_far_side: bool = False
    #: Thickness of the tapped part, which caps how far a screw can engage.
    far_side_thickness_m: float = 0.0
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    problems: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class FastenerSelection(BaseModel):
    """A real, orderable fastener for one pattern, with its torque."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    thread: str = ""
    property_class: str = ""
    head_style: str = "socket_head_cap_screw"
    length_m: float = 0.0
    grip_m: float = 0.0
    engagement_m: float = 0.0
    washers: int = 0
    nuts: int = 0
    #: Set when the far side is tapped: what it is tapped into, and how many
    #: diameters of engagement that material needs.
    tapped_material: str = ""
    required_engagement_diameters: float = 0.0
    designation: str = ""
    torque_nm: float | None = None
    torque_status: str = "missing"
    torque_inputs: dict[str, Any] = Field(default_factory=dict)
    quantity: int = 1
    problems: list[str] = Field(default_factory=list)

    @property
    def specified(self) -> bool:
        return bool(self.thread) and self.length_m > 0 and not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["specified"] = self.specified
        return payload


def recommended_torque_nm(
    thread: str,
    property_class: str = "12.9",
    *,
    condition: str = "dry",
    preload_fraction: float = PRELOAD_FRACTION_REUSABLE,
) -> dict[str, Any]:
    """Tightening torque from ``T = K·d·F``, with every input reported.

    ``F`` is ``preload_fraction`` of the proof load, and the proof load is the
    thread's tensile stress area times the class's proof strength. Nothing here
    is a lookup of somebody's table; it is the calculation, so changing the
    grade or the lubrication changes the answer for a stated reason.

    The status is ``computed``. A joint carrying a load that matters wants a
    torque the author has verified on the real stack-up — gasket creep, thread
    locker, and surface finish all move ``K`` more than this formula's precision
    suggests, and the returned ``uncertainty_fraction`` says so out loud.
    """

    spec = THREADS.get(thread)
    grade = PROPERTY_CLASSES.get(property_class)
    if spec is None:
        return {
            "torque_nm": None,
            "status": "missing",
            "detail": f"no thread data for {thread!r}; known: {sorted(THREADS)}",
        }
    if grade is None:
        return {
            "torque_nm": None,
            "status": "missing",
            "detail": (
                f"no property class {property_class!r}; known: "
                f"{sorted(PROPERTY_CLASSES)}"
            ),
        }
    factor = NUT_FACTORS.get(condition)
    if factor is None:
        return {
            "torque_nm": None,
            "status": "missing",
            "detail": (
                f"no nut factor for condition {condition!r}; known: "
                f"{sorted(NUT_FACTORS)}"
            ),
        }
    proof_load_n = spec.stress_area_m2 * grade.proof_strength_pa
    preload_n = preload_fraction * proof_load_n
    torque = factor * spec.nominal_diameter_m * preload_n
    return {
        "torque_nm": round(torque, 4),
        "status": "computed",
        "thread": thread,
        "property_class": property_class,
        "condition": condition,
        "nut_factor_k": factor,
        "stress_area_m2": spec.stress_area_m2,
        "proof_strength_pa": grade.proof_strength_pa,
        "proof_load_n": round(proof_load_n, 1),
        "preload_fraction": preload_fraction,
        "preload_n": round(preload_n, 1),
        "formula": "T = K * d * F, F = preload_fraction * A_s * proof_strength",
        "uncertainty_fraction": 0.25,
        "scope": (
            "computed from thread geometry and grade, not measured on this "
            "joint. K scatters about 25% with surface finish, plating, and "
            "thread locker; verify on the real stack-up before relying on the "
            "preload."
        ),
    }


def _bolt_pattern_offsets(
    count: int, spacing_m: float
) -> list[tuple[float, float]]:
    """Local XY offsets for a bolt_pattern port.

    ``count == 4`` uses a square of side ``spacing_m`` (NEMA-style).
    ``count == 2`` uses a span along X. Otherwise ``spacing_m`` is treated as
    pitch-circle diameter (circular flange patterns).
    """

    if count <= 0 or spacing_m <= 0:
        return []
    if count == 4:
        half = spacing_m / 2.0
        return [(-half, -half), (half, -half), (half, half), (-half, half)]
    if count == 2:
        half = spacing_m / 2.0
        return [(-half, 0.0), (half, 0.0)]
    radius = spacing_m / 2.0
    return [
        (
            radius * math.cos(2.0 * math.pi * index / count),
            radius * math.sin(2.0 * math.pi * index / count),
        )
        for index in range(count)
    ]


def _hole_features(assembly: Assembly) -> list[HoleFeature]:
    """Every hole in the design, located in world coordinates.

    Explicit ``clearance_hole`` / ``tapped_hole`` ports are preferred. When a
    ``bolt_pattern`` carries ``hole_diameter_m``, ``spacing_m``, and ``count``,
    those holes are synthesised so gearsets/carriers with only pattern ports
    still produce an ISO fastener schedule (not vendor SKUs).
    """

    placements = assembly.solve()
    features: list[HoleFeature] = []
    for instance in assembly.instances:
        world = placements[instance.instance_id].matrix
        for port in instance.part.ports:
            if port.kind in ("clearance_hole", "tapped_hole"):
                diameter = port.parameters.get("diameter_m")
                if diameter is None:
                    continue
                matrix = world @ port.transform.matrix
                features.append(
                    HoleFeature(
                        instance_id=instance.instance_id,
                        port_id=port.id,
                        kind=port.kind,  # type: ignore[arg-type]
                        diameter_m=float(diameter),
                        designation=port.designation or "",
                        position_m=tuple(float(v) for v in matrix[:3, 3]),
                        axis=tuple(float(v) for v in matrix[:3, 2]),
                        material=instance.part.material,
                        depth_m=float(port.parameters.get("depth_m") or 0.0),
                    )
                )
                continue
            if port.kind != "bolt_pattern":
                continue
            diameter = port.parameters.get("hole_diameter_m")
            spacing = port.parameters.get("spacing_m")
            count = int(port.parameters.get("count") or 0)
            if diameter is None or spacing is None or count < 2:
                continue
            base = world @ port.transform.matrix
            axis = tuple(float(v) for v in base[:3, 2])
            for index, (ox, oy) in enumerate(
                _bolt_pattern_offsets(count, float(spacing))
            ):
                local = np.array([ox, oy, 0.0, 1.0], dtype=float)
                world_pos = base @ local
                features.append(
                    HoleFeature(
                        instance_id=instance.instance_id,
                        port_id=f"{port.id}_hole_{index}",
                        kind="clearance_hole",
                        diameter_m=float(diameter),
                        designation=port.designation or "",
                        position_m=(
                            float(world_pos[0]),
                            float(world_pos[1]),
                            float(world_pos[2]),
                        ),
                        axis=axis,
                        material=instance.part.material,
                        depth_m=float(port.parameters.get("depth_m") or 0.0),
                    )
                )
    return features


def _coaxial(a: HoleFeature, b: HoleFeature, *, tolerance_m: float = 5e-4) -> bool:
    """Whether two holes share an axis closely enough to take one fastener."""

    axis_a = np.asarray(a.axis)
    axis_b = np.asarray(b.axis)
    norm_a = np.linalg.norm(axis_a)
    norm_b = np.linalg.norm(axis_b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return False
    axis_a, axis_b = axis_a / norm_a, axis_b / norm_b
    if abs(abs(float(np.dot(axis_a, axis_b))) - 1.0) > 1e-3:
        return False
    # Perpendicular distance between the two hole centres.
    delta = np.asarray(b.position_m) - np.asarray(a.position_m)
    radial = delta - float(np.dot(delta, axis_a)) * axis_a
    return float(np.linalg.norm(radial)) <= tolerance_m


@gated("physical_agent.hardware.fasteners.derive_bolt_patterns")
def derive_bolt_patterns(assembly: Assembly) -> list[BoltPattern]:
    """Group the design's holes into fastener joints.

    Co-axial holes in different instances are one pattern: that is a bolt going
    through a stack. A hole with no partner is still a pattern of one, because
    a tapped hole on its own is a perfectly good joint — something bolts to it.
    """

    features = _hole_features(assembly)
    remaining = list(features)
    patterns: list[BoltPattern] = []

    while remaining:
        seed = remaining.pop(0)
        group = [seed]
        rest: list[HoleFeature] = []
        for candidate in remaining:
            if candidate.instance_id != seed.instance_id and _coaxial(seed, candidate):
                group.append(candidate)
            else:
                rest.append(candidate)
        remaining = rest

        axis = np.asarray(seed.axis, dtype=float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        origin = np.asarray(seed.position_m, dtype=float)
        # Order along the axis so "head end first" is a real statement about
        # which part the screw goes into before which.
        group.sort(key=lambda item: float(np.dot(np.asarray(item.position_m) - origin, axis)))
        # A screw enters from the clearance side and ends in the tapped one.
        # The seed hole's own +Z is an arbitrary modelling choice, so when it
        # points the wrong way down the stack, turn the whole pattern round
        # rather than reporting a screw driven in from its blind end.
        if group[0].kind == "tapped_hole" and group[-1].kind == "clearance_hole":
            group.reverse()
            axis = -axis

        problems: list[str] = []
        thread_name = ""
        fit = ""
        entry = group[0]
        if entry.designation and entry.designation in THREADS:
            thread_name = entry.designation
            fit = "normal"
        else:
            matched = thread_for_clearance(entry.diameter_m)
            if matched is not None:
                thread_name, fit = matched[0].designation, matched[1]
            else:
                tapped = thread_for_tapped(entry.diameter_m)
                if tapped is not None:
                    thread_name, fit = tapped.designation, "tapped"
                else:
                    problems.append(
                        f"hole {entry.instance_id}.{entry.port_id} is "
                        f"{entry.diameter_m * 1000:.2f} mm, which matches no "
                        "clearance or tapping-drill size in the metric coarse "
                        "series; give the hole a thread designation or resize it"
                    )

        tapped_far = group[-1].kind == "tapped_hole" and len(group) > 1
        extents = _axis_extents(assembly, group, axis)
        # Grip is the material the fastener clamps *before* it starts engaging.
        # A tapped far side is engaged, not clamped, so it is excluded.
        clamped = [item.instance_id for item in group[:-1]] if tapped_far else [
            item.instance_id for item in group
        ]
        grip = _span(extents, clamped)
        far_thickness = (
            _span(extents, [group[-1].instance_id]) if tapped_far else 0.0
        )

        patterns.append(
            BoltPattern(
                id=f"bolt_{len(patterns) + 1:03d}",
                instances=[item.instance_id for item in group],
                holes=group,
                thread=thread_name,
                fit=fit,
                grip_m=grip,
                tapped_far_side=tapped_far,
                far_side_thickness_m=far_thickness,
                axis=tuple(float(v) for v in axis),
                position_m=group[0].position_m,
                problems=problems,
            )
        )
    return patterns


def _perpendicular_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane normal to ``axis``."""

    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(axis @ seed)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    first = np.cross(axis, seed)
    first = first / np.linalg.norm(first)
    second = np.cross(axis, first)
    return first, second / np.linalg.norm(second)


#: Probes taken around the bolt when measuring grip. Eight resolves a pad that
#: the bolt sits at the edge of without being slow.
_GRIP_PROBES = 8

#: Samples taken along a hole axis when measuring the material it passes
#: through. 400 over a part's own extent resolves a 1 mm feature on a 400 mm
#: frame, which is finer than any screw length is specified to.
_GRIP_SAMPLES = 400


def _axis_extents(
    assembly: Assembly, group: list[HoleFeature], axis: np.ndarray
) -> dict[str, tuple[float, float]]:
    """How much material each instance puts on the fastener's axis.

    Measured by sampling the part's own solids *along the hole*, not from the
    part's bounding box and never from the hole's own ``depth_m``. All three
    give different answers and only one of them is the grip:

    * ``depth_m`` is the cutter's length, routinely modelled far longer than
      the material — it specified a 25 mm screw for an 8 mm stack;
    * the bounding box is the whole part, so a bolt through a 12 mm arm of a
      frame that carries a 22 mm GNSS mast measured 22 mm of grip and again
      specified a screw too long;
    * what a screw actually clamps is the material on its own axis, at its own
      position, which is what this measures.
    """

    from .massprops import _union_mask

    placements = assembly.solve()
    extents: dict[str, tuple[float, float]] = {}
    for instance_id in {item.instance_id for item in group}:
        instance = assembly.instance(instance_id)
        placement = placements[instance_id]
        hole = next(item for item in group if item.instance_id == instance_id)
        origin = np.asarray(hole.position_m, dtype=float)

        mesh = instance.part.collision_mesh().transformed(placement)
        low, high = mesh.bounds()
        corners = np.array(
            [
                [high[i] if bits >> i & 1 else low[i] for i in range(3)]
                for bits in range(8)
            ]
        )
        projected = corners @ axis
        outer = (float(projected.min()), float(projected.max()))

        # Walk the hole's own axis across the part's extent and keep the span
        # that is actually material. Solids are in the part's local frame, so
        # the probe is taken back there rather than transforming the geometry.
        solids = [item for item in instance.part.solids]
        if not solids:
            extents[instance_id] = outer
            continue

        # Probe the bearing material *around* the bolt, not the centreline —
        # the centreline is inside the hole's own cutter, so sampling it found
        # no material at all and silently fell back to the bounding box.
        first, second = _perpendicular_basis(axis)
        offset = hole.diameter_m if hole.diameter_m > 0 else 0.002
        inverse = np.linalg.inv(placement.matrix)
        distances = np.linspace(outer[0], outer[1], _GRIP_SAMPLES)
        along = origin[None, :] + (distances[:, None] - float(origin @ axis)) * axis

        spans: list[tuple[float, float]] = []
        for step in range(_GRIP_PROBES):
            angle = 2.0 * math.pi * step / _GRIP_PROBES
            probe = along + offset * (
                math.cos(angle) * first + math.sin(angle) * second
            )
            local = (
                np.hstack([probe, np.ones((len(probe), 1))]) @ inverse.T
            )[:, :3]
            solid = _union_mask(solids, local)
            if not solid.any():
                continue
            seen = distances[solid]
            spans.append((float(seen.min()), float(seen.max())))
        if not spans:
            extents[instance_id] = outer
            continue
        # The widest run any probe sees: a fastener must cross everything its
        # head and nut bear on, and a probe that runs off an edge sees less.
        extents[instance_id] = (
            min(span[0] for span in spans),
            max(span[1] for span in spans),
        )
    return extents


def _span(extents: dict[str, tuple[float, float]], members: list[str]) -> float:
    """The union of several instances' extents, not their sum.

    Two plates that overlap along the axis are one grip; adding their
    thicknesses would specify a screw twice too long.
    """

    present = [extents[name] for name in members if name in extents]
    if not present:
        return 0.0
    return max(
        0.0, max(item[1] for item in present) - min(item[0] for item in present)
    )


def _engagement_diameters(material: str) -> float:
    from .catalogue import resolve_material

    entry = resolve_material(material)
    family = entry.family if entry is not None else "other"
    return ENGAGEMENT_DIAMETERS.get(family, ENGAGEMENT_DIAMETERS["other"])


@gated("fasteners.select_fastener")
def select_fastener(
    pattern: BoltPattern,
    *,
    property_class: str = "12.9",
    condition: str = "dry",
    head_style: str = "socket_head_cap_screw",
) -> FastenerSelection:
    """Turn a pattern into an orderable screw, with nuts, washers and torque.

    The length is grip plus engagement, rounded *up* to the preferred series: a
    screw one size short bottoms out in the thread and never reaches preload,
    which is the failure this rounding direction exists to avoid.
    """

    selection = FastenerSelection(
        pattern_id=pattern.id,
        property_class=property_class,
        head_style=head_style,
        grip_m=pattern.grip_m,
        problems=list(pattern.problems),
    )
    spec = THREADS.get(pattern.thread)
    if spec is None:
        selection.problems.append(
            "no thread identified for this pattern, so no fastener can be "
            "specified for it"
        )
        return selection
    selection.thread = pattern.thread

    if pattern.tapped_far_side:
        far = pattern.holes[-1]
        diameters = _engagement_diameters(far.material)
        engagement = diameters * spec.nominal_diameter_m
        selection.nuts = 0
        selection.washers = 1
        selection.tapped_material = far.material
        selection.required_engagement_diameters = diameters
        available = pattern.far_side_thickness_m
        if available > 0.0 and available < engagement - 1e-9:
            # A blind tapped hole cannot give more thread than the part is
            # thick. Reporting the shortfall is more useful than specifying a
            # screw that would bottom out.
            selection.problems.append(
                f"the tapped part is {available * 1000:.1f} mm thick and "
                f"{far.material} needs {diameters:.1f}xD = "
                f"{engagement * 1000:.1f} mm of {pattern.thread} thread to "
                "develop full strength; thicken it, add a boss, or fit a "
                "helical insert"
            )
            engagement = available
    else:
        engagement = spec.nut_height_m
        selection.nuts = 1
        selection.washers = 2
    selection.engagement_m = engagement

    required = pattern.grip_m + engagement
    length = next(
        (value for value in STANDARD_LENGTHS_M if value >= required - 1e-9), None
    )
    if length is None:
        selection.problems.append(
            f"the stack needs {required * 1000:.1f} mm of {pattern.thread} and "
            f"the preferred series stops at {STANDARD_LENGTHS_M[-1] * 1000:.0f} mm; "
            "shorten the stack or specify a made-to-length stud"
        )
        return selection
    selection.length_m = length
    selection.designation = (
        f"{pattern.thread}x{length * 1000:.0f} {property_class} "
        f"{head_style.replace('_', ' ')}"
    )

    torque = recommended_torque_nm(
        pattern.thread, property_class, condition=condition
    )
    selection.torque_nm = torque.get("torque_nm")
    selection.torque_status = str(torque.get("status", "missing"))
    selection.torque_inputs = {
        key: value
        for key, value in torque.items()
        if key not in {"torque_nm", "status"}
    }
    return selection


@gated("physical_agent.hardware.fasteners.fastener_schedule")
def fastener_schedule(
    assembly: Assembly,
    *,
    property_class: str = "12.9",
    condition: str = "dry",
) -> dict[str, Any]:
    """Every bolted joint in the design: pattern, part number, and torque.

    This is what ``build_guide`` needs to stop reporting ``fasteners: []``, and
    what the BOM needs to include the several hundred pounds of hardware a
    machine actually requires.
    """

    patterns = derive_bolt_patterns(assembly)
    selections = [
        select_fastener(item, property_class=property_class, condition=condition)
        for item in patterns
    ]

    # Roll identical callouts together — a supplier order is by designation and
    # quantity, not by which hole each screw goes in.
    rollup: dict[str, dict[str, Any]] = {}
    for pattern, selection in zip(patterns, selections, strict=True):
        if not selection.specified:
            continue
        entry = rollup.setdefault(
            selection.designation,
            {
                "designation": selection.designation,
                "thread": selection.thread,
                "property_class": selection.property_class,
                "length_m": selection.length_m,
                "head_style": selection.head_style,
                "quantity": 0,
                "nuts": 0,
                "washers": 0,
                "torque_nm": selection.torque_nm,
                "torque_status": selection.torque_status,
                "patterns": [],
            },
        )
        entry["quantity"] += 1
        entry["nuts"] += selection.nuts
        entry["washers"] += selection.washers
        entry["patterns"].append(pattern.id)

    unspecified = [
        {
            "pattern_id": item.pattern_id,
            "instances": next(
                (p.instances for p in patterns if p.id == item.pattern_id), []
            ),
            "problems": item.problems,
        }
        for item in selections
        if not item.specified
    ]

    payload = {
        "schema": "franklin.fastener_schedule.v1",
        "assembly_id": assembly.id,
        "pattern_count": len(patterns),
        "specified_count": sum(1 for item in selections if item.specified),
        "unspecified": unspecified,
        "patterns": [item.as_dict() for item in patterns],
        "selections": [item.as_dict() for item in selections],
        "order_lines": sorted(rollup.values(), key=lambda item: item["designation"]),
        "property_class": property_class,
        "condition": condition,
        "torque_status": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "scope": (
            "patterns are derived from hole features in the geometry; a hole "
            "that is not modelled produces no fastener. Torques are computed "
            "from thread geometry and grade, not measured on this joint."
        ),
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


@gated("physical_agent.hardware.fasteners.store_fastener_schedule")
def store_fastener_schedule(assembly: Assembly, schedule: dict[str, Any]) -> None:
    """Persist the schedule so build docs and the BOM read the same numbers."""

    assembly.parameter_records["fastener_schedule"] = schedule


def get_fastener_schedule(assembly: Assembly) -> dict[str, Any] | None:
    raw = assembly.parameter_records.get("fastener_schedule")
    return dict(raw) if isinstance(raw, dict) else None


__all__ = [
    "ENGAGEMENT_DIAMETERS",
    "NUT_FACTORS",
    "PRELOAD_FRACTION_REUSABLE",
    "PROPERTY_CLASSES",
    "STANDARD_LENGTHS_M",
    "THREADS",
    "BoltPattern",
    "FastenerSelection",
    "HoleFeature",
    "PropertyClass",
    "ThreadSpec",
    "derive_bolt_patterns",
    "fastener_schedule",
    "get_fastener_schedule",
    "recommended_torque_nm",
    "select_fastener",
    "store_fastener_schedule",
    "thread_for_clearance",
    "thread_for_tapped",
]
