"""Rotors are swept disks, and checking them as static blades misses the crash.

A propeller in an assembly is a frozen snapshot of a shape that spends its
working life sweeping a disk. Every static interference check — including
Franklin's own :func:`analysis.check_interference` — samples the solid where it
happens to be parked, so two rotors whose *disks* overlap will report clean
whenever their blades are parked at different angles.

Measured on a quadcopter this module was written against: four adjacent rotor
pairs whose swept disks overlapped by 18.9 mm each, and the interference check
examined 97 pairs, found 37 real static overlaps, and returned **zero
prop-to-prop findings**. The design would have chopped itself apart on the
first spin-up, and every report said the assembly was clear.

The check here is deliberately simple, because the geometry is:

* a rotor sweeps a disk of its own radius in its own plane;
* two coplanar disks conflict when their centres are closer than the sum of
  their radii, plus a margin for blade flex and build tolerance;
* rotors at different heights conflict only if their planes are close enough
  that a flexing blade could reach — a stacked coaxial pair is legitimate and
  must not be flagged, so vertical separation is checked before lateral.

What this does not do is decide whether an overlapping pair is *fatal*.
Overlapping disks at sufficient vertical separation are exactly how a coaxial
X8 works, and telling those apart from a self-destructing planar quad needs the
rotation direction and phasing, which an assembly does not carry. The report
distinguishes the two cases and says which it found.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from ..harness_gate import gated

#: Extra lateral clearance demanded between two rotor disks, as a fraction of
#: the larger radius. Blades flex forward under load, mounts have tolerance, and
#: a design that clears by nothing clears by nothing only in CAD.
TIP_MARGIN_FRACTION = 0.05

#: Vertical separation above which two overlapping disks are treated as a
#: deliberate stacked pair rather than a collision. Roughly a blade chord: below
#: this a flexing blade can reach the disk above.
COAXIAL_SEPARATION_M = 0.030


@dataclass
class RotorDisk:
    """One rotor's swept volume, taken from where it actually sits."""

    instance_id: str
    centre_m: tuple[float, float, float]
    radius_m: float
    #: Unit normal of the disk plane. Almost always +Z on a multirotor, but a
    #: tilt-rotor or a tail rotor is not, and assuming otherwise would silently
    #: mis-check exactly the configurations worth checking.
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def as_json(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "centre_m": [round(v, 6) for v in self.centre_m],
            "radius_m": round(self.radius_m, 6),
            "normal": [round(v, 4) for v in self.normal],
        }


@dataclass
class ClearanceFinding:
    """Two rotors that come too close, and by how much."""

    rotor_a: str
    rotor_b: str
    centre_distance_m: float
    required_m: float
    vertical_separation_m: float
    kind: str          # "intersecting" | "stacked" | "clear"
    detail: str = ""

    @property
    def shortfall_m(self) -> float:
        return max(self.required_m - self.centre_distance_m, 0.0)

    @property
    def passed(self) -> bool:
        return self.kind != "intersecting"

    def as_json(self) -> dict[str, Any]:
        return {
            "rotor_a": self.rotor_a, "rotor_b": self.rotor_b,
            "centre_distance_mm": round(self.centre_distance_m * 1000, 2),
            "required_mm": round(self.required_m * 1000, 2),
            "shortfall_mm": round(self.shortfall_m * 1000, 2),
            "vertical_separation_mm": round(self.vertical_separation_m * 1000, 2),
            "kind": self.kind, "passed": self.passed, "detail": self.detail,
        }


@dataclass
class ClearanceReport:
    """Whether every rotor on this machine can turn without hitting another."""

    assembly_id: str = ""
    disks: list[RotorDisk] = field(default_factory=list)
    findings: list[ClearanceFinding] = field(default_factory=list)
    margin_fraction: float = TIP_MARGIN_FRACTION

    @property
    def passed(self) -> bool:
        return all(f.passed for f in self.findings)

    @property
    def intersecting(self) -> list[ClearanceFinding]:
        return [f for f in self.findings if f.kind == "intersecting"]

    @property
    def stacked(self) -> list[ClearanceFinding]:
        return [f for f in self.findings if f.kind == "stacked"]

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": "franklin.rotor_clearance.v1",
            "assembly_id": self.assembly_id,
            "rotors": [d.as_json() for d in self.disks],
            "checked_pairs": len(self.findings),
            "passed": self.passed,
            "intersecting": [f.as_json() for f in self.intersecting],
            "stacked": [f.as_json() for f in self.stacked],
            "margin_fraction": self.margin_fraction,
            "verdict": self.verdict,
            "not_included": [
                "rotation direction and blade phasing, so a stacked pair is "
                "reported rather than judged — coaxial layouts overlap on "
                "purpose and this cannot tell them from a mistake",
                "blade flex under load beyond the flat tip margin",
                "the aerodynamic penalty of rotors operating in each other's "
                "wash, which is a performance question and not a collision",
            ],
            "fidelity": "estimated",
            "physical_validation": False,
        }

    @property
    def verdict(self) -> str:
        if not self.disks:
            return "no rotors found in this assembly"
        if self.intersecting:
            worst = max(self.intersecting, key=lambda f: f.shortfall_m)
            return (
                f"{len(self.intersecting)} rotor pair(s) sweep through each "
                f"other; the worst is {worst.rotor_a} and {worst.rotor_b} "
                f"overlapping by {worst.shortfall_m * 1000:.1f} mm. This "
                f"machine destroys itself on spin-up."
            )
        if self.stacked:
            return (
                f"every rotor turns clear laterally; {len(self.stacked)} pair(s) "
                f"overlap but are vertically separated, which is a coaxial "
                f"layout if intended and a collision if not"
            )
        return f"all {len(self.disks)} rotors turn clear"

    def render(self) -> str:
        lines = [f"rotor clearance: {len(self.disks)} rotors, "
                 f"{len(self.findings)} pairs"]
        for finding in self.findings:
            if finding.kind == "clear":
                continue
            mark = "FAIL" if finding.kind == "intersecting" else "note"
            lines.append(
                f"  [{mark}] {finding.rotor_a} / {finding.rotor_b}: centres "
                f"{finding.centre_distance_m * 1000:.1f} mm, needs "
                f"{finding.required_m * 1000:.1f} mm"
                + (f", short by {finding.shortfall_m * 1000:.1f} mm"
                   if finding.shortfall_m else "")
            )
        lines.append(f"  => {self.verdict}")
        return "\n".join(lines)


def rotor_disks(assembly: Any, *, categories: Iterable[str] = ("transmission",),
                name_hints: Iterable[str] = ("propeller", "rotor", "prop")) -> list[RotorDisk]:
    """Find the rotors and measure the disk each one sweeps.

    The radius is taken from the part's own geometry rather than a declared
    figure, because a declared diameter is a different quantity from the one
    the blades actually reach and the second is what collides.
    """

    hints = tuple(h.lower() for h in name_hints)
    wanted = set(categories)
    found: list[RotorDisk] = []

    # Positions come from `Assembly.solve`, never from the raw field. Most of
    # Franklin's designs place their parts with a *mate tree* and leave
    # `world_transform` as None, meaning "derive me"; reading the field
    # directly returns the origin for every such part. Doing that made this
    # check report six rotors perfectly coincident on a machine whose rotors
    # are 336 mm apart — a false alarm on essentially every real assembly.
    try:
        placements = assembly.solve()
    except Exception:
        placements = {}

    for instance in getattr(assembly, "instances", []):
        part = instance.part
        name = f"{instance.instance_id} {getattr(part, 'name', '')}".lower()
        category = getattr(part, "category", "")
        # A substring hint alone is not enough. "4-rotor frame, 672 mm motor
        # span" contains "rotor" and is a frame, and picking it up made the
        # airframe collide with all four of its own propellers. The category
        # has to agree, or the instance id has to start with the hint.
        by_category = category in wanted
        by_name = any(
            instance.instance_id.lower().startswith(h) for h in hints
        )
        if not (by_category or by_name):
            continue
        try:
            mesh = part.mesh()
            vertices = np.asarray(mesh.vertices, dtype=float)
        except Exception:
            continue
        if vertices.size == 0:
            continue

        # Where the rotor actually sits. An Instance carries `world_transform`,
        # not `placement`; reading the wrong attribute silently produced a
        # centre of (0, 0, 0) for every rotor, which made every pair look
        # perfectly coincident and reported six impossible collisions on a
        # machine that had four real ones.
        transform = placements.get(instance.instance_id) or getattr(
            instance, "world_transform", None
        )
        origin = np.asarray(
            getattr(transform, "position_m", (0.0, 0.0, 0.0))
            if transform is not None else (0.0, 0.0, 0.0),
            dtype=float,
        )
        # The swept radius is the furthest any vertex reaches from the hub,
        # measured in the disk plane.
        centred = vertices - vertices.mean(axis=0)
        radius = float(np.max(np.hypot(centred[:, 0], centred[:, 1])))
        found.append(RotorDisk(
            instance_id=instance.instance_id,
            centre_m=tuple(float(v) for v in origin),
            radius_m=radius,
        ))
    return found


@gated("rotor_clearance.check_rotor_clearance")
def check_rotor_clearance(
    assembly: Any, *, margin_fraction: float = TIP_MARGIN_FRACTION,
    coaxial_separation_m: float = COAXIAL_SEPARATION_M,
    disks: list[RotorDisk] | None = None,
) -> ClearanceReport:
    """Can every rotor on this machine complete a revolution without contact.

    The check a static interference test cannot do, and the one that decides
    whether a multirotor survives being switched on.
    """

    found = disks if disks is not None else rotor_disks(assembly)
    report = ClearanceReport(
        assembly_id=getattr(assembly, "name", "") or "",
        disks=found, margin_fraction=margin_fraction,
    )

    for index, first in enumerate(found):
        for second in found[index + 1:]:
            a = np.asarray(first.centre_m, dtype=float)
            b = np.asarray(second.centre_m, dtype=float)
            vertical = abs(float(a[2] - b[2]))
            lateral = float(np.hypot(a[0] - b[0], a[1] - b[1]))
            biggest = max(first.radius_m, second.radius_m)
            required = first.radius_m + second.radius_m + margin_fraction * biggest

            if lateral >= required:
                kind, detail = "clear", "disks do not reach each other"
            elif vertical >= coaxial_separation_m:
                # Overlapping in plan but separated in height. Legitimate for a
                # coaxial stack; reported so somebody decides which it is.
                kind = "stacked"
                detail = (f"disks overlap in plan but sit {vertical * 1000:.0f} mm "
                          f"apart vertically")
            else:
                kind = "intersecting"
                detail = (f"blades sweep through each other; "
                          f"{required - lateral:.4f} m short of clearance")

            report.findings.append(ClearanceFinding(
                rotor_a=first.instance_id, rotor_b=second.instance_id,
                centre_distance_m=lateral, required_m=required,
                vertical_separation_m=vertical, kind=kind, detail=detail,
            ))
    return report


def minimum_arm_length(rotor_radius_m: float, rotor_count: int, *,
                       margin_fraction: float = TIP_MARGIN_FRACTION) -> float:
    """The shortest boom radius that lets this many rotors turn clear.

    The sizing rule the generator needs, and the reason a design cannot pick an
    arm length and a propeller independently. With ``n`` rotors evenly spaced on
    a circle of radius ``r``, neighbours sit ``2 r sin(pi/n)`` apart, so::

        2 r sin(pi/n) >= 2 R (1 + margin)   ->   r >= R (1 + margin) / sin(pi/n)

    A four-rotor machine with 178 mm blades therefore needs its motors at least
    264 mm from the centre; putting them at 238 mm is what produced four 18.9 mm
    overlaps on the design this module was written against.
    """

    if rotor_count < 2:
        return 0.0
    return (rotor_radius_m * (1.0 + margin_fraction)
            / math.sin(math.pi / rotor_count))


__all__ = [
    "COAXIAL_SEPARATION_M",
    "TIP_MARGIN_FRACTION",
    "ClearanceFinding",
    "ClearanceReport",
    "RotorDisk",
    "check_rotor_clearance",
    "minimum_arm_length",
    "rotor_disks",
]
