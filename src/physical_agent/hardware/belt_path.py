"""The path a timing belt actually takes around two pulleys.

A belt is the one drivetrain part whose shape is not a property of the part:
it is a property of where the pulleys ended up. Ordering it needs the length,
showing it needs the wrapped loop, and both come from the same geometry --
which is why they live together here rather than being guessed separately.

The tooth crest constant matches ``profiles.gt2_pulley_loop``. If the pulley
profile is ever re-cut, the belt has to move with it, so the number is imported
from one place instead of being written down twice.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from .solids import Solid, Transform

#: GT2 tooth pitch. The belt is sold and specified by this, not by millimetres.
GT2_PITCH_M = 0.002

#: Belt back thickness over the tooth land -- same section as ``timing_belt``.
BELT_THICKNESS_M = 0.00138

#: How far the modelled pulley tooth crest stands above the pitch line, from
#: ``profiles.gt2_pulley_loop``.
CREST_ABOVE_PITCH_M = 0.000254

#: Gap between the belt's inner face and the tooth crests. A real belt engages
#: the teeth; modelling that engagement would put two solids in the same space
#: and every collision check downstream would report it. The belt is drawn
#: wrapped and just clear instead, which is a display convention, not a fit.
SEAT_CLEARANCE_M = 0.0002

#: Chord step used to approximate the wrapped arcs, in radians. Vertices sit on
#: a slightly larger radius so the flats are tangent to the true wrap circle
#: rather than cutting inside it.
ARC_STEP_RAD = 2.0 * math.pi / 24.0


class BeltPathError(ValueError):
    """The two pulleys cannot be spanned by a belt as placed."""


def pitch_radius_m(teeth: int) -> float:
    """Radius of the pitch line -- what the belt length is measured on."""

    return GT2_PITCH_M * teeth / (2.0 * math.pi)


def crest_radius_m(teeth: int) -> float:
    """Radius of the tooth tips, which is what the belt rides over."""

    return pitch_radius_m(teeth) + CREST_ABOVE_PITCH_M


def _wrap_radius_m(teeth: int) -> float:
    """Radius of the belt's centreline around one pulley."""

    return crest_radius_m(teeth) + SEAT_CLEARANCE_M + BELT_THICKNESS_M / 2.0


class BeltPath(BaseModel):
    """A belt wrapped on two pulleys a measured distance apart."""

    model_config = ConfigDict(extra="forbid")

    small_teeth: int
    large_teeth: int
    centre_distance_m: float
    width_m: float
    #: Length along the pitch line -- the number to cut or to count teeth on.
    pitch_length_m: float
    #: Whole belt teeth at GT2 pitch. A cut length is rounded to this.
    belt_teeth: int
    #: One free span between the pulleys.
    span_m: float
    #: Wrap on each pulley, radians. Under about 120 degrees on the small
    #: pulley a real drive wants a tensioner; reported, not enforced.
    small_wrap_rad: float
    large_wrap_rad: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "pitch_length_m": round(self.pitch_length_m, 6),
            "belt_teeth": self.belt_teeth,
            "span_m": round(self.span_m, 6),
            "small_wrap_deg": round(math.degrees(self.small_wrap_rad), 2),
            "large_wrap_deg": round(math.degrees(self.large_wrap_rad), 2),
            "centre_distance_m": round(self.centre_distance_m, 6),
        }


def belt_path(
    small_teeth: int,
    large_teeth: int,
    centre_distance_m: float,
    *,
    width_m: float = 0.006,
) -> BeltPath:
    """Measure the belt that spans two pulleys at this centre distance.

    Length is taken on the pitch line with the standard open-belt geometry --
    two tangent spans plus the two wraps -- not from a rule of thumb on tooth
    counts, because the centre distance is set by where the structure put the
    motor.
    """

    if small_teeth <= 0 or large_teeth <= 0:
        raise BeltPathError("a pulley needs a positive tooth count")
    if width_m <= 0.0:
        raise BeltPathError("belt width must be positive")

    small_pitch = pitch_radius_m(small_teeth)
    large_pitch = pitch_radius_m(large_teeth)
    clear = _wrap_radius_m(small_teeth) + _wrap_radius_m(large_teeth)
    if not math.isfinite(centre_distance_m) or centre_distance_m <= clear:
        raise BeltPathError(
            f"centre distance {centre_distance_m * 1000:.1f} mm does not clear the "
            f"pulley pair ({clear * 1000:.1f} mm rim to rim); the pulleys touch"
        )

    alpha = math.asin((large_pitch - small_pitch) / centre_distance_m)
    span = centre_distance_m * math.cos(alpha)
    small_wrap = math.pi - 2.0 * alpha
    large_wrap = math.pi + 2.0 * alpha
    length = 2.0 * span + large_pitch * large_wrap + small_pitch * small_wrap

    return BeltPath(
        small_teeth=small_teeth,
        large_teeth=large_teeth,
        centre_distance_m=centre_distance_m,
        width_m=width_m,
        pitch_length_m=length,
        belt_teeth=int(round(length / GT2_PITCH_M)),
        span_m=span,
        small_wrap_rad=small_wrap,
        large_wrap_rad=large_wrap,
    )


def _arc_points(
    centre: tuple[float, float],
    radius: float,
    start_rad: float,
    end_rad: float,
) -> list[tuple[float, float]]:
    """Points along an arc whose chords are tangent to it, not chords inside it.

    The end points sit exactly on ``radius`` so the straight spans meet the
    wrap at the tangent points; the intermediate vertices are pushed out by
    ``1 / cos(step / 2)`` so no flat cuts inside the pulley it wraps.
    """

    sweep = end_rad - start_rad
    count = max(2, int(math.ceil(abs(sweep) / ARC_STEP_RAD)))
    step = sweep / count
    outset = radius / math.cos(step / 2.0)
    points: list[tuple[float, float]] = []
    for index in range(count + 1):
        angle = start_rad + step * index
        here = radius if index in (0, count) else outset
        points.append(
            (centre[0] + here * math.cos(angle), centre[1] + here * math.sin(angle))
        )
    return points


def belt_centreline(
    small_teeth: int, large_teeth: int, centre_distance_m: float
) -> list[tuple[float, float]]:
    """The closed loop the belt's mid-thickness follows, in the belt plane.

    The small pulley is centred on the origin and the large one on +X. Walking
    it: wrap the small pulley on the far side, span across, wrap the large one
    on its far side, span back.
    """

    small_r = _wrap_radius_m(small_teeth)
    large_r = _wrap_radius_m(large_teeth)
    if centre_distance_m <= small_r + large_r:
        raise BeltPathError("the pulleys overlap; there is no belt path")

    # The common external tangent leans by this much when the pulleys differ.
    lean = math.asin((large_r - small_r) / centre_distance_m)
    phi = math.pi / 2.0 + lean

    points = _arc_points((0.0, 0.0), small_r, phi, 2.0 * math.pi - phi)
    points.extend(
        _arc_points(
            (centre_distance_m, 0.0),
            large_r,
            2.0 * math.pi - phi,
            2.0 * math.pi + phi,
        )
    )
    return points


def belt_solids(
    small_teeth: int,
    large_teeth: int,
    centre_distance_m: float,
    *,
    width_m: float = 0.006,
    colour_hex: str = "#1E2124",
    material: str = "NBR rubber",
) -> list[Solid]:
    """The wrapped belt as straight sections following its centreline.

    Each section is a box: length along the run, thickness radial, width along
    the pulley axis. A polyline rather than a swept surface -- the flats are
    tangent to the wrap, so the approximation never eats into a pulley.
    """

    points = belt_centreline(small_teeth, large_teeth, centre_distance_m)
    solids: list[Solid] = []
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        ux, uy = dx / length, dy / length
        matrix = [
            [ux, -uy, 0.0, (start[0] + end[0]) / 2.0],
            [uy, ux, 0.0, (start[1] + end[1]) / 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        solids.append(
            Solid(
                shape="box",
                size_m=(length, BELT_THICKNESS_M, width_m),
                transform=Transform.from_matrix(matrix),
                color_hex=colour_hex,
                material=material,
            )
        )
    return solids


__all__ = [
    "ARC_STEP_RAD",
    "BELT_THICKNESS_M",
    "CREST_ABOVE_PITCH_M",
    "GT2_PITCH_M",
    "SEAT_CLEARANCE_M",
    "BeltPath",
    "BeltPathError",
    "belt_centreline",
    "belt_path",
    "belt_solids",
    "crest_radius_m",
    "pitch_radius_m",
]
