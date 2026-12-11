"""Standard cross-sections and tooth forms, as sketch loops.

RECONSTRUCTED. The original of this file was destroyed on 2026-08-09 by an
agent that wrote a new module over it without checking whether the name was
taken, and no version control or bytecode survived. What follows was rebuilt
from the call sites — which fix every signature and return type exactly — and
from the published geometry each profile is defined by.

The consequence to be honest about: signatures and behaviour are recovered, but
any tuning the original carried is not. Anything here that was empirically
adjusted against a real part is now back to its textbook definition. Parts cut
from these profiles should be re-checked against a known-good sample before
being trusted.

Everything returns ``Loop`` (a closed outline in sketch coordinates), except
:func:`tslot_section` which returns a ``Sketch`` with its bore as an inner loop,
and :func:`gear_metrics` which returns the numbers a gear is specified by.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from .sketch import Loop, Segment, Sketch, circle


def _loop(points: list[tuple[float, float]]) -> Loop:
    """Close a point list into a loop."""

    if points[0] != points[-1]:
        points = points + [points[0]]
    return Loop(start=points[0],
                segments=[Segment(kind="line", to=p) for p in points[1:]])


@gated("physical_agent.hardware.profiles.gear_metrics")
def gear_metrics(module_m: float, teeth: int, *,
                 pressure_angle_deg: float = 20.0) -> dict[str, Any]:
    """The numbers an involute spur gear is specified by.

    Standard ISO proportions: addendum = 1 module, dedendum = 1.25 module, so
    a pair on standard centres meshes with the usual clearance.
    """

    module = float(module_m)
    count = int(teeth)
    pitch_d = module * count
    return {
        "module_m": module,
        "teeth": count,
        "pressure_angle_deg": pressure_angle_deg,
        "pitch_diameter_m": pitch_d,
        "base_diameter_m": pitch_d * math.cos(math.radians(pressure_angle_deg)),
        "addendum_m": module,
        "dedendum_m": 1.25 * module,
        "outside_diameter_m": pitch_d + 2.0 * module,
        "root_diameter_m": pitch_d - 2.5 * module,
        "circular_pitch_m": math.pi * module,
        "standard": "ISO 53 profile, addendum 1m / dedendum 1.25m",
    }


def _involute(base_r: float, radius: float) -> float:
    """Angle swept along an involute from the base circle out to ``radius``."""

    if radius <= base_r:
        return 0.0
    alpha = math.acos(max(-1.0, min(1.0, base_r / radius)))
    return math.tan(alpha) - alpha


@gated("physical_agent.hardware.profiles.involute_gear_loop")
def involute_gear_loop(module_m: float, teeth: int, *,
                       pressure_angle_deg: float = 20.0,
                       points_per_flank: int = 8) -> Loop:
    """An involute spur-gear outline: real tooth flanks, not a toothed circle.

    Each flank is sampled along the involute of the base circle between the
    root and the tip, which is what makes gears from this profile actually roll
    against each other rather than merely look like gears.
    """

    spec = gear_metrics(module_m, teeth, pressure_angle_deg=pressure_angle_deg)
    base_r = spec["base_diameter_m"] / 2.0
    tip_r = spec["outside_diameter_m"] / 2.0
    root_r = max(spec["root_diameter_m"] / 2.0, 1e-6)
    pitch_r = spec["pitch_diameter_m"] / 2.0
    count = int(teeth)

    pitch_angle = 2.0 * math.pi / count
    # Half the tooth thickness at the pitch circle, corrected back to the base
    # circle so the two flanks are symmetric about the tooth centre.
    half_tooth = pitch_angle / 4.0 + _involute(base_r, pitch_r)

    points: list[tuple[float, float]] = []
    for index in range(count):
        centre = index * pitch_angle
        start_r = max(root_r, base_r)
        radii = [start_r + (tip_r - start_r) * i / (points_per_flank - 1)
                 for i in range(points_per_flank)]

        rising = []
        for radius in radii:
            theta = centre - half_tooth + _involute(base_r, radius)
            rising.append((radius * math.cos(theta), radius * math.sin(theta)))
        falling = []
        for radius in reversed(radii):
            theta = centre + half_tooth - _involute(base_r, radius)
            falling.append((radius * math.cos(theta), radius * math.sin(theta)))

        root_angle = centre - pitch_angle / 2.0
        points.append((root_r * math.cos(root_angle), root_r * math.sin(root_angle)))
        points.extend(rising)
        points.extend(falling)
    return _loop(points)


@gated("physical_agent.hardware.profiles.gt2_pulley_loop")
def gt2_pulley_loop(teeth: int, *, pitch_m: float = 0.002) -> Loop:
    """A GT2 timing-pulley outline.

    GT2 is a 2 mm-pitch curvilinear tooth, so the groove is a rounded pocket
    rather than a trapezoid — that shape is why GT2 does not ratchet under
    load the way older trapezoidal belts do. Pitch diameter follows from the
    belt wrapping the pitch circle: ``d = n * p / pi``.
    """

    count = int(teeth)
    pitch_r = count * pitch_m / (2.0 * math.pi)
    groove_depth = 0.00076                       # GT2 tooth depth, 0.76 mm
    groove_r = 0.000555                          # groove radius, 0.555 mm
    step = 2.0 * math.pi / count

    points: list[tuple[float, float]] = []
    for index in range(count):
        centre = index * step
        # Land between grooves, on the pitch circle.
        for fraction in (0.30, 0.50):
            angle = centre + step * fraction
            points.append((pitch_r * math.cos(angle), pitch_r * math.sin(angle)))
        # The groove itself, swept as an arc into the pulley body.
        inner_r = pitch_r - groove_depth
        span = min(groove_r / max(pitch_r, 1e-9), step * 0.45)
        for i in range(7):
            angle = centre + step * 0.5 + span * (i / 6.0 * 2.0 - 1.0) * 0.9
            bulge = math.cos((i / 6.0 - 0.5) * math.pi)
            radius = inner_r + (pitch_r - inner_r) * (1.0 - bulge)
            points.append((radius * math.cos(angle), radius * math.sin(angle)))
    return _loop(points)


@gated("physical_agent.hardware.profiles.sprocket_loop")
def sprocket_loop(pitch_m: float, teeth: int, roller_m: float) -> Loop:
    """A roller-chain sprocket outline, ANSI B29.1 proportions.

    The seating curve is the roller's own radius plus clearance, spaced on the
    pitch circle ``d = p / sin(pi/n)`` — the geometry that lets each roller sit
    in its pocket instead of climbing the tooth.
    """

    count = int(teeth)
    pitch_r = pitch_m / (2.0 * math.sin(math.pi / count))
    seat_r = roller_m / 2.0 * 1.005 + 1e-5       # roller radius plus clearance
    tip_r = pitch_r + pitch_m * 0.3
    step = 2.0 * math.pi / count

    points: list[tuple[float, float]] = []
    for index in range(count):
        seat_angle = index * step
        # The pocket the roller sits in.
        for i in range(7):
            local = (i / 6.0 - 0.5) * math.pi
            x = pitch_r * math.cos(seat_angle) + seat_r * math.sin(local) * -math.sin(seat_angle)
            y = pitch_r * math.sin(seat_angle) + seat_r * math.sin(local) * math.cos(seat_angle)
            depth = seat_r * math.cos(local)
            points.append((x - depth * math.cos(seat_angle),
                           y - depth * math.sin(seat_angle)))
        # The tooth tip between two pockets.
        tip_angle = seat_angle + step / 2.0
        points.append((tip_r * math.cos(tip_angle), tip_r * math.sin(tip_angle)))
    return _loop(points)


@gated("physical_agent.hardware.profiles.tslot_section")
def tslot_section(size_m: float, slot_m: float, bore_m: float, *,
                  wall_m: float = 0.002) -> Sketch:
    """An aluminium T-slot extrusion cross-section, with its centre bore.

    One slot per face. The mouth is ``slot_m`` wide and opens into a wider
    channel behind it — that undercut is the whole point of the section, since
    it is what retains a T-nut.
    """

    half = size_m / 2.0
    mouth = slot_m / 2.0
    channel = mouth + wall_m * 0.9               # undercut behind the mouth
    depth = size_m * 0.22                        # how far the slot runs in

    points: list[tuple[float, float]] = []
    for quarter in range(4):
        angle = quarter * math.pi / 2.0
        cos_a, sin_a = math.cos(angle), math.sin(angle)

        def place(x: float, y: float) -> tuple[float, float]:
            return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)

        points.append(place(half, -half))         # corner
        points.append(place(half, -mouth))        # up to the slot mouth
        points.append(place(half - wall_m, -mouth))
        points.append(place(half - wall_m, -channel))
        points.append(place(half - depth, -channel))
        points.append(place(half - depth, channel))
        points.append(place(half - wall_m, channel))
        points.append(place(half - wall_m, mouth))
        points.append(place(half, mouth))
    return Sketch(id="tslot_section", plane="XY", outer=_loop(points),
                  inner=[circle(max(bore_m / 2.0, 1e-6))])


@gated("physical_agent.hardware.profiles.channel_loop")
def channel_loop(width_m: float, depth_m: float, wall_m: float) -> Loop:
    """A U-channel: open on top, walls of ``wall_m``."""

    half = width_m / 2.0
    inner = max(half - wall_m, 1e-6)
    return _loop([
        (-half, 0.0), (half, 0.0), (half, depth_m), (inner, depth_m),
        (inner, wall_m), (-inner, wall_m), (-inner, depth_m), (-half, depth_m),
    ])


@gated("physical_agent.hardware.profiles.i_beam_loop")
def i_beam_loop(width_m: float, height_m: float, web_m: float,
                flange_m: float) -> Loop:
    """An I-beam: two flanges joined by a web, centred on the origin."""

    half_w, half_h = width_m / 2.0, height_m / 2.0
    half_web = max(web_m / 2.0, 1e-6)
    inner_h = max(half_h - flange_m, half_web)
    return _loop([
        (-half_w, -half_h), (half_w, -half_h), (half_w, -inner_h),
        (half_web, -inner_h), (half_web, inner_h), (half_w, inner_h),
        (half_w, half_h), (-half_w, half_h), (-half_w, inner_h),
        (-half_web, inner_h), (-half_web, -inner_h), (-half_w, -inner_h),
    ])


@gated("physical_agent.hardware.profiles.hexagon_loop")
def hexagon_loop(across_flats_m: float) -> Loop:
    """A hexagon specified across the flats, which is how spanners measure it."""

    radius = across_flats_m / math.sqrt(3.0)     # across-flats to circumradius
    return _loop([(radius * math.cos(math.pi / 6.0 + i * math.pi / 3.0),
                   radius * math.sin(math.pi / 6.0 + i * math.pi / 3.0))
                  for i in range(6)])


@gated("physical_agent.hardware.profiles.knurl_ring_loop")
def knurl_ring_loop(radius_m: float, *, depth_m: float = 0.0005,
                    teeth: int = 40) -> Loop:
    """A knurled ring — a straight knurl, for a grip surface."""

    count = max(int(teeth), 6)
    step = 2.0 * math.pi / count
    points: list[tuple[float, float]] = []
    for index in range(count):
        angle = index * step
        points.append((radius_m * math.cos(angle), radius_m * math.sin(angle)))
        valley = max(radius_m - depth_m, 1e-6)
        mid = angle + step / 2.0
        points.append((valley * math.cos(mid), valley * math.sin(mid)))
    return _loop(points)


__all__ = [
    "channel_loop", "gear_metrics", "gt2_pulley_loop", "hexagon_loop",
    "i_beam_loop", "involute_gear_loop", "knurl_ring_loop", "sprocket_loop",
    "tslot_section",
]
