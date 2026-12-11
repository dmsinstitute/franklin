"""Signal integrity: impedance, delay, reflection, crosstalk, return paths.

The unifying idea is that above a certain edge rate a trace stops being a
connection and becomes a transmission line, and the threshold is set by the
*edge*, not the clock. A 1 kHz signal with a 500 ps edge rings exactly as badly
as a 100 MHz one; engineers who size by clock frequency ship boards that fail
EMC and cannot explain why. Every check here takes rise time rather than
frequency for that reason.

The other recurring theme is the return path. Current returns directly beneath
its trace above a few megahertz, so a gap in the reference plane forces a detour
that is simultaneously a crosstalk source, an EMI antenna and an inductance the
schematic does not show. :func:`check_return_path` is the one check here most
likely to explain a board that works on the bench and fails in the chamber.
"""

from __future__ import annotations

import math
from typing import Any

from .pcb import Board, LayerStack, Track

#: Speed of light, for propagation delay.
LIGHT_M_S = 299_792_458.0

#: Above this fraction of the rise time, a trace must be treated as a
#: transmission line. The usual rule of thumb is a sixth; a half is sometimes
#: quoted and is optimistic.
CRITICAL_LENGTH_FRACTION = 1.0 / 6.0


def microstrip_impedance(width_m: float, height_m: float,
                         thickness_m: float,
                         relative_permittivity: float) -> dict[str, Any]:
    """Characteristic impedance of a surface trace over a plane.

    Uses the Hammerstad closed form with the standard validity band. Outside
    that band it refuses rather than extrapolating: the formula is a curve fit
    and it degrades quietly, which is the worst way for an impedance number to
    be wrong.
    """

    if height_m <= 0 or width_m <= 0:
        raise ValueError("width and dielectric height must be positive")
    ratio = width_m / height_m
    if not 0.1 <= ratio <= 20.0:
        return {
            "ok": False,
            "reason": (f"w/h is {ratio:.2f}; the Hammerstad microstrip fit is "
                       "valid for 0.1 to 20 and this is outside it. A number "
                       "from here would look like an impedance and not be one."),
        }

    effective = ((relative_permittivity + 1) / 2
                 + (relative_permittivity - 1) / 2
                 * (1 + 12 / ratio) ** -0.5)
    if ratio < 1:
        impedance = (60 / math.sqrt(effective)) * math.log(
            8 / ratio + ratio / 4)
    else:
        impedance = (120 * math.pi / math.sqrt(effective)) / (
            ratio + 1.393 + 0.667 * math.log(ratio + 1.444))

    # Copper thickness lowers impedance a few percent; included because a 3%
    # error matters when the spec band is ±10%.
    if thickness_m > 0:
        impedance *= 1.0 - 0.05 * (thickness_m / height_m) / max(ratio, 0.1)

    return {
        "ok": True, "impedance_ohm": impedance,
        "effective_permittivity": effective,
        "propagation_delay_s_per_m": math.sqrt(effective) / LIGHT_M_S,
        "model": "Hammerstad microstrip",
    }


def stripline_impedance(width_m: float, height_m: float, thickness_m: float,
                        relative_permittivity: float) -> dict[str, Any]:
    """Impedance of a trace buried between two planes."""

    if height_m <= 0 or width_m <= 0:
        raise ValueError("width and plane separation must be positive")
    ratio = width_m / height_m
    if ratio > 0.35 * (1 - thickness_m / height_m):
        return {"ok": False,
                "reason": (f"w/b is {ratio:.2f}; the wide-trace stripline form "
                           "is needed above 0.35 and is not implemented here")}
    impedance = (60 / math.sqrt(relative_permittivity)) * math.log(
        4 * height_m / (0.67 * math.pi * width_m * (0.8 + thickness_m / width_m)))
    return {"ok": True, "impedance_ohm": impedance,
            "effective_permittivity": relative_permittivity,
            "propagation_delay_s_per_m":
                math.sqrt(relative_permittivity) / LIGHT_M_S,
            "model": "IPC-2141 stripline"}


def track_impedance(board: Board, track: Track,
                    ) -> dict[str, Any]:
    """Impedance of a routed track, from the stack it sits in."""

    stack = board.stack
    plane, distance = stack.reference_for(track.layer)
    if plane is None:
        return {"ok": False, "net": track.net, "reason": (
            f"layer {track.layer} has no reference plane, so this track has no "
            "characteristic impedance — its return current has no defined path "
            "and the loop it takes depends on what else is on the board")}

    if track.layer in {"top", "bottom"}:
        result = microstrip_impedance(track.width_m, distance,
                                      stack.copper_thickness_m,
                                      stack.relative_permittivity)
    else:
        result = stripline_impedance(track.width_m, distance,
                                     stack.copper_thickness_m,
                                     stack.relative_permittivity)
    if not result["ok"]:
        return {**result, "net": track.net}
    length = track.length_m()
    return {
        **result, "net": track.net, "layer": track.layer,
        "reference_plane": plane, "dielectric_m": distance,
        "length_m": length,
        "delay_s": length * result["propagation_delay_s_per_m"],
    }


def critical_length_m(rise_time_s: float,
                      propagation_delay_s_per_m: float) -> float:
    """Length above which a trace must be treated as a transmission line."""

    if propagation_delay_s_per_m <= 0:
        raise ValueError("propagation delay must be positive")
    return (rise_time_s * CRITICAL_LENGTH_FRACTION) / propagation_delay_s_per_m


def check_termination(board: Board, net_name: str, *, rise_time_s: float,
                      driver_impedance_ohm: float,
                      load_impedance_ohm: float = 1e6) -> dict[str, Any]:
    """Does this net need terminating, and what does it do if it is not?

    Reports the reflection coefficients at both ends and the settling time, so
    the answer is a number rather than a rule of thumb.
    """

    tracks = [t for t in board.tracks if t.net == net_name]
    if not tracks:
        return {"ok": False, "reason": f"net {net_name!r} has no routed copper"}

    impedances = [track_impedance(board, t) for t in tracks]
    usable = [i for i in impedances if i.get("ok")]
    if not usable:
        return {"ok": False, "net": net_name,
                "reason": impedances[0].get("reason", "no impedance available")}

    line = sum(i["impedance_ohm"] for i in usable) / len(usable)
    length = sum(i["length_m"] for i in usable)
    delay_per_m = usable[0]["propagation_delay_s_per_m"]
    delay = length * delay_per_m
    critical = critical_length_m(rise_time_s, delay_per_m)

    source_reflection = ((driver_impedance_ohm - line)
                         / (driver_impedance_ohm + line))
    load_reflection = ((load_impedance_ohm - line)
                       / (load_impedance_ohm + line))
    overshoot = abs(load_reflection)
    # Round trips until the ringing falls under 5%.
    product = abs(source_reflection * load_reflection)
    if product <= 0:
        settling = 2 * delay
    elif product >= 1:
        settling = math.inf
    else:
        settling = 2 * delay * max(1.0, math.log(0.05) / math.log(product))

    distributed = length > critical
    return {
        "schema": "electronics.si.termination.v1",
        "ok": True, "net": net_name,
        "line_impedance_ohm": line,
        "length_m": length, "critical_length_m": critical,
        "one_way_delay_s": delay,
        "behaves_as_transmission_line": distributed,
        "source_reflection": source_reflection,
        "load_reflection": load_reflection,
        "predicted_overshoot": overshoot,
        "settling_s": settling,
        "needs_termination": distributed and overshoot > 0.1,
        "recommendation": _termination_advice(distributed, overshoot,
                                              driver_impedance_ohm, line),
        "basis": (f"critical length is rise_time/6 divided by "
                  f"{delay_per_m * 1e9:.3f} ns/m; the edge sets this, not the "
                  "clock frequency"),
    }


def _termination_advice(distributed: bool, overshoot: float,
                        driver_ohm: float, line_ohm: float) -> str:
    if not distributed:
        return ("shorter than the critical length: it behaves as a lumped "
                "connection and needs no termination")
    if overshoot <= 0.1:
        return "long enough to be a transmission line, but the reflection is small"
    if driver_ohm < line_ohm:
        return (f"add a series resistor of about "
                f"{line_ohm - driver_ohm:.0f} Ω at the driver to match its "
                f"{driver_ohm:.0f} Ω output to the {line_ohm:.0f} Ω line")
    return (f"the driver is already above the line impedance; terminate at the "
            f"load with {line_ohm:.0f} Ω instead")


def crosstalk(board: Board, aggressor: str, victim: str, *,
              rise_time_s: float) -> dict[str, Any]:
    """Estimated coupling between two nets that run alongside each other.

    A geometric estimate, not a field solve, and reported as such. It is enough
    to answer "is this pair a problem" — which is the question at layout time —
    and not enough to predict a waveform.
    """

    aggressors = [t for t in board.tracks if t.net == aggressor]
    victims = [t for t in board.tracks if t.net == victim]
    if not aggressors or not victims:
        return {"ok": False, "reason": "both nets must be routed"}

    stack = board.stack
    _, height = stack.reference_for(aggressors[0].layer)
    if not math.isfinite(height):
        return {"ok": False, "reason": (
            "no reference plane, so coupling is not bounded by trace spacing "
            "and this estimate does not apply")}

    parallel_m, separation_m = _parallel_run(aggressors, victims)
    if parallel_m <= 0:
        return {"schema": "electronics.si.crosstalk.v1", "ok": True,
                "coupled_length_m": 0.0, "coupling": 0.0,
                "note": "the nets do not run parallel anywhere"}

    # Standard geometric approximation: coupling falls as (d/h)^2.
    ratio = separation_m / height if height > 0 else math.inf
    coupling = 1.0 / (1.0 + (ratio ** 2)) if math.isfinite(ratio) else 0.0

    impedance = track_impedance(board, aggressors[0])
    delay_per_m = impedance.get("propagation_delay_s_per_m", 5e-9)
    coupled_delay = parallel_m * delay_per_m
    # Backward coupling saturates once the coupled length exceeds half the rise
    # length; below that it scales with length.
    saturation = rise_time_s / (2 * delay_per_m)
    scale = min(1.0, parallel_m / saturation) if saturation > 0 else 1.0

    backward = 0.25 * coupling * scale
    return {
        "schema": "electronics.si.crosstalk.v1", "ok": True,
        "aggressor": aggressor, "victim": victim,
        "coupled_length_m": parallel_m,
        "separation_m": separation_m,
        "separation_over_height": ratio,
        "backward_coupling": backward,
        "saturated": parallel_m >= saturation,
        "acceptable": backward < 0.05,
        "advice": (
            f"separation is {ratio:.1f}× the dielectric height; the usual "
            "target is 3× or more for routine signals"
            if ratio < 3 else
            "separation meets the usual 3× dielectric-height guideline"),
        "method": ("geometric estimate from spacing and reference height, not "
                   "a field solve; use it to decide whether a pair is a "
                   "problem, not to predict a waveform"),
    }


def _parallel_run(first: list[Track],
                  second: list[Track]) -> tuple[float, float]:
    """Length over which two nets run alongside, and their mean separation."""

    total = 0.0
    weighted = 0.0
    for a in first:
        for segment_a in zip(a.points, a.points[1:]):
            for b in second:
                if b.layer != a.layer:
                    continue
                for segment_b in zip(b.points, b.points[1:]):
                    overlap, gap = _overlap(segment_a, segment_b)
                    if overlap > 0:
                        total += overlap
                        weighted += overlap * gap
    return (total, weighted / total if total > 0 else math.inf)


def _overlap(a: tuple[tuple[float, float], tuple[float, float]],
             b: tuple[tuple[float, float], tuple[float, float]]
             ) -> tuple[float, float]:
    """Parallel overlap length and separation of two segments."""

    (ax0, ay0), (ax1, ay1) = a
    (bx0, by0), (bx1, by1) = b
    va = (ax1 - ax0, ay1 - ay0)
    vb = (bx1 - bx0, by1 - by0)
    la = math.hypot(*va)
    lb = math.hypot(*vb)
    if la == 0 or lb == 0:
        return (0.0, math.inf)
    cosine = abs((va[0] * vb[0] + va[1] * vb[1]) / (la * lb))
    if cosine < 0.95:  # not parallel enough to couple meaningfully
        return (0.0, math.inf)

    # Project b's endpoints onto a's direction.
    ux, uy = va[0] / la, va[1] / la
    t0 = (bx0 - ax0) * ux + (by0 - ay0) * uy
    t1 = (bx1 - ax0) * ux + (by1 - ay0) * uy
    low, high = sorted((t0, t1))
    overlap = max(0.0, min(la, high) - max(0.0, low))
    if overlap <= 0:
        return (0.0, math.inf)
    perpendicular = abs((bx0 - ax0) * (-uy) + (by0 - ay0) * ux)
    return (overlap, perpendicular)


def check_return_path(board: Board, net_name: str) -> dict[str, Any]:
    """Does this net have a continuous plane beneath it?

    The check most likely to explain a board that passes on the bench and fails
    in the chamber. Above a few megahertz the return current runs directly under
    the trace; if the plane is missing there, it detours, and the loop it makes
    is an antenna.
    """

    tracks = [t for t in board.tracks if t.net == net_name]
    if not tracks:
        return {"ok": False, "reason": f"net {net_name!r} has no routed copper"}

    findings = []
    for track in tracks:
        plane, distance = board.stack.reference_for(track.layer)
        if plane is None:
            findings.append({
                "layer": track.layer, "length_m": track.length_m(),
                "problem": ("no reference plane under this layer at all; the "
                            "return current will find whatever path it can and "
                            "the loop area is unbounded")})

    # A layer change without a nearby stitching via forces the return current
    # to detour to the nearest plane connection.
    layers_used = {t.layer for t in tracks}
    vias = [v for v in board.vias if v.net == net_name]
    if len(layers_used) > 1 and not vias:
        findings.append({
            "problem": ("the net changes layer with no via recorded on it, "
                        "which cannot be right")})

    ground_vias = [v for v in board.vias if v.net in {"GND", "GROUND", "0"}]
    for via in vias:
        nearest = min((math.dist((via.x_m, via.y_m), (g.x_m, g.y_m))
                       for g in ground_vias), default=math.inf)
        if nearest > 2.5e-3:
            findings.append({
                "at": [via.x_m, via.y_m],
                "problem": (
                    f"the nearest ground stitching via is "
                    f"{nearest * 1e3:.1f} mm away"
                    if math.isfinite(nearest) else
                    "there is no ground via anywhere on the board"),
                "why": ("a signal via changes reference plane; without a ground "
                        "via beside it the return current detours around the "
                        "whole plane, and that loop radiates")})

    return {
        "schema": "electronics.si.return_path.v1",
        "net": net_name,
        "ok": not findings,
        "findings": findings,
        "verdict": ("the return path is continuous"
                    if not findings else
                    f"{len(findings)} discontinuit(ies) in the return path"),
    }


def report(board: Board, *, rise_time_s: float = 1e-9,
           driver_impedance_ohm: float = 25.0) -> dict[str, Any]:
    """Signal integrity across every routed net."""

    rows = []
    for net in board.schematic.nets:
        if not any(t.net == net.name for t in board.tracks):
            continue
        if net.net_class in {"power", "ground"}:
            continue
        termination = check_termination(
            board, net.name, rise_time_s=rise_time_s,
            driver_impedance_ohm=driver_impedance_ohm)
        returns = check_return_path(board, net.name)
        rows.append({"net": net.name, "termination": termination,
                     "return_path": returns})

    problems = [r for r in rows
                if r["termination"].get("needs_termination")
                or not r["return_path"]["ok"]]
    return {
        "schema": "electronics.si.report.v1",
        "board": board.name,
        "rise_time_s": rise_time_s,
        "nets": rows,
        "ok": not problems,
        "verdict": (
            f"{len(rows)} signal net(s) checked; none need attention"
            if not problems else
            f"{len(problems)} of {len(rows)} signal net(s) need termination or "
            "have a broken return path"),
        "note": ("everything here is driven by rise time, not clock frequency: "
                 "a slow signal with a fast edge rings exactly as badly as a "
                 "fast one"),
    }
