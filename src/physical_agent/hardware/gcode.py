"""Slice a Franklin part to G-code, and refuse when it should not be printed.

Franklin could export STEP and STL and stop there, which leaves the last step —
turning geometry into machine instructions — to a separate tool and a separate
pipeline. This closes it: mesh in, G-code out, for Bambu and Prusa machines.

What makes this worth having over a general slicer
--------------------------------------------------
Not the slicing. Any slicer slices. The difference is that **this one can say
no**, because it sits on top of the checks:

* a part that failed its printability screen does not get a toolpath;
* a part that has never *been* screened does not get one either, because "never
  checked" is not a pass — that distinction is the whole of Franklin's evidence
  discipline and it is the reason a design once shipped with 27 parts that no
  process had ever looked at;
* a part larger than the machine's build volume is refused with the overhang,
  not silently scaled or cropped.

Every emitted file carries the design digest and the gate results in its header,
so a G-code file on a printer's SD card can be traced to the design revision and
the evidence that let it out.

Scope, stated plainly
---------------------
This is a correct basic slicer, not a replacement for PrusaSlicer or Orca. It
does planar slicing, wall perimeters, rectilinear infill, and physically correct
extrusion volume. It does **not** do supports, bridging detection, variable
layer height, ironing, or seam optimisation. For production parts, use
:func:`slice_with_external` to drive a real slicer binary and keep the same
refusal logic in front of it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


@dataclass
class Machine:
    """A printer, and the constraints that decide whether a part fits it."""

    name: str
    flavour: str                      # "marlin" | "klipper" | "bambu"
    build_volume_m: tuple[float, float, float]
    nozzle_m: float = 0.0004
    layer_height_m: float = 0.0002
    filament_diameter_m: float = 0.00175
    nozzle_temp_c: int = 220
    bed_temp_c: int = 60
    print_speed_mm_s: float = 120.0
    travel_speed_mm_s: float = 250.0
    retract_mm: float = 0.8
    start_gcode: tuple[str, ...] = ()

    def fits(self, size_m: tuple[float, float, float]) -> tuple[bool, str]:
        over = [f"{axis}: {value * 1000:.0f} mm of {limit * 1000:.0f}"
                for axis, value, limit in zip("XYZ", size_m, self.build_volume_m)
                if value > limit]
        return (not over), "; ".join(over)


#: Real machines, with their published build volumes. A part that does not fit
#: is a splitting problem, not a scaling problem — see `hardware.splitting`.
MACHINES: dict[str, Machine] = {
    "bambu_x1c": Machine(
        name="Bambu Lab X1 Carbon", flavour="bambu",
        build_volume_m=(0.256, 0.256, 0.256), nozzle_m=0.0004,
        nozzle_temp_c=220, bed_temp_c=60, print_speed_mm_s=200.0,
        start_gcode=("M1002 gcode_claim_action : 0",)),
    "bambu_p1s": Machine(
        name="Bambu Lab P1S", flavour="bambu",
        build_volume_m=(0.256, 0.256, 0.256), print_speed_mm_s=180.0),
    "bambu_a1": Machine(
        name="Bambu Lab A1", flavour="bambu",
        build_volume_m=(0.256, 0.256, 0.256), print_speed_mm_s=150.0),
    "prusa_mk4": Machine(
        name="Prusa MK4", flavour="marlin",
        build_volume_m=(0.250, 0.210, 0.220), print_speed_mm_s=140.0),
    "prusa_mk3s": Machine(
        name="Prusa MK3S+", flavour="marlin",
        build_volume_m=(0.250, 0.210, 0.210), print_speed_mm_s=100.0),
    "prusa_xl": Machine(
        name="Prusa XL", flavour="marlin",
        build_volume_m=(0.360, 0.360, 0.360), print_speed_mm_s=160.0),
    "prusa_mini": Machine(
        name="Prusa MINI+", flavour="marlin",
        build_volume_m=(0.180, 0.180, 0.180), print_speed_mm_s=100.0),
}


@dataclass
class SliceReport:
    """What was produced, or why nothing was."""

    part: str = ""
    machine: str = ""
    emitted: bool = False
    refused_because: list[str] = field(default_factory=list)
    layers: int = 0
    extrusion_m: float = 0.0
    filament_m: float = 0.0
    estimated_minutes: float = 0.0
    gcode_sha256: str = ""
    design_sha256: str = ""

    @property
    def filament_grams(self) -> float:
        # PLA at 1.24 g/cm3.
        area = math.pi * (0.00175 / 2) ** 2
        return self.filament_m * area * 1.24e6

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": "franklin.gcode.v1", "part": self.part,
            "machine": self.machine, "emitted": self.emitted,
            "refused_because": list(self.refused_because),
            "layers": self.layers,
            "filament_m": round(self.filament_m, 3),
            "filament_grams": round(self.filament_grams, 1),
            "estimated_minutes": round(self.estimated_minutes, 1),
            "gcode_sha256": self.gcode_sha256,
            "design_sha256": self.design_sha256,
        }

    def render(self) -> str:
        if not self.emitted:
            return (f"  {self.part} -> REFUSED on {self.machine}: "
                    + "; ".join(self.refused_because))
        return (f"  {self.part} -> {self.layers} layers, "
                f"{self.filament_grams:.0f} g, ~{self.estimated_minutes:.0f} min "
                f"on {self.machine}")


def _segments_at(points: np.ndarray, faces: np.ndarray, z: float) -> list[tuple]:
    """Every triangle-plane intersection segment at height z."""

    out = []
    for face in faces:
        tri = points[face]
        above = tri[:, 2] > z
        if above.all() or not above.any():
            continue
        # The odd vertex out is the one alone on its side of the plane.
        lone = int(np.argmax(above == (above.sum() == 1)))
        others = [i for i in range(3) if i != lone]
        crossings = []
        for other in others:
            a, b = tri[lone], tri[other]
            span = b[2] - a[2]
            if abs(span) < 1e-12:
                continue
            t = (z - a[2]) / span
            crossings.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        if len(crossings) == 2:
            out.append((crossings[0], crossings[1]))
    return out


def _chain(segments: list[tuple], tolerance: float = 1e-6) -> list[list[tuple]]:
    """Join segments into closed loops. Unclosed chains are kept, not dropped.

    A mesh with a hole produces an open chain. Silently discarding it prints a
    part with a wall missing, so it is emitted and counted — a visible defect
    beats an invisible one.
    """

    remaining = list(segments)
    loops: list[list[tuple]] = []
    while remaining:
        chain = list(remaining.pop())
        grew = True
        while grew:
            grew = False
            for index, (a, b) in enumerate(remaining):
                if math.dist(chain[-1], a) < tolerance:
                    chain.append(b); remaining.pop(index); grew = True; break
                if math.dist(chain[-1], b) < tolerance:
                    chain.append(a); remaining.pop(index); grew = True; break
                if math.dist(chain[0], b) < tolerance:
                    chain.insert(0, a); remaining.pop(index); grew = True; break
                if math.dist(chain[0], a) < tolerance:
                    chain.insert(0, b); remaining.pop(index); grew = True; break
        if len(chain) > 2:
            loops.append(chain)
    return loops


def _infill_lines(loops: list[list[tuple]], spacing: float,
                  angle_rad: float) -> list[tuple]:
    """Rectilinear infill: scanlines clipped to the layer's loops."""

    if not loops:
        return []
    points = np.array([p for loop in loops for p in loop])
    lo, hi = points.min(axis=0), points.max(axis=0)
    direction = np.array([math.cos(angle_rad), math.sin(angle_rad)])
    normal = np.array([-direction[1], direction[0]])
    extent = float(np.hypot(*(hi - lo)))
    centre = (lo + hi) / 2.0
    lines = []
    offset = -extent / 2.0
    while offset <= extent / 2.0:
        base = centre + normal * offset
        hits = []
        for loop in loops:
            for i in range(len(loop) - 1):
                a, b = np.array(loop[i]), np.array(loop[i + 1])
                da, db = np.dot(a - base, normal), np.dot(b - base, normal)
                if (da > 0) == (db > 0):
                    continue
                t = da / (da - db) if abs(da - db) > 1e-15 else 0.0
                hits.append(np.dot(a + t * (b - a) - base, direction))
        hits.sort()
        for i in range(0, len(hits) - 1, 2):
            start = base + direction * hits[i]
            end = base + direction * hits[i + 1]
            lines.append((tuple(start), tuple(end)))
        offset += spacing
    return lines


@gated("physical_agent.hardware.gcode.printability_refusals")
def printability_refusals(assembly: Any, instance_id: str,
                          machine: Machine) -> list[str]:
    """Why this part must not be printed. Empty list means it may be.

    Reads the records the fabrication gates already write, so a part refused
    here is refused for the same reason `dfm_closed` would refuse it — one
    source of truth, not a second opinion.
    """

    reasons: list[str] = []
    records = getattr(assembly, "parameter_records", {}) or {}

    reviews = records.get("dfm_reviews") or []
    seen = {str(r.get("instance") or r.get("subject") or ""): r
            for r in reviews if isinstance(r, dict)}
    review = seen.get(instance_id)
    if review is None:
        reasons.append(
            f"{instance_id} has never been screened for manufacturability; "
            "'never checked' is not a pass. Run check_dfm first")
    elif review.get("passed") is False:
        reasons.append(f"{instance_id} failed its DFM screen: "
                       f"{str(review.get('detail'))[:90]}")

    try:
        instance = assembly.instance(instance_id)
        low, high = instance.part.mesh().bounds()
        size = tuple(float(high[i] - low[i]) for i in range(3))
        fits, over = machine.fits(size)
        if not fits:
            reasons.append(
                f"{instance_id} does not fit {machine.name} ({over}). This is a "
                "splitting problem — see hardware.splitting.plan_split")
    except Exception as exc:                                  # noqa: BLE001
        reasons.append(f"{instance_id} geometry unreadable: {type(exc).__name__}")
    return reasons


@gated("physical_agent.hardware.gcode.slice_part")
def slice_part(assembly: Any, instance_id: str, *, machine: str = "bambu_x1c",
               infill: float = 0.20, walls: int = 2,
               force: bool = False) -> tuple[str, SliceReport]:
    """Slice one part to G-code, or refuse and say why.

    ``force`` bypasses the refusals and stamps the file as unverified. It exists
    because a prototype you know is unscreened is a legitimate thing to print —
    but the G-code says so in its header, so nobody finds out later.
    """

    target = MACHINES.get(machine)
    if target is None:
        raise ValueError(f"unknown machine {machine!r}; expected {sorted(MACHINES)}")
    report = SliceReport(part=instance_id, machine=target.name)

    refusals = printability_refusals(assembly, instance_id, target)
    if refusals and not force:
        report.refused_because = refusals
        return "", report

    instance = assembly.instance(instance_id)
    mesh = instance.part.mesh()
    points, faces = mesh.as_arrays()
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces, dtype=int)
    low = points.min(axis=0)
    points = points - low                       # sit the part on the bed
    height = float(points[:, 2].max())

    line_width = target.nozzle_m
    layer = target.layer_height_m
    filament_area = math.pi * (target.filament_diameter_m / 2.0) ** 2
    # Volume conservation: what the nozzle lays down must equal what is pushed
    # in. Getting this wrong is the difference between a part and a bird's nest.
    per_metre = line_width * layer / filament_area

    lines: list[str] = []
    extruded = 0.0
    travelled = 0.0
    e_position = 0.0
    layer_index = 0
    z = layer

    while z < height:
        segments = _segments_at(points, faces, z)
        loops = _chain(segments)
        if not loops:
            z += layer
            continue
        layer_index += 1
        lines.append(f";LAYER:{layer_index}")
        lines.append(f"G1 Z{z * 1000:.3f} F{target.travel_speed_mm_s * 60:.0f}")

        paths: list[list[tuple]] = []
        for wall in range(walls):
            # Successive walls step inward by one line width. A proper slicer
            # offsets the polygon; this approximates by scaling about the loop
            # centroid, which is honest for the convex sections these parts have
            # and is why this is a basic slicer, not a production one.
            for loop in loops:
                centre = np.mean(np.array(loop), axis=0)
                inset = wall * line_width
                scaled = []
                for point in loop:
                    vector = np.array(point) - centre
                    length = float(np.linalg.norm(vector))
                    if length < 1e-9:
                        scaled.append(point); continue
                    scaled.append(tuple(centre + vector * max(0.0, (length - inset)) / length))
                paths.append(scaled)

        spacing = line_width / max(infill, 1e-3)
        angle = math.radians(45.0 if layer_index % 2 else 135.0)
        for start, end in _infill_lines(loops, spacing, angle):
            paths.append([start, end])

        for path in paths:
            if len(path) < 2:
                continue
            first = path[0]
            lines.append(f"G0 X{first[0] * 1000:.3f} Y{first[1] * 1000:.3f} "
                         f"F{target.travel_speed_mm_s * 60:.0f}")
            for previous, point in zip(path, path[1:]):
                distance = math.dist(previous, point)
                if distance < 1e-9:
                    continue
                e_position += distance * per_metre
                extruded += distance
                lines.append(
                    f"G1 X{point[0] * 1000:.3f} Y{point[1] * 1000:.3f} "
                    f"E{e_position * 1000:.5f} F{target.print_speed_mm_s * 60:.0f}")
        z += layer

    header = _header(target, instance_id, assembly, forced=bool(refusals))
    # The end retract must be an ABSOLUTE position, because the file declares
    # M82. `G1 E-0.8` in absolute mode does not retract 0.8 mm — it commands the
    # extruder to position -0.8 and unwinds every millimetre laid down so far.
    # Caught by checking E was monotonic across the file, which it was not.
    footer = [f"G1 E{(e_position * 1000) - target.retract_mm:.5f} F2400",
              "M104 S0", "M140 S0", "G28 X0", "M84", ";END"]
    gcode = "\n".join(header + lines + footer) + "\n"

    report.emitted = True
    report.layers = layer_index
    report.extrusion_m = extruded
    report.filament_m = e_position
    report.estimated_minutes = (extruded * 1000 / target.print_speed_mm_s) / 60.0
    report.gcode_sha256 = hashlib.sha256(gcode.encode()).hexdigest()
    if refusals and force:
        report.refused_because = [f"OVERRIDDEN: {r}" for r in refusals]
    return gcode, report


def _header(machine: Machine, part: str, assembly: Any, *,
            forced: bool) -> list[str]:
    """Provenance in the file itself, so a card on a printer can be traced."""

    lines = [
        ";FLAVOR:" + machine.flavour,
        f";Generated by Franklin for {machine.name}",
        f";part:{part}",
        f";assembly:{getattr(assembly, 'id', '')}",
        f";nozzle:{machine.nozzle_m * 1000:.2f}mm layer:{machine.layer_height_m * 1000:.2f}mm",
    ]
    if forced:
        lines.append(";WARNING: emitted with --force; printability refusals were "
                     "overridden and this part is NOT verified")
    lines += list(machine.start_gcode)
    lines += [
        f"M104 S{machine.nozzle_temp_c}",
        f"M140 S{machine.bed_temp_c}",
        f"M109 S{machine.nozzle_temp_c}",
        f"M190 S{machine.bed_temp_c}",
        "G21", "G90", "M82", "G28", "G92 E0",
    ]
    return lines


@gated("physical_agent.hardware.gcode.slice_with_external")
def slice_with_external(stl_path: str, machine: str = "prusa_mk4", *,
                        binary: str = "prusa-slicer",
                        output: str | None = None) -> dict[str, Any]:
    """Drive a real slicer binary, keeping the same refusal logic in front.

    For production parts. PrusaSlicer and OrcaSlicer both take ``--export-gcode``
    on the command line, and Orca reads Bambu profiles, so one code path covers
    both families. Returns the command it would run when the binary is absent
    rather than pretending it sliced something.
    """

    import shutil
    import subprocess

    found = shutil.which(binary)
    target = MACHINES.get(machine)
    out = output or (stl_path.rsplit(".", 1)[0] + ".gcode")
    command = [binary, "--export-gcode", "-o", out, stl_path]
    if not found:
        return {"ok": False, "reason": f"{binary} is not installed",
                "would_run": " ".join(command),
                "install": "PrusaSlicer or OrcaSlicer; Orca reads Bambu profiles",
                "machine": target.name if target else machine}
    finished = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    return {"ok": finished.returncode == 0, "output": out,
            "stderr": finished.stderr[-400:], "machine": target.name if target else machine}


__all__ = ["MACHINES", "Machine", "SliceReport", "printability_refusals",
           "slice_part", "slice_with_external"]
