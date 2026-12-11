"""Read the scene spatially, before moving anything.

Franklin already tells an agent when a placement is *wrong*: the interference
checker fires, the motion sweep reports a foul, the requirement fails with a
measured value. What it has not had is a way to ask where things **are** — and
the difference matters more than it sounds, because the two failure modes are
not symmetric. A checker that fires after the edit costs a round trip and an
undo. A checker that fires after several edits costs the reasoning that led to
them, because the agent no longer knows which step was the bad one.

Every geometric mistake this interface exists to prevent has the same shape:
knowing an object's size but not where its faces sit relative to something
else's.

* A round arm as wide as the flat one it replaced stands taller than it, so
  everything bolted to its top surface ends up inside it.
* A primitive centred on its own origin sits half under the floor when it is
  placed at z = 0.
* A mesh held in a body's local frame, drawn in a scene where that body has
  been moved, is offset from everything the user can see.
* A battery sized for endurance occupies the volume a payload was going to use.

None of those are hard problems. They are all the same easy problem — *where is
this face relative to that one* — asked at a moment when nobody was in a
position to answer it.

Fidelity, stated plainly: gaps here are measured between world-space axis-
aligned bounding boxes, not between surfaces. That makes a reported clearance a
**lower bound** on the true clearance, which is the useful direction to be wrong
in: if this says two parts are 5 mm apart, they are at least 5 mm apart. The
converse does not hold. Overlapping boxes mean *may touch*, and the question is
then handed to :mod:`physical_agent.hardware.analysis`, which samples the actual
solids. A box that contains a propeller is mostly empty air, so a swept rotor
will report boxes overlapping long before any blade is near anything.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

Vector3 = tuple[float, float, float]

#: Report neighbours at least this close, in metres. Wide enough to catch the
#: "nearly touching" cases that matter and narrow enough that a large assembly
#: does not return every pair.
DEFAULT_NEIGHBOUR_RANGE_M = 0.050


def _bounds(assembly: Any, instance: Any, placement: Any) -> tuple[Vector3, Vector3]:
    mesh = instance.part.mesh().transformed(placement)
    return mesh.bounds()


def _axis_gap(low_a: float, high_a: float, low_b: float, high_b: float) -> float:
    """Signed separation along one axis: positive is a gap, negative overlap."""

    if low_b > high_a:
        return low_b - high_a
    if low_a > high_b:
        return low_a - high_b
    return -min(high_a, high_b) + max(low_a, low_b)


def box_clearance(
    box_a: tuple[Vector3, Vector3], box_b: tuple[Vector3, Vector3]
) -> dict[str, Any]:
    """Signed clearance between two world-space boxes.

    Separated on any axis means separated, and the gap is the largest per-axis
    separation — that is the true box-to-box distance along the axis that
    actually parts them. Overlapping on every axis means the boxes intersect,
    and the reported figure is then the *smallest* per-axis overlap, which is
    the shortest push that would separate them again.
    """

    (low_a, high_a), (low_b, high_b) = box_a, box_b
    gaps = [
        _axis_gap(low_a[k], high_a[k], low_b[k], high_b[k]) for k in range(3)
    ]
    separated = max(gaps) > 0.0
    axis = (
        int(max(range(3), key=lambda k: gaps[k]))
        if separated
        else int(min(range(3), key=lambda k: gaps[k]))
    )
    return {
        "separated": separated,
        "gap_m": round(float(max(gaps) if separated else min(gaps)), 6),
        "axis": "xyz"[axis],
        "per_axis_gap_m": [round(float(value), 6) for value in gaps],
        "fidelity": "bounding_box_lower_bound",
    }


def describe_instance(
    assembly: Any, instance_id: str, *, ground_z_m: float = 0.0
) -> dict[str, Any]:
    """Where one instance is, in the world frame, with its faces named."""

    placements = assembly.solve()
    instance = next(
        item for item in assembly.instances if item.instance_id == instance_id
    )
    low, high = _bounds(assembly, instance, placements[instance_id])
    return {
        "instance_id": instance_id,
        "part_id": instance.part.id,
        "minimum_m": [round(float(v), 6) for v in low],
        "maximum_m": [round(float(v), 6) for v in high],
        "size_m": [round(float(high[k] - low[k]), 6) for k in range(3)],
        "centre_m": [round(float((high[k] + low[k]) / 2.0), 6) for k in range(3)],
        # Named because "the top face is at 127 mm" is the sentence that would
        # have prevented a tube being pushed through four motors.
        "top_m": round(float(high[2]), 6),
        "bottom_m": round(float(low[2]), 6),
        "ground_clearance_m": round(float(low[2] - ground_z_m), 6),
        "below_ground": bool(low[2] < ground_z_m - 1e-9),
        "frame": "world",
    }


def describe_scene(
    assembly: Any,
    *,
    ground_z_m: float = 0.0,
    neighbour_range_m: float = DEFAULT_NEIGHBOUR_RANGE_M,
) -> dict[str, Any]:
    """A spatial digest of the whole assembly, in one frame.

    Three things it reports that no existing view does:

    * every instance's extents *in the world frame*, so a local-frame mistake
      shows up as a number rather than as a brush landing in the wrong place;
    * what sits below the ground plane, which is how a part centred on its own
      origin announces that it was placed at z = 0 by mistake;
    * signed gaps to near neighbours, so "nearly touching" is visible before it
      becomes "interfering".
    """

    placements = assembly.solve()
    boxes: dict[str, tuple[Vector3, Vector3]] = {}
    entries: list[dict[str, Any]] = []
    for instance in assembly.instances:
        low, high = _bounds(assembly, instance, placements[instance.instance_id])
        boxes[instance.instance_id] = (low, high)
        entries.append(
            {
                "instance_id": instance.instance_id,
                "part_id": instance.part.id,
                "minimum_m": [round(float(v), 6) for v in low],
                "maximum_m": [round(float(v), 6) for v in high],
                "size_m": [round(float(high[k] - low[k]), 6) for k in range(3)],
                "top_m": round(float(high[2]), 6),
                "bottom_m": round(float(low[2]), 6),
                "ground_clearance_m": round(float(low[2] - ground_z_m), 6),
            }
        )

    underground = sorted(
        item["instance_id"] for item in entries
        if item["bottom_m"] < ground_z_m - 1e-9
    )

    neighbours: list[dict[str, Any]] = []
    identifiers = sorted(boxes)
    for index, first in enumerate(identifiers):
        for second in identifiers[index + 1:]:
            clearance = box_clearance(boxes[first], boxes[second])
            if clearance["separated"] and clearance["gap_m"] > neighbour_range_m:
                continue
            neighbours.append({"a": first, "b": second, **clearance})
    neighbours.sort(key=lambda item: item["gap_m"])

    # Vertical stack: what is above what, which is the question a mounting
    # datum actually is.
    stack = sorted(entries, key=lambda item: item["bottom_m"])

    lows = [item["minimum_m"] for item in entries]
    highs = [item["maximum_m"] for item in entries]
    envelope = None
    if entries:
        envelope = {
            "minimum_m": [round(min(v[k] for v in lows), 6) for k in range(3)],
            "maximum_m": [round(max(v[k] for v in highs), 6) for k in range(3)],
        }

    return {
        "schema": "franklin.spatial_scene.v1",
        "frame": "world",
        "ground_z_m": ground_z_m,
        "instance_count": len(entries),
        "envelope_m": envelope,
        "instances": entries,
        "vertical_stack": [
            {
                "instance_id": item["instance_id"],
                "bottom_m": item["bottom_m"],
                "top_m": item["top_m"],
            }
            for item in stack
        ],
        "below_ground": underground,
        "touching_or_near": neighbours,
        "neighbour_range_m": neighbour_range_m,
        "fidelity": "bounding_box_lower_bound",
        "does_not_know": [
            "surface-to-surface distance; gaps are between bounding boxes and "
            "are therefore a lower bound on true clearance",
            "whether overlapping boxes actually intersect — ask "
            "check_design_collisions, which samples the solids",
            "anything about a swept or moving part; this is one static pose",
        ],
    }


@gated("physical_agent.hardware.spatial.probe_placement")
def probe_placement(
    assembly: Any,
    part: Any,
    position_m: Vector3,
    *,
    ground_z_m: float = 0.0,
    neighbour_range_m: float = DEFAULT_NEIGHBOUR_RANGE_M,
) -> dict[str, Any]:
    """What *would* happen if this part were placed here. Mutates nothing.

    The point is the tense. Every other way to find out whether a placement
    works involves making it and reading the complaint, which means an edit, a
    verifier run and an undo for each candidate position — and an undo that an
    agent has to remember to perform. A probe costs one call and leaves the
    design exactly as it was, so trying six positions is cheap enough to
    actually do rather than guess between.
    """

    from .solids import Transform

    placements = assembly.solve()
    local = part.mesh().transformed(
        Transform(position_m=tuple(float(v) for v in position_m))
    )
    low, high = local.bounds()

    conflicts: list[dict[str, Any]] = []
    near: list[dict[str, Any]] = []
    for instance in assembly.instances:
        other = _bounds(assembly, instance, placements[instance.instance_id])
        clearance = box_clearance((low, high), other)
        record = {"instance_id": instance.instance_id, **clearance}
        if not clearance["separated"]:
            conflicts.append(record)
        elif clearance["gap_m"] <= neighbour_range_m:
            near.append(record)
    conflicts.sort(key=lambda item: item["gap_m"])
    near.sort(key=lambda item: item["gap_m"])

    return {
        "schema": "franklin.spatial_probe.v1",
        "position_m": [float(v) for v in position_m],
        "minimum_m": [round(float(v), 6) for v in low],
        "maximum_m": [round(float(v), 6) for v in high],
        "size_m": [round(float(high[k] - low[k]), 6) for k in range(3)],
        "ground_clearance_m": round(float(low[2] - ground_z_m), 6),
        "below_ground": bool(low[2] < ground_z_m - 1e-9),
        # A box that would sit on the ground rather than through it. Offered
        # because "centred on its own origin" is the single most common reason
        # a placement is wrong, and the correction is arithmetic nobody should
        # have to do twice.
        "rests_on_ground_position_m": [
            round(float(position_m[0]), 6),
            round(float(position_m[1]), 6),
            round(float(position_m[2] + (ground_z_m - low[2])), 6),
        ],
        "would_conflict_with": conflicts,
        "would_sit_near": near,
        "clear": not conflicts,
        "mutated": False,
        "fidelity": "bounding_box_lower_bound",
    }
