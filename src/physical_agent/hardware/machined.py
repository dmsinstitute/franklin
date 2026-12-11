"""Parts with real shape, not primitives that look like them.

This is the ceiling everything else sat under. A catalogue bearing is three
concentric tubes: its bore is open — that much the primitives got right — but
its *mass* comes from Monte Carlo over that approximation and reads 15% under
the true annulus, and there is no B-rep to export, section or machine from. A
link was a plain box, so a joint could only be placed where the box's face
centre happened to be — which is why the sample arm's shoulder pivoted about
the middle of its own upper arm and sized out at a meaningless 20x margin.

Every downstream number inherited that. Mass and inertia sampled the
approximation; contact used it; clearance measured it; the renderer drew it.
No amount of shading fixes a part that is the wrong shape.

These builders go through ``features.build_part_design`` — sketches and real
OpenCascade booleans — so the result is a B-rep with an actual hole through it.
Two things follow immediately and neither is cosmetic:

* **Mass and inertia become exact.** ``massprops.part_mass_properties`` uses the
  closed-form tetrahedron integral on a closed mesh, so a bored part weighs what
  it weighs instead of what a Monte Carlo sample of its envelope suggested.
* **Joints go where the geometry says.** A link's pivots are bores at stated
  centres, so ``pivot_a``/``pivot_b`` are real features rather than the middle
  of a face — which is the difference between a link that carries its load and
  one that balances on its own centre of mass.

Requires a CAD backend. Without one these raise rather than falling back to
primitives, because a bearing whose bore is decorative is the bug this module
exists to remove.
"""

from __future__ import annotations

import math
from typing import Any

from .catalogue import BEARINGS, CatalogPart, Port
from .features import Feature, PartDesign, build_part_design
from .sketch import Sketch, circle, rounded_rectangle
from .solids import Transform


class CadRequired(RuntimeError):
    """Raised when real geometry was asked for and no kernel is available."""


def _built(design: PartDesign, *, decompose: bool = True) -> tuple[CatalogPart, Any]:
    part, report = build_part_design(design)
    if part is None:
        raise CadRequired(
            f"{design.id!r} needs a CAD backend to build its real geometry: "
            f"{report.failure}"
        )
    if decompose:
        # Replace the envelope box with convex pieces that keep the holes.
        # Without this the part has a real bore in its B-rep and collides as a
        # block, so a shaft cannot pass through the hole it was modelled with.
        from .collision import collision_solids_for_design

        try:
            solids, decomposition = collision_solids_for_design(design)
        except (ValueError, KeyError) as exc:
            part.parameters["collision_detail"] = f"not decomposed: {exc}"
        else:
            if solids:
                part.solids = solids
                part.parameters.update(
                    {
                        "collision_kind": "convex_boxes",
                        "collision_status": "decomposed",
                        "collision_box_count": decomposition.box_count,
                        "collision_area_error": decomposition.area_error,
                        "collision_detail": decomposition.detail,
                    }
                )
    return part, report


def machined_link(
    length_m: float = 0.200,
    *,
    bore_m: float = 0.008,
    width_m: float = 0.030,
    thickness_m: float = 0.010,
    part_id: str | None = None,
) -> CatalogPart:
    """A structural link: a waisted bar with a real bore at each end.

    The bores are the joint locations, at ``+/- length/2``. That is the whole
    point — a box has no such feature, so a joint mated to one lands at the
    centre of a face and the link pivots about its own middle.
    """

    for name, value in (
        ("length_m", length_m), ("bore_m", bore_m),
        ("width_m", width_m), ("thickness_m", thickness_m),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if bore_m >= width_m:
        raise ValueError(
            f"a {bore_m * 1000:.0f} mm bore does not fit across a "
            f"{width_m * 1000:.0f} mm link"
        )

    half = length_m / 2.0
    outline = rounded_rectangle(
        length_m + width_m, width_m, width_m / 2.0
    )
    design = PartDesign(
        id=part_id or f"link_{int(round(length_m * 1000))}mm",
        name=f"Machined link, {length_m * 1000:.0f} mm centres",
        material="6061-T6 aluminium",
        sketches=[
            Sketch(id="body", outer=outline),
            # Waist: material removed between the bosses, which is what makes
            # this a link rather than a bar.
            Sketch(
                id="waist",
                outer=rounded_rectangle(
                    max(length_m - width_m, width_m * 0.4),
                    width_m * 0.42,
                    width_m * 0.2,
                ),
            ),
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="body", depth_m=thickness_m),
            Feature(
                id="lighten", kind="pocket", sketch="waist",
                depth_m=thickness_m * 0.45,
            ),
            Feature(
                id="pivots", kind="hole",
                holes=[
                    {"diameter_m": bore_m, "x_m": -half, "y_m": 0.0,
                     "designation": f"{bore_m * 1000:.0f} mm"},
                    {"diameter_m": bore_m, "x_m": half, "y_m": 0.0,
                     "designation": f"{bore_m * 1000:.0f} mm"},
                ],
            ),
        ],
    )
    part, _ = _built(design)

    # The holes became ports; name them for what they are on a link.
    part.ports = [
        Port(
            id="pivot_a", kind="bore",
            transform=Transform(position_m=(-half, 0.0, thickness_m / 2.0)),
            designation=f"{bore_m * 1000:.0f} mm",
            parameters={"diameter_m": bore_m},
        ),
        Port(
            id="pivot_b", kind="bore",
            transform=Transform(position_m=(half, 0.0, thickness_m / 2.0)),
            designation=f"{bore_m * 1000:.0f} mm",
            parameters={"diameter_m": bore_m},
        ),
        # A link has faces as well as holes. Exposing only the pivots meant
        # nothing could be seated flat against it -- a bearing housing bolted
        # to the side of an arm segment was an incompatible mate, which is the
        # ordinary way of attaching the next joint.
        Port(
            id="face_top", kind="face",
            transform=Transform(position_m=(0.0, 0.0, thickness_m)),
            designation="link face",
        ),
        Port(
            id="face_bottom", kind="face",
            transform=Transform(position_m=(0.0, 0.0, 0.0),
                                rotation_euler_xyz_rad=(math.pi, 0.0, 0.0)),
            designation="link face",
        ),
        Port(
            id="face_b", kind="face",
            transform=Transform(position_m=(half, 0.0, thickness_m),
                                rotation_euler_xyz_rad=(0.0, 0.0, 0.0)),
            designation="link face at pivot B",
        ),
    ]
    part.parameters.update(
        {
            "builder": "machined_link", "length_m": length_m,
            "bore_m": bore_m, "width_m": width_m, "thickness_m": thickness_m,
            "geometry": "brep",
        }
    )
    part.standard = (
        f"machined link, {length_m * 1000:.0f} mm between "
        f"{bore_m * 1000:.0f} mm bores"
    )
    return part


def bored_bearing(
    designation: str = "6001-2RS", *, part_id: str | None = None
) -> CatalogPart:
    """A bearing with a bore that is actually a hole.

    The catalogue version is three concentric tubes. Its bore is open, but its
    volume is sampled rather than integrated and comes out 15% under the true
    annulus. This is an annulus cut from a cylinder: the bore is a modelled
    feature, the mass is exact, and there is a B-rep to export.
    """

    if designation not in BEARINGS:
        raise ValueError(
            f"unknown bearing {designation!r}; expected {sorted(BEARINGS)}"
        )
    spec = BEARINGS[designation]
    design = PartDesign(
        id=part_id or f"bearing_brep_{designation.split('-')[0]}",
        name=f"Ball bearing {designation}",
        material="bearing steel",
        sketches=[
            Sketch(
                id="ring",
                outer=circle(spec["outer"] / 2.0),
                inner=[circle(spec["bore"] / 2.0)],
            )
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="ring", depth_m=spec["width"]),
        ],
    )
    part, _ = _built(design)
    half = spec["width"] / 2.0
    part.ports = [
        Port(
            id="bore", kind="bore",
            designation=f"{spec['bore'] * 1000:.0f} mm",
            parameters={"diameter_m": spec["bore"]},
        ),
        Port(id="face_a", kind="face",
             transform=Transform(position_m=(0.0, 0.0, half))),
        Port(id="face_b", kind="face",
             transform=Transform(position_m=(0.0, 0.0, -half),
                                 rotation_euler_xyz_rad=(math.pi, 0.0, 0.0))),
    ]
    part.category = "bearing"
    part.standard = (
        f"{designation} deep-groove, {spec['bore'] * 1000:.0f} x "
        f"{spec['outer'] * 1000:.0f} x {spec['width'] * 1000:.0f} mm"
    )
    part.parameters.update(
        {"builder": "bored_bearing", "designation": designation,
         "geometry": "brep", **spec}
    )
    return part


#: Real-geometry replacements for primitive catalogue builders. Registered
#: separately rather than overwriting them: a design that wants the cheap
#: approximation can still have it, and the two can be compared, which is how
#: the difference gets measured instead of asserted.
MACHINED: dict[str, Any] = {
    "machined_link": machined_link,
    "bored_bearing": bored_bearing,
}


__all__ = ["MACHINED", "CadRequired", "bored_bearing", "machined_link"]
