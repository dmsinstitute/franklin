"""Parametric assembly synthesis: geometry generated from the design decisions.

Franklin already has the geometry kernel, the catalogue and the mate solver.
What was missing is the layer that drives them *from the project* — so that
changing the selected motor regenerates the mount, the fasteners and the
clearances without anyone rebuilding the model by hand.

That is the whole value proposition here, and it is why the module holds
*intent* rather than coordinates. A motor mount is not "a plate with four holes
at ±15.5 mm"; it is "a plate carrying this motor's bolt circle, thick enough for
the screws to engage, with clearance for the pilot boss". Stated that way it
regenerates; stated as coordinates it becomes stale the moment the motor
changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .model import Part, Project, Provenance, new_id

#: Printed-hole shrinkage. A hole modelled at nominal comes out this much
#: undersize on a typical FDM machine, so every bore is compensated here rather
#: than by whoever is holding the reamer.
PRINT_HOLE_COMPENSATION_M = 1.5e-4

#: Minimum wall for a load-bearing printed feature at 0.4 mm nozzle.
MINIMUM_WALL_M = 0.0016

#: Screw engagement in plastic, as a multiple of thread diameter. Below three
#: the threads strip before the screw reaches proof load.
ENGAGEMENT_RATIO = 3.0


@dataclass
class Feature:
    """One generated geometric feature, and the rule that produced it."""

    kind: str
    parameters: dict[str, float] = field(default_factory=dict)
    driven_by: list[str] = field(default_factory=list)
    rationale: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "parameters": self.parameters,
                "driven_by": self.driven_by, "rationale": self.rationale}


@dataclass
class GeneratedPart:
    """A part whose geometry is derived, with the derivation kept."""

    name: str
    kind: str
    features: list[Feature] = field(default_factory=list)
    #: Ids of the project parts whose attributes drove this geometry. Changing
    #: one of them is what makes this part need regenerating.
    driven_by: list[str] = field(default_factory=list)
    bounding_box_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass_kg: float = 0.0
    material: str = "PETG"
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind,
            "features": [f.as_dict() for f in self.features],
            "driven_by": self.driven_by,
            "bounding_box_m": list(self.bounding_box_m),
            "mass_kg": self.mass_kg, "material": self.material,
            "warnings": self.warnings,
        }


def motor_mount(project: Project, motor_id: str, *,
                material_density: float = 1270.0,
                screw_diameter_m: float = 0.003) -> GeneratedPart:
    """A plate carrying a motor's bolt pattern, sized from the motor itself.

    Every dimension traces to a motor attribute, so replacing the motor
    regenerates the plate. The thickness comes from the screw engagement rule
    rather than from a habit: three diameters of thread in plastic is what
    holds, and a 3 mm plate with an M4 screw strips.
    """

    motor = project.part(motor_id)
    flange = motor.attributes.get("flange_size_m", 0.042)
    bolt_circle = motor.attributes.get("bolt_circle_m", 0.031)
    shaft = motor.attributes.get("shaft_diameter_m", 0.005)

    thickness = max(screw_diameter_m * ENGAGEMENT_RATIO, 0.006)
    plate = flange + 2 * MINIMUM_WALL_M * 3
    pilot = shaft + 0.004  # clearance for the boss around the shaft

    features = [
        Feature("plate", {"width_m": plate, "height_m": plate,
                          "thickness_m": thickness},
                driven_by=[motor_id],
                rationale=(f"the motor flange is {flange * 1000:.1f} mm; the "
                           "plate carries it with a wall each side")),
        Feature("bolt_pattern", {"circle_m": bolt_circle, "count": 4.0,
                                 "hole_m": screw_diameter_m + 0.0004
                                 + PRINT_HOLE_COMPENSATION_M},
                driven_by=[motor_id],
                rationale=(f"the NEMA bolt circle is {bolt_circle * 1000:.1f} "
                           "mm; holes are clearance plus print compensation")),
        Feature("pilot_bore", {"diameter_m": pilot + PRINT_HOLE_COMPENSATION_M},
                driven_by=[motor_id],
                rationale=("clears the shaft boss; a printed bore comes out "
                           f"{PRINT_HOLE_COMPENSATION_M * 1000:.2f} mm "
                           "undersize so it is modelled oversize")),
    ]

    volume = plate * plate * thickness * 0.55  # ribbed, not solid
    warnings = []
    if thickness < screw_diameter_m * ENGAGEMENT_RATIO:
        warnings.append(
            f"{thickness * 1000:.1f} mm gives less than {ENGAGEMENT_RATIO:g} "
            "diameters of thread engagement; the screws will strip before "
            "reaching proof load")

    return GeneratedPart(
        name=f"{motor.name}_mount", kind="printed", features=features,
        driven_by=[motor_id],
        bounding_box_m=(plate, plate, thickness),
        mass_kg=volume * material_density, warnings=warnings)


def link(project: Project, *, name: str, length_m: float, section_m: float,
         wall_m: float = 0.003, segments: int = 1,
         material_density: float = 1270.0) -> GeneratedPart:
    """A hollow structural link, optionally split into printable segments."""

    segment_length = length_m / segments
    features = [
        Feature("hollow_box", {"length_m": segment_length,
                               "width_m": section_m, "height_m": section_m,
                               "wall_m": wall_m},
                rationale=("hollow because bending stiffness goes as the cube "
                           "of depth and mass goes as the area — a solid "
                           "section is almost all dead weight")),
    ]
    if segments > 1:
        features.append(Feature(
            "lap_joint", {"count": float(segments - 1),
                          "overlap_m": section_m * 1.5,
                          "screws": 4.0},
            rationale=("the link exceeds the build volume; the overlap is "
                       "1.5x the section so the joint is stiffer in bending "
                       "than the tube it joins")))

    area = section_m ** 2 - max(0.0, section_m - 2 * wall_m) ** 2
    mass = area * length_m * material_density * 1.15

    warnings = []
    if wall_m < MINIMUM_WALL_M:
        warnings.append(f"{wall_m * 1000:.1f} mm wall is below the "
                        f"{MINIMUM_WALL_M * 1000:.1f} mm a 0.4 mm nozzle "
                        "reliably produces")
    if segment_length > 0.220:
        warnings.append(f"a {segment_length * 1000:.0f} mm segment still "
                        "exceeds a 220 mm build volume")

    return GeneratedPart(
        name=name, kind="printed", features=features,
        bounding_box_m=(segment_length, section_m, section_m),
        mass_kg=mass, warnings=warnings)


def bearing_housing(project: Project, bearing_id: str, *,
                    wall_m: float = 0.004) -> GeneratedPart:
    """A printed housing for a bearing, with the press fit compensated."""

    bearing = project.part(bearing_id)
    outer = bearing.attributes.get("outer_diameter_m", 0.022)
    width = bearing.attributes.get("width_m", 0.007)

    bore = outer + PRINT_HOLE_COMPENSATION_M
    features = [
        Feature("bore", {"diameter_m": bore, "depth_m": width},
                driven_by=[bearing_id],
                rationale=(f"the bearing is {outer * 1000:.1f} mm; the bore is "
                           "modelled oversize by the print compensation so the "
                           "printed result is a light press")),
        Feature("shoulder", {"diameter_m": outer - 0.003, "depth_m": 0.0015},
                driven_by=[bearing_id],
                rationale="locates the outer race axially without touching "
                          "the inner"),
        Feature("boss", {"outer_m": outer + 2 * wall_m, "height_m": width
                         + 0.0015},
                driven_by=[bearing_id],
                rationale=f"{wall_m * 1000:.0f} mm of wall around the bore "
                          "carries the radial load into the link"),
    ]
    return GeneratedPart(
        name=f"{bearing.name}_housing", kind="printed", features=features,
        driven_by=[bearing_id],
        bounding_box_m=(outer + 2 * wall_m, outer + 2 * wall_m,
                        width + 0.0015),
        mass_kg=math.pi * ((outer / 2 + wall_m) ** 2 - (outer / 2) ** 2)
        * width * 1270.0 * 1.2)


def synthesise(project: Project, context: dict[str, Any]) -> dict[str, Any]:
    """Generate every derived part from the current selections.

    Regenerating is the normal case, not an exception: whenever a driving part
    changes the geometry that depended on it is rebuilt, and the parts that did
    not depend on it are left alone.
    """

    generated: list[GeneratedPart] = []

    if context.get("motor"):
        generated.append(motor_mount(project, context["motor"]))
    if context.get("bearing"):
        generated.append(bearing_housing(project, context["bearing"]))

    for identifier in context.get("links", []):
        part = project.part(identifier)
        generated.append(link(
            project, name=part.name,
            length_m=part.attributes.get("length_m", 0.25),
            section_m=part.attributes.get("section_width_m", 0.030),
            wall_m=part.attributes.get("wall_m", 0.003),
            segments=int(part.attributes.get("segments", 1))))

    created = []
    for item in generated:
        existing = next((p for p in project.parts if p.name == item.name
                         and p.kind == "printed"), None)
        if existing is not None:
            existing.mass_kg = item.mass_kg
            existing.attributes["max_part_extent_m"] = max(item.bounding_box_m)
            existing.geometry_ref = f"synthesised:{item.kind}"
            continue
        part = Part(
            id=new_id("part"), name=item.name, kind="printed",
            material=item.material, mass_kg=item.mass_kg,
            attributes={
                "max_part_extent_m": max(item.bounding_box_m),
                "length_m": item.bounding_box_m[0],
                "section_width_m": item.bounding_box_m[1],
                "section_height_m": item.bounding_box_m[2],
                "max_overhang_deg": 40.0,
            },
            geometry_ref=f"synthesised:{item.kind}",
            provenance=Provenance(source="parametric synthesis",
                                  confidence="assumed"),
            note="; ".join(f.rationale for f in item.features)[:400])
        project.add(part)
        created.append(part.id)

    if created:
        project.revise(f"synthesised {len(created)} derived part(s)",
                       created=created)

    warnings = [{"part": g.name, "warnings": g.warnings}
                for g in generated if g.warnings]
    return {
        "schema": "franklin.synthesis.v1",
        "ok": not warnings,
        "generated": [g.as_dict() for g in generated],
        "created": created,
        "warnings": warnings,
        "dependency": {g.name: g.driven_by for g in generated if g.driven_by},
        "verdict": (
            f"{len(generated)} part(s) generated from the current selections"
            + (f"; {len(warnings)} carry manufacturing warnings"
               if warnings else "")),
        "note": ("every dimension traces to a selected component's attributes, "
                 "so replacing that component regenerates this geometry rather "
                 "than invalidating it"),
    }
