"""Turn a design into what a workshop actually needs.

A merged STL of a whole assembly is useless for making anything: you cannot
print a desk. What a build needs is a cut list for the stock, one mesh per
printed part, a fastener schedule, and the hole positions to drill — each keyed
back to the instance it came from so a part on the bench can be traced to a part
in the model.

Nothing here is a CAM system. There are no toolpaths, no feeds and speeds, no
kerf compensation, and no tolerancing beyond the nominal geometry.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .massprops import compute_mass_properties

#: Stock lengths a cut list is planned against, in metres.
STOCK_LENGTHS_M = (0.250, 0.500, 1.000, 2.000, 3.000)

#: Saw kerf allowed between cuts.
KERF_M = 0.003


class CutItem(BaseModel):
    """One length of stock to cut."""

    model_config = ConfigDict(extra="forbid")

    profile: str
    material: str
    length_m: float
    quantity: int
    instances: list[str] = Field(default_factory=list)

    @property
    def total_length_m(self) -> float:
        return self.length_m * self.quantity


class StockPlan(BaseModel):
    """How many sticks of stock the cut list consumes."""

    model_config = ConfigDict(extra="forbid")

    profile: str
    stock_length_m: float
    sticks_required: int
    cuts_per_stick: list[list[float]] = Field(default_factory=list)
    offcut_m: float
    utilisation: float


class PrintItem(BaseModel):
    """One printed part written out for the slicer."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    quantity: int
    instances: list[str] = Field(default_factory=list)
    material: str
    file: str
    sha256: str
    triangle_count: int
    bounding_box_m: list[float]
    estimated_mass_kg: float


class HoleItem(BaseModel):
    """A fastener location, in the frame of the part being drilled."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    designation: str
    position_m: list[float]
    axis: list[float]


class FabricationPackage(BaseModel):
    """Everything needed to make the design, plus what is deliberately absent."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    assembly_id: str
    name: str
    cut_list: list[CutItem] = Field(default_factory=list)
    stock_plan: list[StockPlan] = Field(default_factory=list)
    printed_parts: list[PrintItem] = Field(default_factory=list)
    purchased_parts: list[dict[str, Any]] = Field(default_factory=list)
    imported_parts: list[dict[str, Any]] = Field(default_factory=list)
    holes: list[HoleItem] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["summary"] = {
            "cut_pieces": sum(item.quantity for item in self.cut_list),
            "cut_length_m": round(
                sum(item.total_length_m for item in self.cut_list), 4
            ),
            "sticks_required": sum(
                item.sticks_required for item in self.stock_plan
            ),
            "printed_parts": sum(item.quantity for item in self.printed_parts),
            "purchased_lines": len(self.purchased_parts),
            "imported_parts": sum(
                int(item["quantity"]) for item in self.imported_parts
            ),
            "holes": len(self.holes),
        }
        payload["not_included"] = [
            "toolpaths, feeds and speeds",
            "kerf compensation beyond the stated allowance",
            "tolerances and fits",
            "surface finish and deburring",
            "vendor, price, and availability",
            "true B-rep sectioning (DXF uses XY AABB footprints)",
        ]
        payload["human_review_status"] = "required"
        return payload

    def to_markdown(self) -> str:
        lines = [f"# {self.name} — fabrication package", ""]
        summary = self.as_dict()["summary"]
        lines += [
            f"{summary['cut_pieces']} cut pieces "
            f"({summary['cut_length_m']:.3f} m), "
            f"{summary['sticks_required']} sticks of stock, "
            f"{summary['printed_parts']} printed parts, "
            f"{summary['holes']} holes.",
            "",
        ]
        if self.cut_list:
            lines += ["## Cut list", "",
                      "| Qty | Length (mm) | Profile | Material |",
                      "| ---: | ---: | --- | --- |"]
            lines += [
                f"| {item.quantity} | {item.length_m * 1000:.1f} | "
                f"{item.profile} | {item.material} |"
                for item in self.cut_list
            ]
            lines.append("")
        if self.stock_plan:
            lines += ["## Stock", "",
                      "| Profile | Stock (m) | Sticks | Utilisation |",
                      "| --- | ---: | ---: | ---: |"]
            lines += [
                f"| {item.profile} | {item.stock_length_m:.2f} | "
                f"{item.sticks_required} | {item.utilisation * 100:.0f}% |"
                for item in self.stock_plan
            ]
            lines.append("")
        if self.printed_parts:
            lines += ["## Printed parts", "",
                      "| Qty | Part | Material | File | Mass (g) |",
                      "| ---: | --- | --- | --- | ---: |"]
            lines += [
                f"| {item.quantity} | {item.part_id} | {item.material} | "
                f"`{item.file}` | {item.estimated_mass_kg * 1000:.1f} |"
                for item in self.printed_parts
            ]
            lines.append("")
        if self.imported_parts:
            lines += ["## Imported CAD", "",
                      "| Qty | Part | STEP | STL | Tris |",
                      "| ---: | --- | --- | --- | ---: |"]
            lines += [
                f"| {item['quantity']} | {item['part_id']} | "
                f"`{item.get('step_file', '')}` | "
                f"`{item.get('stl_file', '')}` | "
                f"{item.get('triangle_count', 0)} |"
                for item in self.imported_parts
            ]
            lines.append("")
        if self.purchased_parts:
            lines += ["## Purchased", "",
                      "| Qty | Part | Standard |", "| ---: | --- | --- |"]
            lines += [
                f"| {item['quantity']} | {item['name']} | {item['standard']} |"
                for item in self.purchased_parts
            ]
            lines.append("")
        lines += [
            "---", "",
            "No toolpaths, tolerances, or finishes are specified, and no "
            "vendor or price is asserted. Nothing here has been built.", "",
        ]
        return "\n".join(lines)


def _pack(lengths: list[float], stock: float) -> list[list[float]]:
    """First-fit-decreasing bin packing of cuts into sticks of stock."""

    remaining = sorted(lengths, reverse=True)
    sticks: list[list[float]] = []
    for piece in remaining:
        for stick in sticks:
            if sum(stick) + KERF_M * len(stick) + piece <= stock:
                stick.append(piece)
                break
        else:
            sticks.append([piece])
    return sticks


@gated("fabrication.build_fabrication_package")
def build_fabrication_package(
    assembly: Assembly, *, samples: int = 20_000
) -> FabricationPackage:
    """Derive the cut list, printed parts, purchases, and hole schedule."""

    placements = assembly.solve()
    cuts: dict[tuple[str, str, float], list[str]] = defaultdict(list)
    printed: dict[str, list[str]] = defaultdict(list)
    purchased: dict[str, dict[str, Any]] = {}
    imported: dict[str, dict[str, Any]] = {}
    holes: list[HoleItem] = []
    parts_by_id: dict[str, Any] = {}

    for instance in assembly.instances:
        part = instance.part
        parts_by_id.setdefault(part.id, part)
        if part.category == "structure" and "length_m" in part.parameters:
            key = (
                str(part.parameters.get("profile", "stock")),
                part.material,
                round(float(part.parameters["length_m"]), 6),
            )
            cuts[key].append(instance.instance_id)
        elif part.category in {"printed", "custom"} or str(
            (part.parameters or {}).get("procurement") or ""
        ) == "fabricate":
            printed[part.id].append(instance.instance_id)
        elif part.category == "imported" or part.standard == "step_import":
            mesh = part.mesh()
            entry = imported.setdefault(
                part.id,
                {
                    "part_id": part.id,
                    "name": part.name,
                    "standard": part.standard,
                    "quantity": 0,
                    "source_path": part.parameters.get("source_path"),
                    "source_sha256": part.parameters.get("source_sha256"),
                    "step_file": f"cad/{part.id}.step",
                    "stl_file": f"cad/{part.id}.stl",
                    "triangle_count": mesh.triangle_count,
                    "stl_sha256": hashlib.sha256(
                        mesh.to_stl_binary()
                    ).hexdigest(),
                },
            )
            entry["quantity"] += 1
        else:
            entry = purchased.setdefault(
                part.id,
                {
                    "part_id": part.id,
                    "name": part.name,
                    "standard": part.standard,
                    "material": part.material,
                    "quantity": 0,
                    "sourcing": {
                        "status": "unsourced",
                        "note": "standard designation only",
                    },
                },
            )
            entry["quantity"] += 1

        # Fastener locations, expressed in world coordinates so a hole can be
        # transferred to the part it lands on.
        world = placements[instance.instance_id]
        for port in part.ports:
            if port.kind not in {"clearance_hole", "tapped_hole"}:
                continue
            matrix = world.compose(port.transform).matrix
            holes.append(
                HoleItem(
                    instance_id=instance.instance_id,
                    part_id=part.id,
                    designation=port.designation or "unspecified",
                    position_m=[round(float(v), 6) for v in matrix[:3, 3]],
                    axis=[round(float(v), 4) for v in matrix[:3, 2]],
                )
            )

    cut_list = [
        CutItem(
            profile=profile,
            material=material,
            length_m=length,
            quantity=len(instances),
            instances=sorted(instances),
        )
        for (profile, material, length), instances in sorted(cuts.items())
    ]

    stock_plan: list[StockPlan] = []
    by_profile: dict[str, list[float]] = defaultdict(list)
    for item in cut_list:
        by_profile[item.profile].extend([item.length_m] * item.quantity)
    for profile, lengths in sorted(by_profile.items()):
        longest = max(lengths)
        stock = next(
            (value for value in STOCK_LENGTHS_M if value >= longest), longest
        )
        sticks = _pack(lengths, stock)
        used = sum(sum(stick) for stick in sticks)
        capacity = stock * len(sticks)
        stock_plan.append(
            StockPlan(
                profile=profile,
                stock_length_m=stock,
                sticks_required=len(sticks),
                cuts_per_stick=[
                    [round(value, 4) for value in stick] for stick in sticks
                ],
                offcut_m=round(capacity - used, 4),
                utilisation=round(used / capacity, 4) if capacity else 0.0,
            )
        )

    printed_items: list[PrintItem] = []
    for part_id, instances in sorted(printed.items()):
        part = parts_by_id[part_id]
        mesh = part.mesh()
        low, high = mesh.bounds()
        properties = compute_mass_properties(
            part.solids, fallback_material=part.material, samples=samples
        )
        printed_items.append(
            PrintItem(
                part_id=part_id,
                quantity=len(instances),
                instances=sorted(instances),
                material=part.material,
                file=f"print/{part_id}.stl",
                sha256=hashlib.sha256(mesh.to_stl_binary()).hexdigest(),
                triangle_count=mesh.triangle_count,
                bounding_box_m=[
                    round(hi - lo, 5) for lo, hi in zip(low, high, strict=True)
                ],
                estimated_mass_kg=round(properties.mass_kg, 5),
            )
        )

    return FabricationPackage(
        assembly_id=assembly.id,
        name=assembly.name,
        cut_list=cut_list,
        stock_plan=stock_plan,
        printed_parts=printed_items,
        purchased_parts=sorted(
            purchased.values(), key=lambda item: item["part_id"]
        ),
        imported_parts=sorted(
            imported.values(), key=lambda item: item["part_id"]
        ),
        holes=sorted(holes, key=lambda item: item.instance_id),
    )


@gated("fabrication.write_fabrication_package")
def write_fabrication_package(
    assembly: Assembly, output_dir: str | Path, *, samples: int = 20_000
) -> dict[str, Any]:
    """Write the package plus STLs, imported CAD copies, and a DXF profile."""

    from .cad_export import export_assembly_dxf

    package = build_fabrication_package(assembly, samples=samples)
    root = Path(output_dir)
    (root / "print").mkdir(parents=True, exist_ok=True)
    (root / "cad").mkdir(parents=True, exist_ok=True)

    parts = {item.part.id: item.part for item in assembly.instances}
    files: dict[str, str] = {}
    for item in package.printed_parts:
        target = root / item.file
        target.write_bytes(parts[item.part_id].mesh().to_stl_binary())
        files[item.file] = item.sha256

    for item in package.imported_parts:
        part = parts[item["part_id"]]
        stl_target = root / item["stl_file"]
        stl_bytes = part.mesh().to_stl_binary()
        stl_target.write_bytes(stl_bytes)
        files[item["stl_file"]] = hashlib.sha256(stl_bytes).hexdigest()
        source = part.parameters.get("source_path")
        if source and Path(str(source)).is_file():
            step_bytes = Path(str(source)).read_bytes()
            step_target = root / item["step_file"]
            step_target.write_bytes(step_bytes)
            files[item["step_file"]] = hashlib.sha256(step_bytes).hexdigest()
            item["step_sha256"] = files[item["step_file"]]

    dxf = export_assembly_dxf(
        assembly, root / "profiles.dxf", holes=package.holes
    )
    files["profiles.dxf"] = dxf["sha256"]

    package.files = files
    markdown_path = root / "fabrication.md"
    markdown_path.write_text(package.to_markdown(), encoding="utf-8")
    manifest_path = root / "fabrication.json"
    manifest_path.write_text(
        json.dumps(package.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    from .fab_records import apply_fabrication_package_records

    records = apply_fabrication_package_records(assembly, package, seed_process=True)
    return {
        "output_dir": str(root.resolve()),
        "written_files": sorted(
            ["fabrication.md", "fabrication.json", *files.keys()]
        ),
        "package": package.as_dict(),
        "dxf": dxf,
        "fab_records": records,
    }


__all__ = [
    "KERF_M",
    "STOCK_LENGTHS_M",
    "CutItem",
    "FabricationPackage",
    "HoleItem",
    "PrintItem",
    "StockPlan",
    "build_fabrication_package",
    "write_fabrication_package",
]
