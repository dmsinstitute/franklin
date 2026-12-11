"""Parts as dimension records, not as code.

A supplier's dimension table is the real source: a deep-groove bearing is a row
saying 12 x 28 x 8, an MGN12 carriage is a row of envelope and hole pitch, a
NEMA 17 is a frame square and a bolt square. Those numbers are the part. Every
builder that retyped them into primitives was a copy of data that already
existed, and copies drift.

So a part here is a ``PartSpec``: a designation, a shape family, and the
dimensions the drawing prints. ``archetypes`` turns the family plus the numbers
into geometry. Adding a size is adding a row -- no code, no new opportunity to
draw this bearing differently from the one beside it.

**What may not go in a spec.** No vendor, no price, no availability, no product
link. This is enforced in the schema rather than left to reviewers, because it
is the difference between a catalogue that states published, checkable
engineering facts and one that makes commercial claims it cannot stand behind.
A designation like ``6001-2RS`` and a standard like ``ISO 15`` identify a part
precisely and are true regardless of who sells it; "in stock, $4.10" is neither
checkable here nor stable. ``FORBIDDEN_KEYS`` names the fields that are refused
so that the rule fails loudly at load time instead of quietly at review time.

Specs load from JSON so that a dimension table can be dropped in as data. The
bundled tables ship alongside this module; ``load_specs`` will read any other
directory, which is how a user adds their own stock without touching Franklin.
"""

from __future__ import annotations

from ..harness_gate import gated

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .archetypes import design_from_dimensions
from .catalogue import DENSITY_KG_M3, CatalogPart, Port, Solid, Transform

#: Fields a spec may never carry. Commercial claims are not engineering facts,
#: they are not checkable from inside this toolbox, and they go stale.
FORBIDDEN_KEYS = frozenset(
    {
        "price", "cost", "currency", "vendor", "supplier", "seller",
        "url", "link", "sku", "stock", "availability", "in_stock",
        "manufacturer", "brand", "part_number", "buy",
    }
)

#: Where the bundled dimension tables live.
DATA_ROOT = Path(__file__).with_name("partdata")

#: Base colour per material. The renderer already carries metallic, roughness
#: and a surface class per material in ``ui.MATERIAL_APPEARANCE``; this is the
#: albedo that goes with them, so a part's look follows from what it is made
#: of rather than from a colour someone remembered to set. ``unspecified`` is
#: deliberately an unlovely grey: a material with no entry should be visible as
#: an omission rather than pass for aluminium.
#:
#: For a metal (``metallic == 1.0``) there is no diffuse term, so this value is
#: not decoration — it is F0, the normal-incidence reflectance, and it is the
#: only thing setting how bright the part can be. The metals used to be hand
#: picked blue-greys spanning a luminance ratio of 1.36 across the whole set,
#: which is why an aluminium extrusion, a steel rail and a hardened carriage
#: rendered as one undifferentiated mass. These are the published reflectance
#: values instead, sRGB-encoded because the shader applies ``pow(colour, 2.2)``.
#: Aluminium really is ~1.6x as reflective as iron in linear terms, so being
#: correct here and being legible turn out to be the same edit.
#:
#: Evidence class: ``declared`` — standard normal-incidence reflectance data for
#: the pure metal, not a measurement of any particular alloy, finish or oxide
#: state. Alloys of one base metal share an entry on purpose (6061 and 6063 have
#: the same F0); what separates them in the viewport is roughness, which is
#: where the difference physically lives.
MATERIAL_COLOUR: dict[str, str] = {
    "6061-T6 aluminium": "#F5F6F6",
    "6063-T5 aluminium": "#F5F6F6",
    "carbon steel": "#C4C6C7",
    "stainless A2": "#C9C9C8",
    "bearing steel": "#C4C6C7",
    "chrome-plated steel": "#C2C3C3",
    # Not bare metal: a stepper's lamination stack is painted or plated dark,
    # and it is the one metal here whose colour is a coating rather than an F0.
    "electrical steel": "#2E3439",
    "cast zinc": "#E1E0DE",
    "brass": "#F1E5AE",
    "PETG": "#C86A32",
    "PLA": "#C8722F",
    "ABS": "#3A4046",
    "nylon": "#D8D2C4",
    "TPU": "#2A2E33",
    "POM acetal": "#9FA7B0",
    "NBR rubber": "#24282C",
    "silicone rubber": "#8E8E92",
    "birch plywood": "#9A7550",
    "MDF": "#8A6B4A",
    "FR-4": "#1E6B45",
    "lithium-ion cell": "#5A6068",
    "copper wire": "#FAD0C0",
    # -- the alloys and grades the broadened material table names ---------- #
    # These had an entry in ``ui.MATERIAL_APPEARANCE`` but none here, so every
    # one of them rendered at the ``unspecified`` grey while claiming a real
    # roughness. Same F0 basis as above; alloys of one base metal share a value
    # and are separated by finish.
    "1018 steel": "#C4C6C7",
    "4140 steel": "#C4C6C7",
    "cast iron": "#C4C6C7",
    "304 stainless": "#C9C9C8",
    "316 stainless": "#C9C9C8",
    "17-4 PH stainless": "#C9C9C8",
    "2024-T3 aluminium": "#F5F6F6",
    "5052-H32 aluminium": "#F5F6F6",
    "7075-T6 aluminium": "#F5F6F6",
    "cast A356-T6 aluminium": "#F5F6F6",
    "AZ31B magnesium": "#DEDEDD",
    "Ti-6Al-4V": "#C1BAB1",
    "bronze": "#DBBFA1",
    "copper": "#FAD0C0",
    # Enamelled winding wire: copper under a translucent amber varnish, so it
    # sits darker and redder than the bare metal it is made of.
    "copper winding": "#EEC2AC",
    # Sintered NdFeB is always plated — nickel is the usual stack.
    "neodymium magnet": "#D3CCBE",
    # -- generated ground -------------------------------------------------- #
    #
    # Terrain surfaces are named "terrain <surface>" so the viewer can shade
    # gravel differently from ice; each therefore needs its own albedo, and the
    # metal among them needs one most of all — an uncoloured metal renders as a
    # black mirror of the analytic sky.
    "terrain concrete": "#9A9791",
    "terrain asphalt": "#4B4A48",
    "terrain gravel": "#8C8377",
    "terrain plywood": "#C6A473",
    "terrain steel_plate": "#B9BCBE",
    "terrain rubber_mat": "#3B3C3E",
    "terrain wet_tile": "#7C8A90",
    "terrain ice": "#C9DCE4",
    "unspecified": "#7E848C",
}

#: The same alias spellings the viewport's appearance table resolves.
#:
#: A metal without a colour renders as a black mirror of the analytic sky, so
#: the two tables have to agree on which names exist. Kept next to the colours
#: rather than imported from `ui` because `ui` imports this module, and the
#: alias list is short enough that one copy each is cheaper than the cycle.
_COLOUR_ALIASES: dict[str, str] = {
    "aluminium_6061": "6061-T6 aluminium",
    "aluminium_7075": "6061-T6 aluminium",
    "aluminium": "6061-T6 aluminium",
    "steel_52100": "bearing steel",
    "steel": "carbon steel",
    "stainless": "stainless A2",
    "stainless_steel": "stainless A2",
    "tinplate": "carbon steel",
    "titanium": "stainless A2",
    "nylon_copper": "copper winding",
}

MATERIAL_COLOUR.update({
    alias: MATERIAL_COLOUR[target]
    for alias, target in _COLOUR_ALIASES.items()
    if target in MATERIAL_COLOUR
})


class PartSpec(BaseModel):
    """One row of a dimension table, plus what shape family it belongs to."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    #: The published designation: ``6001-2RS``, ``MGN12``, ``NEMA17``. This
    #: identifies the part without naming who sells it.
    designation: str = ""
    #: The standard or drawing the dimensions come from, where there is one.
    standard: str = ""
    archetype: str
    category: str = "custom"
    material: str = "6061-T6 aluminium"
    #: Left empty, this is filled from ``material``. It used to default to an
    #: aluminium grey regardless, so a part that stated ``bearing steel`` and
    #: never mentioned a colour rendered as aluminium -- which is exactly what
    #: happened to every shaft the joint builder generates. Colour is a
    #: consequence of what a part is made of; making it an independent field
    #: with its own default let the two disagree silently.
    colour_hex: str = ""
    #: How this part is obtained.
    #:
    #: ``standard``  the published designation fully specifies it, so it can be
    #:               ordered from any supplier by that name. An ISO 4762 M5x16
    #:               or a 6001-2RS needs no vendor part number -- the standard
    #:               *is* the purchase specification, and insisting on a SKU
    #:               would make a universally stocked screw look unobtainable.
    #: ``fabricate`` made rather than bought; the geometry is in the design.
    #: ``select``    a specific product has to be chosen. An envelope and a
    #:               hole pattern do not identify one supply, so these stay
    #:               unresolved until a designation is grounded against them.
    procurement: Literal["standard", "fabricate", "select"] = "select"
    #: The exact text to order or search against, when that is knowable.
    order_as: str = ""
    #: The numbers, keyed the way a drawing keys them.
    dimensions: dict[str, Any] = Field(default_factory=dict)
    #: Extra mating features beyond the ones the archetype implies.
    ports: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _colour_follows_material(self) -> PartSpec:
        """Fill an unstated colour from the material it is made of."""

        if not self.colour_hex:
            self.colour_hex = MATERIAL_COLOUR.get(
                self.material, MATERIAL_COLOUR["unspecified"]
            )
        return self

    @field_validator("dimensions")
    @classmethod
    def _no_commercial_claims(cls, value: dict[str, Any]) -> dict[str, Any]:
        found = sorted(FORBIDDEN_KEYS.intersection({k.lower() for k in value}))
        if found:
            raise ValueError(
                f"dimensions may not carry commercial fields {found}; this "
                "catalogue states published engineering facts only"
            )
        return value

    @gated("physical_agent.hardware.partspec.PartSpec.design")
    def design(self) -> Any:
        """The feature tree this row describes."""

        return design_from_dimensions(
            self.id, self.name, self.archetype, self.dimensions,
            material=self.material, colour_hex=self.colour_hex,
        )


def _derived_ports(spec: PartSpec) -> list[Port]:
    """The mating features a shape family always has.

    Geometry alone does not make a design tool. A part that looks like a T-slot
    extrusion but exposes no slots cannot be built *onto*, so an assembly made
    from it is parts posed at typed coordinates -- which is a render, not a
    model. The ports are what turn one into the other, and like the geometry
    they are a consequence of the archetype plus the dimensions rather than
    something a person remembers to add per part.

    So each family contributes what it physically offers: an extrusion its four
    slots and two ends, a plate every hole in its pattern, a wheel its bore and
    both faces, a shaft its cylindrical body.
    """

    dimensions = spec.dimensions
    ports: list[Port] = []
    bore = float(dimensions.get("bore", 0.0) or 0.0)

    def face_pair(half: float, kind: str = "face") -> None:
        # ``end_a`` is the -Z end and ``end_b`` the +Z end, matching the
        # hand-written builders in ``catalogue``. These were the other way
        # round here, so a design that swapped ``tslot_extrusion`` for
        # ``spec:extrusion_2020_300`` -- the same part from a different
        # builder -- had every end mate silently flip end for end. Which
        # convention is used matters far less than the two agreeing.
        ports.append(
            Port(id="end_a", kind=kind,
                 transform=Transform(position_m=(0.0, 0.0, -half),
                                     rotation_euler_xyz_rad=(math.pi, 0.0, 0.0)))
        )
        ports.append(
            Port(id="end_b", kind=kind,
                 transform=Transform(position_m=(0.0, 0.0, half)))
        )

    if spec.archetype == "extruded_profile":
        length = float(dimensions.get("length", 0.0) or 0.0)
        section = str(dimensions.get("section", "tslot"))
        if section == "tslot":
            size = float(dimensions.get("size", 0.020))
            slot = float(dimensions.get("slot", 0.0062))
            half = size / 2.0
            # Local +Z out of the face, local +X along the run, so a slide
            # offset means the same thing on all four faces.
            for name, normal in (
                ("slot_xp", (1.0, 0.0, 0.0)), ("slot_xn", (-1.0, 0.0, 0.0)),
                ("slot_yp", (0.0, 1.0, 0.0)), ("slot_yn", (0.0, -1.0, 0.0)),
            ):
                ports.append(
                    Port(
                        id=name, kind="tslot",
                        transform=Transform.from_basis(
                            x_axis=(0.0, 0.0, 1.0), z_axis=normal,
                            position=tuple(v * half for v in normal),
                        ),
                        designation=f"{spec.designation} T-slot",
                        parameters={"slot_width_m": slot, "length_m": length},
                    )
                )
            if length > 0:
                face_pair(length / 2.0, kind="tapped_hole")
        elif length > 0:
            face_pair(length / 2.0)
        return [*ports, *(Port.model_validate(e) for e in spec.ports)]

    if spec.archetype == "stepped_shaft":
        steps = dimensions.get("steps") or []
        total = sum(float(step["length"]) for step in steps)
        if steps:
            # The longest step is the shank: what a bore or bushing goes over.
            shank = max(steps, key=lambda step: float(step["length"]))
            ports.append(
                Port(id="shaft", kind="shaft",
                     designation=f"{float(shank['diameter']) * 1000:g} mm",
                     parameters={"diameter_m": float(shank["diameter"]),
                                 "length_m": float(shank["length"])})
            )
        if total > 0:
            face_pair(total / 2.0)
        return [*ports, *(Port.model_validate(e) for e in spec.ports)]

    if spec.archetype == "coil_spring":
        # A spring sits between two things: both ends are load faces. The
        # centre is open by construction (the turns are tori), so there is no
        # bore port to add.
        wire = float(dimensions.get("wire", 0.0) or 0.0)
        pitch = float(dimensions.get("pitch", 0.0) or 0.0)
        coils = int(dimensions.get("coils", 0) or 0)
        closed = bool(dimensions.get("closed_ends", False))
        end_allowance = 2.0 * wire if closed else 0.0
        total = coils * pitch + end_allowance
        if total > 0:
            face_pair(total / 2.0)
        return [*ports, *(Port.model_validate(e) for e in spec.ports)]

    if spec.archetype == "cylinder_body":
        # The rod end is where the work happens: the rod is a shaft port and
        # the barrel bore is a bore port at the same end. The cap end is a
        # plain face for mounting.
        bore = float(dimensions.get("bore", 0.0) or 0.0)
        rod = float(dimensions.get("rod", 0.0) or 0.0)
        stroke = float(dimensions.get("stroke", 0.0) or 0.0)
        wall = float(dimensions.get("wall", 0.0) or 0.0)
        outer = bore / 2.0 + wall
        if rod > 0:
            ports.append(
                Port(id="rod", kind="shaft",
                     designation=f"{rod * 1000:g} mm",
                     parameters={"diameter_m": rod, "length_m": stroke})
            )
        if bore > 0:
            ports.append(
                Port(id="bore", kind="bore",
                     designation=f"{bore * 1000:g} mm",
                     parameters={"diameter_m": bore})
            )
        if stroke > 0:
            # Cap end at -Z, rod end at +Z.
            ports.append(
                Port(id="end_a", kind="face",
                     transform=Transform(position_m=(0.0, 0.0, -stroke),
                                         rotation_euler_xyz_rad=(math.pi, 0.0, 0.0)))
            )
            ports.append(
                Port(id="end_b", kind="face",
                     transform=Transform(position_m=(0.0, 0.0, stroke)))
            )
        return [*ports, *(Port.model_validate(e) for e in spec.ports)]

    if bore > 0:
        ports.append(
            Port(id="bore", kind="bore",
                 designation=f"{bore * 1000:g} mm",
                 parameters={"diameter_m": bore})
        )

    if spec.archetype in {"bored_plate", "housed_body"}:
        thickness = float(
            dimensions.get("thickness", dimensions.get("height", 0.0)) or 0.0
        )
        if thickness > 0:
            face_pair(thickness / 2.0)
        # Every hole in the published pattern is somewhere a screw can go, and
        # naming them is what lets a plate be bolted to something rather than
        # floated next to it.
        for index, entry in enumerate(dimensions.get("holes") or []):
            if isinstance(entry, dict):
                x = float(entry.get("x", entry.get("x_m", 0.0)))
                y = float(entry.get("y", entry.get("y_m", 0.0)))
                diameter = float(
                    entry.get("diameter", entry.get("diameter_m", 0.0))
                    or dimensions.get("hole_diameter", 0.0) or 0.0
                )
            else:
                x, y = float(entry[0]), float(entry[1])
                diameter = float(entry[2]) if len(entry) > 2 else float(
                    dimensions.get("hole_diameter", 0.0) or 0.0
                )
            if diameter <= 0:
                continue
            ports.append(
                Port(
                    id=f"hole_{index}", kind="clearance_hole",
                    transform=Transform(position_m=(x, y, thickness / 2.0)),
                    designation=f"{diameter * 1000:.1f} mm clearance",
                    parameters={"diameter_m": diameter},
                )
            )
        return [*ports, *(Port.model_validate(e) for e in spec.ports)]

    # Rings and wheels: bore plus the two faces something clamps against.
    span = float(
        dimensions.get("width", dimensions.get("face", dimensions.get("height", 0.0)))
        or 0.0
    )
    if span > 0:
        face_pair(span / 2.0)
    return [*ports, *(Port.model_validate(e) for e in spec.ports)]


def build_spec(spec: PartSpec, *, kernel: bool = True) -> CatalogPart:
    """Turn a dimension record into a placeable part.

    With a kernel the geometry is real -- holes are holes. Without one the part
    still exists, carrying its envelope as a single box, because a catalogue
    that raises on a machine with no OpenCascade is worse than a blocky one.
    """

    design = spec.design()
    part: CatalogPart | None = None
    detail = ""
    if kernel:
        from .brep_cache import cached_build

        try:
            built, report = cached_build(design)
        except Exception as exc:
            # A kernel that throws on one row must not take the catalogue with
            # it. The row still names a real part with real dimensions, so it
            # keeps its envelope and says why it has nothing better.
            built, detail = None, f"{type(exc).__name__}: {exc}"
        else:
            detail = report.failure
            if built is not None:
                part = built
                part.parameters["display_geometry"] = "brep"
                part.parameters["modelled_volume_m3"] = report.volume_m3
                part.parameters["display_triangles"] = report.triangle_count

    if part is None:
        # Envelope fallback. Stated as such, so nothing downstream mistakes it
        # for the modelled shape.
        size = _envelope(spec)
        part = CatalogPart(
            id=spec.id, name=spec.name, category="custom",
            standard=spec.standard or spec.designation,
            material=spec.material,
            solids=[Solid(shape="box", size_m=size, color_hex=spec.colour_hex,
                          material=spec.material)],
        )
        part.parameters["display_geometry"] = "envelope"
    if detail:
        part.parameters["display_detail"] = detail

    part.id = spec.id
    part.name = spec.name
    part.category = spec.category  # type: ignore[assignment]
    part.standard = spec.standard or spec.designation or "dimensioned part"
    part.material = spec.material
    part.ports = _derived_ports(spec)
    part.parameters.update({
        "spec_id": spec.id,
        "designation": spec.designation,
        "archetype": spec.archetype,
        "source": "dimension_table",
        "procurement": spec.procurement,
        # Lead with the designation -- "625-2RS" is what goes into a search
        # box, and the standard text is the description that confirms it.
        "order_as": (
            f"{spec.designation} - {spec.order_as or spec.standard}".strip(" -")
            if spec.designation and spec.designation not in (spec.order_as or "")
            else (spec.order_as or spec.standard or spec.designation)
        ),
        **{f"dim_{key}": value for key, value in spec.dimensions.items()
           if isinstance(value, (int, float))},
    })
    density = DENSITY_KG_M3.get(spec.material)
    volume = part.parameters.get("modelled_volume_m3")
    if density and isinstance(volume, (int, float)) and volume > 0:
        part.mass_kg = float(volume) * density
    return part


def _envelope(spec: PartSpec) -> tuple[float, float, float]:
    """A bounding box from whatever dimensions the row happens to carry."""

    d = spec.dimensions
    def value(*names: str, default: float = 0.01) -> float:
        for name in names:
            if d.get(name):
                return float(d[name])
        return default

    if spec.archetype in {"bored_disc", "grooved_ring", "toothed_wheel"}:
        outer = value("outer", "flange_outer", default=0.02)
        return (outer, outer, value("width", "face", default=0.008))
    if spec.archetype == "extruded_profile":
        section = str(d.get("section", "tslot"))
        if section == "channel":
            width = value("width", default=0.041)
            depth = value("depth", default=0.041)
            return (width, depth, value("length", default=0.1))
        if section == "i_beam":
            width = value("width", default=0.08)
            height = value("height", default=0.08)
            return (width, height, value("length", default=0.1))
        size = value("size", "outer", "width", default=0.02)
        return (size, size, value("length", default=0.1))
    if spec.archetype == "coil_spring":
        outer = value("outer", default=0.02)
        wire = value("wire", default=0.001)
        pitch = value("pitch", default=0.002)
        coils = int(d.get("coils", 10) or 10)
        closed = bool(d.get("closed_ends", False))
        end_allowance = 2.0 * wire if closed else 0.0
        total = coils * pitch + end_allowance
        return (outer, outer, total)
    if spec.archetype == "cylinder_body":
        bore = value("bore", default=0.025)
        wall = value("wall", default=0.003)
        stroke = value("stroke", default=0.05)
        outer = bore + 2.0 * wall
        return (outer, outer, 2.0 * stroke)
    if spec.archetype == "polygon_prism":
        across = value("across_flats", default=0.008)
        return (across, across, value("height", default=0.004))
    if spec.archetype == "stepped_shaft":
        steps = d.get("steps") or [{"diameter": 0.005, "length": 0.02}]
        widest = max(float(step["diameter"]) for step in steps)
        return (widest, widest, sum(float(step["length"]) for step in steps))
    return (value("width", default=0.05), value("depth", default=0.05),
            value("thickness", "height", default=0.005))


class Pack(BaseModel):
    """A domain library of parts, and an honest statement of its scope.

    Packs exist so the catalogue grows by domain rather than by accretion into
    one list that claims to contain everything. A printer-axis pack and a
    cobot-arm pack plug into the same placeable/grounding/BOM model without
    either pretending to cover the other's parts.

    ``covers`` is the load-bearing field: it says what machines this pack has
    enough parts for, and it is a claim someone has to stand behind. A pack
    that lists a machine it cannot complete is the same class of error as an
    unverified dynamics result -- it reads as capability and is not.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str = ""
    #: Machines this pack is claimed to be sufficient for. Empty is honest for
    #: a pack of loose families that has not been proven against a build.
    covers: list[str] = Field(default_factory=list)
    part_count: int = 0
    #: Where the pack's rows came from.
    source: str = ""


def load_pack_manifests(root: str | Path | None = None) -> list[Pack]:
    """Read ``pack.json`` manifests beside the dimension tables."""

    base = Path(root) if root is not None else DATA_ROOT
    packs: list[Pack] = []
    if not base.exists():
        return packs
    for path in sorted(base.rglob("pack.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.setdefault("source", str(path.parent.name))
        packs.append(Pack.model_validate(payload))
    return packs


def load_specs(directory: str | Path | None = None) -> dict[str, PartSpec]:
    """Read every ``*.json`` dimension table in a directory.

    Each file is a list of rows, or an object with a ``parts`` list. A row that
    fails validation names itself in the error -- a silently skipped part is a
    part someone will look for and not find.
    """

    root = Path(directory) if directory is not None else DATA_ROOT
    specs: dict[str, PartSpec] = {}
    if not root.exists():
        return specs
    for path in sorted(root.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            # An empty file is a truncated write, not a file with no parts.
            # Saying so here matters because every builder in the palette is
            # loaded through this function: one zero-byte file used to raise a
            # bare JSONDecodeError that surfaced, several broad ``except``
            # clauses later, as "module_compile: Expecting value: line 1
            # column 1" — a message naming neither the file nor the real fault.
            raise ValueError(
                f"{path.name} is empty. A partdata file is generated, so this "
                f"is an interrupted write rather than an absence of parts: "
                f"regenerate it with scripts/generate_partdata.py"
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
        rows = payload.get("parts", []) if isinstance(payload, dict) else payload
        for row in rows:
            try:
                spec = PartSpec.model_validate(row)
            except Exception as exc:
                raise ValueError(
                    f"{path.name}: invalid part row "
                    f"{row.get('id', '<no id>')!r}: {exc}"
                ) from exc
            if spec.id in specs:
                raise ValueError(
                    f"{path.name}: duplicate part id {spec.id!r}"
                )
            specs[spec.id] = spec
    return specs


_CACHE: dict[str, PartSpec] | None = None


@gated("physical_agent.hardware.partspec.specs")
def specs() -> dict[str, PartSpec]:
    """The bundled dimension tables, loaded once."""

    global _CACHE
    if _CACHE is None:
        _CACHE = load_specs()
    return _CACHE


@gated("physical_agent.hardware.partspec.build")
def build(part_id: str, **overrides: Any) -> CatalogPart:
    """Build a part by spec id, optionally overriding individual dimensions."""

    table = specs()
    if part_id not in table:
        raise KeyError(
            f"unknown part {part_id!r}; {len(table)} specs loaded"
        )
    spec = table[part_id]
    if overrides:
        spec = spec.model_copy(
            deep=True,
            update={"dimensions": {**spec.dimensions, **overrides}},
        )
    return build_spec(spec)


__all__ = [
    "DATA_ROOT",
    "FORBIDDEN_KEYS",
    "PartSpec",
    "build",
    "build_spec",
    "load_specs",
    "specs",
]
