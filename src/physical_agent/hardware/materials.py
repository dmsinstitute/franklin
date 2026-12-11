"""Engineering material properties, with the source of every number named.

Franklin previously carried a twenty-entry ``{material: density}`` dict inside
the catalogue module. That was enough to weigh a printed bracket and not enough
to build anything: it had no aluminium plate alloys, no titanium, no carbon
fibre, no magnesium, no engineering plastics beyond the printer filaments — and
crucially it had no *provenance*, so a density that happened to be right and a
density that happened to be a guess were indistinguishable downstream.

Every entry here names where its number comes from:

``handbook``
    A published value for the standard alloy or grade (ASM, MatWeb aggregate,
    supplier datasheets). Reproducible; the number is not ours.
``nominal``
    A representative value for a *class* of material that has no single grade
    — "carbon fibre laminate" depends on fibre fraction and layup. Use it to
    size, never to certify.

Strength and stiffness are optional. Where they are absent they stay absent:
this module never fabricates a yield stress so a structural check can run.
Callers must treat ``None`` as "not known" and say so in their verdict.

Aliases exist because a design authored against one spelling of a material
should not silently fall back to "unknown density". They are exact renames,
never substitutions between different materials.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

DensityStatus = Literal["handbook", "nominal"]


class MaterialProperties(BaseModel):
    """One material: what it weighs, and what it can take."""

    model_config = ConfigDict(extra="forbid")

    name: str
    #: Broad family, for reporting and for picking a fabrication route.
    family: Literal[
        "aluminium",
        "steel",
        "stainless",
        "titanium",
        "magnesium",
        "copper_alloy",
        "polymer",
        "elastomer",
        "composite",
        "wood",
        "ceramic",
        "composite_board",
        "cell",
        "other",
    ]
    density_kg_m3: float
    density_status: DensityStatus
    #: Young's modulus, Pa. ``None`` means not known here.
    youngs_modulus_pa: float | None = None
    #: 0.2% proof / tensile yield, Pa. ``None`` means not known here.
    yield_strength_pa: float | None = None
    ultimate_strength_pa: float | None = None
    poisson_ratio: float | None = None
    #: Where this material can plausibly come from, for fabrication routing.
    processes: tuple[str, ...] = ()
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _m(
    name: str,
    family: str,
    density: float,
    status: DensityStatus,
    *,
    e_gpa: float | None = None,
    yield_mpa: float | None = None,
    uts_mpa: float | None = None,
    nu: float | None = None,
    processes: tuple[str, ...] = (),
    note: str = "",
) -> MaterialProperties:
    return MaterialProperties(
        name=name,
        family=family,  # type: ignore[arg-type]
        density_kg_m3=density,
        density_status=status,
        youngs_modulus_pa=None if e_gpa is None else e_gpa * 1e9,
        yield_strength_pa=None if yield_mpa is None else yield_mpa * 1e6,
        ultimate_strength_pa=None if uts_mpa is None else uts_mpa * 1e6,
        poisson_ratio=nu,
        processes=processes,
        note=note,
    )


_MACHINED = ("mill", "turn", "waterjet", "laser")
_SHEET = ("laser", "waterjet", "punch", "bend")
_PRINTED = ("fff",)


#: Every material Franklin knows how to weigh, keyed by its canonical name.
MATERIALS: dict[str, MaterialProperties] = {
    entry.name: entry
    for entry in (
        # -- aluminium ---------------------------------------------------- #
        _m("6061-T6 aluminium", "aluminium", 2700.0, "handbook",
           e_gpa=68.9, yield_mpa=276.0, uts_mpa=310.0, nu=0.33,
           processes=_MACHINED + _SHEET),
        _m("6063-T5 aluminium", "aluminium", 2700.0, "handbook",
           e_gpa=68.9, yield_mpa=145.0, uts_mpa=185.0, nu=0.33,
           processes=("extrude", "cut_to_length") + _MACHINED,
           note="the usual T-slot extrusion alloy"),
        _m("7075-T6 aluminium", "aluminium", 2810.0, "handbook",
           e_gpa=71.7, yield_mpa=503.0, uts_mpa=572.0, nu=0.33,
           processes=_MACHINED,
           note="strongest common aluminium; poor weldability"),
        _m("5052-H32 aluminium", "aluminium", 2680.0, "handbook",
           e_gpa=70.3, yield_mpa=193.0, uts_mpa=228.0, nu=0.33,
           processes=_SHEET, note="the sheet-metal bending alloy"),
        _m("2024-T3 aluminium", "aluminium", 2780.0, "handbook",
           e_gpa=73.1, yield_mpa=345.0, uts_mpa=483.0, nu=0.33,
           processes=_MACHINED + _SHEET),
        _m("cast A356-T6 aluminium", "aluminium", 2670.0, "handbook",
           e_gpa=72.4, yield_mpa=205.0, uts_mpa=283.0, nu=0.33,
           processes=("cast", "mill")),
        # -- steel -------------------------------------------------------- #
        _m("carbon steel", "steel", 7850.0, "nominal",
           e_gpa=200.0, yield_mpa=250.0, uts_mpa=400.0, nu=0.29,
           processes=_MACHINED + _SHEET,
           note="unspecified mild steel; name a grade before certifying"),
        _m("1018 steel", "steel", 7870.0, "handbook",
           e_gpa=205.0, yield_mpa=370.0, uts_mpa=440.0, nu=0.29,
           processes=_MACHINED + _SHEET),
        _m("4140 steel", "steel", 7850.0, "handbook",
           e_gpa=205.0, yield_mpa=655.0, uts_mpa=1020.0, nu=0.29,
           processes=_MACHINED, note="quenched and tempered"),
        _m("bearing steel", "steel", 7850.0, "handbook",
           e_gpa=210.0, yield_mpa=1500.0, uts_mpa=2000.0, nu=0.30,
           processes=("purchase",), note="52100 through-hardened"),
        _m("electrical steel", "steel", 7650.0, "handbook",
           e_gpa=200.0, nu=0.29, processes=("purchase",),
           note="motor lamination stack"),
        _m("chrome-plated steel", "steel", 7850.0, "handbook",
           e_gpa=205.0, yield_mpa=400.0, uts_mpa=600.0, nu=0.29,
           processes=("purchase",), note="linear-rail shafting"),
        _m("cast iron", "steel", 7200.0, "handbook",
           e_gpa=110.0, uts_mpa=250.0, nu=0.26, processes=("cast", "mill")),
        # -- stainless ---------------------------------------------------- #
        _m("stainless A2", "stainless", 8000.0, "handbook",
           e_gpa=193.0, yield_mpa=210.0, uts_mpa=520.0, nu=0.30,
           processes=("purchase",) + _MACHINED,
           note="304 / A2-70 fastener stock"),
        _m("304 stainless", "stainless", 8000.0, "handbook",
           e_gpa=193.0, yield_mpa=215.0, uts_mpa=505.0, nu=0.30,
           processes=_MACHINED + _SHEET),
        _m("316 stainless", "stainless", 8000.0, "handbook",
           e_gpa=193.0, yield_mpa=205.0, uts_mpa=515.0, nu=0.30,
           processes=_MACHINED + _SHEET),
        _m("17-4 PH stainless", "stainless", 7800.0, "handbook",
           e_gpa=196.0, yield_mpa=1170.0, uts_mpa=1310.0, nu=0.27,
           processes=_MACHINED, note="H900 condition"),
        # -- titanium and magnesium --------------------------------------- #
        _m("Ti-6Al-4V", "titanium", 4430.0, "handbook",
           e_gpa=113.8, yield_mpa=880.0, uts_mpa=950.0, nu=0.34,
           processes=("mill", "waterjet", "dmls")),
        _m("AZ31B magnesium", "magnesium", 1770.0, "handbook",
           e_gpa=45.0, yield_mpa=200.0, uts_mpa=260.0, nu=0.35,
           processes=_MACHINED),
        # -- copper alloys ------------------------------------------------ #
        _m("brass", "copper_alloy", 8500.0, "handbook",
           e_gpa=97.0, yield_mpa=124.0, uts_mpa=310.0, nu=0.34,
           processes=_MACHINED),
        _m("bronze", "copper_alloy", 8800.0, "handbook",
           e_gpa=103.0, yield_mpa=125.0, uts_mpa=310.0, nu=0.34,
           processes=("purchase", "turn"), note="oil-impregnated bushing stock"),
        _m("copper", "copper_alloy", 8960.0, "handbook",
           e_gpa=117.0, yield_mpa=70.0, uts_mpa=220.0, nu=0.34,
           processes=("purchase",)),
        _m("copper winding", "copper_alloy", 8890.0, "nominal",
           processes=("purchase",),
           note="enamelled wire bundle; below solid copper for varnish and fill"),
        _m("copper wire", "copper_alloy", 8960.0, "handbook", processes=("purchase",)),
        # -- polymers ----------------------------------------------------- #
        _m("PLA", "polymer", 1240.0, "handbook",
           e_gpa=3.5, yield_mpa=50.0, uts_mpa=50.0, nu=0.36, processes=_PRINTED),
        _m("PETG", "polymer", 1270.0, "handbook",
           e_gpa=2.1, yield_mpa=47.0, uts_mpa=50.0, nu=0.38, processes=_PRINTED),
        _m("ABS", "polymer", 1040.0, "handbook",
           e_gpa=2.3, yield_mpa=40.0, uts_mpa=42.0, nu=0.35, processes=_PRINTED),
        _m("ASA", "polymer", 1070.0, "handbook",
           e_gpa=2.0, yield_mpa=42.0, uts_mpa=45.0, nu=0.35, processes=_PRINTED),
        _m("nylon", "polymer", 1140.0, "handbook",
           e_gpa=2.0, yield_mpa=50.0, uts_mpa=70.0, nu=0.39,
           processes=_PRINTED + ("sls", "mill")),
        _m("PC polycarbonate", "polymer", 1200.0, "handbook",
           e_gpa=2.3, yield_mpa=62.0, uts_mpa=66.0, nu=0.37,
           processes=_PRINTED + ("mill", "laser")),
        _m("POM acetal", "polymer", 1410.0, "handbook",
           e_gpa=3.1, yield_mpa=70.0, uts_mpa=70.0, nu=0.35,
           processes=("mill", "turn")),
        _m("PEEK", "polymer", 1320.0, "handbook",
           e_gpa=3.6, yield_mpa=97.0, uts_mpa=100.0, nu=0.40,
           processes=("mill", "turn", "fff")),
        _m("UHMW polyethylene", "polymer", 940.0, "handbook",
           e_gpa=0.7, yield_mpa=21.0, uts_mpa=40.0, nu=0.42,
           processes=("mill", "waterjet")),
        _m("PTFE", "polymer", 2200.0, "handbook",
           e_gpa=0.5, yield_mpa=23.0, nu=0.46, processes=("turn", "mill")),
        _m("cast acrylic", "polymer", 1180.0, "handbook",
           e_gpa=3.2, uts_mpa=70.0, nu=0.37, processes=("laser", "mill")),
        # -- elastomers --------------------------------------------------- #
        _m("TPU", "elastomer", 1210.0, "handbook", e_gpa=0.03, processes=_PRINTED),
        _m("NBR rubber", "elastomer", 1200.0, "handbook",
           e_gpa=0.005, processes=("purchase", "waterjet")),
        _m("silicone rubber", "elastomer", 1150.0, "handbook",
           e_gpa=0.003, processes=("purchase", "cast", "waterjet")),
        # -- composites --------------------------------------------------- #
        _m("carbon fibre laminate", "composite", 1550.0, "nominal",
           e_gpa=70.0, uts_mpa=600.0, nu=0.30,
           processes=("waterjet", "layup"),
           note="quasi-isotropic ~55% fibre; a real layup is anisotropic and "
                "this single modulus does not describe it"),
        _m("carbon fibre tube", "composite", 1600.0, "nominal",
           e_gpa=110.0, uts_mpa=800.0,
           processes=("purchase", "cut_to_length"),
           note="pultruded, fibre mostly axial"),
        _m("glass fibre laminate", "composite", 1900.0, "nominal",
           e_gpa=25.0, uts_mpa=300.0, nu=0.30, processes=("waterjet", "layup")),
        _m("FR-4", "composite_board", 1850.0, "handbook",
           e_gpa=22.0, uts_mpa=280.0, nu=0.15, processes=("pcb_fab",)),
        # -- wood and board ----------------------------------------------- #
        _m("birch plywood", "wood", 680.0, "handbook",
           e_gpa=10.0, uts_mpa=40.0, processes=("laser", "cnc_router")),
        _m("MDF", "wood", 750.0, "handbook",
           e_gpa=3.6, uts_mpa=18.0, processes=("laser", "cnc_router")),
        # -- other -------------------------------------------------------- #
        _m("cast zinc", "other", 6600.0, "handbook",
           e_gpa=96.0, yield_mpa=220.0, uts_mpa=280.0, processes=("die_cast",)),
        _m("lithium-ion cell", "cell", 2660.0, "nominal",
           processes=("purchase",),
           note="18650-class packaged cell including can and header"),
        _m("lithium-polymer cell", "cell", 2200.0, "nominal",
           processes=("purchase",), note="pouch cell including tabs"),
        _m("neodymium magnet", "other", 7500.0, "handbook", processes=("purchase",)),
        _m("ferrite magnet", "other", 4900.0, "handbook", processes=("purchase",)),
        # -- names the aerial path uses ----------------------------------- #
        #
        # These existed only inside the aerial module, so every aerial part
        # weighed itself against a missing density and fell back on a declared
        # mass. Naming them here is what lets one part be weighed, drawn,
        # stressed and costed by the same code as any other.
        _m("polyimide", "polymer", 1420.0, "handbook",
           e_gpa=2.5, uts_mpa=231.0, nu=0.34, processes=("purchase",),
           note="Kapton film, as flexible circuit and insulation"),
        _m("potted electronics", "other", 1500.0, "nominal",
           processes=("purchase",),
           note="a populated board in epoxy potting; a class figure for mass "
                "budgeting and nothing else"),
        _m("propeller swept-volume proxy", "other", 1.0, "nominal",
           processes=("purchase",),
           note="not a material: a near-massless stand-in for the disc a "
                "propeller sweeps, so clearance can be checked without "
                "pretending the volume is solid"),
    )
}


#: Exact renames only. Never a substitution between different materials.
MATERIAL_ALIASES: dict[str, str] = {
    "aluminium": "6061-T6 aluminium",
    "aluminum": "6061-T6 aluminium",
    "6061": "6061-T6 aluminium",
    "6061-t6": "6061-T6 aluminium",
    "6063": "6063-T5 aluminium",
    "7075": "7075-T6 aluminium",
    "5052": "5052-H32 aluminium",
    "steel": "carbon steel",
    "mild steel": "carbon steel",
    "stainless": "304 stainless",
    "stainless steel": "304 stainless",
    "a2": "stainless A2",
    "304": "304 stainless",
    "316": "316 stainless",
    "titanium": "Ti-6Al-4V",
    "ti64": "Ti-6Al-4V",
    "acetal": "POM acetal",
    "delrin": "POM acetal",
    "polycarbonate": "PC polycarbonate",
    "pc": "PC polycarbonate",
    "acrylic": "cast acrylic",
    "pmma": "cast acrylic",
    "hdpe": "UHMW polyethylene",
    "carbon fibre": "carbon fibre laminate",
    "carbon fiber": "carbon fibre laminate",
    "carbon-fibre composite": "carbon fibre laminate",
    "carbon-fiber composite": "carbon fibre laminate",
    "cfrp": "carbon fibre laminate",
    "lithium-polymer battery pack": "lithium-polymer cell",
    "plywood": "birch plywood",
    "rubber": "NBR rubber",
    "silicone": "silicone rubber",
    "magnet": "neodymium magnet",
}


@gated("physical_agent.hardware.materials.resolve_material")
def resolve_material(name: str) -> MaterialProperties | None:
    """The properties for ``name``, following exact aliases. ``None`` if unknown."""

    if not name:
        return None
    direct = MATERIALS.get(name)
    if direct is not None:
        return direct
    key = name.strip()
    canonical = MATERIAL_ALIASES.get(key.lower())
    if canonical is not None:
        return MATERIALS.get(canonical)
    # Case-insensitive exact match, so "6061-T6 Aluminium" resolves.
    folded = key.casefold()
    for entry in MATERIALS.values():
        if entry.name.casefold() == folded:
            return entry
    return None


def material_density_kg_m3(name: str) -> float | None:
    """Density for ``name``, or ``None`` when Franklin has no value for it."""

    entry = resolve_material(name)
    return None if entry is None else entry.density_kg_m3


def density_provenance(name: str) -> dict[str, Any]:
    """Density plus where the number came from, for evidence payloads."""

    entry = resolve_material(name)
    if entry is None:
        return {
            "material": name,
            "density_kg_m3": None,
            "density_status": "missing",
            "resolved_material": None,
        }
    return {
        "material": name,
        "resolved_material": entry.name,
        "density_kg_m3": entry.density_kg_m3,
        "density_status": entry.density_status,
        "family": entry.family,
        "note": entry.note,
    }


#: Backwards-compatible flat view. Kept because a great deal of catalogue code
#: reads ``DENSITY_KG_M3[...]`` directly; new code should call
#: :func:`material_density_kg_m3`, which also follows aliases.
DENSITY_KG_M3: dict[str, float] = {
    name: entry.density_kg_m3 for name, entry in MATERIALS.items()
}


__all__ = [
    "DENSITY_KG_M3",
    "MATERIALS",
    "MATERIAL_ALIASES",
    "MaterialProperties",
    "density_provenance",
    "material_density_kg_m3",
    "resolve_material",
]
