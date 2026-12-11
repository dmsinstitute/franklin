"""``FEL.Materials`` — property ranges with provenance, not property values.

A material property is a range, a condition and a source. "Aluminium's modulus
is 69 GPa" is three claims compressed into one: that the alloy is one of several,
that the temperature is room temperature, and that somebody measured it. Storing
the compressed form is how a design ends up with a safety factor of 1.4 against
a yield strength that was a typical value for a different temper.

So every property here is a :class:`Property`: a nominal, a range, the
conditions it holds under, a provenance string, and the assurance the source can
support. Handbook typical values are ``assumed``; specification minima are
``bounded``, because a minimum is a guarantee; certified mill data is
``certified``. Asking for a value returns the range, and asking for a *design*
value returns the conservative end with an explanation of which end that is and
why — because the conservative end of a strength is the minimum and the
conservative end of a thermal expansion is whichever end makes the fit worse,
and that depends on the question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..model import Assurance, FelError, Value
from . import Library, register

_MODULE = "FEL.Materials"

Sense = Literal["higher_is_safer", "lower_is_safer", "either"]


@dataclass(frozen=True)
class Property:
    """One property of one material, with everything needed to doubt it."""

    name: str
    nominal: float
    minimum: float
    maximum: float
    unit: str
    dimension: str
    #: Which end of the range is the conservative one, and for what kind of use.
    sense: Sense = "either"
    conditions: str = ""
    provenance: str = ""
    assurance: Assurance = "assumed"

    def value(self) -> Value:
        """The property as an interval — its honest form."""

        return Value(kind="interval", si_value=self.nominal, unit=self.unit,
                     dimension=self.dimension, lower=self.minimum,
                     upper=self.maximum,
                     note=f"{self.conditions} [{self.provenance}]".strip())

    def design_value(self, use: Sense | None = None) -> dict[str, Any]:
        """The conservative end for a stated use, and why it is that end."""

        sense = use or self.sense
        if sense == "higher_is_safer":
            chosen, why = self.minimum, (
                "the minimum, because a higher value would flatter the margin")
        elif sense == "lower_is_safer":
            chosen, why = self.maximum, (
                "the maximum, because a lower value would flatter the margin")
        else:
            raise FelError(
                f"{self.name!r} has no intrinsic safe direction; say which use "
                "you mean — a modulus is unconservative high in a deflection "
                "check and unconservative low in a buckling check, and nothing "
                "about the property itself decides which"
            )
        return {
            "property": self.name, "value": chosen, "unit": self.unit,
            "nominal": self.nominal, "range": [self.minimum, self.maximum],
            "chose": why, "conditions": self.conditions,
            "provenance": self.provenance, "assurance": self.assurance,
            "spread_fraction": (self.maximum - self.minimum)
            / self.nominal if self.nominal else 0.0,
        }


@dataclass
class Material:
    """A material as a bundle of properties, each with its own provenance."""

    name: str
    category: str
    properties: dict[str, Property] = field(default_factory=dict)
    note: str = ""

    def property(self, name: str) -> Property:
        found = self.properties.get(name)
        if found is None:
            raise FelError(
                f"{self.name} has no property {name!r}; it records "
                f"{sorted(self.properties)}"
            )
        return found

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "category": self.category, "note": self.note,
            "properties": {
                key: {
                    "nominal": p.nominal, "range": [p.minimum, p.maximum],
                    "unit": p.unit, "conditions": p.conditions,
                    "provenance": p.provenance, "assurance": p.assurance,
                    "sense": p.sense,
                } for key, p in self.properties.items()
            },
        }


def _p(name, nominal, minimum, maximum, unit, dimension, sense="either",
       conditions="", provenance="", assurance="assumed") -> Property:
    return Property(name=name, nominal=nominal, minimum=minimum,
                    maximum=maximum, unit=unit, dimension=dimension,
                    sense=sense, conditions=conditions, provenance=provenance,
                    assurance=assurance)  # type: ignore[arg-type]


MATERIALS: dict[str, Material] = {}


def _register(material: Material) -> Material:
    MATERIALS[material.name] = material
    return material


_register(Material(
    name="Al6061-T6", category="metal",
    note="The default structural aluminium. T6 temper; T4 and O are far softer "
         "and are different materials for design purposes.",
    properties={
        "density": _p("density", 2700.0, 2690.0, 2710.0, "kg/m^3", "Density",
                      "either", "any", "ASM handbook", "bounded"),
        "modulus": _p("modulus", 68.9e9, 66.0e9, 70.0e9, "Pa", "Pressure",
                      "either", "20 °C", "ASM handbook typical", "assumed"),
        "yield_strength": _p("yield_strength", 276e6, 241e6, 310e6, "Pa",
                             "Pressure", "higher_is_safer",
                             "20 °C, T6 temper, thickness ≤ 6 mm",
                             "ASTM B209 minimum 241 MPa", "bounded"),
        "ultimate_strength": _p("ultimate_strength", 310e6, 290e6, 340e6, "Pa",
                                "Pressure", "higher_is_safer", "20 °C",
                                "ASTM B209 minimum 290 MPa", "bounded"),
        "fatigue_strength_5e8": _p("fatigue_strength_5e8", 96.5e6, 80e6, 110e6,
                                   "Pa", "Pressure", "higher_is_safer",
                                   "R = −1, 5×10⁸ cycles, polished",
                                   "ASM; aluminium has no true endurance limit",
                                   "assumed"),
        "thermal_conductivity": _p("thermal_conductivity", 167.0, 151.0, 180.0,
                                   "W/(m*K)", "ThermalConductivity", "either",
                                   "20 °C, T6", "ASM handbook", "assumed"),
        "specific_heat": _p("specific_heat", 896.0, 880.0, 900.0,
                            "J/(kg*K)", "SpecificHeat", "either", "20 °C",
                            "ASM handbook", "assumed"),
        "expansion": _p("expansion", 23.6e-6, 23.0e-6, 24.3e-6, "1/K",
                        "ExpansionCoefficient", "either", "20–100 °C",
                        "ASM handbook", "assumed"),
        "poisson": _p("poisson", 0.33, 0.32, 0.34, "", "Dimensionless",
                      "either", "20 °C", "ASM handbook", "assumed"),
    },
))

_register(Material(
    name="Steel1018", category="metal",
    note="Low-carbon mild steel, cold drawn.",
    properties={
        "density": _p("density", 7870.0, 7850.0, 7880.0, "kg/m^3", "Density",
                      "either", "any", "ASM handbook", "bounded"),
        "modulus": _p("modulus", 200e9, 195e9, 210e9, "Pa", "Pressure",
                      "either", "20 °C", "ASM handbook", "assumed"),
        "yield_strength": _p("yield_strength", 370e6, 350e6, 420e6, "Pa",
                             "Pressure", "higher_is_safer", "cold drawn, 20 °C",
                             "ASTM A108 typical; hot rolled is ~220 MPa",
                             "assumed"),
        "ultimate_strength": _p("ultimate_strength", 440e6, 420e6, 500e6, "Pa",
                                "Pressure", "higher_is_safer", "cold drawn",
                                "ASTM A108", "assumed"),
        "fatigue_limit": _p("fatigue_limit", 220e6, 190e6, 250e6, "Pa",
                            "Pressure", "higher_is_safer",
                            "R = −1, polished; steel does have a true limit",
                            "≈0.5·UTS rule with data spread", "assumed"),
        "thermal_conductivity": _p("thermal_conductivity", 51.9, 49.0, 54.0,
                                   "W/(m*K)", "ThermalConductivity", "either",
                                   "20 °C", "ASM handbook", "assumed"),
        "specific_heat": _p("specific_heat", 486.0, 470.0, 500.0, "J/(kg*K)",
                            "SpecificHeat", "either", "20 °C", "ASM", "assumed"),
        "expansion": _p("expansion", 11.5e-6, 11.0e-6, 12.2e-6, "1/K",
                        "ExpansionCoefficient", "either", "20–100 °C", "ASM",
                        "assumed"),
        "poisson": _p("poisson", 0.29, 0.27, 0.30, "", "Dimensionless",
                      "either", "20 °C", "ASM", "assumed"),
    },
))

_register(Material(
    name="Ti6Al4V", category="metal",
    note="Grade 5 titanium; the implant and aerospace default.",
    properties={
        "density": _p("density", 4430.0, 4420.0, 4450.0, "kg/m^3", "Density",
                      "either", "any", "ASTM B348", "bounded"),
        "modulus": _p("modulus", 113.8e9, 110e9, 119e9, "Pa", "Pressure",
                      "either", "20 °C, annealed", "ASM", "assumed"),
        "yield_strength": _p("yield_strength", 880e6, 828e6, 950e6, "Pa",
                             "Pressure", "higher_is_safer", "annealed, 20 °C",
                             "ASTM B348 Grade 5 minimum 828 MPa", "bounded"),
        "ultimate_strength": _p("ultimate_strength", 950e6, 895e6, 1020e6, "Pa",
                                "Pressure", "higher_is_safer", "annealed",
                                "ASTM B348 minimum 895 MPa", "bounded"),
        "thermal_conductivity": _p("thermal_conductivity", 6.7, 6.4, 7.3,
                                   "W/(m*K)", "ThermalConductivity", "either",
                                   "20 °C",
                                   "ASM; note this is 25× worse than aluminium",
                                   "assumed"),
        "specific_heat": _p("specific_heat", 526.0, 520.0, 560.0, "J/(kg*K)",
                            "SpecificHeat", "either", "20 °C", "ASM", "assumed"),
        "expansion": _p("expansion", 8.6e-6, 8.4e-6, 9.2e-6, "1/K",
                        "ExpansionCoefficient", "either", "20–100 °C", "ASM",
                        "assumed"),
        "poisson": _p("poisson", 0.342, 0.33, 0.35, "", "Dimensionless",
                      "either", "20 °C", "ASM", "assumed"),
        "biocompatibility": _p("biocompatibility", 1.0, 1.0, 1.0, "", "Dimensionless",
                               "either",
                               "ISO 10993 for long-term implant contact",
                               "ISO 10993-1 established use", "certified"),
    },
))

_register(Material(
    name="PLA", category="polymer",
    note="Printed PLA is anisotropic and its layer-normal strength is roughly "
         "half its in-plane strength; the range here spans that, which is why "
         "it is so wide.",
    properties={
        "density": _p("density", 1240.0, 1210.0, 1260.0, "kg/m^3", "Density",
                      "either", "solid, 100% infill", "supplier data", "assumed"),
        "modulus": _p("modulus", 3.0e9, 2.0e9, 3.6e9, "Pa", "Pressure",
                      "either", "20 °C, print orientation dependent",
                      "supplier data + print anisotropy", "assumed"),
        "tensile_strength": _p("tensile_strength", 45e6, 22e6, 60e6, "Pa",
                               "Pressure", "higher_is_safer",
                               "the low end is the layer-normal direction",
                               "supplier data + published anisotropy", "assumed"),
        "glass_transition": _p("glass_transition", 333.0, 328.0, 338.0, "K",
                               "Temperature", "higher_is_safer",
                               "PLA softens badly above this; a part in a car "
                               "in summer reaches it",
                               "supplier data", "assumed"),
        "thermal_conductivity": _p("thermal_conductivity", 0.13, 0.11, 0.16,
                                   "W/(m*K)", "ThermalConductivity", "either",
                                   "20 °C", "supplier data", "assumed"),
        "expansion": _p("expansion", 68e-6, 55e-6, 85e-6, "1/K",
                        "ExpansionCoefficient", "either", "below Tg",
                        "supplier data", "assumed"),
    },
))

_register(Material(
    name="PZT-5H", category="piezoceramic",
    note="Soft PZT: high coupling, low Curie point, and it depoles under drive "
         "field or heat — both of which are operating limits, not properties.",
    properties={
        "density": _p("density", 7500.0, 7450.0, 7600.0, "kg/m^3", "Density",
                      "either", "poled", "supplier data", "assumed"),
        "d33": _p("d33", 593e-12, 550e-12, 650e-12, "m/V", "Dimensionless",
                  "higher_is_safer", "small signal, 20 °C, poled",
                  "supplier data; falls with age and drive", "assumed"),
        "k33": _p("k33", 0.75, 0.72, 0.78, "", "Dimensionless",
                  "higher_is_safer", "thickness mode", "supplier data",
                  "assumed"),
        "curie_temperature": _p("curie_temperature", 466.0, 458.0, 473.0, "K",
                                "Temperature", "higher_is_safer",
                                "depoles irreversibly above roughly half this "
                                "in continuous service",
                                "supplier data", "assumed"),
        "acoustic_impedance": _p("acoustic_impedance", 34.5e6, 33e6, 36e6,
                                 "kg/(m^2*s)", "AcousticImpedance", "either",
                                 "thickness mode; note water is 1.5e6, hence "
                                 "the need for matching layers",
                                 "supplier data", "assumed"),
        "max_drive_field": _p("max_drive_field", 4e5, 3e5, 5e5, "V/m",
                              "ElectricField", "lower_is_safer",
                              "continuous; depoling risk above",
                              "supplier data", "assumed"),
    },
))

_register(Material(
    name="SoftTissue", category="biological",
    note="A stand-in for generic perfused soft tissue. The ranges are wide "
         "because they are real; anyone using the nominal is describing a "
         "person who does not exist.",
    properties={
        "density": _p("density", 1050.0, 1000.0, 1100.0, "kg/m^3", "Density",
                      "either", "in vivo", "IT'IS tissue database", "assumed"),
        "sound_speed": _p("sound_speed", 1540.0, 1450.0, 1620.0, "m/s",
                          "Velocity", "either",
                          "fat is near 1450, muscle near 1580",
                          "IT'IS tissue database", "assumed"),
        # Higher attenuation is protective: it removes energy before the focus.
        # So the conservative end for an exposure argument is the minimum, and
        # the sense that selects the minimum is `higher_is_safer`.
        "attenuation": _p("attenuation", 0.5, 0.3, 1.0, "", "Dimensionless",
                          "higher_is_safer",
                          "dB/cm/MHz; attenuation protects, so the low end of "
                          "the range is the one a safety case must assume",
                          "IT'IS tissue database", "assumed"),
        "perfusion": _p("perfusion", 5e-3, 5e-4, 2e-2, "1/s", "Frequency",
                        "higher_is_safer",
                        "the low end is poorly perfused tissue, which heats "
                        "most",
                        "IT'IS tissue database", "assumed"),
        "specific_heat": _p("specific_heat", 3600.0, 3400.0, 3800.0, "J/(kg*K)",
                            "SpecificHeat", "either", "in vivo",
                            "IT'IS tissue database", "assumed"),
        "electrical_conductivity": _p("electrical_conductivity", 0.5, 0.2, 0.8,
                                      "S/m", "Conductivity", "either",
                                      "strongly frequency dependent; this is "
                                      "roughly 100 kHz",
                                      "Gabriel dielectric data", "assumed"),
    },
))


def material(name: str) -> Material:
    found = MATERIALS.get(name)
    if found is None:
        raise FelError(f"no material {name!r}; known: {sorted(MATERIALS)}")
    return found


def design_property(material_name: str, property_name: str,
                    use: Sense | None = None) -> dict[str, Any]:
    """The conservative end of a property, with the reason it is that end."""

    return material(material_name).property(property_name).design_value(use)


def compare(property_name: str) -> list[dict[str, Any]]:
    """One property across every material that records it."""

    rows = []
    for name, item in sorted(MATERIALS.items()):
        found = item.properties.get(property_name)
        if found is not None:
            rows.append({"material": name, "nominal": found.nominal,
                         "range": [found.minimum, found.maximum],
                         "unit": found.unit, "assurance": found.assurance})
    return rows


LIBRARY = register(Library(
    name=_MODULE,
    summary=("Material property ranges with conditions, provenance and the "
             "assurance each source can support."),
    relations={},
    components=[],
    materials=MATERIALS,
))
