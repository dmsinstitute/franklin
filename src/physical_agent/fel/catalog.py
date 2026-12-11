"""The component catalogue: entries that are more than a CAD model.

A catalogue entry here carries, for one real part:

* geometry — envelope, mounting interface, mass and inertia;
* domain models — electrical, thermal, mechanical, each with its parameters;
* operating limits — the envelope outside which every model above is void;
* uncertainty — which parameters are ranges, and how wide;
* an interface contract — assume/guarantee, ready to compose;
* datasheet provenance — what was read, from which revision, and what was
  measured instead;
* proved properties — facts established once, cited thereafter.

The provenance field is what separates this from a parts spreadsheet. Every
parameter records whether it came from a datasheet typical, a datasheet
guaranteed minimum, or a measurement, because those three support different
claims and the difference is invisible once they are all just numbers. An entry
whose torque constant is a typical value cannot back a worst-case torque
argument, and :meth:`CatalogEntry.audit` says so rather than leaving it to be
noticed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .contracts import Bound, Contract, Property
from .model import ASSURANCE_RANK, Assurance, FelError

#: How a number got into the catalogue, and what it can therefore support.
SourceKind = Literal[
    "datasheet_typical", "datasheet_minimum", "datasheet_maximum",
    "measured", "derived", "estimated",
]

#: The assurance each kind of source can support, at most.
SOURCE_ASSURANCE: dict[str, Assurance] = {
    "datasheet_typical": "assumed",     # a population centre, not a bound
    "datasheet_minimum": "bounded",     # a guaranteed one-sided bound
    "datasheet_maximum": "bounded",
    "measured": "tested",               # this unit, under stated conditions
    "derived": "simulated",
    "estimated": "assumed",
}


@dataclass(frozen=True)
class Spec:
    """One catalogued number, with where it came from."""

    name: str
    nominal: float
    unit: str
    dimension: str
    source: SourceKind = "datasheet_typical"
    minimum: float | None = None
    maximum: float | None = None
    conditions: str = ""
    citation: str = ""

    @property
    def assurance(self) -> Assurance:
        return SOURCE_ASSURANCE.get(self.source, "assumed")

    @property
    def bounds(self) -> tuple[float, float]:
        low = self.minimum if self.minimum is not None else self.nominal
        high = self.maximum if self.maximum is not None else self.nominal
        return (low, high)

    @property
    def is_bounded(self) -> bool:
        return self.minimum is not None or self.maximum is not None

    def to_bound(self) -> Bound:
        low, high = self.bounds
        return Bound(quantity=self.name, lower=low, upper=high, unit=self.unit,
                     dimension=self.dimension, note=self.conditions)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "nominal": self.nominal, "unit": self.unit,
            "range": list(self.bounds), "source": self.source,
            "assurance": self.assurance, "conditions": self.conditions,
            "citation": self.citation,
        }


@dataclass(frozen=True)
class Limit:
    """An operating boundary. Outside it, every model of this part is void."""

    quantity: str
    maximum: float | None = None
    minimum: float | None = None
    unit: str = ""
    consequence: str = ""

    def violated_by(self, value: float) -> str | None:
        if self.maximum is not None and value > self.maximum:
            return (f"{self.quantity} {value:g} {self.unit} exceeds the "
                    f"{self.maximum:g} {self.unit} limit: {self.consequence}")
        if self.minimum is not None and value < self.minimum:
            return (f"{self.quantity} {value:g} {self.unit} is below the "
                    f"{self.minimum:g} {self.unit} limit: {self.consequence}")
        return None


@dataclass(frozen=True)
class ProvedProperty:
    """A fact established once and cited thereafter."""

    statement: str
    method: str
    assurance: Assurance = "proved"
    reference: str = ""


@dataclass
class CatalogEntry:
    """A real part, in every domain it participates in."""

    part_number: str
    manufacturer: str
    category: str
    #: Envelope, mounting and mass; the geometry a layout needs.
    geometry: dict[str, Spec] = field(default_factory=dict)
    #: Per-domain model parameters, keyed by domain then parameter.
    models: dict[str, dict[str, Spec]] = field(default_factory=dict)
    limits: list[Limit] = field(default_factory=list)
    proved: list[ProvedProperty] = field(default_factory=list)
    datasheet: str = ""
    revision: str = ""
    note: str = ""

    # -- lookup --------------------------------------------------------- #

    def spec(self, domain: str, name: str) -> Spec:
        table = self.geometry if domain == "geometry" else \
            self.models.get(domain, {})
        found = table.get(name)
        if found is None:
            raise FelError(
                f"{self.part_number} has no {domain}.{name}; it records "
                f"{sorted(table)}"
            )
        return found

    def within_limits(self, conditions: dict[str, float]) -> dict[str, Any]:
        """Check an operating point against the envelope."""

        violations = []
        for limit in self.limits:
            if limit.quantity in conditions:
                problem = limit.violated_by(conditions[limit.quantity])
                if problem:
                    violations.append(problem)
        unchecked = [limit.quantity for limit in self.limits
                     if limit.quantity not in conditions]
        return {
            "ok": not violations, "violations": violations,
            "unchecked": unchecked,
            "note": (
                "an unchecked limit is not a satisfied one; every model of "
                "this part is void outside the envelope, so an operating point "
                "that does not mention a limit has not cleared it"
                if unchecked else ""
            ),
        }

    # -- the contract --------------------------------------------------- #

    def contract(self) -> Contract:
        """Derive the assume/guarantee contract from limits and specs.

        Limits become assumptions — they are what the part needs of its
        environment. Model parameters become guarantees, each capped at the
        assurance its source supports, which is how a datasheet typical stops
        being able to back a worst-case claim without anyone having to remember.
        """

        assumes = {
            limit.quantity: Bound(
                quantity=limit.quantity, lower=limit.minimum,
                upper=limit.maximum, unit=limit.unit, note=limit.consequence,
                dimension=_dimension_for(limit.quantity, self),
            )
            for limit in self.limits
        }
        guarantees: dict[str, Property] = {}
        for domain, table in sorted(self.models.items()):
            for name, spec in sorted(table.items()):
                guarantees[name] = Property(
                    name=name, bound=spec.to_bound(),
                    assurance=spec.assurance,
                    support=f"{self.part_number} {spec.source} "
                            f"({spec.citation or self.datasheet})",
                )
        return Contract(
            component=self.part_number,
            version=self.revision or "1",
            assumes=assumes, guarantees=guarantees,
            provenance={"datasheet": f"{self.datasheet} rev {self.revision}",
                        "manufacturer": self.manufacturer},
            note=self.note,
        )

    # -- the audit ------------------------------------------------------ #

    def audit(self, for_assurance: Assurance = "bounded") -> dict[str, Any]:
        """Which parameters cannot support a claim at this level, and why.

        This is the question a designer actually has before committing to a
        part: not "what are its numbers" but "which of its numbers will fail me
        when the safety case is written". Asking it early is much cheaper than
        discovering it at the review.
        """

        wanted = ASSURANCE_RANK.get(for_assurance, 0)
        adequate, inadequate = [], []
        for domain, table in sorted(self.models.items()):
            for name, spec in sorted(table.items()):
                row = {"domain": domain, "parameter": name,
                       "source": spec.source, "assurance": spec.assurance,
                       "citation": spec.citation}
                if ASSURANCE_RANK.get(spec.assurance, 0) >= wanted:
                    adequate.append(row)
                else:
                    row["remedy"] = _remedy(spec)
                    inadequate.append(row)
        return {
            "part": self.part_number, "for_assurance": for_assurance,
            "adequate": adequate, "inadequate": inadequate,
            "verdict": (
                f"every catalogued parameter supports a {for_assurance!r} claim"
                if not inadequate else
                f"{len(inadequate)} parameter(s) cannot support a "
                f"{for_assurance!r} claim as catalogued"
            ),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "part_number": self.part_number, "manufacturer": self.manufacturer,
            "category": self.category, "datasheet": self.datasheet,
            "revision": self.revision, "note": self.note,
            "geometry": {k: v.as_dict() for k, v in self.geometry.items()},
            "models": {d: {k: v.as_dict() for k, v in t.items()}
                       for d, t in self.models.items()},
            "limits": [{"quantity": l.quantity, "minimum": l.minimum,
                        "maximum": l.maximum, "unit": l.unit,
                        "consequence": l.consequence} for l in self.limits],
            "proved": [{"statement": p.statement, "method": p.method,
                        "assurance": p.assurance, "reference": p.reference}
                       for p in self.proved],
        }


def _remedy(spec: Spec) -> str:
    if spec.source == "datasheet_typical":
        return ("a typical value describes the middle of a production "
                "population; ask the manufacturer for the guaranteed limit, or "
                "measure a sample and use a tolerance interval")
    if spec.source == "estimated":
        return "measure it, or find a source"
    if spec.source == "derived":
        return ("derived from other catalogued values; it inherits their "
                "assurance and cannot exceed it")
    if spec.source == "measured":
        return ("measured on a sample; a worst-case claim needs either a "
                "guaranteed limit or a tolerance interval over enough units")
    return "no stronger source is recorded"


def _dimension_for(quantity: str, entry: CatalogEntry) -> str:
    for table in [entry.geometry, *entry.models.values()]:
        if quantity in table:
            return table[quantity].dimension
    return _LIMIT_DIMENSIONS.get(quantity, "1")


_LIMIT_DIMENSIONS = {
    "bus_voltage": "Voltage", "voltage": "Voltage", "current": "Current",
    "winding_temperature": "Temperature", "ambient_temperature": "Temperature",
    "case_temperature": "Temperature", "shaft_speed": "AngularVelocity",
    "speed": "AngularVelocity", "torque": "Torque", "radial_load": "Force",
    "axial_load": "Force", "drive_field": "ElectricField",
    "power": "Power", "pressure": "Pressure",
}


# --------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------- #

CATALOG: dict[str, CatalogEntry] = {}


def _register(entry: CatalogEntry) -> CatalogEntry:
    CATALOG[entry.part_number] = entry
    return entry


_register(CatalogEntry(
    part_number="EC-45-flat-136212", manufacturer="maxon", category="motor",
    datasheet="maxon EC 45 flat 70 W", revision="C",
    note=("The worked example of why a catalogue entry is not a CAD model: "
          "this part appears in four domains and its torque constant is a "
          "typical, which is enough for sizing and not enough for a "
          "worst-case thermal argument."),
    geometry={
        "outer_diameter": Spec("outer_diameter", 0.0428, "m", "Length",
                               "datasheet_maximum", maximum=0.0428,
                               citation="dimension drawing"),
        "length": Spec("length", 0.0269, "m", "Length", "datasheet_maximum",
                       maximum=0.0269, citation="dimension drawing"),
        "shaft_diameter": Spec("shaft_diameter", 0.006, "m", "Length",
                               "datasheet_typical", minimum=0.005991,
                               maximum=0.006, conditions="h6 tolerance"),
        "mass": Spec("mass", 0.110, "kg", "Mass", "datasheet_typical"),
        "bolt_circle": Spec("bolt_circle", 0.0335, "m", "Length",
                            "datasheet_typical", conditions="4 × M3"),
    },
    models={
        "electrical": {
            "torque_constant": Spec("torque_constant", 0.0335, "N*m/A",
                                    "TorqueConstant", "datasheet_typical",
                                    conditions="25 °C winding",
                                    citation="datasheet line 12"),
            "winding_resistance": Spec("winding_resistance", 0.608, "ohm",
                                       "Resistance", "datasheet_typical",
                                       conditions="phase to phase, 25 °C"),
            "no_load_current": Spec("no_load_current", 0.151, "A", "Current",
                                    "datasheet_typical", conditions="at 24 V"),
            "kv": Spec("kv", 285.0, "rpm/V", "MotorConstant",
                       "datasheet_typical"),
        },
        "thermal": {
            "winding_to_case_resistance": Spec(
                "winding_to_case_resistance", 1.65, "K/W", "ThermalResistance",
                "datasheet_typical", conditions="still air"),
            "case_to_ambient_resistance": Spec(
                "case_to_ambient_resistance", 14.0, "K/W", "ThermalResistance",
                "datasheet_typical",
                conditions="unmounted, still air; a heatsink or a mounting "
                           "plate changes this by more than a factor of two"),
            "winding_time_constant": Spec("winding_time_constant", 17.6, "s",
                                          "Time", "datasheet_typical"),
        },
        "mechanical": {
            "rotor_inertia": Spec("rotor_inertia", 1.35e-5, "kg*m^2", "Inertia",
                                  "datasheet_typical"),
            "shaft_torque": Spec("shaft_torque", 0.128, "N*m", "Torque",
                                 "datasheet_maximum", minimum=0.0,
                                 maximum=0.128,
                                 conditions="continuous at 25 °C ambient"),
        },
    },
    limits=[
        Limit("bus_voltage", maximum=36.0, minimum=0.0, unit="V",
              consequence="the electronics are rated to 36 V"),
        Limit("winding_temperature", maximum=398.0, unit="K",
              consequence="insulation class; above this the winding fails"),
        Limit("shaft_speed", maximum=1047.0, unit="rad/s",
              consequence="10 000 rpm bearing limit"),
        Limit("radial_load", maximum=28.0, unit="N",
              consequence="bearing life falls off sharply past this"),
    ],
    proved=[
        ProvedProperty(
            statement="kt = 60/(2π·Kv) holds to 0.4% for this entry",
            method="FEL.Electrical.kv_to_torque_constant against the "
                   "catalogued kt and Kv",
            assurance="proved",
            reference="checked at catalogue build; both are typicals, so the "
                      "agreement is of the constants, not of any unit",
        ),
    ],
))

_register(CatalogEntry(
    part_number="GP-42-C-203127", manufacturer="maxon", category="gearbox",
    datasheet="maxon planetary gearhead GP 42 C", revision="B",
    geometry={
        "outer_diameter": Spec("outer_diameter", 0.042, "m", "Length",
                               "datasheet_maximum", maximum=0.042),
        "length": Spec("length", 0.0555, "m", "Length", "datasheet_maximum",
                       maximum=0.0555),
        "mass": Spec("mass", 0.26, "kg", "Mass", "datasheet_typical"),
    },
    models={
        "mechanical": {
            "ratio": Spec("ratio", 5.0, "", "Dimensionless",
                          "datasheet_minimum", minimum=5.0, maximum=5.0,
                          conditions="exact tooth count, not a fit"),
            "efficiency": Spec("efficiency", 0.90, "", "Dimensionless",
                               "datasheet_minimum", minimum=0.90, maximum=0.95,
                               conditions="single stage, at rated torque"),
            "backlash": Spec("backlash", 0.0175, "rad", "Angle",
                             "datasheet_maximum", maximum=0.0175,
                             conditions="no load, new"),
            "inertia": Spec("inertia", 6.4e-6, "kg*m^2", "Inertia",
                            "datasheet_typical",
                            conditions="referred to the input shaft"),
        },
    },
    limits=[
        Limit("torque", maximum=7.5, unit="N*m",
              consequence="continuous output torque rating"),
        Limit("shaft_speed", maximum=838.0, unit="rad/s",
              consequence="8000 rpm input speed limit"),
    ],
))

_register(CatalogEntry(
    part_number="608-2RS", manufacturer="generic", category="bearing",
    datasheet="deep groove ball bearing 608", revision="—",
    note="A commodity part, catalogued to show that commodity does not mean "
         "unspecified: the capacity is a standard minimum and the friction is "
         "an estimate, and only one of those can carry a load case.",
    geometry={
        "bore": Spec("bore", 0.008, "m", "Length", "datasheet_minimum",
                     minimum=0.008, maximum=0.008008, conditions="ISO P6"),
        "outer_diameter": Spec("outer_diameter", 0.022, "m", "Length",
                               "datasheet_maximum", maximum=0.022),
        "width": Spec("width", 0.007, "m", "Length", "datasheet_maximum",
                      maximum=0.007),
        "mass": Spec("mass", 0.012, "kg", "Mass", "datasheet_typical"),
    },
    models={
        "mechanical": {
            "dynamic_capacity": Spec("dynamic_capacity", 3350.0, "N", "Force",
                                     "datasheet_minimum", minimum=3350.0,
                                     conditions="ISO 281 basic rating"),
            "static_capacity": Spec("static_capacity", 1370.0, "N", "Force",
                                    "datasheet_minimum", minimum=1370.0),
            "friction_torque": Spec("friction_torque", 1.5e-3, "N*m", "Torque",
                                    "estimated",
                                    conditions="sealed, grease, low speed; "
                                               "varies several-fold with "
                                               "temperature and fill"),
        },
    },
    limits=[
        Limit("shaft_speed", maximum=1780.0, unit="rad/s",
              consequence="17 000 rpm sealed limit"),
        Limit("radial_load", maximum=1370.0, unit="N",
              consequence="static capacity; beyond it the races brinell"),
    ],
))


def entry(part_number: str) -> CatalogEntry:
    found = CATALOG.get(part_number)
    if found is None:
        raise FelError(
            f"no catalogue entry {part_number!r}; known: {sorted(CATALOG)}"
        )
    return found


def search(term: str = "", category: str = "") -> list[dict[str, Any]]:
    needle = term.lower()
    return [
        {"part_number": item.part_number, "manufacturer": item.manufacturer,
         "category": item.category, "datasheet": item.datasheet,
         "domains": sorted(item.models)}
        for item in CATALOG.values()
        if (not category or item.category == category)
        and (not needle or needle in item.part_number.lower()
             or needle in item.manufacturer.lower()
             or needle in item.category.lower())
    ]
