"""``FEL.Thermal`` — conduction, convection, radiation, transient response.

Convection correlations are the place engineering hides its uncertainty. A
Nusselt correlation fitted to ±25% is routinely used as if it were exact, and
the resulting margin is imaginary. Every correlation here declares its fit
scatter and downgrades its own assurance accordingly, so a thermal margin built
on one cannot be reported as bounded.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Thermal"

STEFAN_BOLTZMANN = 5.670374419e-8


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


CORRELATION_SCATTER = Condition(
    name="correlation_scatter", test=lambda v: False,
    message=("empirical convection correlations carry roughly ±25% scatter "
             "against the data they were fitted to; a margin computed from one "
             "is not a bound"),
    severity="downgrade", to="assumed",
)


def _conduction(v):
    return (v["conductivity_w_mk"] * v["area_m2"]
            * v["delta_t_k"] / v["thickness_m"])


def _conduction_resistance(v):
    return v["thickness_m"] / (v["conductivity_w_mk"] * v["area_m2"])


def _convection(v):
    return v["coefficient_w_m2k"] * v["area_m2"] * v["delta_t_k"]


def _radiation(v):
    hot = v["surface_k"]
    cold = v["ambient_k"]
    return v["emissivity"] * STEFAN_BOLTZMANN * v["area_m2"] * (
        hot ** 4 - cold ** 4)


def _radiation_linearised(v):
    mean = (v["surface_k"] + v["ambient_k"]) / 2.0
    return 4.0 * v["emissivity"] * STEFAN_BOLTZMANN * mean ** 3


def _natural_convection_vertical(v):
    # Churchill–Chu, laminar branch, for a vertical plate in air.
    beta = 1.0 / ((v["surface_k"] + v["ambient_k"]) / 2.0)
    nu = 1.6e-5
    alpha = 2.2e-5
    conductivity = 0.026
    rayleigh = (9.81 * beta * abs(v["surface_k"] - v["ambient_k"])
                * v["height_m"] ** 3) / (nu * alpha)
    nusselt = 0.68 + (0.670 * rayleigh ** 0.25) / (
        1.0 + (0.492 / 0.71) ** (9.0 / 16.0)) ** (4.0 / 9.0)
    return nusselt * conductivity / v["height_m"]


def _forced_convection_flat_plate(v):
    nu = 1.6e-5
    conductivity = 0.026
    reynolds = v["velocity_m_s"] * v["length_m"] / nu
    nusselt = 0.664 * reynolds ** 0.5 * 0.71 ** (1.0 / 3.0)
    return nusselt * conductivity / v["length_m"]


def _time_constant(v):
    return v["mass_kg"] * v["specific_heat_j_kgk"] * v["resistance_k_w"]


def _lumped_rise(v):
    tau = v["mass_kg"] * v["specific_heat_j_kgk"] * v["resistance_k_w"]
    steady = v["power_w"] * v["resistance_k_w"]
    return steady * (1.0 - math.exp(-v["time_s"] / tau))


def _biot(v):
    return (v["coefficient_w_m2k"] * v["characteristic_length_m"]
            / v["conductivity_w_mk"])


def _heatsink_rise(v):
    return v["power_w"] * v["thermal_resistance_k_w"]


def _thermal_expansion(v):
    return v["length_m"] * v["expansion_per_k"] * v["delta_t_k"]


LIBRARY = register(Library(
    name=_MODULE,
    summary="Conduction, convection, radiation and lumped transients.",
    relations={
        "conduction_heat_flow": _relation(
            "conduction_heat_flow", "Fourier conduction through a slab.",
            {"conductivity_w_mk": "ThermalConductivity", "area_m2": "Area",
             "delta_t_k": "Temperature", "thickness_m": "Length"},
            "Power", _conduction, max_assurance="proved",
            reference="Fourier, kAΔT/L",
        ),
        "conduction_resistance": _relation(
            "conduction_resistance", "Thermal resistance of a slab.",
            {"thickness_m": "Length", "conductivity_w_mk": "ThermalConductivity",
             "area_m2": "Area"},
            "ThermalResistance", _conduction_resistance, max_assurance="proved",
        ),
        "convection_heat_flow": _relation(
            "convection_heat_flow", "Newton cooling at a stated coefficient.",
            {"coefficient_w_m2k": "HeatTransferCoefficient", "area_m2": "Area",
             "delta_t_k": "Temperature"},
            "Power", _convection,
        ),
        "radiation_heat_flow": _relation(
            "radiation_heat_flow", "Grey-body exchange with a large enclosure.",
            {"emissivity": "Dimensionless", "area_m2": "Area",
             "surface_k": "Temperature", "ambient_k": "Temperature"},
            "Power", _radiation,
            [Condition("absolute_temperature",
                       lambda v: v["surface_k"] > 0 and v["ambient_k"] > 0,
                       ("radiation is fourth-power in absolute temperature; a "
                        "Celsius value here is off by a factor of ten thousand"),
                       severity="error"),
             Condition("emissivity_range",
                       lambda v: 0.0 < v["emissivity"] <= 1.0,
                       "emissivity must lie in (0, 1]", severity="error")],
            reference="Stefan–Boltzmann",
        ),
        "radiation_linear_coefficient": _relation(
            "radiation_linear_coefficient",
            "Radiation as an equivalent convection coefficient.",
            {"emissivity": "Dimensionless", "surface_k": "Temperature",
             "ambient_k": "Temperature"},
            "HeatTransferCoefficient", _radiation_linearised,
            [Condition("small_difference",
                       lambda v: abs(v["surface_k"] - v["ambient_k"])
                       < 0.25 * v["ambient_k"],
                       ("linearisation assumes a small temperature difference; "
                        "beyond about a quarter of the ambient it "
                        "underestimates the exchange"),
                       severity="downgrade", to="assumed")],
        ),
        "natural_convection_vertical_plate": _relation(
            "natural_convection_vertical_plate",
            "Churchill–Chu coefficient for a vertical plate in air.",
            {"surface_k": "Temperature", "ambient_k": "Temperature",
             "height_m": "Length"},
            "HeatTransferCoefficient", _natural_convection_vertical,
            [CORRELATION_SCATTER,
             Condition("air_only", lambda v: True,
                       "fluid properties are hard-coded for air near 300 K",
                       severity="downgrade", to="assumed")],
            reference="Churchill & Chu 1975",
        ),
        "forced_convection_flat_plate": _relation(
            "forced_convection_flat_plate",
            "Laminar forced convection over a flat plate in air.",
            {"velocity_m_s": "Velocity", "length_m": "Length"},
            "HeatTransferCoefficient", _forced_convection_flat_plate,
            [CORRELATION_SCATTER,
             Condition("laminar",
                       lambda v: v["velocity_m_s"] * v["length_m"] / 1.6e-5
                       < 5e5,
                       ("Reynolds number exceeds 5e5, so the boundary layer is "
                        "turbulent and the laminar correlation understates the "
                        "coefficient"),
                       severity="error")],
            reference="Nu = 0.664·Re^0.5·Pr^(1/3)",
        ),
        "lumped_time_constant": _relation(
            "lumped_time_constant", "Thermal time constant of a lumped mass.",
            {"mass_kg": "Mass", "specific_heat_j_kgk": "SpecificHeat",
             "resistance_k_w": "ThermalResistance"},
            "Time", _time_constant, max_assurance="proved",
        ),
        "lumped_temperature_rise": _relation(
            "lumped_temperature_rise",
            "Rise of a lumped mass after a step in dissipation.",
            {"power_w": "Power", "resistance_k_w": "ThermalResistance",
             "mass_kg": "Mass", "specific_heat_j_kgk": "SpecificHeat",
             "time_s": "Time"},
            "Temperature", _lumped_rise,
        ),
        "biot_number": _relation(
            "biot_number", "Whether a lumped model is admissible at all.",
            {"coefficient_w_m2k": "HeatTransferCoefficient",
             "characteristic_length_m": "Length",
             "conductivity_w_mk": "ThermalConductivity"},
            "Dimensionless", _biot,
            [Condition("lumped_admissible",
                       lambda v: (v["coefficient_w_m2k"]
                                  * v["characteristic_length_m"]
                                  / v["conductivity_w_mk"]) < 0.1,
                       ("Biot number is above 0.1, so the body does not have a "
                        "single temperature and every lumped result about it "
                        "describes something that does not exist"),
                       severity="downgrade", to="assumed")],
            max_assurance="proved",
        ),
        "heatsink_temperature_rise": _relation(
            "heatsink_temperature_rise",
            "Rise across a heatsink at its rated resistance.",
            {"power_w": "Power", "thermal_resistance_k_w": "ThermalResistance"},
            "Temperature", _heatsink_rise,
            [Condition("rated_conditions", lambda v: False,
                       ("a heatsink's rated thermal resistance holds at its "
                        "rated airflow and orientation; neither is captured "
                        "here"),
                       severity="downgrade", to="assumed")],
        ),
        "thermal_expansion": _relation(
            "thermal_expansion", "Free length change over a temperature span.",
            {"length_m": "Length", "expansion_per_k": "ExpansionCoefficient",
             "delta_t_k": "Temperature"},
            "Length", _thermal_expansion, max_assurance="proved",
        ),
    },
    components=[
        Component(
            name="ThermalMass",
            parameters=[Parameter(name="mass", quantity="Mass"),
                        Parameter(name="specific_heat", quantity="SpecificHeat")],
            ports=[Port(name="node", domain="thermal")],
        ),
        Component(
            name="ThermalResistance",
            parameters=[Parameter(name="resistance",
                                  quantity="ThermalResistance")],
            ports=[Port(name="hot", domain="thermal"),
                   Port(name="cold", domain="thermal")],
        ),
        Component(
            name="Heatsink",
            parameters=[Parameter(name="thermal_resistance",
                                  quantity="ThermalResistance"),
                        Parameter(name="rated_airflow", quantity="Velocity")],
            ports=[Port(name="base", domain="thermal"),
                   Port(name="ambient", domain="thermal")],
        ),
        Component(
            name="Ambient",
            parameters=[Parameter(name="temperature", quantity="Temperature")],
            ports=[Port(name="node", domain="thermal")],
        ),
    ],
))
