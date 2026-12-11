"""``FEL.Bioengineering`` — tissue response, exposure limits, biocompatibility.

This is the domain where the assurance ladder stops being an engineering
nicety. A safety margin on a person cannot rest on a nominal tissue property,
because tissue properties vary between people by more than the margins usually
allow. Every property-dependent relation here takes a range rather than a value,
and the exposure-limit relations refuse to report compliance from a nominal
input at all — they say what conservative input would be needed instead.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Bioengineering"

#: Inter-subject variation, the reason nominal tissue values do not bound.
POPULATION_VARIATION = Condition(
    name="inter_subject_variation", test=lambda v: False,
    message=("tissue properties vary substantially between individuals and "
             "with age, perfusion state and pathology; a result computed from "
             "nominal properties describes a nominal person, and no person is "
             "nominal"),
    severity="downgrade", to="assumed",
)


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _perfusion_length(v):
    """Distance over which perfusion, rather than conduction, carries heat."""

    return math.sqrt(v["tissue_conductivity_w_mk"]
                     / (v["blood_density_kg_m3"]
                        * v["blood_specific_heat_j_kgk"]
                        * v["perfusion_s_inv"]))


def _pennes_steady_rise(v):
    # Steady rise where perfusion balances deposition.
    return v["absorbed_w_m3"] / (
        v["blood_density_kg_m3"] * v["blood_specific_heat_j_kgk"]
        * v["perfusion_s_inv"])


def _conduction_limited_rise(v):
    # Steady rise at the centre of a uniformly heated sphere in an infinite
    # conducting medium: q·a²/(6k) inside plus q·a²/(3k) outside.
    radius = v["characteristic_length_m"] / 2.0
    return (v["absorbed_w_m3"] * radius ** 2) / (2.0 * v["tissue_conductivity_w_mk"])


def _thermal_dose_cem43(v):
    r = 0.5 if v["temperature_c"] >= 43.0 else 0.25
    return v["duration_s"] / 60.0 * r ** (43.0 - v["temperature_c"])


def _sar(v):
    return v["conductivity_s_m"] * v["field_v_m"] ** 2 / (
        2.0 * v["density_kg_m3"])


def _current_density(v):
    return v["current_a"] / v["electrode_area_m2"]


def _charge_per_phase(v):
    return v["current_a"] * v["pulse_width_s"]


def _shannon_k(v):
    # log(Q/A) = k − log(Q); the damage boundary from Shannon 1992.
    charge_per_phase = v["current_a"] * v["pulse_width_s"]
    density = charge_per_phase / v["electrode_area_m2"]
    return math.log10(density * 1e2) + math.log10(charge_per_phase * 1e6)


def _tissue_impedance(v):
    return v["resistivity_ohm_m"] * v["path_length_m"] / v["area_m2"]


def _leakage_current(v):
    return v["mains_voltage_v"] / v["isolation_impedance_ohm"]


def _activating_function(v):
    # Second spatial difference of extracellular potential along an axon.
    return (v["potential_previous_v"] - 2.0 * v["potential_node_v"]
            + v["potential_next_v"]) / v["node_spacing_m"] ** 2


def _strength_duration(v):
    return v["rheobase_a"] * (1.0 + v["chronaxie_s"] / v["pulse_width_s"])


def _implant_heating_limit(v):
    return v["surface_area_m2"] * v["allowed_flux_w_m2"]


LIBRARY = register(Library(
    name=_MODULE,
    summary="Tissue heating, stimulation limits, electrical safety.",
    relations={
        "pennes_steady_temperature_rise": _relation(
            "pennes_steady_temperature_rise",
            "Perfusion-limited steady rise from volumetric absorption.",
            {"absorbed_w_m3": "PowerDensity", "blood_density_kg_m3": "Density",
             "blood_specific_heat_j_kgk": "SpecificHeat",
             "perfusion_s_inv": "Frequency",
             "characteristic_length_m": "Length",
             "tissue_conductivity_w_mk": "ThermalConductivity"},
            "Temperature", _pennes_steady_rise,
            [POPULATION_VARIATION,
             Condition("perfusion_positive",
                       lambda v: v["perfusion_s_inv"] > 0,
                       ("zero perfusion has no steady state; avascular tissue "
                        "needs the conduction-limited form instead"),
                       severity="error"),
             # The condition that actually bites. Perfusion only carries heat
             # away over distances comparable to its own length scale; a focal
             # spot far smaller than that is cooled by conduction, and the
             # perfusion-only steady state overstates its rise by orders of
             # magnitude — 1454 K for a 1.8 mm ultrasound focus, in the case
             # that prompted this condition.
             Condition("larger_than_perfusion_length",
                       lambda v: v["characteristic_length_m"]
                       >= _perfusion_length(v),
                       ("the heated region is smaller than the perfusion "
                        "length scale, so conduction removes the heat and "
                        "perfusion barely participates; this relation is not "
                        "applicable and overstates the rise by orders of "
                        "magnitude — use conduction_limited_temperature_rise"),
                       severity="error")],
            reference="Pennes bioheat, perfusion term only",
        ),
        "perfusion_length_scale": _relation(
            "perfusion_length_scale",
            "Distance beyond which perfusion outcompetes conduction.",
            {"tissue_conductivity_w_mk": "ThermalConductivity",
             "blood_density_kg_m3": "Density",
             "blood_specific_heat_j_kgk": "SpecificHeat",
             "perfusion_s_inv": "Frequency"},
            "Length", _perfusion_length,
            [Condition("perfusion_positive",
                       lambda v: v["perfusion_s_inv"] > 0,
                       "undefined at zero perfusion", severity="error")],
            max_assurance="proved",
            reference="√(k/ρ_b c_b ω_b); it decides which relation applies",
        ),
        "conduction_limited_temperature_rise": _relation(
            "conduction_limited_temperature_rise",
            "Centre rise of a small heated region cooled by conduction.",
            {"absorbed_w_m3": "PowerDensity",
             "characteristic_length_m": "Length",
             "tissue_conductivity_w_mk": "ThermalConductivity"},
            "Temperature", _conduction_limited_rise,
            [POPULATION_VARIATION,
             Condition("steady_state", lambda v: True,
                       ("the steady value; a short exposure does not reach it, "
                        "so this is conservative for pulsed operation"),
                       severity="downgrade", to="assumed")],
            reference="uniformly heated sphere in an infinite medium",
        ),
        "thermal_dose_cem43": _relation(
            "thermal_dose_cem43",
            "Cumulative equivalent minutes at 43 °C.",
            {"temperature_c": "Temperature", "duration_s": "Time"},
            "Time", _thermal_dose_cem43,
            [POPULATION_VARIATION,
             Condition("dose_range",
                       lambda v: 37.0 <= v["temperature_c"] <= 57.0,
                       ("the CEM43 conversion is fitted between about 37 and "
                        "57 °C; outside that the R value does not hold"),
                       severity="error")],
            reference="Sapareto & Dewey 1984",
        ),
        "specific_absorption_rate": _relation(
            "specific_absorption_rate", "SAR from an internal electric field.",
            {"conductivity_s_m": "Conductivity", "field_v_m": "ElectricField",
             "density_kg_m3": "Density"},
            "SpecificPower", _sar,
            [POPULATION_VARIATION], reference="σE²/2ρ",
        ),
        "electrode_current_density": _relation(
            "electrode_current_density", "Current density at an electrode.",
            {"current_a": "Current", "electrode_area_m2": "Area"},
            "CurrentDensity", _current_density, max_assurance="proved",
        ),
        "charge_per_phase": _relation(
            "charge_per_phase", "Charge injected in one stimulation phase.",
            {"current_a": "Current", "pulse_width_s": "Time"},
            "Charge", _charge_per_phase, max_assurance="proved",
        ),
        "shannon_damage_index": _relation(
            "shannon_damage_index",
            "Shannon k: above 1.5, stimulation damages tissue.",
            {"current_a": "Current", "pulse_width_s": "Time",
             "electrode_area_m2": "Area"},
            "Dimensionless", _shannon_k,
            [Condition("below_damage_threshold",
                       lambda v: (math.log10(
                           (v["current_a"] * v["pulse_width_s"]
                            / v["electrode_area_m2"]) * 1e2)
                           + math.log10(v["current_a"] * v["pulse_width_s"]
                                        * 1e6)) < 1.5,
                       ("the Shannon index is at or above 1.5, the empirical "
                        "boundary above which stimulation produces "
                        "histological damage"),
                       severity="error"),
             Condition("fitted_to_cortex", lambda v: False,
                       ("the Shannon boundary was fitted to cat cortex with "
                        "specific electrode materials; other tissue and other "
                        "materials move it"),
                       severity="downgrade", to="assumed")],
            reference="Shannon 1992",
        ),
        "tissue_path_impedance": _relation(
            "tissue_path_impedance", "Bulk resistance of a tissue path.",
            {"resistivity_ohm_m": "Resistivity", "path_length_m": "Length",
             "area_m2": "Area"},
            "Resistance", _tissue_impedance,
            [POPULATION_VARIATION,
             Condition("frequency_dependence", lambda v: False,
                       ("tissue impedance falls with frequency by more than an "
                        "order of magnitude across the audio-to-RF band; a "
                        "single resistivity implies a single frequency"),
                       severity="downgrade", to="assumed")],
        ),
        "patient_leakage_current": _relation(
            "patient_leakage_current",
            "Leakage through an isolation barrier at mains potential.",
            {"mains_voltage_v": "Voltage", "isolation_impedance_ohm":
             "Resistance"},
            "Current", _leakage_current,
            [Condition("iec_60601_limit",
                       lambda v: v["mains_voltage_v"]
                       / v["isolation_impedance_ohm"] <= 10e-6,
                       ("leakage exceeds the 10 µA IEC 60601-1 limit for a "
                        "type CF applied part under normal condition"),
                       severity="error")],
            max_assurance="proved", reference="IEC 60601-1",
        ),
        "activating_function": _relation(
            "activating_function",
            "Second difference of extracellular potential along an axon.",
            {"potential_previous_v": "Voltage", "potential_node_v": "Voltage",
             "potential_next_v": "Voltage", "node_spacing_m": "Length"},
            "ElectricFieldGradient", _activating_function,
            [Condition("myelinated_only", lambda v: True,
                       ("the nodal activating function assumes a myelinated "
                        "fibre with discrete nodes; unmyelinated fibres need "
                        "the continuous cable form"),
                       severity="downgrade", to="assumed")],
            reference="Rattay 1986",
        ),
        "strength_duration_threshold": _relation(
            "strength_duration_threshold",
            "Stimulation threshold current at a pulse width.",
            {"rheobase_a": "Current", "chronaxie_s": "Time",
             "pulse_width_s": "Time"},
            "Current", _strength_duration,
            [POPULATION_VARIATION], reference="Lapicque",
        ),
        "implant_surface_heating_limit": _relation(
            "implant_surface_heating_limit",
            "Power an implant may dissipate at a permitted surface flux.",
            {"surface_area_m2": "Area", "allowed_flux_w_m2": "PowerFlux"},
            "Power", _implant_heating_limit,
            [Condition("iso_14708_flux",
                       lambda v: v["allowed_flux_w_m2"] <= 40.0,
                       ("ISO 14708-1 limits implant surface heating to 2 K "
                        "above surroundings, which corresponds to roughly "
                        "40 W/m² in perfused tissue; a higher permitted flux "
                        "needs its own justification"),
                       severity="error")],
            reference="ISO 14708-1",
        ),
    },
    components=[
        Component(
            name="TissueVolume",
            parameters=[Parameter(name="density", quantity="Density"),
                        Parameter(name="specific_heat",
                                  quantity="SpecificHeat"),
                        Parameter(name="perfusion", quantity="Frequency"),
                        Parameter(name="conductivity",
                                  quantity="Conductivity")],
            ports=[Port(name="acoustic", domain="acoustic"),
                   Port(name="thermal", domain="thermal"),
                   Port(name="electrical", domain="electrical")],
            note="Three domains, because tissue is where acoustic, electrical "
                 "and thermal effects meet and the interaction is the point.",
        ),
        Component(
            name="StimulationElectrode",
            parameters=[Parameter(name="area", quantity="Area"),
                        Parameter(name="charge_capacity",
                                  quantity="ChargeDensity"),
                        Parameter(name="material", quantity="Dimensionless")],
            ports=[Port(name="lead", domain="electrical"),
                   Port(name="tissue", domain="electrical")],
        ),
        Component(
            name="IsolationBarrier",
            parameters=[Parameter(name="impedance", quantity="Resistance"),
                        Parameter(name="withstand_voltage", quantity="Voltage")],
            ports=[Port(name="mains_side", domain="electrical"),
                   Port(name="patient_side", domain="electrical")],
        ),
    ],
))
