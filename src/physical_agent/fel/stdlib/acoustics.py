"""``FEL.Acoustics`` — propagation, transduction, focusing, exposure limits.

Ultrasound is where the difference between a population statement and a bound
stops being philosophical. Regulatory exposure limits are worst-case limits, so
a derated intensity computed from nominal drive is not evidence of compliance.
The relations here separate the field calculation from the derating and the
limit, and the limit relations refuse to report a pass on non-conservative
inputs.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Acoustics"


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _wavelength(v):
    return v["speed_m_s"] / v["frequency_hz"]


def _impedance(v):
    return v["density_kg_m3"] * v["speed_m_s"]


def _transmission_coefficient(v):
    z1, z2 = v["impedance_a"], v["impedance_b"]
    return 4.0 * z1 * z2 / (z1 + z2) ** 2


def _intensity_from_pressure(v):
    return v["pressure_pa"] ** 2 / (2.0 * v["impedance"])


def _pressure_from_intensity(v):
    return math.sqrt(2.0 * v["intensity_w_m2"] * v["impedance"])


def _attenuation(v):
    db = v["attenuation_db_cm_mhz"] * (v["distance_m"] * 100.0) * \
        (v["frequency_hz"] / 1e6)
    return 10.0 ** (-db / 20.0)


def _mechanical_index(v):
    return (v["peak_negative_pa"] / 1e6) / math.sqrt(v["frequency_hz"] / 1e6)


def _thermal_index(v):
    # TIS for a scanned aperture: acoustic power over the power that raises
    # tissue 1 °C at this frequency.
    return v["acoustic_power_w"] * (v["frequency_hz"] / 1e6) / 210.0


def _focal_gain(v):
    wavelength = v["speed_m_s"] / v["frequency_hz"]
    radius = v["aperture_m"] / 2.0
    return math.pi * radius ** 2 / (wavelength * v["focal_length_m"])


def _focal_width(v):
    wavelength = v["speed_m_s"] / v["frequency_hz"]
    return 1.02 * wavelength * v["focal_length_m"] / v["aperture_m"]


def _depth_of_field(v):
    wavelength = v["speed_m_s"] / v["frequency_hz"]
    f_number = v["focal_length_m"] / v["aperture_m"]
    return 7.0 * wavelength * f_number ** 2


def _grating_lobe_free_pitch(v):
    wavelength = v["speed_m_s"] / v["frequency_hz"]
    return wavelength / (1.0 + abs(math.sin(v["steer_angle_rad"])))


def _absorbed_power_density(v):
    # Absorption coefficient in Np/m from the dB/cm/MHz figure.
    alpha_np = (v["attenuation_db_cm_mhz"] * 100.0
                * (v["frequency_hz"] / 1e6)) / 8.686
    return 2.0 * alpha_np * v["intensity_w_m2"]


def _temperature_rise_rate(v):
    return v["absorbed_w_m3"] / (v["density_kg_m3"] * v["specific_heat_j_kgk"])


LIBRARY = register(Library(
    name=_MODULE,
    summary="Linear propagation, transduction, focusing and exposure indices.",
    relations={
        "wavelength": _relation(
            "wavelength", "Wavelength in a medium.",
            {"speed_m_s": "Velocity", "frequency_hz": "Frequency"},
            "Length", _wavelength, max_assurance="proved",
        ),
        "acoustic_impedance": _relation(
            "acoustic_impedance", "Characteristic impedance ρc.",
            {"density_kg_m3": "Density", "speed_m_s": "Velocity"},
            "AcousticImpedance", _impedance, max_assurance="proved",
        ),
        "interface_transmission": _relation(
            "interface_transmission",
            "Normal-incidence intensity transmission across an interface.",
            {"impedance_a": "AcousticImpedance",
             "impedance_b": "AcousticImpedance"},
            "Dimensionless", _transmission_coefficient,
            [Condition("normal_incidence", lambda v: True,
                       ("normal incidence only; at an angle, refraction and "
                        "mode conversion change this substantially"),
                       severity="downgrade", to="assumed")],
            max_assurance="proved",
        ),
        "intensity_from_pressure": _relation(
            "intensity_from_pressure", "Plane-wave intensity from amplitude.",
            {"pressure_pa": "Pressure", "impedance": "AcousticImpedance"},
            "Intensity", _intensity_from_pressure, max_assurance="proved",
        ),
        "pressure_from_intensity": _relation(
            "pressure_from_intensity", "Plane-wave amplitude from intensity.",
            {"intensity_w_m2": "Intensity", "impedance": "AcousticImpedance"},
            "Pressure", _pressure_from_intensity, max_assurance="proved",
        ),
        "attenuation_factor": _relation(
            "attenuation_factor", "Amplitude surviving a propagation path.",
            {"attenuation_db_cm_mhz": "Dimensionless", "distance_m": "Length",
             "frequency_hz": "Frequency"},
            "Dimensionless", _attenuation,
            [Condition("tissue_scatter", lambda v: False,
                       ("tissue attenuation varies by roughly a factor of two "
                        "between individuals and tissue types; a single "
                        "coefficient is a nominal value"),
                       severity="downgrade", to="assumed")],
        ),
        "mechanical_index": _relation(
            "mechanical_index", "MI — the cavitation exposure index.",
            {"peak_negative_pa": "Pressure", "frequency_hz": "Frequency"},
            "Dimensionless", _mechanical_index,
            [Condition("regulatory_limit",
                       lambda v: ((v["peak_negative_pa"] / 1e6)
                                  / math.sqrt(v["frequency_hz"] / 1e6)) <= 1.9,
                       ("MI exceeds the 1.9 diagnostic limit; above it, "
                        "inertial cavitation is a credible mechanism and the "
                        "linear field model is not conservative"),
                       severity="error")],
            reference="FDA Track 3 diagnostic limit",
        ),
        "thermal_index_soft_tissue": _relation(
            "thermal_index_soft_tissue", "TIS for a scanned aperture.",
            {"acoustic_power_w": "Power", "frequency_hz": "Frequency"},
            "Dimensionless", _thermal_index,
            [Condition("scanned_aperture", lambda v: True,
                       ("the scanned-aperture form; an unscanned beam "
                        "concentrates power and needs the TIS-unscanned form "
                        "instead, which gives a higher index"),
                       severity="downgrade", to="assumed")],
            reference="AIUM/NEMA UD-2",
        ),
        "focal_gain": _relation(
            "focal_gain", "On-axis pressure gain of a focused aperture.",
            {"speed_m_s": "Velocity", "frequency_hz": "Frequency",
             "aperture_m": "Length", "focal_length_m": "Length"},
            "Dimensionless", _focal_gain,
            [Condition("beyond_near_field",
                       lambda v: v["focal_length_m"] >= 0.5 * (
                           math.pi * (v["aperture_m"] / 2.0) ** 2
                           / (v["speed_m_s"] / v["frequency_hz"])),
                       ("the focus lies inside the near field, where the "
                        "on-axis gain formula does not describe the field"),
                       severity="downgrade", to="assumed")],
        ),
        "focal_width": _relation(
            "focal_width", "Lateral −6 dB width at the focus.",
            {"speed_m_s": "Velocity", "frequency_hz": "Frequency",
             "aperture_m": "Length", "focal_length_m": "Length"},
            "Length", _focal_width, reference="1.02·λ·F/D",
        ),
        "depth_of_field": _relation(
            "depth_of_field", "Axial extent of the focal region.",
            {"speed_m_s": "Velocity", "frequency_hz": "Frequency",
             "aperture_m": "Length", "focal_length_m": "Length"},
            "Length", _depth_of_field, reference="7·λ·(F/D)²",
        ),
        "grating_lobe_free_pitch": _relation(
            "grating_lobe_free_pitch",
            "Largest array pitch with no grating lobe at a steer angle.",
            {"speed_m_s": "Velocity", "frequency_hz": "Frequency",
             "steer_angle_rad": "Angle"},
            "Length", _grating_lobe_free_pitch, max_assurance="proved",
            reference="p ≤ λ/(1+|sin θ|)",
        ),
        "absorbed_power_density": _relation(
            "absorbed_power_density", "Volumetric absorption from intensity.",
            {"attenuation_db_cm_mhz": "Dimensionless",
             "frequency_hz": "Frequency", "intensity_w_m2": "Intensity"},
            "PowerDensity", _absorbed_power_density,
            [Condition("absorption_vs_attenuation", lambda v: False,
                       ("attenuation includes scattering, not just absorption; "
                        "using the whole coefficient overstates heating, which "
                        "is conservative for a thermal safety case and wrong "
                        "for an efficiency one"),
                       severity="downgrade", to="assumed")],
        ),
        "temperature_rise_rate": _relation(
            "temperature_rise_rate",
            "Initial heating rate before perfusion responds.",
            {"absorbed_w_m3": "PowerDensity", "density_kg_m3": "Density",
             "specific_heat_j_kgk": "SpecificHeat"},
            "TemperatureRate", _temperature_rise_rate,
            [Condition("no_perfusion", lambda v: True,
                       ("valid only for the first seconds; perfusion and "
                        "conduction dominate after that and this overstates "
                        "the sustained rise"),
                       severity="downgrade", to="assumed")],
        ),
    },
    components=[
        Component(
            name="PiezoElement",
            parameters=[Parameter(name="resonant_frequency",
                                  quantity="Frequency"),
                        Parameter(name="coupling", quantity="Dimensionless"),
                        Parameter(name="capacitance", quantity="Capacitance"),
                        Parameter(name="area", quantity="Area")],
            ports=[Port(name="drive", domain="electrical"),
                   Port(name="face", domain="acoustic"),
                   Port(name="backing", domain="mechanical"),
                   Port(name="case", domain="thermal")],
            note="Four domains at once, which is exactly why a transducer is "
                 "the component that breaks single-domain tooling.",
        ),
        Component(
            name="MatchingLayer",
            parameters=[Parameter(name="thickness", quantity="Length"),
                        Parameter(name="impedance",
                                  quantity="AcousticImpedance")],
            ports=[Port(name="back", domain="acoustic"),
                   Port(name="front", domain="acoustic")],
        ),
        Component(
            name="AcousticMedium",
            parameters=[Parameter(name="density", quantity="Density"),
                        Parameter(name="speed", quantity="Velocity"),
                        Parameter(name="attenuation",
                                  quantity="Dimensionless")],
            ports=[Port(name="near", domain="acoustic"),
                   Port(name="far", domain="acoustic")],
        ),
        Component(
            name="PhasedArray",
            parameters=[Parameter(name="element_count",
                                  quantity="Dimensionless"),
                        Parameter(name="pitch", quantity="Length"),
                        Parameter(name="centre_frequency",
                                  quantity="Frequency")],
            ports=[Port(name="channels", domain="electrical"),
                   Port(name="face", domain="acoustic")],
        ),
    ],
))
