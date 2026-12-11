"""``FEL.Fluid`` — internal flow, pumps, cooling loops, pneumatics.

The regime conditions here are unusually load-bearing. Nearly every closed-form
result in internal flow is valid in laminar *or* turbulent flow and nowhere
else, and the transition band between them is where real cooling loops sit. A
Hagen–Poiseuille pressure drop applied at Reynolds 5000 is not approximately
right; it is off by a factor of several, in the optimistic direction.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Fluid"


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="simulated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _reynolds(v):
    return (v["density_kg_m3"] * v["velocity_m_s"] * v["diameter_m"]
            / v["viscosity_pa_s"])


def _laminar_pressure_drop(v):
    return (128.0 * v["viscosity_pa_s"] * v["length_m"] * v["flow_m3_s"]
            / (math.pi * v["diameter_m"] ** 4))


def _darcy_friction_turbulent(v):
    # Haaland, explicit and within 2% of Colebrook.
    relative = v["roughness_m"] / v["diameter_m"]
    return (-1.8 * math.log10((relative / 3.7) ** 1.11
                              + 6.9 / v["reynolds"])) ** -2


def _darcy_pressure_drop(v):
    return (v["friction_factor"] * (v["length_m"] / v["diameter_m"])
            * 0.5 * v["density_kg_m3"] * v["velocity_m_s"] ** 2)


def _minor_loss(v):
    return v["loss_coefficient"] * 0.5 * v["density_kg_m3"] * \
        v["velocity_m_s"] ** 2


def _pump_power(v):
    return v["flow_m3_s"] * v["pressure_rise_pa"] / v["efficiency"]


def _heat_removed(v):
    return (v["flow_m3_s"] * v["density_kg_m3"] * v["specific_heat_j_kgk"]
            * v["delta_t_k"])


def _dittus_boelter(v):
    prandtl = v["viscosity_pa_s"] * v["specific_heat_j_kgk"] / \
        v["conductivity_w_mk"]
    nusselt = 0.023 * v["reynolds"] ** 0.8 * prandtl ** 0.4
    return nusselt * v["conductivity_w_mk"] / v["diameter_m"]


def _orifice_flow(v):
    area = math.pi * (v["diameter_m"] / 2.0) ** 2
    return (v["discharge_coefficient"] * area
            * math.sqrt(2.0 * v["pressure_drop_pa"] / v["density_kg_m3"]))


def _npsh_available(v):
    return ((v["suction_pressure_pa"] - v["vapour_pressure_pa"])
            / (v["density_kg_m3"] * 9.81)) + v["static_head_m"]


def _cylinder_force(v):
    area = math.pi * (v["bore_m"] / 2.0) ** 2
    return v["pressure_pa"] * area


def _pipe_velocity(v):
    return v["flow_m3_s"] / (math.pi * (v["diameter_m"] / 2.0) ** 2)


LIBRARY = register(Library(
    name=_MODULE,
    summary="Internal flow, friction, pumps, cooling loops and pneumatics.",
    relations={
        "reynolds_number": _relation(
            "reynolds_number", "Pipe Reynolds number — decides every regime.",
            {"density_kg_m3": "Density", "velocity_m_s": "Velocity",
             "diameter_m": "Length", "viscosity_pa_s": "Viscosity"},
            "Dimensionless", _reynolds, max_assurance="proved",
        ),
        "laminar_pressure_drop": _relation(
            "laminar_pressure_drop", "Hagen–Poiseuille drop in a round pipe.",
            {"viscosity_pa_s": "Viscosity", "length_m": "Length",
             "flow_m3_s": "VolumeFlow", "diameter_m": "Length",
             "reynolds": "Dimensionless"},
            "Pressure", _laminar_pressure_drop,
            [Condition("laminar", lambda v: v["reynolds"] < 2300.0,
                       ("Hagen–Poiseuille holds only below Reynolds 2300; in "
                        "transitional or turbulent flow it understates the drop "
                        "several-fold, which sizes the pump too small"),
                       severity="error")],
            max_assurance="proved", reference="128μLQ/πD⁴",
        ),
        "darcy_friction_factor": _relation(
            "darcy_friction_factor", "Haaland friction factor, turbulent flow.",
            {"roughness_m": "Length", "diameter_m": "Length",
             "reynolds": "Dimensionless"},
            "Dimensionless", _darcy_friction_turbulent,
            [Condition("turbulent", lambda v: v["reynolds"] >= 4000.0,
                       ("the Haaland correlation is for fully turbulent flow; "
                        "below Reynolds 4000 use the laminar relation"),
                       severity="error"),
             Condition("fit_scatter", lambda v: False,
                       "explicit friction fits sit within about 2% of Colebrook",
                       severity="downgrade", to="assumed")],
            reference="Haaland 1983",
        ),
        "darcy_pressure_drop": _relation(
            "darcy_pressure_drop", "Darcy–Weisbach drop from a friction factor.",
            {"friction_factor": "Dimensionless", "length_m": "Length",
             "diameter_m": "Length", "density_kg_m3": "Density",
             "velocity_m_s": "Velocity"},
            "Pressure", _darcy_pressure_drop, max_assurance="proved",
        ),
        "minor_loss": _relation(
            "minor_loss", "Fitting loss from a K factor.",
            {"loss_coefficient": "Dimensionless", "density_kg_m3": "Density",
             "velocity_m_s": "Velocity"},
            "Pressure", _minor_loss,
            [Condition("k_from_handbook", lambda v: False,
                       ("K factors are handbook values with wide scatter and "
                        "depend on the approach flow; in a compact manifold "
                        "they dominate the total loss"),
                       severity="downgrade", to="assumed")],
        ),
        "pump_shaft_power": _relation(
            "pump_shaft_power", "Shaft power for a flow against a head.",
            {"flow_m3_s": "VolumeFlow", "pressure_rise_pa": "Pressure",
             "efficiency": "Dimensionless"},
            "Power", _pump_power,
            [Condition("efficiency_range",
                       lambda v: 0.0 < v["efficiency"] <= 1.0,
                       "efficiency must lie in (0, 1]", severity="error")],
            max_assurance="proved",
        ),
        "coolant_heat_removed": _relation(
            "coolant_heat_removed", "Heat carried by a coolant stream.",
            {"flow_m3_s": "VolumeFlow", "density_kg_m3": "Density",
             "specific_heat_j_kgk": "SpecificHeat", "delta_t_k": "Temperature"},
            "Power", _heat_removed, max_assurance="proved",
            reference="ṁ·cp·ΔT",
        ),
        "dittus_boelter_coefficient": _relation(
            "dittus_boelter_coefficient",
            "Turbulent internal convection coefficient.",
            {"reynolds": "Dimensionless", "viscosity_pa_s": "Viscosity",
             "specific_heat_j_kgk": "SpecificHeat",
             "conductivity_w_mk": "ThermalConductivity",
             "diameter_m": "Length"},
            "HeatTransferCoefficient", _dittus_boelter,
            [Condition("turbulent", lambda v: v["reynolds"] >= 10000.0,
                       ("Dittus–Boelter is fitted for Reynolds above 10⁴; below "
                        "that it does not apply"),
                       severity="error"),
             Condition("fit_scatter", lambda v: False,
                       "the correlation carries roughly ±25% scatter",
                       severity="downgrade", to="assumed")],
            reference="Nu = 0.023·Re^0.8·Pr^0.4",
        ),
        "orifice_flow": _relation(
            "orifice_flow", "Incompressible flow through a sharp orifice.",
            {"discharge_coefficient": "Dimensionless", "diameter_m": "Length",
             "pressure_drop_pa": "Pressure", "density_kg_m3": "Density"},
            "VolumeFlow", _orifice_flow,
            [Condition("incompressible", lambda v: True,
                       ("incompressible form; for a gas above about 10% "
                        "pressure ratio the compressible relation applies and "
                        "this overstates the flow"),
                       severity="downgrade", to="assumed")],
        ),
        "npsh_available": _relation(
            "npsh_available", "Net positive suction head available at a pump.",
            {"suction_pressure_pa": "Pressure", "vapour_pressure_pa": "Pressure",
             "density_kg_m3": "Density", "static_head_m": "Length"},
            "Length", _npsh_available,
            [Condition("above_vapour",
                       lambda v: v["suction_pressure_pa"]
                       > v["vapour_pressure_pa"],
                       ("suction pressure is at or below the vapour pressure; "
                        "the fluid boils at the inlet and the pump cavitates"),
                       severity="error")],
            max_assurance="proved",
        ),
        "pneumatic_cylinder_force": _relation(
            "pneumatic_cylinder_force", "Extend force of a pneumatic cylinder.",
            {"pressure_pa": "Pressure", "bore_m": "Length"},
            "Force", _cylinder_force,
            [Condition("no_friction", lambda v: False,
                       ("ideal force; seal friction removes roughly 10% and "
                        "more at low pressure or low speed"),
                       severity="downgrade", to="assumed")],
        ),
        "pipe_velocity": _relation(
            "pipe_velocity", "Bulk velocity from volumetric flow.",
            {"flow_m3_s": "VolumeFlow", "diameter_m": "Length"},
            "Velocity", _pipe_velocity, max_assurance="proved",
        ),
    },
    components=[
        Component(
            name="Pipe",
            parameters=[Parameter(name="diameter", quantity="Length"),
                        Parameter(name="length", quantity="Length"),
                        Parameter(name="roughness", quantity="Length")],
            ports=[Port(name="inlet", domain="fluid"),
                   Port(name="outlet", domain="fluid"),
                   Port(name="wall", domain="thermal")],
        ),
        Component(
            name="Pump",
            parameters=[Parameter(name="rated_flow", quantity="VolumeFlow"),
                        Parameter(name="rated_head", quantity="Pressure"),
                        Parameter(name="efficiency", quantity="Dimensionless")],
            ports=[Port(name="suction", domain="fluid"),
                   Port(name="discharge", domain="fluid"),
                   Port(name="drive", domain="mechanical")],
        ),
        Component(
            name="ColdPlate",
            parameters=[Parameter(name="channel_diameter", quantity="Length"),
                        Parameter(name="channel_length", quantity="Length"),
                        Parameter(name="thermal_resistance",
                                  quantity="ThermalResistance")],
            ports=[Port(name="inlet", domain="fluid"),
                   Port(name="outlet", domain="fluid"),
                   Port(name="surface", domain="thermal")],
        ),
    ],
))
