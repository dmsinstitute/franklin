"""Reaction, transport and materials compatibility.

Three questions come up whenever a machine has fluid in it, and all three are
usually answered by an engineer's memory rather than by a calculation:

*Will it react fast enough, and how much heat comes out?* Arrhenius kinetics and
a heat balance. The second half is the dangerous one — a reactor sized on rate
alone and cooled on the nominal heat load runs away when the rate rises with the
temperature the reaction itself produced.

*Will the materials survive?* A galvanic pair with a large potential difference
and an electrolyte between them is a battery that eats one of its own
electrodes, and it is invisible in a CAD model.

*How fast does it mix, dissolve, corrode?* Transport, which almost always
governs when the chemistry is fast.

Everything here reports the regime it is in, because the thing that decides
whether a reactor is safe is which of rate and transport is limiting, and that
flips with scale.
"""

from __future__ import annotations

import math
from typing import Any

GAS_CONSTANT = 8.314462618  # J/(mol K)
FARADAY = 96485.332         # C/mol

#: Standard electrode potentials, V vs SHE. The ordering is what matters: a
#: pair far apart in this list will corrode when wet and bridged.
GALVANIC_V = {
    "magnesium": -2.37, "aluminium": -1.66, "zinc": -0.76, "chromium": -0.74,
    "iron": -0.44, "steel": -0.44, "cadmium": -0.40, "nickel": -0.25,
    "tin": -0.14, "lead": -0.13, "hydrogen": 0.0, "copper": 0.34,
    "brass": 0.30, "bronze": 0.31, "silver": 0.80, "titanium": -1.63,
    "stainless_304": -0.05, "stainless_316": 0.0, "gold": 1.50,
    "graphite": 0.50, "platinum": 1.20,
}

#: Above this a galvanic couple corrodes fast enough to matter in service.
#: Below it, in the presence of an electrolyte, it still corrodes — slowly.
GALVANIC_LIMIT_V = 0.25


def arrhenius(activation_kj_mol: float, pre_exponential: float,
              temperature_k: float, *,
              reference_k: float = 298.15) -> dict[str, Any]:
    """Rate constant, and how sharply it moves with temperature.

    The sensitivity is the point. A reaction whose rate doubles every ten
    kelvin is one whose cooling system is a safety system, and the number that
    says so is ``d ln k / dT``, not the rate itself.
    """

    if temperature_k <= 0:
        return {"ok": False, "reason": "temperature must be above absolute zero"}

    ea = activation_kj_mol * 1000.0
    rate = pre_exponential * math.exp(-ea / (GAS_CONSTANT * temperature_k))
    reference = pre_exponential * math.exp(-ea / (GAS_CONSTANT * reference_k))
    # Factor per 10 K, which is how process engineers actually think about it.
    per_10k = math.exp(ea / GAS_CONSTANT
                       * (1.0 / temperature_k - 1.0 / (temperature_k + 10.0)))
    return {
        "schema": "franklin.chemistry.arrhenius.v1", "ok": True,
        "rate_constant": rate,
        "relative_to_reference": round(rate / reference, 6) if reference else None,
        "factor_per_10k": round(per_10k, 4),
        "activation_kj_mol": activation_kj_mol,
        "validity": ["single elementary step with temperature-independent "
                     "activation energy; a mechanism that changes with "
                     "temperature will not follow this"],
        "detail": (f"k = {rate:.4g} at {temperature_k:.1f} K; the rate rises "
                   f"{per_10k:.2f}x per 10 K, so "
                   + ("cooling is a safety function here"
                      if per_10k >= 2.0 else
                      "temperature control is a quality matter, not a safety "
                      "one")),
    }


def reactor_thermal_balance(heat_of_reaction_kj_mol: float,
                            rate_mol_s: float,
                            cooling_w_k: float,
                            coolant_k: float, *,
                            activation_kj_mol: float = 80.0,
                            volume_l: float = 1.0) -> dict[str, Any]:
    """Whether an exotherm outruns its cooling, and where it stops if it does.

    The same closed-form loop-gain test the electrothermal solver uses, because
    it is the same problem: heat raises the rate, the rate raises the heat. A
    reactor above unity gain has no steady state, and the number that says so
    must be computed rather than discovered.
    """

    generated = abs(heat_of_reaction_kj_mol) * 1000.0 * rate_mol_s
    exothermic = heat_of_reaction_kj_mol < 0
    if not exothermic:
        return {
            "schema": "franklin.chemistry.reactor.v1", "ok": True,
            "runaway_possible": False,
            "steady_temperature_k": round(coolant_k - generated / cooling_w_k, 2)
            if cooling_w_k else None,
            "detail": ("endothermic: the reaction cools itself and cannot run "
                       "away thermally, though it can stall"),
        }

    if cooling_w_k <= 0:
        return {"ok": False,
                "reason": "an exotherm with no cooling path has no steady state"}

    rise = generated / cooling_w_k
    temperature = coolant_k + rise
    # d(heat)/dT divided by d(cooling)/dT. Above one, no fixed point.
    ea = activation_kj_mol * 1000.0
    gain = (generated * ea / (GAS_CONSTANT * temperature ** 2)) / cooling_w_k
    # The cooling that would bring the loop to unity.
    required = (generated * ea / (GAS_CONSTANT * temperature ** 2))

    return {
        "schema": "franklin.chemistry.reactor.v1", "ok": gain < 1.0,
        "heat_generated_w": round(generated, 3),
        "temperature_rise_k": round(rise, 2),
        "steady_temperature_k": round(temperature, 2) if gain < 1.0 else None,
        "loop_gain": round(gain, 4),
        "runaway_possible": gain >= 1.0,
        "cooling_w_k": cooling_w_k,
        "cooling_required_for_unity_w_k": round(required, 3),
        "power_density_w_l": round(generated / max(volume_l, 1e-9), 2),
        "validity": ["lumped: the whole volume is at one temperature, which "
                     "overestimates safety in anything unstirred or larger "
                     "than a few litres"],
        "detail": (
            f"loop gain {gain:.2f} at {temperature:.0f} K — no steady "
            f"temperature exists; cooling must reach "
            f"{required:.1f} W/K to have one"
            if gain >= 1.0 else
            f"settles at {temperature:.0f} K, loop gain {gain:.2f}; "
            f"{(1.0 - gain) * 100:.0f}% margin to runaway"),
    }


def galvanic_pair(anode: str, cathode: str, *,
                  area_ratio_cathode_to_anode: float = 1.0,
                  electrolyte: str = "condensation") -> dict[str, Any]:
    """Whether two metals in contact will corrode, and which one goes.

    The area ratio is the part people get wrong. A steel fastener in an
    aluminium plate is fine; an aluminium fastener in a steel plate is a small
    anode feeding a large cathode, and the same pair of metals eats the
    fastener in a season.
    """

    a = GALVANIC_V.get(anode.lower())
    c = GALVANIC_V.get(cathode.lower())
    if a is None or c is None:
        missing = anode if a is None else cathode
        return {"ok": False,
                "reason": f"no electrode potential for {missing!r}; known: "
                          f"{sorted(GALVANIC_V)}"}

    difference = abs(c - a)
    sacrificial = anode if a < c else cathode
    protected = cathode if a < c else anode
    # Current density concentrates on the smaller electrode.
    severity = difference * max(area_ratio_cathode_to_anode, 0.01) ** 0.5

    if difference < 0.05:
        verdict, why = "compatible", (
            f"{difference:.2f} V apart: effectively the same metal "
            "electrochemically")
    elif difference < GALVANIC_LIMIT_V:
        verdict, why = "acceptable_if_dry", (
            f"{difference:.2f} V apart, below the {GALVANIC_LIMIT_V} V "
            "threshold, but this still corrodes where it stays wet")
    else:
        verdict, why = "incompatible", (
            f"{difference:.2f} V apart: {sacrificial} corrodes to protect "
            f"{protected}")

    return {
        "schema": "franklin.chemistry.galvanic.v1",
        "ok": verdict != "incompatible",
        "potential_difference_v": round(difference, 3),
        "sacrificial_metal": sacrificial, "protected_metal": protected,
        "area_ratio": area_ratio_cathode_to_anode,
        "severity_index": round(severity, 3),
        "verdict": verdict, "electrolyte": electrolyte,
        "remedy": ("isolate with a non-conductive washer and sleeve, or "
                   "change one metal, or coat the cathode — never only the "
                   "anode, which concentrates attack on the coating's "
                   "pinholes"),
        "detail": why + (
            f". The cathode is {area_ratio_cathode_to_anode:g}x the anode "
            "area, which concentrates the attack" if
            area_ratio_cathode_to_anode > 2 else ""),
    }


def diffusion_time(length_m: float, diffusivity_m2_s: float, *,
                   velocity_m_s: float = 0.0) -> dict[str, Any]:
    """How long transport takes, and whether stirring would help.

    The Péclet number decides: below one the process is diffusion-limited and a
    pump changes nothing, above one it is convection-limited and a pump is the
    whole answer. Sizing a mixer without it is how stirred tanks end up stirred
    and unmixed.
    """

    if diffusivity_m2_s <= 0 or length_m <= 0:
        return {"ok": False, "reason": "length and diffusivity must be positive"}

    time_s = length_m ** 2 / diffusivity_m2_s
    peclet = velocity_m_s * length_m / diffusivity_m2_s
    convective = length_m / velocity_m_s if velocity_m_s > 0 else None

    return {
        "schema": "franklin.chemistry.transport.v1", "ok": True,
        "diffusion_time_s": round(time_s, 6),
        "convection_time_s": round(convective, 6) if convective else None,
        "peclet": round(peclet, 4),
        "regime": ("convection_limited" if peclet > 1.0 else
                   "diffusion_limited"),
        "detail": (
            f"diffusion alone takes {time_s:.3g} s over {length_m:g} m"
            + (f"; Péclet {peclet:.2f}, so convection dominates and the "
               f"timescale is {convective:.3g} s" if peclet > 1.0 else
               f"; Péclet {peclet:.2f}, so stirring harder will not speed "
               "this up — shorten the diffusion path instead")),
        "validity": ["one-dimensional, constant diffusivity, no reaction "
                     "consuming the species en route"],
    }


def electrochemical_capacity(amp_hours: float, cell_voltage_v: float,
                             mass_kg: float, *,
                             usable_fraction: float = 0.8) -> dict[str, Any]:
    """Energy actually available from a cell, which is not what is printed on it."""

    if mass_kg <= 0:
        return {"ok": False, "reason": "mass must be positive"}
    nominal_wh = amp_hours * cell_voltage_v
    usable_wh = nominal_wh * usable_fraction
    return {
        "schema": "franklin.chemistry.cell.v1", "ok": True,
        "nominal_wh": round(nominal_wh, 3),
        "usable_wh": round(usable_wh, 3),
        "specific_energy_wh_kg": round(usable_wh / mass_kg, 2),
        "charge_transferred_c": round(amp_hours * 3600.0, 1),
        "moles_electrons": round(amp_hours * 3600.0 / FARADAY, 6),
        "detail": (f"{usable_wh:.1f} Wh usable of {nominal_wh:.1f} Wh nominal "
                   f"at {usable_fraction:.0%} depth of discharge — sizing on "
                   "the nameplate figure overstates range by "
                   f"{(1 / usable_fraction - 1) * 100:.0f}%"),
        "validity": ["nameplate capacity at the rated discharge; a high "
                     "C-rate delivers materially less, and cold delivers "
                     "less again"],
    }
