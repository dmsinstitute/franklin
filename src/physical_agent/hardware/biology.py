"""Living systems as engineering loads: growth, transport, sterility, tissue.

A bioreactor, an incubator, a perfusion rig and an implant are machines with a
population in them, and the population is a boundary condition that changes
while you run. It consumes oxygen at a rate proportional to itself, produces
heat and acid, and dies if any transport limit binds — so the sizing question is
never "how big is the vessel" but "which transport limit binds first, and at what
cell density".

Franklin already sizes pumps, heat paths and vessels. What it could not do was
state the demand a culture places on them. That demand is what is here, with the
same discipline as the other domains: every relation reports the limit it found
binding, because a bioreactor sized against the wrong limit is a vessel that
works to a tenth of its intended density and gives no indication why.
"""

from __future__ import annotations

import math
from typing import Any

#: Oxygen solubility in water at 1 atm air, mol/m³, by temperature. Low, and
#: the reason oxygen transfer governs almost every aerobic culture.
O2_SOLUBILITY = {20.0: 0.284, 25.0: 0.258, 30.0: 0.236, 37.0: 0.207}

#: Specific oxygen uptake, mol per gram dry weight per hour. Order-of-magnitude
#: figures for screening a vessel, not values to design a process on.
OXYGEN_UPTAKE = {
    "e_coli": 0.012, "yeast": 0.008, "cho": 0.0003, "hek293": 0.00035,
    "hybridoma": 0.00025, "generic_bacterial": 0.010,
    "generic_mammalian": 0.0003,
}

#: Doubling times in hours under good conditions.
DOUBLING_H = {
    "e_coli": 0.33, "yeast": 1.5, "cho": 24.0, "hek293": 24.0,
    "hybridoma": 18.0, "generic_bacterial": 0.5, "generic_mammalian": 24.0,
}

#: Metabolic heat per mole of oxygen consumed, J. Nearly constant across
#: aerobic organisms, which is what makes it a usable design figure.
HEAT_PER_MOL_O2 = 460_000.0

#: Sterilisation: minutes at 121 °C for a one-log reduction, and the
#: temperature rise for a tenfold rate change.
D_VALUE_121C_MIN = 1.5
Z_VALUE_K = 10.0


def growth(organism: str, hours: float, *,
           initial_g_l: float = 0.05,
           carrying_capacity_g_l: float = 0.0,
           temperature_c: float = 37.0) -> dict[str, Any]:
    """Population against time, logistic where a capacity is stated.

    Exponential growth is what a culture does for the first few hours and never
    for the whole run; using it to size a vessel overestimates yield by orders
    of magnitude. Where no capacity is given the exponential answer is returned
    with that stated plainly rather than silently.
    """

    doubling = DOUBLING_H.get(organism.lower())
    if doubling is None:
        return {"ok": False,
                "reason": f"no doubling time for {organism!r}; known: "
                          f"{sorted(DOUBLING_H)}"}

    # Temperature dependence: roughly a doubling of rate per 10 K below the
    # optimum, collapsing above it. Modelled only as a derating.
    optimum = 37.0 if "generic_mammalian" in organism or organism in (
        "cho", "hek293", "hybridoma") else 37.0
    penalty = 2.0 ** (-(abs(temperature_c - optimum)) / 10.0)
    rate = (math.log(2.0) / doubling) * max(penalty, 1e-3)

    if carrying_capacity_g_l > 0:
        k = carrying_capacity_g_l
        density = k / (1.0 + (k / initial_g_l - 1.0) * math.exp(-rate * hours))
        model = "logistic"
        note = ""
    else:
        density = initial_g_l * math.exp(rate * hours)
        model = "exponential"
        note = ("no carrying capacity was given, so this is unbounded "
                "exponential growth — real cultures saturate, and this figure "
                "is an upper bound, not a prediction")

    return {
        "schema": "franklin.biology.growth.v1", "ok": True,
        "density_g_l": round(density, 5),
        "specific_growth_rate_per_h": round(rate, 5),
        "doubling_time_h": round(math.log(2.0) / rate, 4),
        "model": model,
        "temperature_derating": round(penalty, 3),
        "detail": (f"{density:.3g} g/L after {hours:g} h ({model})"
                   + (f"; growth derated {(1 - penalty) * 100:.0f}% by "
                      f"temperature" if penalty < 0.95 else "")),
        "validity": [note] if note else
        ["logistic: nutrients and inhibition lumped into one capacity"],
    }


def oxygen_transfer(organism: str, density_g_l: float, volume_l: float, *,
                    kla_per_h: float = 50.0, temperature_c: float = 37.0,
                    saturation_fraction: float = 1.0) -> dict[str, Any]:
    """Whether the vessel can deliver the oxygen the culture demands.

    The limit that binds in almost every aerobic culture, and the one that
    decides maximum density. Reports the density at which supply meets demand,
    which is the number a vessel is actually sized by.
    """

    uptake = OXYGEN_UPTAKE.get(organism.lower())
    if uptake is None:
        return {"ok": False, "reason": f"no uptake rate for {organism!r}"}

    nearest = min(O2_SOLUBILITY, key=lambda t: abs(t - temperature_c))
    saturation = O2_SOLUBILITY[nearest] * saturation_fraction

    demand_mol_h = uptake * density_g_l * volume_l
    # Supply at zero dissolved oxygen is the maximum the vessel can transfer.
    supply_mol_h = kla_per_h * saturation * (volume_l * 1e-3)
    maximum_density = (supply_mol_h / (uptake * volume_l)
                       if uptake * volume_l > 0 else 0.0)

    limited = demand_mol_h > supply_mol_h
    heat_w = demand_mol_h * HEAT_PER_MOL_O2 / 3600.0

    return {
        "schema": "franklin.biology.oxygen.v1", "ok": not limited,
        "demand_mol_h": round(demand_mol_h, 6),
        "supply_mol_h": round(supply_mol_h, 6),
        "utilisation": round(demand_mol_h / supply_mol_h, 4) if supply_mol_h else None,
        "maximum_density_g_l": round(maximum_density, 4),
        "metabolic_heat_w": round(heat_w, 3),
        "kla_required_per_h": round(
            demand_mol_h / max(saturation * volume_l * 1e-3, 1e-12), 2),
        "detail": (
            f"oxygen-limited: demand {demand_mol_h:.4g} mol/h exceeds the "
            f"{supply_mol_h:.4g} mol/h this kLa delivers. Maximum sustainable "
            f"density is {maximum_density:.3g} g/L, or raise kLa to "
            f"{demand_mol_h / max(saturation * volume_l * 1e-3, 1e-12):.0f} /h"
            if limited else
            f"oxygen supply is adequate at "
            f"{demand_mol_h / supply_mol_h:.0%} utilisation; the culture "
            f"generates {heat_w:.1f} W the cooling must remove"),
        "validity": ["well-mixed vessel at uniform dissolved oxygen; a "
                     "gradient means part of the culture is starved while the "
                     "average looks fine"],
    }


def sterilisation(temperature_c: float, minutes: float, *,
                  target_log_reduction: float = 12.0) -> dict[str, Any]:
    """Whether a cycle actually sterilises, on the F0 convention.

    Twelve logs is the pharmaceutical standard and is not arbitrary: it is the
    reduction that takes a realistic bioburden to a one-in-a-million chance of
    a surviving organism. A cycle short of it is not "less sterile", it is not
    sterile.
    """

    # Rate relative to 121 °C, from the z-value.
    factor = 10.0 ** ((temperature_c - 121.0) / Z_VALUE_K)
    f0 = minutes * factor
    achieved = f0 / D_VALUE_121C_MIN
    required = target_log_reduction * D_VALUE_121C_MIN / max(factor, 1e-12)

    return {
        "schema": "franklin.biology.sterilisation.v1",
        "ok": achieved >= target_log_reduction,
        "f0_equivalent_min": round(f0, 3),
        "log_reduction_achieved": round(achieved, 2),
        "log_reduction_required": target_log_reduction,
        "minutes_required_at_this_temperature": round(required, 2),
        "detail": (
            f"{achieved:.1f} log reduction, short of the "
            f"{target_log_reduction:g} required — hold for {required:.1f} min "
            f"at {temperature_c:g} °C instead of {minutes:g}"
            if achieved < target_log_reduction else
            f"{achieved:.1f} log reduction at {temperature_c:g} °C for "
            f"{minutes:g} min, clearing the {target_log_reduction:g} required"),
        "validity": ["moist heat against a standard spore population; dry "
                     "heat, radiation and chemical cycles have different D and "
                     "z values and this does not apply to them"],
    }


def perfusion(tissue_thickness_mm: float, *,
              consumption_mol_m3_s: float = 0.02,
              diffusivity_m2_s: float = 2.0e-9,
              surface_concentration_mol_m3: float = 0.207) -> dict[str, Any]:
    """How thick a tissue can be before its centre suffocates.

    The Krogh limit, and the reason engineered tissue is thin. A construct
    thicker than this has a necrotic core however well the bioreactor is run,
    so it is a geometry constraint, not a process one.
    """

    if consumption_mol_m3_s <= 0:
        return {"ok": False, "reason": "consumption must be positive"}

    # Diffusion-reaction with zero-order consumption: the depth at which
    # concentration reaches zero.
    critical_m = math.sqrt(2.0 * diffusivity_m2_s
                           * surface_concentration_mol_m3
                           / consumption_mol_m3_s)
    half_thickness_m = tissue_thickness_mm * 1e-3 / 2.0
    viable = half_thickness_m <= critical_m

    return {
        "schema": "franklin.biology.perfusion.v1", "ok": viable,
        "critical_half_thickness_mm": round(critical_m * 1e3, 4),
        "maximum_thickness_mm": round(2.0 * critical_m * 1e3, 4),
        "actual_half_thickness_mm": round(half_thickness_m * 1e3, 4),
        "detail": (
            f"a {tissue_thickness_mm:g} mm construct exceeds the "
            f"{2 * critical_m * 1e3:.2f} mm diffusion limit; the core will be "
            "necrotic regardless of the bioreactor — it needs vasculature or "
            "must be thinner"
            if not viable else
            f"{tissue_thickness_mm:g} mm is within the "
            f"{2 * critical_m * 1e3:.2f} mm diffusion limit"),
        "validity": ["static diffusion from both faces with uniform zero-order "
                     "consumption; any vascularisation changes this entirely"],
    }


def biocompatibility(material: str, *, contact: str = "surface",
                     duration_days: float = 1.0) -> dict[str, Any]:
    """Whether a material may contact tissue, on the ISO 10993 categories.

    A screening classification, not an approval. The point is to catch at
    design time the materials that cannot be used at all, rather than after a
    prototype has been built around one.
    """

    accepted = {
        "titanium": "excellent", "ti6al4v": "excellent",
        "stainless_316l": "good", "peek": "excellent", "ptfe": "excellent",
        "silicone": "good", "polyethylene": "good", "pmma": "acceptable",
        "alumina": "excellent", "zirconia": "excellent",
        "polycarbonate": "acceptable", "pla": "resorbable",
        "abs": "unsuitable", "brass": "unsuitable", "copper": "unsuitable",
        "nickel": "unsuitable", "lead": "unsuitable",
        "aluminium": "unsuitable", "carbon_steel": "unsuitable",
    }
    rating = accepted.get(material.lower())
    if rating is None:
        return {"ok": False,
                "reason": (f"no biocompatibility classification for "
                           f"{material!r}; absence is not a pass — it needs "
                           "testing before it touches tissue")}

    prolonged = duration_days > 30.0
    permanent = duration_days > 365.0
    ok = rating in ("excellent", "good") or (
        rating == "acceptable" and not prolonged)

    return {
        "schema": "franklin.biology.biocompatibility.v1", "ok": ok,
        "material": material, "rating": rating, "contact": contact,
        "duration_days": duration_days,
        "category": ("permanent" if permanent else
                     "prolonged" if prolonged else "limited"),
        "detail": (
            f"{material} is {rating} for {contact} contact"
            + (f", but this is {'permanent' if permanent else 'prolonged'} "
               "exposure and an acceptable-grade material is not qualified for "
               "it" if not ok and rating == "acceptable" else "")
            + (f" — {material} releases ions that are cytotoxic and cannot be "
               "used in tissue contact at any duration"
               if rating == "unsuitable" else "")),
        "validity": ["screening against ISO 10993 categories; an actual "
                     "determination requires testing of the finished device, "
                     "including whatever the manufacturing process left on it"],
    }
