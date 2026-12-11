"""The load spectrum: what a walking machine actually does to itself.

Every number Franklin produced was a static-gravity number. Bearing C₀ against
the weight standing still. Member utilisation against yield. Fastener preload
against proof load. All correct, and all answering a question a humanoid does
not ask, because a humanoid's governing load case is an impulse repeated a
million times.

A leg does not fail by yielding. It fails by fatigue, and fatigue is a property
of a *history*, not of a peak. This module turns a history into the three things
the rest of the toolbox needs:

**Impact.** Foot strike is not weight. Ground reaction peaks at two to three
times body weight in walking and considerably more when running or landing, and
it arrives in tens of milliseconds. `impact_factor` states the multiple and
where it came from, so nothing downstream has to pretend the load is static.

**Cycles.** :func:`rainflow_cycles` implements the ASTM E1049 four-point
algorithm, which is the only defensible way to reduce a variable-amplitude
history to a set of closed hysteresis loops. Counting peaks, or taking a
range and dividing, gets the damage wrong in the unconservative direction.

**Damage.** :func:`miner_damage` sums ``n/N`` against an S-N curve. Steel has an
endurance limit and aluminium does not — an aluminium part under any alternating
stress at all has a finite life, which is exactly the fact that gets forgotten
when a design is checked against yield and passed.

Mean stress is handled by Goodman, because a bolted joint's alternating stress
sits on top of a large preload and ignoring that is how a preloaded fastener
gets declared safe at half its real damage.

Everything here is a design-stage estimate against handbook S-N data. Fatigue
scatter is a factor of two to three in life at best; a real qualification is a
test, and the reports say so.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

#: Ground reaction force as a multiple of body weight, by what the machine is
#: doing. These are the figures that turn a static mass into a real peak load.
IMPACT_FACTORS: dict[str, dict[str, Any]] = {
    "standing": {
        "factor": 1.0,
        "note": "weight only; the case every static check already covers",
    },
    "walking": {
        "factor": 1.3,
        "note": "the double hump of a walking ground-reaction curve",
    },
    "brisk_walking": {
        "factor": 1.6,
        "note": "faster cadence, higher first peak",
    },
    "running": {
        "factor": 2.8,
        "note": "single peak, no double-support phase to share the load",
    },
    "landing_from_step": {
        "factor": 3.5,
        "note": "stepping down; the leg absorbs the drop in one contact",
    },
    "stumble_recovery": {
        "factor": 5.0,
        "note": "an unplanned contact at speed; the case that breaks things",
    },
}

#: Fatigue data by material family. ``strength_ratio`` is the fatigue strength
#: at ``reference_cycles`` as a fraction of ultimate tensile strength;
#: ``basquin_exponent`` is the slope of the S-N line on log-log axes.
FATIGUE_DATA: dict[str, dict[str, Any]] = {
    "steel": {
        "strength_ratio": 0.50,
        "reference_cycles": 1e6,
        "basquin_exponent": -0.085,
        "endurance_limit": True,
        "note": "wrought steel has a genuine knee: below it, life is unlimited",
    },
    "stainless": {
        "strength_ratio": 0.45,
        "reference_cycles": 1e6,
        "basquin_exponent": -0.090,
        "endurance_limit": False,
        "note": "austenitic stainless shows no clear endurance limit",
    },
    "aluminium": {
        # 6061-T6 fatigue strength at 5e8 cycles is about 96.5 MPa against a
        # 310 MPa ultimate — a ratio of 0.31, not the 0.35 previously here.
        # Twelve percent optimistic on an endurance strength is twelve percent
        # optimistic in the unconservative direction, and it compounds through
        # the Basquin exponent into a much larger error in life.
        "strength_ratio": 0.31,
        "reference_cycles": 5e8,
        "basquin_exponent": -0.105,
        "endurance_limit": False,
        "note": (
            "aluminium has NO endurance limit: any alternating stress "
            "accumulates damage, so a part passed on yield can still have a "
            "finite life"
        ),
    },
    "titanium": {
        "strength_ratio": 0.55,
        "reference_cycles": 1e7,
        "basquin_exponent": -0.075,
        "endurance_limit": True,
    },
    "magnesium": {
        "strength_ratio": 0.30,
        "reference_cycles": 5e8,
        "basquin_exponent": -0.120,
        "endurance_limit": False,
    },
    "copper_alloy": {
        "strength_ratio": 0.35,
        "reference_cycles": 1e8,
        "basquin_exponent": -0.100,
        "endurance_limit": False,
    },
    "composite": {
        "strength_ratio": 0.40,
        "reference_cycles": 1e6,
        "basquin_exponent": -0.070,
        "endurance_limit": False,
        "note": (
            "a laminate's fatigue depends on layup and matrix; this is a "
            "class figure and no substitute for coupon data"
        ),
    },
    "polymer": {
        "strength_ratio": 0.25,
        "reference_cycles": 1e6,
        "basquin_exponent": -0.130,
        "endurance_limit": False,
        "note": "strongly temperature and rate dependent; treat as indicative",
    },
}

#: Surface finish knockdown on the endurance limit. A machined part is not a
#: polished laboratory coupon and the S-N data comes from polished coupons.
SURFACE_FACTORS: dict[str, float] = {
    "polished": 1.00,
    "ground": 0.90,
    "machined": 0.80,
    "hot_rolled": 0.65,
    "as_forged": 0.55,
    "as_printed": 0.45,
    "as_cast": 0.60,
}


class LoadCycle(BaseModel):
    """One closed hysteresis loop from a rainflow count."""

    model_config = ConfigDict(extra="forbid")

    #: Half the peak-to-peak range: the alternating component.
    amplitude: float
    mean: float
    #: 0.5 for a half cycle left in the residue, 1.0 for a closed loop.
    count: float


class DutyCase(BaseModel):
    """One activity the machine does, and how much of it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: What it is doing, keying into ``IMPACT_FACTORS``.
    activity: str = "walking"
    #: Cycles of this case over the design life.
    cycles: float
    #: Peak load in this case, in whatever unit the caller is working in.
    peak_load: float
    #: Minimum load in the same cycle. Zero for a load that fully unloads.
    minimum_load: float = 0.0

    @property
    def amplitude(self) -> float:
        return (self.peak_load - self.minimum_load) / 2.0

    @property
    def mean(self) -> float:
        return (self.peak_load + self.minimum_load) / 2.0


def impact_factor(activity: str) -> dict[str, Any]:
    """Ground reaction as a multiple of weight, with its justification."""

    entry = IMPACT_FACTORS.get(activity)
    if entry is None:
        return {
            "activity": activity,
            "factor": None,
            "status": "missing",
            "detail": (
                f"no impact factor for {activity!r}; known: "
                f"{sorted(IMPACT_FACTORS)}"
            ),
        }
    return {
        "activity": activity,
        "factor": entry["factor"],
        "status": "estimated",
        "note": entry.get("note", ""),
        "scope": (
            "a class figure for a biped's vertical ground reaction, not a "
            "measurement of this machine"
        ),
    }


def rainflow_cycles(history: list[float] | np.ndarray) -> list[LoadCycle]:
    """Reduce a load history to closed cycles, ASTM E1049 four-point method.

    The peaks and valleys are extracted first, then the stack is scanned for
    the pattern where an inner range is bounded by an outer one — that inner
    range is a closed hysteresis loop and is counted and removed. What is left
    at the end is the residue, counted as half cycles.

    Counting peaks instead, or taking max-minus-min, understates the damage of
    a history with small oscillations riding on a large one — which is exactly
    what a leg does.
    """

    series = [float(value) for value in history]
    if len(series) < 3:
        return []

    # Turning points only: a rainflow count is about reversals, and the samples
    # between them carry no information about cycles.
    reversals: list[float] = [series[0]]
    for index in range(1, len(series) - 1):
        previous, current, following = series[index - 1], series[index], series[index + 1]
        if (current - previous) * (following - current) < 0:
            reversals.append(current)
    reversals.append(series[-1])
    if len(reversals) < 3:
        return []

    cycles: list[LoadCycle] = []
    stack: list[float] = []
    for point in reversals:
        stack.append(point)
        while len(stack) >= 4:
            a, b, c, d = stack[-4], stack[-3], stack[-2], stack[-1]
            range_bc = abs(c - b)
            range_ab = abs(b - a)
            range_cd = abs(d - c)
            if range_bc <= range_ab and range_bc <= range_cd:
                cycles.append(
                    LoadCycle(
                        amplitude=range_bc / 2.0,
                        mean=(b + c) / 2.0,
                        count=1.0,
                    )
                )
                # The closed loop is removed and its neighbours become adjacent.
                del stack[-3:-1]
            else:
                break

    for index in range(len(stack) - 1):
        low, high = stack[index], stack[index + 1]
        cycles.append(
            LoadCycle(
                amplitude=abs(high - low) / 2.0,
                mean=(high + low) / 2.0,
                count=0.5,
            )
        )
    return [item for item in cycles if item.amplitude > 0.0]


def endurance_limit_pa(
    material: str, *, surface: str = "machined", reliability: float = 0.90
) -> dict[str, Any]:
    """Corrected fatigue strength, with every knockdown named.

    S-N data comes from polished, fully-reversed, room-temperature coupons at
    50% reliability. A real machined part at 90% reliability is substantially
    below that, and applying the raw coupon number is the standard way to be
    optimistic about a part that then cracks.
    """

    from .catalogue import resolve_material

    entry = resolve_material(material)
    if entry is None or entry.ultimate_strength_pa is None:
        return {
            "material": material,
            "endurance_limit_pa": None,
            "status": "missing",
            "detail": (
                f"{material!r} has no ultimate strength in the material table, "
                "so no fatigue strength can be derived from it"
            ),
        }
    data = FATIGUE_DATA.get(entry.family)
    if data is None:
        return {
            "material": material,
            "endurance_limit_pa": None,
            "status": "missing",
            "detail": (
                f"no fatigue data for the {entry.family} family; known: "
                f"{sorted(FATIGUE_DATA)}"
            ),
        }
    surface_factor = SURFACE_FACTORS.get(surface)
    if surface_factor is None:
        raise ValueError(
            f"unknown surface {surface!r}; expected {sorted(SURFACE_FACTORS)}"
        )
    # Reliability factors from the standard normal deviate on an 8% standard
    # deviation of endurance strength.
    reliability_factors = {
        0.50: 1.000, 0.90: 0.897, 0.95: 0.868, 0.99: 0.814, 0.999: 0.753,
    }
    closest = min(reliability_factors, key=lambda key: abs(key - reliability))
    reliability_factor = reliability_factors[closest]

    uncorrected = entry.ultimate_strength_pa * data["strength_ratio"]
    corrected = uncorrected * surface_factor * reliability_factor
    return {
        "material": material,
        "resolved_material": entry.name,
        "family": entry.family,
        "ultimate_strength_pa": entry.ultimate_strength_pa,
        "uncorrected_pa": uncorrected,
        "endurance_limit_pa": corrected,
        "reference_cycles": data["reference_cycles"],
        "basquin_exponent": data["basquin_exponent"],
        "has_endurance_limit": data["endurance_limit"],
        "surface": surface,
        "surface_factor": surface_factor,
        "reliability": closest,
        "reliability_factor": reliability_factor,
        "status": "estimated",
        "note": data.get("note", ""),
        "scope": (
            "handbook S-N class data with surface and reliability knockdowns. "
            "Fatigue life scatters by a factor of two to three; this sizes a "
            "part, it does not qualify one."
        ),
    }


def cycles_to_failure(
    amplitude_pa: float, curve: dict[str, Any], mean_pa: float = 0.0
) -> float:
    """Life at one stress amplitude, with Goodman mean-stress correction.

    Returns ``inf`` where the material has a genuine endurance limit and the
    corrected amplitude is below it. For aluminium that never happens, which is
    the point of tracking it.
    """

    limit = curve.get("endurance_limit_pa")
    ultimate = curve.get("ultimate_strength_pa")
    if not limit or not ultimate or amplitude_pa <= 0:
        return float("inf")

    # Goodman: a tensile mean stress makes the same alternating stress more
    # damaging. Compressive mean is taken as no worse than zero mean, which is
    # the conservative reading.
    effective = amplitude_pa
    if mean_pa > 0:
        denominator = 1.0 - mean_pa / ultimate
        if denominator <= 0:
            return 0.0  # The mean stress alone reaches ultimate.
        effective = amplitude_pa / denominator

    if curve.get("has_endurance_limit") and effective <= limit:
        return float("inf")

    reference = float(curve["reference_cycles"])
    exponent = float(curve["basquin_exponent"])
    # S = S_ref * (N / N_ref)^b  ->  N = N_ref * (S / S_ref)^(1/b)
    return reference * (effective / limit) ** (1.0 / exponent)


def miner_damage(
    cases: list[DutyCase] | list[dict[str, Any]],
    curve: dict[str, Any],
    *,
    stress_per_load: float = 1.0,
) -> dict[str, Any]:
    """Cumulative damage over a duty spectrum. ``D >= 1`` is failure.

    ``stress_per_load`` converts the caller's load unit into a stress, so this
    works equally on a member force, a joint torque, or a bearing load without
    knowing which it has.
    """

    resolved = [
        item if isinstance(item, DutyCase) else DutyCase.model_validate(item)
        for item in cases
    ]
    if not resolved:
        raise ValueError("a damage sum needs at least one duty case")

    ultimate = curve.get("ultimate_strength_pa") or float("inf")
    rows: list[dict[str, Any]] = []
    overloads: list[str] = []
    total = 0.0
    for case in resolved:
        factor = IMPACT_FACTORS.get(case.activity, {}).get("factor", 1.0)
        amplitude = abs(case.amplitude) * factor * stress_per_load
        mean = case.mean * factor * stress_per_load
        life = cycles_to_failure(amplitude, curve, mean)
        # A case whose peak reaches ultimate does not have a fatigue life: the
        # part breaks the first time it happens. Reporting that as a very large
        # damage number would bury a static overload inside a fatigue sum.
        overload = (mean + amplitude) >= ultimate
        if overload:
            overloads.append(case.id)
            damage = float("inf")
        else:
            damage = 0.0 if math.isinf(life) else case.cycles / life
        total += 0.0 if math.isinf(damage) else damage
        rows.append(
            {
                "case": case.id,
                "activity": case.activity,
                "impact_factor": factor,
                "cycles": case.cycles,
                "amplitude_pa": round(amplitude, 1),
                "mean_pa": round(mean, 1),
                "peak_pa": round(mean + amplitude, 1),
                "static_overload": overload,
                "cycles_to_failure": (
                    0.0 if overload else None if math.isinf(life) else round(life, 1)
                ),
                "infinite_life": (not overload) and math.isinf(life),
                "damage": None if overload else round(damage, 8),
                "damage_fraction": None,
            }
        )
    for row in rows:
        row["damage_fraction"] = (
            round((row["damage"] or 0.0) / total, 4) if total > 0 else 0.0
        )

    fatigue_rows = [item for item in rows if not item["static_overload"]]
    dominant = (
        max(fatigue_rows, key=lambda item: item["damage"] or 0.0)
        if fatigue_rows
        else None
    )
    return {
        "damage": round(total, 8),
        "passed": total < 1.0 and not overloads,
        "static_overload_cases": overloads,
        "life_fraction_used": round(total, 6),
        "predicted_lives": (None if total <= 0 else round(1.0 / total, 3)),
        "cases": rows,
        "dominant_case": None if dominant is None else dominant["case"],
        "overload_detail": (
            f"case(s) {', '.join(overloads)} reach ultimate strength: the part "
            "breaks the first time, and no fatigue life applies to them"
            if overloads
            else ""
        ),
        "rule": "Palmgren-Miner linear damage, D = sum(n/N)",
        "mean_stress_correction": "Goodman",
        "scope": (
            "linear damage summation ignores load-sequence effects and "
            "predicts a mean life, not a safe one. Fatigue scatter is a factor "
            "of two to three; design to D well below 1."
        ),
    }


def spectrum_from_history(
    history: list[float] | np.ndarray,
    *,
    repeats: float,
    activity: str = "walking",
    label: str = "measured",
) -> list[DutyCase]:
    """Turn a measured load history into duty cases, by rainflow counting.

    ``repeats`` is how many times the machine performs this history over its
    design life — the bridge between one simulated gait cycle and the million
    the leg has to survive.
    """

    cases: list[DutyCase] = []
    for index, cycle in enumerate(rainflow_cycles(history)):
        cases.append(
            DutyCase(
                id=f"{label}_{index + 1:03d}",
                activity=activity,
                cycles=cycle.count * repeats,
                peak_load=cycle.mean + cycle.amplitude,
                minimum_load=cycle.mean - cycle.amplitude,
            )
        )
    return cases


def bearing_equivalent_load(
    cases: list[DutyCase] | list[dict[str, Any]], *, life_exponent: float = 3.0
) -> dict[str, Any]:
    """One steady load doing the same damage as a varying one.

    ``P_m = (Σ Pᵢ^p nᵢ / Σ nᵢ)^(1/p)``. This is what a bearing's L10 should be
    computed against for a machine that walks — sizing on the standing load
    understates it, because the cube weights the peaks heavily.
    """

    resolved = [
        item if isinstance(item, DutyCase) else DutyCase.model_validate(item)
        for item in cases
    ]
    total_cycles = sum(item.cycles for item in resolved)
    if total_cycles <= 0:
        raise ValueError("a spectrum with no cycles has no equivalent load")

    weighted = 0.0
    peak = 0.0
    for case in resolved:
        factor = IMPACT_FACTORS.get(case.activity, {}).get("factor", 1.0)
        load = abs(case.peak_load) * factor
        peak = max(peak, load)
        weighted += (load**life_exponent) * case.cycles
    equivalent = (weighted / total_cycles) ** (1.0 / life_exponent)
    return {
        "equivalent_load": round(equivalent, 3),
        "peak_load": round(peak, 3),
        "total_cycles": total_cycles,
        "life_exponent": life_exponent,
        "formula": "P_m = (sum(P_i^p * n_i) / sum(n_i))^(1/p)",
        "detail": (
            f"a steady {equivalent:.0f} does the damage of this spectrum, "
            f"against a {peak:.0f} peak — sizing on the standing load would "
            "understate it"
        ),
    }


def fastener_fatigue(
    preload_n: float,
    alternating_load_n: float,
    *,
    thread: str,
    property_class: str = "12.9",
    joint_stiffness_ratio: float = 0.25,
    cycles: float = 2.0e6,
) -> dict[str, Any]:
    """Whether a preloaded bolt survives an alternating external load.

    The point a static preload check misses: only a *fraction* of an external
    load reaches the bolt, because the clamped members carry the rest. That
    fraction is the joint stiffness ratio, and it is the whole reason preload
    protects a bolt from fatigue — a properly preloaded joint sees a small
    alternating stress on a large mean, and a loose one sees all of it.
    """

    from .fasteners import PROPERTY_CLASSES, THREADS

    spec = THREADS.get(thread)
    grade = PROPERTY_CLASSES.get(property_class)
    if spec is None or grade is None:
        return {
            "status": "missing",
            "detail": f"no data for {thread} class {property_class}",
        }
    area = spec.stress_area_m2
    # Only the stiffness-ratio share of the external load reaches the bolt.
    bolt_alternating = joint_stiffness_ratio * alternating_load_n / 2.0
    amplitude = bolt_alternating / area
    mean = (preload_n + joint_stiffness_ratio * alternating_load_n / 2.0) / area

    # Rolled-thread fatigue strength is a class property, not a material one:
    # the notch at the thread root dominates.
    endurance = 162e6 if property_class in {"12.9", "10.9"} else 129e6
    goodman = amplitude / endurance + mean / grade.tensile_strength_pa
    separation = preload_n / max(
        (1.0 - joint_stiffness_ratio) * alternating_load_n, 1e-9
    )
    return {
        "status": "estimated",
        "thread": thread,
        "property_class": property_class,
        "preload_n": preload_n,
        "alternating_load_n": alternating_load_n,
        "joint_stiffness_ratio": joint_stiffness_ratio,
        "bolt_alternating_n": round(bolt_alternating, 2),
        "alternating_stress_pa": round(amplitude, 1),
        "mean_stress_pa": round(mean, 1),
        "endurance_strength_pa": endurance,
        "goodman_utilisation": round(goodman, 4),
        "fatigue_safety_factor": round(1.0 / goodman, 3) if goodman > 0 else None,
        "separation_safety_factor": round(separation, 3),
        "cycles": cycles,
        "passed": goodman < 1.0 and separation > 1.0,
        "detail": (
            f"Goodman utilisation {goodman:.2f}; the joint separates at "
            f"{separation:.1f}x the applied load"
            + (
                ". A joint that separates loses its preload and the bolt then "
                "sees the whole alternating load — the failure is sudden."
                if separation <= 1.0
                else ""
            )
        ),
        "scope": (
            "endurance strength is a rolled-thread class figure. Embedment, "
            "gasket creep and thermal cycling all relax preload over time and "
            "are not modelled."
        ),
    }


@gated("loads.check_fatigue")
def check_fatigue(
    assembly: Any,
    cases: list[DutyCase] | list[dict[str, Any]],
    *,
    member_stress_pa: dict[str, float] | None = None,
    surface: str = "machined",
    reliability: float = 0.90,
) -> dict[str, Any]:
    """Run the damage sum for every fabricated part against a duty spectrum.

    ``member_stress_pa`` maps an instance to the peak stress it sees under a
    unit load case — normally taken from a frame FEA run. Without it the parts
    are still listed, with their fatigue strength, and marked unevaluated
    rather than passed.
    """

    resolved = [
        item if isinstance(item, DutyCase) else DutyCase.model_validate(item)
        for item in cases
    ]
    stresses = member_stress_pa or {}
    entries: list[dict[str, Any]] = []
    for instance in sorted(assembly.instances, key=lambda item: item.instance_id):
        if instance.part.parameters.get("procurement") not in {"fabricate", None}:
            continue
        curve = endurance_limit_pa(
            instance.part.material, surface=surface, reliability=reliability
        )
        peak = stresses.get(instance.instance_id)
        if curve.get("endurance_limit_pa") is None or peak is None:
            entries.append(
                {
                    "instance_id": instance.instance_id,
                    "material": instance.part.material,
                    "evaluated": False,
                    "curve": curve,
                    "reason": (
                        curve.get("detail")
                        or "no peak stress supplied; run a frame FEA and pass "
                        "member_stress_pa"
                    ),
                }
            )
            continue
        damage = miner_damage(resolved, curve, stress_per_load=peak)
        entries.append(
            {
                "instance_id": instance.instance_id,
                "material": instance.part.material,
                "evaluated": True,
                "peak_stress_per_unit_load_pa": peak,
                "curve": curve,
                **damage,
            }
        )

    evaluated = [item for item in entries if item["evaluated"]]
    failed = [item for item in evaluated if not item.get("passed", True)]
    payload: dict[str, Any] = {
        "schema": "franklin.fatigue.v1",
        "assembly_id": assembly.id,
        "ok": bool(evaluated) and not failed,
        "evaluated_count": len(evaluated),
        "unevaluated_count": len(entries) - len(evaluated),
        "failed_count": len(failed),
        "parts": entries,
        "duty_cases": [item.model_dump(mode="json") for item in resolved],
        "total_cycles": sum(item.cycles for item in resolved),
        "surface": surface,
        "reliability": reliability,
        "scope": (
            "Palmgren-Miner over handbook S-N class data. A leg fails by "
            "fatigue rather than by yield, so this is the governing check for "
            "a walking machine — and it is still a design estimate, not a test."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "FATIGUE_DATA",
    "IMPACT_FACTORS",
    "SURFACE_FACTORS",
    "DutyCase",
    "LoadCycle",
    "bearing_equivalent_load",
    "check_fatigue",
    "cycles_to_failure",
    "endurance_limit_pa",
    "fastener_fatigue",
    "impact_factor",
    "miner_damage",
    "rainflow_cycles",
    "spectrum_from_history",
]
