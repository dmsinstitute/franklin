"""Where quantum mechanics becomes an engineering constraint.

Most machines never need this. The ones that do — a cryostat, a single-photon
detector, a precision interferometer, a superconducting circuit, a MEMS resonator
at low temperature — need it as a *limit*, not as a simulation: the point at
which no amount of better engineering improves a measurement, because the noise
left is the vacuum's.

That framing is what makes this an engineering module rather than a physics one.
Every function here answers "what is the floor, and are we near it?", because a
system a hundred times above its quantum limit has a classical problem worth
fixing and one at twice the limit does not. Getting that backwards wastes the
most expensive engineering effort available.
"""

from __future__ import annotations

import math
from typing import Any

PLANCK = 6.62607015e-34            # J s
HBAR = PLANCK / (2.0 * math.pi)
BOLTZMANN = 1.380649e-23           # J/K
ELEMENTARY_CHARGE = 1.602176634e-19
FLUX_QUANTUM = PLANCK / (2.0 * ELEMENTARY_CHARGE)  # Wb
CONDUCTANCE_QUANTUM = 2.0 * ELEMENTARY_CHARGE ** 2 / PLANCK
SPEED_OF_LIGHT = 299_792_458.0


def thermal_versus_quantum(frequency_hz: float,
                           temperature_k: float) -> dict[str, Any]:
    """Which noise dominates, and the temperature where that flips.

    The single most useful question in low-temperature instrument design. Above
    the crossover, thermal noise buries everything and cooling is the whole
    answer; below it, cooling further buys nothing and the limit is the zero-
    point motion. Cryostats get specified on the wrong side of this regularly.
    """

    if frequency_hz <= 0 or temperature_k <= 0:
        return {"ok": False, "reason": "frequency and temperature must be positive"}

    quantum_j = PLANCK * frequency_hz
    thermal_j = BOLTZMANN * temperature_k
    ratio = quantum_j / thermal_j
    # Mean occupation of the mode: well below one means the mode is in its
    # ground state and thermal excitation is irrelevant.
    occupation = 1.0 / (math.expm1(ratio)) if ratio < 700 else 0.0
    crossover_k = quantum_j / BOLTZMANN

    return {
        "schema": "franklin.quantum.regime.v1", "ok": True,
        "quantum_energy_j": quantum_j,
        "thermal_energy_j": thermal_j,
        "hf_over_kt": round(ratio, 6),
        "mean_occupation": round(occupation, 6),
        "crossover_temperature_k": round(crossover_k, 6),
        "regime": "quantum" if ratio > 1.0 else "thermal",
        "detail": (
            f"hf/kT = {ratio:.3g}: the mode is in its ground state "
            f"{1 / (1 + occupation):.1%} of the time, so cooling below "
            f"{crossover_k:.3g} K buys nothing and the limit is zero-point "
            "motion"
            if ratio > 1.0 else
            f"hf/kT = {ratio:.3g}: thermally occupied with {occupation:.1f} "
            f"quanta. Cooling helps until {crossover_k:.3g} K, below which it "
            "stops helping"),
        "validity": ["a single harmonic mode in equilibrium; a driven or "
                     "lossy mode has an effective temperature that is not the "
                     "bath temperature"],
    }


def shot_noise(current_a: float, bandwidth_hz: float, *,
               resistance_ohm: float = 0.0,
               temperature_k: float = 300.0) -> dict[str, Any]:
    """The noise floor of a current measurement, and which term sets it.

    Shot noise is the discreteness of charge and cannot be designed away;
    Johnson noise can be, by cooling or by changing the resistance. Knowing
    which dominates tells you whether a better amplifier is worth buying.
    """

    if current_a < 0 or bandwidth_hz <= 0:
        return {"ok": False, "reason": "current must be non-negative and "
                                       "bandwidth positive"}

    shot = math.sqrt(2.0 * ELEMENTARY_CHARGE * current_a * bandwidth_hz)
    johnson = (math.sqrt(4.0 * BOLTZMANN * temperature_k * bandwidth_hz
                         / resistance_ohm) if resistance_ohm > 0 else 0.0)
    total = math.hypot(shot, johnson)
    dominant = ("shot" if shot >= johnson else "johnson")

    return {
        "schema": "franklin.quantum.shot_noise.v1", "ok": True,
        "shot_noise_a_rms": shot,
        "johnson_noise_a_rms": johnson,
        "total_noise_a_rms": total,
        "signal_to_noise": round(current_a / total, 3) if total > 0 else None,
        "dominant_source": dominant,
        "detail": (
            f"{total:.4g} A rms in {bandwidth_hz:g} Hz, dominated by "
            f"{dominant} noise"
            + ("; this is the discreteness of charge and no amplifier "
               "improves it — reduce bandwidth or increase signal"
               if dominant == "shot" else
               "; cooling the source resistance or raising it would improve "
               "this, so the floor is not yet fundamental")),
        "validity": ["uncorrelated carriers: shot noise is suppressed in "
                     "degenerate conductors and in space-charge-limited flow, "
                     "where this overestimates"],
    }


def standard_quantum_limit(mass_kg: float, frequency_hz: float,
                           averaging_s: float) -> dict[str, Any]:
    """The best a continuous position measurement can do, and the room left.

    Below this, measurement backaction on the object exceeds what the improved
    resolution buys — the limit is not instrumental. An interferometer or a
    MEMS sensor within an order of magnitude of it is at the end of classical
    engineering.
    """

    if mass_kg <= 0 or frequency_hz <= 0 or averaging_s <= 0:
        return {"ok": False, "reason": "mass, frequency and time must be positive"}

    omega = 2.0 * math.pi * frequency_hz
    # Zero-point motion of the oscillator: the natural length scale.
    zero_point_m = math.sqrt(HBAR / (2.0 * mass_kg * omega))
    sql_m = math.sqrt(HBAR / (mass_kg * omega ** 2 * averaging_s))
    thermal_300_m = math.sqrt(BOLTZMANN * 300.0 / (mass_kg * omega ** 2))

    return {
        "schema": "franklin.quantum.sql.v1", "ok": True,
        "zero_point_motion_m": zero_point_m,
        "standard_quantum_limit_m": sql_m,
        "thermal_motion_at_300k_m": thermal_300_m,
        "thermal_over_quantum": round(thermal_300_m / zero_point_m, 3),
        "detail": (
            f"zero-point motion {zero_point_m:.3g} m; the standard quantum "
            f"limit over {averaging_s:g} s is {sql_m:.3g} m. Room-temperature "
            f"thermal motion is {thermal_300_m / zero_point_m:.0f}x the "
            "zero-point amplitude, so "
            + ("this is a thermal problem, not a quantum one — cool it"
               if thermal_300_m > 10 * zero_point_m else
               "the device is already near its quantum ground state")),
        "validity": ["a single mechanical mode measured continuously; "
                     "backaction-evading and squeezed-light schemes beat this "
                     "limit and are not covered"],
    }


def coherence_budget(t1_us: float, t2_us: float, gate_ns: float
                     ) -> dict[str, Any]:
    """How many operations fit inside a coherence time.

    The figure that decides whether a quantum device is useful, and the one
    where T2 rather than T1 almost always binds — dephasing is easier to cause
    and harder to shield than relaxation.
    """

    if min(t1_us, t2_us, gate_ns) <= 0:
        return {"ok": False, "reason": "times must be positive"}

    # T2 cannot exceed 2*T1; a quoted pair violating that is measured wrong.
    consistent = t2_us <= 2.0 * t1_us + 1e-9
    gates = (t2_us * 1000.0) / gate_ns
    limiting = "dephasing (T2)" if t2_us < t1_us else "relaxation (T1)"
    pure_dephasing_us = (1.0 / max(1.0 / t2_us - 1.0 / (2.0 * t1_us), 1e-12)
                         if consistent else None)

    return {
        "schema": "franklin.quantum.coherence.v1", "ok": consistent,
        "operations_per_coherence_time": round(gates, 1),
        "limiting_mechanism": limiting,
        "pure_dephasing_time_us": (round(pure_dephasing_us, 4)
                                   if pure_dephasing_us else None),
        "t2_over_2t1": round(t2_us / (2.0 * t1_us), 4),
        "detail": (
            f"T2 = {t2_us:g} µs exceeds the 2*T1 = {2 * t1_us:g} µs ceiling, "
            "which is physically impossible — one of these measurements is "
            "wrong"
            if not consistent else
            f"about {gates:.0f} gate(s) fit inside T2, limited by {limiting}"
            + (f"; pure dephasing is {pure_dephasing_us:.1f} µs, so shielding "
               "the noise causing it would help more than improving T1"
               if pure_dephasing_us and pure_dephasing_us < 2 * t1_us else "")),
        "validity": ["exponential decay with a single rate; 1/f-dominated "
                     "systems decay non-exponentially and a single T2 "
                     "understates the useful window"],
    }


def cryogenic_load(stages_k: list[float], loads_w: list[float], *,
                   efficiency_fraction: float = 0.15) -> dict[str, Any]:
    """Wall-plug power for a cryostat, which is where the surprise lives.

    Carnot makes cold expensive in a way that is easy to underestimate: a watt
    at 4 K costs about seventy-five watts of ideal input, and a real machine is
    several times worse again. Sizing the plug from the heat load without this
    factor is the standard way a cryogenic system arrives without enough power.
    """

    if len(stages_k) != len(loads_w):
        return {"ok": False, "reason": "one load per stage is required"}

    ambient = 300.0
    rows = []
    total_ideal = 0.0
    for temperature, load in zip(stages_k, loads_w):
        if temperature <= 0 or temperature >= ambient:
            continue
        carnot = (ambient - temperature) / temperature
        ideal = load * carnot
        total_ideal += ideal
        rows.append({
            "stage_k": temperature, "load_w": load,
            "carnot_penalty": round(carnot, 2),
            "ideal_input_w": round(ideal, 2),
            "real_input_w": round(ideal / max(efficiency_fraction, 1e-6), 1),
        })

    real = total_ideal / max(efficiency_fraction, 1e-6)
    worst = max(rows, key=lambda r: r["real_input_w"]) if rows else None
    return {
        "schema": "franklin.quantum.cryogenic.v1", "ok": bool(rows),
        "stages": rows,
        "total_ideal_input_w": round(total_ideal, 2),
        "total_wall_plug_w": round(real, 1),
        "efficiency_fraction": efficiency_fraction,
        "detail": (
            f"{real:.0f} W at the wall for {sum(loads_w):g} W of cooling"
            + (f"; the {worst['stage_k']:g} K stage dominates at "
               f"{worst['real_input_w']:.0f} W, a "
               f"{worst['carnot_penalty']:.0f}x Carnot penalty — a milliwatt "
               "saved there is worth a watt saved at room temperature"
               if worst else "")),
        "validity": [f"Carnot times a flat {efficiency_fraction:.0%} of ideal; "
                     "real cryocoolers vary from 5% to 30% and the figure "
                     "should come from the machine's own curve"],
    }
