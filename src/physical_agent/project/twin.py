"""Design-level coupling: the loops that cross subsystem boundaries.

The electrothermal loop — hotter winding, higher resistance, more heat — is
**not** here. It lives in :func:`physical_agent.hardware.multiphysics.solve_electrothermal`,
which solves it against real magnetics and reports its gain in closed form
(``alpha*I^2*R*Rth``) rather than by numerical perturbation, plus the current at
which that gain reaches one. This module calls it. An earlier version of this
file reimplemented it with a surrogate and was strictly worse.

What is here is the loop that module does not close, because it is not a physics
coupling but a *design* one:

    a heavier actuator needs more torque
        -> a bigger actuator
            -> which is heavier

That spiral runs through geometry, mechanics and actuation, and it is the loop
that decides whether a machine converges on a size at all. Around it the domains
are swept Gauss-Seidel to a fixed point, with the electrothermal step delegated.

Two reporting rules carried over, because they are what make a coupled result
usable:

*A loop gain is a round trip.* Perturb a variable, sweep, read the same variable
back. Reading a *different* variable measures a one-way sensitivity, which is a
useful number and not a stability one — `link_section -> mass` has a ratio of
1.11 and can no more diverge than a ruler can. The two are reported separately.

*A diverging design has no operating point.* The last iterate is not offered as
one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Project

#: Values a domain reports *about* the solve rather than state it contributes
#: to it. Under-relaxing these is meaningless and, for the divergence flag,
#: actively wrong: a boolean 1.0 relaxed at 0.7 decays to 0.7, then 0.91, and
#: never crosses the threshold that was supposed to stop the iteration.
DIAGNOSTIC_KEYS = frozenset({
    "electrothermal_gain", "runaway_current_a", "electrothermal_diverged",
})

#: Convergence on the relative change of every coupled state variable.
TOLERANCE = 1e-4
MAX_SWEEPS = 40

#: Copper resistivity temperature coefficient. The reason the electrical and
#: thermal domains are coupled at all rather than merely adjacent.
COPPER_ALPHA = 0.00393
GRAVITY = 9.81


@dataclass
class Domain:
    """One domain in the sweep: what it reads, what it writes, how it solves."""

    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    solve: Callable[[dict[str, float], Project, dict[str, Any]], dict[str, float]]
    note: str = ""


@dataclass
class Coupling:
    """A measured loop gain between two state variables."""

    driver: str
    driven: str
    gain: float
    note: str = ""

    @property
    def stable(self) -> bool:
        return abs(self.gain) < 1.0


# --------------------------------------------------------------------- #
# the domains
# --------------------------------------------------------------------- #


def _geometry(state: dict[str, float], project: Project,
              options: dict[str, Any]) -> dict[str, float]:
    """Structural mass from the current section, and the stiffness it gives."""

    section = state["link_section_m"]
    wall = options.get("wall_m", 0.003)
    density = options.get("density_kg_m3", 1270.0)
    length = options.get("reach_m", 0.5)

    area = section ** 2 - max(0.0, section - 2 * wall) ** 2
    structure_mass = area * length * density * 1.15
    second_moment = ((section ** 4
                      - max(0.0, section - 2 * wall) ** 4) / 12.0)
    return {"structure_mass_kg": structure_mass,
            "second_moment_m4": second_moment}


def _mechanics(state: dict[str, float], project: Project,
               options: dict[str, Any]) -> dict[str, float]:
    """Joint torque from payload, structure and the actuators' own mass.

    The actuator mass term is the coupling that makes this a fixed point rather
    than a calculation: a bigger motor is heavier, and the joints below carry
    it.
    """

    payload = options.get("payload_kg", 0.5)
    reach = options.get("reach_m", 0.5)
    safety = options.get("safety_factor", 1.5)

    carried = (payload
               + state["structure_mass_kg"] * 0.5
               + state["actuator_mass_kg"] * options.get("carried_fraction",
                                                         0.6))
    torque = carried * GRAVITY * reach * safety

    modulus = options.get("modulus_pa", 2.02e9)
    deflection = (payload * GRAVITY * reach ** 3
                  / (3 * modulus * max(state["second_moment_m4"], 1e-12)))
    return {"required_torque_nm": torque, "deflection_m": deflection}


def _actuation(state: dict[str, float], project: Project,
               options: dict[str, Any]) -> dict[str, float]:
    """Current for the required torque, at the winding's present temperature.

    The torque constant of a magnet machine falls with temperature; a stepper's
    usable torque falls for the same reason. Holding kt fixed while the winding
    heats is what makes an uncoupled analysis optimistic exactly where it
    matters.
    """

    ratio = options.get("gear_ratio", 10.0)
    efficiency = options.get("gear_efficiency", 0.9)
    kt_cold = options.get("torque_constant_nm_a", 0.35)
    kt_alpha = options.get("kt_temperature_coefficient", -0.0011)
    ambient = options.get("ambient_c", 30.0)

    kt = kt_cold * (1.0 + kt_alpha * (state["winding_temperature_c"] - 25.0))
    kt = max(kt, kt_cold * 0.3)
    at_motor = state["required_torque_nm"] / ratio / efficiency
    current = at_motor / kt

    actuator_mass = options.get("actuator_mass_per_nm", 0.55) * at_motor \
        + options.get("actuator_base_mass_kg", 0.28)
    return {"phase_current_a": current, "torque_constant_nm_a": kt,
            "actuator_mass_kg": actuator_mass}


def _electrothermal(state: dict[str, float], project: Project,
                    options: dict[str, Any]) -> dict[str, float]:
    """Winding temperature and dissipation, from the hardware solver.

    Delegated to ``multiphysics.solve_electrothermal``, which decides runaway
    from the closed-form loop gain rather than by watching iterates climb — a
    gain of 0.87 has a real fixed point at 1700 C, so any iteration count
    chosen to catch runaway also stops short of that fixed point and returns
    the last iterate as though it were an answer.
    """

    from ..hardware import multiphysics

    duty = options.get("duty_fraction", 0.4)
    phases = options.get("energised_phases", 2.0)
    path = (options.get("winding_to_case_k_w", 1.65)
            + options.get("case_to_ambient_k_w", 8.0))

    # Duty and phase count scale the heat, not the thermal path, so they are
    # folded into an equivalent continuous current.
    equivalent_current = state["phase_current_a"] * math.sqrt(phases * duty)

    solved = multiphysics.solve_electrothermal(
        magnetics=None,
        current_a=max(equivalent_current, 1e-9),
        resistance_ohm=options.get("winding_resistance_ohm", 1.6),
        thermal_resistance_k_w=path,
        ambient_c=options.get("ambient_c", 30.0),
        maximum_winding_c=options.get("maximum_winding_c", 155.0))

    # A diverged solve reports no temperature — correctly, since none exists.
    # The last iterate is carried only so the sweep has a number to report
    # alongside the divergence flag; it is not an operating point.
    temperature = solved["winding_temperature_c"]
    if temperature is None:
        temperature = solved.get("last_iterate_c") or options.get(
            "ambient_c", 30.0)
    resistance = options.get("winding_resistance_ohm", 1.6) * (
        1.0 + COPPER_ALPHA * (temperature - 20.0))
    dissipation = equivalent_current ** 2 * resistance
    bus_voltage = options.get("bus_voltage_v", 24.0)

    return {
        "winding_temperature_c": temperature,
        "dissipation_w": dissipation,
        "winding_resistance_ohm": resistance,
        "bus_current_a": dissipation / bus_voltage if bus_voltage else 0.0,
        "electrothermal_gain": solved["loop_gain"],
        "runaway_current_a": solved["runaway_current_a"],
        "electrothermal_diverged": 1.0 if solved["diverged"] else 0.0,
    }


DOMAINS: list[Domain] = [
    Domain("geometry", ("link_section_m",),
           ("structure_mass_kg", "second_moment_m4"), _geometry,
           "section drives both mass and bending stiffness"),
    Domain("mechanics", ("structure_mass_kg", "actuator_mass_kg",
                         "second_moment_m4"),
           ("required_torque_nm", "deflection_m"), _mechanics,
           "the actuators' own mass is carried by the joints below them"),
    Domain("actuation", ("required_torque_nm", "winding_temperature_c"),
           ("phase_current_a", "torque_constant_nm_a", "actuator_mass_kg"),
           _actuation, "kt falls as the winding heats"),
    Domain("electrothermal", ("phase_current_a",),
           ("winding_temperature_c", "dissipation_w",
            "winding_resistance_ohm", "bus_current_a",
            "electrothermal_gain", "runaway_current_a",
            "electrothermal_diverged"),
           _electrothermal,
           "delegated to hardware.multiphysics.solve_electrothermal"),
]


# --------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------- #


def initial_state(options: dict[str, Any]) -> dict[str, float]:
    """A cold, unloaded starting point. Deliberately optimistic.

    Starting cold means the first sweep understates temperature and current; if
    the iteration converges from there it has walked *up* to the answer, which
    is the direction that exposes a runaway rather than hiding it.
    """

    return {
        "link_section_m": options.get("link_section_m", 0.030),
        "structure_mass_kg": 0.0,
        "second_moment_m4": 1e-8,
        "actuator_mass_kg": options.get("actuator_base_mass_kg", 0.28),
        "required_torque_nm": 0.0,
        "deflection_m": 0.0,
        "phase_current_a": 0.0,
        "torque_constant_nm_a": options.get("torque_constant_nm_a", 0.35),
        "actuator_mass_kg_prev": 0.0,
        "dissipation_w": 0.0,
        "winding_resistance_ohm": options.get("winding_resistance_ohm", 1.6),
        "bus_current_a": 0.0,
        "electrothermal_gain": 0.0,
        "runaway_current_a": 0.0,
        "electrothermal_diverged": 0.0,
        "winding_temperature_c": options.get("ambient_c", 30.0),
    }


def solve(project: Project, options: dict[str, Any] | None = None, *,
          relaxation: float = 0.7,
          max_sweeps: int = MAX_SWEEPS) -> dict[str, Any]:
    """Iterate the domains to a consistent state, or report that there is none.

    ``relaxation`` under-relaxes each update. Without it the mass and thermal
    loops overshoot and oscillate around a fixed point they would otherwise
    reach — the oscillation then reads as divergence, and a design gets rejected
    for a numerical reason rather than a physical one.
    """

    options = dict(options or {})
    state = initial_state(options)
    history: list[dict[str, float]] = []
    residuals: list[float] = []

    converged = False
    sweep = 0
    for sweep in range(1, max_sweeps + 1):
        previous = dict(state)
        for domain in DOMAINS:
            produced = domain.solve(state, project, options)
            for key, value in produced.items():
                if not math.isfinite(value):
                    return _diverged(
                        state, history, residuals, sweep,
                        f"{domain.name} produced a non-finite "
                        f"{key}; the coupled system has no steady state at "
                        "this operating point")
                if key in DIAGNOSTIC_KEYS:
                    state[key] = value
                else:
                    state[key] = (previous.get(key, value) * (1 - relaxation)
                                  + value * relaxation)

        residual = max(
            (abs(state[k] - previous[k]) / max(abs(previous[k]), 1e-9)
             for k in state if k in previous and k not in DIAGNOSTIC_KEYS),
            default=0.0)
        residuals.append(residual)
        history.append(dict(state))

        if state.get("electrothermal_diverged", 0.0) >= 1.0:
            return _diverged(
                state, history, residuals, sweep,
                (f"the electrothermal loop has gain "
                 f"{state.get('electrothermal_gain', 0.0):.2f} at "
                 f"{state['phase_current_a']:.2f} A — at or above one, so no "
                 f"steady winding temperature exists. Runaway begins at "
                 f"{state.get('runaway_current_a', 0.0):.2f} A. Decided from "
                 "the closed-form gain by hardware.multiphysics, not by "
                 "watching the iterates climb."))

        if residual < TOLERANCE:
            converged = True
            break

    couplings = measure_couplings(project, options, state)
    sensitivities = measure_sensitivities(project, options, state)
    if not converged:
        return _diverged(state, history, residuals, sweep,
                         f"did not settle in {max_sweeps} sweeps; the worst "
                         f"relative change is still {residuals[-1]:.2e}",
                         couplings=couplings)

    dominant = max(couplings, key=lambda c: abs(c.gain), default=None)
    return {
        "schema": "franklin.twin.v1",
        "ok": True, "converged": True,
        "sweeps": sweep, "residual": residuals[-1],
        "state": state,
        "couplings": [
            {"driver": c.driver, "driven": c.driven, "gain": c.gain,
             "stable": c.stable, "note": c.note} for c in couplings],
        "dominant_coupling": (None if dominant is None else {
            "driver": dominant.driver, "driven": dominant.driven,
            "gain": dominant.gain,
            "reading": _read_gain(dominant)}),
        "margin_to_divergence": (
            None if dominant is None else 1.0 - abs(dominant.gain)),
        "sensitivities": sensitivities,
        "history": history[-5:],
        "note": (
            "a consistent operating point across geometry, mechanics, "
            "actuation, power and heat. Every number here is simultaneously "
            "true of the others, which is not the case when the analyses are "
            "run in sequence."),
    }


def _diverged(state: dict[str, float], history: list[dict[str, float]],
              residuals: list[float], sweep: int, reason: str, *,
              couplings: list[Coupling] | None = None) -> dict[str, Any]:
    return {
        "schema": "franklin.twin.v1",
        "ok": False, "converged": False,
        "sweeps": sweep, "reason": reason,
        "last_iterate": state,
        "residuals": residuals[-8:],
        "history": history[-5:],
        "couplings": [
            {"driver": c.driver, "driven": c.driven, "gain": c.gain,
             "stable": c.stable, "note": c.note}
            for c in (couplings or [])],
        "warning": (
            "the last iterate is NOT an operating point. It is where the "
            "iteration had reached when it was stopped, and reporting it as a "
            "result would describe a machine that cannot exist."),
    }


# --------------------------------------------------------------------- #
# loop gains
# --------------------------------------------------------------------- #

#: The genuine feedback loops. Each names a state variable that drives itself
#: back around the sweep — that round trip is what can diverge.
#:
#: A one-way sensitivity is not a loop. `link_section -> structure_mass` has a
#: ratio of about 1.11 for a thin-walled section, and reporting it as a loop
#: gain says "this design is past the stability limit" about every design,
#: including ones that demonstrably converge. Nothing drives the section from
#: the mass, so there is no round trip and nothing to be unstable.
LOOPS: list[tuple[str, str]] = [
    ("actuator_mass_kg",
     "the mass spiral: a heavier actuator needs more torque, which needs a "
     "heavier actuator"),
    ("winding_temperature_c",
     "thermal runaway: a hotter winding has more resistance, dissipates more "
     "and gets hotter"),
    ("phase_current_a",
     "torque fade: more current heats the winding, which lowers kt, which "
     "needs more current"),
]

#: One-way sensitivities, reported separately. Useful for knowing what moves
#: the design, and incapable of instability.
SENSITIVITIES: list[tuple[str, str, str]] = [
    ("link_section_m", "structure_mass_kg",
     "stiffening the structure adds mass the actuators carry"),
    ("link_section_m", "deflection_m",
     "section drives stiffness as the fourth power of depth"),
]


def measure_couplings(project: Project, options: dict[str, Any],
                      state: dict[str, float], *,
                      step: float = 0.02) -> list[Coupling]:
    """Round-trip gain for each feedback loop.

    Perturb a state variable, run one full sweep, and read *the same variable*
    back. That ratio is the loop gain: below 1 the perturbation decays and the
    design has a steady state, above 1 it grows and no amount of iteration
    finds one. Reading a *different* variable measures a sensitivity, which is
    a useful number and not this one.
    """

    measured: list[Coupling] = []
    for variable, note in LOOPS:
        base = state.get(variable)
        if base is None or base == 0.0:
            continue

        perturbed = dict(state)
        perturbed[variable] = base * (1.0 + step)
        for domain in DOMAINS:
            perturbed.update(domain.solve(perturbed, project, options))

        after = perturbed.get(variable)
        if after is None or not math.isfinite(after):
            continue
        gain = ((after - base) / base) / step
        measured.append(Coupling(driver=variable, driven=variable, gain=gain,
                                 note=note))
    return measured


def measure_sensitivities(project: Project, options: dict[str, Any],
                          state: dict[str, float], *,
                          step: float = 0.02) -> list[dict[str, Any]]:
    """One-way influence of an input on an output. Cannot be unstable."""

    rows: list[dict[str, Any]] = []
    for driver, driven, note in SENSITIVITIES:
        base = state.get(driver)
        target = state.get(driven)
        if not base or not target:
            continue
        perturbed = dict(state)
        perturbed[driver] = base * (1.0 + step)
        for domain in DOMAINS:
            perturbed.update(domain.solve(perturbed, project, options))
        after = perturbed.get(driven)
        if after is None or not math.isfinite(after):
            continue
        rows.append({"driver": driver, "driven": driven,
                     "sensitivity": ((after - target) / target) / step,
                     "note": note})
    return rows


def _read_gain(coupling: Coupling) -> str:
    magnitude = abs(coupling.gain)
    if magnitude >= 1.0:
        return (f"gain {coupling.gain:.2f} — this loop amplifies. The design "
                "has no steady state and no amount of iteration will find one.")
    if magnitude >= 0.7:
        return (f"gain {coupling.gain:.2f} — close to the limit. A modest "
                "change to this loop's inputs will stop it converging, so the "
                "design is sensitive rather than merely marginal.")
    if magnitude >= 0.3:
        return (f"gain {coupling.gain:.2f} — the loop matters and is "
                "comfortably stable.")
    return f"gain {coupling.gain:.2f} — weakly coupled; treat as independent."


# --------------------------------------------------------------------- #
# feeding the verification graph
# --------------------------------------------------------------------- #


def run_and_record(project: Project, *, requirement_ids: dict[str, str],
                   inputs: list[str],
                   options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Solve the twin and record its results as one coupled analysis.

    Recorded as a single analysis rather than five, because the results are only
    true together. Splitting them would let one be invalidated while the others
    stood, and the standing ones would be describing a state that no longer
    exists.
    """

    from .verification import judge, record_analysis

    result = solve(project, options)
    if not result["ok"]:
        analysis = record_analysis(
            project, name="coupled twin", domain="system",
            method="coupled_twin", addresses=list(requirement_ids.values()),
            inputs=inputs, results={}, status="failed_to_run",
            reason=result["reason"], confidence="unresolved")
        judge(project, analysis)
        return {**result, "analysis": analysis.id}

    state = result["state"]
    results = {
        "required_torque_nm": state["required_torque_nm"],
        "deflection_m": state["deflection_m"],
        "repeatability_m": state["deflection_m"],
        "current_a": state["phase_current_a"],
        "temperature_c": state["winding_temperature_c"],
        "mass_kg": state["structure_mass_kg"] + state["actuator_mass_kg"],
        "power_w": state["dissipation_w"],
    }
    dominant = result.get("dominant_coupling") or {}
    analysis = record_analysis(
        project, name="coupled twin", domain="system", method="coupled_twin",
        addresses=list(requirement_ids.values()), inputs=inputs,
        results=results,
        assumptions=[
            "geometry, mechanics, actuation, power and heat solved to a "
            "consistent fixed point",
            f"converged in {result['sweeps']} sweep(s) to "
            f"{result['residual']:.1e}",
            f"dominant loop: {dominant.get('driver', '-')} -> "
            f"{dominant.get('driven', '-')} at gain "
            f"{dominant.get('gain', 0.0):.2f}",
        ],
        applicability=(
            "a steady operating point at the stated duty. It does not cover "
            "transients, and the margin to divergence is "
            f"{result.get('margin_to_divergence', 0.0):.2f} — a design change "
            "that raises the dominant loop gain past 1 has no operating point "
            "at all."),
        confidence="simulated")
    evidence = judge(project, analysis)
    return {**result, "analysis": analysis.id,
            "evidence": [{"id": e.id, "requirement": e.requirement_id,
                          "status": e.status} for e in evidence]}
