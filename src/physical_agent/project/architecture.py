"""Architecture generation: several candidates, scored, with the trade named.

A design decision made without an alternative is a preference. This engine
generates genuinely different decompositions of the same requirements, scores
each against criteria derived from the requirements themselves, and — the part
that matters — records what the winner is *worse* at.

The scoring is deliberately not a single number rolled up in secret. Each
criterion is reported with its raw value and its weight, because the choice
between a cheap architecture and a stiff one is the engineer's, and a scalar
hides which way it went.

Candidates are generated from a small set of real architectural choices for an
arm — where the actuator sits, how the reduction is done, whether the structure
is printed or extruded. Those are the decisions that actually change the
machine; permuting fastener sizes would produce more candidates and no
information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import Architecture, Function, Project, Provenance, Subsystem, new_id

#: The subsystems any articulated machine has. Named once so every candidate
#: decomposes the same way and the comparison is like for like.
FUNCTIONS: list[tuple[str, str, str]] = [
    ("carry_payload", "mechanical", "hold the rated load at full reach"),
    ("position_joints", "kinematic", "move each axis to a commanded angle"),
    ("transmit_torque", "mechanical", "get motor torque to the joint"),
    ("sense_position", "control", "know where each joint is"),
    ("drive_actuators", "electrical", "convert commands to motor current"),
    ("distribute_power", "electrical", "feed every drive from one supply"),
    ("communicate", "control", "carry commands and telemetry"),
    ("reject_heat", "thermal", "keep motors and drives inside their limits"),
    ("limit_travel", "safety", "stop each axis before it damages itself"),
    ("hold_on_power_loss", "safety", "not drop the payload when power fails"),
    ("mount_tooling", "mechanical", "attach and feed an end effector"),
]


@dataclass
class Candidate:
    """One architectural option, before it becomes a scored Architecture."""

    name: str
    description: str
    #: subsystem name -> the approach it takes
    choices: dict[str, str] = field(default_factory=dict)
    #: Raw engineering figures the scorer reads.
    metrics: dict[str, float] = field(default_factory=dict)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)


#: The candidates. Each is a real way to build a small arm, and they differ in
#: the ways that change the outcome rather than in detail.
def candidates(*, payload_kg: float, reach_m: float,
               axes: int) -> list[Candidate]:
    """Generate architectures for the stated duty."""

    torque = payload_kg * 9.81 * reach_m

    return [
        Candidate(
            name="direct_drive_printed",
            description=("motors at each joint driving directly, printed "
                         "structure"),
            choices={
                "transmit_torque": "none — motor drives the joint directly",
                "position_joints": "stepper, open loop",
                "structural_system": "printed PETG links",
                "sense_position": "none; steps are counted",
            },
            metrics={
                # No reduction means the motor carries the full joint torque.
                "actuator_torque_nm": torque,
                "part_count": 18.0,
                "backlash_rad": 0.0,
                "cost_usd": 4 * 32.0 + 60.0,
                "mass_kg": 4 * 1.4 + 0.8,
                "assembly_hours": 3.0,
                "stiffness_rank": 2.0,
            },
            strengths=["no backlash at all — the transmission cannot add any",
                       "fewest moving parts to wear or align"],
            weaknesses=[
                f"needs {torque:.1f} N·m at every joint, so the motors are "
                "large and heavy",
                "the motors' own mass is carried by the joints below them",
                "a stepper that loses steps has no way to notice"]),

        Candidate(
            name="geared_printed",
            description=("planetary reduction at each joint, printed "
                         "structure"),
            choices={
                "transmit_torque": "10:1 planetary gearbox",
                "position_joints": "stepper through reduction",
                "structural_system": "printed PETG links",
                "sense_position": "magnetic encoder on the output",
            },
            metrics={
                "actuator_torque_nm": torque / 10.0 / 0.9,
                "part_count": 34.0,
                "backlash_rad": 0.0087,
                "cost_usd": 4 * (14.0 + 48.0) + 60.0,
                "mass_kg": 4 * (0.40 + 0.38) + 0.8,
                "assembly_hours": 6.0,
                "stiffness_rank": 3.0,
            },
            strengths=["small cheap motors; the reduction does the work",
                       "much lower motor mass carried by the joints below"],
            weaknesses=[
                "0.5° of planetary backlash lands directly on the tool as "
                "position error",
                "more parts to align, and a gearbox per joint to service"]),

        Candidate(
            name="belt_remote_drive",
            description=("motors in the base, belts to the joints, printed "
                         "structure"),
            choices={
                "transmit_torque": "toothed belt, 3:1, motor at the base",
                "position_joints": "stepper at the base",
                "structural_system": "printed PETG links",
                "sense_position": "magnetic encoder at the joint",
            },
            metrics={
                "actuator_torque_nm": torque / 3.0 / 0.95,
                "part_count": 46.0,
                "backlash_rad": 0.002,
                "cost_usd": 4 * (19.0 + 22.0) + 70.0,
                "mass_kg": 4 * 0.18 + 1.4,
                "assembly_hours": 9.0,
                "stiffness_rank": 2.0,
            },
            strengths=[
                "the arm itself is light — the motors do not move with it, "
                "which is the single biggest lever on required torque",
                "little backlash, and the belt is compliant rather than "
                "notchy"],
            weaknesses=[
                "belt stretch is a compliance in series with the joint and it "
                "varies with load",
                "routing four belts through a moving arm is the hardest part "
                "of the build",
                "tension must be maintained or the belt skips teeth"]),

        Candidate(
            name="harmonic_aluminium",
            description=("strain wave reduction, aluminium extrusion "
                         "structure"),
            choices={
                "transmit_torque": "50:1 strain wave gearset",
                "position_joints": "stepper through reduction",
                "structural_system": "aluminium extrusion links",
                "sense_position": "magnetic encoder on the output",
            },
            metrics={
                "actuator_torque_nm": torque / 50.0 / 0.8,
                "part_count": 30.0,
                "backlash_rad": 0.00029,
                "cost_usd": 4 * (9.5 + 210.0) + 90.0,
                "mass_kg": 4 * (0.28 + 0.26) + 1.6,
                "assembly_hours": 7.0,
                "stiffness_rank": 5.0,
            },
            strengths=[
                "near-zero backlash — the only candidate that reaches sub-"
                "millimetre repeatability on transmission alone",
                "aluminium links are an order of magnitude stiffer than "
                "printed ones"],
            weaknesses=[
                "the gearsets dominate the cost; this is the expensive option "
                "by a wide margin",
                "not printable — it needs bought extrusion and machined "
                "adapters"]),
    ][:max(1, 4)] if axes > 0 else []


#: What to score on, and where each criterion's weight comes from. Weights are
#: derived from the requirements rather than fixed, so a project with a tight
#: cost cap scores differently from one with a tight repeatability target.
def criteria(project: Project) -> dict[str, tuple[str, float]]:
    """Scoring criteria as ``{metric: (sense, weight)}``."""

    weights: dict[str, tuple[str, float]] = {
        "cost_usd": ("minimize", 1.0),
        "mass_kg": ("minimize", 1.0),
        "backlash_rad": ("minimize", 1.0),
        "part_count": ("minimize", 0.5),
        "assembly_hours": ("minimize", 0.5),
        "stiffness_rank": ("maximize", 1.0),
        "actuator_torque_nm": ("minimize", 0.8),
    }
    for requirement in project.requirements:
        if requirement.kind != "hard":
            continue
        # A stated requirement raises the weight of the criterion it bears on:
        # the specification is the statement of what this machine is for.
        if requirement.name == "cost_usd":
            weights["cost_usd"] = ("minimize", 2.5)
        elif requirement.name == "repeatability_m":
            weights["backlash_rad"] = ("minimize", 3.0)
            weights["stiffness_rank"] = ("maximize", 2.0)
        elif requirement.name == "payload_kg":
            weights["actuator_torque_nm"] = ("minimize", 1.5)
        elif requirement.name == "printable":
            weights["printability"] = ("maximize", 2.0)
    return weights


def _printability(candidate: Candidate) -> float:
    return 0.0 if "aluminium" in candidate.choices.get(
        "structural_system", "") else 1.0


def generate(project: Project, *, payload_kg: float = 0.5,
             reach_m: float = 0.5, axes: int = 4) -> dict[str, Any]:
    """Generate, score and rank architectures; record them on the project."""

    options = candidates(payload_kg=payload_kg, reach_m=reach_m, axes=axes)
    if not options:
        return {"ok": False, "reason": "no architecture applies to 0 axes"}

    weights = criteria(project)
    for option in options:
        option.metrics["printability"] = _printability(option)

    # Feasibility before preference. A candidate that breaks a hard
    # requirement is not a low-scoring option, it is not an option — and
    # letting the weighted score rank it first is how an architecture that
    # cannot meet the cost cap gets selected because it is stiff.
    feasible, infeasible = [], []
    for option in options:
        violations = _violations(project, option)
        if violations:
            infeasible.append((option, violations))
        else:
            feasible.append(option)
    if not feasible:
        return {
            "ok": False,
            "reason": ("every candidate architecture violates a hard "
                       "requirement"),
            "infeasible": [
                {"name": o.name, "violations": v} for o, v in infeasible],
            "advice": ("relax whichever requirement appears in every list — it "
                       "is the one making the machine impossible"),
        }
    options = feasible

    # Normalise each metric across the candidates so the weights mean what they
    # say. Scoring raw values would let cost, measured in hundreds, drown
    # backlash, measured in thousandths.
    ranges: dict[str, tuple[float, float]] = {}
    for metric in weights:
        values = [o.metrics.get(metric, 0.0) for o in options]
        ranges[metric] = (min(values), max(values))

    scored: list[tuple[float, Candidate, dict[str, float]]] = []
    for option in options:
        total = 0.0
        breakdown: dict[str, float] = {}
        for metric, (sense, weight) in weights.items():
            low, high = ranges[metric]
            raw = option.metrics.get(metric, 0.0)
            if high == low:
                normalised = 0.0
            else:
                normalised = (raw - low) / (high - low)
                if sense == "maximize":
                    normalised = 1.0 - normalised
            breakdown[metric] = raw
            total += weight * normalised
        scored.append((total, option, breakdown))

    scored.sort(key=lambda row: row[0])
    created: list[str] = []
    architectures: list[Architecture] = []

    for rank, (score, option, breakdown) in enumerate(scored):
        subsystems = [
            Subsystem(id=new_id("fn"), name=name,
                      domain=domain,  # type: ignore[arg-type]
                      note=option.choices.get(name, purpose))
            for name, domain, purpose in FUNCTIONS]
        architecture = Architecture(
            id=new_id("arch"), name=option.name,
            subsystems=subsystems, scores=breakdown, total_score=score,
            rationale=option.description,
            tradeoffs=option.weaknesses,
            rejected_because=("" if rank == 0 else
                              _rejected_because(scored[0][1], option,
                                                weights)),
            provenance=Provenance(source="architecture generator",
                                  confidence="assumed"),
            note="; ".join(option.strengths))
        project.add(architecture)
        created.append(architecture.id)
        architectures.append(architecture)

    project.selected_architecture = architectures[0].id
    project.revise(
        f"generated {len(architectures)} architecture(s) and selected "
        f"{architectures[0].name}", created=created)

    return {
        "schema": "franklin.architecture.v1",
        "ok": True,
        "candidates": [
            {"name": a.name, "score": a.total_score, "rank": index + 1,
             "rationale": a.rationale, "metrics": a.scores,
             "strengths": a.note.split("; "), "tradeoffs": a.tradeoffs,
             "rejected_because": a.rejected_because}
            for index, a in enumerate(architectures)],
        "infeasible": [{"name": o.name, "violations": v}
                       for o, v in infeasible],
        "selected": architectures[0].name,
        "selected_id": architectures[0].id,
        "weights": {k: {"sense": v[0], "weight": v[1]}
                    for k, v in weights.items()},
        "why": _why(architectures[0], weights),
        "what_it_costs": architectures[0].tradeoffs,
        "verdict": (
            f"{architectures[0].name} scores {architectures[0].total_score:.2f} "
            f"against {architectures[1].total_score:.2f} for "
            f"{architectures[1].name}"
            if len(architectures) > 1 else architectures[0].name),
    }


def _violations(project: Project, option: Candidate) -> list[str]:
    """Hard requirements this architecture cannot meet as characterised."""

    rows = []
    for requirement in project.requirements:
        if requirement.kind != "hard" or requirement.target is None:
            continue
        metric = {"cost_usd": "cost_usd", "mass_kg": "mass_kg",
                  "printable": "printability"}.get(requirement.name)
        if metric is None:
            continue
        value = option.metrics.get(metric)
        if value is None:
            continue
        if requirement.name == "printable":
            if value < 1.0:
                rows.append("not printable, and the specification requires it")
            continue
        if requirement.comparator == "<=" and value > requirement.target:
            rows.append(f"{requirement.name} {value:g} exceeds the "
                        f"{requirement.target:g} {requirement.unit} limit")
        elif requirement.comparator == ">=" and value < requirement.target:
            rows.append(f"{requirement.name} {value:g} is below the "
                        f"{requirement.target:g} {requirement.unit} minimum")
    return rows


def _rejected_because(winner: Candidate, loser: Candidate,
                      weights: dict[str, tuple[str, float]]) -> str:
    """The single criterion that most separates a loser from the winner."""

    worst = ("", 0.0)
    for metric, (sense, weight) in weights.items():
        a = winner.metrics.get(metric, 0.0)
        b = loser.metrics.get(metric, 0.0)
        if a == b:
            continue
        loses = (b > a) if sense == "minimize" else (b < a)
        if not loses:
            continue
        gap = abs(b - a) / max(abs(a), 1e-9) * weight
        if gap > worst[1]:
            worst = (f"{metric} is {b:g} against {a:g}", gap)
    return worst[0] or "scored lower overall without one dominant criterion"


def _why(chosen: Architecture, weights: dict[str, tuple[str, float]]) -> str:
    heavy = sorted(weights.items(), key=lambda kv: -kv[1][1])[:2]
    return (f"{chosen.name} wins on the criteria the requirements weight most: "
            + ", ".join(f"{k} ({v[1]:g}x)" for k, v in heavy)
            + f". Its metrics there are "
            + ", ".join(f"{k}={chosen.scores.get(k, 0):g}" for k, _ in heavy))
