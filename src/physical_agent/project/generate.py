"""Generating architectures from requirements, for any kind of machine.

``architecture.candidates`` enumerates five ways to build a small arm. They are
good options and the scoring around them is sound, but the options themselves
are a literal list, parameterised by ``payload_kg`` and ``reach_m`` — so the
generator can only ever propose an arm, and a drone or a thermal loop or an
instrument gets an arm-shaped answer or none.

The general form drops the list. An architecture is an assignment of
*approaches* to *functions*: the functions come from what the requirements
demand, the approaches come from a declarative library, and the candidates are
the assignments that survive compatibility pruning. Nothing in the mechanism
knows what an arm is.

Three things make this produce engineering rather than combinatorics:

**Functions are derived, not declared.** A requirement in the thermal domain
demanding a temperature limit implies something must reject heat. The generator
reads the requirement set and infers the functions that must exist, so adding a
requirement adds a function and adding a domain adds a family of candidates.

**Approaches carry their own preconditions.** A liquid loop is an approach to
rejecting heat that is disqualified below a certain dissipation, not merely
scored badly. Filtering on applicability before scoring is what stops the
generator from proposing a pump for two watts.

**The output is a surface, not a winner.** Real architecture selection is a
trade-off, and collapsing it to one ranked answer hides the shape. The Pareto
front is returned alongside the pick, so the alternatives that are better on
some axis are visible rather than merely outranked.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

#: Requirement domain -> the functions something must perform to meet it.
#: This is the inference that replaces the hardcoded function list: a project
#: acquires the function of rejecting heat because it has a thermal limit, not
#: because somebody wrote "reject_heat" in a table about arms.
DOMAIN_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "mechanical": ("carry_load", "hold_geometry"),
    "kinematic": ("actuate_motion", "sense_state"),
    "structural": ("carry_load", "hold_geometry"),
    "thermal": ("reject_heat",),
    "electrical": ("deliver_power", "convert_power"),
    "electronic": ("compute", "communicate"),
    "control": ("compute", "sense_state", "actuate_motion"),
    "optical": ("shape_beam", "sense_state"),
    "fluid": ("move_fluid", "contain_pressure"),
    "chemical": ("react", "contain_pressure"),
    "biological": ("culture", "contain_pressure"),
    "quantum": ("isolate_environment", "sense_state"),
    "safety": ("fail_safe",),
    "cost": (),
    "manufacturing": ("be_manufacturable",),
}


@dataclass(frozen=True)
class Approach:
    """One way of performing one function, and when it applies at all."""

    name: str
    function: str
    domain: str
    description: str
    #: Metric name -> contribution. Conventionally lower is worse for
    #: `capability`-like metrics and better for `cost`-like ones; the scorer is
    #: told which by the project's own criteria, not by this table.
    metrics: dict[str, float] = field(default_factory=dict)
    #: Conditions on the operating point, as (quantity, comparator, value).
    #: An approach outside its condition is excluded, not penalised: proposing
    #: a pumped loop for two watts is not a low-scoring option, it is wrong.
    applies_when: tuple[tuple[str, str, float], ...] = ()
    #: Approach names this cannot coexist with.
    conflicts: tuple[str, ...] = ()
    #: Approach names this needs present elsewhere in the architecture.
    requires: tuple[str, ...] = ()
    note: str = ""

    def applicable(self, operating: dict[str, float]) -> tuple[bool, str]:
        for quantity, comparator, threshold in self.applies_when:
            if quantity not in operating:
                continue
            value = operating[quantity]
            if comparator in ("<=", "<") and not value <= threshold:
                return False, (f"{self.name} needs {quantity} <= {threshold:g}, "
                               f"and it is {value:g}")
            if comparator in (">=", ">") and not value >= threshold:
                return False, (f"{self.name} needs {quantity} >= {threshold:g}, "
                               f"and it is {value:g}")
        return True, ""


#: The library. Data, not code — a new domain is entries here, and the
#: generator does not change.
LIBRARY: tuple[Approach, ...] = (
    # -- carrying load ------------------------------------------------- #
    Approach("printed_shell", "carry_load", "structural",
             "printed closed-section shell",
             {"stiffness": 0.35, "mass": 0.30, "cost": 0.15,
              "manufacturability": 0.95},
             applies_when=(("load_n", "<=", 400.0),),
             note="layer adhesion governs; anisotropic and creeps under "
                  "sustained load"),
    Approach("machined_aluminium", "carry_load", "structural",
             "machined aluminium section",
             {"stiffness": 0.85, "mass": 0.55, "cost": 0.55,
              "manufacturability": 0.70},
             applies_when=(("load_n", "<=", 30000.0),)),
    Approach("carbon_tube_bonded", "carry_load", "structural",
             "bonded carbon tube with metal end fittings",
             {"stiffness": 0.95, "mass": 0.90, "cost": 0.30,
              "manufacturability": 0.40},
             applies_when=(("load_n", "<=", 6000.0),),
             note="excellent until a joint needs rework; bonded ends are not "
                  "serviceable, and the adhesive bond line — not the fibre — "
                  "is what sets the limit"),
    Approach("welded_steel", "carry_load", "structural",
             "welded steel frame",
             {"stiffness": 0.90, "mass": 0.20, "cost": 0.70,
              "manufacturability": 0.60},
             applies_when=(("load_n", ">=", 200.0),)),

    # -- actuation ------------------------------------------------------ #
    Approach("direct_drive", "actuate_motion", "mechanical",
             "motor drives the joint with no reduction",
             {"backdrivability": 1.0, "torque_density": 0.20,
              "efficiency": 0.85, "cost": 0.60, "complexity": 0.95,
              "impact_tolerance": 0.95},
             applies_when=(("torque_nm", "<=", 8.0),)),
    Approach("planetary_gearbox", "actuate_motion", "mechanical",
             "planetary reduction at each joint",
             {"backdrivability": 0.55, "torque_density": 0.70,
              "efficiency": 0.80, "cost": 0.55, "complexity": 0.65,
              "impact_tolerance": 0.45}),
    Approach("harmonic_drive", "actuate_motion", "mechanical",
             "strain-wave reduction, zero backlash",
             {"backdrivability": 0.15, "torque_density": 0.95,
              "efficiency": 0.70, "cost": 0.20, "complexity": 0.50,
              "impact_tolerance": 0.2},
             note="precision at the cost of backdrivability, which matters "
                  "for anything that must be safe near people"),
    Approach("quasi_direct_drive", "actuate_motion", "mechanical",
             "large-diameter motor with a single low-ratio stage",
             {"backdrivability": 0.90, "torque_density": 0.80,
              "efficiency": 0.88, "cost": 0.35, "complexity": 0.55,
              "impact_tolerance": 0.95},
             applies_when=(("torque_nm", "<=", 120.0),),
             note="the legged-robot answer: a reduction low enough to stay "
                  "backdrivable, so the leg absorbs an impact instead of "
                  "transmitting it into a gear tooth, and joint torque can be "
                  "estimated from current rather than needing a sensor. Pays "
                  "for it in motor diameter and mass"),
    Approach("belt_remote", "actuate_motion", "mechanical",
             "motors at the base, belts to the joints",
             {"backdrivability": 0.75, "torque_density": 0.55,
              "efficiency": 0.75, "cost": 0.65, "complexity": 0.40,
              "impact_tolerance": 0.7},
             applies_when=(("torque_nm", "<=", 300.0),),
             note="moves mass off the moving structure and adds compliance "
                  "and a tensioning problem"),
    Approach("hydraulic", "actuate_motion", "fluid",
             "hydraulic cylinders from a central pump",
             {"backdrivability": 0.30, "torque_density": 1.0,
              "efficiency": 0.55, "cost": 0.15, "complexity": 0.20},
             applies_when=(("torque_nm", ">=", 200.0),),
             requires=("pumped_loop",)),

    # -- sensing -------------------------------------------------------- #
    Approach("open_loop_steps", "sense_state", "control",
             "count steps, no feedback",
             {"accuracy": 0.20, "cost": 0.95, "complexity": 0.95},
             conflicts=("harmonic_drive",),
             note="loses position silently on a missed step, which is the "
                  "worst failure mode: wrong and confident"),
    Approach("incremental_encoder", "sense_state", "control",
             "incremental encoder with homing",
             {"accuracy": 0.70, "cost": 0.70, "complexity": 0.70}),
    Approach("absolute_encoder", "sense_state", "control",
             "absolute encoder on each output",
             {"accuracy": 0.95, "cost": 0.40, "complexity": 0.55}),
    Approach("dual_encoder", "sense_state", "control",
             "encoders before and after the reduction",
             {"accuracy": 1.0, "cost": 0.20, "complexity": 0.30},
             note="the only arrangement that observes transmission wear "
                  "rather than inferring it"),

    # -- heat ----------------------------------------------------------- #
    Approach("free_convection", "reject_heat", "thermal",
             "bare surfaces to still air",
             {"capacity": 0.15, "cost": 1.0, "complexity": 1.0},
             applies_when=(("dissipation_w", "<=", 15.0),)),
    Approach("finned_conduction", "reject_heat", "thermal",
             "conducted to a finned housing",
             {"capacity": 0.45, "cost": 0.80, "complexity": 0.85},
             applies_when=(("dissipation_w", "<=", 120.0),)),
    Approach("forced_air", "reject_heat", "thermal",
             "fan over a heatsink",
             {"capacity": 0.70, "cost": 0.60, "complexity": 0.55},
             applies_when=(("dissipation_w", "<=", 800.0),),
             note="introduces a wear item and an acoustic requirement that "
                  "did not previously exist"),
    Approach("pumped_loop", "reject_heat", "thermal",
             "liquid loop to a remote radiator",
             {"capacity": 1.0, "cost": 0.20, "complexity": 0.20},
             applies_when=(("dissipation_w", ">=", 200.0),)),

    # -- power ---------------------------------------------------------- #
    Approach("single_rail", "deliver_power", "electrical",
             "one DC rail to everything",
             {"efficiency": 0.85, "cost": 0.90, "complexity": 0.90},
             applies_when=(("bus_power_w", "<=", 600.0),)),
    Approach("distributed_converters", "deliver_power", "electrical",
             "point-of-load conversion at each drive",
             {"efficiency": 0.92, "cost": 0.55, "complexity": 0.55}),
    Approach("battery_bus", "deliver_power", "electrical",
             "battery bus with a management system",
             {"efficiency": 0.90, "cost": 0.40, "complexity": 0.40},
             requires=("fail_safe_brake",)),

    Approach("linear_regulation", "convert_power", "electrical",
             "linear regulators",
             {"efficiency": 0.35, "cost": 0.95, "complexity": 0.95,
              "noise": 0.95},
             applies_when=(("bus_power_w", "<=", 25.0),)),
    Approach("switching_conversion", "convert_power", "electrical",
             "switching converters",
             {"efficiency": 0.93, "cost": 0.70, "complexity": 0.60,
              "noise": 0.35}),

    # -- compute and comms ---------------------------------------------- #
    Approach("single_mcu", "compute", "electronic",
             "one microcontroller runs everything",
             {"throughput": 0.25, "cost": 0.95, "complexity": 0.90}),
    Approach("mcu_per_joint", "compute", "electronic",
             "a controller at each joint on a bus",
             {"throughput": 0.70, "cost": 0.60, "complexity": 0.55}),
    Approach("soc_with_rt_core", "compute", "electronic",
             "application processor with a real-time core",
             {"throughput": 1.0, "cost": 0.35, "complexity": 0.35}),

    Approach("point_to_point", "communicate", "electronic",
             "direct wiring to each device",
             {"bandwidth": 0.30, "cost": 0.70, "complexity": 0.75},
             applies_when=(("node_count", "<=", 6.0),)),
    Approach("can_bus", "communicate", "electronic",
             "CAN bus",
             {"bandwidth": 0.55, "cost": 0.75, "complexity": 0.70}),
    Approach("ethercat", "communicate", "electronic",
             "EtherCAT",
             {"bandwidth": 1.0, "cost": 0.40, "complexity": 0.45}),

    # -- safety and geometry -------------------------------------------- #
    Approach("hard_stops", "fail_safe", "safety",
             "mechanical hard stops only",
             {"integrity": 0.40, "cost": 0.95, "complexity": 0.95}),
    Approach("fail_safe_brake", "fail_safe", "safety",
             "power-off brakes plus limit switches",
             {"integrity": 0.85, "cost": 0.60, "complexity": 0.60}),
    Approach("dual_channel_estop", "fail_safe", "safety",
             "dual-channel monitored safety circuit",
             {"integrity": 1.0, "cost": 0.30, "complexity": 0.35},
             note="the only option that can back a rated safety claim rather "
                  "than an argued one"),

    Approach("kinematic_mounts", "hold_geometry", "mechanical",
             "kinematically constrained mounts",
             {"repeatability": 0.95, "cost": 0.45, "manufacturability": 0.55}),
    Approach("bolted_flanges", "hold_geometry", "mechanical",
             "bolted flanges with dowels",
             {"repeatability": 0.70, "cost": 0.80, "manufacturability": 0.85}),
    Approach("printed_in_place", "hold_geometry", "mechanical",
             "printed as one piece",
             {"repeatability": 0.35, "cost": 0.95, "manufacturability": 1.0},
             conflicts=("machined_aluminium", "welded_steel")),

    # -- optical, fluid and quantum ------------------------------------- #
    Approach("fixed_singlet", "shape_beam", "optical",
             "single fixed lens",
             {"resolution": 0.30, "cost": 0.95, "complexity": 0.95},
             note="chromatic and spherical aberration both uncorrected; fine "
                  "for one wavelength on axis and nothing else"),
    Approach("achromatic_doublet", "shape_beam", "optical",
             "cemented achromatic doublet",
             {"resolution": 0.70, "cost": 0.70, "complexity": 0.80}),
    Approach("reflective_off_axis", "shape_beam", "optical",
             "off-axis parabolic mirror",
             {"resolution": 0.95, "cost": 0.30, "complexity": 0.40},
             note="no chromatic aberration at all, which is why it is the "
                  "only option across a wide band; alignment is unforgiving"),
    Approach("fibre_coupled", "shape_beam", "optical",
             "fibre delivery with a collimator",
             {"resolution": 0.60, "cost": 0.55, "complexity": 0.65},
             note="moves the source off the instrument, which usually solves "
                  "a thermal problem and creates an alignment one"),

    Approach("passive_isolation", "isolate_environment", "quantum",
             "passive mass-spring isolation stack",
             {"isolation": 0.40, "cost": 0.85, "complexity": 0.85}),
    Approach("active_isolation", "isolate_environment", "quantum",
             "actively cancelled vibration platform",
             {"isolation": 0.80, "cost": 0.40, "complexity": 0.40}),
    Approach("cryogenic_shielding", "isolate_environment", "quantum",
             "multi-stage cryostat with magnetic shielding",
             {"isolation": 1.0, "cost": 0.15, "complexity": 0.20},
             requires=("pumped_loop",),
             note="the Carnot penalty means a milliwatt at the cold stage "
                  "costs watts at the wall"),

    Approach("gravity_feed", "move_fluid", "fluid", "gravity feed",
             {"head": 0.15, "cost": 1.0, "complexity": 1.0}),
    Approach("peristaltic", "move_fluid", "fluid", "peristaltic pump",
             {"head": 0.45, "cost": 0.70, "complexity": 0.75},
             note="the only common pump whose wetted path is a replaceable "
                  "tube, which is why sterile processes use it"),
    Approach("centrifugal_pump", "move_fluid", "fluid", "centrifugal pump",
             {"head": 0.80, "cost": 0.55, "complexity": 0.55}),

    Approach("welded_vessel", "contain_pressure", "fluid",
             "welded and coded pressure vessel",
             {"integrity": 0.95, "cost": 0.25, "complexity": 0.35}),
    Approach("clamped_flanges", "contain_pressure", "fluid",
             "clamped flanges with elastomer seals",
             {"integrity": 0.60, "cost": 0.75, "complexity": 0.80}),

    Approach("design_for_assembly", "be_manufacturable", "manufacturing",
             "few parts, one fastener family, no blind assembly",
             {"manufacturability": 0.95, "cost": 0.80, "complexity": 0.85}),
    Approach("modular_cartridges", "be_manufacturable", "manufacturing",
             "repeated joint cartridges",
             {"manufacturability": 0.80, "cost": 0.55, "complexity": 0.60,
              "serviceability": 0.95}),
)


@dataclass
class Option:
    """One generated architecture: which approach performs which function."""

    name: str
    assignment: dict[str, Approach]
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def description(self) -> str:
        return "; ".join(f"{function}: {approach.description}"
                         for function, approach in
                         sorted(self.assignment.items()))


def required_functions(requirements: Sequence[Any]) -> dict[str, list[str]]:
    """Which functions the requirement set implies, and what implied each."""

    implied: dict[str, list[str]] = {}
    for requirement in requirements:
        domain = str(getattr(requirement, "domain", "") or "")
        for function in DOMAIN_FUNCTIONS.get(domain, ()):
            implied.setdefault(function, []).append(
                getattr(requirement, "name", "") or getattr(requirement, "id", ""))
    return implied


def _compatible(assignment: dict[str, Approach]) -> tuple[bool, str]:
    chosen = {approach.name for approach in assignment.values()}
    for approach in assignment.values():
        clash = chosen & set(approach.conflicts)
        if clash:
            return False, f"{approach.name} conflicts with {sorted(clash)[0]}"
        missing = set(approach.requires) - chosen
        if missing:
            return False, f"{approach.name} requires {sorted(missing)[0]}"
    return True, ""


def _pareto(options: Sequence[Option], senses: dict[str, str]
            ) -> list[Option]:
    """Options not beaten on every axis at once.

    The front rather than the winner, because "best" needs weights and the
    weights are a judgement the generator should surface rather than bury.
    """

    front: list[Option] = []
    for option in options:
        dominated = False
        for other in options:
            if other is option:
                continue
            better_somewhere = False
            worse_somewhere = False
            for metric, sense in senses.items():
                a = option.metrics.get(metric, 0.0)
                b = other.metrics.get(metric, 0.0)
                if sense == "max":
                    if b > a:
                        better_somewhere = True
                    if b < a:
                        worse_somewhere = True
                else:
                    if b < a:
                        better_somewhere = True
                    if b > a:
                        worse_somewhere = True
            if better_somewhere and not worse_somewhere:
                dominated = True
                break
        if not dominated:
            front.append(option)
    return front


def generate(requirements: Sequence[Any], *,
             operating: dict[str, float] | None = None,
             weights: dict[str, float] | None = None,
             library: Sequence[Approach] = LIBRARY,
             seed: int = 7,
             limit: int = 4000) -> dict[str, Any]:
    """Enumerate architectures for whatever these requirements describe.

    Returns the ranked options, the Pareto front, and — as importantly — the
    approaches excluded and why, because an empty result that does not say what
    it ruled out is indistinguishable from a broken generator.
    """

    point = dict(operating or {})
    functions = required_functions(requirements)
    if not functions:
        return {"schema": "franklin.generate.v1", "ok": False,
                "reason": ("no requirement names a domain this library has "
                           "approaches for; the requirement set implies no "
                           "function, so there is nothing to architect"),
                "known_domains": sorted(DOMAIN_FUNCTIONS)}

    by_function: dict[str, list[Approach]] = {}
    excluded: list[dict[str, str]] = []
    for approach in library:
        if approach.function not in functions:
            continue
        ok, why = approach.applicable(point)
        if ok:
            by_function.setdefault(approach.function, []).append(approach)
        else:
            excluded.append({"approach": approach.name, "why": why})

    unmet = [function for function in functions if function not in by_function]
    if unmet:
        return {
            "schema": "franklin.generate.v1", "ok": False,
            "reason": (f"no applicable approach for {unmet[0]!r} at this "
                       "operating point — every candidate was excluded by its "
                       "own validity condition, which is a statement about the "
                       "duty, not about the library"),
            "unmet_functions": unmet, "excluded": excluded,
            "implied_by": {f: functions[f] for f in unmet},
        }

    ordered = sorted(by_function)
    combinations = 1
    for function in ordered:
        combinations *= len(by_function[function])

    options: list[Option] = []
    rejected: list[dict[str, str]] = []

    # `itertools.product` varies the first axis slowest, so taking the first
    # `limit` entries does not sample the space — it fixes the earliest
    # functions at their first approach and permutes the rest. With eleven
    # functions and four ways to actuate, a 2000-of-20736 prefix evaluated
    # exactly one actuation approach and reported it as the winner, which is
    # how a quasi-direct-drive leg lost to a planetary gearbox under weights
    # that tripled backdrivability. When the space does not fit, sample it.
    every = list(itertools.product(*(by_function[f] for f in ordered)))
    sampled = len(every) > limit
    if sampled:
        rng = random.Random(seed)
        # Keep one combination per approach of every function, so nothing is
        # invisible, then fill the remainder at random.
        anchored: list[tuple[Approach, ...]] = []
        for position, function in enumerate(ordered):
            for approach in by_function[function]:
                pick = [rng.choice(by_function[f]) for f in ordered]
                pick[position] = approach
                anchored.append(tuple(pick))
        remainder = max(limit - len(anchored), 0)
        every = anchored + rng.sample(every, min(remainder, len(every)))

    for picks in every:
        assignment = dict(zip(ordered, picks))
        ok, why = _compatible(assignment)
        if not ok:
            rejected.append({"why": why})
            continue
        metrics: dict[str, float] = {}
        for approach in assignment.values():
            for metric, value in approach.metrics.items():
                # The weakest link governs a capability the whole machine must
                # have: an architecture is only as accurate as its worst
                # sensing approach, not the average of its parts.
                metrics[metric] = min(metrics.get(metric, value), value)
        options.append(Option(
            name="+".join(a.name for a in picks[:3]) + (
                "+..." if len(picks) > 3 else ""),
            assignment=assignment, metrics=metrics))

    if not options:
        return {"schema": "franklin.generate.v1", "ok": False,
                "reason": ("every combination was ruled out by a conflict or a "
                           "missing prerequisite"),
                "rejected": rejected[:10], "combinations": combinations}

    # Every metric in the library is written so that higher is better:
    # `complexity` 0.95 means simplest, `mass` 0.90 means lightest, `cost` 0.95
    # means cheapest. Special-casing some of them as "minimise" inverted
    # exactly those three, so the scorer rewarded designs for being heavy and
    # complicated — and a quasi-direct-drive leg lost to a planetary gearbox
    # under weights that tripled backdrivability, which is the opposite of what
    # those weights asked for. One convention, applied everywhere.
    senses = {metric: "max"
              for option in options for metric in option.metrics}
    applied = weights or {metric: 1.0 for metric in senses}
    for option in options:
        option.metrics["_score"] = sum(
            applied.get(metric, 0.0)
            * (value if senses.get(metric) == "max" else -value)
            for metric, value in option.metrics.items() if metric != "_score")

    options.sort(key=lambda o: -o.metrics["_score"])
    front = _pareto(options, senses)

    best = options[0]
    return {
        "schema": "franklin.generate.v1", "ok": True,
        "functions": {f: functions[f] for f in ordered},
        "approaches_per_function": {f: len(by_function[f]) for f in ordered},
        "combinations": combinations,
        "evaluated": len(options),
        "exhaustive": not sampled,
        "excluded_by_validity": excluded,
        "rejected_by_compatibility": len(rejected),
        "options": [
            {"name": option.name, "score": round(option.metrics["_score"], 4),
             "assignment": {f: a.name for f, a in option.assignment.items()},
             "metrics": {k: round(v, 3) for k, v in option.metrics.items()
                         if k != "_score"},
             "on_pareto_front": option in front}
            for option in options[:12]],
        "pareto_front_size": len(front),
        "selected": {"name": best.name,
                     "assignment": {f: a.name
                                    for f, a in best.assignment.items()},
                     "description": best.description},
        "detail": (
            f"{len(functions)} function(s) implied by the requirements, "
            f"{combinations} combination(s), {len(options)} viable, "
            f"{len(front)} on the Pareto front"
            + (f"; {len(excluded)} approach(es) excluded by their own validity "
               "conditions at this operating point" if excluded else "")),
        "scope": ("metrics are comparative figures for ranking architectures, "
                  "not predictions — an architecture is chosen before anything "
                  "is sized, and a number here is a claim about which option is "
                  "better, never about what a design will achieve"),
    }
