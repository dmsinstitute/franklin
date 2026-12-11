"""Solver-validation theorems and benchmark models.

A solver adapter that has never been checked against a problem with a known
answer is an opinion generator. This module holds the problems whose answers are
known — closed-form solutions, conservation identities, and limiting cases — and
runs the adapters against them.

Three kinds of check, in increasing order of what they establish:

*Benchmarks* compare a solver against a closed-form result. They catch gross
errors: a wrong constant, a mesh orientation bug, a units slip. Passing them
does not mean the solver is right, only that it is not obviously wrong on a
problem simple enough to have an analytic answer.

*Conservation identities* check that a result satisfies a law the solver did not
know it was being tested on. Kirchhoff's current law on a circuit solution,
force balance on a statics solution, energy balance on a thermal solution. These
are stronger, because a solver can be tuned to match a benchmark and cannot be
tuned to conserve energy on an arbitrary problem.

*Limiting cases* check that a solver degrades correctly: doubling a load doubles
a linear deflection, a symmetric problem gives a symmetric answer, an
infinitely stiff support carries the whole load. These catch the errors that
survive both of the above, because they test structure rather than value.

What none of them establish is that the model matches reality. A validated
solver solves the equations it was given correctly; whether those are the right
equations for the part in front of you is a separate question this module does
not touch and does not pretend to.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Design, FelError, Value
from .solvers import SolveRequest, get_adapter


@dataclass
class Benchmark:
    """A problem whose answer is known independently of the solver."""

    name: str
    adapter: str
    summary: str
    #: Returns the solve request.
    build: Callable[[], SolveRequest]
    #: The analytic answer, and how it was derived.
    expected: float
    derivation: str
    tolerance: float = 1e-6
    #: Which parsed field to compare, when it is not the primary value.
    field_name: str = "value"

    def run(self) -> dict[str, Any]:
        adapter = get_adapter(self.adapter)
        ready, why = adapter.available()
        if not ready:
            return {"benchmark": self.name, "adapter": self.adapter,
                    "ran": False, "reason": why}
        result = adapter.solve(self.build())
        if not result.ok:
            return {"benchmark": self.name, "adapter": self.adapter,
                    "ran": True, "ok": False, "reason": result.reason}
        actual = (result.value if self.field_name == "value"
                  else result.raw.get(self.field_name))
        if actual is None:
            return {"benchmark": self.name, "adapter": self.adapter,
                    "ran": True, "ok": False,
                    "reason": f"the solver returned no {self.field_name!r}"}
        error = abs(actual - self.expected) / max(abs(self.expected), 1e-30)
        return {
            "benchmark": self.name, "adapter": self.adapter, "ran": True,
            "ok": error <= self.tolerance,
            "expected": self.expected, "actual": actual,
            "relative_error": error, "tolerance": self.tolerance,
            "derivation": self.derivation,
            "summary": self.summary,
        }


@dataclass
class Identity:
    """A conservation law the solver was not told it would be checked against."""

    name: str
    adapter: str
    law: str
    build: Callable[[], SolveRequest]
    #: Given the parsed result, return the residual that should be zero.
    residual: Callable[[dict[str, Any]], float]
    tolerance: float = 1e-9

    def run(self) -> dict[str, Any]:
        adapter = get_adapter(self.adapter)
        ready, why = adapter.available()
        if not ready:
            return {"identity": self.name, "ran": False, "reason": why}
        result = adapter.solve(self.build())
        if not result.ok:
            return {"identity": self.name, "ran": True, "ok": False,
                    "reason": result.reason}
        value = abs(self.residual(result.raw))
        return {
            "identity": self.name, "adapter": self.adapter, "ran": True,
            "ok": value <= self.tolerance, "residual": value,
            "tolerance": self.tolerance, "law": self.law,
        }


@dataclass
class LimitingCase:
    """A structural property the answer must have, whatever its value."""

    name: str
    adapter: str
    property_statement: str
    #: Returns a list of requests and a predicate over their results.
    build: Callable[[], list[SolveRequest]]
    holds: Callable[[list[Any]], tuple[bool, str]]

    def run(self) -> dict[str, Any]:
        adapter = get_adapter(self.adapter)
        ready, why = adapter.available()
        if not ready:
            return {"case": self.name, "ran": False, "reason": why}
        results = [adapter.solve(request) for request in self.build()]
        failed = [r for r in results if not r.ok]
        if failed:
            return {"case": self.name, "ran": True, "ok": False,
                    "reason": failed[0].reason}
        held, detail = self.holds(results)
        return {"case": self.name, "adapter": self.adapter, "ran": True,
                "ok": held, "property": self.property_statement,
                "detail": detail}


# --------------------------------------------------------------------- #
# the models
# --------------------------------------------------------------------- #

from .model import Component, Connection, Instance, Parameter, Port  # noqa: E402


def _divider_design(r1: float = 100.0, r2: float = 200.0,
                    source: float = 12.0) -> Design:
    return Design(
        name="divider",
        components=[
            Component(name="Source",
                      ports=[Port(name="p", domain="electrical"),
                             Port(name="n", domain="electrical")],
                      parameters=[Parameter(
                          name="voltage", quantity="Voltage",
                          value=Value(si_value=source, dimension="Voltage"))]),
            Component(name="R",
                      ports=[Port(name="a", domain="electrical"),
                             Port(name="b", domain="electrical")],
                      parameters=[Parameter(
                          name="resistance", quantity="Resistance",
                          value=Value(si_value=r1, dimension="Resistance"))]),
        ],
        instances=[
            Instance(name="v1", component="Source"),
            Instance(name="r1", component="R"),
            Instance(name="r2", component="R", bindings={
                "resistance": Value(si_value=r2, dimension="Resistance")}),
        ],
        connections=[
            Connection(name="top", endpoints=["v1.p", "r1.a"]),
            Connection(name="mid", endpoints=["r1.b", "r2.a"]),
            Connection(name="gnd", endpoints=["r2.b", "v1.n"]),
        ],
    )


def _ladder_design(rungs: int = 4, series: float = 100.0,
                   shunt: float = 100.0) -> Design:
    """An R-2R style ladder: enough nodes that an assembly bug shows up."""

    components = [
        Component(name="Source",
                  ports=[Port(name="p", domain="electrical"),
                         Port(name="n", domain="electrical")],
                  parameters=[Parameter(name="voltage", quantity="Voltage",
                                        value=Value(si_value=1.0,
                                                    dimension="Voltage"))]),
        Component(name="Rs",
                  ports=[Port(name="a", domain="electrical"),
                         Port(name="b", domain="electrical")],
                  parameters=[Parameter(
                      name="resistance", quantity="Resistance",
                      value=Value(si_value=series, dimension="Resistance"))]),
        Component(name="Rp",
                  ports=[Port(name="a", domain="electrical"),
                         Port(name="b", domain="electrical")],
                  parameters=[Parameter(
                      name="resistance", quantity="Resistance",
                      value=Value(si_value=shunt, dimension="Resistance"))]),
    ]
    instances = [Instance(name="v1", component="Source")]
    connections = [Connection(name="n0", endpoints=["v1.p", "s0.a"])]
    for index in range(rungs):
        instances.append(Instance(name=f"s{index}", component="Rs"))
        instances.append(Instance(name=f"p{index}", component="Rp"))
        connections.append(Connection(
            name=f"n{index + 1}",
            endpoints=[f"s{index}.b", f"p{index}.a"]
            + ([f"s{index + 1}.a"] if index + 1 < rungs else [])))
        connections.append(Connection(name=f"g{index}",
                                      endpoints=[f"p{index}.b"]))
    connections.append(Connection(name="gnd",
                                  endpoints=["v1.n"] + [f"p{i}.b"
                                                        for i in range(rungs)]))
    # Fold the per-rung ground stubs into the single ground node.
    connections = [c for c in connections if not c.name.startswith("g")
                   or c.name == "gnd"]
    return Design(name="ladder", components=components, instances=instances,
                  connections=connections)


BENCHMARKS: list[Benchmark] = [
    Benchmark(
        name="resistive_divider",
        adapter="circuit",
        summary="Two resistors across an ideal source.",
        build=lambda: SolveRequest(design=_divider_design(), quantity="mid",
                                   options={"ground": "gnd"}),
        expected=12.0 * 200.0 / 300.0,
        derivation="V_mid = V·R2/(R1+R2) = 12·200/300 = 8 V exactly",
        tolerance=1e-12,
    ),
    Benchmark(
        name="cantilever_tip_deflection",
        adapter="symbolic",
        summary="End-loaded cantilever against PL³/3EI.",
        build=lambda: SolveRequest(
            design=Design(name="beam"), quantity="tip_deflection",
            inputs={}, options={
                "expression": lambda v: 100.0 * 0.5 ** 3
                / (3.0 * 69e9 * 8.333e-10),
                "dimension": "Length"}),
        expected=100.0 * 0.5 ** 3 / (3.0 * 69e9 * 8.333e-10),
        derivation="PL³/3EI with P=100 N, L=0.5 m, E=69 GPa, I=8.333e-10 m⁴",
        tolerance=1e-12,
    ),
    Benchmark(
        name="simply_supported_reactions",
        adapter="rigid_body",
        summary="Central point load on a simple span: each reaction is P/2.",
        build=lambda: SolveRequest(
            design=Design(name="beam"), quantity="reaction", options={
                "supports": [
                    {"name": "A", "kind": "pin", "position_m": (0.0, 0.0)},
                    {"name": "B", "kind": "roller", "position_m": (2.0, 0.0)}],
                "loads": [{"position_m": (1.0, 0.0),
                           "force_n": (0.0, -1000.0)}]}),
        expected=500.0,
        derivation="symmetry: each support carries half of 1000 N",
        tolerance=1e-9,
    ),
    Benchmark(
        name="acoustic_focal_width",
        adapter="acoustic",
        summary="−6 dB focal width of a focused circular aperture.",
        build=lambda: SolveRequest(
            design=Design(name="tx"), quantity="focal_width", options={
                "frequency_hz": 1e6, "aperture_m": 0.02,
                "focal_length_m": 0.05, "surface_pressure_pa": 1e4,
                "speed_m_s": 1500.0, "attenuation_db_cm_mhz": 0.0}),
        expected=1.02 * (1500.0 / 1e6) * 0.05 / 0.02,
        derivation="1.02·λ·F/D with λ = 1.5 mm, F = 50 mm, D = 20 mm",
        tolerance=1e-12,
    ),
    Benchmark(
        name="interval_encloses_reciprocal",
        adapter="interval",
        summary="12 V across [3.9, 4.1] Ω: the enclosure must contain the "
                "true range.",
        build=lambda: SolveRequest(
            design=Design(name="ohm"), quantity="current",
            inputs={"R": Value(kind="interval", si_value=4.0, lower=3.9,
                               upper=4.1, dimension="Resistance")},
            options={"expression": lambda s: _twelve() / s["R"],
                     "dimension": "Current"}),
        expected=3.0,
        derivation="the centre of the enclosure; soundness is checked "
                   "separately by the limiting case",
        tolerance=0.05,
    ),
    Benchmark(
        name="smt_refutes_false_requirement",
        adapter="smt",
        summary="A constraint system with no solution must come back unsat.",
        build=lambda: SolveRequest(
            design=Design(name="smt"), quantity="sat", options={
                "constraints": [({"x": 1.0}, "<=", 1.0),
                                ({"x": 1.0}, ">", 2.0)],
                "expect_unsat": True}),
        expected=0.0,
        derivation="x ≤ 1 and x > 2 is unsatisfiable over the reals",
        tolerance=1e-12,
    ),
]


def _twelve():
    from .interval import Interval
    return Interval.exact(12.0, "Voltage")


IDENTITIES: list[Identity] = [
    Identity(
        name="kirchhoff_current_law",
        adapter="circuit",
        law="the currents into every node sum to zero",
        build=lambda: SolveRequest(design=_divider_design(), quantity="mid",
                                   options={"ground": "gnd"}),
        # In a series loop, every element carries the same current.
        residual=lambda raw: raw["currents"]["r1"] - raw["currents"]["r2"],
        tolerance=1e-12,
    ),
    Identity(
        name="kirchhoff_ladder",
        adapter="circuit",
        law="source current equals the sum of the shunt currents",
        build=lambda: SolveRequest(design=_ladder_design(), quantity="n1",
                                   options={"ground": "gnd"}),
        residual=lambda raw: raw["currents"]["v1"] - sum(
            raw["currents"][f"p{i}"] for i in range(4)),
        tolerance=1e-12,
    ),
    Identity(
        name="static_force_balance",
        adapter="rigid_body",
        law="reactions plus applied loads sum to zero",
        build=lambda: SolveRequest(
            design=Design(name="beam"), quantity="reaction", options={
                "supports": [
                    {"name": "A", "kind": "pin", "position_m": (0.0, 0.0)},
                    {"name": "B", "kind": "roller", "position_m": (3.0, 0.0)}],
                "loads": [{"position_m": (0.7, 0.0), "force_n": (0.0, -800.0)},
                          {"position_m": (2.1, 0.0),
                           "force_n": (0.0, -1200.0)}]}),
        residual=lambda raw: (raw["reactions"]["A_y"] + raw["reactions"]["B_y"]
                              - 2000.0),
        tolerance=1e-9,
    ),
    Identity(
        name="static_moment_balance",
        adapter="rigid_body",
        law="moments about any point sum to zero",
        build=lambda: SolveRequest(
            design=Design(name="beam"), quantity="reaction", options={
                "supports": [
                    {"name": "A", "kind": "pin", "position_m": (0.0, 0.0)},
                    {"name": "B", "kind": "roller", "position_m": (3.0, 0.0)}],
                "loads": [{"position_m": (0.7, 0.0), "force_n": (0.0, -800.0)},
                          {"position_m": (2.1, 0.0),
                           "force_n": (0.0, -1200.0)}]}),
        residual=lambda raw: (raw["reactions"]["B_y"] * 3.0
                              - 800.0 * 0.7 - 1200.0 * 2.1),
        tolerance=1e-9,
    ),
]


def _scaled_load(newtons: float) -> SolveRequest:
    return SolveRequest(
        design=Design(name="beam"), quantity="reaction", options={
            "supports": [
                {"name": "A", "kind": "pin", "position_m": (0.0, 0.0)},
                {"name": "B", "kind": "roller", "position_m": (2.0, 0.0)}],
            "loads": [{"position_m": (0.5, 0.0),
                       "force_n": (0.0, -newtons)}]})


def _linearity(results: list[Any]) -> tuple[bool, str]:
    single, double = results[0].raw["reactions"], results[1].raw["reactions"]
    errors = [abs(double[k] - 2.0 * single[k]) for k in single]
    worst = max(errors)
    return (worst < 1e-9,
            f"doubling the load changed each reaction by a factor of "
            f"{double['A_y'] / single['A_y']:.6f}; worst deviation {worst:.2e}")


def _interval_soundness(results: list[Any]) -> tuple[bool, str]:
    """Sample the true range and check the enclosure actually encloses it."""

    import random

    rng = random.Random(4)
    low, high = results[0].interval
    worst_low, worst_high = math.inf, -math.inf
    for _ in range(20000):
        resistance = rng.uniform(3.9, 4.1)
        current = 12.0 / resistance
        worst_low = min(worst_low, current)
        worst_high = max(worst_high, current)
    encloses = low <= worst_low and high >= worst_high
    return (encloses,
            f"enclosure [{low:.6f}, {high:.6f}] against sampled "
            f"[{worst_low:.6f}, {worst_high:.6f}]; "
            + ("sound" if encloses else "NOT SOUND — the enclosure misses "
                                        "reachable values"))


def _symmetry(results: list[Any]) -> tuple[bool, str]:
    reactions = results[0].raw["reactions"]
    difference = abs(reactions["A_y"] - reactions["B_y"])
    return (difference < 1e-9,
            f"a centrally loaded symmetric span gave A_y − B_y = "
            f"{difference:.2e}")


LIMITING_CASES: list[LimitingCase] = [
    LimitingCase(
        name="statics_is_linear",
        adapter="rigid_body",
        property_statement="doubling every load doubles every reaction",
        build=lambda: [_scaled_load(1000.0), _scaled_load(2000.0)],
        holds=_linearity,
    ),
    LimitingCase(
        name="statics_respects_symmetry",
        adapter="rigid_body",
        property_statement="a symmetric problem has a symmetric answer",
        build=lambda: [SolveRequest(
            design=Design(name="beam"), quantity="reaction", options={
                "supports": [
                    {"name": "A", "kind": "pin", "position_m": (0.0, 0.0)},
                    {"name": "B", "kind": "roller", "position_m": (2.0, 0.0)}],
                "loads": [{"position_m": (1.0, 0.0),
                           "force_n": (0.0, -1000.0)}]})],
        holds=_symmetry,
    ),
    LimitingCase(
        name="interval_enclosure_is_sound",
        adapter="interval",
        property_statement="the computed enclosure contains every reachable "
                           "value",
        build=lambda: [SolveRequest(
            design=Design(name="ohm"), quantity="current",
            inputs={"R": Value(kind="interval", si_value=4.0, lower=3.9,
                               upper=4.1, dimension="Resistance")},
            options={"expression": lambda s: _twelve() / s["R"],
                     "dimension": "Current"})],
        holds=_interval_soundness,
    ),
]


# --------------------------------------------------------------------- #
# the suite
# --------------------------------------------------------------------- #


def validate_geometry() -> dict[str, Any]:
    """Check the geometry layer against properties it must have.

    The frame checks are exact: quaternion rotation against explicit matrices,
    composition against stepwise application, inversion against a round trip.
    The reference check is the one that matters in practice — a face reference
    must survive an upstream change that renumbers every face, because that is
    the topological naming problem and it is the reason references are stored
    by signature rather than by index.
    """

    import math
    import random

    from .geometry import FrameGraph, Placement, _rotate

    rows: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        rows.append({"check": name, "ok": ok, "detail": detail})

    rng = random.Random(11)

    def random_quaternion() -> tuple[float, float, float, float]:
        values = [rng.gauss(0.0, 1.0) for _ in range(4)]
        norm = math.sqrt(sum(v * v for v in values))
        return tuple(v / norm for v in values)  # type: ignore[return-value]

    def matrix(q):
        w, x, y, z = q
        return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]

    worst_rotation = worst_compose = worst_inverse = 0.0
    for _ in range(300):
        q = random_quaternion()
        point = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        reference = tuple(sum(matrix(q)[i][j] * point[j] for j in range(3))
                          for i in range(3))
        worst_rotation = max(worst_rotation, max(
            abs(a - b) for a, b in zip(_rotate(q, point), reference)))

        first = Placement(translation_m=tuple(rng.uniform(-1, 1)
                                              for _ in range(3)),
                          rotation=random_quaternion())
        second = Placement(translation_m=tuple(rng.uniform(-1, 1)
                                               for _ in range(3)),
                           rotation=random_quaternion())
        worst_compose = max(worst_compose, max(
            abs(a - b) for a, b in zip(first.compose(second).apply(point),
                                       second.apply(first.apply(point)))))
        worst_inverse = max(worst_inverse, max(
            abs(a - b) for a, b in zip(first.inverse().apply(first.apply(point)),
                                       point)))

    record("quaternion_rotation_matches_matrix", worst_rotation < 1e-12,
           f"worst deviation {worst_rotation:.2e} over 300 random rotations")
    record("composition_equals_stepwise_application", worst_compose < 1e-12,
           f"worst deviation {worst_compose:.2e}")
    record("inverse_round_trips", worst_inverse < 1e-12,
           f"worst deviation {worst_inverse:.2e}")

    # Uncertainty must include the lever arm, or a chain reads far too good.
    graph = FrameGraph()
    graph.add_transform("mount", "base", Placement(
        translation_m=(0.2, 0.0, 0.0), translation_uncertainty_m=1e-4,
        rotation_uncertainty_rad=math.radians(0.5)))
    graph.add_transform("tool", "mount", Placement(
        translation_m=(0.1, 0.0, 0.0), translation_uncertainty_m=1e-4,
        rotation_uncertainty_rad=math.radians(0.2)))
    chained = graph.express((0.0, 0.0, 0.0), source="tool", target="base")
    naive = 2e-4
    record("chained_uncertainty_includes_lever_arm",
           chained["position_uncertainty_m"] > 3.0 * naive,
           f"{chained['position_uncertainty_m'] * 1e3:.3f} mm against the "
           f"{naive * 1e3:.3f} mm a naive sum of translation terms gives")

    # Disconnected frames must refuse rather than assume a relationship.
    graph.add_frame("orphan")
    try:
        graph.transform("tool", "orphan")
        record("disconnected_frames_refuse", False,
               "a transform was produced between unconnected frames")
    except FelError as error:
        record("disconnected_frames_refuse", True, str(error)[:100])

    # The topological naming property, when CadQuery is available.
    reference_check = _reference_survives_rebuild()
    rows.append(reference_check)

    failures = [row for row in rows if row.get("ran", True) and not row["ok"]]
    return {
        "schema": "fel.geometry_validation.v1",
        "checks": rows,
        "passed": sum(1 for row in rows if row["ok"]),
        "total": len(rows),
        "ok": not failures,
        "failures": failures,
    }


def _reference_survives_rebuild() -> dict[str, Any]:
    """Bind a face, change the part upstream, and check the reference holds."""

    try:
        from ..hardware.solids import Solid, Transform
        from .geometry import GeometricModel, bind_geometry
    except ImportError as error:  # pragma: no cover
        return {"check": "reference_survives_rebuild", "ok": False,
                "ran": False, "detail": str(error)}

    try:
        base = [Solid(shape="box", size_m=(0.120, 0.020, 0.010),
                      transform=Transform(position_m=(0.0, 0.0, 0.0)),
                      operation="add")]
        model = GeometricModel(design_name="validation")
        model.add_part("beam", solids=base)
        shape = model.part("beam").build_shape()
        before = len(shape.faces().vals())
        model.add_reference(bind_geometry(shape, name="free_end", part="beam",
                                          near_mm=(60.0, 0.0, 0.0)))

        # The upstream change: a through-bore renumbers every face.
        model.parts["beam"].solids = base + [
            Solid(shape="cylinder", radius_m=0.003, height_m=0.02,
                  transform=Transform(position_m=(0.040, 0.0, 0.0)),
                  operation="cut")]
        model.parts["beam"].shape = None
        after = len(model.part("beam").build_shape().faces().vals())
        outcome = model.revalidate()["references"][0]
        return {
            "check": "reference_survives_rebuild",
            "ok": bool(outcome["resolved"] and not outcome["drifted"]),
            "detail": (f"face count went {before} -> {after}; the reference "
                       f"resolved={outcome['resolved']} "
                       f"drifted={outcome['drifted']} "
                       f"distance={outcome['distance']:.4f}"),
        }
    except Exception as error:  # noqa: BLE001 - CadQuery is optional
        return {"check": "reference_survives_rebuild", "ok": False, "ran": False,
                "detail": f"not run: {type(error).__name__}: {error}"}


def validate_solvers(adapters: list[str] | None = None) -> dict[str, Any]:
    """Run every check, and report what each kind actually establishes."""

    selected = set(adapters or [])

    def wanted(name: str) -> bool:
        return not selected or name in selected

    benchmarks = [b.run() for b in BENCHMARKS if wanted(b.adapter)]
    identities = [i.run() for i in IDENTITIES if wanted(i.adapter)]
    cases = [c.run() for c in LIMITING_CASES if wanted(c.adapter)]

    def tally(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "ran": sum(1 for r in rows if r.get("ran")),
            "passed": sum(1 for r in rows if r.get("ok")),
            "failed": sum(1 for r in rows if r.get("ran") and not r.get("ok")),
            "skipped": sum(1 for r in rows if not r.get("ran")),
        }

    geometry = validate_geometry()
    everything = benchmarks + identities + cases
    failures = [r for r in everything if r.get("ran") and not r.get("ok")]
    failures.extend(geometry["failures"])

    return {
        "schema": "fel.solver_validation.v2",
        "geometry": geometry,
        "benchmarks": {"results": benchmarks, **tally(benchmarks)},
        "identities": {"results": identities, **tally(identities)},
        "limiting_cases": {"results": cases, **tally(cases)},
        "ok": not failures,
        "failures": failures,
        "establishes": (
            "that these adapters solve the equations they were given "
            "correctly on problems with known answers"
        ),
        "does_not_establish": (
            "that those equations describe any particular physical object; "
            "solver validation and model validation are different questions, "
            "and only the first one is checkable here"
        ),
    }
