"""The FEL operations on Franklin's MCP surface.

Registered as ``fel_*`` tools against the existing server rather than as a
second server, because the point of FEL inside Franklin is that it is the
authoritative representation of a design — not a parallel one. An agent builds a
design here and the same object is what Lean reads, what the solvers consume and
what the release bundle records.

The design registry is deliberately in-process and keyed by an opaque id. FEL
designs are cheap to rebuild from their JSON and expensive to reason about
stale, so nothing here persists silently: :func:`fel_release_design` is the only
operation that writes, and it writes the whole bundle at once.
"""

from __future__ import annotations

import json
import uuid
from functools import wraps
from pathlib import Path
from typing import Any

from . import lean, stdlib
from .catalog import CATALOG, entry as catalog_entry
from .evidence import EvidenceGraph
from .model import (
    Assumption, Component, Connection, Design, EvidenceRef, FelError, Instance,
    Parameter, Port, Requirement, Value, assess, elaborate,
    invalidate_assumption,
)
from .parser import FelSyntaxError, parse_fel
from .solvers import SolveRequest, get_adapter, list_adapters
from .units import Quantity, UnitError
from .validation import validate_solvers


class DesignStore:
    """In-process FEL designs, keyed by id."""

    def __init__(self) -> None:
        self._designs: dict[str, Design] = {}

    def create(self, name: str) -> str:
        identifier = f"fel-{uuid.uuid4().hex[:12]}"
        self._designs[identifier] = Design(name=name)
        return identifier

    def put(self, design: Design) -> str:
        identifier = f"fel-{uuid.uuid4().hex[:12]}"
        self._designs[identifier] = design
        return identifier

    def get(self, identifier: str) -> Design:
        design = self._designs.get(identifier)
        if design is None:
            raise FelError(
                f"no FEL design {identifier!r}; open one with "
                f"fel_open_design. Known: {sorted(self._designs)}"
            )
        return design

    def list(self) -> list[dict[str, Any]]:
        return [
            {"design_id": key, "name": design.name,
             "sha256": design.content_sha256()[:16],
             "components": len(design.components),
             "requirements": len(design.requirements)}
            for key, design in self._designs.items()
        ]


STORE = DesignStore()

#: Geometric models, keyed by the same design id. Held separately from the Core
#: IR because CAD handles are live objects that cannot be serialised and the
#: Core IR has to stay hashable — the durable part, the face signature, lives in
#: the reference and does serialise.
GEOMETRY: dict[str, Any] = {}

#: Evidence graphs, keyed by design id. Kept alive between calls so evidence
#: ingested from Franklin accumulates across a session rather than being
#: rebuilt — and thrown away — on every query.
GRAPHS: dict[str, Any] = {}


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **payload}, indent=2, default=str)


def _fail(message: str, **extra: Any) -> str:
    return json.dumps({"ok": False, "error": message, **extra}, indent=2,
                      default=str)


def _guard(handler):
    """Turn a modelling refusal into a typed result, not a traceback.

    Every refusal in FEL carries its reason in the exception text — that is the
    whole design of the error messages — so the wrapper's job is to deliver it
    intact rather than to summarise it.
    """

    @wraps(handler)
    def wrapped(*args: Any, **kwargs: Any) -> str:
        try:
            return handler(*args, **kwargs)
        except (FelError, UnitError) as error:
            return _fail(str(error), kind="refused")
        except FelSyntaxError as error:
            return _fail(str(error), kind="syntax")
        except Exception as error:  # noqa: BLE001
            return _fail(f"{type(error).__name__}: {error}", kind="internal")

    return wrapped


def register(server: Any, *, workspace: Path | None = None,
             design_registry: Any = None) -> Any:
    """Attach every ``fel_*`` tool to a FastMCP server.

    ``design_registry`` is Franklin's live session registry. Passing it is what
    lets the bridge reach a real design; without it the bridge tools refuse
    with an explanation rather than failing obscurely.
    """

    root = workspace or Path.cwd()

    def _franklin_session(session_id: str) -> Any:
        if design_registry is None:
            raise FelError(
                "the FEL bridge has no Franklin session registry, so it cannot "
                "reach a design session. This build registered the FEL tools "
                "without one."
            )
        session = design_registry.get(session_id)
        if session is None:
            raise FelError(
                f"no Franklin design session {session_id!r}; open one with "
                "open_design_session first"
            )
        return session

    # -- authoring -------------------------------------------------------- #

    @server.tool()
    @_guard
    def fel_open_design(name: str = "design", source: str = "") -> str:
        """Open a FEL design, empty or parsed from `.fel` source text.

        Returns a design_id every other fel_* tool takes.
        """

        if source.strip():
            design = parse_fel(source, filename=f"<{name}>")
            design.name = design.name or name
            identifier = STORE.put(design)
        else:
            identifier = STORE.create(name)
            design = STORE.get(identifier)
        return _ok({"design_id": identifier, "name": design.name,
                    "sha256": design.content_sha256(),
                    "components": [c.name for c in design.components]})

    @server.tool()
    @_guard
    def fel_list_designs() -> str:
        """Every FEL design open in this process."""

        return _ok({"designs": STORE.list()})

    @server.tool()
    @_guard
    def fel_create_component(design_id: str, name: str,
                             ports: str = "", parameters: str = "") -> str:
        """Declare a component.

        `ports` is JSON like [{"name":"drive","domain":"electrical"}].
        `parameters` is JSON like [{"name":"gain","quantity":"Dimensionless",
        "value":"20"}] — values are written with units and checked against the
        declared quantity.
        """

        design = STORE.get(design_id)
        if design.component(name) is not None:
            raise FelError(f"{name!r} is already declared in this design")

        port_list = [Port(**item) for item in json.loads(ports or "[]")]
        parameter_list = []
        for item in json.loads(parameters or "[]"):
            text = item.get("value")
            value = None
            if text not in (None, ""):
                quantity = Quantity.parse(str(text))
                value = Value(si_value=quantity.si_value,
                              unit=str(text).partition(" ")[2],
                              dimension=quantity.dimension.symbol())
            parameter_list.append(Parameter(
                name=item["name"],
                quantity=item.get("quantity", "Dimensionless"), value=value))

        design.components.append(Component(
            name=name, ports=port_list, parameters=parameter_list))
        return _ok({"design_id": design_id, "component": name,
                    "ports": [p.name for p in port_list],
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_instantiate(design_id: str, instance: str, component: str) -> str:
        """Place an instance of a declared component."""

        design = STORE.get(design_id)
        if design.component(component) is None:
            raise FelError(
                f"no component {component!r}; declared: "
                f"{[c.name for c in design.components]}"
            )
        if design.instance(instance) is not None:
            raise FelError(f"{instance!r} already exists")
        design.instances.append(Instance(name=instance, component=component))
        return _ok({"design_id": design_id, "instance": instance,
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_connect(design_id: str, endpoints: str) -> str:
        """Join ports into a node.

        `endpoints` is a JSON list of "instance.port". The connection is checked
        for domain compatibility at elaboration: joining an electrical port to a
        thermal one is refused, because the equations a connection stands for
        are different in each domain.
        """

        design = STORE.get(design_id)
        items = json.loads(endpoints)
        if len(items) < 2:
            raise FelError("a connection needs at least two endpoints")
        connection = Connection(name="_".join(items).replace(".", "_"),
                                endpoints=items)
        design.connections.append(connection)
        result = elaborate(design)
        errors = [d for d in result["diagnostics"] if d["severity"] == "error"]
        if errors:
            design.connections.remove(connection)
            return _fail(
                "the connection was rejected and has not been added: "
                + "; ".join(d["message"] for d in errors),
                diagnostics=errors)
        return _ok({"design_id": design_id, "connection": connection.name,
                    "derived_equations": result["equations"],
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_add_requirement(design_id: str, name: str, statement: str,
                            category: str = "functional",
                            demands: str = "simulated") -> str:
        """State a requirement and the weakest assurance that may satisfy it.

        A safety requirement demanding anything short of proved, certified or
        bounded is refused at construction: a statement about a population is
        not a statement about the worst case.
        """

        design = STORE.get(design_id)
        requirement = Requirement(name=name, statement=statement,
                                  category=category,  # type: ignore[arg-type]
                                  demands=demands)  # type: ignore[arg-type]
        design.requirements.append(requirement)
        return _ok({"design_id": design_id, "requirement": name,
                    "category": category, "demands": demands,
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_add_assumption(design_id: str, name: str, statement: str,
                           rationale: str = "") -> str:
        """Declare an assumption as an object, so evidence can cite it.

        An assumption that nothing can cite cannot go stale, and one that cannot
        go stale is a comment.
        """

        design = STORE.get(design_id)
        if design.assumption(name) is not None:
            raise FelError(f"assumption {name!r} is already declared; revise it "
                           "with fel_invalidate_assumption instead")
        design.assumptions.append(Assumption(name=name, statement=statement,
                                             rationale=rationale))
        return _ok({"design_id": design_id, "assumption": name, "revision": 1,
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_invalidate_assumption(design_id: str, name: str) -> str:
        """Bump an assumption's revision and report what it invalidates."""

        design = STORE.get(design_id)
        result = invalidate_assumption(design, name)
        graph = EvidenceGraph(design).ingest_design()
        return _ok({"design_id": design_id, **result,
                    "now_stale": graph.stale(),
                    "sha256": design.content_sha256()})

    # -- checking --------------------------------------------------------- #

    @server.tool()
    @_guard
    def fel_check(design_id: str) -> str:
        """Elaborate: dimensions, ports, domains, frames, derived equations."""

        design = STORE.get(design_id)
        result = elaborate(design)
        errors = [d for d in result["diagnostics"] if d["severity"] == "error"]
        payload = {"design_id": design_id, "design": design.name,
                   "sha256": design.content_sha256(), **result,
                   "assessment": assess(design)}
        return _ok(payload) if not errors else _fail(
            f"{len(errors)} elaboration error(s)", **payload)

    @server.tool()
    @_guard
    def fel_generate_proof_obligations(design_id: str,
                                       write_to: str = "") -> str:
        """Emit Lean, and say which requirements it can and cannot discharge.

        Conditional theorems are emitted rather than omitted: a gap that is
        visible in the file is one somebody can act on.
        """

        design = STORE.get(design_id)
        path = (root / write_to) if write_to else None
        return _ok({"design_id": design_id, **lean.build(design, path=path)})

    @server.tool()
    @_guard
    def fel_run_analysis(design_id: str, adapter: str, quantity: str,
                         options: str = "{}") -> str:
        """Run a solver adapter through prepare/execute/parse/validate.

        The adapter's validity conditions are enforced, and its assurance is
        capped at what the method can establish — a Monte Carlo run cannot
        report `bounded` however many samples it takes.
        """

        design = STORE.get(design_id)
        result = get_adapter(adapter).solve(SolveRequest(
            design=design, quantity=quantity, options=json.loads(options)))
        return _ok({"design_id": design_id, **result.as_dict()}) if result.ok \
            else _fail(result.reason, **result.as_dict())

    @server.tool()
    @_guard
    def fel_attach_evidence(design_id: str, requirement: str, assurance: str,
                            source: str, detail: str = "",
                            under: str = "[]") -> str:
        """Attach evidence to a requirement, citing the assumptions in force."""

        design = STORE.get(design_id)
        target = next((r for r in design.requirements
                       if r.name == requirement), None)
        if target is None:
            raise FelError(f"no requirement {requirement!r}")
        citations: dict[str, int] = {}
        for name in json.loads(under):
            assumption = design.assumption(name)
            if assumption is None:
                raise FelError(f"undeclared assumption {name!r}")
            citations[name] = assumption.revision
        target.evidence = EvidenceRef(
            assurance=assurance,  # type: ignore[arg-type]
            source=source, detail=detail, under=citations)
        coverage = EvidenceGraph(design).ingest_design().coverage()
        row = next(r for r in coverage["rows"] if r["requirement"] == requirement)
        return _ok({"design_id": design_id, "requirement": requirement,
                    "status": row["status"], "reason": row["reason"],
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_verify(design_id: str = "", adapters: str = "[]") -> str:
        """Run the solver validation suite: benchmarks, identities, limits.

        This validates the solvers, not the design. Passing means they solve
        known problems correctly; it says nothing about whether the equations
        describe the object in front of you.
        """

        return _ok(validate_solvers(json.loads(adapters) or None))

    @server.tool()
    @_guard
    def fel_report(design_id: str) -> str:
        """Requirement coverage, including what has no evidence at all."""

        design = STORE.get(design_id)
        graph = GRAPHS.get(design_id) or EvidenceGraph(design)
        return _ok({"design_id": design_id, **graph.ingest_design().coverage()})

    @server.tool()
    @_guard
    def fel_explain_failure(design_id: str, requirement: str) -> str:
        """Why a requirement is not satisfied, and what would fix it."""

        from .cli import _next_step

        design = STORE.get(design_id)
        graph = (GRAPHS.get(design_id) or EvidenceGraph(design)).ingest_design()
        coverage = graph.coverage()
        row = next((r for r in coverage["rows"]
                    if r["requirement"] == requirement), None)
        if row is None:
            raise FelError(
                f"no requirement {requirement!r}; this design states "
                f"{[r['requirement'] for r in coverage['rows']]}")
        return _ok({
            "design_id": design_id, "requirement": row,
            "evidence": [n.as_dict() for n in graph.supporting(requirement)],
            "assumption_impact": [
                graph.dependents_of_assumption(name)
                for node in graph.supporting(requirement) for name in node.under
            ],
            "next_step": _next_step(row),
        })

    @server.tool()
    @_guard
    def fel_generate_test_plan(design_id: str) -> str:
        """What must be measured, because nothing else can establish it.

        Derived from the coverage report: every requirement whose evidence is
        missing, too weak or stale becomes a test, and the plan says what the
        test has to demonstrate rather than merely naming it.
        """

        design = STORE.get(design_id)
        coverage = EvidenceGraph(design).ingest_design().coverage()
        tests = []
        for row in coverage["rows"]:
            if row["status"] == "satisfied":
                continue
            tests.append({
                "requirement": row["requirement"],
                "statement": row["statement"],
                "must_demonstrate": row["statement"],
                "to_assurance": row["demands"],
                "why": row["reason"],
                "acceptable_methods": _methods_for(row["demands"]),
                "replicates": 3 if row["demands"] in {"tested", "bounded"} else 1,
                "note": ("a single passing run is an anecdote; three is the "
                         "minimum that distinguishes a result from a fluke"
                         if row["demands"] in {"tested", "bounded"} else ""),
            })
        return _ok({
            "design_id": design_id, "design": design.name,
            "tests": tests, "count": len(tests),
            "verdict": (
                "no testing is outstanding" if not tests else
                f"{len(tests)} requirement(s) cannot be established without "
                "measurement"
            ),
        })

    @server.tool()
    @_guard
    def fel_optimize(design_id: str, variables: str, objective: str,
                     constraints: str = "[]", iterations: int = 2000) -> str:
        """Search a parameter space, and name the constraint that is active.

        `variables` is JSON [{"name":..,"lower":..,"upper":..,"step":..}].
        `objective` and `constraints` are arithmetic expressions over those
        names; a constraint is satisfied when its value is <= 0.
        """

        from .optimize import Constraint, Objective, Problem, Variable, optimize

        design = STORE.get(design_id)
        variable_list = [Variable(**item) for item in json.loads(variables)]
        names = [v.name for v in variable_list]

        def compile_expression(text: str):
            code = compile(text, "<fel-expression>", "eval")
            for symbol in code.co_names:
                if symbol not in names and symbol not in _SAFE_NAMES:
                    raise FelError(
                        f"expression uses {symbol!r}, which is neither a "
                        f"declared variable {names} nor an allowed function "
                        f"{sorted(_SAFE_NAMES)}"
                    )
            return lambda point: eval(  # noqa: S307 - names are checked above
                code, {"__builtins__": {}}, {**_SAFE_ENVIRONMENT, **point})

        problem = Problem(
            variables=variable_list,
            objectives=[Objective(name="objective",
                                  evaluate=compile_expression(objective))],
            constraints=[
                Constraint(name=item.get("name", f"c{index}"),
                           residual=compile_expression(item["expression"]),
                           description=item.get("description", ""))
                for index, item in enumerate(json.loads(constraints))
            ],
        )
        return _ok({"design_id": design_id,
                    **optimize(problem, iterations=iterations)})

    # -- library and catalogue ------------------------------------------- #

    @server.tool()
    @_guard
    def fel_library(search: str = "", library: str = "") -> str:
        """What the engineering standard library provides.

        Relations carry their validity conditions, so this is also how to find
        out when a formula stops applying.
        """

        stdlib._load_all()
        if search:
            return _ok({"results": stdlib.search(search)})
        if library:
            return _ok(stdlib.get_library(library).as_dict())
        return _ok({
            "libraries": [item.as_dict() for item in
                          sorted(stdlib.LIBRARIES.values(),
                                 key=lambda x: x.name)],
            "adapters": list_adapters(),
            "catalog": sorted(CATALOG),
        })

    @server.tool()
    @_guard
    def fel_evaluate_relation(relation: str, inputs: str) -> str:
        """Apply one standard-library relation, with its conditions enforced.

        Outside its region of validity the relation refuses and names the
        violated condition, rather than returning a number that looks fine.
        """

        result = stdlib.resolve(relation).evaluate(json.loads(inputs))
        return _ok(result) if result["ok"] else _fail(result["reason"], **result)

    @server.tool()
    @_guard
    def fel_part(part_number: str, for_assurance: str = "bounded") -> str:
        """A catalogue entry across every domain, plus its provenance audit.

        The audit answers the question that actually matters before committing
        to a part: which of its numbers will fail you when the safety case is
        written.
        """

        item = catalog_entry(part_number)
        return _ok({"part": item.as_dict(),
                    "audit": item.audit(for_assurance),  # type: ignore[arg-type]
                    "contract": item.contract().as_dict()})

    @server.tool()
    @_guard
    def fel_compose_contracts(contracts: str, environment: str = "{}",
                              name: str = "assembly") -> str:
        """Discharge assumptions against guarantees across an assembly.

        `contracts` is a JSON map of instance name to catalogue part number.
        Reports which obligations are discharged, which are open, and the
        composed assurance — the weakest link, never the average.
        """

        from .contracts import Assembly, Bound

        assembly = Assembly(
            name=name,
            environment={
                key: Bound(quantity=key, **payload)
                for key, payload in json.loads(environment).items()
            },
        )
        for instance, part_number in json.loads(contracts).items():
            assembly.add(instance, catalog_entry(part_number).contract())
        result = assembly.compose()
        return _ok(result) if result["ok"] else _fail(
            result.get("reason") or result["verdict"], **result)

    # -- the system solve, requirements and search ------------------------ #

    @server.tool()
    @_guard
    def fel_add_equation(design_id: str, component: str, equation: str) -> str:
        """Give a component its constitutive law.

        Connections supply topology; equations supply physics. A component with
        ports and no equations contributes unknowns and no behaviour, which is
        why a design made only of such components has no system to solve.
        Written over the component's own names, e.g.
        `a.voltage - b.voltage == resistance * a.current`.
        """

        from .expr import Expression

        design = STORE.get(design_id)
        target = design.component(component)
        if target is None:
            raise FelError(f"no component {component!r}")
        parsed = Expression.parse(equation)
        if parsed.comparison() is None or parsed.comparison()[1] != "==":
            raise FelError(
                f"{equation!r} is not an equation; a constitutive law must "
                "state equality with `==` so there is a residual to drive to "
                "zero"
            )
        target.equations.append(equation)
        return _ok({"design_id": design_id, "component": component,
                    "equations": target.equations,
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_solve_design(design_id: str, pinned: str = "{}") -> str:
        """Solve the whole design at once from its elaborated equations.

        Junction laws and constitutive relations are assembled together, so a
        thermal network and a resistor ladder go through the same solve. An
        underdetermined system is refused with the deficit named rather than
        least-squares-fitted into a plausible answer.
        """

        from .system import solve_system

        design = STORE.get(design_id)
        result = solve_system(design, pinned=json.loads(pinned))
        return _ok({"design_id": design_id, **result}) if result["ok"] \
            else _fail(result["reason"], **result)

    @server.tool()
    @_guard
    def fel_check_requirements(design_id: str, pinned: str = "{}",
                               kind: str = "nominal") -> str:
        """Evaluate every requirement against the design and the solved system.

        `kind="interval"` lifts parameters to worst-case enclosures, so the same
        requirement text yields a bounded answer instead of a nominal one. A
        requirement that holds nominally and fails on the interval is the most
        useful thing this reports.
        """

        from .checking import check_all
        from .system import solve_system

        design = STORE.get(design_id)
        solution = None
        try:
            solved = solve_system(design, pinned=json.loads(pinned))
            solution = solved.get("solution")
        except FelError:
            solution = None
        return _ok({"design_id": design_id,
                    **check_all(design, solution=solution, kind=kind)})

    @server.tool()
    @_guard
    def fel_impact_of_change(design_id: str, changed: str) -> str:
        """Which requirements a parameter change invalidates — and which it does not.

        Dependencies come from the requirement expressions, so the affected set
        is exact. It includes coupling through the system solve: a requirement
        on a node voltage depends on every resistance feeding that node even
        though its text never mentions them.
        """

        from .checking import impact_of_change

        design = STORE.get(design_id)
        return _ok({"design_id": design_id,
                    **impact_of_change(design, json.loads(changed))})

    @server.tool()
    @_guard
    def fel_optimize_design(design_id: str, pinned: str = "{}",
                            iterations: int = 2000) -> str:
        """Search the design's declared freedom against its own requirements.

        Variables are the parameters written as intervals — an interval says any
        value in the range is acceptable, which is what a search variable is.
        Objectives come from the `optimize` block; constraints are the
        requirements. Nothing extra is asked for because the design already
        says all three.
        """

        from .optimize import optimize_design

        design = STORE.get(design_id)
        result = optimize_design(design, pinned=json.loads(pinned),
                                 iterations=iterations)
        return _ok({"design_id": design_id, **result}) if result["ok"] \
            else _fail(result["reason"], **result)

    # -- surface syntax and persistence ----------------------------------- #

    @server.tool()
    @_guard
    def fel_emit_source(design_id: str) -> str:
        """Render the design as `.fel` source, verified to round-trip.

        The check is on content hash, not appearance: a writer that produces
        plausible-looking source with a value quietly changed is worse than no
        writer at all.
        """

        from .emit import round_trip

        design = STORE.get(design_id)
        result = round_trip(design)
        return _ok({"design_id": design_id, **result}) if result["ok"] \
            else _fail("the emitted source does not parse back to the same "
                       "design", **result)

    @server.tool()
    @_guard
    def fel_save_design(design_id: str, note: str = "",
                        store_root: str = "designs/fel/store") -> str:
        """Persist a design, addressed by its content hash.

        Written as both JSON and `.fel`. Saving the same design twice is
        idempotent — the hash names the revision — so a history is a list of
        hashes rather than a mutable file.
        """

        from .store import DesignStore

        design = STORE.get(design_id)
        return _ok({"design_id": design_id,
                    **DesignStore(root=root / store_root).save(
                        design, note=note)})

    @server.tool()
    @_guard
    def fel_load_design(name: str, revision: str = "latest",
                        store_root: str = "designs/fel/store") -> str:
        """Load a persisted design into this session, verifying its hash."""

        from .store import DesignStore

        design = DesignStore(root=root / store_root).load(name, revision)
        identifier = STORE.put(design)
        return _ok({"design_id": identifier, "name": design.name,
                    "sha256": design.content_sha256(),
                    "components": [c.name for c in design.components],
                    "requirements": [r.name for r in design.requirements]})

    @server.tool()
    @_guard
    def fel_list_saved(store_root: str = "designs/fel/store") -> str:
        """Every persisted design, with its revision count."""

        from .store import DesignStore

        return _ok({"designs": DesignStore(root=root / store_root).catalogue()})

    @server.tool()
    @_guard
    def fel_design_history(name: str,
                           store_root: str = "designs/fel/store") -> str:
        """Every revision of a design and what changed between them.

        Assumption revision bumps appear here explicitly, because that is what
        makes previously-collected evidence stale.
        """

        from .store import DesignStore

        return _ok(DesignStore(root=root / store_root).history(name))

    @server.tool()
    @_guard
    def fel_compose_into_evidence(design_id: str, contracts: str,
                                  environment: str = "{}",
                                  under: str = "[]",
                                  name: str = "assembly") -> str:
        """Compose contracts and record the result as evidence for requirements.

        This is the join between contracts and requirements: a guarantee counts
        for a requirement when the requirement's expression actually reads the
        guaranteed quantity. Composing no longer produces a satisfying report
        that changes nothing.
        """

        from .contracts import Assembly, Bound

        design = STORE.get(design_id)
        assembly = Assembly(
            name=name,
            environment={key: Bound(quantity=key, **payload)
                         for key, payload in json.loads(environment).items()})
        for instance, part_number in json.loads(contracts).items():
            assembly.add(instance, catalog_entry(part_number).contract())

        graph = EvidenceGraph(design).ingest_design()
        result = graph.add_composition(assembly, under=json.loads(under))
        if not result["ok"]:
            return _fail(result["reason"], **result)
        return _ok({"design_id": design_id, **result,
                    "coverage": graph.coverage()})

    # -- geometry, frames and meshing ------------------------------------- #

    @server.tool()
    @_guard
    def fel_add_frame(design_id: str, name: str) -> str:
        """Declare a coordinate frame. A length with no frame is not a length."""

        from .model import Frame

        design = STORE.get(design_id)
        if any(f.name == name for f in design.frames):
            raise FelError(f"frame {name!r} is already declared")
        design.frames.append(Frame(name=name))
        return _ok({"design_id": design_id, "frame": name,
                    "frames": [f.name for f in design.frames]})

    @server.tool()
    @_guard
    def fel_add_transform(design_id: str, source: str, target: str,
                          translation_m: str = "[0,0,0]",
                          rotation_quaternion: str = "[1,0,0,0]",
                          translation_uncertainty_m: float = 0.0,
                          rotation_uncertainty_rad: float = 0.0) -> str:
        """Relate two frames, with the uncertainty in the placement itself.

        The convention is that the transform maps `source` coordinates into
        `target`: source's origin lands at `translation_m` in target.
        """

        from .model import Transform

        design = STORE.get(design_id)
        declared = {f.name for f in design.frames}
        missing = [n for n in (source, target) if n not in declared]
        if missing:
            raise FelError(
                f"frame(s) {missing} are not declared; declare them with "
                "fel_add_frame first"
            )
        design.transforms.append(Transform(
            source=source, target=target,
            translation_m=tuple(json.loads(translation_m)),
            rotation_quaternion=tuple(json.loads(rotation_quaternion)),
            translation_uncertainty_m=translation_uncertainty_m,
            rotation_uncertainty_rad=rotation_uncertainty_rad))
        return _ok({"design_id": design_id, "source": source, "target": target,
                    "sha256": design.content_sha256()})

    @server.tool()
    @_guard
    def fel_express_point(design_id: str, point_m: str, source: str,
                          target: str) -> str:
        """Move a point between frames and report the accumulated uncertainty.

        The uncertainty includes the lever-arm term: an angular error early in
        a chain becomes a position error at the end, in proportion to the
        distance. That term is why stacked mounts are so much worse than the
        sum of their tolerances suggests.
        """

        from .geometry import FrameGraph

        design = STORE.get(design_id)
        graph = FrameGraph.from_design(design)
        return _ok({"design_id": design_id, **graph.express(
            tuple(json.loads(point_m)), source=source, target=target)})

    @server.tool()
    @_guard
    def fel_frames(design_id: str) -> str:
        """Every declared frame and transform, as a graph."""

        from .geometry import FrameGraph

        design = STORE.get(design_id)
        return _ok({"design_id": design_id,
                    **FrameGraph.from_design(design).as_dict()})

    @server.tool()
    @_guard
    def fel_geometry_status(design_id: str) -> str:
        """Which geometry references still resolve after the latest rebuild.

        A reference that drifted makes every piece of evidence citing it stale,
        in exactly the way a revised assumption does.
        """

        model = GEOMETRY.get(design_id)
        if model is None:
            raise FelError(
                f"no geometric model for {design_id!r}; attach geometry with "
                "fel_attach_geometry first"
            )
        return _ok({"design_id": design_id, "model": model.as_dict(),
                    **model.revalidate()})

    @server.tool()
    @_guard
    def fel_attach_geometry(design_id: str, part: str, solids: str,
                            mesh_sizes_m: str = "[0.006, 0.003]",
                            convergence_tolerance: float = 0.05) -> str:
        """Attach constructive geometry to a design, ready to mesh and solve.

        `solids` is a JSON list like
        [{"shape":"box","size_m":[0.12,0.02,0.01],"position_m":[0,0,0],
          "operation":"add"},
         {"shape":"cylinder","radius_m":0.003,"height_m":0.02,
          "position_m":[0.04,0,0],"operation":"cut"}].
        Holes are real booleans, so a stress read near a bore is a stress near
        a bore rather than near a staircase.
        """

        from ..hardware.solids import Solid, Transform as SolidTransform
        from .geometry import GeometricModel, MeshSpec

        design = STORE.get(design_id)
        model = GEOMETRY.setdefault(design_id,
                                    GeometricModel(design_name=design.name))
        built = []
        for item in json.loads(solids):
            payload = dict(item)
            position = payload.pop("position_m", [0.0, 0.0, 0.0])
            built.append(Solid(
                transform=SolidTransform(position_m=tuple(position)),
                **payload))
        model.add_part(part, solids=built)
        model.meshes.setdefault("default", MeshSpec(
            sizes_m=json.loads(mesh_sizes_m),
            convergence_tolerance=convergence_tolerance))
        return _ok({"design_id": design_id, "part": part,
                    "solids": len(built), "model": model.as_dict()})

    @server.tool()
    @_guard
    def fel_bind_face(design_id: str, part: str, name: str,
                      near_mm: str = "", direction: str = "",
                      frame: str = "world") -> str:
        """Bind a durable reference to one face, by signature not by index.

        `near_mm` and `direction` select the face the way a person does — by
        pointing. What is stored is the topological signature, so the reference
        survives a rebuild that the click would not.
        """

        from .geometry import bind_geometry

        model = GEOMETRY.get(design_id)
        if model is None:
            raise FelError("attach geometry with fel_attach_geometry first")
        shape = model.part(part).build_shape()
        reference = bind_geometry(
            shape, name=name, part=part,
            near_mm=tuple(json.loads(near_mm)) if near_mm else None,
            direction=tuple(json.loads(direction)) if direction else None,
            frame=frame)
        model.add_reference(reference)
        return _ok({"design_id": design_id, "reference": reference.as_dict(),
                    "faces": len(shape.faces().vals())})

    @server.tool()
    @_guard
    def fel_mesh_report(design_id: str, part: str, mesh: str = "default") -> str:
        """Mesh at every declared size and check the refinement is genuine.

        A "finer" mesh that gmsh clamped to the same density makes a
        convergence check compare a mesh with itself while looking exactly like
        one that passed.
        """

        from .geometry import mesh_report

        model = GEOMETRY.get(design_id)
        if model is None:
            raise FelError("attach geometry with fel_attach_geometry first")
        spec = model.meshes.get(mesh)
        if spec is None:
            raise FelError(f"no mesh specification {mesh!r}")
        result = mesh_report(model.part(part).solids, spec)
        return _ok({"design_id": design_id, "part": part, **result}) \
            if result["ok"] else _fail("; ".join(result.get("problems")
                                                 or [result.get("reason", "")]),
                                       **result)

    @server.tool()
    @_guard
    def fel_solve_geometry(design_id: str, part: str,
                           youngs_modulus_pa: float,
                           poisson_ratio: float = 0.30,
                           density_kg_m3: float = 0.0,
                           load_n: str = "[0,0,-100]",
                           mesh: str = "default") -> str:
        """Run FEA on the real geometry, across the declared mesh sequence.

        Convergence is demonstrated by refinement rather than asserted: the
        result is downgraded to `assumed` when refining the mesh still moves
        the answer.
        """

        from .geometry import mesh_available

        model = GEOMETRY.get(design_id)
        if model is None:
            raise FelError("attach geometry with fel_attach_geometry first")
        ready, why = mesh_available()
        if not ready:
            return _fail(why, kind="unavailable")
        material = {"youngs_modulus_pa": youngs_modulus_pa,
                    "poisson_ratio": poisson_ratio}
        if density_kg_m3:
            material["density_kg_m3"] = density_kg_m3
        return _ok({"design_id": design_id, **model.solve_structural(
            part, material=material, load_n=tuple(json.loads(load_n)),
            mesh=mesh)})

    # -- the Franklin bridge ---------------------------------------------- #

    @server.tool()
    @_guard
    def fel_assurance_mapping() -> str:
        """How Franklin's evidence statuses and FEL's assurance ladder correspond.

        Read the notes, not the table. Three of the six mappings are lossy, and
        the mapping always takes the weaker reading — a claim cannot become
        better supported by being translated.
        """

        from .bridge import mapping_report

        return _ok(mapping_report())

    @server.tool()
    @_guard
    def fel_from_franklin(session_id: str, name: str = "",
                          ingest_requirements: bool = True) -> str:
        """Express a live Franklin design session as a FEL design.

        Catalogue parts become components with typed ports, mates between
        energy-carrying parts become connections, and Franklin's own requirement
        records become FEL requirements bound to expressions. With
        `ingest_requirements`, Franklin's checkers are run and their results
        land in the evidence graph at the mapped assurance.

        Returns a design_id every other fel_* tool accepts.
        """

        from .bridge import bridge_session, design_from_session, \
            ingest_requirement_report

        session = _franklin_session(session_id)
        design = design_from_session(session, name=name)
        identifier = STORE.put(design)

        payload: dict[str, Any] = {
            "design_id": identifier,
            **{k: v for k, v in bridge_session(session, name=name).items()
               if k != "design"},
        }
        if ingest_requirements:
            graph = EvidenceGraph(design)
            report = session.check_requirements(fast=True)
            ingested = ingest_requirement_report(design, report, graph=graph)
            payload["ingested"] = {k: v for k, v in ingested.items()
                                   if k != "graph"}
            GRAPHS[identifier] = graph
        return _ok(payload)

    @server.tool()
    @_guard
    def fel_ingest_franklin_results(design_id: str, session_id: str,
                                    status: str = "external_fea") -> str:
        """Run Franklin's requirement checks and record them as FEL evidence.

        `status` says what kind of evidence the run produced. The default,
        `external_fea`, maps to `simulated` — which is what a Franklin checker
        is: a computation against the model, not a measurement of an article.
        Pass `measured` only for results that came off real hardware.
        """

        from .bridge import ingest_requirement_report

        design = STORE.get(design_id)
        session = _franklin_session(session_id)
        graph = GRAPHS.setdefault(design_id, EvidenceGraph(design))
        result = ingest_requirement_report(
            design, session.check_requirements(fast=True), graph=graph,
            status=status)
        return _ok({"design_id": design_id,
                    **{k: v for k, v in result.items() if k != "graph"}})

    @server.tool()
    @_guard
    def fel_import_franklin_catalogue(categories: str = "[]") -> str:
        """Import Franklin's catalogue parts into the FEL catalogue.

        Every imported parameter is `declared`, mapping to `assumed`, because
        Franklin's catalogue does not record whether a number is a typical, a
        limit or a measurement. Inventing a stronger provenance during an import
        is exactly how an unsupported claim gets laundered.
        """

        from .bridge import import_franklin_catalogue

        return _ok(import_franklin_catalogue(
            categories=json.loads(categories) or None))

    @server.tool()
    @_guard
    def fel_set_compiler_program(design_id: str, program: str) -> str:
        """Attach a typed physical compiler request to the FEL Core IR.

        ``program`` is JSON with ``identifier``, ``compiler``,
        ``specification`` and optional exact ``requirement_bindings``. Franklin
        validates the target schema at compile time; FEL stores the exact source
        and its hash so the compiler input is reviewable and replayable.
        """

        from .codesign import add_program, list_programs

        design = STORE.get(design_id)
        resolved = add_program(design, json.loads(program))
        return _ok({
            "design_id": design_id,
            "program": resolved.model_dump(mode="json"),
            "programs": list_programs(design),
            "sha256": design.content_sha256(),
        })

    @server.tool()
    @_guard
    def fel_list_compiler_programs(design_id: str) -> str:
        """List the physical compiler programs stored in a FEL design."""

        from .codesign import list_programs

        design = STORE.get(design_id)
        return _ok({"design_id": design_id, "programs": list_programs(design)})

    @server.tool()
    @_guard
    def fel_compile_codesign(design_id: str, program_id: str = "",
                             session_id: str = "") -> str:
        """Compile FEL's exact co-design program and ingest real verdicts.

        The optional Franklin ``session_id`` commits the same deterministic
        compiler request through ``DesignSession.compile_codesign`` so the
        viewport, undo history and replay transcript receive the generated
        assembly. FEL keeps the requirements/evidence graph; Franklin keeps
        geometry and simulation. Neither side invents a pass for the other.
        """

        from .codesign import compile_program

        design = STORE.get(design_id)
        assembly, result, graph = compile_program(design, program_id)
        if session_id:
            session = _franklin_session(session_id)
            program = design.compiler_program(result["program_id"])
            assert program is not None  # validated by compile_program
            committed = session.compile_codesign(
                specification=program.specification,
                carry_authored_evidence=True,
            )
            actual = committed.get("output_design_sha256")
            if actual != result["output_design_sha256"]:
                raise FelError(
                    "FEL and live-session co-design digests differ; refusing to "
                    "present two physical programs as one. Inspect both transcripts."
                )
            result["session_id"] = session_id
            result["session_commit"] = {
                "atomic": bool(committed.get("atomic")),
                "scene_sha256": committed.get("scene_sha256"),
                "scene_changed": bool(committed.get("scene_changed")),
            }
        GRAPHS[design_id] = graph
        return _ok({"design_id": design_id, **result})

    # -- release ---------------------------------------------------------- #

    @server.tool()
    @_guard
    def fel_release_design(design_id: str, directory: str) -> str:
        """Write the release bundle: Core IR, Lean, evidence, coverage.

        Refuses to release a design with a violated or unsupported safety
        requirement. A release is a claim that the design is fit; emitting one
        over a known safety gap makes the artefact say something false, and the
        artefact outlives the conversation in which the gap was understood.
        """

        design = STORE.get(design_id)
        # Use the graph this session has been accumulating, so evidence
        # ingested from Franklin counts toward the release rather than being
        # silently discarded by a fresh graph.
        graph = GRAPHS.get(design_id) or EvidenceGraph(design)
        graph.ingest_design()
        coverage = graph.coverage()

        # Two separate grounds for refusing, and they are different failures.
        # A *violated* requirement is contradicted by its own evidence — the
        # design does not work, whatever its category — and no release may
        # assert otherwise. An unestablished *safety* requirement is a gap
        # rather than a contradiction, but safety gaps do not ship either.
        violated = [row for row in coverage["rows"]
                    if row["status"] == "violated"]
        unsafe = [row for row in coverage["rows"]
                  if row["category"] == "safety"
                  and row["status"] not in {"satisfied", "violated"}]
        blocking = violated + unsafe
        if blocking:
            reasons = []
            if violated:
                reasons.append(
                    "evidence contradicts "
                    + ", ".join(r["requirement"] for r in violated))
            if unsafe:
                reasons.append(
                    "safety requirement(s) not established: "
                    + ", ".join(r["requirement"] for r in unsafe))
            return _fail(
                "refusing to release: " + "; ".join(reasons)
                + ". A release bundle asserts the design is fit, and it "
                  "outlives the conversation in which these were understood.",
                blocking=blocking, violated=[r["requirement"] for r in violated],
                unsafe=[r["requirement"] for r in unsafe], coverage=coverage)

        target = root / directory
        target.mkdir(parents=True, exist_ok=True)
        bundle = graph.bundle()

        (target / "design.fel.json").write_text(
            json.dumps(design.model_dump(mode="json"), indent=2, sort_keys=True))
        (target / "design.lean").write_text(lean.emit_design(design))
        (target / "design.evidence.json").write_text(
            json.dumps(bundle, indent=2, default=str))
        (target / "design.coverage.json").write_text(
            json.dumps(coverage, indent=2, default=str))

        return _ok({
            "design_id": design_id,
            "directory": str(target),
            "files": ["design.fel.json", "design.lean",
                      "design.evidence.json", "design.coverage.json"],
            "design_sha256": design.content_sha256(),
            "bundle_sha256": bundle["bundle_sha256"],
            "coverage": coverage["verdict"],
            "caveat": (
                "the bundle records what was established and how; it does not "
                "claim the models match reality, which only physical test can"
            ),
        })

    # -- DMS Institute world model (knowledge language, not Core IR) ------ #

    @server.tool()
    @_guard
    def fel_world_schema() -> str:
        """Schema for the DMS Institute FEL world model (kinds, pipeline, honesty)."""

        from fel.world import schema

        return _ok(schema())

    @server.tool()
    @_guard
    def fel_world_snapshot() -> str:
        """Compiled world-model DAG, Poincaré layout, and diagnostics."""

        from fel.world import snapshot

        return json.dumps(snapshot(), indent=2, default=str)

    @server.tool()
    @_guard
    def fel_world_concept(concept_id: str) -> str:
        """One concept: FEL definition, parse, dependencies, dependents, Lean."""

        from fel.world import live_world

        world = live_world()
        concept = world.get(concept_id)
        if concept is None:
            return _fail(f"no concept {concept_id!r}")
        return _ok({
            "concept": concept.as_json(),
            "dependents": world.dependents_of(concept_id),
            "physical_validation": False,
        })

    @server.tool()
    @_guard
    def fel_world_compile(source: str, adopt: bool = True) -> str:
        """Compile FEL source into the world-model DAG. Parser/checker decide."""

        from fel.world import compile_source, set_live_world, snapshot

        compiled = compile_source(source, name="mcp")
        if adopt and compiled.ok:
            set_live_world(compiled)
        payload = snapshot() if (adopt and compiled.ok) else {
            **snapshot(),
            "compile": compiled.as_json(),
            "adopted": False,
        }
        if adopt and compiled.ok:
            payload["adopted"] = True
        if not compiled.ok:
            payload["ok"] = False
            payload["compile"] = compiled.as_json()
        return json.dumps(payload, indent=2, default=str)

    @server.tool()
    @_guard
    def fel_world_upsert(source: str = "", concept_json: str = "") -> str:
        """Add or replace concepts. Foundational edits flag dependents."""

        from fel.world import (
            Concept,
            authored_concepts,
            detect_contradictions,
            live_world,
            snapshot,
            upsert_concept,
        )

        live = live_world()
        if source.strip():
            _, incoming = authored_concepts(source, name="mcp_upsert", base=live)
        elif concept_json.strip():
            incoming = [Concept.from_json(json.loads(concept_json))]
        else:
            return _fail("pass source or concept_json")
        flagged: list[str] = []
        contradictions = []
        for concept in incoming:
            contradictions.extend(
                d.as_json() for d in detect_contradictions(live, concept)
            )
            flagged.extend(upsert_concept(live, concept))
        payload = snapshot(live)
        payload["flagged"] = flagged
        payload["contradictions"] = contradictions
        return json.dumps(payload, indent=2, default=str)

    @server.tool()
    @_guard
    def fel_world_propose(request: str, adopt: bool = False) -> str:
        """Ask a configured LLM for FEL, then compile. Unconfigured stays not_configured."""

        from fel.world import live_world, propose_from_request

        result = propose_from_request(
            request, world=live_world(), adopt=adopt
        )
        return json.dumps(result, indent=2, default=str)

    @server.tool()
    @_guard
    def fel_world_reset() -> str:
        """Reload the seed Causality → Signal → Communication hierarchy."""

        from fel.world import live_world, snapshot

        return json.dumps(snapshot(live_world(reset=True)), indent=2, default=str)

    return server


import math as _math  # noqa: E402

#: Functions an optimisation expression may call. Deliberately small: the
#: expression comes from an agent, and `eval` over an unrestricted namespace is
#: an execution primitive rather than an arithmetic one.
_SAFE_ENVIRONMENT: dict[str, Any] = {
    "sqrt": _math.sqrt, "log": _math.log, "log10": _math.log10,
    "exp": _math.exp, "sin": _math.sin, "cos": _math.cos, "tan": _math.tan,
    "atan": _math.atan, "atan2": _math.atan2, "pi": _math.pi, "e": _math.e,
    "abs": abs, "min": min, "max": max, "pow": pow, "round": round,
}
_SAFE_NAMES = frozenset(_SAFE_ENVIRONMENT)


def _methods_for(assurance: str) -> list[str]:
    if assurance in {"proved", "certified"}:
        return ["formal proof", "certified analysis to a recognised standard"]
    if assurance == "bounded":
        return ["worst-case analysis over guaranteed input ranges",
                "interval arithmetic", "tolerance interval over a measured "
                "sample large enough to bound the population"]
    if assurance == "tested":
        return ["bench test under the stated conditions",
                "instrumented run", "manufacturer test report for the "
                "specific lot"]
    if assurance == "calibrated":
        return ["model fitted to measured data, with the residuals reported"]
    return ["simulation with its validity conditions checked"]
