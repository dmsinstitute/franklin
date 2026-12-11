"""The agent interface: a dozen actions, not hundreds of calls.

Franklin exposes nearly three hundred MCP tools. That surface is right for an
expert driving a specific subsystem and wrong for an agent asked to design a
machine: the agent spends its budget discovering which of three hundred calls to
make, and the ordering knowledge lives in the prompt rather than in the system.

These are the actions the workflow actually has. Each returns the same shape —
what happened, what it touched, what evidence changed, what is now wrong, and
what to do next — so an agent can follow the chain without knowing anything
about the modules underneath.

``next_actions`` is the load-bearing field. An action that reports success and
leaves the agent to work out what follows has moved the planning problem rather
than solved it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import (
    analysis, architecture, arm, calibration, components, export, ingest,
    interfaces, release, synthesis, twin, verification,
)
from .model import Project
from .requirements import apply_to_project, compile_requirements
from .revision import run_loop

#: Projects held in this process, by id.
PROJECTS: dict[str, Project] = {}
#: Synthesis context per project — which part is the motor, which are the links.
CONTEXT: dict[str, dict[str, Any]] = {}


def _result(action: str, ok: bool, **payload: Any) -> dict[str, Any]:
    return {"action": action, "ok": ok, **payload}


def _project(project_id: str) -> Project:
    project = PROJECTS.get(project_id)
    if project is None:
        raise KeyError(
            f"no project {project_id!r}; create one with create_project. "
            f"Open: {sorted(PROJECTS)}")
    return project


# --------------------------------------------------------------------- #
# the actions
# --------------------------------------------------------------------- #


def create_project(name: str, description: str = "") -> dict[str, Any]:
    """Open an empty project."""

    ingest.bootstrap()
    project = Project(name=name, description=description)
    PROJECTS[project.id] = project
    return _result("create_project", True, project_id=project.id,
                   name=project.name,
                   next_actions=["compile_requirements with the specification"])


def compile_spec(project_id: str, specification: str) -> dict[str, Any]:
    """Turn a plain-English specification into machine-checkable requirements."""

    project = _project(project_id)
    compiled = compile_requirements(specification, project_name=project.name)
    apply_to_project(project, compiled)

    blocking = [c for c in compiled["conflicts"] if c["severity"] == "error"]
    return _result(
        "compile_requirements", not blocking,
        project_id=project_id,
        requirements=[{"id": r.id, "name": r.name, "kind": r.kind,
                       "comparator": r.comparator, "target": r.target,
                       "unit": r.unit, "verification": r.verification}
                      for r in compiled["requirements"]],
        open_questions=[r.statement for r in compiled["open_questions"]],
        inferred=compiled["inferred"],
        conflicts=compiled["conflicts"],
        warnings=([f"{len(compiled['open_questions'])} question(s) the "
                   "specification does not answer; the compiler chose "
                   "defaults and they are listed under `inferred`"]
                  if compiled["open_questions"] else []),
        verdict=compiled["verdict"],
        next_actions=(
            ["resolve the conflicts before designing — they are physical, not "
             "clerical"] if blocking else
            ["synthesize_design", "or answer the open questions first"]))


def generate_architectures(project_id: str, **duty: Any) -> dict[str, Any]:
    """Generate candidate architectures, score them, and select one."""

    project = _project(project_id)
    result = architecture.generate(project, **duty)
    if not result["ok"]:
        return _result("generate_architectures", False, project_id=project_id,
                       reason=result["reason"],
                       infeasible=result.get("infeasible", []),
                       next_actions=[result.get("advice", "")])
    return _result(
        "generate_architectures", True, project_id=project_id,
        candidates=result["candidates"], selected=result["selected"],
        eliminated=result["infeasible"], why=result["why"],
        tradeoffs=result["what_it_costs"], verdict=result["verdict"],
        next_actions=["synthesize_design"])


def synthesize_geometry(project_id: str) -> dict[str, Any]:
    """Generate the derived parts from the current component selections."""

    project = _project(project_id)
    context = CONTEXT.get(project_id)
    if context is None:
        return _result("synthesize_geometry", False, project_id=project_id,
                       reason="synthesize_design has not run")
    result = synthesis.synthesise(project, context)
    return _result(
        "synthesize_geometry", result["ok"], project_id=project_id,
        generated=result["generated"], warnings=result["warnings"],
        dependency=result["dependency"], verdict=result["verdict"],
        next_actions=["run_verification"])


def export_control_package(project_id: str, directory: str) -> dict[str, Any]:
    """Write the URDF, joint limits and hardware interface."""

    project = _project(project_id)
    context = CONTEXT.get(project_id)
    if context is None:
        return _result("export_control_package", False, project_id=project_id,
                       reason="synthesize_design has not run")
    result = export.control_package(project, directory, context)
    return _result("export_control_package", True, project_id=project_id,
                   **{k: v for k, v in result.items()
                      if k not in {"schema", "ok"}},
                   next_actions=["export_manufacturing_package"])


def export_manufacturing_package(project_id: str,
                                 directory: str) -> dict[str, Any]:
    """Write everything needed to build the machine."""

    project = _project(project_id)
    result = export.manufacturing_package(
        project, directory, context=CONTEXT.get(project_id))
    if not result["ok"]:
        return _result("export_manufacturing_package", False,
                       project_id=project_id, reason=result["reason"],
                       failing=result.get("failing", []),
                       next_actions=["revise_design"])
    return _result("export_manufacturing_package", True,
                   project_id=project_id,
                   **{k: v for k, v in result.items()
                      if k not in {"schema", "ok"}},
                   next_actions=["ingest_test_results once built"])


def synthesize_design(project_id: str, **options: Any) -> dict[str, Any]:
    """Select components and build a first design against the requirements."""

    project = _project(project_id)
    specification = project.description or arm.SPECIFICATION
    built = arm.build_project(specification, **options)
    if not built["ok"]:
        return _result("synthesize_design", False, project_id=project_id,
                       reason=built["reason"], stage=built.get("stage"))

    # Replace the project with the synthesised one, keeping the id.
    synthesised: Project = built["project"]
    synthesised.id = project.id
    synthesised.name = project.name
    synthesised.description = specification
    PROJECTS[project_id] = synthesised
    CONTEXT[project_id] = built

    return _result(
        "synthesize_design", True, project_id=project_id,
        parts=[{"id": p.id, "name": p.name, "kind": p.kind,
                "part_number": p.part_number, "cost": p.unit_cost}
               for p in synthesised.parts],
        rationale=built["selection_rationale"],
        cost=synthesised.total_cost(),
        next_actions=["check_interfaces", "run_verification"])


def check_interfaces(project_id: str, *,
                     generate_adapters: bool = True) -> dict[str, Any]:
    """Check every declared interface, and adapt what can be adapted."""

    project = _project(project_id)
    report = interfaces.check_all(project)
    adapters = []
    if generate_adapters:
        for row in report["rows"]:
            if row["ok"]:
                continue
            interface = next(i for i in project.interfaces
                             if i.id == row["interface"])
            outcome = interfaces.generate_adapter(project, interface)
            if outcome.get("created"):
                adapters.append(outcome)
        report = interfaces.check_all(project)

    unresolved = [r for r in report["rows"] if not r["ok"]]
    return _result(
        "check_interfaces", not unresolved, project_id=project_id,
        interfaces=report["rows"], adapters_generated=adapters,
        verdict=report["verdict"],
        next_actions=(
            ["run_verification"] if not unresolved else
            [f"select a different component for {r['name']}: "
             + "; ".join(r["remedies"] or r["findings"])[:160]
             for r in unresolved]))


def run_verification(project_id: str) -> dict[str, Any]:
    """Run every analysis the requirements ask for, and judge them."""

    project = _project(project_id)
    context = CONTEXT.get(project_id)
    if context is None:
        return _result("run_verification", False, project_id=project_id,
                       reason="synthesize_design has not run for this project")

    arm.verify_all(project, context)
    report = verification.report(project)
    return _result(
        "run_verification", report["ok"], project_id=project_id,
        counts=report["counts"], rows=report["rows"],
        verdict=report["verdict"],
        unimplemented=analysis.unimplemented(project),
        next_actions=[a["action"] + ": " + a["requirement"]
                      for a in report["next_actions"][:5]] or ["export_package"])


def explain_failures(project_id: str) -> dict[str, Any]:
    """Why each unsatisfied requirement is unsatisfied, with the full chain."""

    project = _project(project_id)
    report = verification.report(project)
    failing = [r for r in report["rows"]
               if r["status"] not in {"verified", "provisionally_verified"}]
    return _result(
        "explain_failures", not failing, project_id=project_id,
        failures=[verification.trace(project, r["requirement"])
                  for r in failing],
        verdict=report["verdict"],
        next_actions=["revise_design"] if failing else ["export_package"])


def revise_design(project_id: str, *,
                  max_iterations: int = 12) -> dict[str, Any]:
    """Run the closed loop until the requirements pass or provably cannot."""

    project = _project(project_id)
    context = CONTEXT.get(project_id)
    if context is None:
        return _result("revise_design", False, project_id=project_id,
                       reason="synthesize_design has not run for this project")

    loop = run_loop(project, arm.variables(project, context),
                    lambda p: arm.verify_all(p, context),
                    max_iterations=max_iterations)
    return _result(
        "revise_design", loop["converged"], project_id=project_id,
        iterations=loop["iterations"], attempts=loop["attempts"],
        final=loop["final"], verdict=loop["verdict"],
        next_actions=(["export_package"] if loop["converged"] else
                      ["relax a requirement, or add a design variable the loop "
                       "may change: " + loop["verdict"][:160]]))


def solve_coupled(project_id: str, options: str = "{}") -> dict[str, Any]:
    """Solve geometry, mechanics, actuation and heat to one consistent state.

    The sequential analyses each hold the others fixed. This one does not, so
    it is the only result that is simultaneously true of every domain — and the
    only one that can report that the design has no operating point at all.
    """

    project = _project(project_id)
    stored = dict(CONTEXT.get(project_id, {}).get("twin_options", {}))
    calibrated = stored.pop("_calibration", None)
    settings = {**stored, **json.loads(options)}
    result = twin.solve(project, settings)
    if calibrated and calibrated.get("applied"):
        result = {**result, "reading_calibrated_parameters": calibrated}
    return _result(
        "solve_coupled", result["converged"], project_id=project_id,
        **{k: v for k, v in result.items() if k not in {"schema", "ok"}},
        next_actions=(["run_verification"] if result["converged"] else
                      ["revise_design — this design has no operating point, "
                       "not merely a failing one"]))


def calibrate_model(project_id: str, model: str,
                    input_fields: str = "{}") -> dict[str, Any]:
    """Fit a contact or actuator model to the recorded measurements.

    A fit that cannot separate its parameters, or whose residuals are
    structured, is refused rather than returned — and its parameters are not
    written back, because a number from a bad fit looks like evidence where the
    default it would replace is an honest assumption.
    """

    project = _project(project_id)
    result = calibration.calibrate_from_tests(
        project, model, input_fields=json.loads(input_fields))
    if result.get("ok"):
        CONTEXT.setdefault(project_id, {})["twin_options"] = \
            calibration.apply_to_options(
                result, CONTEXT.get(project_id, {}).get("twin_options", {}))
    return _result(
        "calibrate_model", result.get("ok", False), project_id=project_id,
        **{k: v for k, v in result.items() if k not in {"schema", "ok"}},
        next_actions=(["solve_coupled — the twin now reads the fitted values"]
                      if result.get("ok") else
                      ["take data over a wider range of conditions"]))


def gate_release(project_id: str, stage: str = "reviewed",
                 reviewer: str = "",
                 manufacturing_reviewer: str = "") -> dict[str, Any]:
    """Check whether a package may be promoted, without promoting it."""

    project = _project(project_id)
    result = release.evaluate(project, stage,  # type: ignore[arg-type]
                              {"reviewer": reviewer,
                               "manufacturing_reviewer": manufacturing_reviewer})
    return _result("gate_release", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items()
                      if k not in {"schema", "ok"}},
                   next_actions=(["promote_release"] if result["ok"] else
                                 [f"resolve {r['check']}"
                                  for r in result["blocking"]]))


def promote_release(project_id: str, directory: str, stage: str = "reviewed",
                    reviewer: str = "",
                    manufacturing_reviewer: str = "") -> dict[str, Any]:
    """Promote a package to a stage, writing an immutable record."""

    project = _project(project_id)
    result = release.promote(
        project, stage, directory,  # type: ignore[arg-type]
        reviewer=reviewer, manufacturing_reviewer=manufacturing_reviewer)
    return _result("promote_release", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=(["promote_release to `released`"]
                                 if result["ok"] and stage == "reviewed"
                                 else ["resolve the blocking checks"]
                                 if not result["ok"] else
                                 ["ingest_test_results once built"]))


def _graph_for(project_id: str):
    """The unified graph for a project, including its assembly if one exists."""

    from .. import graph as G

    project = _project(project_id)
    context = CONTEXT.get(project_id, {})
    return G.unify(project=project, assembly=context.get("assembly"),
                   design=context.get("fel_design"),
                   bindings=context.get("graph_bindings"),
                   name=f"project:{project_id}")


def build_graph(project_id: str, directory: str = "") -> dict[str, Any]:
    """Project every layer into one graph, and optionally persist it.

    This is the representation the other graph actions query. Requirements,
    analyses, evidence, geometry and materials become one addressable structure
    rather than three that have to be joined by whoever is asking.
    """

    from .. import graph as G

    unified = _graph_for(project_id)
    summary = unified.summary()
    findings = unified.check()
    written = None
    if directory:
        written = G.save(unified, f"{directory.rstrip('/')}/graph.json")
    CONTEXT.setdefault(project_id, {})["graph"] = unified
    return _result("build_graph", True, project_id=project_id, **summary,
                   integrity_findings=findings[:20],
                   integrity_finding_count=len(findings),
                   saved=written,
                   next_actions=["trace_requirement", "refinement_targets",
                                 "change_impact"])


def trace_requirement(project_id: str, requirement: str) -> dict[str, Any]:
    """Everything a requirement rests on, across every layer, in one walk.

    Accepts a requirement id or its name. The verdict is the weakest rung
    anywhere underneath it, and it fails on invalidated support even when every
    number still passes — a stale chain is a chain about a design that no
    longer exists.
    """

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    target = requirement if requirement in unified else next(
        (node.id for node in unified.nodes(kind="requirement")
         if node.name == requirement or node.origin_id == requirement), "")
    if not target:
        return _result(
            "trace_requirement", False, project_id=project_id,
            reason=(f"no requirement {requirement!r}; known: "
                    + ", ".join(sorted(n.name for n in
                                       unified.nodes(kind="requirement")))))
    result = G.trace(unified, target)
    return _result("trace_requirement", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k not in ("ok",)},
                   next_actions=(["run_verification — the chain is stale"]
                                 if result.get("invalidated") else
                                 ["gate_release"] if result["ok"] else
                                 ["strengthen the weakest link"]))


def refinement_targets(project_id: str, limit: int = 8) -> dict[str, Any]:
    """Where spending fidelity buys the most: uncertainty times influence.

    The two factors live in different layers — how badly a thing is known, and
    how much rests on it — so this ranking was unavailable until they shared a
    graph. A screening rank, not a sensitivity derivative.
    """

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    result = G.refinement_targets(unified, limit=limit)
    return _result("refinement_targets", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=["raise the fidelity of the top target, or "
                                 "measure it and calibrate_model"])


def choose_fidelity(project_id: str) -> dict[str, Any]:
    """Which requirements need a better model, and which are over-modelled.

    A model is adequate for a requirement exactly when refining it cannot change
    the verdict — so this compares each requirement's margin against the
    uncertainty band of whatever produced its number. Margins live in the
    project layer, uncertainty on whichever layer computed it: the comparison
    needed one graph before it could be made at all.
    """

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    result = G.assess(unified)
    return _result("choose_fidelity", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=(["re-run the named analyses at the required "
                                  "tier"] if result["inadequate"] else
                                 ["drop the over-modelled ones to the cheapest "
                                  "adequate tier"] if result["over_modelled"]
                                 else ["gate_release"]))


def review_design(project_id: str) -> dict[str, Any]:
    """Run the reviewer panel: independent premises against one graph."""

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    result = G.review(unified, memory=CONTEXT.get(project_id, {}).get("memory"),
                      project=project_id)
    return _result("review_design", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=(["resolve the blocking objections"]
                                 if result["blocking"] else ["gate_release"]))


def propose_experiment(project_id: str, limit: int = 5) -> dict[str, Any]:
    """What to measure next, ranked by doubt resolved per unit cost."""

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    result = G.propose(unified, limit=limit)
    return _result("propose_experiment", result["ok"], project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=["ingest_test_results once measured"])


def lifecycle_plan(project_id: str, service_hours: float = 8760.0,
                   duty_fraction: float = 0.3) -> dict[str, Any]:
    """Maintenance intervals and end-of-life recovery for the built article."""

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    maintenance = G.maintenance_plan(unified, service_hours=service_hours,
                                     duty_fraction=duty_fraction)
    disassembly = G.disassembly_plan(unified)
    return _result("lifecycle_plan", True, project_id=project_id,
                   maintenance=maintenance, disassembly=disassembly,
                   detail=maintenance["detail"] + " " + disassembly["detail"],
                   next_actions=["record service observations for "
                                 "fleet_learning"])


def render_traceability(project_id: str, path: str) -> dict[str, Any]:
    """Write the requirement-to-evidence matrix as a self-contained page.

    Colour encodes the assurance rung of the weakest link rather than a tick,
    because a conventional matrix marks a cell green whether the support is a
    measurement or a datasheet typical, and those are five rungs apart.
    """

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    result = G.write_traceability(
        unified, path, title=f"{_project(project_id).name} — traceability")
    return _result("render_traceability", True, project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   next_actions=["gate_release"])


def change_impact(project_id: str, node: str) -> dict[str, Any]:
    """What a change to one thing would break, before making it.

    Walks downstream across every layer to the requirements that would be put
    back in doubt. Asking this of one layer only ever gave part of the answer.
    """

    from .. import graph as G

    unified = CONTEXT.get(project_id, {}).get("graph") or _graph_for(project_id)
    target = node if node in unified else next(
        (item.id for item in unified.nodes()
         if item.name == node or item.origin_id == node), "")
    if not target:
        return _result("change_impact", False, project_id=project_id,
                       reason=f"no node {node!r} in the graph")
    result = G.propagate(unified, target)
    outdated = G.stale(unified)
    return _result("change_impact", True, project_id=project_id,
                   **{k: v for k, v in result.items() if k != "ok"},
                   already_stale=outdated[:10],
                   already_stale_count=len(outdated),
                   next_actions=["run_verification"])


def compare_revisions(project_id: str) -> dict[str, Any]:
    """Every recorded change and what it was for."""

    project = _project(project_id)
    return _result(
        "compare_revisions", True, project_id=project_id,
        revisions=[{"id": r.id, "name": r.name, "summary": r.summary,
                    "modified": r.modified, "created": len(r.created),
                    "motivated_by": r.motivated_by}
                   for r in project.revisions],
        next_actions=["export_package"])


def export_package(project_id: str, directory: str) -> dict[str, Any]:
    """Write the project and its verification report.

    Refuses over a failing requirement. An export is a statement that the
    design is ready to build, and it outlives the conversation in which
    everyone knew it was not.
    """

    project = _project(project_id)
    report = verification.report(project)
    failing = [r for r in report["rows"] if r["status"] == "failed"]
    if failing:
        return _result(
            "export_package", False, project_id=project_id,
            reason=("refusing to export: "
                    + ", ".join(r["name"] for r in failing)
                    + " are failing. A manufacturing package asserts the "
                      "design is buildable to its requirements."),
            failing=[r["name"] for r in failing],
            next_actions=["revise_design", "or relax the failing requirement"])

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    project.save(target / "project.json")
    (target / "verification.json").write_text(
        json.dumps(report, indent=2, default=str))
    (target / "bom.csv").write_text(_bom_csv(project))
    (target / "requirements.md").write_text(_requirements_markdown(project,
                                                                   report))

    return _result(
        "export_package", True, project_id=project_id,
        directory=str(target),
        files=["project.json", "verification.json", "bom.csv",
               "requirements.md"],
        cost=project.total_cost(), mass_kg=project.total_mass_kg(),
        caveat=("geometry, wiring and firmware are not in this package yet; it "
                "carries the requirements, the parts, the evidence and the "
                "cost"),
        next_actions=["ingest_test_results once the article is built"])


def ingest_test_results(project_id: str,
                        measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Record real measurements and compare them against the predictions."""

    from .model import TestResult, new_id

    project = _project(project_id)
    recorded, disagreements = [], []
    for row in measurements:
        requirement = next(
            (r for r in project.requirements if r.name == row["quantity"]),
            None)
        predicted = None
        for evidence in project.evidence:
            if requirement and evidence.requirement_id == requirement.id \
                    and evidence.measured is not None:
                predicted = evidence.measured
                break
        test = TestResult(
            id=new_id("test"), name=row["quantity"], quantity=row["quantity"],
            measured=float(row["measured"]), unit=row.get("unit", ""),
            predicted=predicted, conditions=row.get("conditions", ""),
            requirement_id=requirement.id if requirement else "")
        project.add(test)
        recorded.append(test.id)
        if test.error is not None and abs(test.error) > 0.25:
            disagreements.append({
                "quantity": test.quantity,
                "measured": test.measured, "predicted": test.predicted,
                "error": test.error,
                "reading": (
                    f"the model is out by {test.error:+.0%}. That is a model "
                    "error, not noise — the analysis that produced the "
                    "prediction has an assumption that does not hold on the "
                    "real article.")})

    project.revise(f"ingested {len(recorded)} measurement(s)",
                   created=recorded)
    return _result(
        "ingest_test_results", True, project_id=project_id,
        recorded=recorded, disagreements=disagreements,
        next_actions=(
            ["revise_design — the measurements contradict the model"]
            if disagreements else ["nothing; the model matches the article"]))


def _bom_csv(project: Project) -> str:
    lines = ["Item,Quantity,Name,PartNumber,Manufacturer,Supplier,UnitCost,"
             "ExtendedCost,LeadTimeDays"]
    for index, part in enumerate(
            sorted(project.parts, key=lambda p: p.name), start=1):
        lines.append(
            f"{index},{part.quantity},\"{part.name}\",\"{part.part_number}\","
            f"\"{part.manufacturer}\",\"{part.supplier}\","
            f"{part.unit_cost:.2f},{part.unit_cost * part.quantity:.2f},"
            f"{part.lead_time_days}")
    lines.append(f",,TOTAL,,,,{project.total_cost():.2f},")
    return "\n".join(lines) + "\n"


def _requirements_markdown(project: Project,
                           report: dict[str, Any]) -> str:
    lines = [f"# {project.name} — requirements and evidence", "",
             f"Specification: {project.description}", "",
             f"Verdict: {report['verdict']}", "",
             "| Requirement | Target | Status | Evidence |",
             "|---|---|---|---|"]
    for row in report["rows"]:
        target = (f"{row['comparator'] if 'comparator' in row else ''} "
                  f"{row['target']} {row['unit']}").strip()
        lines.append(f"| {row['name']} | {target} | {row['status']} | "
                     f"{row['reason'][:110]} |")
    lines.extend(["", "## Assumptions", ""])
    for requirement in project.requirements:
        if requirement.kind in {"assumption", "operating_condition"}:
            lines.append(f"- **{requirement.name}**: {requirement.statement}")
    lines.extend(["", "## Open questions", ""])
    for requirement in project.requirements:
        if requirement.kind == "open_question":
            lines.append(f"- {requirement.statement}")
    return "\n".join(lines) + "\n"


#: The public surface, for an agent enumerating what it may do.
ACTIONS = {
    "create_project": create_project,
    "compile_requirements": compile_spec,
    "generate_architectures": generate_architectures,
    "synthesize_design": synthesize_design,
    "synthesize_geometry": synthesize_geometry,
    "check_interfaces": check_interfaces,
    "solve_coupled": solve_coupled,
    "run_verification": run_verification,
    "calibrate_model": calibrate_model,
    "gate_release": gate_release,
    "build_graph": build_graph,
    "trace_requirement": trace_requirement,
    "refinement_targets": refinement_targets,
    "change_impact": change_impact,
    "choose_fidelity": choose_fidelity,
    "review_design": review_design,
    "propose_experiment": propose_experiment,
    "lifecycle_plan": lifecycle_plan,
    "render_traceability": render_traceability,
    "promote_release": promote_release,
    "explain_failures": explain_failures,
    "revise_design": revise_design,
    "compare_revisions": compare_revisions,
    "export_package": export_package,
    "export_control_package": export_control_package,
    "export_manufacturing_package": export_manufacturing_package,
    "ingest_test_results": ingest_test_results,
}


def catalogue() -> dict[str, Any]:
    """What an agent may do, and the order it usually goes in."""

    return {
        "actions": [
            {"name": name, "summary": (function.__doc__ or "").strip()
             .split("\n")[0]}
            for name, function in ACTIONS.items()],
        "workflow": [
            "create_project", "compile_requirements",
            "generate_architectures", "synthesize_design",
            "synthesize_geometry", "check_interfaces", "solve_coupled",
            "run_verification", "explain_failures", "revise_design",
            "export_control_package", "build_graph", "trace_requirement",
            "refinement_targets", "change_impact", "choose_fidelity",
            "review_design", "propose_experiment", "render_traceability",
            "gate_release",
            "promote_release", "ingest_test_results", "calibrate_model", "lifecycle_plan"],
        "components": components.summary(),
        "analyses": analysis.available(),
        "note": ("every action returns `next_actions`; following them is the "
                 "workflow, and no separate ordering knowledge is needed"),
    }
