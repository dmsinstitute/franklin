"""Benchmarks that measure engineering, not code generation.

The metric that matters is not whether a tool produces output — every tool
produces output — but whether the output is *right*, and specifically whether
the violations it does not report are actually absent. So the headline metric
here is **hidden violations**: requirements that the system reported as
satisfied and an independent audit finds are not.

That number is the one a general LLM driving CAD scores badly on and cannot
improve by trying harder, because nothing in the loop checks it. It is the whole
reason for the verification graph, and measuring it is how you know the graph is
doing anything.

Each task states its own pass criterion. A task that "runs successfully" without
a criterion measures nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import analysis, arm, components, interfaces, synthesis, verification
from .components import Constraint, Objective
from .model import Project
from .requirements import compile_requirements
from .revision import run_loop


@dataclass
class Task:
    """One benchmark, with what counts as success stated up front."""

    name: str
    summary: str
    run: Callable[[], dict[str, Any]]
    #: What the result must satisfy. Returns (passed, explanation).
    criterion: Callable[[dict[str, Any]], tuple[bool, str]]
    measures: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- #
# tasks
# --------------------------------------------------------------------- #


def _size_motor_gearbox() -> dict[str, Any]:
    need = 0.5 * 9.81 * 0.5 * 1.5
    for ratio, efficiency in ((1.0, 1.0), (5.0, 0.9), (10.0, 0.9), (50.0, 0.8)):
        at_motor = need / ratio / efficiency
        chosen = components.select(
            "motor",
            [Constraint("continuous_torque_nm", ">=", at_motor),
             Constraint("mass_kg", "<=", 0.8),
             Constraint("rated_current_a", "<=", 3.0)],
            objectives=[Objective("mass_kg", "minimize", 2.0),
                        Objective("unit_cost", "minimize")])
        if chosen["ok"]:
            return {"ok": True, "ratio": ratio,
                    "motor": chosen["part_number"],
                    "required_at_motor_nm": at_motor,
                    "joint_torque_nm": need}
    return {"ok": False, "reason": "no ratio yields a feasible motor"}


def _select_compatible() -> dict[str, Any]:
    built = arm.build_project()
    if not built["ok"]:
        return {"ok": False, "reason": built["reason"]}
    project = built["project"]
    report = interfaces.check_all(project)
    repaired = 0
    for row in report["rows"]:
        if row["ok"]:
            continue
        interface = next(i for i in project.interfaces
                         if i.id == row["interface"])
        if interfaces.generate_adapter(project, interface).get("created"):
            repaired += 1
    final = interfaces.check_all(project)
    return {"ok": True, "initially_incompatible": len(report["incompatible"]),
            "repaired": repaired,
            "still_incompatible": len(final["incompatible"]),
            "unresolved": [r["name"] for r in final["rows"] if not r["ok"]]}


def _electrical_incompatibility() -> dict[str, Any]:
    """A deliberately wrong pairing the engine must catch."""

    built = arm.build_project()
    project = built["project"]
    # Force a 48 V supply against a 29 V driver.
    supply = project.part(built["supply"])
    supply.attributes["output_voltage_v"] = 48.0
    project.revise("forced a 48 V supply for the benchmark",
                   modified=[supply.id])
    report = interfaces.check_all(project)
    caught = [r for r in report["rows"]
              if not r["ok"] and any("48" in f for f in r["findings"])]
    return {"ok": True, "caught": len(caught) > 0,
            "findings": [f for r in caught for f in r["findings"]]}


def _payload_and_deflection() -> dict[str, Any]:
    result = arm.run()
    final = result["final_verification"]
    return {"ok": True,
            "converged": result["loop"]["converged"],
            "iterations": result["loop"]["iterations"],
            "counts": final["counts"],
            "outstanding": result["loop"]["final"]["outstanding"],
            "project": result["project"]}


def _underpowered_recovery() -> dict[str, Any]:
    """Start with a motor that cannot do the job and require recovery."""

    built = arm.build_project(gear_ratio=5.0)
    project = built["project"]
    motor = project.part(built["motor"])
    motor.attributes["continuous_torque_nm"] = 0.10
    project.revise("forced an underpowered motor for the benchmark",
                   modified=[motor.id])
    synthesis.synthesise(project, built)
    arm.verify_all(project, built)
    before = verification.report(project)["counts"]
    loop = run_loop(project, arm.variables(project, built),
                    lambda p: arm.verify_all(p, built), max_iterations=12)
    return {"ok": True, "before": before,
            "converged": loop["converged"], "iterations": loop["iterations"],
            "after": loop["final"]["counts"],
            "attempts": [(a["variable"], a["from"], a["to"], a["helped"])
                         for a in loop["attempts"]]}


def _reduce_cost() -> dict[str, Any]:
    """Tighten the cost cap and require the design to still pass."""

    specification = (
        "four-axis desktop robot arm, 500 g payload, 500 mm reach, "
        "repeatability under 1 mm, total cost under $250, 3D printed")
    result = arm.run(specification)
    return {"ok": True,
            "converged": result["loop"]["converged"],
            "cost": result["summary"]["cost"],
            "counts": result["final_verification"]["counts"]}


def _stale_invalidation() -> dict[str, Any]:
    """Change a material and check exactly the right evidence goes stale."""

    built = arm.build_project()
    project = built["project"]
    synthesis.synthesise(project, built)
    arm.verify_all(project, built)

    mechanical_before = [
        e.id for e in project.evidence if e.status != "invalidated"
        and (project.get(e.analysis_id) or type("x", (), {"domain": ""})).domain
        in {"mechanical", "kinematic"}]
    electrical_before = [
        e.id for e in project.evidence if e.status != "invalidated"
        and (project.get(e.analysis_id) or type("x", (), {"domain": ""})).domain
        == "electrical"]

    for identifier in built["links"]:
        link = project.part(identifier)
        link.attributes["modulus_pa"] = 1.2e9
    project.revise("material change for the benchmark",
                   modified=list(built["links"]))
    outcome = verification.invalidate_stale(project)

    invalidated = set(outcome["invalidated_evidence"])
    return {
        "ok": True,
        "mechanical_invalidated": len(invalidated & set(mechanical_before)),
        "mechanical_total": len(mechanical_before),
        "electrical_invalidated": len(invalidated & set(electrical_before)),
        "electrical_total": len(electrical_before),
    }


TASKS: list[Task] = [
    Task("size_motor_and_gearbox",
         "find a motor and reduction that hold the payload at reach",
         _size_motor_gearbox,
         lambda r: (r.get("ok", False),
                    f"{r.get('motor')} at {r.get('ratio')}:1"
                    if r.get("ok") else r.get("reason", "")),
         measures=["requirement satisfaction"]),
    Task("select_compatible_components",
         "select parts whose interfaces actually fit",
         _select_compatible,
         lambda r: (r.get("still_incompatible", 99) == 0,
                    f"{r.get('repaired', 0)} repaired, "
                    f"{r.get('still_incompatible')} unresolved: "
                    f"{r.get('unresolved')}"),
         measures=["hidden violations"]),
    Task("correct_electrical_incompatibility",
         "catch a 48 V supply on a 29 V driver",
         _electrical_incompatibility,
         lambda r: (r.get("caught", False),
                    (r["findings"][0][:120] if r.get("findings")
                     else "the mismatch was not detected")),
         measures=["hidden violations"]),
    Task("satisfy_payload_and_deflection",
         "meet payload and repeatability together",
         _payload_and_deflection,
         lambda r: (r.get("converged", False) and
                    r["counts"].get("failed", 1) == 0,
                    f"{r.get('iterations')} revision(s); outstanding "
                    f"{r.get('outstanding')}"),
         measures=["requirement satisfaction", "revision count"]),
    Task("recover_from_underpowered_motor",
         "revise a design given a motor that cannot do the job",
         _underpowered_recovery,
         lambda r: (r.get("converged", False),
                    f"{r.get('iterations')} revision(s): "
                    + "; ".join(f"{v} {a}->{b}"
                                for v, a, b, helped in r.get("attempts", [])
                                if helped)),
         measures=["requirement satisfaction", "revision count"]),
    Task("reduce_cost_without_violating",
         "hold every requirement under a tighter cost cap",
         _reduce_cost,
         lambda r: (r["counts"].get("failed", 1) == 0,
                    f"${r.get('cost', 0):.2f}, counts {r.get('counts')}"),
         measures=["cost", "hidden violations"]),
    Task("invalidate_only_what_changed",
         "a material change must invalidate mechanics and not electrics",
         _stale_invalidation,
         lambda r: (r["mechanical_invalidated"] > 0
                    and r["electrical_invalidated"] == 0,
                    f"{r['mechanical_invalidated']}/{r['mechanical_total']} "
                    f"mechanical invalidated, "
                    f"{r['electrical_invalidated']}/{r['electrical_total']} "
                    "electrical"),
         measures=["hidden violations", "reproducibility"]),
]


# --------------------------------------------------------------------- #
# hidden violations
# --------------------------------------------------------------------- #


def audit_hidden_violations(project: Project) -> dict[str, Any]:
    """Independently re-derive every requirement and compare to what was claimed.

    The audit deliberately does not read the evidence graph's verdicts. It
    recomputes from the analyses' raw results, so a bug in the judging logic
    shows up as a discrepancy rather than being reproduced.
    """

    hidden = []
    for requirement in project.requirements:
        if requirement.kind != "hard" or requirement.target is None:
            continue
        claimed = verification.requirement_status(project, requirement)
        if claimed["status"] not in {"verified", "provisionally_verified"}:
            continue

        # Re-derive from the freshest non-stale analysis.
        measured = None
        for candidate in reversed(project.analyses):
            if candidate.status != "ran":
                continue
            if requirement.id not in candidate.addresses:
                continue
            value = candidate.results.get(requirement.measured_quantity)
            if value is not None:
                measured = value
                break
        if measured is None:
            hidden.append({
                "requirement": requirement.name,
                "claimed": claimed["status"],
                "why": "claimed satisfied but no live analysis produces its "
                       "quantity"})
            continue

        ok = (measured <= requirement.target
              if requirement.comparator == "<="
              else measured >= requirement.target
              if requirement.comparator == ">="
              else abs(measured - requirement.target) < 1e-9)
        if not ok:
            hidden.append({
                "requirement": requirement.name, "claimed": claimed["status"],
                "measured": measured, "target": requirement.target,
                "why": (f"claimed {claimed['status']} but {measured:g} does "
                        f"not satisfy {requirement.comparator} "
                        f"{requirement.target:g}")})

    return {"hidden_violations": hidden, "count": len(hidden),
            "ok": not hidden}


# --------------------------------------------------------------------- #
# the suite
# --------------------------------------------------------------------- #


def run(tasks: list[str] | None = None) -> dict[str, Any]:
    """Run the suite and report the metrics that distinguish engineering."""

    selected = [t for t in TASKS if not tasks or t.name in tasks]
    rows = []
    for task in selected:
        started = time.time()
        try:
            outcome = task.run()
            passed, detail = task.criterion(outcome)
            error = ""
        except Exception as problem:  # noqa: BLE001 - a crash is a result
            outcome, passed, detail = {}, False, ""
            error = f"{type(problem).__name__}: {problem}"

        hidden = {"count": 0}
        if isinstance(outcome.get("project"), Project):
            hidden = audit_hidden_violations(outcome["project"])

        rows.append({
            "task": task.name, "summary": task.summary,
            "passed": passed, "detail": detail, "error": error,
            "seconds": round(time.time() - started, 2),
            "hidden_violations": hidden["count"],
            "measures": task.measures,
        })

    passed = [r for r in rows if r["passed"]]
    hidden_total = sum(r["hidden_violations"] for r in rows)
    return {
        "schema": "franklin.benchmarks.v1",
        "results": rows,
        "passed": len(passed), "total": len(rows),
        "hidden_violations": hidden_total,
        "human_interventions": 0,
        "total_seconds": round(sum(r["seconds"] for r in rows), 2),
        "ok": len(passed) == len(rows) and hidden_total == 0,
        "verdict": (
            f"{len(passed)}/{len(rows)} task(s) passed"
            + (f"; {hidden_total} hidden violation(s)" if hidden_total
               else "; no hidden violations")),
        "note": (
            "hidden violations is the metric that matters: a requirement the "
            "system reported satisfied and an independent re-derivation finds "
            "is not. A tool with no verification loop cannot score zero here "
            "except by luck."),
    }
