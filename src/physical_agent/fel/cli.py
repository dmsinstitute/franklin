"""``fel`` — the command line.

Subcommands mirror what the specification asks for, and each answers one
question an engineer actually has:

``check``     does this file mean anything? (dimensions, ports, frames)
``build``     emit Lean and say what it can and cannot discharge
``solve``     run one solver, with its validity conditions enforced
``verify``    run every solver validation check
``optimize``  search the design space, and name the active constraint
``explain``   why is this requirement not satisfied?
``report``    the coverage report, including what has no evidence at all
``library``   what does the standard library provide?
``benchmark`` run the worked examples end to end

Every subcommand can emit JSON with ``--json`` so the same surface serves both
a person and a program. The human output is the default because a report nobody
reads is worse than no report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import lean, stdlib
from .catalog import CATALOG, entry
from .evidence import EvidenceGraph
from .model import Design, FelError, elaborate
from .parser import FelSyntaxError, parse_file
from .solvers import list_adapters
from .validation import validate_solvers


def _load(path: str) -> Design:
    target = Path(path)
    if target.suffix == ".json":
        return Design.model_validate(json.loads(target.read_text()))
    return parse_file(target)


def _emit(payload: dict[str, Any], as_json: bool, render) -> int:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        render(payload)
    return 0 if payload.get("ok", True) else 1


# --------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------- #


def command_check(arguments) -> int:
    design = _load(arguments.file)
    result = elaborate(design)
    errors = [d for d in result.get("diagnostics", [])
              if d.get("severity") == "error"]
    payload = {"ok": not errors, "design": design.name,
               "design_sha256": design.content_sha256(),
               "components": len(design.components),
               "instances": len(design.instances),
               "connections": len(design.connections),
               "requirements": len(design.requirements),
               "derived_equations": len(result.get("equations", [])),
               "diagnostics": result.get("diagnostics", [])}

    def render(data):
        print(f"{data['design']}  {data['design_sha256'][:16]}")
        print(f"  {data['components']} components, {data['instances']} "
              f"instances, {data['connections']} connections")
        print(f"  {data['derived_equations']} equations derived from the "
              "connections")
        for item in data["diagnostics"]:
            mark = "error" if item["severity"] == "error" else "warn "
            print(f"  {mark}  {item['code']}: {item['message']}"
                  + (f"  [{item['where']}]" if item.get("where") else ""))
        print("  ok" if data["ok"] else f"  {len(errors)} error(s)")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_build(arguments) -> int:
    design = _load(arguments.file)
    payload = lean.build(design, path=arguments.out)
    payload["ok"] = True

    def render(data):
        print(f"emitted {data['theorems']} theorem(s)"
              + (f" to {data['path']}" if data["path"] else ""))
        if data["discharged"]:
            print("  discharged: " + ", ".join(data["discharged"]))
        for item in data["conditional"]:
            print(f"  conditional: {item['requirement']} — {item['reason']}")
        print(f"  lean toolchain available: {data['lean_available']}")
        print("  trusted base:")
        for item in data["trusted_base"]:
            print(f"    - {item}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_solve(arguments) -> int:
    from .solvers import SolveRequest, get_adapter

    design = _load(arguments.file) if arguments.file else Design(name="ad_hoc")
    options = json.loads(arguments.options) if arguments.options else {}
    adapter = get_adapter(arguments.adapter)
    ready, why = adapter.available()
    if not ready:
        print(f"{arguments.adapter} is unavailable: {why}", file=sys.stderr)
        return 2
    result = adapter.solve(SolveRequest(design=design, quantity=arguments.quantity,
                                        options=options))
    payload = result.as_dict()
    payload["ok"] = result.ok

    def render(data):
        print(f"{data['adapter']} -> {data['quantity']}")
        print(f"  value: {data['value']}  [{data['dimension']}]")
        if data["interval"]:
            print(f"  enclosure: {data['interval']}")
        print(f"  assurance: {data['assurance']}")
        for check in data["validation"]:
            print(f"  {check['severity']}: {check['message']}")
        if data["reason"]:
            print(f"  refused: {data['reason']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_verify(arguments) -> int:
    payload = validate_solvers(arguments.adapters or None)

    def render(data):
        for kind in ("benchmarks", "identities", "limiting_cases"):
            group = data[kind]
            print(f"{kind}: {group['passed']}/{group['ran']} passed"
                  + (f", {group['skipped']} skipped" if group["skipped"] else ""))
            for row in group["results"]:
                name = (row.get("benchmark") or row.get("identity")
                        or row.get("case"))
                if not row.get("ran"):
                    print(f"  skip  {name}: {row.get('reason', '')}")
                elif row.get("ok"):
                    print(f"  ok    {name}")
                else:
                    print(f"  FAIL  {name}: {row.get('reason') or row}")
        geometry = data.get("geometry")
        if geometry:
            print(f"geometry: {geometry['passed']}/{geometry['total']} passed")
            for row in geometry["checks"]:
                mark = "ok  " if row["ok"] else "FAIL"
                print(f"  {mark}  {row['check']}: {row['detail']}")
        print()
        print("establishes: " + data["establishes"])
        print("does not establish: " + data["does_not_establish"])

    return _emit(payload, getattr(arguments, "json", False), render)


def command_report(arguments) -> int:
    design = _load(arguments.file)
    payload = EvidenceGraph(design).ingest_design().coverage()

    def render(data):
        print(f"{data['design']}  {data['design_sha256'][:16]}")
        print(f"  {data['satisfied']}/{data['total']} satisfied, "
              f"{data['violated']} violated, {data['unsupported']} unsupported, "
              f"{data['uncovered']} uncovered")
        for row in data["rows"]:
            print(f"  [{row['status']:11s}] {row['requirement']} "
                  f"({row['category']}, demands {row['demands']})")
            print(f"      {row['statement']}")
            if row["reason"]:
                print(f"      -> {row['reason']}")
        if data["stale"]:
            print("  stale evidence:")
            for row in data["stale"]:
                print(f"    - {row['reason']}")
        print(f"  {data['verdict']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_explain(arguments) -> int:
    design = _load(arguments.file)
    graph = EvidenceGraph(design).ingest_design()
    coverage = graph.coverage()
    row = next((r for r in coverage["rows"]
                if r["requirement"] == arguments.requirement), None)
    if row is None:
        print(f"no requirement named {arguments.requirement!r}; this design "
              f"states {[r['requirement'] for r in coverage['rows']]}",
              file=sys.stderr)
        return 2

    supporting = graph.supporting(arguments.requirement)
    payload = {
        "ok": row["status"] == "satisfied",
        "requirement": row,
        "evidence": [node.as_dict() for node in supporting],
        "assumptions": [
            graph.dependents_of_assumption(name)
            for node in supporting for name in node.under
        ],
        "next_step": _next_step(row),
    }

    def render(data):
        item = data["requirement"]
        print(f"{item['requirement']}: {item['status']}")
        print(f"  statement: {item['statement']}")
        print(f"  demands:   {item['demands']}   achieved: {item['achieved']}")
        if item["reason"]:
            print(f"  reason:    {item['reason']}")
        for node in data["evidence"]:
            print(f"  evidence {node['id']} ({node['assurance']}) "
                  f"from {node['source']}")
            if node["under"]:
                print(f"    under: {node['under']}")
            if node["value"] is not None:
                print(f"    value: {node['value']}")
        print(f"  next step: {data['next_step']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def _next_step(row: dict[str, Any]) -> str:
    if row["status"] == "satisfied":
        return "nothing; this requirement is met at the assurance it demanded"
    if row["status"] == "violated":
        return ("the evidence says the requirement does not hold — change the "
                "design or change the requirement; no amount of further "
                "verification will fix it")
    if row["status"] == "uncovered":
        return ("run a solver against it, or attach a test result; nothing has "
                "ever checked this")
    weak = [r for r in row["rejected"] if r["why"] == "too_weak"]
    if weak:
        return ("the evidence is real but too weak; re-run with a solver that "
                f"can reach {row['demands']!r}, or lower what the requirement "
                "demands and say why that is acceptable")
    stale = [r for r in row["rejected"] if r["why"] == "stale"]
    if stale:
        return ("an assumption moved since this evidence was produced; re-run "
                "the solver to re-cite the current revision")
    return "review the rejected evidence listed above"


def command_solve_system(arguments) -> int:
    """Solve the whole design from its elaborated equations."""

    from .system import solve_system

    design = _load(arguments.file)
    pinned = json.loads(arguments.pin) if arguments.pin else {}
    payload = solve_system(design, pinned=pinned)

    def render(data):
        if not data["ok"]:
            print(f"could not solve {data['design']}:")
            print(f"  {data['reason']}")
            if data.get("determinacy"):
                d = data["determinacy"]
                print(f"  {d['equations']} equation(s), {d['unknowns']} "
                      f"unknown(s)")
                for name in d.get("unconstrained", [])[:10]:
                    print(f"    unconstrained: {name}")
            return
        print(f"{data['design']}: solved in {data['iterations']} iteration(s), "
              f"residual {data['residual']:.2e}")
        for domain, table in sorted(data["by_domain"].items()):
            print(f"  {domain}:")
            for name, value in sorted(table.items()):
                print(f"    {name:34s} {value:+.6g}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_requirements(arguments) -> int:
    """Evaluate every requirement against the design."""

    from .checking import check_all
    from .system import solve_system

    design = _load(arguments.file)
    solution = None
    if not arguments.no_solve:
        pinned = json.loads(arguments.pin) if arguments.pin else {}
        try:
            solved = solve_system(design, pinned=pinned)
            solution = solved.get("solution")
        except FelError:
            solution = None
    payload = check_all(design, solution=solution, kind=arguments.kind)

    def render(data):
        print(f"{data['design']}  ({data['evaluated_as']} evaluation)")
        for row in data["rows"]:
            if row["status"] == "unevaluable":
                print(f"  [unevaluable] {row['requirement']}: "
                      f"{row.get('message', '')}")
                continue
            margin = row.get("margin")
            print(f"  [{row['status']:8s}] {row['requirement']}: "
                  f"{row['subject']} = {_number(row['subject_value'])} "
                  f"{row['operator']} {row['bound']}"
                  + (f"   margin {margin:+.1%}" if margin is not None else ""))
        print(f"  {data['verdict']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def _number(value) -> str:
    if isinstance(value, list):
        return f"[{value[0]:.6g}, {value[1]:.6g}]"
    return f"{value:.6g}"


def command_optimize(arguments) -> int:
    """Search the design's declared freedom against its own requirements."""

    from .optimize import optimize_design

    design = _load(arguments.file)
    pinned = json.loads(arguments.pin) if arguments.pin else {}
    payload = optimize_design(design, pinned=pinned,
                              iterations=arguments.iterations)

    def render(data):
        if not data["ok"]:
            print(f"no feasible design found: {data['reason']}")
            return
        print(f"{data['design']}: searched {len(data['variables'])} "
              f"variable(s), {data['evaluations']} evaluation(s)")
        for variable in data["variables"]:
            value = data["point"][variable["name"]]
            print(f"  {variable['name']:28s} {value:.6g} {variable['unit']}"
                  f"   (in [{variable['lower']:g}, {variable['upper']:g}])")
        for name, value in data["objectives"].items():
            print(f"  objective {name} = {value:.6g}")
        for constraint in data["active_constraints"]:
            print(f"  active: {constraint['constraint']} — "
                  f"{constraint['description']}")
            print(f"    {constraint['meaning']}")
        if data.get("warning"):
            print(f"  warning: {data['warning']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_emit(arguments) -> int:
    """Write a design back out as `.fel`, checking it round-trips."""

    from .emit import round_trip

    design = _load(arguments.file)
    payload = round_trip(design)
    if arguments.out and payload["ok"]:
        Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
        Path(arguments.out).write_text(payload["source"])
        payload["path"] = arguments.out

    def render(data):
        if not data["ok"]:
            print("the emitted source does not parse back to the same design:")
            for line in data.get("differences", [data.get("error", "")]):
                print(f"  {line}")
            return
        if data.get("path"):
            print(f"wrote {data['path']}  (sha256 {data['sha256'][:16]}, "
                  "round-trip verified)")
        else:
            print(data["source"])

    return _emit(payload, getattr(arguments, "json", False), render)


def command_compile_codesign(arguments) -> int:
    """Run a FEL-owned Franklin co-design request and ingest its evidence."""

    from .codesign import compile_program
    from .emit import write

    design = _load(arguments.file)
    _assembly, result, _graph = compile_program(design, arguments.program)
    payload = {"ok": bool(result["compiler_passed"]), **result}
    if arguments.out:
        persisted = write(design, arguments.out)
        payload["fel_source"] = persisted

    def render(data):
        verdict = "PASS" if data["compiler_passed"] else "INCOMPLETE"
        print(f"{data['program_id']}: {verdict} · {data['fidelity']}")
        print(f"  Franklin compiler: {'passed' if data['compiler_passed'] else 'blocked'}")
        print(f"  FEL coverage: {data['coverage']['verdict']}")
        print(f"  FEL releasable: {data['fel_releasable']}")
        if data.get("fel_source"):
            print(f"  wrote {data['fel_source']['path']} (round-trip verified)")
        print("  physical validation: false")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_store(arguments) -> int:
    """Save, load, list and diff persisted designs."""

    from .store import DesignStore

    store = DesignStore(root=arguments.root)

    if arguments.action == "save":
        design = _load(arguments.file)
        payload = store.save(design, note=arguments.note or "")
    elif arguments.action == "list":
        payload = {"ok": True, "designs": store.catalogue()}
    elif arguments.action == "history":
        payload = {"ok": True, **store.history(arguments.name)}
    else:  # show
        design = store.load(arguments.name, arguments.revision)
        payload = {"ok": True, "design": design.name,
                   "sha256": design.content_sha256(),
                   "source": __import__(
                       "physical_agent.fel.emit", fromlist=["emit_design"]
                   ).emit_design(design)}

    def render(data):
        if arguments.action == "save":
            print(f"saved {data['path']}  (sha256 {data['sha256'][:16]})")
            if not data["round_trip_ok"]:
                print(f"  {data['round_trip_warning']}")
        elif arguments.action == "list":
            for row in data["designs"]:
                print(f"  {row['name']:24s} {row['revisions']} revision(s)  "
                      f"latest {row['latest_sha256']}  {row['note']}")
        elif arguments.action == "history":
            for change in data["changes"]:
                print(f"  {change['from']} -> {change['to']}  "
                      f"{change['note']}")
                for line in change["diff"]:
                    print(f"    {line}")
        else:
            print(data["source"])

    return _emit(payload, getattr(arguments, "json", False), render)


def command_frames(arguments) -> int:
    """Frames, transforms, and what a coordinate change costs in accuracy."""

    from .geometry import FrameGraph

    design = _load(arguments.file)
    graph = FrameGraph.from_design(design)
    payload: dict[str, Any] = {"ok": True, "design": design.name,
                               **graph.as_dict()}
    if arguments.express:
        point = json.loads(arguments.express)
        payload["expressed"] = graph.express(
            tuple(point), source=arguments.source, target=arguments.target)

    def render(data):
        print(f"{data['design']}: {len(data['frames'])} frame(s)")
        for name in data["frames"]:
            print(f"  {name}")
        seen = set()
        for item in data["transforms"]:
            key = tuple(sorted((item["source"], item["target"])))
            if key in seen:
                continue  # each relationship is stored both ways round
            seen.add(key)
            translation = ", ".join(f"{v * 1000:.1f}" for v
                                    in item["translation_m"])
            print(f"  {item['source']} -> {item['target']}  [{translation}] mm"
                  + (f"  ±{item['translation_uncertainty_m'] * 1000:.2f} mm"
                     if item["translation_uncertainty_m"] else ""))
        expressed = data.get("expressed")
        if expressed:
            print(f"  point in {expressed['frame']}: "
                  + ", ".join(f"{v * 1000:.3f}" for v in expressed["point_m"])
                  + " mm")
            print(f"  via {' -> '.join(expressed['via'])}, "
                  f"±{expressed['position_uncertainty_m'] * 1000:.3f} mm")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_bridge(arguments) -> int:
    """The Franklin correspondence: assurance mapping and catalogue import."""

    from .bridge import import_franklin_catalogue, mapping_report

    if arguments.action == "mapping":
        payload = {"ok": True, **mapping_report()}

        def render(data):
            print("Franklin evidence status -> FEL assurance")
            for status, row in data["forward"].items():
                mark = "LOSSY" if row["lossy"] else "     "
                print(f"  {status:14s} -> {row['assurance']:11s} {mark}")
                print(f"      {row['note']}")
            print()
            print("FEL assurance -> Franklin status (never lossless)")
            for assurance, row in data["reverse"].items():
                if row["collapses_with"]:
                    print(f"  {assurance:11s} -> {row['status']:14s} "
                          f"collapses with {row['collapses_with']}")
            print()
            print(data["principle"])
    else:
        payload = {"ok": True, **import_franklin_catalogue(
            categories=arguments.categories or None)}

        def render(data):
            print(f"imported {len(data['imported'])} part(s); "
                  f"{len(data['skipped'])} skipped; "
                  f"the FEL catalogue now holds {data['total']}")
            from collections import Counter
            for category, count in Counter(
                    row["category"] for row in data["imported"]).most_common():
                print(f"  {category:16s} {count}")
            print(f"  {data['note']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_library(arguments) -> int:
    stdlib._load_all()
    if arguments.search:
        payload = {"ok": True, "results": stdlib.search(arguments.search)}

        def render(data):
            for item in data["results"]:
                print(f"{item['name']}  [{item['max_assurance']}]")
                print(f"  {item['summary']}")
                for condition in item["conditions"]:
                    print(f"  - {condition['name']} ({condition['severity']}): "
                          f"{condition['message']}")
        return _emit(payload, getattr(arguments, "json", False), render)

    payload = {
        "ok": True,
        "libraries": [library.as_dict() for library in
                      sorted(stdlib.LIBRARIES.values(), key=lambda x: x.name)],
        "adapters": list_adapters(),
        "catalog": sorted(CATALOG),
    }

    def render(data):
        for library in data["libraries"]:
            print(f"{library['name']}  "
                  f"{len(library['relations'])} relations, "
                  f"{len(library['components'])} components"
                  + (f", {len(library['materials'])} materials"
                     if library["materials"] else ""))
            print(f"  {library['summary']}")
        print()
        print("adapters:")
        for adapter in data["adapters"]:
            state = "" if adapter["available"] else \
                f"  UNAVAILABLE: {adapter['unavailable_reason']}"
            print(f"  {adapter['name']:14s} ceiling {adapter['max_assurance']}"
                  f"{state}")
        print()
        print("catalogue: " + ", ".join(data["catalog"]))

    return _emit(payload, getattr(arguments, "json", False), render)


def command_part(arguments) -> int:
    item = entry(arguments.part_number)
    payload = {"ok": True, "part": item.as_dict(),
               "audit": item.audit(arguments.assurance)}

    def render(data):
        part = data["part"]
        print(f"{part['part_number']}  ({part['manufacturer']}, "
              f"{part['category']})")
        print(f"  datasheet {part['datasheet']} rev {part['revision']}")
        for domain, table in part["models"].items():
            print(f"  {domain}:")
            for name, spec in table.items():
                print(f"    {name:28s} {spec['nominal']:<12g} {spec['unit']:10s}"
                      f" {spec['source']} -> {spec['assurance']}")
        print("  limits:")
        for limit in part["limits"]:
            print(f"    {limit['quantity']:22s} "
                  f"{limit['minimum']} .. {limit['maximum']} {limit['unit']}"
                  f"  ({limit['consequence']})")
        audit = data["audit"]
        print(f"  audit for {audit['for_assurance']!r}: {audit['verdict']}")
        for row in audit["inadequate"]:
            print(f"    {row['domain']}.{row['parameter']}: {row['remedy']}")

    return _emit(payload, getattr(arguments, "json", False), render)


def command_benchmark(arguments) -> int:
    from .applications import acoustoelectric, motor_drive

    which = arguments.which
    if which == "motor":
        payload = motor_drive.run()
        payload["ok"] = payload["coverage"]["ok"]
    else:
        payload = acoustoelectric.analyse()

    def render(data):
        if which == "motor":
            print("motor + gearbox benchmark")
            for key, value in data["computed"].items():
                print(f"  {key:32s} {value:.6g}")
            print(f"  composition: {data['composition']['verdict']}")
            print(f"  coverage:    {data['coverage']['verdict']}")
            for row in data["coverage"]["rows"]:
                print(f"    [{row['status']:11s}] {row['requirement']}")
        else:
            print("acoustoelectric benchmark")
            for key, value in data["field"].items():
                print(f"  {key:26s} {value:.6g}")
            for check in data["checks"]:
                print(f"  [{check['status']:11s}] {check['name']} "
                      f"({check['assurance']})")

    return _emit(payload, getattr(arguments, "json", False), render)


# --------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    # `--json` lives on a parent parser so it works on either side of the
    # subcommand. Accepting it only before the subcommand is the argparse
    # default and reliably confuses everyone who tries the natural order.
    # SUPPRESS matters: with a plain default the subparser parses second and
    # writes its own False over a True set before the subcommand, so
    # `fel --json library` would silently emit human text.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true",
                        default=argparse.SUPPRESS,
                        help="emit machine-readable JSON")

    parser = argparse.ArgumentParser(
        prog="fel", description="The Formal Engineering Language toolchain.",
        parents=[common])
    subparsers = parser.add_subparsers(dest="command", required=True,
                                       parser_class=lambda **kwargs:
                                       argparse.ArgumentParser(
                                           parents=[common], **kwargs))

    check = subparsers.add_parser("check", help="elaborate and check a design")
    check.add_argument("file")
    check.set_defaults(handler=command_check)

    build = subparsers.add_parser("build", help="emit Lean proof obligations")
    build.add_argument("file")
    build.add_argument("--out", help="write the Lean file here")
    build.set_defaults(handler=command_build)

    solve = subparsers.add_parser("solve", help="run one solver adapter")
    solve.add_argument("adapter")
    solve.add_argument("quantity")
    solve.add_argument("--file", help="design file, when the solver needs one")
    solve.add_argument("--options", help="adapter options as JSON")
    solve.set_defaults(handler=command_solve)

    verify = subparsers.add_parser(
        "verify", help="run solver validation benchmarks and identities")
    verify.add_argument("adapters", nargs="*")
    verify.set_defaults(handler=command_verify)

    report = subparsers.add_parser("report", help="requirement coverage")
    report.add_argument("file")
    report.set_defaults(handler=command_report)

    explain = subparsers.add_parser(
        "explain", help="why a requirement is not satisfied")
    explain.add_argument("file")
    explain.add_argument("requirement")
    explain.set_defaults(handler=command_explain)

    system = subparsers.add_parser(
        "system", help="solve the whole design from its equations")
    system.add_argument("file")
    system.add_argument("--pin", help='values to fix, e.g. \'{"v1.n.voltage":0}\'')
    system.set_defaults(handler=command_solve_system)

    requirements = subparsers.add_parser(
        "requirements", help="evaluate every requirement against the design")
    requirements.add_argument("file")
    requirements.add_argument("--pin")
    requirements.add_argument("--kind", default="nominal",
                              choices=["nominal", "interval"],
                              help="interval gives a worst-case bound")
    requirements.add_argument("--no-solve", action="store_true",
                              help="skip the system solve")
    requirements.set_defaults(handler=command_requirements)

    optimize = subparsers.add_parser(
        "optimize", help="search the design's declared freedom")
    optimize.add_argument("file")
    optimize.add_argument("--pin")
    optimize.add_argument("--iterations", type=int, default=2000)
    optimize.set_defaults(handler=command_optimize)

    emit = subparsers.add_parser("emit", help="write a design back as .fel")
    emit.add_argument("file")
    emit.add_argument("--out")
    emit.set_defaults(handler=command_emit)

    compile_codesign = subparsers.add_parser(
        "compile", help="run an embedded Franklin physical co-design program")
    compile_codesign.add_argument("file")
    compile_codesign.add_argument("--program", default="",
                                 help="compiler program identifier when more than one is present")
    compile_codesign.add_argument("--out",
                                 help="write the updated FEL source after ingesting evidence")
    compile_codesign.set_defaults(handler=command_compile_codesign)

    store = subparsers.add_parser("store", help="persist and version designs")
    store.add_argument("action", choices=["save", "list", "history", "show"])
    store.add_argument("file", nargs="?")
    store.add_argument("--name")
    store.add_argument("--revision", default="latest")
    store.add_argument("--note")
    store.add_argument("--root", default="designs/fel/store")
    store.set_defaults(handler=command_store)

    frames = subparsers.add_parser(
        "frames", help="frames, transforms, and coordinate changes")
    frames.add_argument("file")
    frames.add_argument("--express", help="a point as JSON, e.g. [0,0,0]")
    frames.add_argument("--source", default="world")
    frames.add_argument("--target", default="world")
    frames.set_defaults(handler=command_frames)

    bridge = subparsers.add_parser(
        "bridge", help="the Franklin correspondence")
    bridge.add_argument("action", choices=["mapping", "import-catalogue"])
    bridge.add_argument("--categories", nargs="*")
    bridge.set_defaults(handler=command_bridge)

    library = subparsers.add_parser("library", help="what the library provides")
    library.add_argument("--search", help="find relations by name or summary")
    library.set_defaults(handler=command_library)

    part = subparsers.add_parser("part", help="a catalogue entry, and its audit")
    part.add_argument("part_number")
    part.add_argument("--assurance", default="bounded")
    part.set_defaults(handler=command_part)

    benchmark = subparsers.add_parser("benchmark", help="run a worked example")
    benchmark.add_argument("which", choices=["motor", "acoustoelectric"],
                           default="motor", nargs="?")
    benchmark.set_defaults(handler=command_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except FelSyntaxError as error:
        print(str(error), file=sys.stderr)
        return 2
    except FelError as error:
        print(f"fel: {error}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"fel: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
