"""Structured command-line interface for deterministic local workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from physical_agent.core import RecordLoadError
from physical_agent.safety import SafetyViolation
from physical_agent.task.fixtures import FIXTURES as TASK_FIXTURES
from physical_agent.workflow import EngineeringWorkflow, WorkflowError


class CliUsageError(ValueError):
    """Raised instead of argparse's unstructured stderr exit."""


class StructuredArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CliUsageError(message)


def _add_aerial_requirement_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--payload-kg", type=float, default=0.5)
    parser.add_argument("--endurance-min", type=float, default=10.0)
    parser.add_argument("--wind-m-s", type=float, default=8.0)
    parser.add_argument("--rotors", type=int, choices=[4, 6, 8], default=4)
    parser.add_argument("--minimum-thrust-to-weight", type=float, default=2.0)
    parser.add_argument("--target-altitude-m", type=float, default=2.0)
    parser.add_argument("--frame-mass-kg", type=float)
    parser.add_argument("--battery", dest="battery_part_number")
    parser.add_argument("--motor", dest="motor_part_number")
    parser.add_argument("--esc", dest="esc_part_number")
    parser.add_argument("--propeller", dest="propeller_part_number")


def build_parser() -> argparse.ArgumentParser:
    parser = StructuredArgumentParser(
        prog="pa",
        description="Deterministic physical-engineering benchmark workflow",
    )
    parser.add_argument("--config", type=Path, help="local safety/configuration YAML")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="workspace containing configs, benchmarks, artifacts, and runs",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser(
        "validate-component", help="validate one grounded component record"
    )
    validate.add_argument("component", type=Path)
    validate.add_argument("--output", type=Path)

    scene = commands.add_parser(
        "build-scene", help="build a deterministic full analytic AABB scene"
    )
    scene.add_argument("scenario", type=Path)
    scene.add_argument("--output", type=Path)

    plan = commands.add_parser("plan", help="write an unverified initial candidate")
    plan.add_argument("goal_or_scenario", type=Path)

    run_task = commands.add_parser(
        "run-task",
        help="run the MuJoCo block-move loop: plan, execute, judge, revise",
    )
    run_task.add_argument(
        "--fixture",
        default="nominal",
        choices=sorted(TASK_FIXTURES),
        help="named scenario, including the seeded failure fixtures",
    )
    run_task.add_argument("--seed", type=int, help="override the fixture seed")
    run_task.add_argument("--max-revisions", type=int, default=2)
    run_task.add_argument(
        "--output", type=Path, help="session directory (default: runs/<session_id>)"
    )

    run_fab = commands.add_parser(
        "run-fab-ready",
        help=(
            "task-shaped Part-0 loop: goal → propose → judge fab_ready → "
            "revise typed causes → re-judge (not physical_validation)"
        ),
    )
    run_fab.add_argument("goal", help="engineering goal / brief text")
    run_fab.add_argument("--seed", type=int, default=0)
    run_fab.add_argument("--max-fab-revisions", type=int, default=3)
    run_fab.add_argument("--max-revisions", type=int, default=1)
    run_fab.add_argument("--height-m", type=float, default=None)
    run_fab.add_argument("--body-plan", type=str, default=None)
    run_fab.add_argument("--domain-hint", type=str, default=None)
    run_fab.add_argument(
        "--output",
        type=Path,
        help="workspace directory (default: <workspace>/runs/fab_ready_loop)",
    )

    sim_episode = commands.add_parser(
        "sim-episode",
        help="run one typed morphology-neutral simulator episode",
    )
    sim_episode.add_argument(
        "--fixture",
        default="nominal",
        choices=sorted(TASK_FIXTURES),
        help="block-move fixture used to build the physical-system contract",
    )
    sim_episode.add_argument("--seed", type=int, help="override the fixture seed")

    control = commands.add_parser(
        "control-train",
        help="train and evaluate a compact liquid controller for a robot skill",
    )
    control.add_argument("--robot", default="two_joint_finger_v1", help="robot model id")
    control.add_argument("--skill", default="finger_press", help="skill id")
    control.add_argument("--seed", type=int, default=0)
    control.add_argument("--horizon", type=int, default=60)
    control.add_argument("--hidden", type=int, default=16, help="CfC hidden units")

    solver_cmd = commands.add_parser(
        "solver-episode",
        help="run a generate-check-evaluate Franklin Solver episode from a contract JSON",
    )
    solver_cmd.add_argument("contract", type=Path, help="typed SolverContract JSON")

    parts = commands.add_parser(
        "parts-list",
        help="derive a buildable bill of materials from the simulated gantry",
    )
    parts.add_argument("--format", choices=["json", "markdown"], default="json")
    parts.add_argument("--output", type=Path, help="write the list to a file")

    design_studio = commands.add_parser(
        "design-studio",
        help="serve the local design workspace (catalogue, rules, build guides)",
    )
    design_studio.add_argument("--port", type=int, default=8788)
    design_studio.add_argument(
        "--host",
        default=None,
        help="bind address (default FRANKLIN_STUDIO_BIND or 127.0.0.1)",
    )
    design_studio.add_argument("--no-browser", action="store_true")
    design_studio.add_argument(
        "--once", action="store_true", help="start, print the URL, and return"
    )
    design_studio.add_argument(
        "--document",
        type=Path,
        default=None,
        help="open a saved design document (JSON under designs/)",
    )
    design_studio.add_argument(
        "--sample",
        default=None,
        help="open a built-in sample by name instead of the library demo",
    )
    design_studio.add_argument(
        "--empty",
        action="store_true",
        help="start blank instead of auto-loading the library linear-axis demo",
    )

    analyse_cmd = commands.add_parser(
        "analyse",
        help="run interference, stability, deflection and access checks",
    )
    analyse_cmd.add_argument("sample")
    analyse_cmd.add_argument("--load-kg", type=float, default=30.0)

    sim_cmd = commands.add_parser(
        "sim-assembly",
        help="compile a design to MJCF and physically test it in MuJoCo",
    )
    sim_cmd.add_argument("sample")
    sim_cmd.add_argument("--push-n", type=float, default=0.0)
    sim_cmd.add_argument("--payload-kg", type=float, default=0.0)

    fab_cmd = commands.add_parser(
        "fabricate",
        help="write the cut list, per-part STLs, and hole schedule",
    )
    fab_cmd.add_argument("sample")
    fab_cmd.add_argument("--output", type=Path, default=Path("artifacts/fab"))

    guide_cmd = commands.add_parser(
        "build-guide", help="write the ordered build guide for a design"
    )
    guide_cmd.add_argument("sample")
    guide_cmd.add_argument("--output", type=Path)

    shop_cmd = commands.add_parser(
        "shopping-list",
        help="write what to type into McMaster/MISUMI for a design (no prices)",
    )
    shop_cmd.add_argument("sample")
    shop_cmd.add_argument("--output", type=Path)

    thumbs_cmd = commands.add_parser(
        "generate-thumbs",
        help="rasterise offline isometric previews for the catalogue and Library",
    )
    thumbs_cmd.add_argument(
        "--designs",
        type=Path,
        default=None,
        help="directory of library_*.json documents (default: ./designs)",
    )

    commands.add_parser(
        "hdl-lint",
        help="lint the SystemVerilog control tree (no simulator required)",
    )
    hdl_vec = commands.add_parser(
        "hdl-vectors",
        help="export task-loop stimulus vectors for the HDL co-model",
    )
    hdl_vec.add_argument(
        "--out",
        type=Path,
        default=Path("hdl/franklin_ctrl/build/vectors"),
    )
    commands.add_parser(
        "hdl-sim",
        help="run franklin_ctrl TB via Verilator Docker (make sim-docker)",
    )

    sweep_cmd = commands.add_parser(
        "sweep", help="sweep one design parameter and report the feasible range"
    )
    sweep_cmd.add_argument("sample", choices=["desk", "chair"])
    sweep_cmd.add_argument("--parameter", default="width_m")
    sweep_cmd.add_argument("--start", type=float, required=True)
    sweep_cmd.add_argument("--stop", type=float, required=True)
    sweep_cmd.add_argument("--steps", type=int, default=5)

    commands.add_parser(
        "catalogue",
        help="list the standard-parts catalogue and its designations",
    )

    drone_cmd = commands.add_parser(
        "design-drone",
        help=(
            "select grounded propulsion, size a multirotor, run an analytical "
            "wind sweep, and execute a seeded 6-DoF flight test"
        ),
    )
    _add_aerial_requirement_arguments(drone_cmd)
    drone_cmd.add_argument("--seed", type=int, default=42)
    drone_cmd.add_argument("--flight-duration-s", type=float, default=12.0)
    drone_cmd.add_argument("--gust-m-s", type=float, default=0.8)
    drone_cmd.add_argument(
        "--output",
        type=Path,
        help="write the reports, assembly meshes, trace, and hash manifest",
    )
    drone_cmd.add_argument(
        "--include-trace",
        action="store_true",
        help="include the decimated flight trace in stdout JSON",
    )

    nibi_cmd = commands.add_parser(
        "brain-interface",
        help=(
            "author a non-invasive wearable brain interface: layout search "
            "over declared couplings, rank spatial/safety/temporal/cost, "
            "compile a headset assembly"
        ),
    )
    nibi_cmd.add_argument(
        "--wearable",
        dest="wearable_required",
        action="store_true",
        default=True,
        help="require a wearable envelope (default)",
    )
    nibi_cmd.add_argument(
        "--allow-installation",
        dest="wearable_required",
        action="store_false",
        help="allow shielded rooms and scanners",
    )
    nibi_cmd.add_argument("--max-cost-usd", type=float, default=None)
    nibi_cmd.add_argument("--max-envelope-m3", type=float, default=None)
    nibi_cmd.add_argument(
        "--no-hybrids",
        dest="allow_hybrids",
        action="store_false",
        default=True,
    )
    nibi_cmd.add_argument(
        "--no-hemodynamic",
        dest="allow_hemodynamic_proxy",
        action="store_false",
        default=True,
        help="exclude fNIRS/fMRI/TCD haemodynamic or vascular proxies",
    )
    nibi_cmd.add_argument("--weight-spatial", type=float, default=0.30)
    nibi_cmd.add_argument("--weight-safety", type=float, default=0.30)
    nibi_cmd.add_argument("--weight-temporal", type=float, default=0.20)
    nibi_cmd.add_argument("--weight-cost", type=float, default=0.20)
    nibi_cmd.add_argument("--seed", type=int, default=0)
    nibi_cmd.add_argument(
        "--no-assembly",
        dest="compile_assembly",
        action="store_false",
        default=True,
        help="skip compiling the winning headset solids",
    )

    neuro_cmd = commands.add_parser(
        "neuro-brain",
        help=(
            "simulate a whole-brain neural field and observe EEG, ECoG, and "
            "BOLD (synthetic; not physical_validation)"
        ),
    )
    neuro_cmd.add_argument(
        "--geometry",
        choices=["network", "cortical_sheet", "hybrid"],
        default="network",
        help="network is the whole-brain default; cortical_sheet is an option",
    )
    neuro_cmd.add_argument("--duration-s", type=float, default=6.0)
    neuro_cmd.add_argument("--seed", type=int, default=0)

    ladder_cmd = commands.add_parser(
        "neuro-field-ladder",
        help=(
            "run the 3D brain-field prediction ladder (synthetic PDEs → "
            "fMRI control → later stages; not a complete brain model)"
        ),
    )
    ladder_cmd.add_argument(
        "--stage",
        default=None,
        help="run one stage 1..16, m1 (identifiability), or m2 (timescales)",
    )
    ladder_cmd.add_argument(
        "--through",
        type=int,
        default=None,
        help="run stages 1..N (3 = first paper; 8 = predictive field; 16 = cognition bridge)",
    )
    ladder_cmd.add_argument("--seed", type=int, default=0)
    ladder_cmd.add_argument("--n", type=int, default=10, help="voxel grid edge length")

    fbfm_cmd = commands.add_parser(
        "neuro-fbfm",
        help=(
            "run MBFM experiments 0–6 (synthetic hierarchy; "
            "not physical_validation)"
        ),
    )
    fbfm_cmd.add_argument(
        "--experiment",
        default="0",
        help="experiment id 0–6, or all",
    )
    fbfm_cmd.add_argument("--seed", type=int, default=0)
    fbfm_cmd.add_argument("--n", type=int, default=8, help="cube edge length")

    a1_cmd = commands.add_parser(
        "neuro-a1",
        help=(
            "A1 corpus: OpenNeuro download → standardized tensors → "
            "ridge encoding (not physical_validation)"
        ),
    )
    a1_cmd.add_argument(
        "action",
        nargs="?",
        default="catalog",
        choices=["catalog", "download", "preprocess", "train", "joint", "phase1", "one", "drop-raw", "status"],
    )
    a1_cmd.add_argument("--dataset", default=None, help="OpenNeuro id, e.g. ds004993")
    a1_cmd.add_argument("--phase", type=int, default=1, help="1=core A1, 2=more fMRI, 3=OOD EEG/MEG")
    a1_cmd.add_argument(
        "--workspace",
        default=None,
        help="data workspace (or set A1_WORKSPACE)",
    )

    interface_cmd = commands.add_parser(
        "interface-search",
        help=(
            "transducer search: couplings → models → SNR "
            "(not a medical device; not physical_validation)"
        ),
    )
    interface_cmd.add_argument(
        "action",
        nargs="?",
        default="analyze",
        choices=["catalogue", "analyze", "search"],
        help="catalogue table, one coupling, or a small AE grid",
    )
    interface_cmd.add_argument("--mechanism", default="acoustoelectric")
    interface_cmd.add_argument(
        "--mode",
        default="neural_passive",
        choices=["neural_passive", "injected_current"],
        help="neural_passive is the BCI hypothesis; injected_current is AET",
    )
    interface_cmd.add_argument("--frequency-hz", type=float, default=5e5)
    interface_cmd.add_argument("--aperture-m", type=float, default=0.05)
    interface_cmd.add_argument("--focal-depth-m", type=float, default=0.03)
    interface_cmd.add_argument("--p-water-pa", type=float, default=1e6)
    interface_cmd.add_argument("--duty-cycle", type=float, default=0.01)
    interface_cmd.add_argument(
        "--effect",
        default=None,
        help="optoelectronic: opm, pockels, faraday, photoacoustic, acoustooptic",
    )
    interface_cmd.add_argument("--material", default=None)
    interface_cmd.add_argument("--length-m", type=float, default=0.01)
    interface_cmd.add_argument("--finesse", type=float, default=1.0)
    interface_cmd.add_argument("--optical-power-w", type=float, default=1e-3)

    discover_cmd = commands.add_parser(
        "discover",
        help="discover ODE/PDE equations from data or synthetic benchmarks",
    )
    discover_cmd.add_argument(
        "--benchmark",
        default="oscillator",
        help=(
            "synthetic system, all (v0.1 gate), failure-ladder, "
            "latent-gap, or a1_driven"
        ),
    )
    discover_cmd.add_argument(
        "--backend",
        default="sparse_library",
        help="search backend (sparse_library, evolutionary, beam, ...)",
    )
    discover_cmd.add_argument("--seed", type=int, default=0)
    discover_cmd.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="CSV with a t column and one column per state",
    )
    discover_cmd.add_argument(
        "--continuous",
        nargs="?",
        const="-",
        metavar="EXPERIMENT_YAML",
        help="worker loop over benchmarks; optional YAML job list",
    )
    discover_cmd.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="directory for continuous-mode JSON artifacts",
    )

    rcd_cmd = commands.add_parser(
        "rcd",
        help="relational causal density motif learner (spec v0.1, not a world model)",
    )
    rcd_cmd.add_argument(
        "--benchmark",
        default="all",
        help="latent, hierarchy, transfer, or all",
    )
    rcd_cmd.add_argument("--csv", type=Path, default=None, help="numeric table to relationalize")
    rcd_cmd.add_argument("--seed", type=int, default=0)
    rcd_cmd.add_argument("--bins", type=int, default=7, help="value quantization bins")

    solver_cmd = commands.add_parser(
        "problem-solver",
        help=(
            "run the goal-directed working-memory problem solver "
            "(MVP fixture: ball-color)"
        ),
    )
    solver_cmd.add_argument("--fixture", default="ball-color", choices=["ball-color"])
    solver_cmd.add_argument("--max-candidate-states", type=int, default=16)
    solver_cmd.add_argument("--max-search-depth", type=int, default=6)
    solver_cmd.add_argument("--max-branching-factor", type=int, default=8)
    solver_cmd.add_argument("--seed", type=int, default=0)

    assemble_cmd = commands.add_parser(
        "assemble",
        help="build a sample assembly and render it to a solid viewer",
    )
    assemble_cmd.add_argument("sample", help="sample assembly name")
    assemble_cmd.add_argument("--output", type=Path, default=Path("artifacts/assemblies"))

    urdf_cmd = commands.add_parser(
        "export-urdf",
        help="write estimated URDF of a sample assembly (AABB collision; not ROS runtime)",
    )
    urdf_cmd.add_argument("sample", help="sample assembly name")
    urdf_cmd.add_argument("--output", type=Path, default=None)
    urdf_cmd.add_argument(
        "--xacro",
        action="store_true",
        help="also write a xacro wrapper (not a ROS package)",
    )

    commands.add_parser(
        "capabilities",
        help="print the typed tool catalogue a planner may emit",
    )

    robot_suff = commands.add_parser(
        "robot-design-sufficiency",
        help=(
            "honesty inventory: PhysIDE vs designing a robot end-to-end "
            "(verdict is false; missing stays missing)"
        ),
    )
    robot_suff.add_argument(
        "--domain",
        help="filter: systems, cad, catalogue, structure, mechanisms, …",
    )
    robot_suff.add_argument(
        "--class",
        dest="gap_class",
        choices=("absent", "named_missing", "present_not_dor", "refused"),
        help="filter by gap class",
    )
    robot_suff.add_argument(
        "--assess",
        action="store_true",
        help="short verdict only (no per-item list)",
    )

    verify = commands.add_parser(
        "verify", help="detect the blocked fastener and verify one bounded repair"
    )
    verify.add_argument("candidate", type=Path)

    simulate = commands.add_parser(
        "simulate", help="replay a verified procedure into labeled episodes"
    )
    simulate.add_argument("procedure", type=Path)
    simulate.add_argument("--episodes", type=int, required=True)

    dataset = commands.add_parser(
        "export-dataset", help="export verified episodes and a hash manifest"
    )
    dataset.add_argument("run")
    dataset.add_argument("--format", choices=["internal", "lerobot"], required=True)

    tutorial = commands.add_parser(
        "render-tutorial", help="render trace-derived Markdown and offline HTML"
    )
    tutorial.add_argument("run")
    tutorial.add_argument(
        "--mode",
        choices=["beginner", "expert", "repair", "robot"],
        required=True,
    )

    viewer = commands.add_parser("render-view", help="render the offline Franklin Review WebGL app")
    viewer.add_argument("run")

    review = commands.add_parser(
        "review",
        help="render and serve the Franklin Review app for a completed run",
    )
    review.add_argument("run")
    review.add_argument("--port", type=int, default=8766)
    review.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open a browser window",
    )
    review.add_argument(
        "--once",
        action="store_true",
        help="start a background server, print the URL, and return",
    )

    design = commands.add_parser(
        "design",
        help="run a generative design session (propose → verify → repair)",
    )
    design.add_argument("goal", type=Path)

    studio = commands.add_parser(
        "studio",
        help="launch the interactive Franklin PIDE (local web app)",
    )
    studio.add_argument("--port", type=int, default=8787)
    studio.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open a browser window",
    )
    studio.add_argument(
        "--foreground",
        action="store_true",
        help="keep the terminal attached (default: detach so the URL stays up)",
    )

    mcp_call = commands.add_parser(
        "mcp-call",
        help="call MCP tools from the shell (JSON list, or a file, or '-')",
    )
    mcp_call.add_argument("script")
    mcp_call.add_argument("--workspace", default=".")
    mcp_call.add_argument("--quiet", action="store_true", help="print only the final result")

    package = commands.add_parser(
        "export-build-package", help="export the verified, hashed build package"
    )
    package.add_argument("run")

    dev_pkg = commands.add_parser(
        "device-package",
        help="export, validate, import, or fork whole-device packages (.fdev.zip)",
    )
    dev_sub = dev_pkg.add_subparsers(dest="device_package_action", required=True)

    dp_export = dev_sub.add_parser("export", help="export a design or shop package to .fdev.zip")
    dp_export.add_argument("source", type=Path, help="design directory, verified-shop-package dir, document JSON, or extracted .fdev.zip dir")
    dp_export.add_argument("--output", required=True, type=Path, help="destination .fdev.zip file")
    dp_export.add_argument("--package-id", default=None)
    dp_export.add_argument("--title", default=None)
    dp_export.add_argument("--description", default=None)
    dp_export.add_argument("--version", default="0.1.0")
    dp_export.add_argument("--author-name", default=None)
    dp_export.add_argument("--author-org", default=None)
    dp_export.add_argument("--license-hw", default=None)
    dp_export.add_argument("--license-sw", default=None)
    dp_export.add_argument("--license-docs", default=None)
    dp_export.add_argument("--tags", default="", help="comma-separated tags")
    dp_export.add_argument("--note", default=None)

    dp_validate = dev_sub.add_parser("validate", help="validate hashes, schema, OKH, and evidence invariants")
    dp_validate.add_argument("package", type=Path, help="path to .fdev.zip archive")

    dp_import = dev_sub.add_parser("import", help="import .fdev.zip, rerun checks, and diff vs recorded evidence")
    dp_import.add_argument("package", type=Path, help="path to .fdev.zip archive")
    dp_import.add_argument("--extract-dir", type=Path, default=None)
    dp_import.add_argument("--skip-checks", action="store_true")

    dp_fork = dev_sub.add_parser("fork", help="fork .fdev.zip with new identity, parent digest, and evidence history")
    dp_fork.add_argument("source", type=Path, help="source .fdev.zip archive")
    dp_fork.add_argument("--output", required=True, type=Path, help="forked .fdev.zip archive path")
    dp_fork.add_argument("--package-id", required=True, help="new package_id for fork")
    dp_fork.add_argument("--version", default="0.1.0")
    dp_fork.add_argument("--title", default=None)
    dp_fork.add_argument("--author-name", default=None)
    dp_fork.add_argument("--note", default="Forked device package")
    dp_fork.add_argument("--license-hw", default=None)
    dp_fork.add_argument("--license-sw", default=None)
    dp_fork.add_argument("--license-docs", default=None)

    report = commands.add_parser("report", help="write structured JSON and Markdown reports")
    report.add_argument("run")

    benchmark = commands.add_parser(
        "benchmark", help="run the complete printer-axis vertical slice"
    )
    benchmark.add_argument("scenario", type=Path)
    benchmark.add_argument("--episodes", type=int, default=12)
    benchmark.add_argument("--format", choices=["internal", "lerobot"], default="internal")
    benchmark.add_argument(
        "--mode",
        choices=["beginner", "expert", "repair", "robot"],
        default="beginner",
    )
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    workflow = EngineeringWorkflow(
        config_path=args.config,
        workspace_root=args.workspace,
    )
    if args.command == "validate-component":
        return workflow.validate_component(args.component, output_path=args.output)
    if args.command == "build-scene":
        return workflow.build_scene(args.scenario, output_dir=args.output)
    if args.command == "plan":
        return workflow.plan(args.goal_or_scenario)
    if args.command == "capabilities":
        from physical_agent.task.capabilities import capability_catalogue

        return {
            "status": "pass",
            "tools": capability_catalogue(),
            "fixtures": [item.as_dict() for item in TASK_FIXTURES.values()],
        }
    if args.command == "robot-design-sufficiency":
        from physical_agent.hardware.robot_design_sufficiency import (
            assess_robot_design_sufficiency,
            robot_design_sufficiency_report,
        )

        if args.assess:
            payload = assess_robot_design_sufficiency()
        else:
            payload = robot_design_sufficiency_report(
                domain=args.domain,
                gap_class=args.gap_class,
            )
        payload["status"] = "pass"
        payload["human_review_status"] = "required"
        return payload
    if args.command == "mcp-call":
        import sys

        from physical_agent.mcp_client import call_tools

        text = sys.stdin.read() if args.script == "-" else args.script
        candidate = text.strip()
        if not candidate.startswith(("[", "{")):
            try:
                if Path(candidate).is_file():
                    text = Path(candidate).read_text(encoding="utf-8")
            except OSError:
                pass
        calls = json.loads(text)
        if isinstance(calls, dict):
            calls = [calls]
        results = call_tools(calls, workspace=args.workspace)
        return {
            "status": "pass",
            "call_count": len(results),
            "results": [results[-1]] if args.quiet else results,
        }
    if args.command == "run-task":
        return _run_task(args)
    if args.command == "run-fab-ready":
        return _run_fab_ready(args)
    if args.command == "sim-episode":
        return _run_sim_episode(args)
    if args.command == "control-train":
        from physical_agent.hardware.control_system import train_finger_controller

        return train_finger_controller(
            robot_id=args.robot,
            skill_id=args.skill,
            seed=args.seed,
            horizon=args.horizon,
            hidden_units=args.hidden,
            workspace=args.workspace,
        )
    if args.command == "solver-episode":
        import json as _json
        from pathlib import Path as _Path
        from physical_agent.hardware.franklin_solver import run_solver_episode

        contract = _json.loads(_Path(args.contract).read_text(encoding="utf-8"))
        return run_solver_episode(contract=contract, workspace=args.workspace)
    if args.command == "parts-list":
        return _parts_list(args)
    if args.command == "catalogue":
        from physical_agent.hardware import catalogue_index
        from physical_agent.hardware.grounded_catalogue import (
            grounded_inventory_summary,
        )
        from physical_agent.hardware.printed import PRINTED_PARTS

        return {
            "status": "pass",
            "catalogue": catalogue_index(workspace=args.workspace),
            "printed_generators": sorted(PRINTED_PARTS),
            "grounded_inventory": grounded_inventory_summary(args.workspace),
            "sourcing_note": (
                "standard designations only; catalogue_examples cite "
                "components/printer_axis inventory matches without asserting "
                "vendor, price, or availability"
            ),
        }
    if args.command == "design-drone":
        return _design_drone(args)
    if args.command == "brain-interface":
        return _brain_interface(args)
    if args.command == "neuro-brain":
        return _neuro_brain(args)
    if args.command == "neuro-field-ladder":
        return _neuro_field_ladder(args)
    if args.command == "neuro-fbfm":
        return _neuro_fbfm(args)
    if args.command == "neuro-a1":
        return _neuro_a1(args)
    if args.command == "interface-search":
        return _interface_search(args)
    if args.command == "discover":
        return _discover(args)
    if args.command == "rcd":
        return _rcd(args)
    if args.command == "problem-solver":
        return _problem_solver(args)
    if args.command == "assemble":
        return _assemble(args)
    if args.command == "export-urdf":
        return _export_urdf(args)
    if args.command == "design-studio":
        from physical_agent.hardware.app import run_studio as run_design_studio

        return run_design_studio(
            args.workspace,
            port=args.port,
            host=args.host,
            open_browser=not args.no_browser,
            block=not args.once,
            sample=args.sample,
            document=args.document,
            empty=args.empty,
        )
    if args.command == "analyse":
        return _analyse(args)
    if args.command == "sim-assembly":
        return _sim_assembly(args)
    if args.command == "build-guide":
        return _build_guide(args)
    if args.command == "shopping-list":
        return _shopping_list(args)
    if args.command == "generate-thumbs":
        from physical_agent.hardware.thumbnails import generate_all

        return generate_all(designs_dir=args.designs)
    if args.command == "hdl-lint":
        from physical_agent.hdl.lint_sources import lint_tree

        root = Path(__file__).resolve().parents[2] / "hdl" / "franklin_ctrl"
        errors = lint_tree(root)
        return {
            "status": "pass" if not errors else "fail",
            "root": str(root),
            "errors": errors,
            "fidelity": "estimated",
            "physical_validation": False,
        }
    if args.command == "hdl-vectors":
        from physical_agent.hdl.export_vectors import export_vectors

        result = export_vectors(args.out)
        return {
            "status": "pass",
            **result,
            "fidelity": "estimated",
            "physical_validation": False,
        }
    if args.command == "hdl-sim":
        import subprocess

        root = Path(__file__).resolve().parents[2] / "hdl" / "franklin_ctrl"
        completed = subprocess.run(
            ["make", "-C", str(root), "sim-docker"],
            check=False,
            capture_output=True,
            text=True,
        )
        out = (completed.stdout or "") + (completed.stderr or "")
        ok = completed.returncode == 0 and "TB_FRANKLIN_CTRL PASS" in out
        return {
            "status": "pass" if ok else "fail",
            "returncode": completed.returncode,
            "log_tail": "\n".join(out.strip().splitlines()[-40:]),
            "fidelity": "estimated",
            "physical_validation": False,
        }
    if args.command == "fabricate":
        from physical_agent.hardware.fabrication import write_fabrication_package

        assembly = _sample_or_fail(args.sample)
        result = write_fabrication_package(assembly, Path(args.output) / args.sample)
        return {
            "status": "pass",
            "assembly_id": result["assembly_id"],
            **result["summary"],
            "output_dir": result["output_dir"],
            "written_files": result["written_files"],
            "not_included": result["not_included"],
            "human_review_status": "required",
        }
    if args.command == "sweep":
        return _sweep(args)
    if args.command == "verify":
        return workflow.verify(args.candidate)
    if args.command == "simulate":
        return workflow.simulate(args.procedure, episodes=args.episodes)
    if args.command == "export-dataset":
        return workflow.export_dataset(args.run, format_name=args.format)
    if args.command == "render-tutorial":
        return workflow.render_tutorial(args.run, mode=args.mode)
    if args.command == "render-view":
        return workflow.render_view(args.run)
    if args.command == "review":
        return workflow.review(
            args.run,
            port=args.port,
            open_browser=not args.no_browser,
            block=not args.once,
        )
    if args.command == "design":
        return workflow.design(args.goal)
    if args.command == "studio":
        from physical_agent.studio import run_studio

        return run_studio(
            args.workspace,
            port=args.port,
            open_browser=not args.no_browser,
            block=bool(args.foreground),
            detach=not bool(args.foreground),
        )
    if args.command == "export-build-package":
        return workflow.export_build_package(args.run)
    if args.command == "device-package":
        return _device_package(args)
    if args.command == "report":
        return workflow.report(args.run)
    if args.command == "benchmark":
        return workflow.benchmark(
            args.scenario,
            episodes=args.episodes,
            format_name=args.format,
            tutorial_mode=args.mode,
        )
    raise CliUsageError(f"unsupported command: {args.command}")


def _device_package(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.device_package import (
        DEFAULT_PRIVATE_LICENSE,
        export_device_package,
        fork_device_package,
        import_device_package,
        validate_device_package,
    )

    action = args.device_package_action
    if action == "export":
        author = None
        if args.author_name or args.author_org:
            author = {
                "name": args.author_name or "missing",
                "organization": args.author_org,
            }
        licenses = None
        if args.license_hw or args.license_sw or args.license_docs:
            licenses = {
                "hardware": args.license_hw or DEFAULT_PRIVATE_LICENSE,
                "software": args.license_sw or DEFAULT_PRIVATE_LICENSE,
                "documentation": args.license_docs or DEFAULT_PRIVATE_LICENSE,
            }
        tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()] or None
        result = export_device_package(
            args.source,
            args.output,
            package_id=args.package_id,
            title=args.title,
            description=args.description,
            version=args.version,
            author=author,
            licenses=licenses,
            tags=tags,
            note=args.note,
        )
        return {
            "status": "pass" if result.get("ok") else "fail",
            **result,
            "human_review_status": "required",
        }
    if action == "validate":
        result = validate_device_package(args.package)
        return {
            "status": "pass" if result.get("ok") else "fail",
            **result,
            "human_review_status": "required",
        }
    if action == "import":
        imported = import_device_package(
            args.package,
            extract_dir=args.extract_dir,
            run_checks=not bool(args.skip_checks),
        )
        payload = imported.as_dict()
        return {
            "status": "pass" if payload.get("ok") else "fail",
            **payload,
            "human_review_status": "required",
        }
    if action == "fork":
        author = {"name": args.author_name} if args.author_name else None
        licenses = None
        if args.license_hw or args.license_sw or args.license_docs:
            licenses = {
                "hardware": args.license_hw or DEFAULT_PRIVATE_LICENSE,
                "software": args.license_sw or DEFAULT_PRIVATE_LICENSE,
                "documentation": args.license_docs or DEFAULT_PRIVATE_LICENSE,
            }
        result = fork_device_package(
            args.source,
            args.output,
            new_package_id=args.package_id,
            version=args.version,
            title=args.title,
            author=author,
            licenses=licenses,
            note=args.note,
        )
        return {
            "status": "pass" if result.get("ok") else "fail",
            **result,
            "human_review_status": "required",
        }
    raise CliUsageError(f"unsupported device-package action: {action}")


def _brain_interface(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.brain_interface import design_brain_interface

    report = design_brain_interface(
        {
            "wearable_required": bool(args.wearable_required),
            "max_cost_usd": args.max_cost_usd,
            "max_envelope_m3": args.max_envelope_m3,
            "allow_hybrids": bool(args.allow_hybrids),
            "allow_hemodynamic_proxy": bool(args.allow_hemodynamic_proxy),
            "weight_spatial": float(args.weight_spatial),
            "weight_safety": float(args.weight_safety),
            "weight_temporal": float(args.weight_temporal),
            "weight_cost": float(args.weight_cost),
            "seed": int(args.seed),
            "compile_assembly": bool(getattr(args, "compile_assembly", True)),
        }
    )
    payload = report.as_dict()
    return {
        "status": "pass" if report.recommendation_id else "fail",
        "report": payload,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _neuro_brain(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware import science_modules as science

    payload = science.guarded(
        "neuro",
        science.neuro_multimodal_episode,
        geometry=str(args.geometry),
        duration_s=float(args.duration_s),
        seed=int(args.seed),
    )
    return {
        "status": "pass" if payload.get("ok") and payload.get("passed") else "fail",
        "episode": payload,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _neuro_field_ladder(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware import science_modules as science

    payload = science.guarded(
        "neuro",
        science.neuro_field_ladder_run,
        stage=getattr(args, "stage", None),
        through=getattr(args, "through", None),
        seed=int(args.seed),
        n=int(getattr(args, "n", 10)),
    )
    return {
        "status": "refused" if payload.get("refused") else (
            "pass" if payload.get("ok") and payload.get("passed") else "fail"
        ),
        "ladder": payload,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _neuro_a1(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware import science_modules as science

    payload = science.guarded(
        "neuro",
        science.neuro_a1,
        action=str(getattr(args, "action", "catalog")),
        dataset=getattr(args, "dataset", None),
        phase=int(getattr(args, "phase", 1)),
        root=getattr(args, "workspace", None),
    )
    return {
        "status": "pass" if payload.get("ok") else "fail",
        "a1": payload,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _neuro_fbfm(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware import science_modules as science

    payload = science.guarded(
        "neuro",
        science.neuro_fbfm_experiment,
        experiment=getattr(args, "experiment", 0),
        seed=int(args.seed),
        n=int(getattr(args, "n", 8)),
    )
    return {
        "status": "pass" if payload.get("ok") and payload.get("passed") else "fail",
        "fbfm": payload,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _interface_search(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware import science_modules as science

    action = str(getattr(args, "action", "analyze"))
    if action == "catalogue":
        payload = science.guarded("interface", science.interface_catalogue)
    elif action == "search":
        payload = science.guarded(
            "interface",
            science.interface_search,
            mechanism=str(args.mechanism),
        )
    else:
        payload = science.guarded(
            "interface",
            science.interface_analyze,
            str(args.mechanism),
            mode=str(args.mode),
            frequency_hz=float(args.frequency_hz),
            aperture_m=float(args.aperture_m),
            focal_depth_m=float(args.focal_depth_m),
            p_water_pa=float(args.p_water_pa),
            duty_cycle=float(args.duty_cycle),
            effect=getattr(args, "effect", None),
            material=getattr(args, "material", None) or "",
            length_m=float(getattr(args, "length_m", 0.01)),
            finesse=float(getattr(args, "finesse", 1.0)),
            optical_power_w=float(getattr(args, "optical_power_w", 1e-3)),
        )
    verdict = payload.get("verdict") or (
        (payload.get("leaderboard") or {}).get("counts") and "search"
    )
    return {
        "status": "fail" if payload.get("unavailable") else "pass",
        "interface": payload,
        "verdict": verdict,
        "physical_validation": False,
        "human_review_status": "required",
    }


def _discover(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.model_discovery.dataset import load_csv
    from physical_agent.model_discovery.program import (
        run_benchmark,
        run_continuous,
        run_dataset,
        run_suite,
    )

    if args.continuous is not None:
        jobs = _discover_jobs(args.continuous)
        payload = run_continuous(
            jobs=jobs,
            backend=str(args.backend),
            seed=int(args.seed),
            artifact_dir=None if args.artifact_dir is None else str(args.artifact_dir),
        )
        payload["status"] = "pass" if payload.get("ok") else "fail"
        payload["human_review_status"] = "required"
        return payload
    if args.csv is not None:
        ds = load_csv(args.csv)
        payload = run_dataset(ds, backend=str(args.backend), seed=int(args.seed))
        payload["status"] = "pass" if payload.get("best") else "fail"
        payload["human_review_status"] = "required"
        return payload
    if str(args.benchmark) == "all":
        payload = run_suite(backend=str(args.backend), seed=int(args.seed))
        payload["status"] = "pass" if payload.get("passed") else "fail"
        payload["human_review_status"] = "required"
        return payload
    payload = run_benchmark(str(args.benchmark), backend=str(args.backend), seed=int(args.seed))
    payload["status"] = "pass" if payload.get("passed") or payload.get("ladder_complete") else "fail"
    payload["human_review_status"] = "required"
    return payload


def _rcd(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.relational_motifs.program import run

    payload = run(
        str(getattr(args, "benchmark", "all")),
        csv=getattr(args, "csv", None),
        seed=int(getattr(args, "seed", 0)),
        bins=int(getattr(args, "bins", 7)),
    )
    if getattr(args, "csv", None) is not None:
        payload["status"] = "pass" if payload.get("ok") else "fail"
    else:
        payload["status"] = "pass" if payload.get("passed") else "fail"
    payload["human_review_status"] = "required"
    payload.setdefault("physical_validation", False)
    return payload


def _discover_jobs(spec: str) -> list[dict[str, Any]] | None:
    if spec in {"", "-"}:
        return None
    path = Path(spec)
    if not path.is_file():
        return [{"benchmark": spec}]
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(text)
    except Exception:
        data = None
    if isinstance(data, list):
        return [row if isinstance(row, dict) else {"benchmark": str(row)} for row in data]
    if isinstance(data, dict):
        benches = data.get("benchmarks") or data.get("jobs") or []
        backend = data.get("backend")
        seed = data.get("seed")
        jobs = []
        for row in benches:
            if isinstance(row, dict):
                job = dict(row)
            else:
                job = {"benchmark": str(row)}
            if backend and "backend" not in job:
                job["backend"] = backend
            if seed is not None and "seed" not in job:
                job["seed"] = seed
            jobs.append(job)
        return jobs or None
    return None


def _problem_solver(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.problem_solver import run_problem_solver

    report = run_problem_solver(
        fixture=str(args.fixture),
        limits={
            "max_candidate_states": int(args.max_candidate_states),
            "max_search_depth": int(args.max_search_depth),
            "max_branching_factor": int(args.max_branching_factor),
        },
        seed=int(args.seed),
    )
    return {
        "status": "pass" if report.goal_reached else "partial",
        "report": report.as_dict(),
        "physical_validation": False,
    }


def _design_drone(args: argparse.Namespace) -> dict[str, Any]:
    """Run the grounded multirotor design, wind, and flight vertical slice."""

    from physical_agent.hardware.aerial import (
        AerialRequirement,
        build_aerial_assembly,
        design_multirotor,
    )
    from physical_agent.hardware.aerial_build import write_aerial_build_package
    from physical_agent.hardware.analysis import check_interference
    from physical_agent.sim.aerial import (
        FlightScenario,
        analytical_wind_tunnel,
        simulate_multirotor_6dof,
    )

    requirement = AerialRequirement(
        payload_kg=args.payload_kg,
        endurance_s=args.endurance_min * 60.0,
        max_wind_speed_m_s=args.wind_m_s,
        rotor_count=args.rotors,
        minimum_thrust_to_weight=args.minimum_thrust_to_weight,
        target_altitude_m=args.target_altitude_m,
        frame_mass_kg=args.frame_mass_kg,
        battery_part_number=args.battery_part_number,
        motor_part_number=args.motor_part_number,
        esc_part_number=args.esc_part_number,
        propeller_part_number=args.propeller_part_number,
    )
    design = design_multirotor(requirement, workspace=args.workspace)
    sizing = design.report
    assembly = build_aerial_assembly(sizing)
    assembly_manifest = assembly.manifest()
    interference = check_interference(assembly)
    tunnel = analytical_wind_tunnel(sizing)
    flight = simulate_multirotor_6dof(
        sizing,
        scenario=FlightScenario(
            duration_s=args.flight_duration_s,
            target_altitude_m=args.target_altitude_m,
            mean_wind_m_s=(args.wind_m_s, 0.0, 0.0),
            gust_standard_deviation_m_s=args.gust_m_s,
            seed=args.seed,
        ),
    )

    written_files: list[str] = []
    output_dir: str | None = None
    package_manifest_sha256: str | None = None
    if args.output is not None:
        workspace = Path(args.workspace).resolve()
        target = Path(args.output)
        if not target.is_absolute():
            target = workspace / target
        target = target.resolve()
        try:
            target.relative_to(workspace)
        except ValueError as exc:
            raise ValueError(
                f"aerial output must remain inside workspace {workspace}: {target}"
            ) from exc
        target.mkdir(parents=True, exist_ok=True)

        payloads = {
            "sizing_report.json": sizing.as_dict(),
            "wind_tunnel.json": tunnel.as_dict(),
            "flight_simulation.json": flight.as_dict(),
            "assembly.json": assembly.model_dump(mode="json"),
            "assembly_manifest.json": assembly_manifest,
            "assembly_interference.json": interference.as_dict(),
            "viewer_scene.json": assembly.scene(),
        }
        contents: dict[str, bytes] = {
            name: (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode(
                "utf-8"
            )
            for name, value in payloads.items()
        }
        contents["assembly.stl"] = assembly.mesh().to_stl_binary()
        contents["assembly_collision.stl"] = assembly.collision_mesh().to_stl_binary()
        file_hashes: dict[str, str] = {}
        for name in sorted(contents):
            path = target / name
            path.write_bytes(contents[name])
            file_hashes[name] = hashlib.sha256(contents[name]).hexdigest()
            written_files.append(str(path))

        manifest_payload = {
            "schema_version": "1.0",
            "workflow": "franklin.design_drone.v1",
            "seed": args.seed,
            "requirement": requirement.model_dump(mode="json"),
            "sizing_artifact_sha256": sizing.artifact_sha256,
            "wind_tunnel_artifact_sha256": tunnel.artifact_sha256,
            "flight_artifact_sha256": flight.artifact_sha256,
            "flight_trace_sha256": flight.trace_sha256,
            "assembly_content_sha256": assembly_manifest["content_sha256"],
            "files": file_hashes,
            "human_review_status": "required",
        }
        manifest_bytes = (
            json.dumps(
                manifest_payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
            )
            + "\n"
        ).encode("utf-8")
        manifest_path = target / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        package_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        written_files.append(str(manifest_path))
        output_dir = str(target)
        build_pkg = write_aerial_build_package(
            sizing,
            assembly,
            target / "build",
            wind=tunnel.as_dict(),
            flight=flight.as_dict(),
            interference=interference.as_dict(),
        )
        written_files.extend(build_pkg["written_files"])
    else:
        build_pkg = None

    overall_passed = (
        design.status == "pass"
        and tunnel.passed
        and flight.passed
        and assembly_manifest["interface_checks"]["passed"]
        and interference.passed
    )
    flight_payload = flight.as_dict()
    if not args.include_trace:
        flight_payload.pop("trace", None)
        flight_payload["trace_frame_count"] = len(flight.trace)
        flight_payload["trace_note"] = (
            "use --include-trace for stdout or --output for the complete trace"
        )
    return {
        "status": "pass" if overall_passed else "fail",
        "qualification": sizing.qualification,
        "design": design.as_dict(),
        "wind_tunnel": tunnel.as_dict(),
        "flight_simulation": flight_payload,
        "assembly": {
            "assembly_id": assembly.id,
            "instance_count": len(assembly.instances),
            "mate_count": len(assembly.mates),
            "estimated_mass_kg": assembly_manifest["estimated_mass_kg"],
            "size_m": assembly_manifest["size_m"],
            "interface_checks_passed": assembly_manifest["interface_checks"]["passed"],
            "interference": interference.as_dict(),
            "content_sha256": assembly_manifest["content_sha256"],
        },
        "missing_evidence": [item.code for item in sizing.findings if item.status == "missing"],
        "build_ready": bool(assembly.parameter_records.get("aerial", {}).get("build_ready")),
        "build_package": None if build_pkg is None else {
            "output_dir": build_pkg["output_dir"],
            "build_ready": build_pkg["bom"]["build_ready"],
            "manifest_sha256": build_pkg["manifest"]["artifact_sha256"],
        },
        "output_dir": output_dir,
        "written_files": written_files,
        "package_manifest_sha256": package_manifest_sha256,
        "human_review_status": "required",
        "airworthiness_status": "not_assessed",
    }


def _run_task(args: argparse.Namespace) -> dict[str, Any]:
    """Run the block-move loop against the pinned simulator and persist it."""

    from physical_agent.task.fixtures import get_fixture
    from physical_agent.task.operations import GraspBlock, PlaceBlock
    from physical_agent.task.session import run_task_session
    from physical_agent.task.store import write_session

    fixture = get_fixture(args.fixture)
    seed = args.seed if args.seed is not None else fixture.seed

    initial_plan = None
    if fixture.use_stale_plan:
        # Deliberately assert the block's nominal pose so the precondition
        # check has something wrong to catch.
        start_x, start_y = fixture.scene.block_start_xy_m
        initial_plan = [
            GraspBlock(
                operation_id="grasp_block",
                expected_position_m=(
                    start_x,
                    start_y,
                    fixture.scene.block_rest_z_m,
                ),
            ),
            PlaceBlock(
                operation_id="place_block",
                target_xy_m=fixture.scene.container_center_xy_m,
            ),
        ]

    session = run_task_session(
        fixture.scene,
        seed=seed,
        max_revisions=args.max_revisions,
        block_position_jitter_m=fixture.block_position_jitter_m,
        initial_plan=initial_plan,
        interrupt_after=fixture.interrupt_after,
    )
    output = args.output or (Path(args.workspace) / "runs" / session.session_id)
    manifest = write_session(session, output)

    summary = session.summary()
    expectation_met = session.status == fixture.expected_status
    return {
        "status": "pass" if expectation_met else "fail",
        "fixture": fixture.name,
        "expected_status": fixture.expected_status,
        "expected_failure_code": fixture.expected_failure_code,
        "session": summary,
        "output_dir": str(output),
        "manifest_files": sorted(manifest["files"]),
        "human_review_status": "required",
    }


def _run_fab_ready(args: argparse.Namespace) -> dict[str, Any]:
    """Goal → propose → fab_ready loop (Part-0 only; not physical_validation)."""

    from physical_agent.hardware.fab_ready_loop import run_prompt_to_fab_ready

    output = args.output or (Path(args.workspace) / "runs" / "fab_ready_loop")
    report = run_prompt_to_fab_ready(
        {
            "goal": args.goal,
            "domain_hint": args.domain_hint,
            "height_m": args.height_m,
            "body_plan": args.body_plan,
            "seed": args.seed,
            "max_revisions": args.max_revisions,
            "auto_revise": True,
            "project_backends": True,
            "persist_fel": False,
            "resume_prior": False,
            "emit_kit_package": False,
            "run_walk_check": False,
        },
        workspace=output,
        max_fab_revisions=args.max_fab_revisions,
        save_transcript=True,
    )
    return {
        "status": "pass" if report.get("fab_ready") else "fail",
        "fab_ready": report.get("fab_ready"),
        "shop_buildable": report.get("shop_buildable"),
        "loop_status": report.get("status"),
        "physical_validation": False,
        "output_dir": str(output),
        "report": report,
        "human_review_status": "required",
    }


def _run_sim_episode(args: argparse.Namespace) -> dict[str, Any]:
    """Run the generic director without changing the existing task session path."""

    from physical_agent.sim import (
        SimulationDirector,
        TaskPlanAction,
        block_move_contract,
    )
    from physical_agent.sim.engine import MuJoCoEngine
    from physical_agent.task.fixtures import get_fixture
    from physical_agent.task.planner import plan_block_move

    fixture = get_fixture(args.fixture)
    seed = fixture.seed if args.seed is None else args.seed
    probe = MuJoCoEngine(fixture.scene)
    observed = probe.reset(
        seed=seed,
        block_position_jitter_m=fixture.block_position_jitter_m,
    )
    plan = plan_block_move(fixture.scene, observed)
    action = TaskPlanAction(
        action_id="cli_plan",
        operations=[item.model_dump(mode="json") for item in plan],
    )
    episode = SimulationDirector().run(
        block_move_contract(
            fixture.scene,
            seed=seed,
            block_position_jitter_m=fixture.block_position_jitter_m,
        ),
        [action],
    )
    return {
        "status": "pass" if episode.status == "success" else "fail",
        "episode_status": episode.status,
        "contract_sha256": episode.system_contract_sha256,
        "episode": episode.as_dict(),
        "human_review_status": "required",
    }


def _parts_list(args: argparse.Namespace) -> dict[str, Any]:
    """Derive the physical parts list from the simulated machine."""

    from physical_agent.hardware import build_gantry_bom

    bom = build_gantry_bom()
    payload = bom.as_dict()
    rendered = (
        bom.to_markdown()
        if args.format == "markdown"
        else json.dumps(payload, indent=2, sort_keys=True, default=str)
    )

    written = None
    if args.output is not None:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8", newline="\n")
        written = str(target)
    elif args.format == "markdown":
        print(rendered)

    return {
        "status": "pass",
        "machine_id": bom.machine_id,
        "scene_parameters_sha256": bom.scene_parameters_sha256,
        "line_count": bom.line_count,
        "unsourced_count": bom.unsourced_count,
        "total_cost": None,
        "total_cost_status": "missing",
        "categories": {name: len(items) for name, items in bom.by_category().items()},
        "output_path": written,
        "human_review_status": "required",
    }


def _assemble(args: argparse.Namespace) -> dict[str, Any]:
    """Build a sample assembly, check its interfaces, and render it."""

    from physical_agent.hardware import build_sample, render_assembly
    from physical_agent.hardware.samples import SAMPLES

    if args.sample not in SAMPLES:
        raise CliUsageError(f"unknown sample {args.sample!r}; expected {sorted(SAMPLES)}")
    assembly = build_sample(args.sample)
    manifest = assembly.manifest()
    rendered = render_assembly(assembly, args.output)
    return {
        "status": "pass" if manifest["interface_checks"]["passed"] else "fail",
        "assembly_id": manifest["assembly_id"],
        "name": manifest["name"],
        "instance_count": manifest["instance_count"],
        "mate_count": manifest["mate_count"],
        "size_m": manifest["size_m"],
        "estimated_mass_kg": manifest["estimated_mass_kg"],
        "mass_status": manifest["mass_status"],
        "interface_checks_passed": manifest["interface_checks"]["passed"],
        "distinct_parts": len(manifest["parts"]),
        "total_cost": None,
        "total_cost_status": "missing",
        **rendered,
        "human_review_status": "required",
    }


def _export_urdf(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.urdf_export import export_assembly_urdf

    assembly = _sample_or_fail(args.sample)
    target = args.output
    if target is None:
        target = Path("artifacts/exports") / f"{args.sample}.urdf"
    result = export_assembly_urdf(assembly, target, xacro=bool(args.xacro))
    return {
        "status": "pass" if result.get("ok") else "fail",
        **result,
        "human_review_status": "required",
    }


def _sample_or_fail(name: str):
    from physical_agent.hardware.samples import SAMPLES, build_sample

    if name not in SAMPLES:
        raise CliUsageError(f"unknown sample {name!r}; expected {sorted(SAMPLES)}")
    return build_sample(name)


def _analyse(args: argparse.Namespace) -> dict[str, Any]:
    """Interference, stability, deflection, and fastener access."""

    from physical_agent.hardware.analysis import analyse as run_analysis
    from physical_agent.hardware.sequence import plan_build

    assembly = _sample_or_fail(args.sample)
    report = run_analysis(assembly, applied_load_kg=args.load_kg)
    plan = plan_build(assembly)
    worst = max(
        (item["deflection_m"] for item in report["deflection"]["findings"]),
        default=0.0,
    )
    return {
        "status": "pass" if report["passed"] and plan.passed else "fail",
        "assembly_id": assembly.id,
        "interference_passed": report["interference"]["passed"],
        "stability_passed": report["stability"]["passed"],
        "stability_margin_m": report["stability"]["margin_m"],
        "tipping_angle_deg": report["stability"]["tipping_angle_deg"],
        "deflection_passed": report["deflection"]["passed"],
        "worst_deflection_m": worst,
        "applied_load_kg": args.load_kg,
        "fastener_access_passed": plan.passed,
        "blocked_fasteners": [item.instance_id for item in plan.blocked],
        "mass_kg": report["stability"]["mass_kg"],
        "mass_status": "estimated",
        "human_review_status": "required",
    }


def _sim_assembly(args: argparse.Namespace) -> dict[str, Any]:
    """Compile the design to MJCF and stand it up under gravity."""

    from physical_agent.hardware.mjcf import simulate_assembly

    assembly = _sample_or_fail(args.sample)
    result = simulate_assembly(
        assembly,
        duration_s=2.0,
        lateral_push_n=args.push_n,
        payload_kg=args.payload_kg,
    )
    payload = result.as_dict()
    payload["status"] = "pass" if result.upright and result.settled else "fail"
    payload["human_review_status"] = "required"
    return payload


def _build_guide(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.sequence import build_guide_markdown, plan_build

    assembly = _sample_or_fail(args.sample)
    plan = plan_build(assembly)
    text = build_guide_markdown(assembly, plan)
    written = None
    if args.output is not None:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        written = str(target)
    else:
        print(text)
    return {
        "status": "pass" if plan.passed else "fail",
        "assembly_id": assembly.id,
        "step_count": len(plan.steps),
        "fasteners_checked": len(plan.access_findings),
        "blocked_fasteners": [item.instance_id for item in plan.blocked],
        "output_path": written,
        "human_review_status": "required",
    }


def _shopping_list(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.sourcing import shopping_list, shopping_list_markdown

    assembly = _sample_or_fail(args.sample)
    payload = shopping_list(assembly)
    text = shopping_list_markdown(assembly)
    written = None
    if args.output is not None:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        written = str(target)
    else:
        print(text)
    return {
        "status": "pass" if payload["complete"] else "fail",
        "assembly_id": assembly.id,
        "summary": payload["summary"],
        "order_lines": len(payload["order"]),
        "fabricate_lines": len(payload["fabricate"]),
        "unresolved_lines": len(payload["unresolved"]),
        "output_path": written,
        "human_review_status": "required",
    }


def _sweep(args: argparse.Namespace) -> dict[str, Any]:
    from physical_agent.hardware.samples import chair, desk
    from physical_agent.hardware.variants import sweep as run_sweep

    if args.steps < 2:
        raise CliUsageError("--steps must be at least 2")
    builder = {"desk": desk, "chair": chair}[args.sample]
    step = (args.stop - args.start) / (args.steps - 1)
    values = [args.start + step * index for index in range(args.steps)]
    report = run_sweep(builder, args.parameter, values, design=args.sample)
    band = report.feasible_range
    return {
        "status": "pass" if band else "fail",
        "design": args.sample,
        "parameter": args.parameter,
        "evaluated": len(report.results),
        "passing": len(report.passing),
        "feasible_range": list(band) if band else None,
        "results": [item.model_dump(mode="json") for item in report.results],
        "human_review_status": "required",
    }


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, default=str))


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Run one command and return an exit code without raising SystemExit."""

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        result = _execute(args)
    except (
        CliUsageError,
        FileNotFoundError,
        json.JSONDecodeError,
        RecordLoadError,
        SafetyViolation,
        ValidationError,
        WorkflowError,
        ValueError,
    ) as exc:
        _emit(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "human_review_status": "required",
            }
        )
        return 2
    _emit(result)
    return 2 if result.get("status") in {"fail", "error"} else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Console entrypoint; explicit argv remains convenient for unit tests."""

    code = run_cli(argv)
    if argv is None:
        raise SystemExit(code)
    return code


if __name__ == "__main__":
    main()


__all__ = ["build_parser", "main", "run_cli"]
