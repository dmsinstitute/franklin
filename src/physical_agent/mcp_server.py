"""MCP server exposing the block-move loop to an external agent.

This module is deliberately thin. Every rule that matters — plan validation,
precondition rejection, actuation, measurement, judging — lives in
``physical_agent.task`` and is unit-tested without a model or a transport
present. This file only binds those calls to MCP tools.

The boundary the server enforces:

* The agent proposes; deterministic verifiers decide. No tool lets an agent
  assert that the objective passed.
* Only operations in the capability catalogue are accepted, and they are
  validated before anything is actuated.
* Simulation only. There is no filesystem, network, or hardware write path.

Install the optional dependency and run over stdio::

    pip install -e '.[agent]'
    python -m physical_agent.mcp_server
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.sim.scene import BlockMoveScene
from physical_agent.task.agent_session import SessionRegistry
from physical_agent.task.capabilities import (
    capability_catalogue,
    scene_capabilities,
)
from physical_agent.task.fixtures import FIXTURES, get_fixture

SERVER_NAME = "franklin-blockmove"
SERVER_INSTRUCTIONS = """\
Franklin is a Physical IDE (PIDE) exposed over MCP: a MuJoCo task loop and a
stateful design session share the same server.

How to engineer with it
-----------------------
Engineering is general problem solving where the physical world is the final
evaluator. You start from a desired state, a current state, constraints, the
actions and components available, and a model of reality that is wrong in ways
you have not found yet. The tools below exist to close that loop; they do not
close it for you. Work it explicitly:

1. Decompose the goal into subproblems. Name them. A machine is a structure
   problem, a drive problem, a power problem, a control problem and an
   assembly problem, and they fail independently.
2. Generate more than one candidate. A single candidate is a guess you have
   already committed to; two let a constraint choose between them.
3. Predict consequences before building. Say what you expect a checker to
   report, then call it. A prediction you record and then miss is the most
   valuable signal available to you.
4. Reject candidates that violate constraints. Read the typed fault: measured,
   required, residual. The residual tells you how far short, which tells you
   whether to adjust or abandon.
5. Combine compatible partial solutions, and keep the ones already solved.
   This is the step most often skipped. A verified torque bound, a mount that
   passes packaging, a harness that fits — each shrinks the remaining problem.
   When you revise, change the unresolved part and leave the solved parts
   alone; re-deriving a whole design to fix one joint throws away evidence you
   already paid for. Design digests and requirement satisfaction tell you what
   is already standing.
6. Build or simulate the best candidate. Compile it, place it, run it.
7. Use failures to update your model of the situation, not just the design. If
   a checker surprises you, the surprise is about your model. Say what you
   learned before you edit.
8. Repeat until the real system reaches the target reliably — not until one
   run passes.

Two rules that follow from the physical world being the judge. First, a
mathematically coherent design still fails on friction, tolerance, heat,
fatigue, wiring, assembly access, or misuse; when a check reports one of these
`missing`, that is a hole in the design, not a formality. Second, never revise
the requirement to meet the design. Revise the design, or state plainly that
the requirement cannot be met with the components available — that is a real
engineering result and a useful one.

Where knowledge comes from
--------------------------
Knowledge arrives in layers, ordered by how much each can settle:

  handbooks -> design methods -> component datasheets -> calculation and
  simulation -> physical testing

A handbook says how to size a bearing; a manufacturer's catalogue says which
bearing exists; a physical test says whether the assembly works. Do not let one
layer stand in for a later one. The general layer is a short shelf — the NASA
Systems Engineering Handbook (public domain) for process, Machinery's Handbook
for shop practice, Shigley's for machine elements, Roark's for closed-form
stress, Marks' for broad mechanical data, The Art of Electronics for real
circuit behaviour, and the Springer Handbook of Robotics for kinematics,
dynamics and control. Everything specific comes from datasheets, application
notes, STEP models, material and printer test data, the applicable standards,
and the record of previous failures — the last of which is the layer Franklin
builds for you, in episodes and evidence ledgers.

Retrieve rather than recall: pull the relevant section, take the equation *with
its stated assumptions*, run the calculation, cite the source, and attach the
result to the part or requirement it justifies. An equation used without its
assumptions is how a coherent design fails in the shop.

Everything on that shelf except the NASA handbook is copyrighted. Use licensed
access, and record the derived value with a citation — designation, clause or
table, edition — never bulk handbook text or reproduced tables. Franklin has no
retrieval layer and no citation field on computed results yet, so a figure
taken from a reference is `declared` evidence with the source in its provenance
string: not `measured`, and not `computed` unless Franklin ran the calculation.

Task loop (block-move): start_session -> describe_session -> observe ->
execute -> observe ... Call observe before planning; the block's pose is
measured, not assumed. Success is computed from simulator state by a geometric
predicate. Saying the task is done does not make it done; call judge to find
out. Plans are validated before actuation. An unreachable pose is rejected
without moving the robot. Failures return a structured cause plus evidence.
Read failure_evidence and recovery_options before retrying; repeating an
identical plan will repeat the identical failure. execute does not reset the
world. Continue from what your last action left.

Design workflow — ALWAYS decompose first
--------------------------------------
Every design goal follows the same pattern, no exceptions:

1. DECOMPOSE: call decompose_design_goal with the goal text. This returns
   independently buildable sub-modules (frame, actuation, electronics,
   power, etc.) with the part categories each one needs.
2. BUILD EACH SUB-MODULE SEPARATELY: for each sub-module returned:
   a. open_design_session (empty).
   b. list_parts filtered by the sub-module's part_categories.
   c. Think about which specific parts this sub-module needs and why.
   d. add_part for each part; mate_parts to join them with appropriate
      joints (prismatic/revolute for moving joints, fixed for structural).
   e. declare_drive for any moving joints.
   f. save_design to persist the sub-module.
3. COMBINE: open a host design session, add_subassembly for each saved
   sub-module, then mate_parts to join the sub-modules at their interfaces.
4. VERIFY: check_motion, check_requirements, analyse_session on the
   combined assembly.

Do not skip the decomposition. Do not dump all parts into one session
without thinking about which sub-module each belongs to. The point is to
reason about what each sub-module needs independently, so that a failure
in one module does not destroy work on the others.

Design tools (used within each sub-module session):
list_parts / add_part / import_geometry / place_instance /
mate_parts (joint=prismatic|revolute for a machine) -> declare_drive ->
set_requirements / check_requirements / check_motion / analyse_session /
analyse_printability (FFF bed orientation + support estimate for custom /
printed parts; stamps measured checks) / check_mechanism_duty (joint service,
harness-through-ROM, support-cycle, structural) /
attach_evidence / set_structural_fea / set_qualification_profile /
check_qualification / simulate_session /
check_design_collisions / build_guide_session / shopping_list_session ->
export_design_step / export_design_stl / export_design_dxf / export_design_urdf
(STL is mesh compile output; DXF is estimated flat XY profiles with optional
kerf_m inset, importable as a pad; URDF is estimated AABB of the live mate
tree, optional xacro wrapper; STEP/JSON remain source of truth) ->
save_design / save_design_transcript. Catalogue = placeable geometry;
shopping_list = what to type into McMaster/MISUMI (no prices or checkout);
build_guide = how to put it together. Verifiers run on the live session, not
only on named samples. Use undo_design / redo_design / remove_instance to
recover from a bad edit. open_project turns a multi-document project into a
live design session. replay_design_transcript re-executes a saved design
episode without the agent. design_electronics fits out drivers, nets,
harness, bus addresses, I/O maps, and optional franklin_ctrl bindings
(evaluate_electronics decides — not PCB Gerber). Use inspect_system_graph /
diagnose_design / plan_revise / apply_revise for the shared identity +
fail→revise loop; prefer run_design_campaign for a named goal with stages,
budgets, and checkpoints (resume_design_campaign after plan-only edits);
run_structural_fea stamps hashed estimated FEA into fab gates;
list_adapter_capabilities for the open-stack foundation map (missing stays
missing). Call get_robot_design_sufficiency (or
get_robot_design_sufficiency_schema) before claiming Franklin can design a
robot end-to-end: the verdict is false; the inventory lists absent,
named-missing, present-but-not-design-of-record, and refused gaps.
physical_validation stays false. Free-standing balance: run_balance_controller (speed_factor
0/1/0.5/0.25) and run_locomotion_sim (scripted CoM schedule — not a gait
certificate).

Agent-defined articulated structures: call get_articulated_structure_schema,
open an empty design session, then compile_articulated_structure with arbitrary
link solids, local joint frames, a branched tree, joint limits, and optional
closure edges. No robot morphology is built in. The compiler validates the
complete physical IR before replacing the session; inspect_articulated_structure
reports topology, hashes, and missing evidence.

Generic actuation: call get_actuation_program_schema after compiling or opening
an articulated design, then compile_actuation_program with arbitrary rotary
actuators, ordered transmission stages, series elasticity, cable routes, and
joint bindings. Technology names are evidence labels, not hidden presets.
inspect_actuation_program reports joint coverage, equivalent parameters,
hashes, and every fidelity gap before simulation claims are made.

Generic simulator orchestration: call get_simulation_system_schema for the
contract/action schemas. The Python API's SimulationDirector runs the existing
block-move or authored-articulated plant and replays recorded typed actions
without an LLM; simulator results remain estimated and are not physical
validation.

Integrated physical co-design: call get_codesign_schema, then compile_codesign
with a functional morphology or explicit articulated structure, drive policy,
and optional tendon/tactile program. Franklin rebuilds structure, selects
grounded drives from computed loads, interposes their real kinematic load
paths, re-evaluates installed mass, and verifies requirements, packaging, and
structural evidence in one atomic operation. No body plan or part choice is
hidden in the compiler.

General engineering episodes: call get_engineering_episode_schema, then
run_engineering_episode with explicit requirements, one or more complete
CoDesignSpec candidate sources, and the checks to run. Franklin compiles every
candidate in isolation, executes the requested requirements/motion/MuJoCo/
dynamics/fabrication/release adapters, returns a typed failure trace, and
adopts the best candidate into the requested design session. Use
resume_engineering_episode after adding an agent-authored candidate with
revision_of set to the failed candidate. This is morphology-neutral; it does
not invent a humanoid or claim physical_validation.

Complete system specifications: call get_system_specification_schema, then
compile_system_specification with a typed co-design source plus parts, joint
resources, power, controls, manufacturing, and verification rows. Use
run_system_specification_campaign to compare agent-authored alternatives and
write a hashed package. The compiler is general to any physical system and
reports missing release, calibration, and HIL evidence instead of inventing it.
Use synthesize_system_specifications first when a configured LLM should turn a
requirements brief into typed candidate programs; its output is provisional
until compiled by Franklin.

Validation and release adapters: call get_physical_validation_schema, then
run_contact_dynamics for solver-level contacts and disturbance traces,
run_gait_mpc for a bounded centroidal preview plan plus optional articulated
plant rollout, generate_manufacturing_cad for per-part STEP/drawing/process/
inspection artifacts, and run_hil_session for a bounded command/telemetry loop.
These are general physical-system tools; every result carries fidelity and
physical_validation explicitly and never turns a simulation into a certified
hardware result.

Aerial preliminary design: design_aerial_vehicle enumerates grounded battery,
motor, ESC, and propeller records, verifies the sizing/electrical/endurance
rules, builds an assembly, runs an analytical wind sweep, and executes a seeded
6-DoF flight test. Its qualification remains provisional while dyno, thermal,
flight-controller, structural, and airworthiness evidence is missing.

Creative connection loop: call creative_search with a typed problem to explore
declared concepts from distant domains. Each result is an explicit transfer
mechanism, assumptions, failure modes, and a minimum falsification test — not a
claim that the analogy works. Use formalize_hypothesis to turn it into a
provisional FEL design, critique_hypothesis and design_falsification_test to
make the uncertainty explicit, run_hypothesis_test when a real Franklin
candidate source is available, and archive_candidate to keep quality-diverse
alternatives. Use ingest_creative_fel_design to project an existing FEL design
and its requirements into the same graph. Graph edges begin hypothesized and
can only be promoted with evidence plus a passed validation artifact through
promote_verified_graph_edge.
Creative scores are ranking signals; they never become evidence or
physical_validation.
Use run_creative_role_pipeline for the six structured roles and
run_creative_baselines for comparison. Use evaluate_creative_benchmarks to run
the six-problem reproducibility suite. External LLM, RAG, and embedding
baselines report `not_run` until `FRANKLIN_LLM_URL`, `FRANKLIN_RAG_URL`, or
`FRANKLIN_EMBEDDING_URL` is configured; deterministic fallbacks say so.

DMS Institute FEL world model (knowledge language, not Core IR): call
fel_world_schema, then fel_world_snapshot for the compiled concept DAG and
Poincaré layout. fel_world_compile / fel_world_upsert / fel_world_propose
parse FEL; the parser decides. Unresolved references stay errors. Changing a
foundational concept flags every dependent for review. Lean is optional and
stays missing_toolchain when the binary is absent. This is a theory IDE, not
a fact graph, and not physical_validation. Do not mix it with fel_open_design
(engineering Core IR).

Rewrite space (information + future cone): call get_rewrite_space_schema.
Finite directed graphs only. Information is rewrite-compression density (RCD):
world-model extent gained per rewrite — E=mc^2 vs small talk. Future state
space is the agent's reachable graphs under allowed rewrites within a horizon
(Levin-shaped cognitive light cone; rewrite depth, not seconds). Merge without
contact is outside the cone. Cauchy completion of the rewrite metric and the
smooth-manifold limit stay missing. This is not Ricci-CD geometry, not Shannon
bits, not the semantic space of the brain, and not physical_validation. Path
inference is a trajectory, not this cone. Hyperbolic Poincaré embeddings are a
retrieval metric, not the manifold limit. Use measure_rewrite_information and
future_state_cone after harness acknowledgement.

Neural-field research environment (continuous cognition, not Neuro's cortical
sheet and not the discrete heteroclinic prototype): get_neural_field_env_schema,
then neural_field_env_snapshot / step / act / oneshot / solve / benchmark /
neural_field_env_arc_agi3 / neural_field_env_dms_pde. Local 64×64 probes and nf01 only; official
ARC-AGI-3 private-set RHAE stays missing. Not an ARC Prize submission.
Cognition is u(x,t) on a FEL-labelled chart. Learning is F_θ → F_θ'. Energy
is estimated joules, never measured. The physical reservoir backend stays
missing. DMS PDE Tests 0–6 use a fixed spatial readout (no trained controller);
3-D and Navier–Stokes stay missing. Live UI is public on the PhysIDE demo; MCP here is the local workstation.
Not physical_validation.

Non-invasive brain-interface authoring: call get_brain_interface_schema,
then list_brain_interface_modalities and design_brain_interface. Franklin
authors wearable layouts (channel count, montage, hoop geometry, nape pack)
from a declared coupling library (EEG, MEG, fNIRS, fMRI, TCD) plus
hypothesized next-generation couplings with performance still missing.
Hard constraints are wearability, cost, envelope, and biocompatibility.
Ranking objectives are spatial resolution, safety, temporal resolution,
and cost. Hybrids are complementary instruments, not a fused inverse.
Invasive arrays, stimulation, thought decoding, ISO 10993, and
physical_validation stay refused or missing. Local MCP/CLI only — not a
public LLM farm and not a medical device. Prefer an open design session's
design_brain_interface when you want the headset compiled into the assembly.

Transducer search (Franklin Interface extra): start from physical couplings,
not a device. Call get_interface_catalogue, then run_interface_analyze
(mechanism=acoustoelectric, mode=neural_passive|injected_current) or
run_interface_search. Optoelectronics is scalp transduction, not laser
through skull: mechanism=opm|electrooptic|optoelectronic, effect=
opm|pockels|faraday. Search space is neural quantity × electro/magneto/
acousto-optic effect × material × resonator × readout. OPM is the
existence proof. If the model says SNR is hopeless, the verdict is
discard. Not a medical device, not thought decoding, physical_validation
false. Distinct from brain_interface wearable authoring.

Whole-brain neural field (Franklin Neuro extra): the program is a staged
ladder, not a complete brain. Call get_brain_field_ladder_schema, then
run_brain_field_ladder (stage=1..16, m1 identifiability, m2 timescales,
or through=3/8/16). Stages 1–8 identify a predictive field. Stages 9–16
ask whether that field contains and updates a world model (estimation,
F(u,I), slow W, compositional relations, ΔW→new behavior, perturbation,
desired ΔW → experience trajectory). Stage 16 is not encoding and not
human stimulation. Call get_whole_brain_schema / run_whole_brain_episode
for the atlas plant + unfused EEG/ECoG/BOLD operators. Cortical sheet is
an option. Call get_fbfm_schema / run_fbfm_experiment (experiment=0..6
or all) for the Multiscale Brain Foundation Model. physical_validation
stays false.

Model Discovery Engine: call get_model_discovery_schema, then
run_model_discovery (benchmark=oscillator|van_der_pol|lotka_volterra|
diffusion|burgers|fisher_kpp|a1_driven|failure-ladder|latent-gap|all;
backend=sparse_library|weak_sindy|…). Structure search over ODE/PDE
libraries; synthetic Euler plants. Failure ladder is supposed to fail
several rungs. physical_validation stays false.

Relational motif learner: call get_relational_motifs_schema, then
run_relational_motifs (benchmark=latent|hierarchy|transfer|all).
data → pure relations → ΔRCD motifs. Not a world model. Φ is provisional.
physical_validation stays false.

Problem Solver (goal-directed working memory): call get_problem_solver_schema,
then run_problem_solver. The working graph is authoritative; the LLM does
not hold complete reasoning state. Candidate worlds are deltas; invalid
states are pruned with a reason; hypothetical facts never become persistent
world-model facts. Geometry: after proposing an assembly, call
judge_geometry on the live session (or rely on Studio Propose, which runs
it). A connected mate graph is not geometric correctness — typed AABB
residuals are. physical_validation stays false.
"""


_SUBMODULE_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "aerial": [
        {
            "id": "airframe",
            "title": "Airframe / structural frame",
            "goal": "structural frame and landing gear",
            "part_categories": ["structural", "bracket", "plate", "printed"],
            "depends_on": [],
        },
        {
            "id": "propulsion",
            "title": "Propulsion (motors + propellers)",
            "goal": "motor mounts, motors, and propellers",
            "part_categories": ["actuator", "motor", "propeller", "mount"],
            "depends_on": ["airframe"],
        },
        {
            "id": "power",
            "title": "Power system",
            "goal": "battery, power distribution, and wiring",
            "part_categories": ["battery", "power", "electrical", "connector"],
            "depends_on": ["airframe"],
        },
        {
            "id": "avionics",
            "title": "Avionics / flight control",
            "goal": "flight controller, ESCs, sensors, and signal wiring",
            "part_categories": ["controller", "encoder", "sensor", "electrical"],
            "depends_on": ["airframe", "propulsion", "power"],
        },
    ],
    "mechanism": [
        {
            "id": "frame",
            "title": "Structural frame / chassis",
            "goal": "base frame, brackets, and mounting plates",
            "part_categories": ["structural", "bracket", "plate", "printed", "extrusion"],
            "depends_on": [],
        },
        {
            "id": "actuation",
            "title": "Joints and drive",
            "goal": "joints, motors, transmissions, and linkages",
            "part_categories": [
                "actuator", "motor", "bearing", "gear", "belt",
                "linear_rail", "leadscrew",
            ],
            "depends_on": ["frame"],
        },
        {
            "id": "electronics",
            "title": "Electronics and wiring",
            "goal": "motor drivers, controller, encoders, connectors, and harness",
            "part_categories": [
                "controller", "motor_driver", "encoder", "connector", "electrical",
            ],
            "depends_on": ["frame", "actuation"],
        },
        {
            "id": "power",
            "title": "Power supply",
            "goal": "power supply or battery and power distribution",
            "part_categories": ["power", "battery", "connector", "electrical"],
            "depends_on": ["frame"],
        },
    ],
}


def _functional_submodules(goal: str, domain: str) -> list[dict[str, Any]]:
    """Return engineering sub-modules for a goal based on its domain."""

    template = _SUBMODULE_TEMPLATES.get(domain, _SUBMODULE_TEMPLATES["mechanism"])
    subs = []
    for entry in template:
        sub = dict(entry)
        sub["goal"] = f"{entry['goal']} for: {goal}"
        subs.append(sub)
    return subs


def _registry() -> SessionRegistry:
    return SessionRegistry()


def build_server(
    registry: SessionRegistry | None = None,
    design_registry: DesignSessionRegistry | None = None,
    *,
    workspace: str = ".",
) -> Any:
    """Construct the MCP server.  Imports the SDK lazily."""

    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "the MCP server requires the optional 'agent' extra: pip install -e '.[agent]'"
        ) from exc

    sessions = registry if registry is not None else _registry()
    designs = design_registry if design_registry is not None else DesignSessionRegistry(workspace)
    server = FastMCP(SERVER_NAME, instructions=SERVER_INSTRUCTIONS)

    from physical_agent.harness_gate import (
        acknowledge_harness,
        harness_instructions_payload,
        harness_refusal_payload,
        is_open_tool,
    )

    gate_state: dict[str, Any] = {"acknowledged": None}

    @server.tool(structured_output=False)
    def get_harness_instructions() -> str:
        """The canonical Franklin harness instructions every agent must load.

        Returns the version and content hash the client must acknowledge before
        any other tool will run.
        """

        return json.dumps(
            {"ok": True, "harness": harness_instructions_payload()},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def acknowledge_harness_instructions(
        version: str,
        content_sha256: str,
        confirmed: bool = True,
    ) -> str:
        """Acknowledge the harness instructions and unlock the tool surface."""

        try:
            result = acknowledge_harness(
                version=version,
                content_sha256=content_sha256,
                confirmed=confirmed,
            )
        except ValueError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "recovery": [
                        "call get_harness_instructions and acknowledge the returned values"
                    ],
                },
                indent=2,
                default=str,
            )
        gate_state["acknowledged"] = result
        return json.dumps({"ok": True, "harness": result}, indent=2, default=str)

    # Gate every tool call at the transport boundary. Schema and orientation
    # discovery stay open; everything that mutates, verifies, simulates, or
    # produces evidence refuses until the harness instructions are acknowledged.
    #
    # The dispatch point is the CallToolRequest handler, not the public
    # `call_tool` decorator. Wrap that handler so the gate runs for every tool
    # call before any registered tool is invoked.
    _lowlevel = server._mcp_server
    from mcp.types import CallToolRequest, CallToolResult, ServerResult, TextContent

    _original_handler = _lowlevel.request_handlers.get(CallToolRequest)

    if _original_handler is not None:

        async def _gated_handler(req):
            name = getattr(getattr(req, "params", None), "name", "")
            if not is_open_tool(name) and gate_state["acknowledged"] is None:
                refusal = harness_refusal_payload(name)
                return ServerResult(
                    CallToolResult(
                        content=[
                            TextContent(
                                type="text",
                                text=json.dumps(refusal, indent=2, default=str),
                            )
                        ],
                        structuredContent=None,
                        isError=False,
                    )
                )
            return await _original_handler(req)

        _lowlevel.request_handlers[CallToolRequest] = _gated_handler

    @server.tool(structured_output=False)
    def list_fixtures() -> str:
        """List the available scenarios, including the seeded failure cases."""

        return json.dumps([item.as_dict() for item in FIXTURES.values()], indent=2, default=str)

    @server.tool(structured_output=False)
    def list_capabilities() -> str:
        """The typed operations a plan may contain, with their JSON schemas.

        grasp_block and place_block are convenience composites; move_tcp and
        set_gripper are the primitives they are built from.
        """

        return json.dumps(capability_catalogue(), indent=2, default=str)

    @server.tool(structured_output=False)
    def start_session(fixture: str = "nominal", seed: int | None = None) -> str:
        """Open a live simulation session and return its id plus initial state."""

        try:
            chosen = get_fixture(fixture)
        except ValueError as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        session = sessions.create(
            chosen.scene,
            seed=chosen.seed if seed is None else seed,
            fixture=chosen.name,
            block_position_jitter_m=chosen.block_position_jitter_m,
        )
        return json.dumps(
            {
                "ok": True,
                "session_id": session.session_id,
                "fixture": chosen.name,
                "description": chosen.description,
                "state": session.observe(),
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def describe_session(session_id: str) -> str:
        """Objective, workspace limits, gripper limits, and pinned backend."""

        return _guard(sessions, session_id, lambda item: item.describe())

    @server.tool(structured_output=False)
    def observe(session_id: str) -> str:
        """Measured world state. The only source of truth about the scene."""

        return _guard(sessions, session_id, lambda item: item.observe())

    @server.tool(structured_output=False)
    def execute(session_id: str, plan: list[dict[str, Any]]) -> str:
        """Validate and run a typed plan on the session's live simulator.

        Returns per-operation outcomes, a structured failure cause with
        evidence when something goes wrong, and whether the objective is now
        satisfied. Does not reset the world.
        """

        return _guard(sessions, session_id, lambda item: item.execute(plan))

    @server.tool(structured_output=False)
    def judge(session_id: str) -> str:
        """Evaluate the objective against current measured state."""

        return _guard(sessions, session_id, lambda item: item.judge())

    @server.tool(structured_output=False)
    def reset_session(session_id: str) -> str:
        """Return the world to its seeded initial state."""

        return _guard(sessions, session_id, lambda item: item.reset())

    @server.tool(structured_output=False)
    def save_transcript(session_id: str, path: str, recorded_by: str = "model") -> str:
        """Write the recorded tool-call transcript for deterministic replay.

        Leave recorded_by as "model" when an agent chose these actions. Set it
        to "scripted" only when deterministic code produced them — the two are
        not interchangeable as evidence.
        """

        from physical_agent.task.episodes import save_episode

        def _save(session: Any) -> dict[str, Any]:
            transcript = session.transcript(recorded_by=recorded_by)
            target = save_episode(transcript, path)
            return {
                "path": str(target),
                "call_count": len(transcript.calls),
                "final_status": transcript.final_status,
                "recorded_by": transcript.recorded_by,
                "transcript_sha256": transcript.transcript_sha256,
            }

        return _guard(sessions, session_id, _save)

    @server.tool(structured_output=False)
    def list_episodes(workspace: str = ".") -> str:
        """List committed episodes that replay as regression tests."""

        from physical_agent.task.episodes import discover_episodes, load_episode

        entries = []
        for item in discover_episodes(workspace):
            transcript = load_episode(item)
            entries.append(
                {
                    "episode": item.name,
                    "fixture": transcript.fixture,
                    "recorded_by": transcript.recorded_by,
                    "call_count": len(transcript.calls),
                    "final_status": transcript.final_status,
                }
            )
        return json.dumps(entries, indent=2, default=str)

    @server.tool(structured_output=False)
    def replay_episode(path: str) -> str:
        """Re-execute a saved episode and report whether it reproduced."""

        from physical_agent.task.episodes import replay_episode as _replay

        try:
            return json.dumps(_replay(path), indent=2, default=str)
        except (OSError, ValueError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    # -- design layer: catalogue, assemblies, rules, build guides ---------- #

    @server.tool(structured_output=False)
    def list_designs() -> str:
        """List the sample assemblies available to inspect and analyse."""

        from physical_agent.hardware.samples import SAMPLES, build_sample

        entries = []
        for name in sorted(SAMPLES):
            manifest = build_sample(name).manifest()
            entries.append(
                {
                    "design": name,
                    "name": manifest["name"],
                    "description": manifest["description"],
                    "instance_count": manifest["instance_count"],
                    "size_m": manifest["size_m"],
                }
            )
        return json.dumps(entries, indent=2, default=str)

    @server.tool(structured_output=False)
    def analyse_design(design: str, applied_load_kg: float = 30.0) -> str:
        """Run every design rule: interference, stability, deflection, access.

        Verdicts are computed from geometry. Nothing here accepts an opinion
        about whether a design is sound.
        """

        from physical_agent.hardware.analysis import analyse
        from physical_agent.hardware.samples import SAMPLES, build_sample
        from physical_agent.hardware.sequence import plan_build

        if design not in SAMPLES:
            return json.dumps(
                {"ok": False, "error": f"unknown design {design!r}", "available": sorted(SAMPLES)}
            )
        assembly = build_sample(design)
        report = analyse(assembly, applied_load_kg=applied_load_kg)
        plan = plan_build(assembly)
        return json.dumps(
            {
                "ok": report["passed"] and plan.passed,
                "analysis": report,
                "build_plan": plan.as_dict(),
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def simulate_design(design: str, lateral_push_n: float = 0.0, payload_kg: float = 0.0) -> str:
        """Compile a design to MJCF and stand it up under gravity in MuJoCo.

        Tests standing, tipping and sliding of the assembled envelope. Joints
        are welded, so it says nothing about fastener strength.
        """

        from physical_agent.hardware.mjcf import simulate_assembly
        from physical_agent.hardware.samples import SAMPLES, build_sample

        if design not in SAMPLES:
            return json.dumps({"ok": False, "error": f"unknown design {design!r}"})
        result = simulate_assembly(
            build_sample(design),
            duration_s=2.0,
            lateral_push_n=lateral_push_n,
            payload_kg=payload_kg,
        )
        return json.dumps(
            {"ok": result.upright and result.settled, **result.as_dict()},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def build_guide(design: str) -> str:
        """The ordered build sequence, with fastener access checked per step."""

        from physical_agent.hardware.samples import SAMPLES, build_sample
        from physical_agent.hardware.sequence import build_guide_markdown

        if design not in SAMPLES:
            return json.dumps({"ok": False, "error": f"unknown design {design!r}"})
        return build_guide_markdown(build_sample(design))

    @server.tool(structured_output=False)
    def shopping_list(design: str) -> str:
        """What to type into McMaster/MISUMI for a named sample (no prices)."""

        from physical_agent.hardware.samples import SAMPLES, build_sample
        from physical_agent.hardware.sourcing import shopping_list_markdown

        if design not in SAMPLES:
            return json.dumps({"ok": False, "error": f"unknown design {design!r}"})
        return shopping_list_markdown(build_sample(design))

    @server.tool(structured_output=False)
    def sweep_design(design: str, parameter: str, start: float, stop: float, steps: int = 5) -> str:
        """Sweep one parameter and report the range that passes every rule."""

        from physical_agent.hardware.samples import chair, desk
        from physical_agent.hardware.variants import sweep

        builders = {"desk": desk, "chair": chair}
        if design not in builders:
            return json.dumps(
                {"ok": False, "error": f"cannot sweep {design!r}", "available": sorted(builders)}
            )
        if steps < 2:
            return json.dumps({"ok": False, "error": "steps must be >= 2"})
        increment = (stop - start) / (steps - 1)
        values = [start + increment * index for index in range(steps)]
        try:
            report = sweep(builders[design], parameter, values, design=design)
        except TypeError as exc:
            return json.dumps(
                {"ok": False, "error": f"{parameter!r} is not a parameter of {design!r}: {exc}"}
            )
        return json.dumps(report.as_dict(), indent=2, default=str)

    # -- mutable design sessions: import, place, collide, persist ---------- #

    @server.tool(structured_output=False)
    def open_design_session(
        sample: str | None = None,
        path: str | None = None,
    ) -> str:
        """Open a live editable design session.

        Pass neither argument for an empty assembly, ``sample`` for a built-in
        design (desk, chair, gantry_frame, …), or ``path`` for a saved document.
        """

        if sample and path:
            return json.dumps({"ok": False, "error": "pass sample or path, not both"})
        try:
            if sample:
                session = designs.create_from_sample(sample)
            elif path:
                session = designs.open_document(path)
            else:
                session = designs.create()
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps(session.inspect(), indent=2, default=str)

    @server.tool(structured_output=False)
    def get_articulated_structure_schema() -> str:
        """JSON Schema for generic branched rigid-link structures.

        A site's local +Z is its mating and joint axis. Revolute limits and
        poses are radians; prismatic values and all geometry are metres.
        """

        from physical_agent.hardware.articulated_structure import (
            articulated_structure_schema,
        )

        return json.dumps(
            {
                "ok": True,
                "schema": articulated_structure_schema(),
                "units": {"length": "m", "angle": "rad", "mass": "kg"},
                "morphology": "agent_supplied",
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_simulation_system_schema() -> str:
        """Return the morphology-neutral simulator contract and action schemas."""

        from physical_agent.sim import (
            debug_simulation_episode_schema,
            physical_action_schema,
            physical_system_schema,
            simulation_episode_schema,
        )

        return json.dumps(
            {
                "ok": True,
                "system_schema": physical_system_schema(),
                "action_schema": physical_action_schema(),
                "episode_schema": simulation_episode_schema(),
                "debug_schema": debug_simulation_episode_schema(),
                "adapters": [
                    "mujoco_blockmove_v1",
                    "mujoco_authored_assembly_v1",
                    "mujoco_live_assembly_v1",
                ],
                "units": {"length": "m", "angle": "rad", "mass": "kg", "time": "s"},
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_simulation_episode(
        contract: dict[str, Any],
        actions: list[dict[str, Any]],
        seed: int | None = None,
    ) -> str:
        """Run a typed physical-system episode through a deterministic plant.

        The model proposes the contract and typed actions. The registered
        adapter compiles the selected plant, measures the resulting state, and
        supplies the objective verdict. A green response is simulator evidence,
        not physical validation.
        """

        from physical_agent.sim import SimulationDirectorError, run_physical_episode

        try:
            episode = run_physical_episode(contract, actions, seed=seed)
        except SimulationDirectorError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "failure": exc.failure.as_dict(),
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        return json.dumps(
            {
                "ok": episode.status == "success",
                "episode": episode.as_dict(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def replay_simulation_episode(
        episode: dict[str, Any],
        contract: dict[str, Any],
    ) -> str:
        """Replay a recorded typed episode without an LLM or network."""

        from physical_agent.sim import replay_physical_episode

        report = replay_physical_episode(episode, contract)
        return json.dumps(
            {
                "ok": report.identical,
                "replay": report.as_dict(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def debug_simulation_episode(
        episode: dict[str, Any],
        operation: str = "timeline",
        index: int = 0,
        breakpoints: list[dict[str, Any]] | None = None,
        other_episode: dict[str, Any] | None = None,
        expected_observations: list[dict[str, Any]] | None = None,
        tolerance: float = 0.0,
    ) -> str:
        """Inspect, pause, compare, or find divergence in a recorded episode."""

        from physical_agent.sim import SimulationBreakpoint, SimulationDebugger

        debugger = SimulationDebugger(episode)
        if operation == "timeline":
            result: Any = {"timeline": [item.model_dump(mode="json") for item in debugger.timeline()]}
        elif operation == "inspect":
            result = {"point": debugger.inspect(index).model_dump(mode="json")}
        elif operation == "continue":
            result = {
                "stop": debugger.continue_until(
                    [SimulationBreakpoint.model_validate(item) for item in (breakpoints or [])]
                ).model_dump(mode="json")
            }
        elif operation == "compare":
            if other_episode is None:
                return json.dumps({"ok": False, "error": "compare requires other_episode"})
            result = {"comparison": debugger.compare(other_episode).model_dump(mode="json")}
        elif operation == "divergence":
            if expected_observations is None:
                return json.dumps({"ok": False, "error": "divergence requires expected_observations"})
            divergence = debugger.first_divergence(
                expected_observations,
                tolerance=tolerance,
            )
            result = {
                "divergence": None
                if divergence is None
                else divergence.model_dump(mode="json")
            }
        else:
            return json.dumps({"ok": False, "error": f"unknown debugger operation {operation!r}"})
        return json.dumps({"ok": True, **result, "physical_validation": False}, indent=2, default=str)

    @server.tool(structured_output=False)
    def get_gauntlet_schema() -> str:
        """Return the typed gauntlet contract, stage, and check schemas."""
        from physical_agent.hardware.gauntlet import gauntlet_schema

        return json.dumps(
            {"ok": True, "schema": gauntlet_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_gauntlet_campaign(
        contract: dict[str, Any] | None = None,
        gauntlet_id: str | None = None,
        session_id: str | None = None,
        max_repair_cycles: int | None = None,
    ) -> str:
        """Run an escalating challenge campaign over a live or fresh design.

        Built-in gauntlets: ``quadcopter_survival``, ``linear_axis_survival``.
        Scenario mutations run on scratch copies; only allowlisted repairs touch
        the live design, and previously solved checks are re-verified.
        """

        from physical_agent.hardware.gauntlet import GAUNTLETS, run_gauntlet_campaign

        try:
            if contract is None and gauntlet_id is None:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "pass contract or gauntlet_id",
                        "available": sorted(GAUNTLETS),
                    }
                )
            if contract is None:
                contract = GAUNTLETS[gauntlet_id].as_dict()
            if max_repair_cycles is not None:
                contract = dict(contract)
                contract["max_repair_cycles"] = int(max_repair_cycles)
            report = run_gauntlet_campaign(
                contract=contract,
                workspace=designs.workspace,
            )
            return json.dumps({"ok": report["ok"], "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def resume_gauntlet_campaign(artifact_path: str) -> str:
        """Resume a gauntlet artifact against the current live design session."""

        from physical_agent.hardware.gauntlet import resume_gauntlet_campaign

        try:
            report = resume_gauntlet_campaign(
                artifact_path,
                workspace=designs.workspace,
            )
            return json.dumps({"ok": report["ok"], "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_solver_schema() -> str:
        """Return the Franklin Solver contract, goal, candidate, and ranking schemas."""
        from physical_agent.hardware.franklin_solver import solver_schema

        return json.dumps(
            {"ok": True, "schema": solver_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_solver_episode(contract: dict[str, Any]) -> str:
        """Run a generate-check-evaluate solver episode over typed candidates.

        Each candidate is compiled and evaluated in an isolated scratch session
        through the deterministic verifier allowlist and optional gauntlet. The
        best candidate is selected by typed goal functions.
        """

        from physical_agent.hardware.franklin_solver import run_solver_episode

        try:
            report = run_solver_episode(contract=contract, workspace=designs.workspace)
            return json.dumps({"ok": report["ok"], "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_cognitive_loop(
        world_model: dict[str, Any] | None = None,
        goal: dict[str, Any] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        native_observations: list[dict[str, Any]] | None = None,
        use_default_bindings: bool = True,
    ) -> str:
        """Run one Franklin Cognitive Loop iteration (spec §2).

        world_model: optional WorldModel dict; if omitted a fresh model is created.
        goal: typed goal dict with id/description/requirements.
        candidates: list of candidate dicts with id/transformation/predicted/cost.
        native_observations: optional native sensor rows to ground into FEL first.
        use_default_bindings: when true (default), FEL substrate check, structural
        PhysIDE evaluation, communication-on-uncertainty, and experience compile
        are applied automatically.
        Preserves before→predicted→observed and emits Experience.
        """
        from physical_agent.hardware.cognitive_loop import CognitiveLoop
        from physical_agent.hardware.world_model import WorldModel

        try:
            world = WorldModel.model_validate(world_model) if world_model else WorldModel(model_id=f"cog_{abs(hash(str(goal))) % 100000}")
            loop = CognitiveLoop(world=world, use_default_bindings=use_default_bindings)
            if native_observations:
                loop.update_from_observations(native_observations)
            if not goal:
                return json.dumps({"ok": False, "error": "goal is required"})
            step = loop.step(
                goal=goal,
                candidates=candidates or [],
            )
            return json.dumps(
                {
                    "ok": True,
                    "loop_id": loop.loop_id,
                    "step": step.model_dump(mode="json"),
                    "world": loop.world.as_dict(),
                    "experience": loop.experiences[-1].model_dump(mode="json") if loop.experiences else None,
                    "uncertainty": loop.identify_uncertainty(),
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def unify_cognitive_substrate(
        world_model: dict[str, Any] | None = None,
        design: dict[str, Any] | None = None,
    ) -> str:
        """Project WorldModel ↔ FEL Core IR ↔ Formal English facts (unified substrate)."""
        from physical_agent.hardware.cognitive_substrate import unify_substrate

        try:
            report = unify_substrate(world=world_model, design=design)
            return json.dumps({"ok": True, "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_cognitive_substrate_schema() -> str:
        """Return cognitive substrate projection schemas."""
        from physical_agent.hardware.cognitive_substrate import substrate_schema

        return json.dumps({"ok": True, "schema": substrate_schema(), "physical_validation": False}, indent=2)

    @server.tool(structured_output=False)
    def train_native_solver_tool(
        policy_id: str = "native_solver_v1",
        feature_dim: int = 32,
        epochs: int = 8,
    ) -> str:
        """Train a compact FEL-native solver on verified solver episodes (Phase 8)."""
        from physical_agent.hardware.native_solver import train_native_solver

        try:
            report = train_native_solver(
                workspace=designs.workspace,
                policy_id=policy_id,
                feature_dim=feature_dim,
                epochs=epochs,
            )
            return json.dumps({"ok": report.get("ok", False), "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_native_solver_tool(
        policy: dict[str, Any],
        goal: dict[str, Any],
        candidates: list[dict[str, Any]],
        world_summary: dict[str, Any] | None = None,
    ) -> str:
        """Rank candidates with a trained native solver policy (propose only)."""
        from physical_agent.hardware.native_solver import run_native_solver_episode

        try:
            report = run_native_solver_episode(
                policy=policy,
                goal=goal,
                candidates=candidates,
                world_summary=world_summary,
            )
            return json.dumps({"ok": report.get("ok", False), "report": report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_native_solver_schema() -> str:
        """Return native solver policy schemas."""
        from physical_agent.hardware.native_solver import native_solver_schema

        return json.dumps({"ok": True, "schema": native_solver_schema(), "physical_validation": False}, indent=2)

    @server.tool(structured_output=False)
    def generate_environment_curriculum_tool(
        spec: dict[str, Any],
        levels: int = 3,
        seed: int = 0,
    ) -> str:
        """Generate an increasing-difficulty MuJoCo curriculum from an EnvironmentSpec."""
        from physical_agent.hardware.world_generation import EnvironmentSpec, generate_curriculum

        try:
            resolved = EnvironmentSpec.model_validate(spec)
            envs = generate_curriculum(resolved, levels=levels, seed=seed)
            return json.dumps(
                {
                    "ok": all(item.validity_passed for item in envs),
                    "environments": [item.model_dump(mode="json") for item in envs],
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_intelligent_agent_tool(
        goal: dict[str, Any],
        world_model: dict[str, Any] | None = None,
        run_creative_search: bool = False,
        creative_report: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> str:
        """Run the intelligent agent: constraints + creativity + LNN path inference.

        Infers a current→future solution path using hyperbolic univocal semantics,
        heteroclinic dynamics, liquid CfC scoring, and creative long-range edges.
        Returns solver-ready candidates. Does not set physical_validation.
        """
        from physical_agent.hardware.intelligent_agent import run_intelligent_agent

        try:
            report = run_intelligent_agent(
                goal=goal,
                world_model=world_model,
                creative_report=creative_report,
                run_creative_search=run_creative_search,
                workspace=designs.workspace,
                seed=seed,
            )
            return json.dumps({"ok": True, "report": report, "physical_validation": False}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def infer_solution_path_tool(
        goal: dict[str, Any],
        world_model: dict[str, Any] | None = None,
        creative_report: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> str:
        """Infer current→future solution paths in the world model (path inference)."""
        from physical_agent.hardware.path_inference import infer_solution_paths, persist_path_report
        from physical_agent.hardware.world_model import WorldModel

        try:
            world = (
                WorldModel.model_validate(world_model)
                if world_model
                else WorldModel(model_id=f"path_{abs(hash(str(goal))) % 100000}")
            )
            report = infer_solution_paths(
                world=world,
                goal=goal,
                creative_report=creative_report,
                seed=seed,
            )
            path = persist_path_report(report, workspace=designs.workspace)
            payload = report.as_dict()
            payload["artifact_path"] = str(path)
            return json.dumps({"ok": True, "report": payload, "physical_validation": False}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_intelligent_agent_schema() -> str:
        """Return intelligent-agent / path-inference / hyperbolic-semantics schemas."""
        from physical_agent.hardware.intelligent_agent import intelligent_agent_schema

        return json.dumps(
            {"ok": True, "schema": intelligent_agent_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def propose_simplifying_constraints_tool(
        goal: dict[str, Any],
        branching_estimate: float = 8.0,
    ) -> str:
        """Propose constraint operators that make a problem more easily solvable."""
        from physical_agent.hardware.constraint_simplify import (
            apply_constraints,
            propose_simplifying_constraints,
        )

        try:
            ops = propose_simplifying_constraints(goal, branching_estimate=branching_estimate)
            problem = apply_constraints(goal, ops, branching_estimate=branching_estimate)
            return json.dumps(
                {
                    "ok": True,
                    "operators": [op.model_dump(mode="json") for op in ops],
                    "constrained_problem": problem.as_dict(),
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def ground_observations_tool(
        native_observations: list[dict[str, Any]],
        source: str = "sensor",
    ) -> str:
        """Ground native observations into FEL WorldPatterns (spec §10).

        Preserves confidence and native_references; low confidence becomes uncertainty.
        """
        from physical_agent.hardware.world_model import ground_observations

        try:
            grounded = ground_observations(native_observations, source=source)
            return json.dumps(
                {
                    "ok": True,
                    "grounded": [item.model_dump(mode="json") for item in grounded],
                    "count": len(grounded),
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def generate_environment_tool(
        spec: dict[str, Any],
        seed: int = 0,
    ) -> str:
        """Generate a procedural environment from a FEL EnvironmentSpec (spec §13)."""
        from physical_agent.hardware.world_generation import EnvironmentSpec, generate_environment

        try:
            resolved = EnvironmentSpec.model_validate(spec)
            env = generate_environment(resolved, seed=seed)
            return json.dumps({"ok": True, "environment": env.model_dump(mode="json")}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_environment_schema() -> str:
        """Return EnvironmentSpec / GeneratedEnvironment JSON schemas."""
        from physical_agent.hardware.world_generation import environment_schema

        return json.dumps({"ok": True, "schema": environment_schema()}, indent=2, default=str)

    @server.tool(structured_output=False)
    def compile_experience_tool(
        experience: dict[str, Any],
        world_model: dict[str, Any] | None = None,
    ) -> str:
        """Compile an Experience into L1-L3 learning updates (spec §28)."""
        from physical_agent.hardware.learning import compile_experience
        from physical_agent.hardware.world_model import Experience, WorldModel

        try:
            exp = Experience.model_validate(experience)
            world = WorldModel.model_validate(world_model) if world_model else WorldModel(model_id="learn_tmp")
            updates = compile_experience(exp, world)
            return json.dumps(
                {
                    "ok": True,
                    "updates": [item.model_dump(mode="json") for item in updates],
                    "world": world.as_dict(),
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_cognitive_loop_schema() -> str:
        """Return CognitiveLoop / WorldModel / Experience schemas."""
        from physical_agent.hardware.cognitive_loop import CognitiveLoop, LoopStep
        from physical_agent.hardware.world_model import Experience, WorldModel

        return json.dumps(
            {
                "ok": True,
                "cognitive_loop": CognitiveLoop.model_json_schema(),
                "loop_step": LoopStep.model_json_schema(),
                "world_model": WorldModel.model_json_schema(),
                "experience": Experience.model_json_schema(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_physical_language_schema() -> str:
        """Return Physical Language v0.1 schema and primitive catalog."""
        from physical_agent.hardware.physical_language import physical_language_schema

        return json.dumps(
            {"ok": True, "schema": physical_language_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def check_physical_language_state(state: dict[str, Any]) -> str:
        """Validate a Physical Language v0.1 state (closed vocabulary + refs)."""
        from physical_agent.hardware.physical_language import check_physical_state

        try:
            report = check_physical_state(state)
            return json.dumps(
                {"ok": report.ok, "report": report.model_dump(mode="json")},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def compile_physical_language_state(
        state: dict[str, Any],
        model_id: str | None = None,
    ) -> str:
        """Compile a Physical Language state into a WorldModel projection."""
        from physical_agent.hardware.physical_language import compile_to_world_model

        try:
            world = compile_to_world_model(state, model_id=model_id)
            return json.dumps(
                {
                    "ok": True,
                    "world": world.as_dict(),
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def predict_physical_transition(
        state: dict[str, Any],
        action: dict[str, Any],
        counterfactual: bool = False,
    ) -> str:
        """Symbolically predict next PhysicalState from an action transition."""
        from physical_agent.hardware.physical_language import predict_transition

        try:
            report = predict_transition(state, action, counterfactual=counterfactual)
            return json.dumps(report, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def expand_physical_action_macro(
        name: str,
        actor: str,
        patient: str,
        action_id: str | None = None,
    ) -> str:
        """Expand grasp/ungrasp/place into primitive physical transitions."""
        from physical_agent.hardware.physical_language import expand_action_macro

        try:
            actions = expand_action_macro(
                name, actor=actor, patient=patient, action_id=action_id
            )
            return json.dumps(
                {
                    "ok": True,
                    "actions": [item.model_dump(mode="json") for item in actions],
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def generate_robot_curriculum_tool(
        robot_id: str = "robot",
        through_stage: str = "manipulation",
        seed: int = 0,
    ) -> str:
        """Generate ordered robot curriculum briefs (estimated; not sim-to-real)."""
        from physical_agent.hardware.physical_language import generate_robot_curriculum

        try:
            report = generate_robot_curriculum(
                robot_id=robot_id,
                through_stage=through_stage,  # type: ignore[arg-type]
                seed=seed,
            )
            return json.dumps({"ok": True, **report}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def encode_physical_language_state(
        state: dict[str, Any],
        codebook: dict[str, Any] | None = None,
    ) -> str:
        """Encode a PhysicalState into learned physical tokens (estimated)."""
        from physical_agent.hardware.physical_language_runtime import encode_physical_state

        try:
            return json.dumps(encode_physical_state(state, codebook=codebook), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def decode_physical_language_tokens(
        embedding: list[float],
        codebook: dict[str, Any],
        template_state: dict[str, Any] | None = None,
    ) -> str:
        """Decode learned tokens toward feature space / template reconstruction."""
        from physical_agent.hardware.physical_language_runtime import decode_physical_tokens

        try:
            return json.dumps(
                decode_physical_tokens(
                    embedding, codebook=codebook, template_state=template_state
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def train_physical_language_codebook(
        states: list[dict[str, Any]],
        codebook_id: str = "trained_cb",
        feature_dim: int = 64,
        token_dim: int = 16,
        seed: int = 0,
    ) -> str:
        """Train a physical-token codebook from PhysicalState examples (estimated)."""
        from physical_agent.hardware.physical_language_runtime import train_physical_codebook

        try:
            book = train_physical_codebook(
                states,
                codebook_id=codebook_id,
                feature_dim=feature_dim,
                token_dim=token_dim,
                seed=seed,
            )
            return json.dumps(
                {"ok": True, "codebook": book.model_dump(mode="json"), "physical_validation": False},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def predict_physical_transition_plant(
        state: dict[str, Any],
        action: dict[str, Any],
        backend: str = "symbolic",
        seed: int = 0,
        steps: int = 40,
        control: list[float] | None = None,
        counterfactual: bool = False,
    ) -> str:
        """Predict a transition symbolically or via analytic/MuJoCo finger plant."""
        from physical_agent.hardware.physical_language_runtime import predict_transition_with_plant

        try:
            report = predict_transition_with_plant(
                state,
                action,
                backend=backend,  # type: ignore[arg-type]
                seed=seed,
                steps=steps,
                control=control,
                counterfactual=counterfactual,
            )
            return json.dumps(report, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def inverse_plan_physical_language(
        state: dict[str, Any],
        goal_id: str | None = None,
        goal: dict[str, Any] | None = None,
        max_depth: int = 6,
        max_nodes: int = 200,
    ) -> str:
        """Inverse-plan primitive/macro actions toward a physical-language goal."""
        from physical_agent.hardware.physical_language_runtime import inverse_plan

        try:
            return json.dumps(
                inverse_plan(
                    state,
                    goal_id=goal_id,
                    goal=goal,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def reconcile_physical_sim_to_real(
        predicted: dict[str, Any],
        observed: dict[str, Any],
        evidence: list[dict[str, Any]] | None = None,
        stage: str = "grasping",
        robot_id: str = "robot",
    ) -> str:
        """Reconcile predicted vs observed PhysicalState; seal only with measured evidence."""
        from physical_agent.hardware.physical_language_runtime import reconcile_sim_to_real

        try:
            report = reconcile_sim_to_real(
                predicted,
                observed,
                evidence=evidence,
                stage=stage,
                robot_id=robot_id,
            )
            return json.dumps(
                {"ok": report.physically_closed, "report": report.model_dump(mode="json")},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def close_physical_curriculum(
        stage: str,
        predicted: dict[str, Any],
        observed: dict[str, Any],
        evidence: list[dict[str, Any]],
        robot_id: str = "robot",
    ) -> str:
        """Close a curriculum stage via measured sim-to-real evidence and regenerate briefs."""
        from physical_agent.hardware.physical_language_runtime import close_curriculum_with_evidence

        try:
            return json.dumps(
                close_curriculum_with_evidence(
                    stage=stage,  # type: ignore[arg-type]
                    predicted=predicted,
                    observed=observed,
                    evidence=evidence,
                    robot_id=robot_id,
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_physical_language_loop_tool(
        state: dict[str, Any],
        goal_id: str | None = None,
        backend: str = "symbolic",
        max_depth: int = 6,
        observe: dict[str, Any] | None = None,
        evidence: list[dict[str, Any]] | None = None,
    ) -> str:
        """Run the v1 physical-language closed loop (plan→predict→observe→update)."""
        from physical_agent.hardware.physical_language_runtime import run_physical_language_loop

        try:
            return json.dumps(
                run_physical_language_loop(
                    state,
                    goal_id=goal_id,
                    backend=backend,  # type: ignore[arg-type]
                    max_depth=max_depth,
                    observe=observe,
                    evidence=evidence,
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def search_physical_trajectory(
        state: dict[str, Any],
        actions: list[dict[str, Any]],
        counterfactual: bool = False,
    ) -> str:
        """Roll a fixed physical-language action sequence forward."""
        from physical_agent.hardware.physical_language_runtime import search_trajectory

        try:
            return json.dumps(
                search_trajectory(state, actions, counterfactual=counterfactual),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def optimize_physical_goal(
        state: dict[str, Any],
        goal_id: str | None = None,
        goal: dict[str, Any] | None = None,
        max_depth: int = 6,
        max_nodes: int = 300,
        beam: int = 8,
    ) -> str:
        """Optimize an action plan toward a physical-language goal."""
        from physical_agent.hardware.physical_language_runtime import optimize_toward_goal

        try:
            return json.dumps(
                optimize_toward_goal(
                    state,
                    goal_id=goal_id,
                    goal=goal,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                    beam=beam,
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def attribute_physical_failure(
        predicted: dict[str, Any],
        observed: dict[str, Any],
        action: dict[str, Any] | None = None,
    ) -> str:
        """Attribute residuals between predicted and observed physical states."""
        from physical_agent.hardware.physical_language_runtime import attribute_failure

        try:
            return json.dumps(
                attribute_failure(predicted, observed, action=action),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_physical_curriculum_pipeline(
        robot_id: str = "robot",
        through_stage: str = "manipulation",
        seed: int = 0,
        design_ref: str = "",
    ) -> str:
        """Declare the full robot curriculum pipeline through a stage (estimated)."""
        from physical_agent.hardware.physical_language_runtime import run_curriculum_pipeline

        try:
            return json.dumps(
                run_curriculum_pipeline(
                    robot_id=robot_id,
                    through_stage=through_stage,  # type: ignore[arg-type]
                    seed=seed,
                    design_ref=design_ref,
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def explain_for_receiver_tool(
        target_update: list[dict[str, Any]],
        receiver: dict[str, Any],
        sender: str = "franklin",
    ) -> str:
        """Generate a receiver-optimized explanation (spec §14-15).

        target_update: list of WorldPattern dicts forming the intended FEL delta.
        receiver: ReceiverModel dict with known_patterns/missing_patterns.
        """
        from physical_agent.hardware.communication import ReceiverModel, explain_for_receiver
        from physical_agent.hardware.world_model import WorldPattern

        try:
            patterns = [WorldPattern.model_validate(item) for item in target_update]
            recv = ReceiverModel.model_validate(receiver)
            act = explain_for_receiver(patterns, recv, sender=sender)
            return json.dumps({"ok": True, "act": act.model_dump(mode="json")}, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_rewrite_space_schema() -> str:
        """Finite-graph rewrite space: RCD information and future-state cone.

        Cauchy completion and the smooth-manifold limit stay missing. RCD here
        is rewrite-compression density, not Ricci-curvature-dimension.
        """
        from physical_agent.hardware.rewrite_space import rewrite_space_schema

        return json.dumps(
            {"ok": True, "schema": rewrite_space_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def measure_rewrite_information(
        example: str = "",
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        rewrite_count: int = 1,
        note: str = "",
    ) -> str:
        """World-model extent gained per graph rewrite (E=mc^2 vs small talk).

        example: emc2 | small_talk | compare. Or pass before/after graphs or
        WorldModel dicts. Not Shannon bits, not utterance count, not Ricci-CD.
        """
        from physical_agent.hardware.rewrite_space import (
            compare_information_examples,
            example_world_models,
            measure_rewrite_information as _measure,
        )

        try:
            name = (example or "").strip()
            if name == "compare":
                return json.dumps(
                    {"ok": True, **compare_information_examples()},
                    indent=2,
                    default=str,
                )
            if name in {"emc2", "small_talk"}:
                left, right, count, fixture_note = example_world_models(name)
                report = _measure(
                    left,
                    right,
                    rewrite_count=count,
                    example=name,
                    note=note or fixture_note,
                )
                return json.dumps(
                    {"ok": True, "report": report.as_dict(), "physical_validation": False},
                    indent=2,
                    default=str,
                )
            if before is None or after is None:
                raise ValueError(
                    "pass example=emc2|small_talk|compare, or both before and after graphs"
                )
            report = _measure(
                before,
                after,
                rewrite_count=rewrite_count,
                example=name,
                note=note,
            )
            return json.dumps(
                {"ok": True, "report": report.as_dict(), "physical_validation": False},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def future_state_cone(
        example: str = "agent_toy",
        graph: dict[str, Any] | None = None,
        world_model: dict[str, Any] | None = None,
        horizon: int = 2,
        max_states: int = 64,
        max_branch: int = 8,
    ) -> str:
        """Agent future-state space: reachable graphs under allowed rewrites.

        Horizon is rewrite depth, not seconds. Merge without contact stays
        outside the cone. Levin-shaped cartoon, not a biological light cone.
        """
        from physical_agent.hardware.rewrite_space import (
            example_graph,
            future_state_space,
        )
        from physical_agent.hardware.world_model import WorldModel

        try:
            if graph is not None:
                source: Any = graph
            elif world_model is not None:
                source = WorldModel.model_validate(world_model)
            elif (example or "").strip() == "agent_toy":
                source = example_graph("agent_toy")
            else:
                raise ValueError("pass graph, world_model, or example=agent_toy")
            cone = future_state_space(
                source,
                horizon=horizon,
                max_states=max_states,
                max_branch=max_branch,
            )
            return json.dumps(
                {"ok": True, "cone": cone.as_dict(), "physical_validation": False},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_neural_field_env_schema() -> str:
        """Continuous neural-field research environment schema.

        World model + field cognition + learning + preferences + action.
        Not Neuro's cortical sheet. Not physical_validation.
        """
        from physical_agent.hardware.neural_field_env import env_schema

        return json.dumps(env_schema(), indent=2, default=str)

    @server.tool(structured_output=False)
    def neural_field_env_snapshot(
        session: str = "default",
        reset: bool = False,
        backend: str = "amari",
        world: str = "discrete_causal",
        seed: int = 0,
    ) -> str:
        """Hashed snapshot of the neural-field episode (field, FEL modes, world)."""
        from physical_agent.hardware.neural_field_env.environment import (
            get_session,
            reset_session,
        )

        try:
            sess = (
                reset_session(session, seed=seed, backend_name=backend, world_kind=world)
                if reset
                else get_session(session)
            )
            return json.dumps(sess.snapshot(), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_step(session: str = "default", n_steps: int = 8) -> str:
        """Advance the field: u_t → u_{t+Δt}."""
        from physical_agent.hardware.neural_field_env.environment import handle_post

        try:
            return json.dumps(
                handle_post("/api/neural-field/step", {"session": session, "n_steps": n_steps}),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_act(session: str = "default", action: str = "") -> str:
        """Epistemic or goal-directed action in the current toy world; then learn."""
        from physical_agent.hardware.neural_field_env.environment import handle_post

        try:
            body: dict[str, Any] = {"session": session}
            if action:
                body["action"] = action
            return json.dumps(handle_post("/api/neural-field/act", body), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_oneshot(
        source: str = "heat",
        relation: str = "causes",
        target: str = "expansion",
        session: str = "default",
    ) -> str:
        """Insert A -R→ B once into the field kernel and the FEL ledger."""
        from physical_agent.hardware.neural_field_env.environment import handle_post

        try:
            return json.dumps(
                handle_post(
                    "/api/neural-field/oneshot",
                    {"session": session, "source": source, "relation": relation, "target": target},
                ),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_solve(session: str = "default", budget: int = 20) -> str:
        """Learn the hidden world while driving it toward G."""
        from physical_agent.hardware.neural_field_env.environment import handle_post

        try:
            return json.dumps(
                handle_post("/api/neural-field/solve", {"session": session, "budget": budget}),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_benchmark(level: int = 0, seed: int = 0) -> str:
        """Run one rung of the 0–7 ladder. Level 7 is declared incomplete."""
        from physical_agent.hardware.neural_field_env.environment import run_benchmark

        try:
            return json.dumps(run_benchmark(int(level), seed=int(seed)), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_arc_agi3(
        session: str = "default",
        game: str = "",
        action: str = "",
        x: int = -1,
        y: int = -1,
        suite: bool = False,
        simple: bool = False,
        probe: str = "",
        seed: int = 0,
        claim_official: bool = False,
    ) -> str:
        """Local ARC-AGI-3-format probes and nf01 demo. Not official RHAE."""
        from physical_agent.hardware.neural_field_env.environment import handle_post

        try:
            body: dict[str, Any] = {
                "session": session,
                "seed": int(seed),
                "suite": bool(suite),
                "simple": bool(simple),
                "claim_official": bool(claim_official),
            }
            if game:
                body["game"] = game
            if probe:
                body["probe"] = probe
            if action:
                body["action"] = action
            if int(x) >= 0:
                body["x"] = int(x)
            if int(y) >= 0:
                body["y"] = int(y)
            return json.dumps(
                handle_post("/api/neural-field/arc", body),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def neural_field_env_dms_pde(
        op: str = "schema",
        test: int = -1,
        seed: int = 0,
        milestone: bool = False,
        ladder: bool = False,
        search: bool = False,
        system: str = "",
        latex: str = "",
        du: str = "",
        de: str = "",
        dm: str = "",
        dv: str = "",
        params_json: str = "",
        domain: str = "",
        input_face: str = "xmin",
        output_face: str = "xmax",
        n: int = 0,
        L: float = 0.0,
        delta_r: float = 0.0,
        allow_large: bool = False,
        compile_only: bool = False,
    ) -> str:
        """DMS PDE learning benchmark: causal toys, fixed readout, Tests 0–6.

        Optional system/latex/du are restricted math or LaTeX (\\partial_t, \\nabla^2),
        not Python. domain=cube with input_face/output_face ports the plant
        (Cartesian grid, not Navier–Stokes). L and delta_r set the lattice
        (Nx=1+L/delta_r); they are not part of the PDE. No trained network
        selects actions. delta_I is software-only. Not physical_validation.
        """
        from physical_agent.hardware.neural_field_env.environment import handle_get, handle_post

        try:
            body: dict[str, Any] = {"seed": int(seed)}
            if system or latex or du or de or dm or dv or params_json or domain:
                params: dict[str, Any] = {}
                if params_json.strip():
                    params = json.loads(params_json)
                pde: dict[str, Any] = {"params": params}
                if system or latex:
                    pde["system"] = system or latex
                if du or de or dm or dv:
                    pde.update({"du": du, "de": de or "0", "dm": dm or "0", "dv": dv or "0"})
                if domain:
                    pde["domain"] = domain
                    pde["input_face"] = input_face or "xmin"
                    pde["output_face"] = output_face or "xmax"
                    if float(L) > 0:
                        pde["L"] = float(L)
                    if float(delta_r) > 0:
                        pde["delta_r"] = float(delta_r)
                    if float(L) > 0 and float(delta_r) > 0:
                        pass
                    elif int(n) > 0:
                        pde["n"] = int(n)
                    if allow_large:
                        pde["allow_large"] = True
                body["pde"] = pde
            if compile_only:
                body["compile"] = True
                return json.dumps(
                    handle_post("/api/neural-field/dms-pde", body),
                    indent=2,
                    default=str,
                )
            if search:
                body["search"] = True
                return json.dumps(
                    handle_post("/api/neural-field/dms-pde", body),
                    indent=2,
                    default=str,
                )
            if ladder or op == "ladder":
                body["ladder"] = True
                return json.dumps(
                    handle_post("/api/neural-field/dms-pde", body),
                    indent=2,
                    default=str,
                )
            if milestone or op == "milestone":
                body["milestone"] = True
                return json.dumps(
                    handle_post("/api/neural-field/dms-pde", body),
                    indent=2,
                    default=str,
                )
            if int(test) >= 0:
                body["test"] = int(test)
                return json.dumps(
                    handle_post("/api/neural-field/dms-pde", body),
                    indent=2,
                    default=str,
                )
            return json.dumps(
                handle_get("/api/neural-field/dms-pde", {"op": [op], "seed": [str(int(seed))]}),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_brain_interface_schema() -> str:
        """Non-invasive brain-interface authoring schema.

        Wearable layouts searched over a declared recording catalogue.
        Hard constraints (wearable/cost/space/biocompatibility), ranking on
        spatial, safety, temporal, cost. Not a medical device, not thought
        decoding, not physical_validation.
        """
        from physical_agent.hardware.brain_interface import brain_interface_schema

        return json.dumps(
            {"ok": True, "schema": brain_interface_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def list_brain_interface_modalities() -> str:
        """Declared non-invasive recording modalities and out-of-scope invasive rows."""
        from physical_agent.hardware.brain_interface import (
            list_brain_interface_modalities as _list,
        )

        try:
            return json.dumps(_list(), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_whole_brain_schema() -> str:
        """Whole-brain neural-field observation kernel schema.

        Atlas + delayed connectome + regional masses. Cortical sheet is an
        option. EEG/ECoG/BOLD operators stay unfused. Foundation-model slot
        is missing. Not thought decoding, not implant authoring, not
        physical_validation.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded("neuro", science.neuro_observation_schema),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_whole_brain_episode(
        geometry: str = "network",
        duration_s: float = 6.0,
        seed: int = 0,
    ) -> str:
        """Simulate a whole-brain plant and observe EEG, ECoG, and BOLD.

        geometry: network (default whole brain), cortical_sheet, or hybrid.
        ECoG is an observation operator, not implant CAD. Foundation model
        adapter stays missing. physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "neuro",
                science.neuro_multimodal_episode,
                geometry=str(geometry),
                duration_s=float(duration_s),
                seed=int(seed),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_brain_field_ladder_schema() -> str:
        """Eight predictive rungs plus a cognition bridge (stages 9–16).

        Every stage produces a useful hashed result. There is no complete
        brain model. Stage 3 is the first paper (field vs parcels). Stages
        9–16 are state estimation, generalization, F(u,I), slow W,
        compositional relations, learning that must explain new behavior,
        perturbation, and a desired-ΔW trajectory — not thought decoding
        and not human stimulation. M1 identifiability and M2 timescales
        insert earlier in scientific order. Human fMRI, FNO, subject MRI
        stay missing.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded("neuro", science.neuro_field_ladder_schema),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_brain_field_ladder(
        stage: int | str | None = None,
        through: int | None = None,
        seed: int = 0,
        n: int = 10,
    ) -> str:
        """Run one ladder stage or stages 1..through.

        Omit both stage and through to refuse a complete-brain run.
        through=3 is the synthetic first-paper control. through=8 is the
        predictive field program. through=16 adds the cognition bridge
        (and inserts M1 identifiability / M2 timescales in scientific order).
        Stage 16 maps a desired ΔW to an experience trajectory, not an
        encoder. Human recordings are not bound.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "neuro",
                science.neuro_field_ladder_run,
                stage=stage,
                through=through,
                seed=int(seed),
                n=int(n),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_fbfm_schema() -> str:
        """Multiscale Brain Foundation Model schema.

        Scale hierarchy, coupling C/A, coefficient map G, evidence by
        scale, and the experiment list. Experiment 0 is the first
        experiment. physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded("neuro", science.neuro_fbfm_schema),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_fbfm_experiment0(seed: int = 0, n: int = 8) -> str:
        """Run MBFM Experiment 0: recover a known coupled (u, W) field.

        Scores future-state RMSE against persistence and parcels and
        returns a hashed artifact. physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "neuro",
                science.neuro_fbfm_experiment0,
                seed=int(seed),
                n=int(n),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_fbfm_experiment(experiment: str = "0", seed: int = 0, n: int = 8) -> str:
        """Run an MBFM experiment (0–6 or all) on the synthetic hierarchy.

        Fits operators (SINDy / lstsq / SGD). physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "neuro",
                science.neuro_fbfm_experiment,
                experiment=experiment,
                seed=int(seed),
                n=int(n),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_interface_catalogue() -> str:
        """Candidate physical couplings for a brain transducer.

        Start from the table, not a device. Qualitative columns are
        declared. v0 physics: EEG, ultrasound, acousto-electric.
        Not a medical device, not physical_validation.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded("interface", science.interface_catalogue),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_interface_analyze(
        mechanism: str = "acoustoelectric",
        mode: str = "neural_passive",
        frequency_hz: float = 5e5,
        aperture_m: float = 0.05,
        focal_depth_m: float = 0.03,
        p_water_pa: float = 1e6,
        duty_cycle: float = 0.01,
        effect: str = "",
        material: str = "",
        length_m: float = 0.01,
        finesse: float = 1.0,
        optical_power_w: float = 1e-3,
    ) -> str:
        """One coupling → estimated SNR, resolution, depth, safety.

        acoustoelectric mode=neural_passive is the BCI hypothesis.
        injected_current is AET, not a neural decoder.
        Optoelectronics: mechanism=opm or electrooptic, or
        mechanism=optoelectronic with effect=opm|pockels|faraday.
        Light stays outside the brain. Verdict keep / refine / discard /
        missing_model. physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "interface",
                science.interface_analyze,
                str(mechanism),
                mode=str(mode),
                frequency_hz=float(frequency_hz),
                aperture_m=float(aperture_m),
                focal_depth_m=float(focal_depth_m),
                p_water_pa=float(p_water_pa),
                duty_cycle=float(duty_cycle),
                effect=(str(effect) or None),
                material=str(material),
                length_m=float(length_m),
                finesse=float(finesse),
                optical_power_w=float(optical_power_w),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_interface_search(mechanism: str = "acoustoelectric") -> str:
        """Small grid search over AE or optoelectronic couplings.

        mechanism=acoustoelectric or optoelectronic. Ranks estimated SNR.
        discards hopeless rows. physical_validation is false.
        """
        from physical_agent.hardware import science_modules as science

        return json.dumps(
            science.guarded(
                "interface",
                science.interface_search,
                mechanism=str(mechanism),
            ),
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_model_discovery_schema() -> str:
        """Franklin Model Discovery Engine schema.

        Data in → ranked executable equations out. Searches model
        structure (SINDy / Weak-SINDy IBP / evolutionary / beam).
        Latent-field discovery is named, not implemented.
        physical_validation is false on synthetic recovery.
        """
        from physical_agent.model_discovery.spec import program_schema

        return json.dumps(program_schema(), indent=2, default=str)

    @server.tool(structured_output=False)
    def run_model_discovery(
        benchmark: str = "oscillator",
        backend: str = "sparse_library",
        seed: int = 0,
    ) -> str:
        """Discover ODE or PDE equations on a synthetic benchmark.

        Use benchmark=all for the v0.1 gate, failure-ladder for constructed
        failures, latent-gap for the named unsolved program.
        physical_validation is false.
        """
        from physical_agent.model_discovery.program import run_benchmark, run_suite

        if str(benchmark) == "all":
            payload = run_suite(backend=str(backend), seed=int(seed))
        else:
            payload = run_benchmark(str(benchmark), backend=str(backend), seed=int(seed))
        return json.dumps(payload, indent=2, default=str)

    @server.tool(structured_output=False)
    def get_relational_motifs_schema() -> str:
        """Pure Relational Dynamical Motif Learner schema (v0.1).

        data → pure relations → RCD motifs. Not a world model.
        physical_validation is false. Φ / G~D is provisional.
        """
        from physical_agent.relational_motifs.spec import program_schema

        return json.dumps(program_schema(), indent=2, default=str)

    @server.tool(structured_output=False)
    def run_relational_motifs(benchmark: str = "all", seed: int = 0) -> str:
        """Synthetic RCD motif suite: latent, hierarchy, transfer, or all.

        Tries to recover unlabeled hidden systems. Not physical validation.
        """
        from physical_agent.relational_motifs.program import run

        payload = run(str(benchmark), seed=int(seed))
        return json.dumps(payload, indent=2, default=str)

    @server.tool(structured_output=False)
    def design_brain_interface(
        wearable_required: bool = True,
        max_cost_usd: float | None = None,
        max_envelope_m3: float | None = None,
        allow_hemodynamic_proxy: bool = True,
        allow_hybrids: bool = True,
        skin_contact_allowed: bool = True,
        weight_spatial: float = 0.30,
        weight_safety: float = 0.30,
        weight_temporal: float = 0.20,
        weight_cost: float = 0.20,
        seed: int = 0,
        compile_assembly: bool = True,
        note: str = "",
    ) -> str:
        """Author a non-invasive wearable brain-interface candidate.

        Searches channel count, montage, and hoop geometry against declared
        coupling floors. Compiles a headset assembly summary. Stimulation and
        invasive arrays are refused. Hypothesized couplings stay missing and
        cannot win. Scores are computed from declared ranges plus layout
        spacing; layout cannot beat the physics floor.
        """
        from physical_agent.hardware.brain_interface import (
            design_brain_interface as _design,
        )

        try:
            report = _design(
                {
                    "wearable_required": wearable_required,
                    "max_cost_usd": max_cost_usd,
                    "max_envelope_m3": max_envelope_m3,
                    "allow_hemodynamic_proxy": allow_hemodynamic_proxy,
                    "allow_hybrids": allow_hybrids,
                    "skin_contact_allowed": skin_contact_allowed,
                    "weight_spatial": weight_spatial,
                    "weight_safety": weight_safety,
                    "weight_temporal": weight_temporal,
                    "weight_cost": weight_cost,
                    "seed": seed,
                    "compile_assembly": compile_assembly,
                    "note": note,
                }
            )
            return json.dumps(
                {"ok": True, "report": report.as_dict(), "physical_validation": False},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_problem_solver_schema() -> str:
        """Goal-directed graph working memory schema (Problem Solver MVP 0).

        Working graph is authoritative. LLM is a candidate generator, not the
        loop. Hypothetical states never become world-model facts.
        """
        from physical_agent.hardware.problem_solver import problem_solver_schema

        return json.dumps(
            {
                "ok": True,
                "schema": problem_solver_schema(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_problem_solver(
        fixture: str = "ball-color",
        episode: dict[str, Any] | None = None,
        limits: dict[str, Any] | None = None,
        world_model: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> str:
        """Search candidate states over a working graph.

        MVP fixture ball-color: Ball ∈ {Red, Blue, Green}; observe Red.empty;
        prune Red; remaining colours stay hypothetical. No LLM required.
        """
        from physical_agent.hardware.problem_solver import run_problem_solver as _run
        from physical_agent.hardware.world_model import WorldModel

        try:
            world = WorldModel.model_validate(world_model) if world_model else None
            report = _run(
                fixture=fixture,
                episode=episode,
                limits=limits,
                world_model=world,
                seed=seed,
            )
            return json.dumps(
                {"ok": True, "report": report.as_dict(), "physical_validation": False},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def judge_geometry(session_id: str) -> str:
        """AABB geometry judge on the live design session.

        Mate-graph connectedness is not success. Returns typed residuals
        (parts_pile, multiple_world_roots, mated_bodies_separated).
        """

        return _guard_design(designs, session_id, lambda s: s.judge_geometry())

    @server.tool(structured_output=False)
    def get_control_schema() -> str:
        """Return the liquid robot-control schemas and the built-in finger skill."""
        from physical_agent.hardware.control_system import control_schema

        return json.dumps(
            {"ok": True, "schema": control_schema(), "physical_validation": False},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def train_controller(
        robot_id: str = "two_joint_finger_v1",
        skill_id: str = "finger_press",
        seed: int = 0,
        horizon: int = 60,
        hidden_units: int = 16,
    ) -> str:
        """Train and evaluate a compact CfC liquid controller for a robot skill.

        Imitation-bootstraps from a PID expert, applies a lightweight
        policy-gradient step, saves the policy, and returns honest evaluation
        (success rate may be low for the prototype).
        """

        from physical_agent.hardware.control_system import train_finger_controller

        try:
            report = train_finger_controller(
                robot_id=robot_id,
                skill_id=skill_id,
                seed=seed,
                horizon=horizon,
                hidden_units=hidden_units,
                workspace=designs.workspace,
            )
            return json.dumps(
                {
                    "ok": True,
                    "policy_id": report["policy_id"],
                    "policy_artifact_path": report["policy_artifact_path"],
                    "evaluation": report["evaluation"],
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def compile_articulated_structure(
        session_id: str,
        specification: dict[str, Any] | None = None,
        specification_path: str | None = None,
    ) -> str:
        """Compile an arbitrary link/joint graph into the live design.

        The operation is atomic and recorded. It rejects missing links or
        sites, duplicate parents, cycles, disconnected branches, degenerate
        frames, invalid limits, and out-of-range poses before session mutation.

        Pass ``specification_path`` instead of ``specification`` to read the
        spec from a JSON file — a humanoid's is tens of kilobytes, and putting
        it in a file makes it editable, diffable, and recompilable by name.

        Link geometry is constructive: each solid takes ``operation`` of
        ``add`` or ``cut``, so bolt holes, bores and pockets are real. A cut
        cylinder with a ``designation`` ("M4") becomes a hole port, which is
        what ``fastener_schedule`` derives bolt patterns from. A link may
        instead supply ``part_design`` — the same feature tree
        ``model_custom_part`` authors — and keep its sites and joints.

        Authored evidence (requirements, nets, homing, torques, loads) survives
        the recompile, so iterating a structure does not mean re-declaring
        every contract afterwards.
        """

        return _guard_design(
            designs,
            session_id,
            lambda session: session.compile_articulated_structure(
                specification, specification_path=specification_path
            ),
        )

    @server.tool(structured_output=False)
    def inspect_articulated_structure(session_id: str) -> str:
        """Verify the live design's link topology and evidence readiness."""

        from physical_agent.hardware.articulated_structure import (
            inspect_articulated_structure as inspect_structure,
        )

        return _guard_design(
            designs,
            session_id,
            lambda session: inspect_structure(session.editor.assembly),
        )

    @server.tool(structured_output=False)
    def get_actuation_program_schema() -> str:
        """JSON Schema for morphology- and product-neutral actuation graphs."""

        from physical_agent.hardware.actuation_program import (
            actuation_program_schema,
        )

        return json.dumps(
            {
                "ok": True,
                "schema": actuation_program_schema(),
                "units": {
                    "length": "m",
                    "angle": "rad",
                    "effort_rotary": "N*m",
                    "effort_linear": "N",
                },
                "morphology": "agent_supplied",
                "technology": "free_label",
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def compile_actuation_program(
        session_id: str,
        specification: dict[str, Any] | None = None,
        specification_path: str | None = None,
    ) -> str:
        """Atomically compile actuator paths onto existing movable joints.

        ``specification_path`` reads the program from a JSON file instead of
        taking it inline.
        """

        return _guard_design(
            designs,
            session_id,
            lambda session: session.compile_actuation_program(
                specification, specification_path=specification_path
            ),
        )

    @server.tool(structured_output=False)
    def inspect_actuation_program(session_id: str) -> str:
        """Inspect actuation coverage, mechanics, hashes, and missing evidence."""

        from physical_agent.hardware.actuation_program import (
            inspect_actuation_program as inspect_program,
        )

        return _guard_design(
            designs,
            session_id,
            lambda session: inspect_program(session.editor.assembly),
        )

    @server.tool(structured_output=False)
    def get_codesign_schema() -> str:
        """JSON Schema for the morphology-to-qualified-design compiler."""

        from physical_agent.hardware.codesign import codesign_schema

        return json.dumps(
            {
                "ok": True,
                "schema": codesign_schema(),
                "workflow": [
                    "requirements_to_structure",
                    "load_grounded_drive_selection",
                    "physical_module_interposition",
                    "installed_mass_rebuild",
                    "tendon_and_tactile_compile",
                    "requirements_packaging_structure_verification",
                ],
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def compile_codesign(
        session_id: str,
        specification: dict[str, Any] | None = None,
        specification_path: str | None = None,
        carry_authored_evidence: bool = True,
    ) -> str:
        """Atomically compile and iterate one complete physical co-design program.

        Operates on the live session: the compiled design replaces the
        assembly, but the author's own evidence — requirements, nets, homing
        procedures, fastener torques, structural loads and waivers — is carried
        across, so iterating a morphology no longer means saving, reopening,
        and re-declaring every contract. ``authored_evidence`` in the result
        says exactly what was restored and what the compiler kept its own
        version of.

        ``specification_path`` reads the program from a JSON file instead of
        taking it inline.
        """

        return _guard_design(
            designs,
            session_id,
            lambda session: session.compile_codesign(
                specification,
                specification_path=specification_path,
                carry_authored_evidence=carry_authored_evidence,
            ),
        )

    @server.tool(structured_output=False)
    def inspect_codesign(session_id: str) -> str:
        """Read the stored co-design source, iterations, verdicts, and hashes."""

        def _inspect(session: Any) -> dict[str, Any]:
            record = session.editor.assembly.parameter_records.get("codesign")
            return {
                "ok": isinstance(record, dict),
                "compiled": isinstance(record, dict),
                "codesign": record if isinstance(record, dict) else {},
            }

        return _guard_design(designs, session_id, _inspect)

    @server.tool(structured_output=False)
    def remove_instance(session_id: str, instance_id: str) -> str:
        """Delete one instance from the live design (recorded, undoable)."""

        return _guard_design(designs, session_id, lambda s: s.remove_instance(instance_id))

    @server.tool(structured_output=False)
    def undo_design(session_id: str) -> str:
        """Undo the last design edit in the session."""

        return _guard_design(designs, session_id, lambda s: s.undo())

    @server.tool(structured_output=False)
    def redo_design(session_id: str) -> str:
        """Redo a previously undone design edit."""

        return _guard_design(designs, session_id, lambda s: s.redo())

    @server.tool(structured_output=False)
    def analyse_session(
        session_id: str,
        applied_load_kg: float = 30.0,
        detail: bool = False,
    ) -> str:
        """Run design rules on the live assembly (not a named sample).

        Returns a summary: the verdict, the counts, and every finding that did
        *not* pass. The passing detail — thousands of pair findings on a large
        design, tens of kilobytes of it — is stored and reachable through
        ``detail_handle`` with ``fetch_detail``. Set ``detail=true`` to get the
        whole report inline instead.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.analyse(applied_load_kg=applied_load_kg, detail=detail),
        )

    @server.tool(structured_output=False)
    def fetch_detail(detail_handle: str, path: str = "") -> str:
        """Retrieve the full evidence behind a summarised result.

        ``path`` walks the stored payload by dotted key or list index —
        ``"analysis.interference.findings"``, ``"analysis.interference.findings.0"``
        — so a specific fault can be pulled without the rest. A path that does
        not exist reports what *is* there at the point it got lost, rather than
        an empty result that would read like "nothing was wrong".
        """

        from physical_agent.hardware.digest import fetch_detail as _fetch

        return json.dumps(_fetch(detail_handle, path), indent=2, default=str)

    @server.tool(structured_output=False)
    def analyse_printability(
        session_id: str,
        instance_id: str | None = None,
        profile: str | None = None,
        stamp: bool = True,
    ) -> str:
        """Recommend FFF bed orientation for printed/custom parts.

        Sweeps six axis-aligned bed normals, measures mesh overhang, estimates
        support volume, and optionally stamps checks onto the part so fab gates
        use measured evidence. Not a slicer; bridge detection stays missing.
        Leave instance_id unset to analyse every printed/custom instance.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.analyse_printability(
                instance_id=instance_id,
                profile=profile,
                stamp=stamp,
            ),
        )

    @server.tool(structured_output=False)
    def simulate_session(
        session_id: str,
        lateral_push_n: float = 0.0,
        payload_kg: float = 0.0,
        duration_s: float = 2.0,
    ) -> str:
        """Compile the live design to MJCF and stand it up in MuJoCo."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.simulate(
                lateral_push_n=lateral_push_n,
                payload_kg=payload_kg,
                duration_s=duration_s,
            ),
        )

    @server.tool(structured_output=False)
    def build_guide_session(session_id: str) -> str:
        """Generate an ordered build guide from the live design."""

        return _guard_design(designs, session_id, lambda s: s.build_guide())

    @server.tool(structured_output=False)
    def shopping_list_session(session_id: str) -> str:
        """What to type into McMaster/MISUMI for the live design (no prices)."""

        return _guard_design(designs, session_id, lambda s: s.shopping_list())

    @server.tool(structured_output=False)
    def save_design_transcript(
        session_id: str,
        path: str | None = None,
        recorded_by: str = "model",
    ) -> str:
        """Persist the design-edit episode so it can be replayed without the agent.

        Leave recorded_by as "model" when an agent chose these actions. Set it
        to "scripted" only for harness-generated fixtures that must not be
        mistaken for model evidence.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.save_transcript(path=path, recorded_by=recorded_by),
        )

    @server.tool(structured_output=False)
    def replay_design_transcript(path: str) -> str:
        """Re-execute a saved design transcript against a fresh session."""

        from physical_agent.hardware.design_session import (
            replay_design_transcript as _replay,
        )

        try:
            return json.dumps(
                _replay(path, workspace=designs.workspace),
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    @server.tool(structured_output=False)
    def import_geometry(
        session_id: str,
        path: str,
        instance_id: str | None = None,
        part_id: str | None = None,
        position_m: list[float] | None = None,
        rotation_deg: list[float] | None = None,
    ) -> str:
        """Load STEP, STL, or DXF geometry and place it.

        STEP is B-rep; STL is a triangle soup; DXF is a millimetre XY profile
        padded into a thin custom part. Not kerf-aware CAM.
        """

        def _run(session: Any) -> dict[str, Any]:
            pos = tuple(position_m) if position_m is not None else (0.0, 0.0, 0.0)
            rot = tuple(rotation_deg) if rotation_deg is not None else (0.0, 0.0, 0.0)
            if len(pos) != 3 or len(rot) != 3:
                return {"ok": False, "error": "position_m and rotation_deg need 3 values"}
            return session.import_geometry(
                path,
                instance_id=instance_id,
                part_id=part_id,
                position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                rotation_deg=(float(rot[0]), float(rot[1]), float(rot[2])),
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def list_parts(query: str = "", category: str = "") -> str:
        """Search the standard-parts library.

        Returns every builder that can be placed, with its category, the
        published standard it follows, envelope and estimated mass, optional
        grounded catalogue examples from the printer-axis inventory, the
        variants it accepts, and the parameters it takes. Filter with a
        free-text query and/or an exact category.
        """

        from physical_agent.hardware.editor import builder_specs

        needle = query.strip().lower()
        wanted = category.strip().lower()
        entries = []
        for spec in builder_specs():
            haystack = (f"{spec.builder} {spec.label} {spec.standard} {spec.category}").lower()
            if needle and needle not in haystack:
                continue
            if wanted and spec.category.lower() != wanted:
                continue
            entries.append(
                {
                    "builder": spec.builder,
                    "label": spec.label,
                    "category": spec.category,
                    "standard": spec.standard,
                    "source": spec.source,
                    "envelope_mm": spec.envelope_mm,
                    "mass_kg_estimated": spec.mass_kg_estimated,
                    "parameters": [
                        {
                            "name": item.name,
                            "kind": item.kind,
                            "default": item.default,
                            "choices": item.choices,
                            "unit": item.unit,
                        }
                        for item in spec.parameters
                    ],
                }
            )
        return json.dumps(
            {
                "ok": True,
                "count": len(entries),
                "filtered_from": len(builder_specs()),
                "parts": entries,
                "sourcing": {
                    "status": "unsourced",
                    "note": (
                        "standard designations and nominal dimensions only; "
                        "no manufacturer, part number, or availability"
                    ),
                },
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def add_part(
        session_id: str,
        builder: str,
        parameters: dict[str, Any] | None = None,
        instance_id: str | None = None,
        position_m: list[float] | None = None,
        rotation_deg: list[float] | None = None,
    ) -> str:
        """Place a standard part from the library into a design session.

        ``builder`` is a name from list_parts. Returns the new instance id, its
        exact world transform, and the scene digest before and after, so the
        caller can confirm the design actually changed.
        """

        def _run(session: Any) -> dict[str, Any]:
            pos = tuple(position_m) if position_m is not None else (0.0, 0.0, 0.0)
            rot = tuple(rotation_deg) if rotation_deg is not None else (0.0, 0.0, 0.0)
            if len(pos) != 3 or len(rot) != 3:
                return {
                    "ok": False,
                    "error": "position_m and rotation_deg need 3 values each",
                }
            return session.add_catalogue_part(
                builder,
                parameters or {},
                instance_id=instance_id,
                position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                rotation_deg=(float(rot[0]), float(rot[1]), float(rot[2])),
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def get_part(session_id: str, instance_id: str) -> str:
        """The exact placement of one instance: position, rotation, envelope.

        Full float precision, measured from the solved assembly rather than
        echoed back from whatever was last requested.
        """

        return _guard_design(designs, session_id, lambda s: s.part_state(instance_id))

    @server.tool(structured_output=False)
    def inspect_design(session_id: str) -> str:
        """List instances and their world transforms in a design session."""

        return _guard_design(designs, session_id, lambda s: s.inspect())

    @server.tool(structured_output=False)
    def place_instance(
        session_id: str,
        instance_id: str,
        position_m: list[float] | None = None,
        rotation_deg: list[float] | None = None,
    ) -> str:
        """Change an instance transform programmatically."""

        def _run(session: Any) -> dict[str, Any]:
            pos = tuple(position_m) if position_m is not None else None
            rot = tuple(rotation_deg) if rotation_deg is not None else None
            if pos is not None and len(pos) != 3:
                return {"ok": False, "error": "position_m needs 3 values"}
            if rot is not None and len(rot) != 3:
                return {"ok": False, "error": "rotation_deg needs 3 values"}
            return session.place_instance(
                instance_id,
                position_m=(
                    (float(pos[0]), float(pos[1]), float(pos[2])) if pos is not None else None
                ),
                rotation_deg=(
                    (float(rot[0]), float(rot[1]), float(rot[2])) if rot is not None else None
                ),
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def mate_parts(
        session_id: str,
        child: str,
        child_port: str,
        parent: str,
        parent_port: str,
        offset_m: float = 0.0,
        roll_deg: float = 0.0,
        slide_m: list[float] | None = None,
        joint: str = "fixed",
        joint_axis: str = "z",
        limits: list[float] | None = None,
        role: str = "tree",
    ) -> str:
        """Join a part to another part port-to-port.

        The child's placement is then derived from the parent rather than typed
        in world coordinates. Port names come from get_part. Incompatible ports
        and unsolvable mates are rejected rather than applied.

        Set ``joint`` to "prismatic" or "revolute" with ``limits`` to give the
        design a degree of freedom instead of a weld — that is what makes it a
        machine rather than a sculpture. A prismatic joint travels along
        ``joint_axis`` of the mating frame ("x" runs along a rail, "z" out of
        the mating face); a revolute joint always turns about "z".

        ``slide_m`` shifts the child in the mating face before the joint is
        applied — needed for side-mated links (shoulder / elbow).

        ``role="closure"`` records a loop joint without giving the child a
        second tree parent; close it with ``solve_loop_closures``.
        """

        span = tuple(limits) if limits else (0.0, 0.0)
        slide = tuple(slide_m) if slide_m else (0.0, 0.0)
        if len(slide) != 2:
            return json.dumps({"ok": False, "error": "slide_m needs two values"})
        return _guard_design(
            designs,
            session_id,
            lambda s: s.mate(
                child,
                child_port,
                parent,
                parent_port,
                offset_m=offset_m,
                roll_deg=roll_deg,
                slide_m=(float(slide[0]), float(slide[1])),
                joint=joint,
                joint_axis=joint_axis,
                limits=(float(span[0]), float(span[1])),
                role=role,
            ),
        )

    @server.tool(structured_output=False)
    def add_revolute_joint(
        session_id: str,
        name: str,
        parent: str,
        parent_port: str | None = None,
        designation: str = "6001-2RS",
        limits: list[float] | None = None,
        intent: str = "stack",
        housing_offset_m: float = 0.0,
        roll_deg: float = 0.0,
    ) -> str:
        """Library compound: add a bearing housing + bearing + shaft as one revolute.

        Dimensions follow the bearing designation (seat = OD, shaft = bore).
        Returns ``fixed`` (housing) and ``rotating`` (shaft) instance ids.
        """

        span = limits if limits is not None else [-3.0, 3.0]
        if len(span) != 2:
            return json.dumps({"ok": False, "error": "limits needs two values"})
        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_revolute_joint(
                name,
                parent,
                parent_port=parent_port,
                designation=designation,
                limits=(float(span[0]), float(span[1])),
                intent=intent,
                housing_offset_m=housing_offset_m,
                roll_deg=roll_deg,
            ),
        )

    @server.tool(structured_output=False)
    def attach_to_joint(
        session_id: str,
        joint_name: str,
        child: str,
        child_port: str = "pivot_a",
        extra_offset_m: float = 0.0,
    ) -> str:
        """Mate a part onto a library joint's output shaft, clear of the housing."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.attach_to_joint(
                joint_name,
                child,
                child_port=child_port,
                extra_offset_m=extra_offset_m,
            ),
        )

    @server.tool(structured_output=False)
    def size_drive(required_nm: float, ratio_limit: float = 8.0) -> str:
        """Pick the smallest NEMA frame + stock GT2 reduction that can hold a torque.

        Holding torque is derated; not a continuous or thermal rating. Returns
        options and a recommendation — does not place parts.
        """

        from physical_agent.hardware.drivetrain import size_drive as _size

        return json.dumps(
            {"ok": True, **_size(required_nm, ratio_limit=ratio_limit)},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def add_motor_drive(
        session_id: str,
        joint_name: str,
        frame: str = "NEMA17",
        ratio: float = 1.0,
        required_nm: float = 0.0,
        name: str | None = None,
        mount_on: str | None = None,
        mount_port: str | None = None,
        profile: str = "2020",
    ) -> str:
        """Library compound: couple/mount a stepper onto a revolute joint.

        ratio=1 uses a flexible coupling (motor coaxial with the joint shaft;
        omit mount_on). ratio>1 fits stock GT2 pulleys and requires mount_on
        for a structure-mounted motor. Returns a torque verdict against required_nm.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_motor_drive(
                joint_name,
                frame=frame,
                ratio=ratio,
                required_nm=required_nm,
                name=name,
                mount_on=mount_on,
                mount_port=mount_port,
                profile=profile,
            ),
        )

    @server.tool(structured_output=False)
    def add_motor_mount(
        session_id: str,
        parent: str,
        frame: str = "NEMA17",
        name: str | None = None,
        parent_port: str | None = None,
        profile: str = "2020",
        slide_m: list[float] | None = None,
    ) -> str:
        """Library compound: bolt a NEMA stepper to structure via a mount plate.

        A NEMA bolt pattern does not mate to a T-slot — the plate is the
        interface. Returns mount and motor instance ids.
        """

        slide = slide_m if slide_m is not None else [0.0, 0.0]
        if len(slide) != 2:
            return json.dumps({"ok": False, "error": "slide_m needs two values"})
        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_motor_mount(
                parent,
                frame=frame,
                name=name,
                parent_port=parent_port,
                profile=profile,
                slide_m=(float(slide[0]), float(slide[1])),
            ),
        )

    @server.tool(structured_output=False)
    def add_linear_axis(
        session_id: str,
        travel_m: float = 0.30,
        rail_series: str = "MGN12",
        name: str = "axis",
        wired: bool = False,
    ) -> str:
        """Library compound: screw-driven linear axis with BOM completeness.

        Places beam, rail, carriage (prismatic), SFU1204 screw/nut, NEMA17 and
        coupling. Default unwired so the BOM can be complete; wired=True adds
        driver/PSU that stay unresolved until grounded.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_linear_axis(
                travel_m=travel_m,
                rail_series=rail_series,
                name=name,
                wired=wired,
            ),
        )

    @server.tool(structured_output=False)
    def add_wrist(
        session_id: str,
        name: str = "wrist",
        forearm_length_m: float = 0.30,
        pitch_limits: list[float] | None = None,
        yaw_limits: list[float] | None = None,
        parent: str | None = None,
        parent_port: str = "slot_yp",
    ) -> str:
        """Library compound: 2-DOF pitch/yaw wrist for limb composition.

        Places a forearm stub (or mates onto ``parent``), pitch and yaw
        revolute stacks from grounded bearings, a pitch link, and a flange
        ready for a gripper subassembly. Pitch travel is limited so the flange
        clears the housing through the swept range.
        """

        pitch = pitch_limits or [-0.5, 0.5]
        yaw = yaw_limits or [-1.5, 1.5]
        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_wrist(
                name=name,
                forearm_length_m=forearm_length_m,
                pitch_limits=(float(pitch[0]), float(pitch[1])),
                yaw_limits=(float(yaw[0]), float(yaw[1])),
                parent=parent,
                parent_port=parent_port,
            ),
        )

    @server.tool(structured_output=False)
    def declare_drive(
        session_id: str,
        joint: str,
        motor: str,
        transmission: str = "ball_screw",
        lead_m: float = 0.004,
        pulley_pitch_diameter_m: float = 0.0,
        ratio: float = 1.0,
        efficiency: float = 0.9,
        coulomb_friction: float = 0.0,
        viscous_friction: float = 0.0,
        acceleration: float = 0.0,
        duty_cycle: float = 1.0,
        speed_derating: float = 1.0,
        torque_speed_curve: list[dict[str, Any]] | None = None,
    ) -> str:
        """Say which motor turns which joint, and through what.

        Needed before size_actuators can answer whether the motor is big
        enough: the required torque depends on the transmission, and nothing
        can infer a screw lead from geometry.

        Optional friction / acceleration / duty / speed_derating and an
        explicit torque_speed_curve (list of {speed_rad_s, available_fraction
        or available_nm}) are authored into the drive and compiled into the
        articulated model so sizing can measure effort curves.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.declare_drive(
                joint,
                motor,
                transmission=transmission,
                lead_m=lead_m,
                pulley_pitch_diameter_m=pulley_pitch_diameter_m,
                ratio=ratio,
                efficiency=efficiency,
                coulomb_friction=coulomb_friction,
                viscous_friction=viscous_friction,
                acceleration=acceleration,
                duty_cycle=duty_cycle,
                speed_derating=speed_derating,
                torque_speed_curve=torque_speed_curve,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def unmate_part(session_id: str, instance_id: str) -> str:
        """Release a mated part, leaving it where the mate had placed it."""

        return _guard_design(designs, session_id, lambda s: s.unmate(instance_id))

    @server.tool(structured_output=False)
    def model_custom_part(
        session_id: str,
        part_id: str,
        sketches: list[dict[str, Any]] | None = None,
        features: list[dict[str, Any]] | None = None,
        constrained_sketches: list[dict[str, Any]] | None = None,
        material: str = "6061-T6 aluminium",
        name: str = "",
        place: bool = True,
        position_m: list[float] | None = None,
        link: str | None = None,
    ) -> str:
        """Model a part the catalogue does not contain, from sketches and features.

        Pass either freehand ``sketches`` (closed loops) or
        ``constrained_sketches`` (points, lines, arcs, constraints). Constrained
        sketches are solved then compiled before the feature tree runs.

        Features are applied in order: ``pad`` / ``revolve`` add material,
        ``pocket`` / ``hole`` remove it, ``fillet`` / ``chamfer`` soften edges.

        ``link`` makes the modelled part *become* an existing instance's
        geometry, keeping that instance's sites, its mates, and its place in the
        joint graph. A featured part and a link were two subsystems, so you
        could author real geometry or put a body in the kinematic tree and never
        both; naming a link here is what joins them. The link's own sites are
        preserved and the feature tree's hole ports are added, so a link that
        gains holes gains fasteners in the build guide too.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.features import (
                PartDesign,
                build_part_design,
                save_part_design,
            )

            try:
                design = PartDesign.model_validate(
                    {
                        "id": part_id,
                        "name": name or part_id,
                        "material": material,
                        "sketches": sketches or [],
                        "constrained_sketches": constrained_sketches or [],
                        "features": features or [],
                    }
                )
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            problems = design.validate_tree()
            if problems:
                return {"ok": False, "error": "; ".join(problems), "problems": problems}

            part, report = build_part_design(design)
            if part is None:
                return {"ok": False, "error": report.failure, "steps": report.steps}

            before = session.scene_sha256()
            save_part_design(session.editor.assembly, design)
            instance_id = None
            replaced: dict[str, Any] | None = None
            if link is not None:
                from physical_agent.hardware.features import (
                    apply_design_to_link,
                )

                replaced = apply_design_to_link(session.editor.assembly, link, part, design)
                instance_id = link
            elif place:
                pos = tuple(position_m) if position_m else (0.0, 0.0, 0.0)
                instance_id = session.editor.add_imported(
                    part,
                    position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                )
            after = session.scene_sha256()
            result = {
                "ok": True,
                "part_id": part_id,
                "instance_id": instance_id,
                **report.as_dict(),
                "ports": [item.id for item in part.ports],
                "constrained": [item.last_solve for item in design.constrained_sketches],
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }
            if replaced is not None:
                result["link"] = replaced
                result["ports"] = replaced["ports"]
            return result

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_custom_sketch(
        session_id: str,
        sketch: dict[str, Any],
        iterations: int = 48,
    ) -> str:
        """Solve a constrained sketch (points, lines, constraints) in isolation."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.sketch_constraints import (
                ConstrainedSketch,
                solve_sketch,
            )

            try:
                item = ConstrainedSketch.model_validate(sketch)
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            report = solve_sketch(item, iterations=iterations)
            return {
                "ok": report.passed,
                "sketch": item.as_dict(),
                "report": report.as_dict(),
                "session_id": session.session_id,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def sculpt_part(
        session_id: str,
        name: str,
        base: dict[str, Any] | None = None,
        operations: list[dict[str, Any]] | None = None,
        material: str = "PLA",
        place: bool = True,
        position_m: list[float] | None = None,
    ) -> str:
        """Sculpt a printed part by brushing a mesh, instead of modelling it.

        For shapes whose defining quality is a surface judged by eye — a grip, a
        handle, a fairing, an ergonomic shell — where reaching the form through
        pads and pockets is the wrong tool.

        ``base`` is the primitive to start from (``sphere``, ``box``,
        ``cylinder``) and ``operations`` is the ordered list applied to it. Each
        operation is either a ``stroke`` (``brush``, world-space ``samples``,
        ``radius_m``, signed ``strength``, optional ``symmetry``) or a
        ``subdivide`` (``levels``). Brushes: ``draw``, ``inflate``, ``grab``,
        ``smooth``, ``flatten``, ``pinch``. Negative strength carves.

        The tree is stored, not the mesh, so the part is replayable and stays
        editable — but a sculpted body has no ports, no bores and no feature
        tree, so it produces no fastener or drill schedule and cannot be
        exported to STEP. Call ``analyse_sculpt`` for process checks measured
        from the geometry rather than declared.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.sculpt import (
                SculptError,
                SculptTree,
                build_sculpt_part,
                get_sculpt_bakes,
                save_sculpt,
            )

            try:
                tree = SculptTree.model_validate(
                    {
                        "name": name,
                        "base": base or {},
                        "operations": operations or [],
                        "material": material,
                    }
                )
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            assembly = session.editor.assembly
            before = session.scene_sha256()
            try:
                part, baked, rebuilt = build_sculpt_part(tree, get_sculpt_bakes(assembly).get(name))
            except SculptError as exc:
                return {"ok": False, "error": str(exc), "error_kind": "design"}

            save_sculpt(assembly, tree, baked)
            instance_id = None
            if place:
                pos = tuple(position_m) if position_m else (0.0, 0.0, 0.0)
                instance_id = session.editor.add_imported(
                    part,
                    position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                )
            after = session.scene_sha256()
            mesh = part.solids[0].mesh()
            low, high = mesh.bounds()
            return {
                "ok": True,
                "sculpt": name,
                "instance_id": instance_id,
                "triangles": mesh.triangle_count,
                "replayed": rebuilt,
                "tree_sha256": tree.tree_sha256(),
                "mesh_sha256": baked.mesh_sha256,
                "extent_m": [round(hi - lo, 5) for lo, hi in zip(low, high, strict=True)],
                "ports": [],
                "geometry": "sculpted_mesh",
                "does_not_have": [
                    "ports",
                    "bores",
                    "feature tree",
                    "STEP export",
                    "fastener or drill schedule",
                ],
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def analyse_sculpt(
        session_id: str,
        name: str,
        build_direction: list[float] | None = None,
        probes: int = 512,
    ) -> str:
        """Process checks for a sculpted part, measured from its mesh.

        The parametric generators declare their own wall thickness and overhang
        and the check compares the declaration to the profile. A sculpt has
        nothing to declare, so these come from the geometry: overhang is exact
        per triangle against the build direction, thickness is a bounded inward
        ray probe. Each check reports which kind of evidence it is — a probe
        that misses a thin wall is not the same fact as an angle, and an unknown
        thickness is reported as a failure rather than as adequacy.

        Rotate ``build_direction`` to test a different print orientation.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.printed import PrintProfile
            from physical_agent.hardware.sculpt import (
                build_cached,
                check_sculpt_printability,
                get_sculpt_bakes,
                get_sculpts,
            )

            assembly = session.editor.assembly
            trees = {item.name: item for item in get_sculpts(assembly)}
            if name not in trees:
                return {
                    "ok": False,
                    "error": f"no sculpt named {name!r}",
                    "available": sorted(trees),
                    "error_kind": "design",
                }
            mesh, _, _ = build_cached(trees[name], get_sculpt_bakes(assembly).get(name))
            direction = tuple(build_direction) if build_direction else (0.0, 0.0, 1.0)
            profile = PrintProfile()
            checks = check_sculpt_printability(
                mesh,
                profile,
                build_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
                probes=probes,
            )
            return {
                "ok": all(item.passed for item in checks),
                "sculpt": name,
                "profile": profile.name,
                "build_direction": list(direction),
                "checks": [item.model_dump(mode="json") for item in checks],
                "volume_m3": round(mesh.volume_m3(), 9),
                "physical_validation": False,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def rebuild_sculpts_tool(session_id: str) -> str:
        """Replay every stored sculpt tree and refresh what was placed from it.

        The sculpt counterpart of ``rebuild_custom_parts``. A tree whose bake is
        still current is reused rather than replayed, and the report says which
        happened so a rebuild that quietly did nothing is visible.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.sculpt import rebuild_sculpts

            before = session.scene_sha256()
            outcome = rebuild_sculpts(session.editor.assembly)
            after = session.scene_sha256()
            session.editor.revision += 1
            return {
                "ok": not outcome["failed"],
                **outcome,
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def derive_part(
        session_id: str,
        part_id: str,
        builder: str,
        references: dict[str, dict[str, Any]],
        parameters: dict[str, float] | None = None,
        material: str = "6061-T6 aluminium",
        place: bool = True,
        position_m: list[float] | None = None,
    ) -> str:
        """Define a part as a function of other parts, not as fixed numbers.

        This is how you stop drawing blind. A derived part reads geometry
        belonging to something else and rebuilds when that geometry moves, so a
        bracket keeps matching the actuator it bolts to instead of matching the
        actuator it bolted to last week.

        ``builder``: ``mounting_plate`` (inherits a referenced bolt circle),
        ``clearance_shell`` (a shell that clears a referenced envelope), or
        ``spacer`` (spans two referenced frames).

        ``references`` maps a name the builder expects to a reference:
        ``{"kind": ..., "instance_id": ..., "port_id": ..., "clearance_m": ...}``.
        Reference kinds are ``bolt_circle``, ``port_frame``, ``envelope``,
        ``swept_envelope`` and ``mate_axis``.

        ``swept_envelope`` is the one that matters for a limb: it is the volume
        a moving part occupies across its *whole* joint travel, not where it
        currently sits. A shell sized to the static envelope fouls the moment
        the joint moves.

        Call ``rebuild_derived_parts`` after changing anything upstream.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.associativity import (
                AssociativityError,
                DerivedSpec,
                build_derived,
                save_derived_spec,
            )

            try:
                spec = DerivedSpec.model_validate(
                    {
                        "part_id": part_id,
                        "builder": builder,
                        "references": references,
                        "parameters": parameters or {},
                        "material": material,
                    }
                )
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            assembly = session.editor.assembly
            before = session.scene_sha256()
            try:
                part, hashes = build_derived(assembly, spec)
            except AssociativityError as exc:
                return {"ok": False, "error": str(exc), "error_kind": "design"}

            save_derived_spec(assembly, spec)
            instance_id = None
            if place:
                pos = tuple(position_m) if position_m else (0.0, 0.0, 0.0)
                instance_id = session.editor.add_imported(
                    part,
                    position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                )
            after = session.scene_sha256()
            return {
                "ok": True,
                "part_id": part_id,
                "instance_id": instance_id,
                "builder": builder,
                "depends_on": sorted(spec.depends_on()),
                "reference_hashes": hashes,
                "ports": [item.id for item in part.ports],
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def rebuild_derived_parts(session_id: str, force: bool = False) -> str:
        """Re-resolve every derived part and refresh the ones whose inputs moved.

        Reports which references changed, so a rebuild that touched something
        unexpected is visible rather than silent. Parts whose references are
        unchanged are left alone; cyclic references are refused rather than
        iterated, because they have no fixed point.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.associativity import rebuild_derived

            before = session.scene_sha256()
            outcome = rebuild_derived(session.editor.assembly, force=force)
            after = session.scene_sha256()
            if outcome.get("rebuilt"):
                session.editor.revision += 1
            return {
                "ok": not outcome.get("failed"),
                **outcome,
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_part_fea(
        session_id: str,
        instance_id: str,
        characteristic_length_m: float = 0.006,
        load_n: list[float] | None = None,
        modes: int = 0,
    ) -> str:
        """Real FEA on a real part: gmsh OpenCASCADE mesh, CalculiX C3D10.

        Unlike the voxel path, the boundary is exact — a bore is a boolean, not
        a staircase — so a stress read near a hole is a stress near a hole.
        Validated against closed-form cantilever deflection and first bending
        frequency.

        ``modes`` above zero runs a frequency step instead of a static one and
        returns natural frequencies. That is the check a walking machine needs
        and a static deflection cannot give: a limb whose first bending mode
        sits near the control bandwidth is unstable in a way no stress result
        reveals.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.adapters.calculix_deck import (
                CalculiXError,
                solve_part,
            )
            from physical_agent.hardware.materials import MATERIALS

            assembly = session.editor.assembly
            instance = next(
                (i for i in assembly.instances if i.instance_id == instance_id),
                None,
            )
            if instance is None:
                return {
                    "ok": False,
                    "error": f"no instance {instance_id!r}",
                    "error_kind": "design",
                }
            solids = list(instance.part.solids)
            if not solids:
                return {"ok": False, "error": "instance has no solids", "error_kind": "design"}
            record = MATERIALS.get(solids[0].material)
            modulus = getattr(record, "youngs_modulus_pa", None) if record else None
            density = getattr(record, "density_kg_m3", None) if record else None
            if not modulus:
                return {
                    "ok": False,
                    "error": (
                        f"no published modulus for {solids[0].material!r}; "
                        "substituting one would be a silent default"
                    ),
                    "error_kind": "design",
                }
            if modes and not density:
                return {
                    "ok": False,
                    "error": "a modal solve needs a density",
                    "error_kind": "design",
                }
            try:
                result = solve_part(
                    solids,
                    characteristic_length_m=characteristic_length_m,
                    youngs_modulus_pa=float(modulus),
                    density_kg_m3=float(density) if density else None,
                    load_n=tuple(load_n) if load_n else (0.0, 0.0, -100.0),
                    modes=int(modes),
                )
            except CalculiXError as exc:
                return {"ok": False, "error": str(exc), "error_kind": "design"}
            return {
                "ok": True,
                "instance_id": instance_id,
                "material": solids[0].material,
                **result,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_actuator_thermal(
        session_id: str,
        model: dict[str, Any],
        duty_cycle: list[dict[str, Any]],
        ambient_c: float = 25.0,
        cycles: int = 1,
    ) -> str:
        """Whether an actuator survives a duty cycle, and what it can hold forever.

        Torque sizing says a joint holds a pose; this says for how long. For a
        walking machine that is the binding constraint — a leg sized on torque
        alone stalls when its winding reaches the insulation limit.

        ``model`` is a two-node lumped thermal model (torque constant,
        resistance, the two thermal resistances and capacities, insulation
        limit). ``duty_cycle`` is a list of ``{torque_nm, speed_rad_s,
        duration_s}`` segments. Raise ``cycles`` to run the gait long enough to
        matter: one pass over a stride is nowhere near steady state, because the
        housing time constant is in the tens of minutes.

        Also returns the continuous torque derived from the model, which is the
        figure most motor records do not publish.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.actuator_thermal import (
                DutySegment,
                ThermalModel,
                continuous_torque_nm,
                simulate_duty_cycle,
            )

            try:
                thermal = ThermalModel.model_validate(model)
                segments = [DutySegment.model_validate(s) for s in duty_cycle]
            except Exception as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if not segments:
                return {"ok": False, "error": "duty_cycle is empty"}
            run = simulate_duty_cycle(thermal, segments, ambient_c=ambient_c, cycles=cycles)
            continuous = continuous_torque_nm(thermal, ambient_c=ambient_c)
            return {
                "ok": bool(run["within_limit"]),
                "session_id": session.session_id,
                "duty": run,
                "continuous": continuous,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def declare_model_dependency(
        session_id: str,
        evidence_id: str,
        subject: str,
        quantity: str,
        note: str = "",
    ) -> str:
        """State that a piece of evidence rests on a predicted quantity.

        This edge is what lets a contradicted model have consequences. Without
        it the prediction ledger is a scoreboard: a measurement that disproves
        a model gets scored and filed, and the evidence that model produced
        stays exactly as valid as before.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.closure import declare_dependency

            dependency = declare_dependency(
                session.editor.assembly,
                evidence_id=evidence_id,
                subject=subject,
                quantity=quantity,
                note=note,
            )
            return {"ok": True, **dependency.model_dump(mode="json")}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def close_physical_loop(session_id: str) -> str:
        """Apply the consequences of every measurement taken so far.

        Contradictions invalidate the evidence that rested on the contradicted
        model and reopen the gates that consumed it — the design becomes *less*
        qualified, which is the correct direction. Agreements can grant
        ``physical_validation``, but only per claim and only when a prediction
        preceded the measurement, it agreed inside tolerance, there are at
        least three replicates, the method touched hardware, and the readings
        are hashed. Every refusal names its own reason.

        ``physical_validation`` is never granted to a design, only to a claim.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.closure import close_the_loop

            return {
                "ok": True,
                "session_id": session.session_id,
                **close_the_loop(session.editor.assembly),
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_capability(
        session_id: str,
        capability_id: str,
        request: dict[str, float],
    ) -> str:
        """Whether a registered capability covers this request.

        Three distinct answers, because they need different responses: nothing
        by that name exists, something exists but the request falls outside
        what it was shown to do, or something covers it but has not met its
        acceptance bar. "The robot failed" becomes "no capability covers a
        78 mm block".
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.capability import (
                detect_gap,
                latest_capability,
            )

            assembly = session.editor.assembly
            gap = detect_gap(assembly, capability_id=capability_id, request=request)
            if gap is None:
                capability = latest_capability(assembly, capability_id)
                return {
                    "ok": True,
                    "covered": True,
                    "capability": capability.key if capability else None,
                    "parameters": capability.parameters if capability else {},
                    "success_rate": capability.success_rate if capability else 0.0,
                }
            return {"ok": False, "covered": False, **gap.model_dump(mode="json")}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def list_registered_capabilities(session_id: str) -> str:
        """Every versioned capability artifact, with its envelope and evidence."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.capability import list_capabilities

            items = list_capabilities(session.editor.assembly)
            return {
                "ok": True,
                "capabilities": [item.model_dump(mode="json") for item in items],
                "note": (
                    "success rates are simulated unless a physical closure has "
                    "settled them; an envelope names only conditions the "
                    "capability was actually tried under"
                ),
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def rebuild_custom_parts(session_id: str) -> str:
        """Re-run every stored feature tree and refresh what uses it.

        This is what makes a modelled part parametric: edit a sketch, rebuild,
        and every placement becomes the new geometry. The volume change per
        feature is reported so a rebuild that quietly did nothing is visible.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.features import rebuild_part_designs

            before = session.scene_sha256()
            outcome = rebuild_part_designs(session.editor.assembly)
            after = session.scene_sha256()
            session.editor.revision += 1
            return {
                "ok": not outcome["failed"],
                **outcome,
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def undo_edit(session_id: str) -> str:
        """Step the design back one edit, and report what it now looks like.

        Without this an agent that makes a bad edit can only re-place the part
        by hand or throw away everything since the last save.
        """

        def _run(session: Any) -> dict[str, Any]:
            before = session.scene_sha256()
            session.editor.undo()
            after = session.scene_sha256()
            return {
                "ok": True,
                "revision": session.editor.revision,
                "can_undo": session.editor.can_undo,
                "can_redo": session.editor.can_redo,
                "instance_count": len(session.editor.assembly.instances),
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def redo_edit(session_id: str) -> str:
        """Step forward again after an undo."""

        def _run(session: Any) -> dict[str, Any]:
            before = session.scene_sha256()
            session.editor.redo()
            after = session.scene_sha256()
            return {
                "ok": True,
                "revision": session.editor.revision,
                "can_undo": session.editor.can_undo,
                "can_redo": session.editor.can_redo,
                "instance_count": len(session.editor.assembly.instances),
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_inverse_kinematics(
        session_id: str,
        instance_id: str,
        target_m: list[float],
        avoid_self_collision: bool = True,
        preferred_joints: dict[str, float] | None = None,
    ) -> str:
        """Joint values that put a part at a world point.

        Damped least squares on a numerical Jacobian, so it works on a serial
        arm rather than only on independent axes. With collision avoidance on,
        a pose that reaches the point by folding the arm through itself is
        rejected and another branch is searched for. preferred_joints uses the
        null space when the chain is redundant (more joints than task DoF).
        """

        def _run(session: Any) -> dict[str, Any]:
            if len(target_m) != 3:
                return {"ok": False, "error": "target_m needs 3 values"}
            return session.solve_inverse_kinematics(
                instance_id,
                (float(target_m[0]), float(target_m[1]), float(target_m[2])),
                avoid_self_collision=avoid_self_collision,
                preferred_joints=preferred_joints,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def set_requirements(
        session_id: str,
        requirements: list[dict[str, Any]],
    ) -> str:
        """Store acceptance contracts on the live design.

        Each item needs ``id`` and ``kind`` (see requirements kinds). Optional
        ``value``, ``subject``, ``target_m``, and ``note``. Replaces the full
        requirement list — pass every contract that should remain.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_requirements(list(requirements or [])),
        )

    @server.tool(structured_output=False)
    def apply_morphology_contract(
        session_id: str,
        contract: dict[str, Any],
    ) -> str:
        """Expand an agent-authored morphology contract into requirements.

        Accepts envelope/mass/payload/support/ZMP/DoF/travel fields and stores
        ordinary requirement records. Does not embed any body template or
        anthropometry table — values must be supplied by the caller.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.apply_morphology_contract(dict(contract or {})),
        )

    @server.tool(structured_output=False)
    def apply_duty_load_case(session_id: str, case: dict[str, Any]) -> str:
        """Stamp structural load + continuous RMS schedule from an activity case.

        Demand side only. Never invents continuous torque from stall/holding.
        activity examples: standing, walking, brisk_walking, running,
        landing_from_step, stumble_recovery.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.apply_duty_load_case(dict(case or {})),
        )

    @server.tool(structured_output=False)
    def check_joint_service(session_id: str, clearance_m: float = 0.012) -> str:
        """Service envelopes + declared cable exits for every drive stack."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_joint_service(clearance_m=clearance_m),
        )

    @server.tool(structured_output=False)
    def check_harness_through_motion(
        session_id: str,
        samples: int = 5,
        scaffold_if_missing: bool = True,
    ) -> str:
        """Measure harness route length/slack/bends across joint travel."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_harness_through_motion(
                samples=samples,
                scaffold_if_missing=scaffold_if_missing,
            ),
        )

    @server.tool(structured_output=False)
    def set_support_cycle_contract(session_id: str, contract: dict[str, Any]) -> str:
        """Store an agent-authored support-cycle contract (phases + contacts)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_support_cycle_contract(dict(contract or {})),
        )

    @server.tool(structured_output=False)
    def check_support_cycle(session_id: str, contract: dict[str, Any] | None = None) -> str:
        """Verify support-cycle contract via contact schedule or static margin."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_support_cycle(contract),
        )

    @server.tool(structured_output=False)
    def add_stack_cover(
        session_id: str,
        stack_name: str,
        instance_id: str | None = None,
        clearance_m: float = 0.003,
        wall_m: float = 0.003,
    ) -> str:
        """Place a printed cover that clears a drive stack AABB (+ cable exit)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_stack_cover(
                stack_name,
                instance_id=instance_id,
                clearance_m=clearance_m,
                wall_m=wall_m,
            ),
        )

    @server.tool(structured_output=False)
    def set_disallow_structural_waiver(session_id: str, disallow: bool = True) -> str:
        """When true, structural honesty ignores waivers — analytic/FEA must pass."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_disallow_structural_waiver(disallow),
        )

    @server.tool(structured_output=False)
    def check_mechanism_duty(session_id: str) -> str:
        """Aggregate joint service + harness ROM + support cycle + structural."""

        return _guard_design(designs, session_id, lambda s: s.check_mechanism_duty())

    @server.tool(structured_output=False)
    def hold_configuration(
        session_id: str,
        targets: dict[str, float] | None = None,
        duration_s: float = 1.0,
    ) -> str:
        """Hold joint targets on a floating base and report balance evidence.

        Requires a free-standing assembly. Pass/fail comes from MuJoCo ground
        contacts and the shared motion-balance oracle — not agent assertion.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.hold_configuration(
                {k: float(v) for k, v in (targets or {}).items()},
                duration_s=duration_s,
            ),
        )

    @server.tool(structured_output=False)
    def step_joint(
        session_id: str,
        instance_id: str,
        value: float,
        duration_s: float = 1.0,
    ) -> str:
        """Command one joint then free-base hold; return balance evidence."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.step_joint(instance_id, float(value), duration_s=duration_s),
        )

    @server.tool(structured_output=False)
    def judge_free_base(session_id: str) -> str:
        """Judge the last free-base hold from simulator state only."""

        return _guard_design(designs, session_id, lambda s: s.judge_free_base())

    @server.tool(structured_output=False)
    def observe_sensors(session_id: str) -> str:
        """Sample catalogue sensor envelopes into typed observe fields (estimated)."""

        return _guard_design(designs, session_id, lambda s: s.observe_sensors())

    @server.tool(structured_output=False)
    def run_contact_schedule(
        session_id: str,
        phases: list[dict[str, Any]],
        tip_tilt_deg: float = 35.0,
    ) -> str:
        """Open-loop multi-contact schedule: joint targets + support phases.

        Morphology-neutral. Not WBC, capture-point, or a gait generator.
        Requires a free-standing assembly. Call judge_contact_schedule after.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_contact_schedule(
                list(phases or []),
                tip_tilt_deg=tip_tilt_deg,
            ),
        )

    @server.tool(structured_output=False)
    def judge_contact_schedule(session_id: str) -> str:
        """Pass/fail from the last run_contact_schedule report only."""

        return _guard_design(designs, session_id, lambda s: s.judge_contact_schedule())

    @server.tool(structured_output=False)
    def add_rotary_drive_stack(
        session_id: str,
        joint_child: str,
        actuator_builder: str = "hobby_servo",
        gearset_builder: str = "strain_wave_gearset",
        actuator_params: dict[str, Any] | None = None,
        gearset_params: dict[str, Any] | None = None,
        mount: bool = True,
        compile_program: bool = True,
        name: str | None = None,
    ) -> str:
        """Place a morphology-neutral actuator + reduction on a joint child.

        Technology labels are free evidence strings. Unmounted stacks
        (mount=False) refuse binding with capability_status=missing.

        ``actuator_params`` / ``gearset_params`` go to the named builders
        unchanged — e.g. ``{"frame": "NEMA23"}`` for ``stepper_motor``,
        ``{"diameter_m": 0.08, "kv_rpm_per_v": 100}`` for ``brushless_motor``.
        Omit them and a fallback suited to that builder is used.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_rotary_drive_stack(
                joint_child,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
                mount=mount,
                compile_program=compile_program,
                name=name,
            ),
        )

    @server.tool(structured_output=False)
    def add_joint_module(
        session_id: str,
        parent: str,
        name: str = "joint_module",
        parent_port: str = "end_b",
        designation: str = "6001-2RS",
        mount_drive: bool = True,
        actuator_builder: str = "hobby_servo",
        gearset_builder: str = "strain_wave_gearset",
        actuator_params: dict[str, Any] | None = None,
        gearset_params: dict[str, Any] | None = None,
    ) -> str:
        """Package a nested joint module (bearing stack + drive) onto parent.

        Morphology-neutral ``joint_module`` pattern with enter/exit via the
        instance's nested_assembly. Packaging failures are explicit.

        ``actuator_params`` / ``gearset_params`` reach the builders unchanged;
        omit them for a fallback chosen to suit the builder you named.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.add_joint_module(
                name=name,
                parent=parent,
                parent_port=parent_port,
                designation=designation,
                mount_drive=mount_drive,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
            ),
        )

    @server.tool(structured_output=False)
    def check_joint_packaging(session_id: str) -> str:
        """Evaluate drive-stack packaging (mount, interference, cable, access)."""

        return _guard_design(designs, session_id, lambda s: s.check_joint_packaging())

    @server.tool(structured_output=False)
    def package_all_movable_joints(
        session_id: str,
        mount: bool = True,
        actuator_builder: str = "hobby_servo",
        gearset_builder: str = "strain_wave_gearset",
        actuator_params: dict[str, Any] | None = None,
        gearset_params: dict[str, Any] | None = None,
        compile_program: bool = True,
        clear_interference: bool = True,
    ) -> str:
        """Mount rotary drive stacks on every unpackaged revolute joint.

        Searches mount slide/offset to clear neighbouring links when
        ``clear_interference`` is true. Hobby continuous is never invented.

        ``actuator_params`` / ``gearset_params`` apply to every stack placed by
        this call, so a whole robot can be packaged with one motor variant.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.package_all_movable_joints(
                mount=mount,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
                compile_program=compile_program,
                clear_interference=clear_interference,
            ),
        )

    @server.tool(structured_output=False)
    def connect_net(
        session_id: str,
        net_id: str,
        endpoints: list[str],
        kind: str = "power",
        nominal_voltage_v: float = 0.0,
        awg: int | None = None,
    ) -> str:
        """Wire ``instance.port`` terminals into a named electrical net."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.connect_net(
                net_id,
                endpoints,
                kind=kind,
                nominal_voltage_v=nominal_voltage_v,
                awg=awg,
            ),
        )

    @server.tool(structured_output=False)
    def scaffold_harness(
        session_id: str,
        place_supply: bool = True,
        supply_voltage_v: float = 6.0,
        supply_watts: float = 120.0,
        series: str = "jst_xh",
        pin_count: int = 2,
        declare_pin_signals: bool = True,
    ) -> str:
        """Auto-loom: connectors, pin maps, and chassis-table AWG from loads."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.scaffold_harness(
                place_supply=place_supply,
                supply_voltage_v=supply_voltage_v,
                supply_watts=supply_watts,
                series=series,
                pin_count=pin_count,
                declare_pin_signals=declare_pin_signals,
            ),
        )

    @server.tool(structured_output=False)
    def check_harness(
        session_id: str,
        require_power_awg: bool | None = None,
        require_pin_maps: bool | None = None,
    ) -> str:
        """Evaluate harness cut list, connectors, and pin maps."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_harness(
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
            ),
        )

    @server.tool(structured_output=False)
    def set_pin_map(
        session_id: str,
        connector_instance: str,
        pins: list[dict],
        series: str = "",
        note: str = "",
    ) -> str:
        """Declare signal↔pin assignments for a connector (missing allowed)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_pin_map(connector_instance, pins, series=series, note=note),
        )

    @server.tool(structured_output=False)
    def write_harness_package(
        session_id: str,
        path: str,
        require_power_awg: bool | None = None,
        require_pin_maps: bool | None = None,
    ) -> str:
        """Write a hashed harness.md / harness.json cut-list package."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.write_harness_package(
                path,
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
            ),
        )

    @server.tool(structured_output=False)
    def check_structural_honesty(session_id: str, applied_load_kg: float | None = None) -> str:
        """Evaluate structural honesty (analytic, FEA attach, or waiver)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_structural_honesty(applied_load_kg=applied_load_kg),
        )

    @server.tool(structured_output=False)
    def set_structural_load(
        session_id: str,
        applied_load_kg: float,
        status: str = "declared",
        source: str = "",
    ) -> str:
        """Declare the payload for the structural honesty gate."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_structural_load(applied_load_kg, status=status, source=source),
        )

    @server.tool(structured_output=False)
    def attach_evidence(session_id: str, record: dict[str, Any]) -> str:
        """Attach one hashed evidence record (continuous, FEA, exports, …).

        measured/manufacturer/external_fea require content_sha256. Stall/holding
        /peak cannot attach as continuous_torque.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.attach_evidence(dict(record or {})),
        )

    @server.tool(structured_output=False)
    def list_evidence(session_id: str) -> str:
        """List evidence ledger records on the live design."""

        return _guard_design(designs, session_id, lambda s: s.list_evidence())

    @server.tool(structured_output=False)
    def set_structural_fea(
        session_id: str,
        content_sha256: str,
        passed: bool = True,
        applied_load_kg: float | None = None,
        load_status: str = "declared",
        source: str = "",
        detail: str = "",
        evidence_id: str = "structural_fea",
    ) -> str:
        """Attach hashed external FEA (ledger + structural_fea bag)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_structural_fea(
                content_sha256=content_sha256,
                passed=passed,
                applied_load_kg=applied_load_kg,
                load_status=load_status,
                source=source,
                detail=detail,
                evidence_id=evidence_id,
            ),
        )

    @server.tool(structured_output=False)
    def set_qualification_profile(
        session_id: str,
        profile: dict[str, Any] | str | None = None,
    ) -> str:
        """Activate shop_articulated_v1 (or a custom profile dict)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_qualification_profile(profile),
        )

    @server.tool(structured_output=False)
    def check_qualification(
        session_id: str,
        profile: dict[str, Any] | str | None = None,
    ) -> str:
        """Evaluate qualification against the evidence ledger."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_qualification(profile),
        )

    @server.tool(structured_output=False)
    def set_structural_waiver(
        session_id: str,
        reason: str,
        author: str = "mcp",
        covers: list[str] | None = None,
    ) -> str:
        """Record a hashed structural waiver (explicit, never silent)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_structural_waiver(reason, author=author, covers=covers),
        )

    @server.tool(structured_output=False)
    def check_power_architecture(
        session_id: str,
        require_continuous_duty: bool | None = None,
        require_inrush: bool | None = None,
    ) -> str:
        """Evaluate machine-scale power rails, duty schedule, and PSU budget."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_power_architecture(
                require_continuous_duty=require_continuous_duty,
                require_inrush=require_inrush,
            ),
        )

    @server.tool(structured_output=False)
    def set_duty_schedule(
        session_id: str,
        phases: list[dict],
        source: str = "declared",
        status: str = "declared",
        note: str = "",
    ) -> str:
        """Record duty phases for continuous RMS power sizing."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_duty_schedule(phases, source=source, status=status, note=note),
        )

    @server.tool(structured_output=False)
    def set_converters(
        session_id: str,
        converters: list[dict],
    ) -> str:
        """Declare DC/DC converters between machine voltage rails."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_converters(converters),
        )

    @server.tool(structured_output=False)
    def check_assembly_traveler(
        session_id: str,
        require_bringup_pass: bool | None = None,
    ) -> str:
        """Evaluate assembly traveler work instructions and bring-up tests."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_assembly_traveler(require_bringup_pass=require_bringup_pass),
        )

    @server.tool(structured_output=False)
    def set_fastener_torque(
        session_id: str,
        instance_id: str,
        torque_nm: float,
        source: str = "declared",
        note: str = "",
    ) -> str:
        """Declare install torque for a fastener or bolt pattern.

        ``instance_id`` may be a placed fastener instance or a ``bolt_NNN``
        pattern id from ``fastener_schedule`` — the pattern is the joint, so a
        four-bolt flange takes one torque rather than four. A declared value
        overrides the computed one and is recorded as declared.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_fastener_torque(instance_id, torque_nm, source=source, note=note),
        )

    @server.tool(structured_output=False)
    def fastener_schedule(
        session_id: str,
        property_class: str = "12.9",
        condition: str = "dry",
    ) -> str:
        """Every bolted joint in the design: pattern, part number, and torque.

        Bolt patterns are derived from the hole features actually modelled in
        the geometry — co-axial holes through a stack of parts are one joint.
        Each gets a thread from its clearance diameter, a length from the
        measured grip plus thread engagement rounded up to the preferred
        series, nuts and washers, and a torque computed as ``T = K·d·F`` from
        the thread's stress area and the grade's proof strength.

        A hole that is not modelled produces no fastener. Torques are
        ``computed``, never ``measured``: K scatters about 25% with finish and
        thread locker, so verify anything load-bearing on the real stack-up.

        ``property_class`` is 8.8, 10.9, 12.9, or A2-70. ``condition`` is dry,
        zinc_plated, lubricated, anti_seize, or stainless_dry.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.fastener_schedule(property_class=property_class, condition=condition),
        )

    @server.tool(structured_output=False)
    def set_adhesive(
        session_id: str,
        subject: str,
        product: str,
        step: int | None = None,
        note: str = "",
    ) -> str:
        """Declare an adhesive callout on the traveler."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_adhesive(subject, product, step=step, note=note),
        )

    @server.tool(structured_output=False)
    def write_traveler_package(
        session_id: str,
        path: str,
        require_bringup_pass: bool | None = None,
    ) -> str:
        """Write hashed traveler.md / traveler.json."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.write_traveler_package(path, require_bringup_pass=require_bringup_pass),
        )

    @server.tool(structured_output=False)
    def seed_bringup_requirements(
        session_id: str,
        replace: bool = False,
    ) -> str:
        """Attach bring-up checklist requirement kinds to the design."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.seed_bringup_requirements(replace=replace),
        )

    @server.tool(structured_output=False)
    def emit_release_bundle(
        session_id: str,
        subsystem: str = "",
        contract: dict | None = None,
        allow_refuse: bool = True,
        write_path: str | None = None,
    ) -> str:
        """Emit a hashed sim↔fab release bundle or refuse with causes.

        Always sets physical_validation=False until HIL exists. Refuses when
        continuous or structural evidence is unevaluated/failing (and when
        other required checklist items fail).
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.emit_release_bundle(
                subsystem=subsystem,
                contract=contract,
                allow_refuse=allow_refuse,
                write_path=write_path,
            ),
        )

    @server.tool(structured_output=False)
    def check_locomotion_research(session_id: str) -> str:
        """Optional locomotion research rollup (Part 10). Not required for fab_ready."""

        return _guard_design(designs, session_id, lambda s: s.check_locomotion_research())

    @server.tool(structured_output=False)
    def set_friction_id_evidence(
        session_id: str,
        status: str = "declared",
        coulomb_mu: float | None = None,
        viscous: float | None = None,
        source: str = "",
        note: str = "",
        content_sha256: str | None = None,
    ) -> str:
        """Record friction / plant-ID campaign evidence (never invent measured µ)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_friction_id_evidence(
                status=status,
                coulomb_mu=coulomb_mu,
                viscous=viscous,
                source=source,
                note=note,
                content_sha256=content_sha256,
            ),
        )

    @server.tool(structured_output=False)
    def run_step_schedule(
        session_id: str,
        phases: list[dict] | None = None,
        tip_tilt_deg: float = 20.0,
        min_support_margin_m: float = 0.01,
        settle_fraction: float = 0.6,
    ) -> str:
        """Open-loop step schedule with stricter judges (not a gait controller)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_step_schedule(
                phases,
                tip_tilt_deg=tip_tilt_deg,
                min_support_margin_m=min_support_margin_m,
                settle_fraction=settle_fraction,
            ),
        )

    @server.tool(structured_output=False)
    def solve_balance_controller(session_id: str, request: dict | None = None) -> str:
        """Invoke WBC/MPC behind the balance-controller adapter (default unevaluated)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.solve_balance_controller(request),
        )

    @server.tool(structured_output=False)
    def list_balance_adapters(session_id: str) -> str:
        """List registered balance-controller adapters."""

        return _guard_design(designs, session_id, lambda s: s.list_balance_adapters())

    @server.tool(structured_output=False)
    def set_balance_adapter(session_id: str, adapter_id: str) -> str:
        """Select a registered balance adapter, including the static centroidal solver."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_balance_adapter(adapter_id),
        )

    @server.tool(structured_output=False)
    def set_hil_sensor_evidence(
        session_id: str,
        status: str = "declared",
        content_sha256: str | None = None,
        note: str = "",
    ) -> str:
        """Attach HIL/calibrated sensor evidence status (physical_validation stays false)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_hil_sensor_evidence(
                status=status,
                content_sha256=content_sha256,
                note=note,
            ),
        )

    @server.tool(structured_output=False)
    def export_assembly_build_package(
        session_id: str,
        path: str,
        include_balance: bool = True,
    ) -> str:
        """Write a hashed shop BOM package for the live assembly.

        Manifest includes both ``build_ready`` (kit) and ``fab_ready`` (Part-0
        gates). Kit completeness alone never implies fab_ready.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.export_assembly_build_package(path, include_balance=include_balance),
        )

    def _resolve_device_package_output(raw_path: str, default_stem: str) -> Any:
        from pathlib import Path as _Path, PurePosixPath as _PurePosixPath
        from physical_agent.hardware.device_package import PACKAGE_EXTENSION
        from physical_agent.safety import load_config, resolve_output_path

        base_ws = _Path(getattr(designs, "workspace", workspace)).resolve()
        text = str(raw_path or "").strip()
        if text:
            if ".." in text.replace("\\", "/").split("/"):
                raise ValueError(f"path traversal is not allowed: {raw_path!r}")
            cand = _Path(text)
            if not cand.is_absolute():
                return resolve_output_path(cand, load_config(), root=base_ws)
            return cand.resolve()
        clean_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in default_stem).strip("._") or "device_package"
        rel = _PurePosixPath("artifacts") / "device-packages" / f"{clean_stem}{PACKAGE_EXTENSION}"
        return resolve_output_path(str(rel), load_config(), root=base_ws)

    @server.tool(structured_output=False)
    def export_device_package(
        path: str = "",
        session_id: str = "",
        source_path: str = "",
        package_id: str = "",
        title: str = "",
        description: str = "",
        version: str = "0.1.0",
        author_name: str = "",
        license_hardware: str = "LicenseRef-Franklin-Private",
        license_software: str = "LicenseRef-Franklin-Private",
        license_documentation: str = "LicenseRef-Franklin-Private",
        tags: list[str] | None = None,
        note: str = "",
    ) -> str:
        """Export a complete buildable device package (`.fdev.zip`, spec v0.1).

        Extends `franklin.assembly.build_package.v1` under `shop-package/` while
        preserving geometry (STEP/STL/3MF/DXF), harness + WireViz YAML, firmware
        configs, fastener schedule, traveler, requirements, and verification evidence.
        Private by default (`LicenseRef-Franklin-Private`). Provide either `session_id`
        or `source_path` (design directory, `verified-shop-package/`, or document JSON).
        """

        from pathlib import Path as _Path
        from physical_agent.hardware.device_package import (
            DEFAULT_PRIVATE_LICENSE,
            export_device_package as _export_pkg,
        )

        try:
            author = {"name": author_name} if author_name.strip() else None
            licenses = {
                "hardware": license_hardware or DEFAULT_PRIVATE_LICENSE,
                "software": license_software or DEFAULT_PRIVATE_LICENSE,
                "documentation": license_documentation or DEFAULT_PRIVATE_LICENSE,
            }
            if source_path.strip():
                src_obj: Any = _Path(source_path)
                default_stem = package_id.strip() or _Path(source_path).stem or "device_package"
                target_out = _resolve_device_package_output(path, default_stem)
                result = _export_pkg(
                    src_obj,
                    target_out,
                    package_id=package_id.strip() or None,
                    title=title.strip() or None,
                    description=description.strip() or None,
                    version=version,
                    author=author,
                    licenses=licenses,
                    tags=list(tags) if tags else None,
                    note=note.strip() or None,
                )
                return json.dumps(result, indent=2, default=str)
            if not session_id.strip():
                raise ValueError("either session_id or source_path is required")

            def _run(session: Any) -> dict[str, Any]:
                asm = session.editor.assembly
                default_stem = package_id.strip() or asm.id or "device_package"
                target_out = _resolve_device_package_output(path, default_stem)
                return _export_pkg(
                    asm,
                    target_out,
                    package_id=package_id.strip() or None,
                    title=title.strip() or None,
                    description=description.strip() or None,
                    version=version,
                    author=author,
                    licenses=licenses,
                    tags=list(tags) if tags else None,
                    note=note.strip() or None,
                )

            return _guard_design(designs, session_id, _run)
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc) or type(exc).__name__,
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )

    @server.tool(structured_output=False)
    def validate_device_package(package_path: str) -> str:
        """Validate a `.fdev.zip` device package: SHA-256 hashes, schema, OKH, and honesty invariants."""

        from physical_agent.hardware.device_package import validate_device_package as _validate_pkg

        try:
            return json.dumps(_validate_pkg(package_path), indent=2, default=str)
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc) or type(exc).__name__,
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )

    @server.tool(structured_output=False)
    def import_device_package(
        package_path: str,
        session_id: str = "",
        extract_dir: str = "",
        run_checks: bool = True,
    ) -> str:
        """Import a `.fdev.zip`, rerun available deterministic checks, and diff vs recorded evidence.

        Never overwrites recorded evidence and never upgrades any evidence class.
        If `session_id` is provided and validation succeeds, loads the imported assembly
        into that live design session.
        """

        from pathlib import Path as _Path
        from physical_agent.hardware.device_package import import_device_package as _import_pkg

        try:
            target_extract: Any = None
            if extract_dir.strip():
                if ".." in extract_dir.replace("\\", "/").split("/"):
                    raise ValueError(f"path traversal is not allowed: {extract_dir!r}")
                target_extract = _Path(extract_dir)
            imported = _import_pkg(
                package_path,
                extract_dir=target_extract,
                run_checks=run_checks,
            )
            payload = imported.as_dict()
            if imported.report.ok and session_id.strip() and imported.assembly is not None:
                def _load_into_session(session: Any) -> dict[str, Any]:
                    session.editor.assembly = imported.assembly
                    session.editor.revision += 1
                    session.editor._reset_history()
                    return {**payload, "loaded_into_session_id": session.session_id}

                return _guard_design(designs, session_id, _load_into_session)
            return json.dumps(payload, indent=2, default=str)
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc) or type(exc).__name__,
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )

    @server.tool(structured_output=False)
    def fork_device_package(
        source_path: str,
        output_path: str,
        new_package_id: str,
        version: str = "0.1.0",
        title: str = "",
        author_name: str = "",
        note: str = "Forked device package",
        license_hardware: str = "",
        license_software: str = "",
        license_documentation: str = "",
    ) -> str:
        """Fork an existing `.fdev.zip` with a new `package_id`, `parent_package_sha256`, and preserved evidence history."""

        from physical_agent.hardware.device_package import (
            DEFAULT_PRIVATE_LICENSE,
            fork_device_package as _fork_pkg,
        )

        try:
            resolved_out = _resolve_device_package_output(output_path, new_package_id)
            author = {"name": author_name} if author_name.strip() else None
            licenses = None
            if any(v.strip() for v in (license_hardware, license_software, license_documentation)):
                licenses = {
                    "hardware": license_hardware.strip() or DEFAULT_PRIVATE_LICENSE,
                    "software": license_software.strip() or DEFAULT_PRIVATE_LICENSE,
                    "documentation": license_documentation.strip() or DEFAULT_PRIVATE_LICENSE,
                }
            result = _fork_pkg(
                source_path,
                resolved_out,
                new_package_id=new_package_id,
                version=version,
                title=title.strip() or None,
                author=author,
                licenses=licenses,
                note=note,
            )
            return json.dumps(result, indent=2, default=str)
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc) or type(exc).__name__,
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )

    @server.tool(structured_output=False)
    def check_fabrication_readiness(
        session_id: str,
        subsystem: str = "",
        contract: dict[str, Any] | None = None,
    ) -> str:
        """Evaluate Part-0 fab-ready gates (kit, interfaces, exports, evidence, process).

        fab_ready is not locomotion or physical validation. Missing continuous
        ratings, unexported fabricate parts, open nets, and unmated clearance
        holes fail with structured causes.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_fabrication_readiness(
                subsystem=subsystem,
                contract=dict(contract) if contract is not None else None,
            ),
        )

    @server.tool(structured_output=False)
    def set_release_detail_records(
        session_id: str,
        records: list[dict[str, Any]],
    ) -> str:
        """Attach revisioned detailed-CAD evidence for fabricated components.

        A released record must name the current STEP hash, a detailed
        manufacturing drawing hash, every mated interface it covers, and
        structural evidence for an author-declared load-bearing component.
        This records evidence; it does not invent CAD or validate hardware.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_release_detail_records([dict(item) for item in records]),
        )

    @server.tool(structured_output=False)
    def check_release_detail(session_id: str) -> str:
        """Report whether fabricated parts have true detailed-release evidence.

        General-arrangement SVGs, STL-only exports, envelope geometry, and
        un-covered mated interfaces do not pass this release-detail screen.
        """

        return _guard_design(designs, session_id, lambda s: s.check_release_detail())

    @server.tool(structured_output=False)
    def check_requirements(session_id: str, fast: bool = True) -> str:
        """Evaluate the design's stated requirements and report pass or fail.

        Requirements are stored with the design, so this answers "is it still
        correct" rather than "what does it measure". Nothing here accepts an
        opinion: every verdict comes from geometry or the simulator, and a
        requirement whose measurement cannot be taken reports unevaluated
        rather than passing.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_requirements(fast=fast),
        )

    @server.tool(structured_output=False)
    def inspect_system_graph(
        session_id: str,
        include_ports: bool = False,
        run_requirements: bool = True,
        fast: bool = True,
    ) -> str:
        """Typed physical-system graph: instances, mates, nets, requirements, evidence, adapters.

        Shared identity layer across domains. ``satisfies`` edges appear only
        when a verifier passed — never invented. Studio cockpit fields remain
        under ``cockpit``.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.inspect_system_graph(
                include_ports=include_ports,
                run_requirements=run_requirements,
                fast=fast,
            ),
        )

    @server.tool(structured_output=False)
    def diagnose_design(session_id: str, fast: bool = True) -> str:
        """Fail-and-fix diagnosis: open requirement failures + recovery options.

        Read recovery_options before revising. Do not weaken requirements.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.diagnose_design(fast=fast),
        )

    @server.tool(structured_output=False)
    def plan_revise(session_id: str, fast: bool = True) -> str:
        """Ordered revise plan from diagnose_design (plan only — does not edit)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.plan_revise(fast=fast),
        )

    @server.tool(structured_output=False)
    def set_mate_limits(
        session_id: str,
        child: str,
        limits: list[float],
    ) -> str:
        """Set prismatic/revolute mate travel limits (does not weaken requirements)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_mate_limits(child, (float(limits[0]), float(limits[1]))),
        )

    @server.tool(structured_output=False)
    def apply_revise(
        session_id: str,
        fast: bool = True,
        kinds: list[str] | None = None,
        record_cycle: bool = True,
    ) -> str:
        """Diagnose → apply safe mutators → re-check.

        Auto-applies joint_travel_min, prismatic reach_span_min_m, and free
        link_length_min_m. Never weakens requirements. Other kinds stay
        plan-only. physical_validation stays false.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.apply_revise(fast=fast, kinds=kinds, record_cycle=record_cycle),
        )

    @server.tool(structured_output=False)
    def record_revise_cycle(
        session_id: str,
        before_graph_sha256: str,
        after_graph_sha256: str,
        before_ok: bool,
        after_ok: bool,
        actions_taken: list[str] | None = None,
        note: str = "",
    ) -> str:
        """Record one fail→revise→recheck cycle (audit hash chain)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.record_revise_cycle(
                before_graph_sha256=before_graph_sha256,
                after_graph_sha256=after_graph_sha256,
                before_ok=before_ok,
                after_ok=after_ok,
                actions_taken=actions_taken,
                note=note,
            ),
        )

    @server.tool(structured_output=False)
    def list_design_goals() -> str:
        """Named design-campaign goals (contracts + success predicates)."""

        from physical_agent.hardware.design_campaign import list_design_goals as _list

        return json.dumps(
            {
                "ok": True,
                "count": len(_list()),
                "goals": _list(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def list_design_playbooks() -> str:
        """Staged playbooks for run_design_campaign (tool allowlists + budgets)."""

        from physical_agent.hardware.design_campaign import (
            list_design_playbooks as _list,
        )

        return json.dumps(
            {
                "ok": True,
                "count": len(_list()),
                "playbooks": _list(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_engineering_episode_schema() -> str:
        """Return the general requirements/candidates/checks contract schema."""

        from physical_agent.hardware.engineering_harness import (
            EngineeringEpisodeContract,
            engineering_episode_playbook,
        )

        return json.dumps(
            {
                "ok": True,
                "schema": EngineeringEpisodeContract.model_json_schema(),
                "playbook": engineering_episode_playbook(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_design_campaign(
        goal_id: str = "stroke_revise_robot_arm",
        session_id: str | None = None,
        max_revise_cycles: int | None = None,
        save_transcript: bool = True,
        write_checkpoint: bool = True,
        seed: int = 0,
    ) -> str:
        """Director harness: open/bind session → set contract → diagnose →
        budgeted apply_revise → verify → checkpoint.

        Prefer this over free-roaming Studio tabs. Auto-applies only
        joint_travel_min widens. Place/mate/remove stay plan-only — read
        next_actions and call resume_design_campaign after edits.
        Never weakens requirements. physical_validation stays false.

        Prefer goal_id=engineering_cited_design for the citation-gated
        engineering-guidelines harness (parts need real sources).
        """

        from physical_agent.hardware.design_campaign import run_design_campaign as _run

        try:
            session = designs.get(session_id) if session_id else None
        except KeyError:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"unknown design session {session_id!r}",
                    "error_kind": "unknown_session",
                }
            )
        try:
            report = _run(
                goal_id=goal_id,
                workspace=designs.workspace,
                registry=designs,
                session=session,
                session_id=None if session is not None else None,
                max_revise_cycles=max_revise_cycles,
                save_transcript=save_transcript,
                write_checkpoint=write_checkpoint,
                seed=seed,
            )
        except (KeyError, ValueError, TypeError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                }
            )
        return json.dumps(report, indent=2, default=str)

    @server.tool(structured_output=False)
    def run_engineering_episode(
        contract: dict,
        session_id: str | None = None,
        save_transcript: bool = True,
        write_checkpoint: bool = True,
    ) -> str:
        """Run a general requirements → candidate → test → revise episode.

        The contract contains agent-authored, morphology-neutral co-design
        candidates plus the deterministic checks to run (compile,
        requirements, motion, MuJoCo simulation, dynamics, fabrication, or
        detailed-CAD release). Candidates are isolated while tested; the best
        one is compiled into the requested session even when blocked so the
        agent can inspect and revise the actual failed assembly. Requirements
        are never weakened and physical_validation remains false.
        """

        from physical_agent.hardware.engineering_harness import (
            run_engineering_episode as _run,
        )

        try:
            session = designs.get(session_id) if session_id else None
        except KeyError:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"unknown design session {session_id!r}",
                    "error_kind": "unknown_session",
                }
            )
        try:
            report = _run(
                contract=dict(contract),
                workspace=designs.workspace,
                registry=designs,
                session=session,
                save_transcript=save_transcript,
                write_checkpoint=write_checkpoint,
            )
        except (KeyError, ValueError, TypeError, OSError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "engineering_episode",
                }
            )
        return json.dumps(report, indent=2, default=str)

    @server.tool(structured_output=False)
    def resume_engineering_episode(
        artifact_path: str,
        additional_candidates: list[dict] | None = None,
        session_id: str | None = None,
        save_transcript: bool = True,
        write_checkpoint: bool = True,
    ) -> str:
        """Append explicit revised candidates to a prior episode artifact."""

        from physical_agent.hardware.engineering_harness import (
            resume_engineering_episode as _resume,
        )

        try:
            session = designs.get(session_id) if session_id else None
        except KeyError:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"unknown design session {session_id!r}",
                    "error_kind": "unknown_session",
                }
            )
        try:
            report = _resume(
                artifact_path,
                additional_candidates=additional_candidates,
                workspace=designs.workspace,
                registry=designs,
                session=session,
                save_transcript=save_transcript,
                write_checkpoint=write_checkpoint,
            )
        except (KeyError, ValueError, TypeError, FileNotFoundError, OSError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "engineering_episode",
                }
            )
        return json.dumps(report, indent=2, default=str)

    @server.tool(structured_output=False)
    def get_system_specification_schema() -> str:
        """Return the general complete physical-system specification contract."""

        from physical_agent.hardware.system_specification import system_specification_schema

        return json.dumps(
            {
                "ok": True,
                **system_specification_schema(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def synthesize_system_specifications(brief: dict) -> str:
        """Ask the configured SystemsArchitect model for typed candidates.

        This returns provisional schema-validated candidates only.  Call
        compile_system_specification or run_system_specification_campaign to
        run deterministic Franklin checks.
        """

        from physical_agent.hardware.system_specification import (
            synthesize_system_specifications as _synthesize,
        )

        try:
            result = _synthesize(brief)
        except (KeyError, TypeError, ValueError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "system_synthesis",
                    "physical_validation": False,
                }
            )
        return json.dumps(result.as_dict(), indent=2, default=str)

    @server.tool(structured_output=False)
    def compile_system_specification(specification: dict) -> str:
        """Compile and grade a complete general machine specification.

        The source may describe a robot, drone, mechanism, or other physical
        system.  The compiler binds co-design, movable-joint resources, power,
        controls, manufacturing, and verification, while preserving missing
        evidence instead of claiming a release.
        """

        from physical_agent.hardware.system_specification import (
            compile_system_specification as _compile,
        )

        try:
            assembly, report = _compile(specification)
        except (KeyError, TypeError, ValueError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "system_specification",
                    "physical_validation": False,
                }
            )
        return json.dumps(
            {
                "ok": report.compiled,
                "assembly_id": assembly.id if assembly is not None else "",
                "report": report.as_dict(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_system_specification_campaign(
        campaign: dict,
        write_package: bool = True,
    ) -> str:
        """Compile candidate complete-system specifications and package the best."""

        from physical_agent.hardware.system_specification import (
            run_system_specification_campaign as _run,
        )

        try:
            report = _run(
                campaign,
                workspace=designs.workspace,
                write_package=write_package,
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "system_specification_campaign",
                    "physical_validation": False,
                }
            )
        return json.dumps(report, indent=2, default=str)

    @server.tool(structured_output=False)
    def get_physical_validation_schema() -> str:
        """Return schemas for contact dynamics, MPC, manufacturing CAD, and HIL."""

        from physical_agent.hardware.contact_dynamics import contact_dynamics_schema
        from physical_agent.hardware.gait_mpc import gait_mpc_schema
        from physical_agent.hardware.hil import hil_schema
        from physical_agent.hardware.manufacturing_cad import manufacturing_cad_schema

        return json.dumps(
            {
                "ok": True,
                "contact_dynamics": contact_dynamics_schema(),
                "gait_mpc": gait_mpc_schema(),
                "manufacturing_cad": manufacturing_cad_schema(),
                "hil": hil_schema(),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def run_contact_dynamics(session_id: str, config: dict | None = None) -> str:
        """Run contact-rich MuJoCo dynamics and return force/penetration traces."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_contact_dynamics(config or {}),
        )

    @server.tool(structured_output=False)
    def run_gait_mpc(
        session_id: str,
        phases: list[dict],
        config: dict | None = None,
        validate_rollout: bool = True,
        speed_factor: float = 0.0,
    ) -> str:
        """Solve a general centroidal MPC schedule and optionally replay it."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_gait_mpc(
                phases,
                config or {},
                validate_rollout=validate_rollout,
                speed_factor=speed_factor,
            ),
        )

    @server.tool(structured_output=False)
    def generate_manufacturing_cad(session_id: str, config: dict | None = None) -> str:
        """Generate per-part STEP, drawings, process, and inspection artifacts."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.generate_manufacturing_cad(config or {}),
        )

    @server.tool(structured_output=False)
    def run_hil_session(
        session_id: str,
        commands: list[dict],
        config: dict | None = None,
    ) -> str:
        """Run a bounded software-HIL command/telemetry loop with stop-on-fault."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_hil_session(commands, config or {}),
        )

    # -- creative connection engine --------------------------------------- #

    @server.tool(structured_output=False)
    def get_creative_connection_schema() -> str:
        """Return typed schemas for creative search and its provider adapters."""

        from physical_agent.creative_baselines import baseline_schema
        from physical_agent.creative_connections import creative_schema
        from physical_agent.creative_corpus import corpus_summary
        from physical_agent.creative_retrieval import retrieval_schema
        from physical_agent.creative_roles import role_schema

        return json.dumps(
            {
                **creative_schema(),
                "corpus_summary": corpus_summary(),
                "retrieval": retrieval_schema(),
                "roles": role_schema(),
                "baselines": baseline_schema(),
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def creative_graph_snapshot() -> str:
        """Read the local creative graph and quality-diversity archive metadata."""

        from physical_agent.creative_connections import CreativeGraphStore

        store = CreativeGraphStore(designs.workspace)
        return json.dumps(
            {
                "ok": True,
                "graph": store.snapshot(),
                "archive_size": len(store.archive),
                "physical_validation": False,
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def creative_corpus_summary() -> str:
        """Report corpus size, provenance classes, and ontology coverage."""

        from physical_agent.creative_corpus import corpus_summary

        return json.dumps({**corpus_summary(), "physical_validation": False}, indent=2)

    @server.tool(structured_output=False)
    def ingest_creative_corpus() -> str:
        """Project the curated documentation and mechanism corpus into the graph."""

        from physical_agent.creative_connections import CreativeGraphStore

        try:
            result = CreativeGraphStore(designs.workspace).ingest_curated_corpus()
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_ingest",
                    "physical_validation": False,
                }
            )
        return json.dumps({**result, "physical_validation": False}, indent=2, default=str)

    @server.tool(structured_output=False)
    def get_creative_retrieval_schema() -> str:
        """Describe graph, embedding, and hybrid retrieval providers."""

        from physical_agent.creative_retrieval import retrieval_schema

        return json.dumps(retrieval_schema(), indent=2, default=str)

    @server.tool(structured_output=False)
    def get_creative_role_schema() -> str:
        """Describe the six structured model-backed creative roles."""

        from physical_agent.creative_roles import role_schema

        return json.dumps(role_schema(), indent=2, default=str)

    @server.tool(structured_output=False)
    def run_creative_role_pipeline(
        problem: dict[str, Any],
        hypothesis: dict[str, Any],
        roles: list[str] | None = None,
    ) -> str:
        """Run Explorer/Translator/Skeptic/FEL/Experiment/Archivist proposals."""

        from physical_agent.creative_roles import run_role_pipeline

        try:
            result = run_role_pipeline(problem, hypothesis, roles=roles)  # type: ignore[arg-type]
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_roles",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def run_creative_baselines(
        problem: dict[str, Any],
        expected_concepts: list[str] | None = None,
        candidate_count: int = 20,
    ) -> str:
        """Run configured external and internal creative-search baselines."""

        from physical_agent.creative_baselines import run_baseline_suite

        try:
            result = run_baseline_suite(
                problem,
                expected_concepts=expected_concepts or [],
                workspace=designs.workspace,
                candidate_count=candidate_count,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_baseline",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def creative_search(
        problem: dict[str, Any],
        search: dict[str, Any] | None = None,
    ) -> str:
        """Search distant concepts and return explicit, scored design hypotheses."""

        from physical_agent.creative_connections import creative_search as _search

        try:
            result = _search(problem, search, workspace=designs.workspace)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_search",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def generate_cross_domain_connections(
        problem: dict[str, Any],
        search: dict[str, Any] | None = None,
    ) -> str:
        """Alias for creative_search with a mechanism-transfer-oriented name."""

        return creative_search(problem, search)

    @server.tool(structured_output=False)
    def explain_connection_path(hypothesis: dict[str, Any]) -> str:
        """Explain the graph nodes, edges, and transferred mechanism for a candidate."""

        from physical_agent.creative_connections import (
            explain_connection_path as _explain,
        )

        try:
            result = _explain(hypothesis, workspace=designs.workspace)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_path",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def formalize_hypothesis(
        hypothesis: dict[str, Any],
        problem: dict[str, Any] | None = None,
        source_program: dict[str, Any] | None = None,
    ) -> str:
        """Convert a hypothesis into provisional FEL requirements and diagnostics."""

        from physical_agent.creative_connections import (
            formalize_hypothesis as _formalize,
        )

        try:
            result = _formalize(
                hypothesis,
                problem,
                source_program=source_program,
                workspace=designs.workspace,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_fel",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def critique_hypothesis(hypothesis: dict[str, Any]) -> str:
        """Run deterministic skeptic checks for assumptions, transfer, and testability."""

        from physical_agent.creative_connections import (
            critique_hypothesis as _critique,
        )

        try:
            result = _critique(hypothesis, workspace=designs.workspace)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_critique",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def design_falsification_test(
        hypothesis: dict[str, Any],
        method: str = "simulation",
    ) -> str:
        """Create a cheapest-test-first plan with explicit pass/fail criteria."""

        from physical_agent.creative_connections import (
            design_falsification_test as _design_test,
        )

        try:
            result = _design_test(hypothesis, method=method)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_test",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def run_hypothesis_test(
        hypothesis: dict[str, Any],
        candidate_source: dict[str, Any] | None = None,
        problem: dict[str, Any] | None = None,
    ) -> str:
        """Run a supplied candidate through the existing engineering harness."""

        from physical_agent.creative_connections import (
            run_hypothesis_test as _run_test,
        )

        try:
            result = _run_test(
                hypothesis,
                candidate_source=candidate_source,
                problem=problem,
                workspace=designs.workspace,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_test",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def compare_creative_candidates(hypotheses: list[dict[str, Any]]) -> str:
        """Return score ordering and a Pareto subset across utility, novelty, and buildability."""

        from physical_agent.creative_connections import (
            compare_creative_candidates as _compare,
        )

        try:
            result = _compare(hypotheses)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_compare",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def archive_candidate(
        hypothesis: dict[str, Any],
        dimensions: list[str] | None = None,
    ) -> str:
        """Store a candidate in the MAP-Elites-style quality-diversity archive."""

        from physical_agent.creative_connections import (
            archive_candidate as _archive,
        )

        try:
            result = _archive(
                hypothesis,
                workspace=designs.workspace,
                dimensions=dimensions,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_archive",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def promote_verified_graph_edge(
        edge_id: str,
        evidence: list[str],
        validation: dict[str, Any],
        confidence: float | None = None,
    ) -> str:
        """Promote one provisional edge only after evidence and validation pass."""

        from physical_agent.creative_connections import CreativeGraphStore

        try:
            store = CreativeGraphStore(designs.workspace)
            edge = store.promote_edge(
                edge_id,
                evidence=evidence,
                validation=validation,
                confidence=confidence,
            )
            saved = store.save()
            return json.dumps(
                {
                    "ok": True,
                    "edge": edge.model_dump(mode="json"),
                    **saved,
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_graph",
                    "physical_validation": False,
                }
            )

    @server.tool(structured_output=False)
    def reject_graph_edge(
        edge_id: str,
        reason: str,
        evidence: list[str] | None = None,
    ) -> str:
        """Record a skeptic rejection while retaining the failed path for learning."""

        from physical_agent.creative_connections import CreativeGraphStore

        try:
            store = CreativeGraphStore(designs.workspace)
            edge = store.reject_edge(edge_id, reason=reason, evidence=evidence)
            saved = store.save()
            return json.dumps(
                {
                    "ok": True,
                    "edge": edge.model_dump(mode="json"),
                    **saved,
                    "physical_validation": False,
                },
                indent=2,
                default=str,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_graph",
                    "physical_validation": False,
                }
            )

    @server.tool(structured_output=False)
    def ingest_creative_catalogue() -> str:
        """Project grounded Franklin catalogue records into the creative graph."""

        from physical_agent.creative_connections import CreativeGraphStore

        try:
            result = CreativeGraphStore(designs.workspace).ingest_franklin_catalogue()
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_ingest",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def ingest_creative_fel_design(design: dict[str, Any]) -> str:
        """Project an existing FEL design and its requirements into the graph."""

        from physical_agent.creative_connections import CreativeGraphStore
        from physical_agent.fel.model import Design

        try:
            resolved = Design.model_validate(design)
            result = CreativeGraphStore(designs.workspace).ingest_fel_design(resolved)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_ingest",
                    "physical_validation": False,
                }
            )
        return json.dumps({**result, "physical_validation": False}, indent=2, default=str)

    @server.tool(structured_output=False)
    def evaluate_creative_benchmarks(
        candidate_count: int = 20,
        run_baselines: bool = False,
    ) -> str:
        """Run benchmarks and optionally configured external baseline adapters."""

        from physical_agent.creative_connections import (
            evaluate_creative_benchmarks as _evaluate,
        )

        try:
            result = _evaluate(
                workspace=designs.workspace,
                candidate_count=candidate_count,
                run_baselines=run_baselines,
            )
        except (TypeError, ValueError, OSError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "creative_benchmark",
                    "physical_validation": False,
                }
            )
        return json.dumps(result, indent=2, default=str)

    @server.tool(structured_output=False)
    def list_engineering_guidelines() -> str:
        """Builtin engineering guidelines enforced by the citation campaign."""

        from physical_agent.hardware.engineering_citations import (
            list_engineering_guidelines as _list,
        )

        return json.dumps(
            {
                "ok": True,
                "guidelines": _list(),
                "physical_validation": False,
                "note": ("Agents must cite real standards/datasheets/journals; never invent DOIs."),
            },
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def seed_citations_from_catalogue(session_id: str) -> str:
        """Stamp part cites from grounded source_urls / PartSpec.standard."""

        def _run(session: Any) -> dict[str, Any]:
            return session.seed_citations_from_catalogue()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def attach_part_citation(
        session_id: str,
        instance_id: str,
        kind: str,
        locator: str,
        title: str = "",
        status: str = "declared",
        content_sha256: str = "",
        note: str = "",
        asserted_by: str = "mcp",
    ) -> str:
        """Attach one engineering citation to a placed instance.

        kind: standard | datasheet | manufacturer_page | journal_article | handbook.
        journal_article requires content_sha256 of a retrieved snapshot.
        Do not invent DOIs or datasheet URLs.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.attach_part_citation(
                instance_id,
                {
                    "kind": kind,
                    "locator": locator,
                    "title": title,
                    "status": status,
                    "content_sha256": content_sha256,
                    "note": note,
                    "asserted_by": asserted_by,
                },
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_part_citations(session_id: str) -> str:
        """Fail if any procured part lacks an acceptable published cite."""

        def _run(session: Any) -> dict[str, Any]:
            return session.check_part_citations()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def resume_design_campaign(
        checkpoint_path: str,
        session_id: str | None = None,
        save_transcript: bool = True,
        write_checkpoint: bool = True,
    ) -> str:
        """Resume a blocked/budget-exhausted campaign after agent plan-only edits."""

        from physical_agent.hardware.design_campaign import (
            resume_design_campaign as _resume,
        )

        try:
            session = designs.get(session_id) if session_id else None
        except KeyError:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"unknown design session {session_id!r}",
                    "error_kind": "unknown_session",
                }
            )
        try:
            report = _resume(
                checkpoint_path,
                workspace=designs.workspace,
                registry=designs,
                session=session,
                save_transcript=save_transcript,
                write_checkpoint=write_checkpoint,
            )
        except (KeyError, ValueError, TypeError, FileNotFoundError, OSError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "error_kind": "design",
                }
            )
        return json.dumps(report, indent=2, default=str)

    @server.tool(structured_output=False)
    def link_requirement_evidence(
        session_id: str,
        requirement_id: str,
        evidence_id: str,
        note: str = "",
        status: str = "declared",
    ) -> str:
        """Author link: this evidence supports that requirement (verifiers still decide)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.link_requirement_evidence(
                requirement_id,
                evidence_id,
                note=note,
                status=status,
            ),
        )

    @server.tool(structured_output=False)
    def list_adapter_capabilities(
        session_id: str = "",
        layer: str | None = None,
        status: str | None = None,
    ) -> str:
        """Capability map: Franklin wired adapters + open-source foundations still missing.

        Does not claim OpenFOAM/KiCad/etc. are integrated — ``status=missing``
        until a real adapter is bound. ``physical_validation`` is always false.
        """

        from physical_agent.adapters.registry import adapter_registry_report

        if session_id:
            return _guard_design(
                designs,
                session_id,
                lambda s: s.list_adapter_capabilities(layer=layer, status=status),
            )
        report = adapter_registry_report()
        adapters = list(report["adapters"])
        if layer:
            adapters = [item for item in adapters if item.get("layer") == layer]
        if status:
            adapters = [item for item in adapters if item.get("status") == status]
        return json.dumps(
            {**report, "adapters": adapters, "count": len(adapters), "ok": True},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_robot_design_sufficiency_schema() -> str:
        """Orientation: PhysIDE vs designing a robot. End-to-end sufficiency is false."""

        from physical_agent.hardware.robot_design_sufficiency import (
            robot_design_sufficiency_schema,
        )

        return json.dumps(
            {"ok": True, **robot_design_sufficiency_schema()},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def get_robot_design_sufficiency(
        domain: str | None = None,
        gap_class: str | None = None,
        assess_only: bool = False,
    ) -> str:
        """Honesty inventory: PhysIDE is not sufficient to design a robot end-to-end.

        Shop-scale Physical IDE: yes. Hosted physide.org demo: no. Missing stays
        missing; estimated modules are not design-of-record. ``physical_validation``
        is always false. Filter with domain (systems, cad, electronics, …) or
        gap_class (absent, named_missing, present_not_dor, refused).
        """

        from physical_agent.hardware.robot_design_sufficiency import (
            assess_robot_design_sufficiency,
            robot_design_sufficiency_report,
        )

        try:
            if assess_only:
                payload = assess_robot_design_sufficiency()
            else:
                payload = robot_design_sufficiency_report(
                    domain=domain, gap_class=gap_class
                )
        except ValueError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "physical_validation": False,
                    "sufficient_for_end_to_end_robot_design": False,
                },
                indent=2,
            )
        return json.dumps(payload, indent=2, default=str)

    @server.tool(structured_output=False)
    def list_joints(session_id: str) -> str:
        """The degrees of freedom the design has, with limits and current pose."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.motion import describe_axes

            return {"ok": True, "axes": describe_axes(session.editor.assembly)}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def set_joint(session_id: str, instance_id: str, value: float) -> str:
        """Move one joint to a value, clamped to its declared limits."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_joint(instance_id, value),
        )

    @server.tool(structured_output=False)
    def check_motion(session_id: str, samples: int = 7) -> str:
        """Sweep the whole range of motion and ask MuJoCo for contacts."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_motion(samples=samples),
        )

    @server.tool(structured_output=False)
    def check_motion_path(
        session_id: str,
        targets: dict[str, float] | None = None,
        samples: int = 17,
        metric: str = "mass_matrix",
    ) -> str:
        """Plan a mass-matrix geodesic from the current pose to ``targets``.

        Samples the discrete kinetic-energy geodesic and asks MuJoCo for
        contacts at each sample. Clear endpoints with a fouling midpoint fail.
        Continuous clearance is unproven — sample count is reported.
        """

        def _run(session: Any) -> dict[str, Any]:
            try:
                return session.check_motion_path(
                    {key: float(value) for key, value in (targets or {}).items()},
                    samples=samples,
                    metric=metric,
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def simulate_design_motion(
        session_id: str,
        targets: dict[str, float] | None = None,
        duration_s: float = 2.0,
        frame_rate: float = 20.0,
        profile: str = "smooth",
        include_frames: bool = True,
        auto_stroke: bool = True,
        commit: bool = False,
        float_base: bool | None = None,
    ) -> str:
        """Drive the joints in MuJoCo and report what the engine actually did.

        Returns commanded against reached per joint, the tracking error, and
        sparse pose-delta frames for movers (Studio-efficient playback). This
        is dynamics on the articulated design, not the welded envelope.
        ``profile`` is ``smooth`` (cosine ramp) or ``hold`` (step). When every
        target equals the current pose, ``auto_stroke`` commands a travel to
        the farther joint limit so the motion is visible. Pass ``commit=True``
        to write measured joint values back onto the design mates. When
        ``float_base`` is omitted, free-standing assemblies float on the floor
        plane (estimated balance evidence); bolted designs stay fixed.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.simulate_motion(
                {k: float(v) for k, v in (targets or {}).items()},
                duration_s=duration_s,
                frame_rate=frame_rate,
                samples=3000,
                profile=profile,
                include_frames=include_frames,
                sparse=True,
                auto_stroke=auto_stroke,
                commit=commit,
                float_base=float_base,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def compile_simulation_contract(session_id: str, seed: int = 0) -> str:
        """Compile the live Design Studio assembly into the generic simulator IR."""

        return _guard_design(
            designs,
            session_id,
            lambda session: session.compile_simulation_contract(seed=seed),
        )

    @server.tool(structured_output=False)
    def run_design_simulation_episode(
        session_id: str,
        actions: list[dict[str, Any]],
        seed: int = 0,
    ) -> str:
        """Run typed simulator actions against the live editable assembly."""

        return _guard_design(
            designs,
            session_id,
            lambda session: session.run_simulation_episode(actions, seed=seed),
        )

    @server.tool(structured_output=False)
    def place_part_at(
        session_id: str,
        instance_id: str,
        target_m: list[float],
        tolerance_m: float = 0.002,
        commit: bool = True,
    ) -> str:
        """Ask the designed machine to move one of its parts to a world point.

        Kinematics choose the joint values, a mass-matrix geodesic to that
        pose is collision-checked, MuJoCo performs the move, and the verdict
        is the distance between the target and where the simulator left the
        part. A fouling path is refused without simulating, same as a point
        outside the workspace. On success, joint poses are committed to the
        design unless ``commit=False``.
        """

        def _run(session: Any) -> dict[str, Any]:
            if len(target_m) != 3:
                return {"ok": False, "error": "target_m needs 3 values"}
            return session.place_part_at(
                instance_id,
                (float(target_m[0]), float(target_m[1]), float(target_m[2])),
                tolerance_m=tolerance_m,
                commit=commit,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def compile_build_procedure(session_id: str, check: bool = True) -> str:
        """Compile the design into executable assembly operations.

        Not a build guide for a person: an ordered IR of typed operations
        (``place``, ``fasten``) each carrying preconditions, an approach vector
        and the tool it needs. ``run_build_procedure`` executes it. The same
        trace is what a cell controller would run, so a procedure verified here
        is the procedure that gets executed rather than a re-derivation.
        """

        from physical_agent.hardware.procedure import instruction_stream

        def _run(session: Any) -> dict[str, Any]:
            stream = instruction_stream(session.assembly, check=check)
            return {"ok": stream["buildable"] is not False, **stream}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def run_build_procedure(session_id: str) -> str:
        """Run the compiled procedure and report what would stop the build.

        Finds faults a check on the finished design cannot: in the final state
        every part is where it belongs and nothing overlaps, so interference is
        silent. ``approach_blocked`` means the part fits once seated but cannot
        travel there past what is already fitted — it names both the part and
        what it hits. Faults come back in the same vocabulary as
        ``verify_design``.
        """

        from physical_agent.hardware.procedure import (
            GeometricBackend,
            compile_procedure,
            execute,
        )

        def _run(session: Any) -> dict[str, Any]:
            assembly = session.assembly
            procedure = compile_procedure(assembly)
            report = execute(procedure, GeometricBackend(assembly), assembly)
            return {
                "ok": report.passed,
                "procedure_fingerprint": procedure.fingerprint,
                "operation_count": len(procedure.operations),
                **report.as_dict(),
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_completeness(session_id: str) -> str:
        """Is this design fully specced — electronics and all?

        For every movable joint, resolves the five requirements that decide
        whether it can actually be built and brought up: position feedback, a
        driver rated for the actuator's current, a power conductor with a
        declared ampacity, a unique address on the bus that reaches the driver,
        and a way to establish absolute position at power-on.

        Each is reported ``resolved`` with the evidence, or ``missing`` with the
        remedy. An absolute encoder resolves homing on its own; a point-to-point
        bus resolves addressing on its own. Nothing is invented to fill a gap.
        """

        return _guard_design(designs, session_id, lambda s: s.check_completeness())

    @server.tool(structured_output=False)
    def set_homing(
        session_id: str,
        joint: str,
        method: str,
        reference: str = "",
        note: str = "",
    ) -> str:
        """Declare how one joint establishes absolute position at power-on.

        ``method`` is free text describing the procedure — "drive to negative
        limit switch at 20 mm/s, back off 2 mm, zero" — because a homing move
        is a procedure and not an enum. A joint with an absolute encoder needs
        none of this.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_homing(joint, method=method, reference=reference, note=note),
        )

    @server.tool(structured_output=False)
    def set_electrical_role(
        session_id: str,
        instance_id: str,
        role: str,
        current_a: float | None = None,
        capacity_a: float | None = None,
        voltage_v: float | None = None,
        voltage_min_v: float | None = None,
        voltage_max_v: float | None = None,
        needs_driver: bool | None = None,
        plant_current_a: float | None = None,
        rail: str = "",
        note: str = "",
    ) -> str:
        """Stamp electrical role/currents on a placed instance.

        Roles: ``source``, ``driver``, ``load``, ``controller``, ``passive``.
        ``capacity_a`` is supply capacity; ``current_a`` is electronics draw;
        ``plant_current_a`` is optional phase/load demand (never invent stall
        as continuous). Omitted fields keep prior values.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_electrical_role(
                instance_id,
                role,
                current_a=current_a,
                capacity_a=capacity_a,
                voltage_v=voltage_v,
                voltage_min_v=voltage_min_v,
                voltage_max_v=voltage_max_v,
                needs_driver=needs_driver,
                plant_current_a=plant_current_a,
                rail=rail,
                note=note,
            ),
        )

    @server.tool(structured_output=False)
    def set_bus_address(
        session_id: str,
        instance_id: str,
        address: int | str,
        bus: str | None = None,
    ) -> str:
        """Give a driver a unique address on its bus.

        Required for multi-drop buses (CAN, RS485, EtherCAT). Point-to-point
        buses (step/dir) resolve addressing without this. Completeness refuses
        shared addresses.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_bus_address(instance_id, address, bus=bus),
        )

    @server.tool(structured_output=False)
    def set_io_map(
        session_id: str,
        controller_instance: str,
        assignments: list[dict],
        note: str = "",
        status: str = "declared",
    ) -> str:
        """Declare controller signal ↔ connector pin / net / endpoint / HDL port.

        Each assignment needs ``signal`` plus at least one of
        ``connector_instance`` (+ optional ``pin``), ``endpoint``, ``net_id``,
        or ``hdl_port``. Does not invent pinouts — declare what you know.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.set_io_map(
                controller_instance,
                assignments,
                note=note,
                status=status,
            ),
        )

    @server.tool(structured_output=False)
    def check_io_maps(session_id: str, require_controller_maps: bool = False) -> str:
        """Validate I/O maps against real connectors, pin maps, nets, endpoints."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_io_maps(require_controller_maps=require_controller_maps),
        )

    @server.tool(structured_output=False)
    def bind_control_hdl(session_id: str, bindings: list[dict]) -> str:
        """Bind logical signals to franklin_ctrl_top ports (protocol only).

        Each binding: ``{"hdl_port", "signal", "controller_instance"?}``.
        Available ports include estop_in, authorized, clear_estop_req,
        torque_limit_hit, collision_stop, start, freeze_actuators, estop.
        Does not modify RTL or Python safety code paths. Not silicon evidence.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.bind_control_hdl(bindings),
        )

    @server.tool(structured_output=False)
    def check_control_hdl_binding(session_id: str, require_safety: bool = False) -> str:
        """Whether franklin_ctrl safety ports have declared plant bindings."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.check_control_hdl_binding(require_safety=require_safety),
        )

    @server.tool(structured_output=False)
    def evaluate_electronics(
        session_id: str,
        require_completeness: bool = True,
        require_controller_maps: bool = False,
        require_hdl_safety: bool = False,
        require_power_awg: bool = False,
        require_pin_maps: bool = False,
        include_harness: bool = True,
        include_power: bool = False,
    ) -> str:
        """Aggregate electronics gates: electrical, completeness, I/O, HDL, harness.

        Power architecture is optional (``include_power``) — use
        ``check_power_architecture`` / converters when ready. Read ``remedies``
        on failure; repeating the same incomplete fit-out fails the same way.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.evaluate_electronics(
                require_completeness=require_completeness,
                require_controller_maps=require_controller_maps,
                require_hdl_safety=require_hdl_safety,
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
                include_harness=include_harness,
                include_power=include_power,
            ),
        )

    @server.tool(structured_output=False)
    def write_electronics_package(
        session_id: str,
        path: str,
        require_completeness: bool = True,
        require_controller_maps: bool = False,
        require_hdl_safety: bool = False,
        require_power_awg: bool = False,
        require_pin_maps: bool = False,
        include_harness: bool = True,
        include_power: bool = False,
    ) -> str:
        """Write hashed electronics.md / electronics.json (system package, not Gerber).

        Path must fall inside the workspace allowlist (typically
        ``artifacts/...``). Includes nets, pin/I/O maps, HDL bindings,
        electrical instances, and shopping lines.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.write_electronics_package(
                path,
                require_completeness=require_completeness,
                require_controller_maps=require_controller_maps,
                require_hdl_safety=require_hdl_safety,
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
                include_harness=include_harness,
                include_power=include_power,
            ),
        )

    @server.tool(structured_output=False)
    def world_frames(session_id: str) -> str:
        """Where every link and site actually ended up after compiling.

        A mate anti-aligns the two port frames, so a site's +Z must point *out*
        of its own link. That is undiscoverable from the schema, and a tree
        authored with every normal the same way compiles, validates and
        simulates while being inside out. This reports the solved transforms so
        the convention can be read off the first compile, and flags any child
        whose geometry landed behind the face it mates to.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.mate_convention import (
                audit_mate_convention,
            )
            from physical_agent.hardware.mate_convention import (
                world_frames as _frames,
            )

            audit = audit_mate_convention(session.assembly)
            return {
                "ok": audit["ok"],
                **_frames(session.assembly),
                "audit": audit,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_bearings(
        session_id: str,
        static_safety: float = 2.0,
        life_mrev: float = 100.0,
    ) -> str:
        """Size every joint's bearing against the load measured at that joint.

        Walks the mate tree, weighs each joint's supported subtree, and resolves
        its weight into radial force, axial force, and the overturning moment
        about the joint axis — the load that actually kills an undersized
        bearing, and the one you cannot see by comparing bore diameters.

        Selection is by C₀ against ``static_safety`` and by L10 life against
        ``life_mrev``, and the binding constraint is named so "run it slower"
        and "buy a bigger one" are distinguishable. A deep-groove ball bearing
        is refused for a joint carrying moment rather than being derated into
        one, because a single one does not take moment at any size.

        Static gravity at one pose: no inertia, no landing impact, no preload.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.bearings import check_bearings as _check

            return _check(
                session.assembly,
                static_safety=static_safety,
                life_mrev=life_mrev,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def run_balance_controller(
        session_id: str,
        duration_s: float = 1.5,
        push_n: list[float] | None = None,
        push_at_s: float = 0.4,
        torque_limit_nm: float = 200.0,
        friction: float = 0.7,
        target_com_xy_m: list[float] | None = None,
        speed_factor: float = 0.0,
        control_rate_hz: float = 250.0,
    ) -> str:
        """Run a torque-level balance controller and judge what it produced.

        This closes the loop the zero-moment-point judge was missing an end of.
        ``speed_factor`` paces wall clock: ``0`` uncapped (default), ``1.0`` /
        ``0.5`` / ``0.25`` for realtime fractions on a laptop. Pace misses are
        counted — not hardware realtime validation.

        Standing balance only — no footstep planning, no gait, no MPC.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.run_balance_controller(
                duration_s=duration_s,
                push_n=push_n,
                push_at_s=push_at_s,
                torque_limit_nm=torque_limit_nm,
                friction=friction,
                target_com_xy_m=target_com_xy_m,
                speed_factor=speed_factor,
                control_rate_hz=control_rate_hz,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def list_world_kinds() -> str:
        """Every generated test environment, and what each one is for.

        Read from the generator, so this list and the one `generate_test_world`
        will accept cannot drift apart.
        """

        from .hardware.terrain import LAYER_OPS
        from .hardware.world import (HEIGHTFIELD_KINDS, SURFACES, WORLD_KINDS,
                                     generate_world, world_scope)

        rows = []
        for kind in WORLD_KINDS:
            sample = generate_world(kind, seed=0, difficulty=0.5)
            rows.append({"kind": kind, "notes": sample.notes,
                         "continuous_surface": kind in HEIGHTFIELD_KINDS,
                         "spawn_m": list(sample.spawn_m)})
        return json.dumps({
            "schema": "franklin.world.kinds.v1",
            "kinds": rows,
            "surfaces": SURFACES,
            "terrain_layer_ops": {op: list(params)
                                  for op, params in LAYER_OPS.items()},
            "scope": world_scope(),
        }, indent=2, default=str)

    @server.tool(structured_output=False)
    def generate_test_world(
        kind: str = "rough",
        seed: int = 0,
        difficulty: float = 0.5,
        extent_m: float = 8.0,
    ) -> str:
        """Build one generated environment and describe the ground it makes.

        Returns the world's digest, its spawn point, and the terrain's measured
        relief and slope — the numbers that say whether a machine can be
        expected to stand on it at all. Relief alone does not: a metre of
        relief over sixteen metres is a car park.

        ``difficulty`` scales the feature that makes each kind hard, so a
        design can be swept against a monotonically harder sequence rather than
        against a set of unrelated worlds.
        """

        from .hardware.terrain import field_summary
        from .hardware.world import (generate_world, world_display_summary,
                                     world_scope)

        world = generate_world(kind, seed=seed, difficulty=difficulty,
                               extent_m=extent_m)
        return json.dumps({
            "schema": "franklin.world.generated.v1",
            "world": world.summary(),
            "notes": world.notes,
            "spawn_m": list(world.spawn_m),
            "heading_rad": world.heading_rad,
            "difficulty": world.difficulty,
            "terrain": (field_summary(world.heightfield)
                        if world.heightfield else None),
            "display": world_display_summary(world),
            "scope": world_scope(),
        }, indent=2, default=str)

    @server.tool(structured_output=False)
    def set_test_environment(
        session_id: str,
        kind: str | None = "rough",
        seed: int = 0,
        difficulty: float = 0.5,
    ) -> str:
        """Put the session's design into a generated environment, or clear it.

        The terrain becomes ordinary instances with ``category="environment"``,
        so it appears in the viewer and in the compiled MJCF. Pass ``kind=None``
        to go back to the default plane.

        A world set here supersedes the flat plane rather than adding to it.
        Two ground surfaces at the same height is a machine standing on
        whichever the solver reached first, and the flat one is always there.
        """

        return _guard_design(
            designs, session_id,
            lambda s: s.set_environment(kind, seed=seed, difficulty=difficulty))

    @server.tool(structured_output=False)
    def run_locomotion_sim(
        session_id: str,
        phases: list[dict] | None = None,
        speed_factor: float = 0.0,
        control_rate_hz: float = 250.0,
        torque_limit_nm: float = 200.0,
        friction: float = 0.7,
        lateral_m: float = 0.03,
        seed: int = 0,
    ) -> str:
        """Closed-loop CoM weight-shift locomotion sim (continuous MuJoCo plant).

        Default schedule shifts the CoM left/right under the torque balance
        controller. Not a gait generator. ``speed_factor`` 1/0.5/0.25 paces
        wall clock for laptop realtime. Verifiers decide hold vs fall.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_locomotion_sim(
                phases=phases,
                speed_factor=speed_factor,
                control_rate_hz=control_rate_hz,
                torque_limit_nm=torque_limit_nm,
                friction=friction,
                lateral_m=lateral_m,
                seed=seed,
            ),
        )

    @server.tool(structured_output=False)
    def check_fatigue(
        session_id: str,
        duty_cases: list[dict[str, Any]],
        member_stress_pa: dict[str, float] | None = None,
        surface: str = "machined",
        reliability: float = 0.90,
    ) -> str:
        """Cumulative fatigue damage over a duty spectrum — the governing check.

        A leg does not fail by yielding; it fails by fatigue, and every other
        number Franklin produces is a static-gravity number. Each duty case is
        ``{"id", "activity", "cycles", "peak_load", "minimum_load"}`` where
        ``activity`` keys the ground-reaction impact factor (standing, walking,
        brisk_walking, running, landing_from_step, stumble_recovery).

        Damage is Palmgren-Miner against handbook S-N data with a Goodman mean
        correction, surface and reliability knockdowns applied. Steel has an
        endurance limit; aluminium does not, so an aluminium part passed on
        yield can still have a finite life — which is the fact this exists to
        surface.

        ``member_stress_pa`` maps an instance to the stress it sees per unit
        load, normally from a frame FEA run. Without it parts are listed and
        marked unevaluated rather than passed.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.loads import check_fatigue as _check

            return _check(
                session.assembly,
                duty_cases,
                member_stress_pa=member_stress_pa,
                surface=surface,
                reliability=reliability,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_solid_fea(
        session_id: str,
        instance_id: str,
        voxel_m: float,
        fixed: list[dict[str, Any]],
        loads: list[dict[str, Any]],
        regions: list[dict[str, Any]] | None = None,
        safety_factor: float = 1.5,
    ) -> str:
        """Solid finite elements for a part a beam formula cannot describe.

        A hip yoke or knee housing is not slender, so frame elements are the
        wrong tool and this is the right one. The part is voxelised with the
        same containment test that weighs it — so ``cut`` primitives are holes
        in the mesh — and every voxel becomes six tetrahedra.

        ``fixed`` and ``regions`` are boxes ``{"id", "minimum_m", "maximum_m"}``;
        a region thinner than one voxel selects no node and is refused. ``loads``
        are ``{"region", "force_n"}``, spread over that region's nodes.

        The boundary is stair-stepped, so peak stress at a fillet or bore edge
        is a mesh artefact — design to ``p95_von_mises_pa``, not the maximum.
        Constant-strain tets are over-stiff: halve the voxel and re-run, and if
        the answer moves the mesh was the answer.

        Does not stamp fab evidence — use ``run_structural_fea`` for that.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fea_solid import solve_part

            return solve_part(
                session.assembly,
                instance_id,
                voxel_m=voxel_m,
                fixed=fixed,
                loads=loads,
                regions=regions,
                safety_factor=safety_factor,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def run_structural_fea(
        session_id: str,
        backend: str = "fea_solid",
        instance_id: str | None = None,
        voxel_m: float = 0.005,
        fixed: list[dict[str, Any]] | None = None,
        loads: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any]] | None = None,
        safety_factor: float = 1.5,
        attach: bool = True,
        applied_load_kg: float | None = None,
        evidence_id: str = "structural_fea",
    ) -> str:
        """Structural solver adapter → hashed structural_fea bag → honesty/fab gates.

        Backends: ``analytic`` (honesty only), ``fea_solid`` (estimated voxel FEA
        stamped as status=estimated), ``calculix`` (skips unless bound — never
        invents), ``skfem`` (Galerkin Hex2 on rectangular members; estimated
        bag, computed report). Prefer this over raw solve_solid_fea when closing
        gates.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.run_structural_fea(
                backend=backend,
                instance_id=instance_id,
                voxel_m=voxel_m,
                fixed=fixed,
                loads=loads,
                regions=regions,
                safety_factor=safety_factor,
                attach=attach,
                applied_load_kg=applied_load_kg,
                evidence_id=evidence_id,
            ),
        )

    @server.tool(structured_output=False)
    def thin_unloaded_material(
        session_id: str,
        instance_id: str,
        voxel_m: float = 0.005,
        fixed: list[dict[str, Any]] | None = None,
        loads: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any]] | None = None,
        safety_factor: float = 1.5,
        relative_threshold: float = 0.15,
        keepout_voxels: int = 1,
        max_cuts: int = 64,
        apply: bool = False,
    ) -> str:
        """Stress-driven topology thin for printed / chunky solids.

        Runs voxel FEA, proposes constructive cuts on unloaded voxels (protecting
        fixed/load keep-outs), optionally applies them. Estimated only — never
        physical_validation. Prefer analyse_printability after apply.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.thin_unloaded_material(
                instance_id=instance_id,
                voxel_m=voxel_m,
                fixed=fixed,
                loads=loads,
                regions=regions,
                safety_factor=safety_factor,
                relative_threshold=relative_threshold,
                keepout_voxels=keepout_voxels,
                max_cuts=max_cuts,
                apply=apply,
            ),
        )

    @server.tool(structured_output=False)
    def run_autonomous_designer_tool(
        goal: str,
        domain_hint: str | None = None,
        template: str | None = None,
        dof_min: int | None = None,
        reach_m: float | None = None,
        free_standing: bool | None = None,
        height_m: float | None = None,
        body_plan: str | None = None,
        require_grounded_components: bool | None = None,
        payload_kg: float | None = None,
        endurance_min: float | None = None,
        rotor_count: int | None = None,
        wind_m_s: float | None = None,
        project_backends: bool = True,
        run_simulate: bool = False,
        auto_revise: bool = True,
        max_revisions: int = 1,
        seed: int = 0,
        persist_fel: bool = True,
        resume_prior: bool = True,
        save_transcript: bool = True,
        emit_kit_package: bool = True,
    ) -> str:
        """Autonomous designer: goal → decompose → build sub-modules → combine.

        Prefer decompose_design_goal + manual design session tools when you
        want to reason about parts yourself. This tool runs the full pipeline
        internally: FEL Core IR seed, sub-module decomposition, backend
        projections (aerial sizing / codesign compile), and optional kit
        package. Compounds via DesignStore + creative graph when persist_fel
        is true. Does not invent manufacturer SKUs or set physical_validation.
        """

        from physical_agent.hardware.autonomous_designer import run_autonomous_designer

        try:
            report = run_autonomous_designer(
                {
                    "goal": goal,
                    "domain_hint": domain_hint,
                    "template": template,
                    "dof_min": dof_min,
                    "reach_m": reach_m,
                    "free_standing": free_standing,
                    "height_m": height_m,
                    "body_plan": body_plan,
                    "require_grounded_components": require_grounded_components,
                    "payload_kg": payload_kg,
                    "endurance_min": endurance_min,
                    "rotor_count": rotor_count,
                    "wind_m_s": wind_m_s,
                    "project_backends": project_backends,
                    "run_simulate": run_simulate,
                    "auto_revise": auto_revise,
                    "max_revisions": max_revisions,
                    "seed": seed,
                    "persist_fel": persist_fel,
                    "resume_prior": resume_prior,
                    "emit_kit_package": emit_kit_package,
                },
                workspace=designs.workspace,
                save_transcript=save_transcript,
            )
            return json.dumps(report, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def run_fab_ready_loop(
        session_id: str,
        max_revisions: int = 3,
        output_dir: str | None = None,
        seed_close: bool = True,
        write_fabrication: bool = True,
    ) -> str:
        """Task-shaped Part-0 loop: judge fab_ready → revise causes → re-judge.

        Same product shape as the block-move task session. Gate closers stay
        internal. Does not invent continuous torque, stock, gait, or
        physical_validation.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.run_fab_ready_loop(
                max_revisions=max_revisions,
                output_dir=output_dir,
                seed_close=seed_close,
                write_fabrication=write_fabrication,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def run_prompt_to_fab_ready(
        goal: str,
        domain_hint: str | None = None,
        free_standing: bool | None = None,
        height_m: float | None = None,
        body_plan: str | None = None,
        payload_kg: float | None = None,
        rotor_count: int | None = None,
        seed: int = 0,
        max_fab_revisions: int = 3,
        max_revisions: int = 1,
        auto_revise: bool = True,
        project_backends: bool = True,
    ) -> str:
        """Goal → propose → fab_ready loop → kit (task-shaped robotics path).

        Designer proposes; fab loop is the judge. Prefer this over free-roaming
        Studio tools when the acceptance criterion is Part-0 fab_ready.
        Never sets physical_validation.
        """

        from physical_agent.hardware.fab_ready_loop import run_prompt_to_fab_ready as _run

        try:
            report = _run(
                {
                    "goal": goal,
                    "domain_hint": domain_hint,
                    "free_standing": free_standing,
                    "height_m": height_m,
                    "body_plan": body_plan,
                    "payload_kg": payload_kg,
                    "rotor_count": rotor_count,
                    "seed": seed,
                    "max_revisions": max_revisions,
                    "auto_revise": auto_revise,
                    "project_backends": project_backends,
                    "persist_fel": False,
                    "resume_prior": False,
                    "emit_kit_package": False,
                    "run_walk_check": False,
                },
                workspace=designs.workspace,
                max_fab_revisions=max_fab_revisions,
                save_transcript=False,
            )
            return json.dumps(report, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def propose_autonomous_design_candidates(
        goal: str,
        domain_hint: str | None = None,
        template: str | None = None,
        dof_min: int | None = None,
        reach_m: float | None = None,
        rotor_count: int | None = None,
        payload_kg: float | None = None,
        seed: int = 0,
    ) -> str:
        """Propose a seeded FEL design for a goal without running projections."""

        from physical_agent.hardware.autonomous_designer import propose_fel_design

        try:
            payload = propose_fel_design(
                {
                    "goal": goal,
                    "domain_hint": domain_hint,
                    "template": template,
                    "dof_min": dof_min,
                    "reach_m": reach_m,
                    "rotor_count": rotor_count,
                    "payload_kg": payload_kg,
                    "seed": seed,
                }
            )
            return json.dumps(payload, indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def get_autonomous_designer_schema() -> str:
        """JSON schema for AutonomousDesignBrief."""

        from physical_agent.hardware.autonomous_designer import autonomous_designer_schema

        return json.dumps(autonomous_designer_schema(), indent=2)

    @server.tool(structured_output=False)
    def decompose_design_goal(
        goal: str,
        domain_hint: str | None = None,
    ) -> str:
        """Decompose a design goal into independently buildable sub-modules.

        Always call this before building anything. Returns sub-modules with
        the catalogue part categories each one needs. Then for each sub-module:
        open a design session, use list_parts to find parts for that module,
        add_part and mate_parts to assemble it, and save_design. Finally
        combine the sub-modules in a host session with add_subassembly /
        mate_parts.

        This is the required workflow for every design goal — no exceptions.
        """

        from physical_agent.hardware.autonomous_designer import (
            AutonomousDesignBrief,
            _infer_domain,
        )
        from physical_agent.hardware.studio_decompose import decompose_goal

        try:
            brief = AutonomousDesignBrief(
                goal=goal, domain_hint=domain_hint,
            )
            domain = _infer_domain(brief)
            decomposition = decompose_goal(goal)
            subs = decomposition.subcomponents

            if len(subs) < 2:
                subs = _functional_submodules(goal, domain)

            return json.dumps({
                "ok": True,
                "goal": goal,
                "domain": domain,
                "submodules": [
                    {
                        "id": s.id if hasattr(s, "id") else s["id"],
                        "title": s.title if hasattr(s, "title") else s["title"],
                        "goal": s.goal if hasattr(s, "goal") else s["goal"],
                        "part_categories": (
                            s.get("part_categories", [])
                            if isinstance(s, dict)
                            else getattr(s, "part_categories", [])
                        ),
                        "depends_on": (
                            s.depends_on if hasattr(s, "depends_on")
                            else s.get("depends_on", [])
                        ),
                    }
                    for s in subs
                ],
                "workflow": (
                    "For each submodule: (1) open_design_session empty, "
                    "(2) list_parts with the part_categories to find parts, "
                    "(3) add_part for each needed part, "
                    "(4) mate_parts to join them with appropriate joints, "
                    "(5) save_design. "
                    "Then open a host session and add_subassembly / mate_parts "
                    "to combine all submodules."
                ),
                "physical_validation": False,
            }, indent=2)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    @server.tool(structured_output=False)
    def list_structural_backends(session_id: str) -> str:
        """List structural solver backends and whether CalculiX ccx is available."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.list_structural_backends(),
        )

    @server.tool(structured_output=False)
    def actuator_envelope(
        session_id: str,
        instance_id: str,
        bus_voltage_v: float,
        current_limit_a: float,
        ratio: float = 1.0,
        reduction: str = "direct_drive",
        link_inertia_kg_m2: float | None = None,
    ) -> str:
        """Torque-speed envelope and transparency for a placed actuator.

        A motor has a torque at every speed, not one torque: flat at the
        driver's current limit up to the corner, then falling as back-EMF eats
        the voltage headroom. A joint sized on stall torque has not been sized
        for the speed it runs at.

        Also reports reflected inertia (``J_rotor·N²``) and back-driving
        efficiency (``2 − 1/η``, which reaches zero at 50% and self-locks below
        it). Reflected inertia grows as the *square* of the ratio while torque
        grows linearly — that asymmetry is the whole direct-drive argument, and
        it is what shatters high-ratio joints on impact.

        ``reduction`` is direct_drive, belt, planetary_single, planetary_double,
        cycloidal, strain_wave, or worm.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.actuator_physics import analyse_actuator

            part = session.assembly.instance(instance_id).part
            return analyse_actuator(
                part,
                bus_voltage_v=bus_voltage_v,
                current_limit_a=current_limit_a,
                ratio=ratio,
                reduction=reduction,
                link_inertia_kg_m2=link_inertia_kg_m2,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_regeneration(
        session_id: str,
        joint_torque_nm: list[float],
        joint_speed_rad_s: list[float],
        timestep_s: float,
        pack_voltage_v: float = 43.2,
        pack_capacity_ah: float = 20.0,
        pack_max_charge_c: float = 0.7,
    ) -> str:
        """Where the energy goes when a joint does negative work.

        A knee lowering a body is a generator. If the pack cannot take the
        charge current the bus voltage climbs until a driver faults or a cell is
        damaged, so this reports what a brake resistor would have to dissipate
        rather than assuming the energy disappears.
        """

        def _run(_session: Any) -> dict[str, Any]:
            from physical_agent.hardware.actuator_physics import regeneration

            return regeneration(
                joint_torque_nm=joint_torque_nm,
                joint_speed_rad_s=joint_speed_rad_s,
                timestep_s=timestep_s,
                pack_voltage_v=pack_voltage_v,
                pack_capacity_ah=pack_capacity_ah,
                pack_max_charge_c=pack_max_charge_c,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_state_estimation(
        session_id: str,
        imu: str = "industrial_mems",
        stance_duration_s: float = 0.6,
        flight_duration_s: float = 0.4,
        foot_slip_m: float = 0.002,
    ) -> str:
        """Can this machine know where it is well enough to place a foot?

        Propagates declared sensor noise into a base-pose uncertainty. An
        unaided IMU's position error grows as t², so leg odometry has to bound
        it — and leg odometry is only valid while a foot is genuinely planted.
        The verdict is whether the error at touchdown is small against the foot.

        ``imu`` is consumer_mems, industrial_mems, or tactical_mems; the spread
        between them is large enough to change the answer.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.estimation import state_estimator_budget

            return state_estimator_budget(
                session.assembly,
                imu=imu,
                stance_duration_s=stance_duration_s,
                flight_duration_s=flight_duration_s,
                foot_slip_m=foot_slip_m,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_functional_safety(
        session_id: str,
        functions: list[dict[str, Any]] | None = None,
        permitted_force_n: float | None = None,
        region_stiffness_n_per_m: float | None = None,
        region_label: str = "declared contact region",
        maximum_speed_m_s: float | None = None,
        store: bool = True,
    ) -> str:
        """Assess the declared safety architecture, ISO 13849 / ISO TS 15066.

        Each function is ``{"id", "hazard", "kind", "category",
        "diagnostic_coverage", "channels", "cross_monitored",
        "hardware_enforced", "required_performance_level"}``. ``kind`` is sto,
        sos, sls, slp, emergency_stop, or enabling.

        A safe-torque-off that is not ``hardware_enforced`` is refused however
        good its category: a software torque limit runs on the same processor
        as the fault it is meant to protect against. A design with no declared
        functions is reported as having no safety architecture — which is not
        the same as being unsafe, and not the same as being safe.

        For a collaborative speed limit, supply ``permitted_force_n`` and
        ``region_stiffness_n_per_m`` from ISO/TS 15066 for the contact region
        you are assessing. Franklin does not ship those tables — they are a
        human body model, and this tree is morphology-neutral — so an
        unsupplied limit is reported unevaluated rather than defaulted.

        Not a certification. A performance level is awarded against a documented
        process and validation testing, neither of which happens here.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.functional_safety import (
                check_functional_safety as _check,
            )
            from physical_agent.hardware.functional_safety import (
                set_safety_functions,
            )

            if functions and store:
                set_safety_functions(session.assembly, functions)
            return _check(
                session.assembly,
                functions,
                permitted_force_n=permitted_force_n,
                region_stiffness_n_per_m=region_stiffness_n_per_m,
                region_label=region_label,
                maximum_speed_m_s=maximum_speed_m_s,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_tool_accuracy(
        session_id: str,
        tool_instance: str | None = None,
        calibrated: bool = False,
        default_backlash_arcmin: float = 3.0,
    ) -> str:
        """Where the tool actually ends up, given every tolerance in the chain.

        Keeps repeatability and accuracy apart, because conflating them is the
        classic error: repeatability is scatter about the same commanded point
        and is what a datasheet quotes; accuracy carries every link-length and
        joint-axis error and is what decides whether the machine can work from
        CAD coordinates. They are routinely an order of magnitude apart.

        Set ``calibrated`` to see what identifying the kinematic model would
        buy — usually most of the gap.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.accuracy import (
                budget_from_design,
                calibration_plan,
            )

            budget = budget_from_design(
                session.assembly,
                tool_instance=tool_instance,
                calibrated=calibrated,
                default_backlash_arcmin=default_backlash_arcmin,
            )
            if budget.get("status") != "not_applicable":
                budget["calibration_plan"] = calibration_plan(session.assembly)
            return budget

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def analyse_hand(
        session_id: str,
        tendon_routes: list[dict[str, Any]],
        finger_links: list[dict[str, Any]],
        grasp_contacts: list[dict[str, Any]],
        object_mass_kg: float = 0.5,
        pad: str = "silicone_pad",
        acceleration_m_s2: float = 5.0,
    ) -> str:
        """Whether a tendon-driven hand can actually pick the thing up.

        Four calculations that decide a hand: the capstan loss down the tendon
        route (three 90° wraps at µ=0.2 costs 61% of the force), how an
        underactuated finger divides that between phalanges (set by pulley
        radii, not by the controller), whether the contacts achieve force
        closure (the grasp matrix must span all six wrench dimensions — two
        opposed fingertips do not), and the pinch force needed including the
        arm's acceleration, which is the term that gets left out.

        ``pad`` is bare_aluminium, abs_printed, tpu_printed, silicone_pad,
        nitrile_pad, or gecko_adhesive.
        """

        def _run(_session: Any) -> dict[str, Any]:
            from physical_agent.hardware.hands import analyse_hand as _analyse

            return _analyse(
                routes=tendon_routes,
                finger=finger_links,
                contacts=grasp_contacts,
                object_mass_kg=object_mass_kg,
                pad=pad,
                acceleration_m_s2=acceleration_m_s2,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_frame_fea(
        session_id: str,
        nodes: list[dict[str, Any]],
        members: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        supports: list[dict[str, Any]],
        loads: list[dict[str, Any]],
        deflection_limit_ratio: float = 250.0,
        safety_factor: float = 1.5,
    ) -> str:
        """Solve a structural frame by finite elements, not by a beam formula.

        Each member is a 3D Euler-Bernoulli frame element with six degrees of
        freedom per node; the global stiffness matrix is assembled and ``K u =
        f`` solved. That means the *load path* is solved rather than assumed,
        which is what a cantilever formula cannot do for a structure whose
        members share load and restrain each other — a legged robot, for
        instance.

        ``sections`` are ``{"id", "area_m2", "inertia_y_m4", "inertia_z_m4",
        "torsion_constant_m4", "extreme_fibre_y_m", "extreme_fibre_z_m"}``.
        ``supports`` are ``{"node", "fixed": [ux,uy,uz,rx,ry,rz]}``. ``loads``
        are ``{"node", "force_n", "moment_nm"}`` in global axes.

        A member's local x runs A→B and local y comes off global Z, so a
        rectangular section may need ``roll_rad`` to stand the right way up —
        getting that wrong is a factor-of-four deflection error that looks
        plausible.

        Linear and elastic, slender members only. Wrong for a thick plate or a
        cast bracket, where only a meshed solid is right. No plasticity, no
        contact, no geometric non-linearity, no semi-rigid joints.
        """

        def _run(_session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fea import solve_frame

            return solve_frame(
                nodes,
                members,
                sections,
                supports,
                loads,
                deflection_limit_ratio=deflection_limit_ratio,
                safety_factor=safety_factor,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def part_drawing(
        session_id: str,
        instance_id: str,
        sheet: str = "A3",
        path: str | None = None,
    ) -> str:
        """A dimensioned 2D drawing of one part, as SVG.

        Three third-angle orthographic views from the part's own geometry, with
        overall dimensions, a hole table keyed to the holes actually modelled,
        any feature control frames from the part's tolerance scheme, and a
        title block. This is the document a shop quotes from.

        No sections, no detail or auxiliary views, no hidden-line removal: a
        dimensioned general arrangement, and the sheet says so on its face.
        Pass ``path`` to write the SVG; otherwise metadata comes back and the
        drawing is available in Studio at ``/drawing``.
        """

        def _run(session: Any) -> dict[str, Any]:
            from pathlib import Path as _Path

            from physical_agent.hardware.drawing import part_drawing as _drawing

            payload = _drawing(session.assembly, instance_id, sheet=sheet)
            if path:
                target = _Path(path).expanduser()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(payload["svg"])
                payload["path"] = str(target)
            # The SVG is large; it goes to a file or to Studio, not inline.
            payload.pop("svg", None)
            return {"ok": True, **payload}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def set_tolerance_scheme(
        session_id: str,
        part_id: str,
        pattern_id: str,
        clearance_hole_m: float,
        fastener_m: float,
        fixed_fastener: bool = False,
    ) -> str:
        """Give a part a datum scheme and a positional tolerance that follows.

        The positional tolerance is *computed* from the clearance the fastener
        actually has — ``T = H − F`` shared between two clearance parts, or
        ``T = (H − F)/2`` when one part is tapped — and stated at maximum
        material condition so the shop gets the bonus tolerance it is owed.
        Picking a positional tolerance by eye is the commonest reason a first
        article does not assemble.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.gdt import (
                get_schemes,
                scheme_for_bolt_pattern,
                set_schemes,
            )

            scheme = scheme_for_bolt_pattern(
                part_id,
                pattern_id,
                clearance_hole_m,
                fastener_m,
                fixed_fastener=fixed_fastener,
            )
            problems = scheme.validate_scheme()
            if problems:
                return {"ok": False, "problems": problems}
            existing = [item for item in get_schemes(session.assembly) if item.part_id != part_id]
            set_schemes(session.assembly, [*existing, scheme])
            return {"ok": True, **scheme.as_dict()}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_tolerances(session_id: str) -> str:
        """Validate every declared tolerance scheme, and name parts without one."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.gdt import check_tolerances as _check

            return _check(session.assembly)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_cable_routes(
        session_id: str,
        routes: list[dict[str, Any]] | None = None,
        samples: int = 3,
        store: bool = True,
    ) -> str:
        """Measure cable routes across the range of motion, and check their bends.

        A route is ``{"id", "net", "outside_diameter_m", "duty", "waypoints"}``
        where each waypoint is ``{"instance_id", "position_m", "fixing"}``.
        Attaching waypoints to *parts* is the point: when a joint moves, the
        route moves with it, so length is a function of pose.

        Reports the length at every sampled pose — the cable must be cut for the
        longest and must not be taut at the shortest, and a harness that fits at
        rest and tears at full extension is the commonest wiring failure in an
        articulated machine. Corners are checked against the cable's own minimum
        bend radius: 4 diameters fixed, 8 flexing, 10 shielded or continuous-flex.

        ``duty`` is fixed, flexing, continuous_flex, shielded, or coaxial. Omit
        ``routes`` to re-check the ones already stored on the design.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.routing import (
                CableRoute,
                check_routes,
                get_routes,
                set_routes,
            )

            resolved = (
                [CableRoute.model_validate(item) for item in routes]
                if routes
                else get_routes(session.assembly)
            )
            if not resolved:
                return {
                    "ok": False,
                    "error": (
                        "no cable routes given and none stored on the design; "
                        "pass routes with waypoints attached to instances"
                    ),
                }
            if routes and store:
                set_routes(session.assembly, resolved)
            return check_routes(session.assembly, resolved, samples=samples)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_thermal(
        session_id: str,
        mounting: str = "aluminium_bracket",
        ambient_c: float = 25.0,
        insulation_class: str = "F",
    ) -> str:
        """What each motor's winding actually reaches on its duty schedule.

        A continuous torque rating is a property of a motor *in a housing* at a
        duty, not of the motor. A frameless rotor and stator have no heat path
        of their own at all, so the same part rated 2.6 N·m continuous holds
        about half that in a printed bracket and more than that bonded into
        aluminium — this reports which one you have.

        ``mounting`` is free_air, printed_bracket, aluminium_bracket,
        aluminium_housing_bonded, aluminium_housing_finned, or liquid_cooled.
        ``insulation_class`` is A, E, B, F, H, or N.

        Requires a duty schedule: without one there is no RMS current, and a
        verdict from peak current would describe a machine that never stops.
        Steady state only, no iron loss, no forced convection.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.thermal import check_thermal as _check

            return _check(
                session.assembly,
                mounting=mounting,
                ambient_c=ambient_c,
                insulation_class=insulation_class,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def judge_dynamic_balance(session_id: str) -> str:
        """Judge the last motion run by zero-moment point, not CoM projection.

        Projecting the centre of mass onto the floor is the right question for a
        machine standing still and the wrong one for a machine doing something:
        accelerating the body moves the pressure point away from the CoM, so a
        robot about to fall reads as balanced until it does. This computes the
        ZMP from the *measured* CoM trajectory and reports how far the dynamics
        moved it — and how many frames the static check would have passed.

        Judges a trajectory that was executed. It does not claim a controller
        exists that would produce it, and it neglects centroidal angular
        momentum rate, which matters for fast swinging limbs.
        """

        def _run(session: Any) -> dict[str, Any]:
            snapshot = session.last_free_base
            verdict = None if snapshot is None else snapshot.get("dynamic_balance")
            if verdict is None:
                return {
                    "ok": False,
                    "error": (
                        "no free-base motion run to judge; call "
                        "hold_configuration, step_joint, or run_contact_schedule "
                        "first. The verdict is computed while the trajectory is "
                        "in hand, so it belongs to a run rather than to a request."
                    ),
                }
            return verdict

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def drill_schedule(session_id: str) -> str:
        """Every hole in every part, grouped by the tool that makes it.

        Reported in each part's own frame, because that is the frame it is set
        up in. A tapped hole names its *tapping* drill and the tap that follows
        — two different tools, and the tap drill is not the thread diameter.
        Ordered largest drill first, which is the order that stops a small
        drill wandering into a big hole.

        Not a CAM post: no feeds, speeds, peck cycles, or workholding.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.shopfloor import (
                drill_schedule as _schedule,
            )

            payload = _schedule(session.assembly)
            return {"ok": payload["hole_count"] > 0, **payload}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def bend_table(
        session_id: str,
        bends: list[dict[str, Any]],
        thickness_m: float,
        material: str = "5052-H32 aluminium",
        flange_lengths_m: list[float] | None = None,
    ) -> str:
        """Bend allowances and the flat blank length for a sheet part.

        Each bend is ``{"id", "angle_deg", "inside_radius_m", "position_m"}``
        with an optional ``"direction"``. The blank is the sum of the outside
        flange lengths *less* the bend deductions — cut to the sum and it comes
        out several millimetres long per bend.

        Checks the rules that actually stop a part being made: a radius tighter
        than the alloy will take without cracking, and a flange too short for a
        press brake to hold.
        """

        def _run(_session: Any) -> dict[str, Any]:
            from physical_agent.hardware.shopfloor import bend_table as _table

            return _table(
                bends,
                thickness_m=thickness_m,
                material=material,
                flange_lengths_m=flange_lengths_m,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def flat_pattern(
        session_id: str,
        instance_id: str,
        thickness_m: float,
        bends: list[dict[str, Any]] | None = None,
        dxf_path: str | None = None,
    ) -> str:
        """The developed blank for a sheet part, with its holes on it.

        Checks hole-to-bend clearance: a hole within 1.5 thicknesses of a bend
        pulls oval as the metal moves, and finding that out after the brake is
        expensive. Pass ``dxf_path`` to write the blank as DXF for a waterjet or
        laser — outline, holes, and bend lines on their own layer so a cutter
        does not cut them.
        """

        def _run(session: Any) -> dict[str, Any]:
            from pathlib import Path as _Path

            from physical_agent.hardware.shopfloor import (
                flat_pattern as _pattern,
            )
            from physical_agent.hardware.shopfloor import flat_pattern_dxf

            payload = _pattern(session.assembly, instance_id, thickness_m=thickness_m, bends=bends)
            if dxf_path:
                target = _Path(dxf_path).expanduser()
                target.parent.mkdir(parents=True, exist_ok=True)
                text = flat_pattern_dxf(payload)
                target.write_text(text)
                payload["dxf_path"] = str(target)
                payload["dxf_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            return {"ok": payload["ok"], **payload}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def list_bearings() -> str:
        """Every bearing Franklin can size, with its C and C₀ ratings."""

        from physical_agent.hardware.bearings import bearing_index

        return json.dumps(bearing_index(), indent=2, default=str)

    @server.tool(structured_output=False)
    def list_electronics() -> str:
        """The electrical component library: drivers, encoders, buses, wire, cells.

        Every entry carries the parameters the electrical checkers need —
        continuous and peak current, voltage range, bus and device count,
        encoder counts and absoluteness, wire ampacity and mass per metre, cell
        energy and specific energy. Place them with ``add_part`` using builders
        ``motor_driver``, ``encoder``, ``bus_controller``, ``wire``,
        ``electrical_connector`` (prefer for harness), ``connector``, and
        ``cell``. Author with ``set_electrical_role`` / ``set_bus_address`` /
        ``set_io_map``; verify with ``evaluate_electronics``.
        """

        from physical_agent.hardware.electronics import electronics_index

        return json.dumps(electronics_index(), indent=2, default=str)

    @server.tool(structured_output=False)
    def verify_design(
        session_id: str,
        include_motion: bool = True,
        include_sizing: bool = False,
        include_completeness: bool = False,
    ) -> str:
        """Everything wrong with the design, as typed faults.

        One shape for every checker: each fault carries a stable ``code``, the
        ``instances`` it is about, and ``measured`` against ``required`` with a
        ``residual`` — so "what is wrong, where, and by how much" is readable
        without parsing prose.

        Range-of-motion clearance runs by default (``include_motion=True``):
        rest-pose checks alone miss mid-travel fouls. Set it false only when
        you deliberately want an incomplete report.

        ``complete`` is false when a check did not run, and ``errored_checks``
        lists any that were asked for and failed. A report with faults=0 and a
        non-empty ``errored_checks`` has not shown the design to be sound.
        ``fingerprint`` is stable for the same design, so re-running after an
        edit shows whether the fix worked.

        ``include_completeness`` adds the cross-domain rule — every movable
        joint needs an encoder, a driver, a rated conductor, a bus address and
        a homing procedure. It is off by default because a mechanically sound
        layout with no electronics yet is a legitimate intermediate state.
        """

        from physical_agent.hardware.faults import verify as _verify

        def _run(session: Any) -> dict[str, Any]:
            report = _verify(
                session.assembly,
                include_motion=include_motion,
                include_sizing=include_sizing,
                include_completeness=include_completeness,
            )
            return {"ok": report.passed, **report.as_dict()}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def run_mission(session_id: str, waypoints: list[dict]) -> str:
        """Test the design against a whole job, not one point.

        Each waypoint is ``{"id", "subject", "target_m": [x,y,z]}`` with an
        optional ``tolerance_m``. Every failure carries a ``diagnosis`` naming a
        measured quantity and a direction to change — a shortfall in metres for
        an unreachable point, the blocking pair for a fouled path — so a failed
        mission says what to do next rather than only that it failed.
        """

        from physical_agent.hardware.mission import (
            Mission,
            Waypoint,
        )
        from physical_agent.hardware.mission import (
            run_mission as _run_mission,
        )

        def _run(session: Any) -> dict[str, Any]:
            mission = Mission(
                id="mcp-mission",
                waypoints=[Waypoint(**item) for item in waypoints],
            )
            report = _run_mission(session.assembly, mission)
            return {"ok": report.passed, **report.as_dict()}

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def size_actuators(session_id: str) -> str:
        """Measure what each drive has to deliver, against what it is rated for.

        Gravity peaks come from held poses; friction and acceleration effort
        come from inverse-dynamics curves on the articulated model (not a
        ramped end-to-end sweep). Available torque uses a declared
        torque-speed curve. A joint that cannot hold its command is reported
        as stalled and its figure is a lower bound.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.robotics import size_drives

            return size_drives(session.editor.assembly, samples=4000).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_electrical(session_id: str) -> str:
        """Power budget, connectivity rules, and harness lengths from geometry."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.electrical import analyse_electrical

            return analyse_electrical(session.editor.assembly).as_dict()

        return _guard_design(designs, session_id, _run)

    # -- the engineering loop: predict, measure, correct ---------------- #

    @server.tool(structured_output=False)
    def record_prediction(
        session_id: str,
        subject: str,
        quantity: str,
        expected: float,
        unit: str,
        basis: str,
        tolerance: float = 0.10,
        note: str = "",
    ) -> str:
        """Record what a model expects, *before* the answer is known.

        ``basis`` names the model that produced the number and is the join key
        that makes a later disagreement traceable: when a measurement
        contradicts one prediction, every other prediction on the same basis
        becomes suspect. Spell it consistently.

        Refused if this subject/quantity has already been measured. A
        prediction written after the fact scores perfectly and teaches nothing.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.record_prediction(
                subject=subject,
                quantity=quantity,
                expected=expected,
                unit=unit,
                basis=basis,
                tolerance=tolerance,
                note=note,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def record_measurement(
        session_id: str,
        subject: str,
        quantity: str,
        value: float,
        unit: str,
        method: str = "bench_test",
        uncertainty: float = 0.0,
        content_sha256: str = "",
        source: str = "",
        note: str = "",
    ) -> str:
        """Record what actually happened, with the artifact behind it.

        ``method`` is ``bench_test``, ``instrumented_run``, ``inspection``,
        ``manufacturer_test_report`` or ``simulation``. The first four are
        physical and require ``content_sha256`` of the source record — a number
        with no artifact is a declaration, not a measurement. ``simulation``
        needs no hash and stays ``estimated`` however good it is.

        Returns the reconciled ledger, including which models the measurement
        has put in question.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.record_measurement(
                subject=subject,
                quantity=quantity,
                value=value,
                unit=unit,
                method=method,
                uncertainty=uncertainty,
                content_sha256=content_sha256,
                source=source,
                note=note,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def reconcile_predictions(session_id: str) -> str:
        """Score every prediction that has since been measured.

        Reports which held, which missed and in which direction (``optimistic``
        is dangerous, ``conservative`` merely wasteful), which models are in
        question, and the repeat spread per quantity.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.reconcile_predictions()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def ingest_telemetry(
        session_id: str,
        subject: str,
        quantity: str,
        samples: list[float],
        unit: str,
        content_sha256: str,
        source: str = "",
    ) -> str:
        """Fold a running machine's log into the ledger as repeats.

        Each sample is a replicate, so spread survives into the verdict instead
        of being averaged away. One reading is never evidence of repeatability.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.ingest_telemetry(
                subject=subject,
                quantity=quantity,
                samples=list(samples),
                unit=unit,
                content_sha256=content_sha256,
                source=source,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_maturity(session_id: str, stage: str = "concept") -> str:
        """Grade the design against one stage's evidence contract.

        ``concept`` accepts estimates. ``detailed`` wants published
        manufacturer figures for anything load-bearing. ``release`` wants a
        measurement with an artifact for the quantities that hurt when wrong.

        Passing a stage means the numbers are *backed*, not that the design is
        right.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_maturity(stage=stage)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def explain_value(session_id: str, subject: str, quantity: str) -> str:
        """Why is this number what it is?

        Traces a value back through the relations and inputs that produced it,
        to leaves that carry an evidence class. ``weakest_link`` names the
        poorest input — usually not the thing being complained about. A
        recorded measurement outranks the model and shows it underneath.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.explain_value(subject, quantity)

        return _guard_design(designs, session_id, _run)

    # -- knowledge and citations ---------------------------------------- #

    @server.tool(structured_output=False)
    def search_references(session_id: str, query: str, limit: int = 5) -> str:
        """Search the local corpus for a locator a citation can use.

        Covers Franklin's docs library and the standards it encodes (ISO 273,
        286, 281, 898-1, IPC-2221). It does **not** reach the licensed shelf —
        a query aimed at Roark or Shigley comes back with
        ``offline_references`` naming them rather than a near-miss from the
        local docs.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.search_references(query, limit=limit)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def cite_computation(
        session_id: str,
        subject: str,
        quantity: str,
        value: float,
        unit: str,
        reference_id: str,
        locator: str,
        assumptions: list[str],
        method: str = "computed",
        note: str = "",
    ) -> str:
        """Attach a reference and its assumptions to a computed value.

        ``assumptions`` is mandatory: every closed-form result carries
        conditions, and applying one outside them is the ordinary way a correct
        formula produces a wrong design.

        Licensed works are cited by locator only — their text is never stored.
        A cited value is ``declared`` evidence, never ``measured``.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.cite_computation(
                subject=subject,
                quantity=quantity,
                value=value,
                unit=unit,
                reference_id=reference_id,
                locator=locator,
                assumptions=list(assumptions),
                method=method,
                note=note,
            )

        return _guard_design(designs, session_id, _run)

    # -- manufacture, boards, dynamics ---------------------------------- #

    @server.tool(structured_output=False)
    def check_dfm(
        session_id: str,
        features: list[dict[str, Any]],
        process: str = "machining",
        subject: str = "",
    ) -> str:
        """Can this part be made by the process you intend?

        ``process`` is ``machining``, ``sheet_metal``, ``injection_moulding``
        or ``casting``. Features are *declared*, not inferred from solids:
        ``{"id", "kind", "depth_m", "width_m", "radius_m", "thickness_m",
        "adjacent_thickness_m", "distance_m", "draft_deg"}`` with ``kind`` one
        of pocket / bend / hole / wall / section_change / face.

        Catches the square internal corner no cutter can produce, the bend
        tighter than one thickness, the undrafted face that will not release.

        Pass ``subject`` (an instance id) to record the result against that
        part, so the ``dfm_closed`` fabrication gate can consult it.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_dfm(list(features), process=process, subject=subject)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_board(
        session_id: str,
        traces: list[dict[str, Any]],
        vias: list[dict[str, Any]] | None = None,
        mains: bool = False,
    ) -> str:
        """Screen board copper: IPC-2221 width, drop, spacing, vias.

        A trace is ``{"id", "current_a", "width_m", "length_m", "copper_oz",
        "layer", "working_voltage_v", "spacing_m"}``. Board voltage drop is in
        series with the harness drop ``check_electrical`` reports.

        Spacing uses IPC-2221 B1. ``mains=True`` swaps in IEC 60664-1 creepage,
        which is several times stricter — do not set it for a logic board.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_board(list(traces), list(vias or []), mains=mains)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_modes(
        session_id: str,
        nodes: list[dict[str, Any]],
        members: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        supports: list[dict[str, Any]],
        count: int = 6,
        excitations: dict[str, float] | None = None,
    ) -> str:
        """Natural frequencies of a frame, and any excitation sitting on one.

        Same inputs as ``solve_frame``. A frame whose first bending mode lands
        on a drive harmonic shakes itself apart while every static check reads
        fine, so name the frequencies the machine produces in ``excitations``.

        Undamped: this locates resonances, it does not predict amplitude.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_modes(
                nodes,
                members,
                sections,
                supports,
                count=count,
                excitations=dict(excitations or {}),
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_thermal_fits(session_id: str, temperature_c: float = 60.0) -> str:
        """Re-evaluate declared ISO 286 fits at operating temperature.

        A fit is toleranced at 20 C and a machine does not run at 20 C. A steel
        hole on an aluminium shaft loses its clearance as both warm; the same
        shaft in an aluminium hole gets looser. Free, steady-state expansion.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_thermal_fits(temperature_c=temperature_c)

        return _guard_design(designs, session_id, _run)

    # -- editing, lifecycle, supply -------------------------------------- #

    @server.tool(structured_output=False)
    def check_acoustics(
        session_id: str,
        rotor_speed_rpm: float,
        blade_count: int = 2,
        diameter_m: float = 0.0,
        thrust_n: float = 0.0,
        rotor_count: int = 4,
    ) -> str:
        """Blade-passage tones and estimated sound level for the rotors.

        The tone frequencies are exact — rotor speed times blade count, and its
        harmonics — and say what the airframe will be driven at as well as what
        a microphone hears. The level is an empirical estimate carrying several
        dB of scatter; a measurement supersedes it.

        Rotors add on power rather than pressure, so four are about 6 dB above
        one, not four times as loud.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_acoustics(
                rotor_speed_rpm=rotor_speed_rpm,
                blade_count=blade_count,
                diameter_m=diameter_m,
                thrust_n=thrust_n,
                rotor_count=rotor_count,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_damped_modes(
        session_id: str,
        frequencies_hz: list[float],
        structure: str = "printed_polymer",
        excitations: dict[str, float] | None = None,
    ) -> str:
        """How sharp each mode is, and how far excitations must stay from it.

        ``check_modes`` locates resonances; this says what happens at one. A
        loss factor gives each mode a quality factor and a required separation
        derived from the amplification curve, so a welded steel frame (Q~500)
        demands far more clearance than a printed one (Q~33).

        ``structure`` is one of welded_steel, bolted_steel, bolted_aluminium,
        cast_aluminium, carbon_laminate, printed_polymer, damped_assembly.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_damped_modes(
                list(frequencies_hz),
                structure=structure,
                excitations=dict(excitations or {}),
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_magnetometer_interference(
        session_id: str,
        conductor_current_a: float,
        distance_m: float,
        pair_separation_m: float = 0.010,
        heading_error_limit_deg: float = 2.0,
    ) -> str:
        """Will the compass read the current instead of north?

        The failure that actually grounds multirotors: a battery lead near the
        magnetometer produces a field comparable to the Earth's, the compass
        follows throttle, and the machine flies in circles.

        Modelled as a supply-and-return *pair*, not one wire — the return
        cancels most of the field, which is why real aircraft manage 150 mm
        rather than the metres a single conductor would demand. Tightening the
        pair buys more than moving it away, and both numbers come back.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.emc import magnetometer_interference

            return magnetometer_interference(
                conductor_current_a=conductor_current_a,
                distance_m=distance_m,
                pair_separation_m=pair_separation_m,
                heading_error_limit_deg=heading_error_limit_deg,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_emissions(
        session_id: str,
        subject: str,
        current_a: float,
        loop_area_m2: float,
        frequency_hz: float,
        limit: str = "cispr_class_a_3m",
    ) -> str:
        """Radiated emission from a switching current loop, against a limit.

        Loop *area* is the design variable: a supply and return 40 mm apart
        over 300 mm radiates a hundred times more than the same pair twisted.
        The reply includes the loop area that would just meet the limit, so a
        failure comes with its own instruction.

        Far-field small-loop relation only. Cable-borne common-mode current
        usually dominates in practice and needs a measurement.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.emc import loop_emission

            return loop_emission(
                subject=subject,
                current_a=current_a,
                loop_area_m2=loop_area_m2,
                frequency_hz=frequency_hz,
                limit=limit,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_contact_stress(
        session_id: str,
        subject: str,
        kind: str,
        load_n: float,
        radius_a_m: float,
        radius_b_m: float = 0.0,
        length_m: float = 0.0,
        material_a: str = "bearing_steel",
        material_b: str = "bearing_steel",
    ) -> str:
        """Hertzian contact patch and peak pressure.

        ``kind`` is sphere_flat, sphere_sphere or cylinder_flat; the last needs
        ``length_m``. Exact for elastic bodies, and what decides whether a ball
        brinells its race or a cam pits.

        Exceeding the allowable pressure means the elastic model no longer
        applies — not that the number is the answer.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.contact import hertz_contact

            return hertz_contact(
                subject=subject,
                kind=kind,
                load_n=load_n,  # type: ignore[arg-type]
                radius_a_m=radius_a_m,
                radius_b_m=radius_b_m,
                length_m=length_m,
                material_a=material_a,
                material_b=material_b,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_bolted_joint(
        session_id: str,
        subject: str,
        bolt_diameter_m: float,
        grip_length_m: float,
        preload_n: float,
        external_load_n: float,
    ) -> str:
        """Preloaded joint stiffness, and the load at which it stops being one.

        The most common non-linearity in any machine: stiff until the external
        load overcomes preload, then the members lift off and the bolt takes
        everything. Member stiffness comes from the Rötscher pressure cone —
        assuming rigid members is the intuitive error and it over-predicts bolt
        fatigue life badly.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.contact import bolted_joint

            return bolted_joint(
                subject=subject,
                bolt_diameter_m=bolt_diameter_m,
                grip_length_m=grip_length_m,
                preload_n=preload_n,
                external_load_n=external_load_n,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_aero_loads(
        session_id: str,
        body_frontal_m2: float,
        boom_diameter_m: float,
        boom_length_m: float,
        airspeed_m_s: float,
        weight_n: float,
        boom_count: int = 4,
        body_shape: str = "faired_body",
    ) -> str:
        """Drag build-up and the tilt needed to hold station in wind.

        **This is not CFD.** No flow is solved and nothing is meshed: it sums
        published drag coefficients times frontal areas, which is what
        preliminary design has used for eighty years and is good to perhaps
        twenty percent. Enough to size a motor and decide whether a machine
        works in the conditions; not enough to shape a fairing.

        The tilt angle is the number that decides usefulness — past about
        thirty degrees a multirotor spends most of its thrust sideways.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.aero_loads import (
                drag_build_up,
                multirotor_drag_components,
            )

            build = drag_build_up(
                multirotor_drag_components(
                    body_frontal_m2=body_frontal_m2,
                    boom_diameter_m=boom_diameter_m,
                    boom_length_m=boom_length_m,
                    boom_count=boom_count,
                    body_shape=body_shape,
                ),
                airspeed_m_s=airspeed_m_s,
            )
            payload = build.as_dict()
            payload["station_keeping_tilt_deg"] = build.tilt_for_station_keeping_deg(weight_n)
            return payload

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def derive_feature(
        session_id: str,
        part_id: str,
        builder: str,
        references: dict[str, dict[str, Any]],
        parameters: dict[str, float] | None = None,
        material: str = "6061-T6 aluminium",
    ) -> str:
        """Build a structural feature that follows the geometry it references.

        ``builder`` is ribbed_bracket, shelled_body, drafted_boss,
        lofted_transition or bearing_seat — the vocabulary a bracket needs and
        that plate/shell/spacer could not express.

        ``references`` maps a role to an associativity Reference. Roles differ
        per builder: ribbed_bracket and lofted_transition take ``from`` and
        ``to``; shelled_body takes ``envelope``; drafted_boss takes ``at``;
        bearing_seat takes ``shaft``. A missing role is refused by name.

        The derived direction is the point: move the joint and the ribs, the
        loft and the bore follow it.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.associativity import Reference, resolve
            from physical_agent.hardware.derived_features import (
                FeatureSpec,
                build_feature,
            )

            assembly = session.editor.assembly
            resolved = {
                role: resolve(assembly, Reference.model_validate(payload))
                for role, payload in references.items()
            }
            part = build_feature(
                FeatureSpec(
                    part_id=part_id,
                    builder=builder,  # type: ignore[arg-type]
                    parameters=dict(parameters or {}),
                    material=material,
                ),
                resolved,
            )
            session.editor.assembly.add(part_id, part)
            return {
                "ok": True,
                "part_id": part_id,
                "builder": builder,
                "solids": len(part.solids),
                "ports": [item.id for item in part.ports],
                "load_path": (part.parameters or {}).get("load_path"),
                "mass_kg": part.estimated_mass_kg(),
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_part_with_fixtures(
        session_id: str,
        instance_id: str,
        fixtures: list[dict[str, Any]],
        voxel_m: float = 0.004,
        safety_factor: float = 1.5,
    ) -> str:
        """Solve a part held the way it is really held.

        Each fixture is ``{"id", "kind", "port_ids", "force_n", "span_m"}`` with
        ``kind`` one of bolt_pattern, bearing_bore, clamp, face. A bolt
        restrains a washer-sized annulus rather than a whole face, and a
        bearing pushes on a contact arc rather than a plane — fixing an extreme
        face instead puts the stress peak in the wrong place.

        Refuses before solving when the part meshes as disconnected islands, or
        when a region catches too few nodes: both return an enormous
        displacement rather than an error, which looks like a result.

        Reports ``plausibility``. No contact, no preload, no fatigue — use
        check_bolted_joint alongside for what the preload would have changed.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fea_fixtures import (
                Fixture,
                solve_with_fixtures,
            )

            return solve_with_fixtures(
                session.editor.assembly,
                instance_id,
                [Fixture.model_validate(item) for item in fixtures],
                voxel_m=voxel_m,
                safety_factor=safety_factor,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def estimate_motor_thermal(
        session_id: str,
        part_number: str,
        torque_constant_nm_a: float = 0.0,
        resistance_ohm: float = 0.0,
    ) -> str:
        """Derive the thermal parameters a motor record does not publish.

        The thermal model needs four numbers no grounded record carries:
        two resistances and two capacities. This derives them from the mass and
        bounding box every record *does* publish — capacities from the material
        split, the outer path from surface area and natural convection, the slot
        path from a liner conduction assumption.

        Returned as ``estimated``, never higher. The slot resistance depends on
        how well the motor was potted and a dry-wound one is twice as bad, so a
        design that only passes on this number has not been shown to work. The
        reply includes the bench procedure that would replace it.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.grounded_catalogue import (
                load_grounded_components,
            )
            from physical_agent.hardware.thermal_estimation import (
                build_thermal_model,
                measurement_plan,
                thermal_model_from_record,
            )

            record = next(
                (
                    item
                    for item in load_grounded_components()
                    if str(item.get("part_number", "")).lower() == part_number.lower()
                ),
                None,
            )
            if record is None:
                return {
                    "ok": False,
                    "detail": f"no grounded record for {part_number!r}",
                }
            estimate = thermal_model_from_record(record)
            if estimate is None:
                return {
                    "ok": False,
                    "detail": (
                        f"{part_number} publishes neither a mass nor a bounding "
                        "box, so nothing can be derived without inventing a size"
                    ),
                }
            payload = {"ok": True, **estimate.as_dict()}
            payload["measurement_plan"] = measurement_plan(estimate)
            if torque_constant_nm_a > 0 and resistance_ohm > 0:
                model = build_thermal_model(
                    estimate,
                    torque_constant_nm_a=torque_constant_nm_a,
                    resistance_ohm=resistance_ohm,
                )
                payload["runnable_model"] = model.model_dump(mode="json")
                payload["steady_rise_at_50w_k"] = model.steady_state_rise_k(50.0)
            else:
                payload["still_needed"] = (
                    "torque_constant_nm_a and resistance_ohm come from the "
                    "datasheet; deriving them from geometry would be inventing "
                    "what the manufacturer already states"
                )
            return payload

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_thermal_field(
        session_id: str,
        instance_id: str,
        boundaries: list[dict[str, Any]],
        sources: list[dict[str, Any]] | None = None,
        voxel_m: float = 0.003,
        ambient_c: float = 20.0,
        steady: bool = True,
        duration_s: float = 0.0,
        steps: int = 40,
    ) -> str:
        """Solve the temperature field over a part, not a lumped node.

        A two-node model gives a duty cycle; this gives *where* it gets hot —
        which boss reaches 90 C, whether a bracket conducts enough to matter,
        whether a potted bay has any path out.

        Boundaries are boxes: ``{"id", "kind", "minimum_m", "maximum_m",
        "temperature_c", "film_w_m2k" or "film_name", "power_w"}`` with kind
        one of fixed_temperature, convection, heat_flux, insulated. Films:
        still_air, gentle_draught, fan_cooled, propeller_wash, liquid_cooled.

        ``steady=False`` steps to ``duration_s`` with backward Euler, which is
        unconditionally stable. Refuses a part with no fixed temperature and no
        convection: heat has no way out and no steady solution exists.

        Verified against a slab with a linear profile and a convective body.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fem_thermal import (
                ThermalBoundary,
                ThermalSource,
                solve_thermal,
            )

            part = session.editor.assembly.instance(instance_id).part
            result = solve_thermal(
                list(part.solids),
                part.material,
                voxel_m=voxel_m,
                boundaries=[ThermalBoundary.model_validate(i) for i in boundaries],
                sources=[ThermalSource.model_validate(i) for i in (sources or [])],
                ambient_c=ambient_c,
                steady=steady,
                duration_s=duration_s,
                steps=steps,
            )
            payload = result.as_dict()
            payload["instance_id"] = instance_id
            return payload

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_motor_magnetics(
        session_id: str,
        rotor_inner_m: float,
        magnet_thickness_m: float,
        air_gap_m: float,
        stator_tooth_depth_m: float,
        stack_length_m: float,
        pole_pairs: int = 7,
        slot_count: int = 12,
        magnet: str = "n42",
        current_a: float = 0.0,
        temperature_c: float = 20.0,
        radial_elements: int = 40,
    ) -> str:
        """Compute a motor's torque constant from its geometry.

        Every actuator decision in Franklin has rested on a Kt read off a
        datasheet, with no way to ask what happens if the magnet, the stack or
        the air gap changes. This solves the magnetostatic field the number
        comes from, with a real B-H curve rather than infinitely permeable
        iron — that assumption over-predicts torque by however much the machine
        is actually saturating.

        Returns air-gap flux, what fraction of the iron is saturating, torque
        by Maxwell stress, and Kt. Magnets: n52, n42, n35sh, ferrite_y30,
        smco_28; remanence falls with temperature, so ``temperature_c`` matters.

        Two-dimensional: no end effects, so a short stack is over-predicted.
        Warns when the air gap is thinner than one element, because then the
        gap field is averaged with the iron beside it.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fem_magnetics import solve_radial_machine

            return solve_radial_machine(
                rotor_inner_m=rotor_inner_m,
                magnet_thickness_m=magnet_thickness_m,
                air_gap_m=air_gap_m,
                stator_tooth_depth_m=stator_tooth_depth_m,
                stack_length_m=stack_length_m,
                pole_pairs=pole_pairs,
                slot_count=slot_count,
                magnet=magnet,
                current_a=current_a,
                temperature_c=temperature_c,
                radial_elements=radial_elements,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def couple_actuator_chain(
        session_id: str,
        rotor_inner_m: float,
        magnet_thickness_m: float,
        air_gap_m: float,
        stator_tooth_depth_m: float,
        stack_length_m: float,
        current_a: float,
        resistance_ohm: float,
        thermal_resistance_k_w: float,
        airspeed_m_s: float = 0.0,
        outer_diameter_m: float = 0.0,
        ambient_c: float = 25.0,
        pole_pairs: int = 7,
        slot_count: int = 12,
        magnet: str = "n42",
        maximum_winding_c: float = 155.0,
    ) -> str:
        """Run geometry through every solver to a winding temperature.

        The chain no single tool could walk: magnetics gives the field and the
        loss, the loss heats the winding, the hotter winding has more
        resistance and makes more loss, and the hotter magnet has less torque
        per amp. Solving any one stage alone gets the wrong answer — a single
        pass at the datasheet resistance under-predicts a hard-worked motor by
        tens of kelvin.

        With ``airspeed_m_s`` and ``outer_diameter_m`` the convection
        coefficient is derived from the flow instead of assumed.

        Reports the loop gain and the current at which it reaches one, which is
        the real thermal limit of the machine — above it no steady temperature
        exists at all and the answer is runaway, not a number.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.multiphysics import actuator_chain

            return actuator_chain(
                rotor_inner_m=rotor_inner_m,
                magnet_thickness_m=magnet_thickness_m,
                air_gap_m=air_gap_m,
                stator_tooth_depth_m=stator_tooth_depth_m,
                stack_length_m=stack_length_m,
                current_a=current_a,
                resistance_ohm=resistance_ohm,
                thermal_resistance_k_w=thermal_resistance_k_w,
                airspeed_m_s=airspeed_m_s,
                outer_diameter_m=outer_diameter_m,
                ambient_c=ambient_c,
                pole_pairs=pole_pairs,
                slot_count=slot_count,
                magnet=magnet,
                maximum_winding_c=maximum_winding_c,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def convection_from_airspeed(
        session_id: str,
        characteristic_m: float,
        velocity_m_s: float,
    ) -> str:
        """Derive the film coefficient a thermal solve needs from the airflow.

        ``solve_thermal_field`` takes ``film_w_m2k`` or a name from a list of
        five. Neither is a measurement; both are somebody's guess about how
        fast the air is moving. This computes it from the speed and the size,
        by the Hilpert cross-flow correlation, and says when the Reynolds
        number has left the range the correlation was fitted over.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.multiphysics import convection_from_flow

            return convection_from_flow(
                characteristic_m=characteristic_m, velocity_m_s=velocity_m_s
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_resonant_fatigue(
        session_id: str,
        mode_frequencies_hz: list[float],
        excitation_hz: float,
        nominal_stress_pa: float,
        ultimate_strength_pa: float,
        endurance_limit_pa: float,
        duration_s: float,
        structure: str = "printed_polymer",
    ) -> str:
        """Carry modal frequencies into the fatigue calculation.

        A resonance is a cycle counter, and checking fatigue at the static
        stress when the part sits a few percent from a mode understates the
        stress by the quality factor — a factor of thirty, not a margin. This
        takes the amplification at the excitation frequency from the damped
        modes and applies it before counting cycles.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.multiphysics import resonant_fatigue

            return resonant_fatigue(
                modes=list(mode_frequencies_hz),
                excitation_hz=excitation_hz,
                nominal_stress_pa=nominal_stress_pa,
                ultimate_strength_pa=ultimate_strength_pa,
                endurance_limit_pa=endurance_limit_pa,
                duration_s=duration_s,
                structure=structure,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_nonlinear_fea(
        session_id: str,
        part_id: str,
        material: str,
        voxel_m: float,
        fixed_minimum_m: list[float],
        fixed_maximum_m: list[float],
        load_minimum_m: list[float] | None = None,
        load_maximum_m: list[float] | None = None,
        load_n: list[float] | None = None,
        load_steps: int = 10,
    ) -> str:
        """Push a part past yield and find out what it does after.

        The linear solver reports a stress above yield and stops; real material
        redistributes. A notch reading 400 MPa in a 250 MPa steel is not a
        broken part, it is a small plastic zone, and sizing a bracket off the
        linear peak typically doubles its mass for nothing.

        J2 plasticity with isotropic hardening, radial return, Newton-Raphson
        over load steps with automatic step cutting. Materials:
        aluminium_6061_t6, aluminium_7075_t6, steel_1018, steel_4140,
        stainless_304, titanium_6al4v, pa12_sls, petg.

        Reports the plastic zone size, the equivalent plastic strain, and how
        far up the load it got — stopping short of the full load is collapse,
        which is an answer.

        Small strain: no buckling, no stress stiffening, and it warns when the
        deflection has left the range where that is honest.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fea_nonlinear import solve_part_nonlinear

            part = session.assembly.part(part_id)
            if part is None:
                raise ValueError(f"unknown part {part_id!r}")
            region = None
            if load_minimum_m is not None and load_maximum_m is not None:
                region = (tuple(load_minimum_m), tuple(load_maximum_m))
            return solve_part_nonlinear(
                list(part.solids or []),
                material,
                voxel_m=voxel_m,
                fixed_region=(tuple(fixed_minimum_m), tuple(fixed_maximum_m)),
                load_region=region,
                load_n=tuple(load_n or (0.0, 0.0, 0.0)),
                load_steps=load_steps,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def search_design_space(
        session_id: str,
        variables: list[dict[str, Any]],
        objectives: list[dict[str, Any]],
        evaluator: str,
        requirements: list[dict[str, Any]] | None = None,
        budget: int = 60,
        seed: int = 0,
    ) -> str:
        """Search for the best design that meets every requirement, not the first.

        Franklin could reject a candidate and say by how much; it could not
        propose one. That asymmetry has a specific cost — a designer stops at
        the first candidate that passes, and passing is not a ranking. A
        bracket that passes at 340 g says nothing about the 180 g bracket that
        also passes.

        Surrogate-assisted, because the evaluations are physics solves: a
        space-filling sample, an RBF fit, then infill points chosen on the
        surrogate and confirmed on the real model.

        Reports three things a bare optimiser does not. Which requirements
        actually shaped the design — one nothing ever violated is not
        protecting you, and one everything violated means the architecture is
        wrong and no tuning will help. Which variables matter, as elasticity:
        ten percent more of this moves that by so many percent. And what it
        did not search, including whether the answer is sitting on the edge of
        the box you gave it.

        ``evaluator`` names a built-in evaluation; use ``actuator`` for the
        magnetics-to-thermal chain.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware import optimise as op
            from physical_agent.hardware.evaluators import evaluator_named

            return op.search(
                evaluator_named(evaluator, session),
                [op.Variable(**item) for item in variables],
                objectives=[op.Objective(**item) for item in objectives],
                requirements=[op.Requirement(**item) for item in (requirements or [])],
                budget=budget,
                seed=seed,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def propagate_variation(
        session_id: str,
        inputs: list[dict[str, Any]],
        limits: list[dict[str, Any]],
        evaluator: str,
        samples: int = 512,
        seed: int = 0,
    ) -> str:
        """Build the design a thousand times on paper and count how many work.

        Every number in a Franklin design is a nominal, and no factory makes
        nominals. A design verified at nominal is verified for a build that
        will never exist, which is the specific way careful engineering still
        ships failures: every check passes, and then eight percent of units
        are out of specification because three tolerances stacked at once.

        Each input gets a distribution — from a declared tolerance, from ISO
        limits, or from its evidence grade when nobody has declared one. That
        last is what finally gives the evidence ladder teeth: an ``estimated``
        value carries a band wide enough to be embarrassing, which is the
        correct representation of a guess.

        Returns predicted yield, the process capability of each limit, and
        what each input costs — measured by pinning it at nominal and rerunning,
        so the answer is "controlling this would take yield from 71% to 96%",
        which is an argument for going to the bench rather than a correlation
        coefficient.

        Inputs sharing a ``group`` are perfectly correlated, for two bores in
        one setup. Treating those as independent always makes a stack look
        tighter than it is.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware import variation as var
            from physical_agent.hardware.evaluators import evaluator_named

            return var.propagate(
                evaluator_named(evaluator, session),
                [var.Varying(**item) for item in inputs],
                [var.Limit(**item) for item in limits],
                samples=samples,
                seed=seed,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def solve_assembly_modes(
        session_id: str,
        part_ids: list[str],
        voxel_m: float,
        joints: list[dict[str, Any]],
        grounded: list[list[str]] | None = None,
        modes: int = 8,
        kept_modes: int = 12,
    ) -> str:
        """Modes and load paths of the assembled machine, not of one part.

        Every structural solver here answers about one part. A machine is not
        a part: bolt a bracket to a plate to a frame and the first mode moves,
        usually a long way down, and usually into a joint rocking rather than
        anything bending. A part solved with a fixed face has assumed the
        thing it bolts to is rigid, and it is not.

        Craig-Bampton component mode synthesis: each part is reduced to its
        interface degrees of freedom plus a few fixed-interface modes, then the
        parts are assembled through joints that have real stiffness. A part
        with forty thousand degrees of freedom reduces to about fifty and can
        then be assembled into anything without being solved again.

        Reports, per mode, how much strain energy sits in the joints. Above
        about a third it is a joint mode: stiffening the parts will not move
        it, and the joint stiffness it depends on is the least trustworthy
        number in the model. Also reports the frequency ceiling above which the
        reduction stops being valid — modes above it are wrong, not absent.

        Joints take ``bolt_diameter_m`` and ``bolt_count`` to derive their
        stiffness, or ``stiffness_n_m`` to declare it.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware import fea_assembly as fa
            from physical_agent.hardware.fea_solid import voxel_mesh

            reduced = []
            for part_id in part_ids:
                part = session.assembly.part(part_id)
                if part is None:
                    raise ValueError(f"unknown part {part_id!r}")
                nodes, elements, _ = voxel_mesh(list(part.solids or []), voxel_m=voxel_m)
                nodes = np.asarray(nodes, dtype=float)
                # Interfaces are the extreme faces along each axis, named so a
                # joint can refer to them without the caller listing nodes.
                interfaces = []
                for axis, name in enumerate(("x", "y", "z")):
                    ends = (
                        (nodes[:, axis].min(), "min"),
                        (nodes[:, axis].max(), "max"),
                    )
                    for end, label in ends:
                        picked = np.flatnonzero(np.isclose(nodes[:, axis], end))
                        if len(picked) >= 3:
                            interfaces.append(
                                fa.Interface(
                                    name=f"{name}_{label}",
                                    nodes=[int(item) for item in picked],
                                )
                            )
                reduced.append(
                    fa.reduce_substructure(
                        part_id,
                        nodes,
                        np.asarray(elements, dtype=int),
                        interfaces,
                        modulus_pa=68.9e9,
                        poisson=0.33,
                        density_kg_m3=2700.0,
                        kept_modes=kept_modes,
                    )
                )
            return fa.solve_assembly(
                reduced,
                [fa.Joint(**item) for item in joints],
                grounded=[tuple(item) for item in (grounded or [])],
                modes=modes,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def propose_body_plan(
        session_id: str,
        height_m: float = 1.60,
        plan: str = "humanoid",
        payload_kg: float = 0.0,
        total_mass_kg: float | None = None,
        dynamic_factor: float = 2.5,
        emit_spec: bool = True,
    ) -> str:
        """Propose limb proportions, masses and joint torques for a legged body.

        Franklin's two morphology modules both decline to hold a body table,
        correctly — it is why one compiler serves a humanoid and a gantry. But
        that left every length, mass and joint of a humanoid to be typed by
        hand, so the tool's contribution began only after every decision that
        determines whether the machine works had already been made.

        This proposes them. Segment lengths and masses come from the standard
        anthropometric fractions, then are corrected by named adjustments with
        their reasons — a robot keeps its batteries in the torso, puts actuator
        mass at the joints rather than along the limb, and needs a bigger foot
        than a person because it has no ankle reflexes.

        Returns the static joint torques the body implies at single support,
        which is the number that picks an actuator, plus the pendulum time
        constant and how much lean the ankle alone can recover. With
        ``emit_spec`` it also returns a functional morphology graph the
        existing synthesizer compiles without modification.

        Mass goes as height cubed and torque as height to the fourth, so a
        machine twice as tall is sixteen times the actuator problem.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware import body_plan as bp

            proposal = bp.propose(
                height_m=height_m,
                total_mass_kg=total_mass_kg,
                plan=plan,
                payload_kg=payload_kg,
                dynamic_factor=dynamic_factor,
            )
            payload = proposal.as_dict()
            if emit_spec:
                payload["functional_morphology_spec"] = bp.to_functional_spec(proposal)
            return payload

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def plan_footsteps_on_terrain(
        session_id: str,
        world_kind: str = "stairs",
        seed: int = 0,
        start_m: list[float] | None = None,
        goal_m: list[float] | None = None,
        max_step_length_m: float = 0.35,
        max_step_rise_m: float = 0.18,
        foot_length_m: float = 0.20,
        stance_width_m: float = 0.18,
        max_steps: int = 24,
    ) -> str:
        """Choose where to put the feet, given the ground.

        Franklin generates stairs, rubble, grades and gaps, and nothing could
        plan onto any of it. The centroidal MPC solves for the centre of mass
        *given* the footholds and took them as an input nobody supplied — so a
        CoM plan on unknown footholds was a plan on flat ground with extra
        steps, when choosing where to put the feet is the entire reason a
        machine has legs.

        Two stages kept apart because they fail differently. Foothold scoring
        reads the heightfield under a foot-sized window: flat enough, level
        enough, enough of it. Sequencing then asks what this particular leg can
        reach and clear. So a foothold rejected for being a stair riser reads
        differently from one rejected for being 400 mm away, and a refusal
        names the limit that bound rather than saying "no path".

        Returns the footholds, the height climbed, and a ZMP reference the gait
        MPC consumes directly.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.footstep import LegGeometry, plan_footsteps
            from physical_agent.hardware.world import generate_world

            world = generate_world(world_kind, seed=seed)
            leg = LegGeometry(
                foot_length_m=foot_length_m,
                foot_width_m=foot_length_m * 0.45,
                stance_width_m=stance_width_m,
                max_step_length_m=max_step_length_m,
                max_step_rise_m=max_step_rise_m,
            )
            return plan_footsteps(
                world,
                leg=leg,
                start_m=tuple(start_m or (0.0, 0.0)),
                goal_m=tuple(goal_m or (2.0, 0.0)),
                max_steps=max_steps,
            ).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_legged_actuator_duty(
        session_id: str,
        design: str,
        gear_ratio: float,
        torque_constant_nm_a: float,
        resistance_ohm: float,
        thermal_resistance_k_w: float,
        duration_s: float = 2.0,
        insulation: str = "F",
        stall_torque_nm: float = 0.0,
        push_n: list[float] | None = None,
    ) -> str:
        """Will these motors survive walking? Run the controller and find out.

        The chain this completes: balance controller -> joint torque trace ->
        RMS per joint -> motor current -> copper loss -> the electrothermal
        loop -> winding temperature against the insulation class. Every stage
        already existed; nothing ran them in order, so the question was a
        judgement call every time it was asked.

        RMS, not peak and not mean. Copper loss goes as current squared and so
        as torque squared, and a motor's thermal time constant is far longer
        than a step, so the motor never feels the peak. Sizing on the mean
        under-predicts the heating of a 50% duty by exactly a factor of two.

        Reports the worst joint, its winding temperature, and — when the
        gearing is wrong — the current at which the thermal loop runs away,
        rather than a temperature that does not exist.
        """

        def _run(session: Any) -> dict[str, Any]:
            import json as _json
            from pathlib import Path

            from physical_agent.hardware import legged_duty as ld
            from physical_agent.hardware.assembly import Assembly
            from physical_agent.hardware.wbc import run_balance_controller

            path = Path("designs") / f"{design}.json"
            if path.exists():
                raw = _json.loads(path.read_text())
                assembly = Assembly.model_validate(raw.get("assembly", raw))
            else:
                assembly = session.assembly

            result = run_balance_controller(
                assembly,
                duration_s=duration_s,
                push_n=tuple(push_n or (0.0, 0.0, 0.0)),
                push_at_s=duration_s * 0.4 if push_n else 0.0,
                push_duration_s=0.12 if push_n else 0.0,
            )
            payload = result if isinstance(result, dict) else result.as_dict()
            duties, measured, samples = ld.duty_from_balance_run(
                payload, control_rate_hz=payload.get("control_rate_hz", 500.0)
            )
            report = ld.survives_walking(
                duties,
                gear_ratio=gear_ratio,
                torque_constant_nm_a=torque_constant_nm_a,
                resistance_ohm=resistance_ohm,
                thermal_resistance_k_w=thermal_resistance_k_w,
                duration_s=measured,
                sample_count=samples,
                insulation=insulation,
                stall_torque_nm=stall_torque_nm,
            ).as_dict()
            report["balance"] = {
                "fell_over": payload.get("fell_over"),
                "maximum_tilt_deg": payload.get("maximum_tilt_deg"),
                "peak_commanded_torque_nm": payload.get("peak_commanded_torque_nm"),
                "saturated_tick_count": payload.get("saturated_tick_count"),
                "posture_gains_derived": payload.get("posture_gains_derived"),
            }
            return report

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def verify_solvers(session_id: str) -> str:
        """Check the physics solvers against answers that do not come from them.

        Thermal against a slab with a linear profile and a convective body;
        magnetics against a magnetic circuit whose gap flux is a two-line hand
        calculation. A solver whose accuracy nobody has measured is a number
        generator, so this is the first thing to run before trusting either.
        """

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware import (
                fea_nonlinear,
                fem_magnetics,
                fem_thermal,
            )

            thermal = fem_thermal.verify()
            magnetics = fem_magnetics.verify()
            nonlinear = fea_nonlinear.verify()
            return {
                "ok": bool(thermal["passed"] and magnetics["passed"]),
                "thermal": thermal,
                "magnetics": magnetics,
                "nonlinear": nonlinear,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def describe_scene(session_id: str, relate_to: str = "") -> str:
        """See the design. What the 3D scene actually looks like.

        You cannot look at the viewport; this is how you find out what is
        there. Reports the machine's size and proportions, every instance's
        position as a radius and bearing, the radial arrays and stacks it is
        built from, and what each part is *rendered* as — real CAD, a
        constructive body with its cuts, or a plain box.

        The anomalies are the point. It flags a part floating unmated, a part
        buried inside another and therefore invisible, two parts at the same
        point, a part far outside the design, and a part declaring a display
        status it cannot honour. These are the mistakes that pass every
        geometric check and are obvious the moment somebody looks: a landing
        foot mated inside a motor is a valid assembly and a wrong machine.

        ``relate_to`` names an instance to describe everything else against —
        above, below, inside, outboard — when you want to check one placement
        rather than survey the whole design.

        Read ``narrative`` first; it is the scene in prose.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.describe_scene(relate_to=relate_to)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def refactor_impact(session_id: str, instance_id: str) -> str:
        """What refers to an instance, without changing anything.

        Run before a rename. The useful number is not how many references will
        be rewritten but how many are ``unclassified`` — sitting at keys the
        refactorer does not understand, which is what makes a rename unsafe.
        ``reverify`` names what the edit would oblige you to check again.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.refactor_impact(instance_id)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def rename_instance(
        session_id: str, old: str, new: str, allow_unclassified: bool = False
    ) -> str:
        """Rename an instance and everything that refers to it.

        Updates mates, drives, requirements and bindings together. Refuses when
        unclassified references exist — updating some and not others leaves a
        design that looks edited and is broken silently. Read them in ``sites``
        first, then set ``allow_unclassified`` if they are prose.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.rename_instance(old, new, allow_unclassified=allow_unclassified)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_supply(session_id: str) -> str:
        """Which parts are a procurement risk, and which nobody has checked.

        ``obsolete`` or ``last_time_buy`` with no second source blocks.
        Franklin does not query distributors; this holds what somebody found
        out. A part nobody checked is reported as unchecked, not as available.
        """

        def _run(session: Any) -> dict[str, Any]:
            return session.check_supply()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_service_access(
        session_id: str,
        instance_id: str,
        direction: list[float] | None = None,
    ) -> str:
        """Can this component be withdrawn without fouling its neighbours?

        Sweeps the part's collision box along ``direction`` (default +Z)
        against every other instance. Conservative: it may report a blockage a
        real part could be wiggled past, and it will not miss one. Answers the
        insertion question too — the same sweep, run inward.
        """

        def _run(session: Any) -> dict[str, Any]:
            vector = tuple(direction or (0.0, 0.0, 1.0))
            return session.check_service_access(instance_id, direction=vector)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def design_aerial_vehicle(
        payload_kg: float = 0.5,
        endurance_min: float = 10.0,
        wind_m_s: float = 8.0,
        rotor_count: int = 4,
        minimum_thrust_to_weight: float = 2.0,
        target_altitude_m: float = 2.0,
        seed: int = 42,
        flight_duration_s: float = 12.0,
        gust_m_s: float = 0.8,
        battery_part_number: str | None = None,
        motor_part_number: str | None = None,
        esc_part_number: str | None = None,
        propeller_part_number: str | None = None,
        include_trace: bool = False,
    ) -> str:
        """Grounded multirotor sizing → wind sweep → seeded 6-DoF test.

        The tool returns deterministic verifier results and evidence gaps. It
        makes no purchasing, fabrication, flight-worthiness, or deployment
        claim and writes no files.
        """

        try:
            from physical_agent.hardware.aerial import (
                AerialRequirement,
                build_aerial_assembly,
            )
            from physical_agent.hardware.aerial import (
                design_multirotor as _design_multirotor,
            )
            from physical_agent.hardware.analysis import check_interference
            from physical_agent.sim.aerial import (
                FlightScenario,
                analytical_wind_tunnel,
                simulate_multirotor_6dof,
            )

            requirement = AerialRequirement(
                payload_kg=payload_kg,
                endurance_s=endurance_min * 60.0,
                max_wind_speed_m_s=wind_m_s,
                rotor_count=rotor_count,
                minimum_thrust_to_weight=minimum_thrust_to_weight,
                target_altitude_m=target_altitude_m,
                battery_part_number=battery_part_number,
                motor_part_number=motor_part_number,
                esc_part_number=esc_part_number,
                propeller_part_number=propeller_part_number,
            )
            design = _design_multirotor(requirement, workspace=workspace)
            sizing = design.report
            assembly = build_aerial_assembly(sizing)
            assembly_manifest = assembly.manifest()
            interference = check_interference(assembly)
            tunnel = analytical_wind_tunnel(sizing)
            flight = simulate_multirotor_6dof(
                sizing,
                scenario=FlightScenario(
                    duration_s=flight_duration_s,
                    target_altitude_m=target_altitude_m,
                    mean_wind_m_s=(wind_m_s, 0.0, 0.0),
                    gust_standard_deviation_m_s=gust_m_s,
                    seed=seed,
                ),
            )
            flight_payload = flight.as_dict()
            if not include_trace:
                flight_payload.pop("trace", None)
                flight_payload["trace_frame_count"] = len(flight.trace)
            passed = bool(
                design.status == "pass"
                and tunnel.passed
                and flight.passed
                and assembly_manifest["interface_checks"]["passed"]
                and interference.passed
            )
            return json.dumps(
                {
                    "ok": passed,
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
                        "interference": interference.as_dict(),
                        "content_sha256": assembly_manifest["content_sha256"],
                    },
                    "missing_evidence": [
                        item.code for item in sizing.findings if item.status == "missing"
                    ],
                    "airworthiness_status": "not_assessed",
                },
                indent=2,
                default=str,
            )
        except (TypeError, ValueError, KeyError) as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
            )

    @server.tool(structured_output=False)
    def check_fits(session_id: str) -> str:
        """ISO 286 fits on every bore/shaft mate, with clearance ranges."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.fits import analyse_fits

            return analyse_fits(session.editor.assembly).as_dict()

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def set_design_parameter(session_id: str, name: str, value: float) -> str:
        """Change a named parameter and rebuild everything bound to it."""

        def _run(session: Any) -> dict[str, Any]:
            from physical_agent.hardware.parameters import rebuild

            before = session.scene_sha256()
            report = rebuild(session.editor.assembly, {name: float(value)})
            if report.errors:
                return {"ok": False, "error": "; ".join(report.errors)}
            session.editor.revision += 1
            after = session.scene_sha256()
            return {
                "ok": True,
                **report.as_dict(),
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def check_design_collisions(session_id: str) -> str:
        """Compute collision state with MuJoCo contact detection."""

        return _guard_design(designs, session_id, lambda s: s.check_collisions())

    @server.tool(structured_output=False)
    def export_design_step(session_id: str, path: str | None = None) -> str:
        """Export the live design as a compound STEP file for CAD handoff."""

        return _guard_design(designs, session_id, lambda s: s.export_step(path=path))

    @server.tool(structured_output=False)
    def export_design_stl(
        session_id: str,
        path: str | None = None,
        output_path: str | None = None,
        mode: str = "assembly",
        linear_deflection: float = 0.1,
        angular_deflection: float = 0.5,
        binary: bool = True,
    ) -> str:
        """Compile the live design to STL (millimetres).

        STEP/JSON remain the engineering source. STL is triangulated output.

        Modes:
        - ``assembly``: one combined mesh (default path ``*.stl``).
        - ``parts``: one STL per instance plus ``manifest.json`` (directory).

        ``linear_deflection`` is mm; ``angular_deflection`` is radians (OCCT).
        Export validates nonempty/watertight/volume/normals/bounds before
        reporting success, then round-trips the written file(s).
        """

        target = output_path if output_path is not None else path

        def _run(session: Any) -> dict[str, Any]:
            return session.export_stl(
                path=target,
                mode=mode,
                linear_deflection=linear_deflection,
                angular_deflection=angular_deflection,
                binary=binary,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def export_design_dxf(
        session_id: str,
        path: str | None = None,
        include_all: bool = False,
        kerf_m: float = 0.0,
    ) -> str:
        """Export millimetre XY DXF profiles for flat parts (laser/router).

        Pure-Python DXF R12 subset: authored box/tube/cylinder footprints plus
        hole-port circles. Optional kerf_m insets by kerf/2 (estimated, not CAM).
        Not freeform B-rep sectioning, and not physical validation
        (``fidelity=estimated``). STEP/JSON remain the engineering source.
        DXF import pads a planar profile into a thin custom part via
        ``import_geometry``.
        """

        return _guard_design(
            designs,
            session_id,
            lambda s: s.export_dxf(path=path, include_all=include_all, kerf_m=kerf_m),
        )

    @server.tool(structured_output=False)
    def export_design_urdf(
        session_id: str, path: str | None = None, xacro: bool = False
    ) -> str:
        """Export the live Studio assembly as URDF.

        Collision/visual are instance AABBs; inertia is a brick estimate.
        Optional xacro is a property wrapper around the same URDF, not a ROS
        runtime or MoveIt package.
        """

        return _guard_design(
            designs, session_id, lambda s: s.export_urdf(path=path, xacro=xacro)
        )

    @server.tool(structured_output=False)
    def assembly_product_tree(session_id: str) -> str:
        """Nested product tree of the live assembly (including nested_assembly)."""

        return _guard_design(designs, session_id, lambda s: s.assembly_product_tree())

    @server.tool(structured_output=False)
    def exploded_view(session_id: str, factor: float = 1.5) -> str:
        """Exploded placement preview. Does not mutate the assembly. Not balloons."""

        return _guard_design(designs, session_id, lambda s: s.exploded_view(factor=factor))

    @server.tool(structured_output=False)
    def reorder_custom_features(
        session_id: str, part_id: str, ordered_ids: list[str]
    ) -> str:
        """Rewrite a custom part's feature order and rebuild."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.reorder_custom_features(part_id, ordered_ids),
        )

    @server.tool(structured_output=False)
    def suppress_custom_feature(
        session_id: str,
        part_id: str,
        feature_id: str,
        suppressed: bool = True,
    ) -> str:
        """Suppress or restore a custom-part feature and rebuild."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.suppress_custom_feature(part_id, feature_id, suppressed),
        )

    @server.tool(structured_output=False)
    def set_conops(session_id: str, conops: dict[str, Any]) -> str:
        """Author a CONOPS / operational-environment record. Declared, not certified."""

        return _guard_design(designs, session_id, lambda s: s.set_conops(conops))

    @server.tool(structured_output=False)
    def set_vv_plan(session_id: str, plan: dict[str, Any]) -> str:
        """Author a V&V plan. Passed/failed rows require evidence_sha256."""

        return _guard_design(designs, session_id, lambda s: s.set_vv_plan(plan))

    @server.tool(structured_output=False)
    def record_eco(session_id: str, eco: dict[str, Any]) -> str:
        """Record an ECO/ECN. Hashed affected items; not a vault workflow."""

        return _guard_design(designs, session_id, lambda s: s.record_eco(eco))

    @server.tool(structured_output=False)
    def set_iso12100_register(session_id: str, register: dict[str, Any]) -> str:
        """Living ISO 12100 hazard register. Rows cannot be marked certified."""

        return _guard_design(
            designs, session_id, lambda s: s.set_iso12100_register(register)
        )

    @server.tool(structured_output=False)
    def bind_firmware(session_id: str, artifact: dict[str, Any]) -> str:
        """Bind a firmware image sha256 to the electronics package. Does not flash."""

        return _guard_design(designs, session_id, lambda s: s.bind_firmware(artifact))

    @server.tool(structured_output=False)
    def set_plant_identification(session_id: str, record: dict[str, Any]) -> str:
        """Store identified plant parameters. measured requires measurement_sha256."""

        return _guard_design(
            designs, session_id, lambda s: s.set_plant_identification(record)
        )

    @server.tool(structured_output=False)
    def save_cad_configuration(session_id: str, config: dict[str, Any]) -> str:
        """Save a named CAD configuration (feature suppress + joint poses)."""

        return _guard_design(
            designs, session_id, lambda s: s.save_cad_configuration(config)
        )

    @server.tool(structured_output=False)
    def apply_cad_configuration(session_id: str, config_id: str) -> str:
        """Apply a saved CAD configuration and rebuild custom parts."""

        return _guard_design(
            designs, session_id, lambda s: s.apply_cad_configuration(config_id)
        )

    @server.tool(structured_output=False)
    def screen_harness_bends(
        session_id: str,
        min_radius_m: float,
        waypoints_m: list[list[float]] | None = None,
        harness_id: str = "",
    ) -> str:
        """Screen a 3D polyline against a minimum bend radius. Flex life stays missing."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.screen_harness_bends(
                waypoints_m, min_radius_m=min_radius_m, harness_id=harness_id
            ),
        )

    @server.tool(structured_output=False)
    def pattern_instances(
        session_id: str,
        source_id: str,
        kind: str = "linear",
        count: int = 2,
        offset_m: list[float] | None = None,
        angle_deg: float | None = None,
        id_prefix: str = "",
    ) -> str:
        """World-place copies of an instance. Not a feature pattern or skeleton."""

        def _run(session: Any) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"kind": kind, "count": count}
            if offset_m is not None:
                kwargs["offset_m"] = tuple(offset_m)
            if angle_deg is not None:
                kwargs["angle_deg"] = angle_deg
            if id_prefix:
                kwargs["id_prefix"] = id_prefix
            return session.pattern_instances(source_id, **kwargs)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def unfold_sheet_metal(
        session_id: str,
        kind: str = "brake_bend",
        thickness_m: float = 0.002,
        k_factor: float = 0.44,
        inner_radius_m: float = 0.002,
        leg_a_inside_m: float = 0.04,
        leg_b_inside_m: float = 0.02,
        inner_length_m: float = 0.08,
        inner_width_m: float = 0.05,
        inner_height_m: float = 0.03,
        angle_deg: float = 90.0,
    ) -> str:
        """Brake-formed unfold. K-factor is required; not a CAD sheet-metal tree."""

        def _run(session: Any) -> dict[str, Any]:
            if kind == "open_box":
                return session.unfold_sheet_metal(
                    kind,
                    inner_length_m=inner_length_m,
                    inner_width_m=inner_width_m,
                    inner_height_m=inner_height_m,
                    thickness_m=thickness_m,
                    k_factor=k_factor,
                    inner_radius_m=inner_radius_m,
                )
            return session.unfold_sheet_metal(
                kind,
                leg_a_inside_m=leg_a_inside_m,
                leg_b_inside_m=leg_b_inside_m,
                thickness_m=thickness_m,
                k_factor=k_factor,
                inner_radius_m=inner_radius_m,
                angle_deg=angle_deg,
            )

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def mesh_independence_study(
        session_id: str,
        size_m: list[float],
        youngs_modulus_pa: float,
        poisson_ratio: float,
        tip_load_n: list[float] | None = None,
    ) -> str:
        """Two Hex2 solves on a rectangular member. Not certified FEA."""

        def _run(session: Any) -> dict[str, Any]:
            kwargs: dict[str, Any] = {
                "size_m": tuple(size_m),
                "youngs_modulus_pa": youngs_modulus_pa,
                "poisson_ratio": poisson_ratio,
            }
            if tip_load_n is not None:
                kwargs["tip_load_n"] = tuple(tip_load_n)
            return session.mesh_independence_study(**kwargs)

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def set_joining_spec(session_id: str, spec: dict[str, Any]) -> str:
        """Declare a joining process spec. Passed requires evidence_sha256."""

        return _guard_design(designs, session_id, lambda s: s.set_joining_spec(spec))

    @server.tool(structured_output=False)
    def set_product_cm(session_id: str, record: dict[str, Any]) -> str:
        """As-designed/as-built/effectivity record. As-built needs evidence hash."""

        return _guard_design(designs, session_id, lambda s: s.set_product_cm(record))

    @server.tool(structured_output=False)
    def set_regulatory_dossier(session_id: str, dossier: dict[str, Any]) -> str:
        """Regulatory checklist. Cannot be marked certified."""

        return _guard_design(
            designs, session_id, lambda s: s.set_regulatory_dossier(dossier)
        )

    @server.tool(structured_output=False)
    def declare_pinhole_optics(session_id: str, floor: dict[str, Any]) -> str:
        """Pinhole FOV from declared sensor and focal length. MTF stays missing."""

        return _guard_design(
            designs, session_id, lambda s: s.declare_pinhole_optics(floor)
        )

    @server.tool(structured_output=False)
    def set_sto_proof_test(session_id: str, record: dict[str, Any]) -> str:
        """STO proof-test procedure. Does not edit e-stop code paths."""

        return _guard_design(designs, session_id, lambda s: s.set_sto_proof_test(record))

    @server.tool(structured_output=False)
    def set_safety_workflow(session_id: str, record: dict[str, Any]) -> str:
        """Hash locked safety sources into a workflow record. Does not edit them."""

        return _guard_design(
            designs, session_id, lambda s: s.set_safety_workflow(record)
        )

    @server.tool(structured_output=False)
    def set_board_stackup(session_id: str, stackup: dict[str, Any]) -> str:
        """Declared PCB stackup. Not Gerber or KiCad."""

        return _guard_design(designs, session_id, lambda s: s.set_board_stackup(stackup))

    @server.tool(structured_output=False)
    def measure_geometry(
        session_id: str, instance_id: str, other_id: str | None = None
    ) -> str:
        """AABB faces/edges/vertices, or pair clearance. Not B-rep measure."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.measure_geometry(instance_id, other_id=other_id),
        )

    @server.tool(structured_output=False)
    def ballooned_explode(session_id: str, factor: float = 1.5) -> str:
        """Numbered explode SVG. Not a released ballooned drawing."""

        return _guard_design(
            designs, session_id, lambda s: s.ballooned_explode(factor=factor)
        )

    @server.tool(structured_output=False)
    def monte_carlo_tool_pose(
        session_id: str,
        instance_id: str,
        samples: int = 200,
        seed: int = 20260820,
    ) -> str:
        """FK scatter from joint samples. Friction and payload stay missing."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.monte_carlo_tool_pose(
                instance_id, samples=samples, seed=seed
            ),
        )

    @server.tool(structured_output=False)
    def set_harness_route(session_id: str, route: dict[str, Any]) -> str:
        """Store a 3D harness polyline and screen bends. Flex life stays missing."""

        return _guard_design(designs, session_id, lambda s: s.set_harness_route(route))

    @server.tool(structured_output=False)
    def plate_buckling(
        session_id: str,
        youngs_modulus_pa: float,
        poisson_ratio: float,
        thickness_m: float,
        width_m: float,
        k_factor: float = 4.0,
        applied_stress_pa: float | None = None,
    ) -> str:
        """Simply-supported plate buckling screen. Not shell FEA."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.plate_buckling(
                youngs_modulus_pa=youngs_modulus_pa,
                poisson_ratio=poisson_ratio,
                thickness_m=thickness_m,
                width_m=width_m,
                k_factor=k_factor,
                applied_stress_pa=applied_stress_pa,
            ),
        )

    @server.tool(structured_output=False)
    def compare_trade(session_id: str, challenger_sample: str) -> str:
        """Mass/envelope/requirement compare. Cost and schedule stay refused."""

        return _guard_design(
            designs, session_id, lambda s: s.compare_trade(challenger_sample)
        )

    @server.tool(structured_output=False)
    def set_iec62443(session_id: str, record: dict[str, Any]) -> str:
        """IEC 62443 checklist. certified is locked false."""

        return _guard_design(designs, session_id, lambda s: s.set_iec62443(record))

    @server.tool(structured_output=False)
    def set_env_hazards(session_id: str, record: dict[str, Any]) -> str:
        """Noise/laser/battery-shipping checklist. Rows default missing."""

        return _guard_design(designs, session_id, lambda s: s.set_env_hazards(record))

    @server.tool(structured_output=False)
    def set_pin_mux(session_id: str, table: dict[str, Any]) -> str:
        """Declared MCU pin mux. Clocks/boot/JTAG stay missing unless filled."""

        return _guard_design(designs, session_id, lambda s: s.set_pin_mux(table))

    @server.tool(structured_output=False)
    def set_emc_plan(session_id: str, plan: dict[str, Any]) -> str:
        """Authored EMC plan. Passed requires evidence hash. Not an EMC lab."""

        return _guard_design(designs, session_id, lambda s: s.set_emc_plan(plan))

    @server.tool(structured_output=False)
    def set_highspeed(session_id: str, register: dict[str, Any]) -> str:
        """Named high-speed links. BER/impedance stay missing until declared."""

        return _guard_design(designs, session_id, lambda s: s.set_highspeed(register))

    @server.tool(structured_output=False)
    def screen_pinout_completeness(session_id: str) -> str:
        """Screen declared balls against missing clocks/boot/JTAG fields."""

        return _guard_design(
            designs, session_id, lambda s: s.screen_pinout_completeness()
        )

    @server.tool(structured_output=False)
    def set_print_anisotropy(session_id: str, record: dict[str, Any]) -> str:
        """Declared E_x/E_y/E_z for a printed part. Measured needs a hash."""

        return _guard_design(
            designs, session_id, lambda s: s.set_print_anisotropy(record)
        )

    @server.tool(structured_output=False)
    def set_thermal_path(session_id: str, record: dict[str, Any]) -> str:
        """Lumped winding-housing-ambient Rth. Not CFD."""

        return _guard_design(designs, session_id, lambda s: s.set_thermal_path(record))

    @server.tool(structured_output=False)
    def set_fluid_circuit(session_id: str, circuit: dict[str, Any]) -> str:
        """Named fluid circuit. Leak power needs both rate and pressure."""

        return _guard_design(
            designs, session_id, lambda s: s.set_fluid_circuit(circuit)
        )

    @server.tool(structured_output=False)
    def set_battery_abuse(session_id: str, record: dict[str, Any]) -> str:
        """UN 38.3-style abuse checklist. Not a thermal-runaway model."""

        return _guard_design(
            designs, session_id, lambda s: s.set_battery_abuse(record)
        )

    @server.tool(structured_output=False)
    def gearbox_plant(session_id: str) -> str:
        """Catalogue backlash card. Not injected into MuJoCo."""

        return _guard_design(designs, session_id, lambda s: s.gearbox_plant())

    @server.tool(structured_output=False)
    def set_material_temperature(session_id: str, table: dict[str, Any]) -> str:
        """Declared E(T) points. Coatings/UL 94 stay missing."""

        return _guard_design(
            designs, session_id, lambda s: s.set_material_temperature(table)
        )

    @server.tool(structured_output=False)
    def interpolate_material_e(
        session_id: str, table_id: str, temperature_c: float
    ) -> str:
        """Linear E(T) between stored points. No extrapolation."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.interpolate_material_e(table_id, temperature_c),
        )

    @server.tool(structured_output=False)
    def set_supplier_qa(session_id: str, record: dict[str, Any]) -> str:
        """Lot/cert checklist. Passed requires evidence hash."""

        return _guard_design(designs, session_id, lambda s: s.set_supplier_qa(record))

    @server.tool(structured_output=False)
    def set_packaging(session_id: str, record: dict[str, Any]) -> str:
        """Crate notes. Shock/vibe stay missing until hashed."""

        return _guard_design(designs, session_id, lambda s: s.set_packaging(record))

    @server.tool(structured_output=False)
    def screen_identified_flex(session_id: str) -> str:
        """Report flex/friction identification. Values are not injected into MuJoCo."""

        return _guard_design(
            designs, session_id, lambda s: s.screen_identified_flex()
        )

    @server.tool(structured_output=False)
    def screen_control_bandwidth(
        session_id: str,
        bandwidth_fraction: float,
        first_mode_hz: float | None = None,
    ) -> str:
        """f_bw = f_mode * fraction. Fraction is required; not injected into firmware."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.screen_control_bandwidth(
                bandwidth_fraction, first_mode_hz=first_mode_hz
            ),
        )

    @server.tool(structured_output=False)
    def screen_scanner_reach(
        session_id: str,
        approach_speed_m_s: float,
        stopping_time_s: float,
        intrusion_c_m: float,
        scanner_id: str = "",
    ) -> str:
        """S = v T + C with assessor-supplied terms. Not a body-model table."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.screen_scanner_reach(
                approach_speed_m_s=approach_speed_m_s,
                stopping_time_s=stopping_time_s,
                intrusion_c_m=intrusion_c_m,
                scanner_id=scanner_id,
            ),
        )

    @server.tool(structured_output=False)
    def list_saved_designs() -> str:
        """List design documents saved in the workspace (not sample builders)."""

        from physical_agent.hardware.document import list_document_summaries

        return json.dumps(list_document_summaries(designs.workspace), indent=2, default=str)

    @server.tool(structured_output=False)
    def add_custom_plate(
        session_id: str,
        width_m: float = 0.1,
        depth_m: float = 0.08,
        thickness_m: float = 0.006,
        pattern: str = "grid",
        fastener: str = "M5",
        rows: int = 2,
        cols: int = 2,
        position_m: list[float] | None = None,
    ) -> str:
        """Place a parametric custom plate with a hole pattern."""

        def _run(session: Any) -> dict[str, Any]:
            pos = tuple(position_m) if position_m is not None else (0.0, 0.0, 0.0)
            instance_id = session.editor.add(
                "custom_plate",
                {
                    "width_m": width_m,
                    "depth_m": depth_m,
                    "thickness_m": thickness_m,
                    "pattern": pattern,
                    "fastener": fastener,
                    "rows": rows,
                    "cols": cols,
                },
                position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            )
            part = session.editor._instance(instance_id).part
            return {
                "ok": True,
                "instance_id": instance_id,
                "hole_count": part.parameters.get("hole_count"),
                "boolean_holes": part.parameters.get("boolean_holes"),
                "display_triangle_count": part.parameters.get("display_triangle_count"),
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def add_subassembly(
        session_id: str,
        path: str,
        instance_id: str | None = None,
        position_m: list[float] | None = None,
    ) -> str:
        """Promote a saved design document and place it as one module."""

        def _run(session: Any) -> dict[str, Any]:
            pos = tuple(position_m) if position_m is not None else (0.0, 0.0, 0.0)
            name = session.editor.add_subassembly(
                path,
                instance_id=instance_id,
                position_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            )
            part = session.editor._instance(name).part
            return {
                "ok": True,
                "instance_id": name,
                "module_id": part.parameters.get("module_id"),
                "promoted_ports": part.parameters.get("promoted_ports"),
                "envelope_m": part.parameters.get("envelope_m"),
                "editable_here": session.editor._instance(name).nested_assembly is not None,
            }

        return _guard_design(designs, session_id, _run)

    @server.tool(structured_output=False)
    def enter_subassembly(session_id: str, instance_id: str) -> str:
        """Edit a live nested module's internals in place."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.editor.enter_subassembly(instance_id),
        )

    @server.tool(structured_output=False)
    def exit_subassembly(session_id: str) -> str:
        """Write nested edits back and restore the host assembly."""

        return _guard_design(designs, session_id, lambda s: s.editor.exit_subassembly())

    @server.tool(structured_output=False)
    def flatten_nested_assembly(session_id: str) -> str:
        """Inline live nested modules into a flat mate-tree report."""

        return _guard_design(designs, session_id, lambda s: s.editor.flatten())

    @server.tool(structured_output=False)
    def solve_loop_closures(
        session_id: str,
        driven: dict[str, float] | None = None,
        free_joints: list[str] | None = None,
        iterations: int = 40,
        tolerance_m: float = 1e-5,
    ) -> str:
        """Close role=closure mates by adjusting free tree joints."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.editor.solve_closures(
                driven=driven,
                free_joints=free_joints,
                iterations=iterations,
                tolerance_m=tolerance_m,
            ),
        )

    @server.tool(structured_output=False)
    def add_constraint(
        session_id: str,
        kind: str,
        a: str,
        b: str | None = None,
        value_m: float | None = None,
        solve: bool = True,
    ) -> str:
        """Add a geometric constraint (parallel_z, distance_xy, clearance_z, …)."""

        return _guard_design(
            designs,
            session_id,
            lambda s: s.editor.add_constraint(kind, a, b=b, value_m=value_m, solve=solve),
        )

    @server.tool(structured_output=False)
    def solve_constraints(session_id: str, iterations: int = 8) -> str:
        """Run the geometric constraint solver on the live design."""

        return _guard_design(
            designs,
            session_id,
            lambda s: {
                "ok": True,
                **s.editor.solve_all_constraints(iterations=iterations),
            },
        )

    @server.tool(structured_output=False)
    def create_project(project_id: str, name: str, description: str = "") -> str:
        """Create an empty multi-document project in the workspace."""

        from physical_agent.hardware.project import new_project, save_project

        project = new_project(project_id, name, description=description)
        path = save_project(project, designs.workspace)
        return json.dumps(
            {"ok": True, "path": str(path), **project.as_dict()},
            indent=2,
            default=str,
        )

    @server.tool(structured_output=False)
    def add_project_member(
        project_id: str,
        document_id: str,
        role: str = "reference",
        notes: str = "",
        make_active: bool = True,
    ) -> str:
        """Attach a saved design document to a project."""

        from physical_agent.hardware.editor import EditorError
        from physical_agent.hardware.project import (
            ProjectSession,
            load_project,
            project_root,
            save_project,
        )

        path = project_root(designs.workspace) / f"{project_id}.json"
        try:
            session = ProjectSession(load_project(path), designs.workspace)
            session.add_member(
                document_id,
                role=role,  # type: ignore[arg-type]
                notes=notes,
                make_active=make_active,
            )
            save_project(session.project, designs.workspace)
            return json.dumps({"ok": True, **session.inspect()}, indent=2, default=str)
        except (EditorError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    @server.tool(structured_output=False)
    def open_project(
        project_id: str,
        document_id: str | None = None,
    ) -> str:
        """Open a project member as a live design session agents can edit."""

        try:
            session = designs.open_project(project_id, document_id=document_id)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps(session.inspect(), indent=2, default=str)

    @server.tool(structured_output=False)
    def record_project_revision(
        session_id: str,
        contract_sha256: str | None = None,
        author: str = "agent",
        reason: str = "",
        status: str = "draft",
    ) -> str:
        """Checkpoint the current live design in its local project lineage."""

        return _guard_design(
            designs,
            session_id,
            lambda session: session.record_project_revision(
                contract_sha256=contract_sha256,
                author=author,
                reason=reason,
                status=status,
            ),
        )

    @server.tool(structured_output=False)
    def record_project_job(
        project_id: str,
        kind: str,
        revision_id: str,
        input_sha256: str,
        adapter_id: str | None = None,
        seed: int | None = None,
        status: str = "queued",
        output_sha256: str | None = None,
        failure: dict[str, Any] | None = None,
        artifact_ids: list[str] | None = None,
    ) -> str:
        """Record a compile, verification, simulation, or export job."""

        from physical_agent.hardware.project import (
            ProjectSession,
            load_project,
            project_root,
            save_project,
        )

        try:
            path = project_root(designs.workspace) / f"{project_id}.json"
            session = ProjectSession(load_project(path), designs.workspace)
            job = session.record_job(
                kind=kind,
                revision_id=revision_id,
                input_sha256=input_sha256,
                adapter_id=adapter_id,
                seed=seed,
                status=status,  # type: ignore[arg-type]
                output_sha256=output_sha256,
                failure=failure,
                artifact_ids=artifact_ids,
            )
            save_project(session.project, designs.workspace)
            return json.dumps(
                {"ok": True, "job": job.model_dump(mode="json"), **session.inspect()},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    @server.tool(structured_output=False)
    def record_project_artifact(
        project_id: str,
        kind: str,
        revision_id: str,
        content_sha256: str,
        path: str | None = None,
        source_job_id: str | None = None,
        fidelity: str = "declared",
        physical_validation: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Attach a content-addressed output to a project revision/job."""

        from physical_agent.hardware.project import (
            ProjectSession,
            load_project,
            project_root,
            save_project,
        )

        try:
            path_to_project = project_root(designs.workspace) / f"{project_id}.json"
            session = ProjectSession(load_project(path_to_project), designs.workspace)
            artifact = session.record_artifact(
                kind=kind,
                content_sha256=content_sha256,
                revision_id=revision_id,
                path=path,
                source_job_id=source_job_id,
                fidelity=fidelity,
                physical_validation=physical_validation,
                metadata=metadata,
            )
            save_project(session.project, designs.workspace)
            return json.dumps(
                {"ok": True, "artifact": artifact.model_dump(mode="json"), **session.inspect()},
                indent=2,
                default=str,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    @server.tool(structured_output=False)
    def list_projects() -> str:
        """List projects saved under the workspace."""

        from physical_agent.hardware.project import list_projects as _list

        return json.dumps(_list(designs.workspace), indent=2, default=str)

    @server.tool(structured_output=False)
    def compare_project_documents(project_id: str, before_id: str, after_id: str) -> str:
        """Diff two design documents that belong to a project workspace."""

        from physical_agent.hardware.project import (
            ProjectSession,
            load_project,
            project_root,
        )

        path = project_root(designs.workspace) / f"{project_id}.json"
        try:
            session = ProjectSession(load_project(path), designs.workspace)
            return json.dumps(session.compare(before_id, after_id), indent=2, default=str)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    @server.tool(structured_output=False)
    def save_design(session_id: str, document_id: str | None = None) -> str:
        """Persist the live design so it survives process restart."""

        return _guard_design(designs, session_id, lambda s: s.save(document_id=document_id))

    @server.tool(structured_output=False)
    def load_design(session_id: str, path: str) -> str:
        """Reload a saved design document into a live session."""

        return _guard_design(designs, session_id, lambda s: s.load_document(path))

    # -- resources: read-only context a client can pull without a session -- #

    @server.resource(
        "franklin://capabilities",
        name="Capability catalogue",
        mime_type="application/json",
    )
    def capabilities_resource() -> str:
        """Typed operations a plan may contain, with JSON schemas."""

        return json.dumps(capability_catalogue(), indent=2, default=str)

    @server.resource(
        "franklin://fixtures",
        name="Task fixtures",
        mime_type="application/json",
    )
    def fixtures_resource() -> str:
        """Available scenarios and the outcome each is designed to produce."""

        return json.dumps([item.as_dict() for item in FIXTURES.values()], indent=2, default=str)

    @server.resource(
        "franklin://catalogue",
        name="Standard parts catalogue",
        mime_type="application/json",
    )
    def catalogue_resource() -> str:
        """Standard designations and dimensions available to a design."""

        from physical_agent.hardware.catalogue import catalogue_index

        return json.dumps(catalogue_index(), indent=2, default=str)

    @server.resource(
        "franklin://schemas/articulated-structure",
        name="Articulated structure physical IR",
        mime_type="application/schema+json",
    )
    def articulated_structure_schema_resource() -> str:
        """Schema consumed by the generic articulated-structure compiler."""

        from physical_agent.hardware.articulated_structure import (
            articulated_structure_schema,
        )

        return json.dumps(articulated_structure_schema(), indent=2, default=str)

    @server.resource(
        "franklin://schemas/actuation-program",
        name="Generic actuation physical IR",
        mime_type="application/schema+json",
    )
    def actuation_program_schema_resource() -> str:
        """Schema consumed by the generic actuation-program compiler."""

        from physical_agent.hardware.actuation_program import (
            actuation_program_schema,
        )

        return json.dumps(actuation_program_schema(), indent=2, default=str)

    @server.resource(
        "franklin://schemas/codesign",
        name="Integrated physical co-design program",
        mime_type="application/schema+json",
    )
    def codesign_schema_resource() -> str:
        """Schema consumed by the coupled morphology/drive rebuild compiler."""

        from physical_agent.hardware.codesign import codesign_schema

        return json.dumps(codesign_schema(), indent=2, default=str)

    @server.resource(
        "franklin://scene/{fixture}",
        name="Scene manifest",
        mime_type="application/json",
    )
    def scene_resource(fixture: str) -> str:
        """SI limits, container bounds, and hashes for one fixture's scene."""

        try:
            chosen = get_fixture(fixture)
        except ValueError as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps(
            {
                "fixture": chosen.name,
                "description": chosen.description,
                "manifest": chosen.scene.as_manifest(),
                "capabilities": scene_capabilities(chosen.scene),
            },
            indent=2,
            default=str,
        )

    # -- prompt ---------------------------------------------------------- #

    @server.prompt(
        name="block_move_task",
        description="Drive the block-move objective on a chosen fixture.",
    )
    def block_move_prompt(fixture: str = "nominal") -> str:
        """Set up the task without naming the recovery strategy.

        Naming the fix would invalidate the episode as evidence that a model
        can diagnose a failure, so this deliberately says only that failures
        carry causes and evidence.
        """

        return (
            f"Use the Franklin tools to complete the block-move objective on "
            f"the '{fixture}' fixture.\n\n"
            "1. start_session with that fixture.\n"
            "2. describe_session to read the workspace and gripper limits.\n"
            "3. observe before planning — the block's pose is measured, not "
            "assumed.\n"
            "4. execute a plan built from the catalogue.\n"
            "5. If it fails, read failure_code, failure_evidence, and "
            "recovery_options, work out what physically went wrong, and "
            "execute a different plan. Do not repeat an identical plan.\n"
            "6. judge to confirm, then save_transcript.\n\n"
            "You cannot declare success. The objective is computed from "
            "simulator state."
        )

    @server.prompt(
        name="design_edit",
        description="Edit a live assembly and verify it with session tools.",
    )
    def design_edit_prompt(sample: str = "desk") -> str:
        """Drive the design half of the PIDE over MCP."""

        return (
            f"Use Franklin design tools to edit and verify the '{sample}' "
            "assembly (or open_design_session empty / with path=).\n\n"
            "1. open_design_session with sample (or path for a saved document).\n"
            "2. inspect_design; list_parts before placing catalogue parts.\n"
            "3. Mutate with add_part / place_instance / mate_parts / "
            "import_geometry. Prefer undo_design over reloading after a bad edit.\n"
            "4. Verify the *live* session with analyse_session, "
            "analyse_printability (for custom/printed parts), "
            "check_design_collisions, and optionally simulate_session — not "
            "the sample-name-only analyse/simulate tools.\n"
            "5. save_design to persist geometry; save_design_transcript to "
            "persist the edit episode for replay_design_transcript.\n\n"
            "Saying the design is sound does not make it so. Verifiers decide."
        )

    @server.prompt(
        name="engineering_loop",
        description=(
            "The method itself: decompose, generate candidates, predict, "
            "reject, combine partial solutions, build, correct. Use when the "
            "goal is open-ended rather than a named task."
        ),
    )
    def engineering_loop_prompt(goal: str = "state the desired state here") -> str:
        """The general method, with no machine assumed.

        The other prompts are recipes for a known task. This one is for when
        nobody knows the shape of the answer yet, which is the ordinary case.
        """

        return (
            f"Goal: {goal}\n\n"
            "Engineering is search through constructible designs, reasoning "
            "under constraints, and empirical correction. The physical world "
            "is the final evaluator, so work the loop rather than writing a "
            "design down and defending it.\n\n"
            "Before anything, write down four things and keep them where you "
            "can revise them: the desired state, the current state, the "
            "constraints, and the components and actions available. Then:\n\n"
            "1. Decompose. Name the subproblems — structure, drive, power, "
            "control, assembly. They fail independently, so track them "
            "independently.\n"
            "2. Generate at least two candidates per subproblem. One candidate "
            "is a commitment, not a choice.\n"
            "3. Predict. Before calling a checker, say what you expect it to "
            "report. Write the number.\n"
            "4. Reject on constraints. Read measured / required / residual "
            "from the typed fault; the residual says whether to adjust or to "
            "abandon the candidate.\n"
            "5. Combine, and preserve what is solved. A verified torque bound, "
            "a mount that clears packaging, a harness that fits — each shrinks "
            "the remaining problem. Change the unresolved part; leave the "
            "solved parts alone.\n"
            "6. Build or simulate the best candidate: compile it, place it, "
            "run it.\n"
            "7. Correct the model. When a checker surprises you, the surprise "
            "is about your model of the situation. Say what you learned before "
            "you edit.\n"
            "8. Repeat until it holds reliably, not until one run passes.\n\n"
            "Two things this loop is designed to stop you doing. Do not treat "
            "a `missing` result as a formality: friction, tolerance, heat, "
            "fatigue, wiring and assembly access are where coherent designs "
            "actually die. And do not revise the requirement to meet the "
            "design — revise the design, or report that the requirement cannot "
            "be met with the components available. That is a real result."
        )

    @server.prompt(
        name="design_machine",
        description=(
            "Author any machine — decompose into sub-modules, build each "
            "from catalogue parts, combine, then verify."
        ),
    )
    def design_machine_prompt(goal: str = "a driven linear machine with 0.30 m travel") -> str:
        """Author a machine by sub-module decomposition.

        Every machine is built the same way: decompose into sub-modules,
        select parts for each, assemble each sub-module, then combine.
        """

        return (
            f"Goal: {goal}\n\n"
            "Use Franklin design tools. Follow this workflow exactly:\n\n"
            "STEP 1 — DECOMPOSE:\n"
            f"  Call decompose_design_goal(goal=\"{goal}\").\n"
            "  Read the returned sub-modules and their part_categories.\n\n"
            "STEP 2 — BUILD EACH SUB-MODULE:\n"
            "  For each sub-module, in dependency order:\n"
            "  a. open_design_session (empty).\n"
            "  b. list_parts filtered by the sub-module's part_categories.\n"
            "  c. Think: what specific parts does THIS sub-module need? Why?\n"
            "  d. add_part for each part you identified.\n"
            "  e. mate_parts to join them — use prismatic/revolute joints\n"
            "     for moving connections, fixed for structural.\n"
            "  f. declare_drive for any moving joints.\n"
            "  g. save_design to persist the sub-module.\n\n"
            "STEP 3 — COMBINE:\n"
            "  Open a host session. add_subassembly for each saved sub-module.\n"
            "  mate_parts to join the sub-modules at their interface ports.\n\n"
            "STEP 4 — VERIFY:\n"
            "  check_motion, check_requirements, analyse_session on the\n"
            "  combined assembly. Fix any failures by editing the relevant\n"
            "  sub-module (enter_subassembly), not by starting over.\n"
            "  save_design_transcript when done.\n\n"
            "Saying the machine works does not make it so. check_motion and "
            "judge_geometry decide."
        )

    @server.prompt(
        name="design_revise",
        description=(
            "Requirement-driven design: author, measure, diagnose a failure, revise, and re-verify."
        ),
    )
    def design_revise_prompt(
        travel_m: str = "0.20",
        stroke_requirement_m: str = "0.20",
    ) -> str:
        """The design-side recover-and-revise loop.

        States the contract, not the fix. The model must discover why a first
        design fails measurement and change the design — not the requirement.
        """

        return (
            "Use Franklin design tools to meet a stroke contract on a driven "
            f"linear axis (about {travel_m} m class hardware).\n\n"
            f"Requirement: joint_travel_min of {stroke_requirement_m} m on the "
            "moving carriage (set_requirements), plus a working drive.\n\n"
            "1. open_design_session empty — do not open a sample.\n"
            "2. Place catalogue parts; mate a prismatic joint; declare_drive.\n"
            "3. set_requirements with the stroke contract above.\n"
            "4. diagnose_design / plan_revise (or check_requirements). If it "
            "fails, prefer apply_revise for joint_travel_min / prismatic "
            "reach / free length_m, or set_mate_limits / remate manually. "
            "Read measured vs target — revise the design "
            "(limits, parts, mates), never weaken the requirement.\n"
            "5. After edits, diagnose_design again; apply_revise records the "
            "cycle, or call record_revise_cycle with before/after graph hashes.\n"
            "6. When diagnose_design ok, check_motion; inspect_system_graph "
            "should show satisfies edges for passed requirements.\n"
            "7. save_design_transcript (recorded_by=model) under "
            "benchmarks/design_episodes/.\n\n"
            "Saying the design meets the contract does not make it so. "
            "check_requirements / diagnose_design decide."
        )

    @server.prompt(
        name="design_campaign",
        description=(
            "Run a named design-campaign goal under the staged harness "
            "(budgets, checkpoints, plan-only recovery)."
        ),
    )
    def design_campaign_prompt(
        goal_id: str = "stroke_revise_robot_arm",
        max_revise_cycles: str = "3",
    ) -> str:
        """Director loop: goal contract → auto revise where safe → agent edits else."""

        return (
            "Use Franklin's design campaign harness — do not free-roam Studio "
            f"tabs.\n\n"
            f"1. list_design_goals / list_design_playbooks; goal_id={goal_id}.\n"
            "   For citation-gated engineering work prefer "
            "goal_id=engineering_cited_design "
            "(playbook engineering_guidelines_v1).\n"
            f"2. run_design_campaign(goal_id={goal_id}, "
            f"max_revise_cycles={max_revise_cycles}).\n"
            "3. If status=passed, you are done — verifiers decided.\n"
            "4. If status=blocked on citations, call "
            "seed_citations_from_catalogue then attach_part_citation for each "
            "missing instance. Locators must be real: PartSpec.standard text, "
            "manufacturer datasheet URL, or journal DOI/URL with "
            "content_sha256 of a retrieved snapshot. Never invent DOIs.\n"
            "5. If status=blocked for stroke revise, read next_actions; edit "
            "with plan-only tools; resume_design_campaign(checkpoint_path).\n"
            "6. For a new morphology-neutral machine, call "
            "get_engineering_episode_schema and use run_engineering_episode "
            "with explicit CoDesignSpec candidates and checks; append an "
            "agent-authored revision with resume_engineering_episode.\n"
            "7. Never invent evidence or claim physical_validation.\n\n"
            "Saying the design meets the goal does not make it so. "
            "run_design_campaign / run_engineering_episode / "
            "check_part_citations / diagnose_design decide."
        )

    @server.prompt(
        name="design_electronics",
        description=(
            "Fit out system electronics on a live design — drivers, nets, "
            "harness, I/O maps, bus addresses — and verify with "
            "evaluate_electronics."
        ),
    )
    def design_electronics_prompt(
        require_hdl_safety: str = "false",
        require_pin_maps: str = "true",
    ) -> str:
        """Implement robot electronics as a system package, not a PCB."""

        return (
            "Use Franklin design tools to implement the electronics half of the "
            "live machine (system architecture, not PCB Gerber).\n\n"
            "1. open_design_session (or continue the live session). Call "
            "list_electronics / list_parts; place motor_driver, encoder, "
            "bus_controller, cell or power_supply, and electrical_connector "
            "with add_part. Prefer electrical_connector for harness pins.\n"
            "2. Mate drivers/encoders into each movable joint stack. Wire power "
            "and signal with connect_net (declare AWG on power nets) or "
            "scaffold_harness.\n"
            "3. set_bus_address on every multi-drop driver. set_homing when "
            "encoders are incremental. set_pin_map on connectors; set_io_map "
            "on the bus_controller (signal ↔ pin/net/endpoint; optional "
            "hdl_port).\n"
            "4. Optionally bind_control_hdl for estop_in / authorized (and "
            "other franklin_ctrl ports). This is protocol correspondence only — "
            "not silicon and not a claim that e-stop hardware is certified.\n"
            "5. evaluate_electronics "
            f"(require_pin_maps={require_pin_maps}, "
            f"require_hdl_safety={require_hdl_safety}). Read remedies; fix; "
            "re-run. check_electrical / check_completeness / check_harness / "
            "check_power_architecture are available for focused diagnosis.\n"
            "6. write_electronics_package under artifacts/... then "
            "save_design_transcript.\n\n"
            "Do not invent pinouts, UL ampacity, continuous torque from stall, "
            "or PCB fab. Saying electronics are done does not make it so — "
            "evaluate_electronics decides."
        )

    # The FEL surface: designs as a formal object, with dimensional checking,
    # solver adapters, the assurance ladder and Lean emission. Registered here
    # rather than as a second server because FEL is meant to be Franklin's
    # authoritative representation, not a parallel one.
    from .fel.mcp import register as _register_fel

    _register_fel(server, workspace=workspace, design_registry=designs)

    return server


def _guard(registry: SessionRegistry, session_id: str, action: Any) -> str:
    try:
        session = registry.get(session_id)
    except KeyError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps(action(session), indent=2, default=str)


def _guard_design(registry: DesignSessionRegistry, session_id: str, action: Any) -> str:
    """Run a tool against a live session and never hand an agent a raw traceback.

    Every failure comes back in the same envelope: ``ok=false``, a message, and
    the exception type. Anything else is unusable on the other side of MCP — a
    ``TypeError`` surfacing verbatim from a catalogue builder told the caller
    nothing about which argument was wrong, and an ``AttributeError`` from a
    checker read as a Franklin crash rather than as a design problem.

    ``error_kind`` separates the two cases that matter. ``design`` means the
    design (or the request) is at fault and the caller should change it;
    ``internal`` means Franklin itself failed, which is never the caller's to
    fix and must not be mistaken for a design that merely needs another edit.
    """

    from physical_agent.adapters.cad import CadBackendUnavailable
    from physical_agent.hardware.editor import EditorError

    try:
        session = registry.get(session_id)
    except KeyError as exc:
        return json.dumps({"ok": False, "error": str(exc), "error_kind": "unknown_session"})
    try:
        return json.dumps(action(session), indent=2, default=str)
    except (
        EditorError,
        CadBackendUnavailable,
        FileNotFoundError,
        ValueError,
        OSError,
        TypeError,
        KeyError,
    ) as exc:
        return json.dumps(
            {
                "ok": False,
                "error": str(exc) or type(exc).__name__,
                "error_type": type(exc).__name__,
                "error_kind": "design",
            }
        )
    except Exception as exc:  # noqa: BLE001 - the envelope is the whole point
        return json.dumps(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "error_kind": "internal",
                "detail": (
                    "this is a Franklin defect, not a design fault; the design "
                    "has not been shown to be sound or unsound by this call"
                ),
            }
        )


def main() -> None:  # pragma: no cover - transport entrypoint
    import argparse
    import logging
    import os

    # Cursor's MCP host treats stderr lines as errors. Keep the stdio protocol
    # clean unless the operator asks for noise.
    parser = argparse.ArgumentParser(prog="physical_agent.mcp_server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio for Cursor/Claude)",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("FRANKLIN_MCP_HOST", "127.0.0.1"),
        help="HTTP bind host when --transport=streamable-http",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("FRANKLIN_MCP_PORT", "8765")),
        help="HTTP bind port when --transport=streamable-http",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Allow INFO logs on stderr (breaks quiet MCP hosts)",
    )
    args = parser.parse_args()

    if not args.verbose:
        logging.disable(logging.WARNING)
        logging.getLogger().setLevel(logging.ERROR)
        logging.getLogger("mcp").setLevel(logging.ERROR)
        logging.getLogger("mcp.server").setLevel(logging.ERROR)
        logging.getLogger("mcp.server.lowlevel").setLevel(logging.ERROR)
        logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.ERROR)
        os.environ.setdefault("FASTMCP_LOG_LEVEL", "ERROR")

    server = build_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
        return

    # Streamable HTTP for Cloud Agents / private workers that cannot use stdio.
    mcp = server
    mcp.settings.host = args.host
    mcp.settings.port = args.port
    mcp.settings.log_level = "ERROR" if not args.verbose else "INFO"
    mcp.run(transport="streamable-http")


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["SERVER_INSTRUCTIONS", "SERVER_NAME", "BlockMoveScene", "build_server", "main"]
