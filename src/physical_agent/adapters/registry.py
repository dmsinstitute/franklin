"""Capability registry for engineering adapters (open-stack foundations).

Franklin's job is the integration layer: declare what each adapter can do,
at what fidelity, and whether it is wired. This module does **not** invoke
OpenFOAM, Code_Aster, or KiCad — it records the capability map an agent uses
to choose models without inventing validation.

Existing Franklin adapters (analytic CAD, CadQuery, MJCF, deterministic
physics/motion/kinematics) are ``partial`` / ``estimated``. Planned open-source
foundations stay ``missing`` until a real adapter lands behind this registry.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

AdapterStatus = Literal["wired", "partial", "missing", "deferred"]
AdapterLayer = Literal[
    "requirements",
    "architecture",
    "geometry",
    "mesh",
    "structural",
    "fluids",
    "multiphysics",
    "system_dynamics",
    "optimization",
    "mechanisms",
    "electronics",
    "robotics",
    "manufacturing",
    "controls_hdl",
    "controls",
    "intelligence",
]


class AdapterCapability(BaseModel):
    """One adapter capability declaration."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    layer: AdapterLayer
    capability: str
    foundation: str
    status: AdapterStatus
    fidelity: str = "missing"
    physical_validation: bool = False
    entrypoint: str = ""
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        # Invariant: nothing in this registry claims physical validation.
        payload["physical_validation"] = False
        return payload


_REGISTRY: dict[str, AdapterCapability] = {}


def register_adapter_capability(capability: AdapterCapability | dict[str, Any]) -> str:
    """Upsert one capability. ``physical_validation`` is forced false."""

    resolved = (
        capability
        if isinstance(capability, AdapterCapability)
        else AdapterCapability.model_validate(capability)
    )
    if resolved.physical_validation:
        raise ValueError(
            "adapter registry cannot claim physical_validation=True; "
            "wire a verifier with hashed evidence instead"
        )
    _REGISTRY[resolved.id] = resolved
    return resolved.id


def get_adapter_capability(adapter_id: str) -> AdapterCapability | None:
    return _REGISTRY.get(adapter_id)


def list_adapter_capabilities(
    *,
    layer: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    items = sorted(_REGISTRY.values(), key=lambda item: (item.layer, item.id))
    out = [item.as_dict() for item in items]
    if layer:
        out = [item for item in out if item.get("layer") == layer]
    if status:
        out = [item for item in out if item.get("status") == status]
    return out


def adapter_registry_report() -> dict[str, Any]:
    """Rollup for agents: what is wired vs still a foundation gap."""

    items = list_adapter_capabilities()
    by_status: dict[str, int] = {}
    by_layer: dict[str, dict[str, int]] = {}
    for item in items:
        by_status[item["status"]] = by_status.get(item["status"], 0) + 1
        layer = item["layer"]
        by_layer.setdefault(layer, {})
        by_layer[layer][item["status"]] = by_layer[layer].get(item["status"], 0) + 1
    return {
        "schema": "franklin.adapter_registry.v1",
        "count": len(items),
        "by_status": by_status,
        "by_layer": by_layer,
        "adapters": items,
        "fidelity": "declared",
        "physical_validation": False,
        "note": (
            "Capability map only. Wired/partial entries are estimated Franklin "
            "paths; missing entries name open-source foundations not yet bound."
        ),
    }


def _seed_defaults() -> None:
    if _REGISTRY:
        return
    defaults: list[dict[str, Any]] = [
        # --- wired / partial Franklin paths ---
        {
            "id": "franklin_requirements",
            "name": "Franklin requirements checker",
            "layer": "requirements",
            "capability": "check_requirements",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.requirements",
        },
        {
            "id": "franklin_system_graph",
            "name": "Typed physical-system graph",
            "layer": "architecture",
            "capability": "build_system_graph",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.system_graph",
        },
        {
            "id": "analytic_cad",
            "name": "Analytic CAD solids",
            "layer": "geometry",
            "capability": "generate/import envelopes",
            "foundation": "Franklin analytic",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.cad.AnalyticCadAdapter",
        },
        {
            "id": "cadquery_opencascade",
            "name": "CadQuery / OpenCascade",
            "layer": "geometry",
            "capability": "BREP generate + STEP/STL",
            "foundation": "CadQuery / OpenCascade",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.cad.CadQueryAdapter",
            "notes": "Optional backend; tolerances incomplete",
        },
        {
            "id": "deterministic_physics",
            "name": "Deterministic physics adapter",
            "layer": "mechanisms",
            "capability": "static scene / contact estimates",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.physics",
        },
        {
            "id": "mujoco_mjcf",
            "name": "MuJoCo MJCF compile + sim",
            "layer": "mechanisms",
            "capability": "articulated dynamics (commanded)",
            "foundation": "MuJoCo",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.mjcf",
        },
        {
            "id": "locomotion_sim_balance",
            "name": "Closed-loop CoM locomotion sim",
            "layer": "mechanisms",
            "capability": "paced balance + scripted CoM schedule",
            "foundation": "MuJoCo + franklin WBC",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.locomotion_sim",
            "notes": "Not gait/footstep planning; not locomotion_qualified",
        },
        {
            "id": "contact_dynamics",
            "name": "Contact-rich dynamics adapter",
            "layer": "mechanisms",
            "capability": (
                "solver-configured contacts, friction forces, disturbances, "
                "calibration checks"
            ),
            "foundation": "MuJoCo",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.contact_dynamics",
            "notes": "Calibration remains an explicit evidence gate.",
        },
        {
            "id": "centroidal_gait_mpc",
            "name": "Centroidal gait/MPC adapter",
            "layer": "robotics",
            "capability": "bounded preview MPC and articulated plant rollout",
            "foundation": "Franklin + MuJoCo",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.gait_mpc",
            "notes": (
                "Not a validated gait or hardware policy until calibration/HIL "
                "evidence closes."
            ),
        },
        {
            "id": "manufacturing_cad_release",
            "name": "Detailed manufacturing CAD package",
            "layer": "manufacturing",
            "capability": "per-part STEP, drawings, process, inspection, release records",
            "foundation": "CadQuery + Franklin",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.manufacturing_cad",
            "notes": "Generated artifacts are candidates until reviewed and inspected.",
        },
        {
            "id": "hardware_in_loop",
            "name": "Hardware-in-loop execution harness",
            "layer": "robotics",
            "capability": "bounded command/telemetry traces with stop-on-fault",
            "foundation": "MuJoCo or authorised external adapter",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.hil",
            "notes": (
                "Software HIL is wired. AuthorizedExternalHILAdapter requires "
                "authorization_ref + exchange_fn; never sets physical_validation."
            ),
        },
        {
            "id": "authorized_external_hil",
            "name": "Authorized external HIL / robot runtime seam",
            "layer": "robotics",
            "capability": "opt-in external command/telemetry with authorization gate",
            "foundation": "Franklin HIL protocol",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.hil.open_authorized_hil_adapter",
            "notes": (
                "Phase-5 seam. Refuses without authorization_ref. Caller must "
                "supply exchange_fn; Franklin does not invent a hardware bus."
            ),
        },
        {
            "id": "mujoco_finger_control_env",
            "name": "MuJoCo two-joint finger control environment",
            "layer": "controls",
            "capability": "ControllableRobot training plant via MuJoCoRuntime",
            "foundation": "MuJoCo",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.control_env.MuJoCoFingerEnvironment",
            "notes": "Replaces analytic finger for liquid-control training; not physical validation.",
        },
        {
            "id": "cognitive_substrate",
            "name": "Unified FEL / WorldModel / Formal English substrate",
            "layer": "intelligence",
            "capability": "bidirectional projections + FEL-style checks",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.cognitive_substrate",
            "notes": "Structural projection only; does not prove requirements.",
        },
        {
            "id": "native_solver",
            "name": "Learned FEL-native solver policy",
            "layer": "intelligence",
            "capability": "compact policy over verified solver trajectories",
            "foundation": "Franklin",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.native_solver",
            "notes": "Proposes rankings only; verifiers decide. Needs verified episodes to train.",
        },
        {
            "id": "deterministic_motion",
            "name": "Reachability / motion adapter",
            "layer": "mechanisms",
            "capability": "workspace / trajectory estimates",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.motion",
        },
        {
            "id": "scene_kinematics",
            "name": "Scene kinematics checks",
            "layer": "mechanisms",
            "capability": "support / drive-train / containment",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.kinematics",
        },
        {
            "id": "electronics_authoring",
            "name": "System electronics authoring",
            "layer": "electronics",
            "capability": "nets / harness / I/O / evaluate_electronics",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.electronics_authoring",
        },
        {
            "id": "franklin_ctrl_hdl",
            "name": "SystemVerilog control co-model",
            "layer": "controls_hdl",
            "capability": "task-loop protocol verification",
            "foundation": "Verilator + franklin_ctrl",
            "status": "partial",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hdl",
            "notes": "Not silicon-validated; not PCB",
        },
        # --- open-stack foundations (missing until bound) ---
        {
            "id": "capella_architecture",
            "name": "Capella / Arcadia",
            "layer": "architecture",
            "capability": "MBSE requirements/functions/components",
            "foundation": "Capella",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "freecad_cad",
            "name": "FreeCAD",
            "layer": "geometry",
            "capability": "parametric CAD",
            "foundation": "FreeCAD",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "salome_mesh",
            "name": "SALOME / Gmsh",
            "layer": "mesh",
            "capability": "meshing + simulation prep",
            "foundation": "SALOME / Gmsh",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "franklin_solid_fea",
            "name": "Franklin voxel solid FEA",
            "layer": "structural",
            "capability": "run_structural_fea / solve_part",
            "foundation": "Franklin fea_solid",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.adapters.structural_fea",
            "notes": (
                "Hashes estimated structural_fea bag; not certified FEA. "
                "CalculiX remains missing until ccx adapter is bound."
            ),
        },
        {
            "id": "design_campaign_harness",
            "name": "Design campaign agent harness",
            "layer": "requirements",
            "capability": "run_design_campaign / resume_design_campaign",
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.design_campaign",
            "notes": (
                "Staged goal playbooks with budgeted apply_revise. "
                "Place/mate remain plan-only."
            ),
        },
        {
            "id": "engineering_episode_harness",
            "name": "General engineering episode harness",
            "layer": "requirements",
            "capability": (
                "get_engineering_episode_schema / run_engineering_episode / "
                "resume_engineering_episode"
            ),
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.engineering_harness",
            "notes": (
                "Compiles agent-authored CoDesignSpec candidates in isolation, "
                "runs explicit checks, and preserves typed failure traces."
            ),
        },
        {
            "id": "system_specification_compiler",
            "name": "Complete physical-system specification compiler",
            "layer": "requirements",
            "capability": (
                "get_system_specification_schema / compile_system_specification / "
                "run_system_specification_campaign"
            ),
            "foundation": "Franklin",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.system_specification",
            "notes": (
                "Binds co-design, joint resources, power, controls, manufacturing, "
                "and verification. Missing evidence remains blocking."
            ),
        },
        {
            "id": "creative_connection_engine",
            "name": "Creative connection engine",
            "layer": "requirements",
            "capability": (
                "creative_search / curated corpus / hybrid retrieval / "
                "structured roles / baselines / FEL / archive"
            ),
            "foundation": "Franklin local typed graph",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.creative_connections",
            "notes": (
                "Declared concepts and graph edges are provisional. Scores guide "
                "search; only evidence plus a passed validation artifact can "
                "promote an edge."
            ),
        },
        {
            "id": "code_aster_structural",
            "name": "Code_Aster",
            "layer": "structural",
            "capability": "FEA structural",
            "foundation": "Code_Aster",
            "status": "missing",
            "fidelity": "missing",
            "notes": "Use attach_evidence external_fea until bound",
        },
        {
            "id": "calculix_structural",
            "name": "CalculiX",
            "layer": "structural",
            "capability": "FEA structural",
            "foundation": "CalculiX",
            "status": "partial",
            "fidelity": "computed",
            "entrypoint": "physical_agent.adapters.calculix_deck.solve_member",
            "notes": (
                "bound and validated: C3D20R on an exact hexahedral mesh, "
                "within 0.1% of closed-form cantilever deflection at a "
                "converged mesh. 'partial' because the deck meshes rectangular "
                "members only — arbitrary solids need a tetrahedral mesher, "
                "and non-prismatic geometry is refused rather than approximated"
            ),
        },
        {
            "id": "scikit_fem_structural",
            "name": "scikit-fem",
            "layer": "structural",
            "capability": "Galerkin FE structural solve",
            "foundation": "scikit-fem",
            "status": "partial",
            "fidelity": "computed",
            "entrypoint": "physical_agent.adapters.skfem_structural.solve_member",
            "notes": (
                "bound: Galerkin Hex2 on rectangular members, checked against "
                "closed-form cantilever deflection. 'partial' because arbitrary "
                "solids still need Gmsh/SALOME. Not certified FEA; "
                "physical_validation stays false."
            ),
        },
        {
            "id": "openfoam_cfd",
            "name": "OpenFOAM",
            "layer": "fluids",
            "capability": "CFD",
            "foundation": "OpenFOAM",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "su2_cfd",
            "name": "SU2",
            "layer": "fluids",
            "capability": "CFD / aero optimization",
            "foundation": "SU2",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "moose_multiphysics",
            "name": "MOOSE",
            "layer": "multiphysics",
            "capability": "coupled multiphysics",
            "foundation": "MOOSE",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "elmer_multiphysics",
            "name": "Elmer",
            "layer": "multiphysics",
            "capability": "coupled multiphysics",
            "foundation": "Elmer",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "openmodelica",
            "name": "OpenModelica",
            "layer": "system_dynamics",
            "capability": "acausal multi-domain dynamics",
            "foundation": "OpenModelica",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "openmdao",
            "name": "OpenMDAO",
            "layer": "optimization",
            "capability": "MDO across disciplines",
            "foundation": "OpenMDAO",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "project_chrono",
            "name": "Project Chrono",
            "layer": "mechanisms",
            "capability": "vehicle / robot / terrain dynamics",
            "foundation": "Project Chrono",
            "status": "missing",
            "fidelity": "missing",
        },
        {
            "id": "kicad_pcb",
            "name": "KiCad",
            "layer": "electronics",
            "capability": "schematic / PCB fab",
            "foundation": "KiCad",
            "status": "missing",
            "fidelity": "missing",
            "notes": "Franklin electronics package is system-level, not Gerber",
        },
        {
            "id": "ros2_gazebo",
            "name": "ROS 2 / Gazebo",
            "layer": "robotics",
            "capability": "robot runtime + sim",
            "foundation": "ROS 2 / Gazebo",
            "status": "missing",
            "fidelity": "missing",
            "notes": "Hardware deploy remains disconnected",
        },
        {
            "id": "freecad_cam",
            "name": "FreeCAD CAM / LinuxCNC",
            "layer": "manufacturing",
            "capability": "CAM / CNC",
            "foundation": "FreeCAD CAM / LinuxCNC",
            "status": "missing",
            "fidelity": "missing",
        },
    ]
    for item in defaults:
        register_adapter_capability(item)


_seed_defaults()

# Late registration for capabilities added after first seed in long-lived processes.
register_adapter_capability(
    {
        "id": "locomotion_sim_balance",
        "name": "Closed-loop CoM locomotion sim",
        "layer": "mechanisms",
        "capability": "paced balance + scripted CoM schedule",
        "foundation": "MuJoCo + franklin WBC",
        "status": "partial",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.locomotion_sim",
        "notes": "Not gait/footstep planning; not locomotion_qualified",
    }
)
for _capability in (
    {
        "id": "contact_dynamics",
        "name": "Contact-rich dynamics adapter",
        "layer": "mechanisms",
        "capability": (
            "solver-configured contacts, friction forces, disturbances, "
            "calibration checks"
        ),
        "foundation": "MuJoCo",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.contact_dynamics",
        "notes": "Calibration remains an explicit evidence gate.",
    },
    {
        "id": "centroidal_gait_mpc",
        "name": "Centroidal gait/MPC adapter",
        "layer": "robotics",
        "capability": "bounded preview MPC and articulated plant rollout",
        "foundation": "Franklin + MuJoCo",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.gait_mpc",
        "notes": "Not a validated gait or hardware policy until calibration/HIL evidence closes.",
    },
    {
        "id": "manufacturing_cad_release",
        "name": "Detailed manufacturing CAD package",
        "layer": "manufacturing",
        "capability": "per-part STEP, drawings, process, inspection, release records",
        "foundation": "CadQuery + Franklin",
        "status": "partial",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.manufacturing_cad",
        "notes": "Generated artifacts are candidates until reviewed and inspected.",
    },
    {
        "id": "hardware_in_loop",
        "name": "Hardware-in-loop execution harness",
        "layer": "robotics",
        "capability": "bounded command/telemetry traces with stop-on-fault",
        "foundation": "MuJoCo or authorised external adapter",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.hil",
        "notes": (
            "Software HIL is wired. AuthorizedExternalHILAdapter requires "
            "authorization_ref + exchange_fn; never sets physical_validation."
        ),
    },
):
    register_adapter_capability(_capability)
register_adapter_capability(
    {
        "id": "authorized_external_hil",
        "name": "Authorized external HIL / robot runtime seam",
        "layer": "robotics",
        "capability": "opt-in external command/telemetry with authorization gate",
        "foundation": "Franklin HIL protocol",
        "status": "partial",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.hil.open_authorized_hil_adapter",
        "notes": (
            "Phase-5 seam. Refuses without authorization_ref. Caller must "
            "supply exchange_fn; Franklin does not invent a hardware bus."
        ),
    }
)
register_adapter_capability(
    {
        "id": "physical_language",
        "name": "Physical Language v0.1 (FEEL intermediate)",
        "layer": "intelligence",
        "capability": (
            "Closed entity/relation/action vocabulary, symbolic transitions, "
            "WorldModel projection, robot curriculum briefs"
        ),
        "foundation": "franklin.physical_language.v0_1",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.physical_language",
        "notes": (
            "Stable v1.0 FEEL IR. Encode/decode, finger plants, inverse/optimize/"
            "causal, closed loop, curriculum pipeline. physical_validation=True "
            "only when measured evidence with provenance seals all facts."
        ),
    }
)
register_adapter_capability(
    {
        "id": "mujoco_finger_control_env",
        "name": "MuJoCo two-joint finger control environment",
        "layer": "controls",
        "capability": "ControllableRobot training plant via MuJoCoRuntime",
        "foundation": "MuJoCo",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.control_env.MuJoCoFingerEnvironment",
        "notes": "Replaces analytic finger for liquid-control training; not physical validation.",
    }
)
register_adapter_capability(
    {
        "id": "cognitive_substrate",
        "name": "Unified FEL / WorldModel / Formal English substrate",
        "layer": "intelligence",
        "capability": "bidirectional projections + FEL-style checks",
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.cognitive_substrate",
        "notes": "Structural projection only; does not prove requirements.",
    }
)
register_adapter_capability(
    {
        "id": "native_solver",
        "name": "Learned FEL-native solver policy",
        "layer": "intelligence",
        "capability": "compact policy over verified solver trajectories",
        "foundation": "Franklin",
        "status": "partial",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.native_solver",
        "notes": "Proposes rankings only; verifiers decide. Needs verified episodes to train.",
    }
)
register_adapter_capability(
    {
        "id": "intelligent_path_agent",
        "name": "Liquid + hyperbolic path inference agent",
        "layer": "intelligence",
        "capability": "current→future path inference with creative long-range edges",
        "foundation": "Franklin CfC + Poincaré semantics + heteroclinic field",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.intelligent_agent",
        "notes": (
            "Proposes solution paths; verifiers decide. Constraints shrink "
            "branching. Not physical validation."
        ),
    }
)
register_adapter_capability(
    {
        "id": "problem_solver_working_memory",
        "name": "Goal-directed graph working memory",
        "layer": "intelligence",
        "capability": (
            "run_problem_solver / judge_assembly_geometry: candidate-state "
            "search over a working graph; AABB geometry as a constraint engine"
        ),
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.problem_solver",
        "notes": (
            "MVP 0: working graph, delta candidates, constraint pruning, "
            "beam search, provenance. LLM is a generator, not the loop. "
            "Hypothetical states never become world-model facts. Geometry "
            "judge is AABB lower-bound; mate-graph-only is rejected. "
            "Not physical_validation."
        ),
    }
)
register_adapter_capability(
    {
        "id": "brain_interface_authoring",
        "name": "Non-invasive brain-interface authoring",
        "layer": "intelligence",
        "capability": (
            "Search wearable layouts over a declared coupling library; "
            "rank spatial/safety/temporal/cost; compile a headset assembly"
        ),
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "declared",
        "entrypoint": "physical_agent.hardware.brain_interface",
        "notes": (
            "Catalogue rows are physics floors, not the design. Hybrids are "
            "not fused inverses. Invasive arrays and stimulation refused. "
            "Not a medical device; physical_validation stays false."
        ),
    }
)
register_adapter_capability(
    {
        "id": "franklin_solid_fea",
        "name": "Franklin voxel solid FEA",
        "layer": "structural",
        "capability": "run_structural_fea / solve_part",
        "foundation": "Franklin fea_solid",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.adapters.structural_fea",
        "notes": (
            "Hashes estimated structural_fea bag; not certified FEA. "
            "CalculiX remains missing until ccx adapter is bound."
        ),
    }
)


register_adapter_capability(
    {
        "id": "design_campaign_harness",
        "name": "Design campaign agent harness",
        "layer": "requirements",
        "capability": "run_design_campaign / resume_design_campaign",
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.design_campaign",
        "notes": (
            "Staged goal playbooks with budgeted apply_revise. "
            "Place/mate remain plan-only."
        ),
    }
)


register_adapter_capability(
    {
        "id": "engineering_episode_harness",
        "name": "General engineering episode harness",
        "layer": "requirements",
        "capability": (
            "get_engineering_episode_schema / run_engineering_episode / "
            "resume_engineering_episode"
        ),
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.engineering_harness",
        "notes": (
            "Compiles agent-authored CoDesignSpec candidates in isolation, "
            "runs explicit checks, and preserves typed failure traces."
        ),
    }
)


register_adapter_capability(
    {
        "id": "system_specification_compiler",
        "name": "Complete physical-system specification compiler",
        "layer": "requirements",
        "capability": (
            "get_system_specification_schema / compile_system_specification / "
            "run_system_specification_campaign"
        ),
        "foundation": "Franklin",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.hardware.system_specification",
        "notes": (
            "Binds co-design, joint resources, power, controls, manufacturing, "
            "and verification. Missing evidence remains blocking."
        ),
    }
)


register_adapter_capability(
    {
        "id": "creative_connection_engine",
        "name": "Creative connection engine",
        "layer": "requirements",
            "capability": (
            "creative_search / curated corpus / hybrid retrieval / "
            "structured roles / baselines / FEL / archive"
        ),
        "foundation": "Franklin local typed graph",
        "status": "wired",
        "fidelity": "estimated",
        "entrypoint": "physical_agent.creative_connections",
        "notes": (
            "Declared concepts and graph edges are provisional. Scores guide "
            "search; only evidence plus a passed validation artifact can "
            "promote an edge."
        ),
    }
)


__all__ = [
    "AdapterCapability",
    "AdapterLayer",
    "AdapterStatus",
    "adapter_registry_report",
    "get_adapter_capability",
    "list_adapter_capabilities",
    "register_adapter_capability",
]
