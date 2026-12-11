"""Curated, provenance-first corpus for cross-domain creative search.

The corpus is deliberately made from three inspectable layers: Franklin's
documented engineering methods (split into addressable sections), a maintained
registry of transferable mechanisms, and grounded component records already
present in Franklin's catalogue. Registry and catalogue rows are declared
context, not literature evidence. A later licensed importer can attach real
papers or handbook locators without changing the graph contract.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .hardware.doc_render import docs_library_root

CorpusKind = Literal[
    "franklin_documentation",
    "curated_registry",
    "franklin_catalogue",
]
CorpusNodeType = Literal[
    "Paper",
    "Component",
    "PhysicalEffect",
    "Mechanism",
    "Material",
    "Geometry",
    "ManufacturingProcess",
    "ControlMethod",
    "MathematicalMethod",
    "BiologicalSystem",
]


class CorpusEntry(BaseModel):
    """One addressable corpus item with explicit provenance and evidence class."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    text: str
    node_type: CorpusNodeType
    domain: str
    source_ref: str
    source_kind: CorpusKind
    evidence_class: Literal["declared"] = "declared"
    tags: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


# These are mechanism-transfer records, not claims that a proposed transfer
# works. Each row names a minimum test and the assumption that test must expose.
# The source ref points to a Franklin method page or to the curation registry;
# no invented paper IDs or URLs are stored.
_ROWS: tuple[tuple[str, str, CorpusNodeType, str, str, str, str, str], ...] = (
    (
        "mechanism:four_bar_linkage",
        "Four-bar linkage",
        "Mechanism",
        "mechanisms",
        "closed loop maps input to constrained output",
        "transfer a constrained motion map to a compact joint",
        "pin friction stays below the motion margin",
        "mechanisms",
    ),
    (
        "mechanism:scott_russell",
        "Scott-Russell straight-line linkage",
        "Mechanism",
        "mechanisms",
        "rotary motion resolves into near-linear motion",
        "replace a guided axis with a constrained linkage",
        "link compliance remains bounded",
        "motion",
    ),
    (
        "mechanism:pantograph",
        "Pantograph",
        "Mechanism",
        "mechanisms",
        "scaled motion follows a parallelogram",
        "scale a sensing or deployment stroke while preserving orientation",
        "joint clearances do not dominate scale",
        "mechanisms",
    ),
    (
        "mechanism:watt_linkage",
        "Watt linkage",
        "Mechanism",
        "mechanisms",
        "a coupled loop approximates a target path",
        "encode a repeatable path without a full Cartesian stage",
        "path error is measurable over the workspace",
        "motion",
    ),
    (
        "mechanism:cam_follower",
        "Cam and follower",
        "Mechanism",
        "mechanisms",
        "profile geometry turns rotation into prescribed motion",
        "move timing or force shaping into a passive profile",
        "contact stress and backlash stay bounded",
        "mechanisms",
    ),
    (
        "mechanism:roller_screw",
        "Planetary roller screw",
        "Mechanism",
        "transmissions",
        "distributed rolling contact converts rotary to linear force",
        "trade a leadscrew envelope for high duty linear actuation",
        "roller preload and lubrication are controlled",
        "actuators",
    ),
    (
        "mechanism:differential",
        "Mechanical differential",
        "Mechanism",
        "transmissions",
        "one input distributes effort across coupled outputs",
        "share an actuator across multiple physical degrees of freedom",
        "output loads remain within the coupling envelope",
        "mechanisms",
    ),
    (
        "mechanism:epicyclic",
        "Epicyclic gear train",
        "Mechanism",
        "transmissions",
        "planetary paths trade speed, torque, and coaxial packaging",
        "co-design a compact reducer with a selectable ratio",
        "mesh losses and tooth loads are bounded",
        "actuators",
    ),
    (
        "mechanism:cable_differential",
        "Cable differential",
        "Mechanism",
        "robotics",
        "tension routes combine multiple joint outputs",
        "reduce distal actuator mass with a shared tendon path",
        "routing friction and stretch are characterized",
        "hands",
    ),
    (
        "mechanism:bowden_transmission",
        "Bowden cable transmission",
        "Mechanism",
        "robotics",
        "remote force travels through a flexible constrained sheath",
        "move actuators away from a constrained mechanism",
        "capstan loss and hysteresis remain observable",
        "hands",
    ),
    (
        "mechanism:capstan",
        "Capstan friction",
        "PhysicalEffect",
        "tribology",
        "wrap angle exponentially changes tendon tension",
        "use wrap geometry to bias or amplify a transmission",
        "friction coefficient is measured for the surface pair",
        "hands",
    ),
    (
        "mechanism:ratchet",
        "Ratchet and pawl",
        "Mechanism",
        "mechanisms",
        "asymmetric contact allows incremental holding",
        "make a low-power hold or reset function passive",
        "impact and tooth wear are bounded",
        "mechanisms",
    ),
    (
        "mechanism:overrunning_clutch",
        "Overrunning clutch",
        "Mechanism",
        "mechanisms",
        "torque transmits in one direction and releases in the other",
        "protect a drive or add a passive backdrive mode",
        "release speed and transient torque are known",
        "actuators",
    ),
    (
        "mechanism:magnetic_coupling",
        "Magnetic coupling",
        "Mechanism",
        "mechanisms",
        "fields transmit torque across a sealed gap",
        "isolate a mechanism while preserving rotary transfer",
        "temperature and gap changes do not collapse torque",
        "assemblies",
    ),
    (
        "mechanism:flexure_hinge",
        "Flexure hinge",
        "Mechanism",
        "compliance",
        "elastic deformation provides a repeatable low-friction pivot",
        "replace a bearing or joint stack with monolithic compliance",
        "strain stays below the fatigue limit",
        "hands",
    ),
    (
        "mechanism:negative_stiffness",
        "Negative-stiffness mechanism",
        "Mechanism",
        "compliance",
        "preload cancels part of a positive stiffness",
        "flatten a force-displacement curve around a working point",
        "buckling modes remain outside operation",
        "balance",
    ),
    (
        "mechanism:granular_jamming",
        "Granular jamming",
        "Mechanism",
        "robotics",
        "confinement changes a granular body's stiffness",
        "make a variable-stiffness gripper or fixture",
        "particle size and vacuum response are repeatable",
        "hands",
    ),
    (
        "mechanism:layer_jamming",
        "Layer jamming",
        "Mechanism",
        "robotics",
        "friction between layers creates tunable bending stiffness",
        "lock a compliant arm or finger after positioning",
        "layer friction survives cyclic use",
        "hands",
    ),
    (
        "mechanism:origami_fold",
        "Origami fold pattern",
        "Geometry",
        "geometry",
        "crease topology trades compactness for deployed area",
        "package a deployable sensor or structure in a small volume",
        "crease fatigue and tolerance stack are bounded",
        "custom-geometry",
    ),
    (
        "mechanism:kirigami",
        "Kirigami slit pattern",
        "Geometry",
        "geometry",
        "cuts create stretch and controlled anisotropy",
        "make a surface conform to a curved body",
        "cut tips do not tear under the duty cycle",
        "custom-geometry",
    ),
    (
        "mechanism:tensegrity",
        "Tensegrity",
        "Geometry",
        "structures",
        "prestressed tension and compression members share load",
        "make a light compliant frame with separated load paths",
        "prestress can be set and retained",
        "structural",
    ),
    (
        "mechanism:auxetic_lattice",
        "Auxetic lattice",
        "Material",
        "materials",
        "negative effective Poisson ratio changes lateral response",
        "shape contact or impact response through cell geometry",
        "printed cells resolve at the chosen scale",
        "materials",
    ),
    (
        "mechanism:sandwich_panel",
        "Sandwich panel",
        "Material",
        "structures",
        "skins and a core separate bending and shear roles",
        "increase stiffness without filling the whole volume",
        "core shear and skin attachment are verified",
        "structural",
    ),
    (
        "mechanism:honeycomb_core",
        "Honeycomb core",
        "Material",
        "materials",
        "periodic cells provide directional stiffness at low mass",
        "make a lightweight robot cover or beam",
        "cell collapse and process direction are bounded",
        "materials",
    ),
    (
        "mechanism:graded_lattice",
        "Functionally graded lattice",
        "ManufacturingProcess",
        "manufacturing",
        "cell density follows a load or thermal field",
        "allocate material where a mechanism needs it",
        "process variation follows the assumed density map",
        "custom-geometry",
    ),
    (
        "mechanism:topology_optimization",
        "Topology optimization",
        "MathematicalMethod",
        "mathematics",
        "material layout follows load paths under constraints",
        "search a structural or thermal layout",
        "load cases cover the use envelope",
        "structural",
    ),
    (
        "mechanism:level_set",
        "Level-set geometry optimization",
        "MathematicalMethod",
        "mathematics",
        "an implicit boundary evolves under an objective",
        "optimize a smooth manufacturable interface",
        "the objective remains meaningful after discretization",
        "custom-geometry",
    ),
    (
        "mechanism:compliance_optimization",
        "Compliant mechanism optimization",
        "MathematicalMethod",
        "mathematics",
        "motion and stiffness are co-optimized in one elastic body",
        "replace a joint chain with a designed flexure",
        "strain and fatigue constraints are explicit",
        "hands",
    ),
    (
        "mechanism:robust_optimization",
        "Robust optimization",
        "MathematicalMethod",
        "mathematics",
        "design variables account for parameter uncertainty",
        "choose a design that tolerates fabrication spread",
        "uncertainty distributions are measured or declared",
        "calibration-dfm",
    ),
    (
        "mechanism:bayesian_optimization",
        "Bayesian optimization",
        "MathematicalMethod",
        "mathematics",
        "an uncertainty model chooses informative trials",
        "select the next physical or simulated design to test",
        "the surrogate uncertainty is calibrated",
        "loop-closure",
    ),
    (
        "mechanism:constraint_programming",
        "Constraint programming",
        "MathematicalMethod",
        "mathematics",
        "discrete choices are filtered by explicit constraints",
        "search a catalogue and topology space without hidden defaults",
        "constraints are complete enough to reject candidates",
        "requirements",
    ),
    (
        "mechanism:compressed_sensing",
        "Compressed sensing",
        "MathematicalMethod",
        "mathematics",
        "sparse structure is reconstructed from fewer measurements",
        "reduce wiring or samples when signals are sparse",
        "sparsity and recoverability are tested",
        "vision",
    ),
    (
        "mechanism:kalman_filter",
        "Kalman filtering",
        "ControlMethod",
        "control",
        "a state estimate combines a model and noisy observations",
        "fuse cheap sensors while exposing uncertainty",
        "noise and model covariance are bounded",
        "simulation",
    ),
    (
        "mechanism:particle_filter",
        "Particle filtering",
        "ControlMethod",
        "control",
        "multiple hypotheses carry a nonlinear state estimate",
        "handle ambiguous contact or localization observations",
        "the particle budget resolves the modes of interest",
        "vision",
    ),
    (
        "mechanism:model_predictive_control",
        "Model-predictive control",
        "ControlMethod",
        "control",
        "a constrained model is repeatedly optimized over a horizon",
        "coordinate a physical action while respecting limits",
        "the model error stays within the constraint tightening",
        "locomotion",
    ),
    (
        "mechanism:impedance_control",
        "Impedance control",
        "ControlMethod",
        "control",
        "motion and force are shaped as a target mechanical impedance",
        "make contact behavior safer or more compliant",
        "contact sensing and actuator bandwidth are adequate",
        "hands",
    ),
    (
        "mechanism:admittance_control",
        "Admittance control",
        "ControlMethod",
        "control",
        "measured force is mapped to a commanded motion",
        "turn a force interaction into a bounded compliant task",
        "force bias and delay are bounded",
        "hands",
    ),
    (
        "mechanism:passivity_observer",
        "Passivity observer",
        "ControlMethod",
        "control",
        "energy flow is monitored to constrain a controller",
        "detect an unsafe energy injection before contact escalation",
        "power is observable at the relevant interfaces",
        "safety-accuracy",
    ),
    (
        "mechanism:central_pattern_generator",
        "Central pattern generator",
        "ControlMethod",
        "control",
        "phase-coupled oscillators produce repeatable rhythms",
        "seed a gait or repetitive manipulation policy",
        "entrainment and contact transitions are stable",
        "locomotion",
    ),
    (
        "mechanism:swarm_routing",
        "Swarm routing",
        "ControlMethod",
        "control",
        "local rules and traces produce a distributed route",
        "coordinate modules without a central planner",
        "local observations are sufficient",
        "balance",
    ),
    (
        "mechanism:stigmergy",
        "Stigmergic coordination",
        "BiologicalSystem",
        "biology",
        "agents coordinate through changes in a shared environment",
        "leave local state for a later operation to consume",
        "the trace persists for the required interval",
        "balance",
    ),
    (
        "mechanism:retinal_receptive_field",
        "Retinal receptive field",
        "BiologicalSystem",
        "biology",
        "local filters reduce data before global transmission",
        "preprocess tactile or visual signals at the sensor",
        "local filtering preserves the task signal",
        "vision",
    ),
    (
        "mechanism:gecko_adhesion",
        "Gecko directional adhesion",
        "BiologicalSystem",
        "biology",
        "anisotropic microstructure creates reversible attachment",
        "pattern a contact surface for grip without bulk tack",
        "contamination and peel direction are controlled",
        "hands",
    ),
    (
        "mechanism:plant_tropism",
        "Plant tropism",
        "BiologicalSystem",
        "biology",
        "growth follows a distributed environmental gradient",
        "bias a compliant structure toward a sensed condition",
        "the gradient is measurable and slow enough",
        "materials",
    ),
    (
        "mechanism:bone_remodeling",
        "Bone remodeling",
        "BiologicalSystem",
        "biology",
        "material density adapts to repeated load",
        "grade a structure according to measured duty",
        "load history predicts future use",
        "structural",
    ),
    (
        "mechanism:muscle_pennation",
        "Muscle pennation",
        "BiologicalSystem",
        "biology",
        "fiber angle trades shortening for force density",
        "orient artificial fibers or tendons to fit a compact actuator",
        "fiber friction and routing are bounded",
        "hands",
    ),
    (
        "mechanism:bird_wing_compliance",
        "Bird wing compliance",
        "BiologicalSystem",
        "biology",
        "distributed compliance changes shape under load",
        "let an aerodynamic or contact surface passively adapt",
        "the operating flow or contact regime is bounded",
        "aerial",
    ),
    (
        "mechanism:ant_colony",
        "Ant-colony local search",
        "BiologicalSystem",
        "biology",
        "many local trials reinforce useful paths",
        "explore assembly or routing alternatives with local memory",
        "the objective is stable and traces do not bias all trials",
        "balance",
    ),
    (
        "mechanism:octopus_tentacle",
        "Octopus hydrostat",
        "BiologicalSystem",
        "biology",
        "a continuous body controls shape without rigid bones",
        "design a soft or tendon-driven manipulation segment",
        "pressure, routing, and contact are measurable",
        "hands",
    ),
    (
        "mechanism:fish_lateral_line",
        "Fish lateral-line sensing",
        "BiologicalSystem",
        "biology",
        "distributed pressure sensing estimates flow around a body",
        "place sparse flow or contact sensing around a vehicle",
        "the signal-to-disturbance ratio is characterized",
        "aerial",
    ),
    (
        "mechanism:spider_silk",
        "Spider-silk hierarchical fiber",
        "BiologicalSystem",
        "biology",
        "hierarchical fibers combine strength and extensibility",
        "co-design a lightweight cable or tether",
        "fiber defects and environmental aging are bounded",
        "materials",
    ),
    (
        "mechanism:wood_grain",
        "Wood-grain anisotropy",
        "Material",
        "materials",
        "directional fibers route load and crack growth",
        "orient printed or laminated structure along dominant loads",
        "material anisotropy is measured for the process",
        "materials",
    ),
    (
        "mechanism:shape_memory_alloy",
        "Shape-memory alloy",
        "PhysicalEffect",
        "materials",
        "phase change turns temperature into recoverable strain",
        "make a compact latch or variable geometry actuator",
        "thermal time constants and fatigue are bounded",
        "actuators",
    ),
    (
        "mechanism:magnetorheological_fluid",
        "Magnetorheological fluid",
        "PhysicalEffect",
        "materials",
        "field strength changes apparent viscosity",
        "make a tunable damper or clutch",
        "temperature and settling do not erase the range",
        "materials",
    ),
    (
        "mechanism:shear_thickening",
        "Shear-thickening material",
        "PhysicalEffect",
        "materials",
        "rate-dependent viscosity absorbs fast deformation",
        "protect a mechanism while remaining compliant at low rate",
        "impact rate and aging are characterized",
        "materials",
    ),
    (
        "mechanism:dielectric_elastomer",
        "Dielectric elastomer",
        "PhysicalEffect",
        "materials",
        "electric field drives compliant polymer strain",
        "make a light distributed actuator or sensor",
        "field, dielectric failure, and lifetime are bounded",
        "actuators",
    ),
    (
        "mechanism:piezoelectric_transduction",
        "Piezoelectric transduction",
        "PhysicalEffect",
        "materials",
        "strain and charge are coupled",
        "sense distributed contact or excite a compact actuator",
        "coupling and hysteresis are measured",
        "electronics-authoring",
    ),
    (
        "mechanism:triboelectric_sensor",
        "Triboelectric sensing",
        "PhysicalEffect",
        "sensing",
        "contact electrification converts touch to charge",
        "make a self-powered sparse contact sensor",
        "humidity and repeatability are controlled",
        "hands",
    ),
    (
        "mechanism:hall_effect",
        "Hall-effect sensing",
        "PhysicalEffect",
        "sensing",
        "magnetic field reports position or current",
        "sense a sealed joint without a sliding contact",
        "magnet placement and stray fields are bounded",
        "electronics",
    ),
    (
        "mechanism:eddy_current",
        "Eddy-current sensing",
        "PhysicalEffect",
        "sensing",
        "induced currents report conductive target distance",
        "measure position or defect without contact",
        "material conductivity and temperature are bounded",
        "electronics",
    ),
    (
        "mechanism:fiber_bragg_grating",
        "Fiber Bragg grating",
        "PhysicalEffect",
        "sensing",
        "wavelength shift reports strain along a fiber",
        "multiplex strain sensing over a lightweight route",
        "spectral resolution and bend radius are adequate",
        "electronics",
    ),
    (
        "mechanism:optical_flow",
        "Optical flow",
        "ControlMethod",
        "vision",
        "image motion estimates relative translation",
        "stabilize a vehicle or hand from scene motion",
        "texture and illumination remain observable",
        "vision",
    ),
    (
        "mechanism:event_camera",
        "Event camera",
        "PhysicalEffect",
        "vision",
        "pixel changes are transmitted instead of full frames",
        "reduce sensing bandwidth for sparse motion",
        "static-force or static-scene information is handled separately",
        "vision",
    ),
    (
        "mechanism:time_of_flight",
        "Time-of-flight sensing",
        "PhysicalEffect",
        "sensing",
        "propagation delay estimates range",
        "obtain depth without dense stereo geometry",
        "surface reflectivity and timing jitter are bounded",
        "vision",
    ),
    (
        "mechanism:acoustic_emission",
        "Acoustic-emission sensing",
        "PhysicalEffect",
        "sensing",
        "released strain energy reveals damage or contact",
        "detect a failure before visible displacement",
        "sensor coupling and background noise are characterized",
        "structural",
    ),
    (
        "mechanism:ultrasonic_array",
        "Ultrasonic phased array",
        "PhysicalEffect",
        "sensing",
        "phase-controlled waves focus or localize",
        "interrogate a surface with fewer physical channels",
        "wave speed and multipath are bounded",
        "vision",
    ),
    (
        "mechanism:acoustic_metamaterial",
        "Acoustic metamaterial",
        "Material",
        "materials",
        "subwavelength geometry shapes propagation",
        "filter or focus a pressure or vibration signal",
        "the effective-medium band holds at scale",
        "materials",
    ),
    (
        "mechanism:microstructured_friction",
        "Microstructured friction surface",
        "ManufacturingProcess",
        "manufacturing",
        "texture changes friction or adhesion without bulk changes",
        "pattern contact behavior on a gripper or fixture",
        "feature size survives the process",
        "materials",
    ),
    (
        "mechanism:laser_sintering_lattice",
        "Laser-sintered lattice",
        "ManufacturingProcess",
        "manufacturing",
        "powder-bed processing creates internal cellular geometry",
        "integrate lightweight stiffness and channels",
        "minimum strut and powder removal are verified",
        "custom-geometry",
    ),
    (
        "mechanism:injection_overmold",
        "Overmolded insert",
        "ManufacturingProcess",
        "manufacturing",
        "one process bonds a rigid insert to a compliant skin",
        "make a sealed tactile or ergonomic interface",
        "bond strength and shrinkage are measured",
        "materials",
    ),
    (
        "mechanism:vacuum_forming",
        "Vacuum-formed shell",
        "ManufacturingProcess",
        "manufacturing",
        "sheet material conforms to a tool under pressure difference",
        "make a repeatable lightweight cover or duct",
        "wall thinning and flange tolerance are bounded",
        "custom-geometry",
    ),
    (
        "mechanism:lost_wax",
        "Investment casting",
        "ManufacturingProcess",
        "manufacturing",
        "a sacrificial pattern produces complex metal geometry",
        "move a complex load path from machining to casting",
        "shrinkage, porosity, and post-machining are controlled",
        "shopfloor",
    ),
    (
        "mechanism:friction_stir",
        "Friction-stir joining",
        "ManufacturingProcess",
        "manufacturing",
        "plasticized material joins without bulk melting",
        "make a low-distortion structural seam",
        "tool access and joint qualification are available",
        "shopfloor",
    ),
    (
        "mechanism:diffusion_bonding",
        "Diffusion bonding",
        "ManufacturingProcess",
        "manufacturing",
        "pressure and heat join clean surfaces over time",
        "make a sealed multilayer or channel structure",
        "surface preparation and temperature are controlled",
        "shopfloor",
    ),
    (
        "mechanism:laser_cut_kerf",
        "Kerf engineering",
        "ManufacturingProcess",
        "manufacturing",
        "a controlled cut creates a compliant or keyed feature",
        "encode assembly tolerance in a flat pattern",
        "kerf varies within a measured process window",
        "custom-geometry",
    ),
    (
        "mechanism:modular_fixture",
        "Modular fixture",
        "Geometry",
        "manufacturing",
        "reconfigurable references reduce setup-specific tooling",
        "make experiments and assembly repeatable across variants",
        "datum repeatability is measured",
        "shopfloor",
    ),
    (
        "mechanism:design_structure_matrix",
        "Design-structure matrix",
        "MathematicalMethod",
        "systems",
        "dependency structure reveals coupling and iteration order",
        "schedule a physical co-design loop around coupled decisions",
        "dependencies are captured at the right granularity",
        "assemblies",
    ),
    (
        "mechanism:dimensional_analysis",
        "Dimensional analysis",
        "MathematicalMethod",
        "mathematics",
        "units reduce a physical problem to dimensionless groups",
        "transfer a test result across scale or material",
        "the selected variables span the dominant physics",
        "engineering-method",
    ),
    (
        "mechanism:finite_difference",
        "Finite-difference stencil",
        "MathematicalMethod",
        "mathematics",
        "local differences approximate a field equation",
        "build a cheap screening model before a high-fidelity solve",
        "mesh error is bounded for the target output",
        "structural",
    ),
    (
        "mechanism:monte_carlo",
        "Monte Carlo uncertainty propagation",
        "MathematicalMethod",
        "mathematics",
        "randomized samples expose output sensitivity",
        "find a robust design under tolerance and load spread",
        "input distributions are grounded",
        "calibration-dfm",
    ),
    (
        "mechanism:graph_cut",
        "Graph cut",
        "MathematicalMethod",
        "mathematics",
        "a discrete boundary minimizes a cost under neighborhood terms",
        "segment a workspace or partition a design domain",
        "the cost function captures the interface penalty",
        "vision",
    ),
    (
        "mechanism:minimum_description_length",
        "Minimum description length",
        "MathematicalMethod",
        "mathematics",
        "a compact model is preferred when it explains observations",
        "select a mechanism hypothesis without rewarding needless complexity",
        "the data are sufficient to discriminate models",
        "loop-closure",
    ),
    (
        "mechanism:information_gain",
        "Information gain",
        "MathematicalMethod",
        "mathematics",
        "an experiment is valued by expected uncertainty reduction",
        "choose the cheapest test that separates candidate designs",
        "measurement cost and decision impact are explicit",
        "loop-closure",
    ),
    (
        "mechanism:temporal_multiplexing",
        "Temporal multiplexing",
        "Mechanism",
        "communications",
        "channels share a medium in disjoint time windows",
        "reduce wiring with scheduled sensor acquisition",
        "clock skew and settling time are bounded",
        "electronics",
    ),
    (
        "mechanism:frequency_multiplexing",
        "Frequency multiplexing",
        "Mechanism",
        "communications",
        "channels share a medium in separable spectral bands",
        "encode many low-bandwidth sensors on one route",
        "cross-talk and filter tolerances are bounded",
        "electronics",
    ),
    (
        "mechanism:local_preprocessing",
        "Local sensor preprocessing",
        "ControlMethod",
        "sensing",
        "information is reduced at the point of measurement",
        "trade local computation for less wiring and bandwidth",
        "the discarded information is not required by the task",
        "vision",
    ),
    (
        "mechanism:edge_triggered_logging",
        "Edge-triggered logging",
        "ControlMethod",
        "sensing",
        "only state changes generate records",
        "capture rare contact or fault events efficiently",
        "static state has an independent representation",
        "loop-closure",
    ),
    (
        "mechanism:redundant_modular_design",
        "Redundant modular design",
        "Geometry",
        "systems",
        "replaceable units preserve function after a local fault",
        "make a machine serviceable without redesigning the whole assembly",
        "interfaces isolate the fault modes",
        "lifecycle-explain",
    ),
)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "section"


def _doc_entries() -> list[CorpusEntry]:
    entries: list[CorpusEntry] = []
    root = docs_library_root()
    if not root.is_dir():
        return entries
    for path in sorted(root.glob("*.md")):
        heading = path.stem
        buffer: list[str] = []
        section_index = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                if buffer:
                    section_index += 1
                    title = heading
                    entries.append(
                        CorpusEntry(
                            id=f"doc:{path.stem}:{section_index}",
                            title=title,
                            text=" ".join(buffer).strip()[:1800],
                            node_type="Paper",
                            domain="franklin_documentation",
                            source_ref=f"docs/library/{path.name}#{_slug(title)}",
                            source_kind="franklin_documentation",
                            tags=[path.stem],
                        )
                    )
                    buffer = []
                heading = line.lstrip("#").strip()
            elif line.strip():
                buffer.append(line.strip())
        if buffer:
            section_index += 1
            entries.append(
                CorpusEntry(
                    id=f"doc:{path.stem}:{section_index}",
                    title=heading,
                    text=" ".join(buffer).strip()[:1800],
                    node_type="Paper",
                    domain="franklin_documentation",
                    source_ref=f"docs/library/{path.name}#{_slug(heading)}",
                    source_kind="franklin_documentation",
                    tags=[path.stem],
                )
            )
    return entries


def _registry_entries() -> list[CorpusEntry]:
    return [
        CorpusEntry(
            id=identifier,
            title=title,
            text=f"{shared}. Transfer mechanism: {transfer}.",
            node_type=node_type,
            domain=domain,
            source_ref=f"curated:creative_registry:v1#{identifier}",
            source_kind="curated_registry",
            tags=[domain, "cross_domain_transfer"],
            properties={
                "shared_structure": shared,
                "transfer_mechanism": transfer,
                "assumptions": [assumption],
                "minimum_test": (
                    f"Construct a minimal simulation or bench test for {title} "
                    f"and measure whether {transfer.lower()} holds."
                ),
                "testability": 0.62,
                "utility": 0.55,
                "complexity": 0.52,
                "manufacturability": 0.68,
                "technology_readiness": 0.35,
            },
        )
        for identifier, title, node_type, domain, shared, transfer, assumption, _source in _ROWS
    ]


def _catalogue_entries() -> list[CorpusEntry]:
    """Add grounded component records without treating them as design ideas."""

    from .hardware.grounded_catalogue import load_grounded_components

    root = str(docs_library_root().parents[1])
    entries: list[CorpusEntry] = []
    for record in load_grounded_components(root):
        identifier = str(record.get("component_id") or record.get("id") or "")
        if not identifier:
            continue
        label = str(record.get("part_number") or identifier)
        entries.append(
            CorpusEntry(
                id=f"catalogue:{identifier}",
                title=label,
                text=(
                    f"Grounded Franklin component {identifier}; kind "
                    f"{record.get('kind') or 'unspecified'}; manufacturer "
                    f"{record.get('manufacturer') or 'unspecified'}."
                ),
                node_type="Component",
                domain="engineering_components",
                source_ref=str(record.get("record_path") or identifier),
                source_kind="franklin_catalogue",
                properties={
                    "component_id": identifier,
                    "kind": record.get("kind"),
                    "manufacturer": record.get("manufacturer"),
                    "part_number": record.get("part_number"),
                    "status": record.get("status"),
                    "performance": record.get("performance") or {},
                },
            )
        )
    return entries


@lru_cache(maxsize=1)
def curated_corpus() -> tuple[CorpusEntry, ...]:
    """Return the deterministic local corpus and grounded catalogue context."""

    entries = _doc_entries() + _registry_entries() + _catalogue_entries()
    unique: dict[str, CorpusEntry] = {entry.id: entry for entry in entries}
    return tuple(unique[key] for key in sorted(unique))


def clear_curated_corpus_cache() -> None:
    _doc_entries.cache_clear() if hasattr(_doc_entries, "cache_clear") else None
    curated_corpus.cache_clear()


def corpus_summary() -> dict[str, Any]:
    entries = curated_corpus()
    by_kind: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for entry in entries:
        by_kind[entry.source_kind] = by_kind.get(entry.source_kind, 0) + 1
        by_type[entry.node_type] = by_type.get(entry.node_type, 0) + 1
    return {
        "schema": "franklin.creative_corpus.v1",
        "entries": len(entries),
        "by_kind": by_kind,
        "by_type": by_type,
        "evidence_class": "declared",
        "note": (
            "Documentation and registry entries are curated declared context; "
            "they are not promoted evidence or literature claims."
        ),
    }


__all__ = ["CorpusEntry", "corpus_summary", "curated_corpus", "clear_curated_corpus_cache"]
