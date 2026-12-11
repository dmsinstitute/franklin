"""Honesty inventory: PhysIDE versus designing a robot end-to-end.

Franklin is a Physical IDE for shop-scale articulated machines. A practicing
engineer designing a robot (CONOPS → released CAD/PCB/software → shop → lab →
certified plant) still needs specialist tools Franklin does not replace.

This module is the typed form of that verdict. Missing stays missing. Estimated
modules stay estimated. Intentionally refused capabilities stay refused.
``physical_validation`` is always false. End-to-end sufficiency cannot be set
true — that claim is a known failure, not a configuration flag.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_ID = "franklin.robot_design_sufficiency.v1"

GapClass = Literal["absent", "named_missing", "present_not_dor", "refused"]

DOMAINS: tuple[tuple[str, str], ...] = (
    ("systems", "Systems engineering and product lifecycle"),
    ("cad", "Mechanical CAD"),
    ("catalogue", "Catalogue, sourcing, and detailed components"),
    ("structure", "Structure, materials, thermofluids"),
    ("mechanisms", "Mechanisms, kinematics, dynamics"),
    ("actuation", "Actuation and powertrain"),
    ("electronics", "Electronics"),
    ("sensing", "Sensing, perception, calibration"),
    ("controls", "Controls, software, middleware"),
    ("safety", "Safety and compliance"),
    ("manufacturing", "Manufacturing, quality, shop floor"),
    ("simulation", "Simulation completeness"),
    ("studio", "Human engineer UX (Studio)"),
    ("knowledge", "Knowledge, citations, datasheets"),
    ("refused", "Intentionally not missing"),
)

DOMAIN_TITLES: dict[str, str] = dict(DOMAINS)

#: Registry ids the inventory treats as named open-stack gaps.
NAMED_MISSING_ADAPTER_IDS: tuple[str, ...] = (
    "capella_architecture",
    "freecad_cad",
    "salome_mesh",
    "code_aster_structural",
    "openfoam_cfd",
    "su2_cfd",
    "moose_multiphysics",
    "elmer_multiphysics",
    "openmodelica",
    "openmdao",
    "project_chrono",
    "kicad_pcb",
    "ros2_gazebo",
    "freecad_cam",
)

_VERDICT = (
    "PhysIDE is not sufficient as the environment a practicing engineer would "
    "use to design a robot end-to-end. It is sufficient as a local Physical IDE "
    "for shop-scale articulated machines: catalogue parts, port mates, typed "
    "requirements, MuJoCo on the authored assembly, evidence hashes, and "
    "fab_ready software gates."
)

_BOTTOM_LINE = (
    "You can author and judge a shop-scale articulated machine in PhysIDE; "
    "you cannot take a robot from requirement to released CAD, PCB, firmware, "
    "factory, and certified plant without leaving PhysIDE for almost every "
    "specialist tool, and PhysIDE cannot yet consume those tools' results "
    "except as hashed external evidence."
)


class RobotDesignGap(BaseModel):
    """One missing or insufficient capability versus end-to-end robot design."""

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: str
    title: str
    gap_class: GapClass
    missing: str
    what_exists: str = ""
    adapter_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _domain_known(self) -> RobotDesignGap:
        if self.domain not in DOMAIN_TITLES:
            raise ValueError(f"unknown domain {self.domain!r}")
        return self


class RobotDesignSufficiencyReport(BaseModel):
    """Hashed honesty report. End-to-end sufficiency is frozen false."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    sufficient_for_end_to_end_robot_design: bool
    sufficient_for_shop_scale_physical_ide: bool
    hosted_physide_sufficient: bool
    physical_validation: bool
    fidelity: str
    verdict: str
    bottom_line: str
    how_to_read: dict[str, str]
    domain_titles: dict[str, str]
    counts: dict[str, Any]
    named_missing_adapters: list[dict[str, Any]]
    adapter_cross_check: dict[str, Any]
    items: list[RobotDesignGap]
    digest_sha256: str = ""

    @model_validator(mode="after")
    def _honesty_locks(self) -> RobotDesignSufficiencyReport:
        if self.sufficient_for_end_to_end_robot_design:
            raise ValueError(
                "end_to_end robot-design sufficiency cannot be true; "
                "PhysIDE is a shop-scale Physical IDE, not a complete robot "
                "design stack"
            )
        if self.physical_validation:
            raise ValueError(
                "robot_design_sufficiency cannot claim physical_validation=True"
            )
        if self.hosted_physide_sufficient:
            raise ValueError(
                "hosted PhysIDE is a capacity-capped demo; it is not sufficient "
                "for robot design work"
            )
        if self.fidelity not in {"declared", "estimated", "missing"}:
            raise ValueError("sufficiency inventory fidelity must stay declared")
        return self


def _item(
    item_id: str,
    domain: str,
    title: str,
    gap_class: GapClass,
    missing: str,
    *,
    what_exists: str = "",
    adapter_ids: list[str] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": item_id,
        "domain": domain,
        "title": title,
        "gap_class": gap_class,
        "missing": missing,
        "what_exists": what_exists,
        "adapter_ids": list(adapter_ids or []),
        "notes": notes,
    }


#: Source-of-truth inventory. Adding a capability here does not implement it.
_GAP_ROWS: tuple[dict[str, Any], ...] = (
    # --- systems ---
    _item(
        "sys-conops",
        "systems",
        "CONOPS / stakeholder / operational environment",
        "present_not_dor",
        "NASA-class CONOPS, stakeholder expectations DB, and a living operational environment that drives every requirement.",
        what_exists="systems_engineering.Conops hashed records (stakeholders, use cases, declared environment). Not a SEMP.",
    ),
    _item(
        "sys-req-mgmt",
        "systems",
        "Requirements management database",
        "present_not_dor",
        "Allocation, derivation, verification methods, qualification vs "
        "acceptance, DOORS/JAMA-class traceability.",
        what_exists="requirements.py typed contracts; unevaluated is not a pass.",
    ),
    _item(
        "sys-mbse",
        "systems",
        "Architecture MBSE (Capella / SysML / ICD)",
        "named_missing",
        "Capella/Arcadia, SysML, functional vs physical architecture, "
        "interface-control documents.",
        what_exists="Typed system graph projection of the live assembly.",
        adapter_ids=["capella_architecture"],
    ),
    _item(
        "sys-trades",
        "systems",
        "Engineer-facing trade matrix",
        "present_not_dor",
        "Cost/mass/risk/schedule trades that keep solved constraints while "
        "swapping unresolved parts.",
        what_exists="trade_matrix.compare_trade on mass/envelope/requirement ids; cost and schedule refused.",
    ),
    _item(
        "sys-mdo",
        "systems",
        "Multidisciplinary design optimization",
        "named_missing",
        "OpenMDAO-class MDO across disciplines.",
        adapter_ids=["openmdao"],
    ),
    _item(
        "sys-cm",
        "systems",
        "Product configuration management",
        "present_not_dor",
        "Effectivity, serial numbers, as-designed vs as-built vs as-maintained.",
        what_exists="product_cm hashed as-designed/as-built/effectivity records; as-built requires evidence hash. Not a PDM vault.",
    ),
    _item(
        "sys-eco",
        "systems",
        "Change control (ECO/ECN)",
        "present_not_dor",
        "Redlines, approval workflow, affected-item explosion in a vault.",
        what_exists="Hashed ECO records with affected instances and scene digests; DocumentDiff. Not a PDM approval loop.",
    ),
    _item(
        "sys-vv-plan",
        "systems",
        "Verification and validation plan",
        "present_not_dor",
        "Test plans, facilities, instrumentation, pass/fail criteria tied to "
        "each requirement.",
        what_exists="check_requirements; hashed VvPlan items (passed/failed require evidence_sha256); system_specification verification matrix rows.",
        notes="check_requirements is not a V&V plan.",
    ),
    _item(
        "sys-physval-loop",
        "systems",
        "Lab loop that can close physical_validation",
        "present_not_dor",
        "Fixtures, metrology, dyno, EMC, soak, then a seal into the design-of-record.",
        what_exists="physical_validation field exists so it can stay false; software HIL protocol.",
    ),
    _item(
        "sys-ils",
        "systems",
        "Operations / sustainment / ILS",
        "present_not_dor",
        "CMMS, spares, obsolescence as a working process.",
        what_exists="lifecycle.py Archard / obsolescence / service-access screens.",
    ),
    _item(
        "sys-cost",
        "systems",
        "Cost, schedule, make/buy",
        "refused",
        "NRE vs COGS, staffing, purchasing. Invariant 8 forbids purchasing.",
        what_exists="Shopping designations; Transact stops at a hashed requisition.",
    ),
    _item(
        "sys-regulatory",
        "systems",
        "Regulatory dossier",
        "present_not_dor",
        "CE/UKCA, FCC/ISED, UL/IEC 61010 or 60335, machinery directive, living ISO 12100 file.",
        what_exists="regulatory.RegulatoryDossier checklist; certified locked false.",
    ),
    # --- cad ---
    _item(
        "cad-mates",
        "cad",
        "General variational mate solver",
        "present_not_dor",
        "Coincident/concentric/tangent/offset/angle with DOF browser and named conflicts.",
        what_exists="Port mates fixed/prismatic/revolute; lite parallel_z/distance_xy constraints; non_converged/overconstrained named with conflict ids.",
        notes="Lite solver is not a general variational CAD kernel.",
    ),
    _item(
        "cad-tree-ui",
        "cad",
        "Nested product-tree UI",
        "present_not_dor",
        "Subassemblies, flexible/rigid, in-context edit, multi-level browser.",
        what_exists="enter_subassembly / exit_subassembly; assembly_tree JSON; Studio instance list indents by mate parent.",
    ),
    _item(
        "cad-configs",
        "cad",
        "CAD configurations / design tables",
        "present_not_dor",
        "Part families, display states, Excel-class design tables.",
        what_exists="Named CadConfiguration: feature suppress + joint poses. hold_configuration is still a dynamics pose.",
    ),
    _item(
        "cad-features-ux",
        "cad",
        "Feature reorder, suppress, edge-picked fillets",
        "present_not_dor",
        "History tree like Fusion/SW; fillets on selected edges.",
        what_exists="Feature tree pad/pocket/hole/revolve/fillet/chamfer/shell/rib/draft/loft; reorder/suppress; fillets on direction-selected edges.",
    ),
    _item(
        "cad-sketcher",
        "cad",
        "Production sketcher",
        "present_not_dor",
        "Constraint drag handles, fully-constrained status, construction geometry, splines, 3D sketches, patterns, mirrors, dimension equations.",
        what_exists="Constrained points/lines/arcs with coincident H/V distance parallel perpendicular.",
    ),
    _item(
        "cad-sheetmetal",
        "cad",
        "Sheet metal",
        "present_not_dor",
        "Unfold, K-factor, bend tables, corner reliefs.",
        what_exists="sheet_metal unfold of one brake bend or an open box; K-factor required; corner reliefs missing.",
    ),
    _item(
        "cad-weldments",
        "cad",
        "Weldments with end treatments",
        "present_not_dor",
        "Structural-member cut lists with end treatments beyond T-slot stock.",
        what_exists="T-slot / tube / channel / I-beam cut lists.",
    ),
    _item(
        "cad-surfacing",
        "cad",
        "Class-A surfacing",
        "present_not_dor",
        "Patches, G2 continuity, product skins.",
        what_exists="Mechanism dress estimated constructive shells; lofts.",
    ),
    _item(
        "cad-patterns",
        "cad",
        "Patterns, mirrors, derived parts, skeletons",
        "present_not_dor",
        "Linear/circular patterns, mirrors, master sketches, top-down skeletons.",
        what_exists="instance_patterns linear/circular world copies. Not feature patterns, mirrors, or skeletons.",
    ),
    _item(
        "cad-large-assy",
        "cad",
        "Large-assembly modes",
        "present_not_dor",
        "Lightweight/resolved, SpeedPak-class envelopes.",
        what_exists="Progressive FSC1 display transport; not CAD LOD/configurations.",
    ),
    _item(
        "cad-measure",
        "cad",
        "Face/edge/vertex measure and persistent dimensions",
        "present_not_dor",
        "Inspector-grade geometric queries.",
        what_exists="geometry_measure AABB faces/edges/vertices and pair clearance. Not B-rep.",
    ),
    _item(
        "cad-drawings",
        "cad",
        "Released drawing views",
        "present_not_dor",
        "Section/detail/auxiliary views, hidden-line removal, hatch.",
        what_exists="drawing.py bounding-profile third-angle SVG GA plus AABB SECTION-A hatch. No HLR/detail/auxiliary.",
    ),
    _item(
        "cad-explode",
        "cad",
        "Exploded views and ballooned BOM",
        "present_not_dor",
        "Ballooned drawing views and illustrated work instructions.",
        what_exists="exploded_transforms preview; ballooned_explode SVG numbers. Not illustrated work instructions.",
    ),
    _item(
        "cad-import",
        "cad",
        "Editable B-rep import beyond STEP AABB",
        "present_not_dor",
        "IGES, Parasolid, SolidWorks/Inventor native, 3MF as editable B-rep.",
        what_exists="STEP import; collision of imports is estimated AABB.",
    ),
    _item(
        "cad-dxf-in",
        "cad",
        "DXF import",
        "present_not_dor",
        "DXF as editable 3D B-rep / kerf-aware CAM source.",
        what_exists="DXF import pads LINE/LWPOLYLINE/CIRCLE into a thin custom part; DXF export of estimated XY footprints.",
    ),
    _item(
        "cad-xcaf-kerf",
        "cad",
        "XCAF product structure and kerf-aware CAM",
        "present_not_dor",
        "XCAF on STEP export; kerf-aware toolpaths.",
        what_exists="DXF optional kerf_m radial inset (estimated). XCAF and CAM toolpaths remain missing.",
        notes="Named incomplete in NEXT_TASKS.",
    ),
    _item(
        "cad-freecad",
        "cad",
        "FreeCAD parametric CAD adapter",
        "named_missing",
        "Bound FreeCAD backend.",
        what_exists="Analytic CAD plus optional CadQuery/OpenCascade (partial).",
        adapter_ids=["freecad_cad"],
    ),
    _item(
        "cad-multitab",
        "cad",
        "Multi-tab / multi-document Studio",
        "present_not_dor",
        "Several live editors.",
        what_exists="Project / ProjectSession group documents; one live editor at a time.",
    ),
    _item(
        "cad-pdm",
        "cad",
        "PDM / PLM vault",
        "absent",
        "Check-in/out, vault, simultaneous edit, revision balloons.",
        what_exists="Git-friendly hashed JSON under designs/.",
    ),
    _item(
        "cad-collab",
        "cad",
        "Live multi-user CAD collaboration",
        "absent",
        "Onshape-class simultaneous assembly edit.",
        what_exists="Cookie-scoped EditSession isolation.",
    ),
    # --- catalogue ---
    _item(
        "cat-vendor",
        "catalogue",
        "Vendor, price, lead time, stock, NRND/EOL",
        "refused",
        "Sourcing as a cart. Intentionally absent; invariant 8.",
        what_exists="Designations citing standards or de-facto footprints.",
    ),
    _item(
        "cat-sku-hash",
        "catalogue",
        "Orderable SKUs with datasheet hashes",
        "present_not_dor",
        "Envelopes grounded to manufacturer SKUs plus hashed datasheets.",
        what_exists="Encoder/FT sensors are geometry-only (capability_status=missing).",
    ),
    _item(
        "cat-cameras",
        "catalogue",
        "Cameras, LiDAR, radar, audio, lighting, lenses",
        "present_not_dor",
        "Optical/sensor performance models and hashed datasheets.",
        what_exists="camera_module / lidar_module envelopes; FOV/MTF/range stay capability_status=missing.",
    ),
    _item(
        "cat-gearbox-plant",
        "catalogue",
        "Gearboxes as first-class plant mechanisms",
        "present_not_dor",
        "Backlash, lost motion, hysteresis, torque ripple, bearing stacks, oil/grease, seals in sim.",
        what_exists="Strain-wave / planetary catalogue rows; gearbox_plant card; accuracy consumes backlash_arcmin. MuJoCo dead-band missing.",
    ),
    _item(
        "cat-brakes",
        "catalogue",
        "Brakes, clutches, torque limiters",
        "present_not_dor",
        "Holding/safety devices with measured torque evidence.",
        what_exists="holding_brake envelope; holding_torque_nm stays missing.",
    ),
    _item(
        "cat-carriers",
        "catalogue",
        "Cable carriers, drag chains, slip rings, bellows",
        "present_not_dor",
        "Cable management hardware with IP labyrinths and slip-ring articles.",
        what_exists="cable_carrier section envelopes; inner bend radius missing.",
    ),
    _item(
        "cat-seals",
        "catalogue",
        "Seals, O-rings, glands, IP/NEMA enclosures",
        "present_not_dor",
        "Enclosure and shaft-seal design with IP evidence.",
        what_exists="ISO 3601 O-ring envelopes; squeeze/IP stay missing.",
    ),
    _item(
        "cat-harness-3d",
        "catalogue",
        "3D routed harness with flex life",
        "present_not_dor",
        "Bend radius, clip points, service loops, flex-life, harness stiffness.",
        what_exists="Point-to-point harness lengths; stored HarnessRoute polylines; screen_harness_bends; flex life missing.",
    ),
    _item(
        "cat-pinouts",
        "catalogue",
        "Connector pinouts, backshells, strain relief",
        "present_not_dor",
        "Full connector articles, not only current ratings.",
        what_exists="harness.PinMap plus screen_pinout_completeness; backshells/strain relief missing.",
    ),
    _item(
        "cat-fluid-power",
        "catalogue",
        "Pneumatic/hydraulic systems",
        "present_not_dor",
        "Valves, manifolds, FRL, hose sizing, leakage, accumulators, circuit diagrams.",
        what_exists="Cylinder catalogue rows; energy_closing.FluidCircuit named components. Leak model missing.",
    ),
    _item(
        "cat-battery-bms",
        "catalogue",
        "Electrochemical battery + BMS + abuse",
        "present_not_dor",
        "Cell chemistry, BMS, thermal-runaway screens.",
        what_exists="Cells and pack energy arithmetic; BatteryAbuse UN 38.3-style checklist. Thermal-runaway missing.",
    ),
    _item(
        "cat-process-join",
        "catalogue",
        "Adhesives, threadlocker, press fits, WPS/PQR",
        "present_not_dor",
        "Joining as process specifications.",
        what_exists="joining.JoiningSpec records; passed requires evidence hash; WPS/PQR locked missing.",
    ),
    _item(
        "cat-machined-detail",
        "catalogue",
        "Machined housing detail",
        "present_not_dor",
        "Bearing seats, O-ring grooves, thread depth, reliefs, datums.",
        what_exists="Lofted mechanism dress; custom feature trees without those features as first-class.",
    ),
    # --- structure ---
    _item(
        "str-certified-fea",
        "structure",
        "Certified / arbitrary-solid FEA",
        "named_missing",
        "Code_Aster; Gmsh/SALOME meshing; arbitrary solids on CalculiX/scikit-fem.",
        what_exists="Voxel tet FEA estimated; CalculiX and scikit-fem Hex2 partial on rectangular members only.",
        adapter_ids=[
            "code_aster_structural",
            "scikit_fem_structural",
            "salome_mesh",
            "franklin_solid_fea",
            "calculix_structural",
        ],
        notes="Named-missing ids are Code_Aster and SALOME. scikit-fem/CalculiX/voxel are partial prismatic or estimated.",
    ),
    _item(
        "str-mesh-quality",
        "structure",
        "Mesh quality, convergence, independence",
        "present_not_dor",
        "Tet/hex quality metrics and mesh-independence studies on real geometry.",
        what_exists="hex_tensor_quality plus two-mesh Hex2 deflection delta on rectangular members. Arbitrary solids missing.",
    ),
    _item(
        "str-modal-test",
        "structure",
        "Modal of real geometry with test damping",
        "present_not_dor",
        "Identified modes from hardware.",
        what_exists="first_mode_min_hz reads attached modal evidence; undamped frame modal.",
    ),
    _item(
        "str-local-buckling",
        "structure",
        "Local plate/shell buckling",
        "present_not_dor",
        "Local buckling of plates and shells.",
        what_exists="Member buckling screens; plate_buckling_stress closed-form simply-supported plate. Frame FEA still excludes local shell buckling.",
    ),
    _item(
        "str-nonlinear",
        "structure",
        "Nonlinear contact, pretension, plasticity",
        "absent",
        "Large deflection, contact, bolt pretension, plasticity.",
    ),
    _item(
        "str-notch-fatigue",
        "structure",
        "Notch fatigue on a conforming mesh",
        "present_not_dor",
        "Fatigue at notches with a real mesh.",
        what_exists="Rainflow/Miner handbook screen; fea_solid tells you to use a real mesher.",
    ),
    _item(
        "str-fracture",
        "structure",
        "Fracture / crack growth / damage tolerance",
        "absent",
        "Damage-tolerance analysis.",
    ),
    _item(
        "str-composites",
        "structure",
        "Composites, sandwiches, print anisotropy",
        "present_not_dor",
        "Layups and 3D-print anisotropy as structure.",
        what_exists="PrintAnisotropy declared E_x/E_y/E_z records; measured needs a hash. Layup FEA missing.",
        notes="topology_thin names printed anisotropy as unmodelled in voxel SIMP.",
    ),
    _item(
        "str-thermal-struct",
        "structure",
        "Thermal-structural paths",
        "present_not_dor",
        "Housing paths, potting, ambient, solar, duty transients below motor tau.",
        what_exists="Lumped motor I²R; ThermalPath winding-housing-ambient Rth records. No iron loss, no forced convection, no CFD.",
    ),
    _item(
        "str-cfd",
        "structure",
        "CFD / aero / hydro",
        "named_missing",
        "OpenFOAM, SU2; cooling ducts, propeller wash, sealed-box temperature, underwater.",
        adapter_ids=["openfoam_cfd", "su2_cfd"],
    ),
    _item(
        "str-multiphysics",
        "structure",
        "Coupled multiphysics",
        "named_missing",
        "MOOSE, Elmer.",
        adapter_ids=["moose_multiphysics", "elmer_multiphysics"],
    ),
    _item(
        "str-nvh",
        "structure",
        "NVH beyond a screen",
        "present_not_dor",
        "Acoustic / vibration design-of-record.",
        what_exists="vibro_acoustics screen.",
    ),
    _item(
        "str-materials-db",
        "structure",
        "Temperature-dependent materials database",
        "present_not_dor",
        "Heat treat, coatings, corrosion, galvanic, outgassing, UL 94.",
        what_exists="MaterialTemperatureTable E(T) points; coatings/galvanic/UL 94 locked missing.",
    ),
    _item(
        "str-simp",
        "structure",
        "SIMP / lattice topology optimization",
        "present_not_dor",
        "True topology optimization.",
        what_exists="thin_unloaded_material cuts lightly loaded voxels into boxes.",
    ),
    # --- mechanisms ---
    _item(
        "mec-closed-dyn",
        "mechanisms",
        "Closed-chain dynamics",
        "present_not_dor",
        "Delta, Stewart, five-bar dynamics.",
        what_exists="Kinematic loop-closure residual; MuJoCo still simulates the spanning tree.",
    ),
    _item(
        "mec-transmission-contact",
        "mechanisms",
        "Transmission contacts as physics",
        "present_not_dor",
        "Nut-on-screw and gear mesh contact.",
        what_exists="allow_contact exclusions.",
    ),
    _item(
        "mec-continuous-path",
        "mechanisms",
        "Continuous collision-free path proof",
        "present_not_dor",
        "Continuous clearance, not samples.",
        what_exists="Discrete mass-matrix geodesic sampled in MuJoCo.",
    ),
    _item(
        "mec-nullspace",
        "mechanisms",
        "Redundancy resolution / null-space IK",
        "present_not_dor",
        "7-DoF null-space objectives and joint-limit costs.",
        what_exists="solve_ik preferred_joints null-space projection when joints exceed task DoF. Not a full 7-DoF cost stack.",
    ),
    _item(
        "mec-identified-flex",
        "mechanisms",
        "Identified joint stiffness and structural flex in the plant",
        "present_not_dor",
        "Hardware-identified Coulomb/viscous and flex in sim.",
        what_exists="PlantIdentification plus screen_identified_flex; values are not injected into MuJoCo.",
    ),
    _item(
        "mec-lost-motion",
        "mechanisms",
        "Backlash, windup, cable stretch in accuracy",
        "present_not_dor",
        "Simulated error sources that hit tool accuracy.",
        what_exists="accuracy.py computed budgets; backlash figures on some catalogue rows.",
    ),
    _item(
        "mec-soft-contact",
        "mechanisms",
        "Soft contacts and tendon-to-pad force",
        "present_not_dor",
        "Deformable fingertips, tendon transmission.",
        what_exists="Quasi-static declared grasp screen.",
    ),
    _item(
        "mec-chrono",
        "mechanisms",
        "Vehicle / terrain dynamics",
        "named_missing",
        "Project Chrono; wheeled odometry, suspension, tires.",
        adapter_ids=["project_chrono"],
    ),
    _item(
        "mec-modelica",
        "mechanisms",
        "Acausal multi-domain plants",
        "named_missing",
        "OpenModelica.",
        adapter_ids=["openmodelica"],
    ),
    _item(
        "mec-friction-cal",
        "mechanisms",
        "Calibrated contact friction",
        "present_not_dor",
        "Calibration as the default, not an evidence exception.",
        what_exists="contact_dynamics requires calibration evidence and does not invent it.",
    ),
    _item(
        "mec-gait-cert",
        "mechanisms",
        "Whole-body torque policy and gait certificate",
        "present_not_dor",
        "locomotion_qualified hardware gait.",
        what_exists="WBC/ZMP/locomotion_sim/gait_mpc estimated research surfaces.",
    ),
    _item(
        "mec-freestanding-product",
        "mechanisms",
        "Free-standing multi-limb as a product",
        "present_not_dor",
        "A catalogue-complete walking machine with nets, fasteners, FEA, gait.",
        what_exists="LYNX cannot meet Spot-class payload; COBBLE has no nets/FEA; welded hold is not a gait.",
    ),
    # --- actuation ---
    _item(
        "act-dyno",
        "actuation",
        "Measured motor pull-out / dyno curves",
        "present_not_dor",
        "Hardware torque-speed.",
        what_exists="Declared torque-speed curves; inverse-dynamics effort from sim.",
    ),
    _item(
        "act-thermal-cfd",
        "actuation",
        "Thermal limits coupled to housing CFD/FEA",
        "absent",
        "Continuous rating from the real thermal path.",
        what_exists="Lumped winding rise.",
    ),
    _item(
        "act-resonance-bw",
        "actuation",
        "Resonance / control bandwidth from identified modes",
        "present_not_dor",
        "Bandwidth bounds from hardware modes.",
        what_exists="screen_control_bandwidth = f_mode * caller fraction; in_controller/in_sim stay false. Fraction is required (no silent 0.1). Hardware identification stays missing unless plant first_mode_hz is measured.",
    ),
    _item(
        "act-drive-electronics",
        "actuation",
        "Drive electronics (FOC, PWM, STO hardware)",
        "present_not_dor",
        "Current loops, regen, DC bus, STO circuit design.",
        what_exists="functional_safety PL inputs; franklin_ctrl protocol co-model.",
    ),
    _item(
        "act-gearhead-select",
        "actuation",
        "Vendor gearhead selection closed on duty",
        "present_not_dor",
        "Output bearing life, tilt moment, speed limits from vendor catalogues.",
        what_exists="Grounded drive pick from loads in codesign; no vendor closed catalogue.",
    ),
    _item(
        "act-tendon-geo",
        "actuation",
        "Tendon routing matching physical cables",
        "present_not_dor",
        "Shared actuators / multi-joint cables without residual.",
        what_exists="actuation_program; shared-cable residual remains.",
    ),
    _item(
        "act-fluid-control",
        "actuation",
        "Hydraulic/pneumatic actuation control and leak models",
        "present_not_dor",
        "Fluid-power control and energy/leak models.",
        what_exists="FluidCircuit plus optional steady P·Q leak power from supplied leak_rate_m3_s and supply_pressure_pa. Valve control and CFD leak fields stay missing.",
    ),
    # --- electronics ---
    _item(
        "el-kicad",
        "electronics",
        "Schematic / PCB (KiCad)",
        "named_missing",
        "Schematic capture, PCB layout, ERC/DRC.",
        what_exists="System electronics package: roles, nets, harness scaffold, power architecture.",
        adapter_ids=["kicad_pcb"],
        notes="electronics_authoring: out of scope = schematic, Gerber, auto-routed PCB, EMC, UL as legal.",
    ),
    _item(
        "el-libraries",
        "electronics",
        "Symbol / footprint libraries and stackup",
        "present_not_dor",
        "Symbols, footprints, impedance, layer stackup.",
        what_exists="BoardStackup declared layers; impedance missing unless given. Not KiCad libs.",
    ),
    _item(
        "el-gerber",
        "electronics",
        "Gerber / ODB++ / IPC-2581 / PnP / stencil",
        "absent",
        "Board fab outputs.",
    ),
    _item(
        "el-mcu",
        "electronics",
        "MCU/FPGA pin mux, clocks, boot, JTAG",
        "present_not_dor",
        "Chip-level digital design of the robot controller.",
        what_exists="PinMuxTable declared balls; clocks/boot/JTAG stay missing unless filled.",
    ),
    _item(
        "el-pdn",
        "electronics",
        "Power integrity as a board",
        "present_not_dor",
        "PDN, inrush, hot-plug, reverse polarity, board-level fusing.",
        what_exists="Power architecture ratings assuming routed geometry.",
    ),
    _item(
        "el-emc",
        "electronics",
        "EMC/EMI design and test plans",
        "present_not_dor",
        "Shielding, bonding, filters, conducted/radiated tests.",
        what_exists="EmcPlan authored items; passed requires evidence hash. Not an EMC lab.",
        notes="Electrical module: SI still not modelled.",
    ),
    _item(
        "el-highspeed",
        "electronics",
        "High-speed interfaces",
        "present_not_dor",
        "USB, Ethernet, MIPI, PCIe as designed links.",
        what_exists="HighSpeedRegister named links; BER/impedance stay missing until declared.",
    ),
    _item(
        "el-firmware-artifact",
        "electronics",
        "Firmware as a bound design artifact",
        "present_not_dor",
        "Build, flash, version, CRC bound to the electronics package on hardware.",
        what_exists="FirmwareArtifact image_sha256 bind; franklin_ctrl SystemVerilog co-model. Does not compile or flash.",
    ),
    # --- sensing ---
    _item(
        "sen-optics",
        "sensing",
        "Camera/LiDAR/depth performance models",
        "present_not_dor",
        "MTF, SNR, range, multipath, glare.",
        what_exists="declare_pinhole_optics FOV from sensor+focal; MTF/SNR stay missing. Catalogue envelopes still capability_status=missing.",
    ),
    _item(
        "sen-perception",
        "sensing",
        "Perception stack",
        "absent",
        "Detection, pose estimation, SLAM, calibration targets, extrinsics graph.",
        what_exists="Vision labeled-dataset notes; not a perception product.",
    ),
    _item(
        "sen-fusion",
        "sensing",
        "Measured sensor-fusion design object",
        "present_not_dor",
        "IMU+encoder+vision covariance that is measured.",
        what_exists="estimation.py / accuracy.py computed budgets; they do not close calibration.",
    ),
    _item(
        "sen-ft-cal",
        "sensing",
        "Calibrated force/torque channel",
        "present_not_dor",
        "FT as a calibrated sensor.",
        what_exists="Catalogue envelopes.",
    ),
    _item(
        "sen-skin",
        "sensing",
        "Tactile, proximity, safety scanners",
        "present_not_dor",
        "Skin, ISO 13855 scanner positioning.",
        what_exists="screen_scanner_reach S = v T + C with assessor-supplied terms (no shipped K/C tables). Tactile/proximity skins and scanner CAD placement stay missing.",
    ),
    _item(
        "sen-encoder-error",
        "sensing",
        "Measured encoder interpolation/eccentricity",
        "present_not_dor",
        "Encoder error in the accuracy chain as measured.",
        what_exists="accuracy.py consumes catalogue accuracy_deg as declared interpolation; eccentricity_deg if present. Measured stays missing without a hash.",
    ),
    _item(
        "sen-ident",
        "sensing",
        "Plant identification",
        "present_not_dor",
        "Inertial parameters, friction, flex identified before sim is a spec.",
        what_exists="PlantIdentification records; measured requires measurement_sha256. Unidentified stays missing.",
    ),
    # --- controls ---
    _item(
        "ctl-ros",
        "controls",
        "ROS 2 / Gazebo / MoveIt / nav2",
        "named_missing",
        "Robot runtime and sim middleware.",
        notes="Hardware deploy remains disconnected.",
        adapter_ids=["ros2_gazebo"],
    ),
    _item(
        "ctl-urdf",
        "controls",
        "URDF/xacro export of the live Studio assembly",
        "present_not_dor",
        "First-class URDF of the authored machine.",
        what_exists="MJCF compile of live assemblies; URDF export of the live mate tree (AABB collision, estimated inertia); optional xacro wrapper. Not ROS.",
    ),
    _item(
        "ctl-rt-motion",
        "controls",
        "Real-time motion controller on hardware",
        "absent",
        "Interpolator, look-ahead, jerk limits, teach pendant, hardware fault recovery.",
    ),
    _item(
        "ctl-buses",
        "controls",
        "Fieldbuses with timing",
        "present_not_dor",
        "DDS, CAN, EtherCAT, TSN as timed buses.",
        what_exists="Net names and bus addresses in the electronics package.",
    ),
    _item(
        "ctl-app-sw",
        "controls",
        "Application software on the physical robot",
        "present_not_dor",
        "Skills, behavior trees, task planning on hardware.",
        what_exists="MuJoCo block-move task loop.",
    ),
    _item(
        "ctl-learn-validate",
        "controls",
        "Path to validate learned controllers",
        "present_not_dor",
        "A validation path that is not a sim rollout claimed as validated.",
        what_exists="Correct refusal to mark learned controllers validated from sim.",
    ),
    _item(
        "ctl-deploy",
        "controls",
        "Connected robot deployment / hardware actuation",
        "refused",
        "Actuation of real hardware. Product boundary; docs/safety.md.",
        what_exists="Authorized external HIL seam requires authorization_ref + caller exchange_fn.",
        adapter_ids=["authorized_external_hil", "hardware_in_loop"],
    ),
    # --- safety ---
    _item(
        "saf-10218",
        "safety",
        "ISO 10218 / ISO/TS 15066 collaborative system",
        "present_not_dor",
        "Cell, safeguarding, validation of a cobot system.",
        what_exists="ISO/TS 15066 speed/energy bound inputs in functional_safety.py.",
    ),
    _item(
        "saf-13849-process",
        "safety",
        "ISO 13849 / IEC 62061 notified-body process",
        "present_not_dor",
        "FMEA, IEC 61508 software, validated architecture, notified body.",
        what_exists="PL category/diagnostic-coverage arithmetic; does not certify.",
    ),
    _item(
        "saf-sto-hw",
        "safety",
        "STO hardware design and proof tests",
        "present_not_dor",
        "Dual-channel e-stop wiring drawings and proof-test procedures.",
        what_exists="StoProofTest procedure records (pass needs evidence hash); wiring drawings missing. Agent cannot edit locked HDL paths.",
    ),
    _item(
        "saf-12100",
        "safety",
        "ISO 12100 risk assessment living document",
        "present_not_dor",
        "Notified-body residual-risk register, user manuals, markings.",
        what_exists="Iso12100Register hashed hazard rows; certified=false is locked.",
    ),
    _item(
        "saf-pfl-measured",
        "safety",
        "Measured collaborative power/force limiting",
        "absent",
        "PFL measured on the built machine.",
    ),
    _item(
        "saf-workflow",
        "safety",
        "Human safety-engineering workflow around locked paths",
        "present_not_dor",
        "Process around e-stop / torque-limit / collision-stop / authorization that agents cannot edit.",
        what_exists="SafetyWorkflow plus locked_safety_digest of HDL/safety sources. Invariant 9 lock remains.",
    ),
    _item(
        "saf-62443",
        "safety",
        "Robot cybersecurity (IEC 62443)",
        "present_not_dor",
        "Cybersecurity of the robot.",
        what_exists="Iec62443Register checklist; certified locked false.",
    ),
    _item(
        "saf-env-hazards",
        "safety",
        "Noise, laser, battery shipping, indoor air",
        "present_not_dor",
        "IEC 60825, UN 38.3, MAG/Li-ion shipping, noise.",
        what_exists="EnvHazardRegister checklist rows default missing.",
    ),
    # --- manufacturing ---
    _item(
        "mfg-cam",
        "manufacturing",
        "CAM / CNC",
        "named_missing",
        "FreeCAD CAM / LinuxCNC; toolpaths, feeds/speeds, fixtures, probing.",
        what_exists="Cut lists, STLs, fastener/drill schedules. fabrication.py is not a CAM system.",
        adapter_ids=["freecad_cam"],
    ),
    _item(
        "mfg-process-physics",
        "manufacturing",
        "Kerf, grain, HAZ, weld distortion",
        "present_not_dor",
        "Process physics in the cut/weld plan.",
        what_exists="DXF kerf_m estimated inset. Grain/HAZ/weld distortion remain missing.",
    ),
    _item(
        "mfg-y145",
        "manufacturing",
        "ASME Y14.5 released drawing package",
        "present_not_dor",
        "Datums, FCF on real views, ballooned characteristics.",
        what_exists="gdt.py floating-fastener arithmetic; drawings do not carry a release package.",
    ),
    _item(
        "mfg-metrology",
        "manufacturing",
        "CMM / FAI / CpK metrology plan",
        "present_not_dor",
        "Process capability, first-article, CMM programs, inspection balloons.",
        what_exists="Manufacturing CAD candidate process/inspection manifests; blocked when missing.",
    ),
    _item(
        "mfg-slicer",
        "manufacturing",
        "Slicer / print process",
        "present_not_dor",
        "Orient, supports, anisotropy, residual stress.",
        what_exists="Printability rules of thumb; not a slicer.",
    ),
    _item(
        "mfg-mes",
        "manufacturing",
        "Shop MES / executed traveler",
        "present_not_dor",
        "Executed process evidence in a shop system.",
        what_exists="Traveler fabrication gate; not a MES.",
    ),
    _item(
        "mfg-supplier-qa",
        "manufacturing",
        "Supplier quality and lot traceability",
        "present_not_dor",
        "Incoming inspection, material certs, lots.",
        what_exists="SupplierQa lot/cert checklist; passed requires evidence hash.",
    ),
    _item(
        "mfg-packaging",
        "manufacturing",
        "Packaging, crate, shock/vibe shipping tests",
        "present_not_dor",
        "Shipping design and tests.",
        what_exists="PackagingRecord crate notes; shock/vibe stay missing until hashed.",
    ),
    # --- simulation ---
    _item(
        "sim-other-engines",
        "simulation",
        "Physics engines besides MuJoCo",
        "named_missing",
        "Granular terrain, hydro, high-speed impact, vehicles (Chrono and others).",
        what_exists="Shared MuJoCoRuntime for every compiled domain.",
        adapter_ids=["project_chrono"],
    ),
    _item(
        "sim-sensors",
        "simulation",
        "Sensor simulation bound to the assembly",
        "absent",
        "Cameras, LiDAR, IMU bias instability on the same plant.",
    ),
    _item(
        "sim-calibrated-default",
        "simulation",
        "Hardware-calibrated plants as the default",
        "present_not_dor",
        "Calibrated plant before claiming a spec.",
        what_exists="Calibration is an explicit evidence gate.",
    ),
    _item(
        "sim-montecarlo",
        "simulation",
        "Statistical Monte Carlo of tolerance + friction + payload",
        "present_not_dor",
        "Statistically valid variation studies.",
        what_exists="monte_carlo_tool_pose FK scatter from joint draws. Friction and payload stay missing.",
    ),
    _item(
        "sim-hitl-operator",
        "simulation",
        "Human-in-the-loop / operator models",
        "absent",
        "Operator models.",
    ),
    _item(
        "sim-factory",
        "simulation",
        "Multi-robot cells / factory sim",
        "present_not_dor",
        "Cells, conveyors, fixtures as first-class environment.",
        what_exists="environment category so terrain does not hit the BOM; not a factory sim.",
    ),
    # --- studio ---
    _item(
        "ux-mates-manager",
        "studio",
        "Mates manager / interference browser / feature tree UX",
        "present_not_dor",
        "CAD-system chrome for mates, interference, features.",
        what_exists="Click-two-ports mate; analysis panels.",
    ),
    _item(
        "ux-schematic",
        "studio",
        "Schematic canvas in Electronics stage",
        "present_not_dor",
        "Schematic capture in Studio.",
        what_exists="Electronics stage is an analysis panel; authoring is Python/MCP.",
    ),
    _item(
        "ux-build-cam",
        "studio",
        "Build stage as CAM/MES",
        "present_not_dor",
        "Integrated CAM and traveler execution.",
        what_exists="Static HTML report pages (fab, guide, shopping, drawing).",
    ),
    _item(
        "ux-ai-multihop",
        "studio",
        "Live multi-hop design partner",
        "present_not_dor",
        "A live MCP agent loop in Studio.",
        what_exists="One-shot staged Propose with AABB geometry judge; never evidence.",
    ),
    _item(
        "ux-handoff",
        "studio",
        "ROS / KiCad / FEA handoff buttons",
        "present_not_dor",
        "First-class Studio actions those tools consume as design-of-record.",
        what_exists="STEP/STL/DXF/MJCF/URDF/xacro wrapper; hashed external_fea attach; skfem/CalculiX prismatic members.",
    ),
    _item(
        "ux-samples",
        "studio",
        "Product-robot samples",
        "present_not_dor",
        "6–7 DoF industrial arm with cable routing and a released gearbox.",
        what_exists="T-slot proofs: robot-arm, linear-axis, furniture; LYNX/COBBLE research documents.",
    ),
    # --- knowledge ---
    _item(
        "know-handbook",
        "knowledge",
        "Licensed handbook retrieval with assumptions",
        "present_not_dor",
        "Equation plus stated assumptions on every computed result.",
        what_exists="Citation campaign and local corpus search; FEL concepts still lack a citation field.",
        notes="AGENTS.md: retrieve; do not memorise. Until retrieval lands, handbook values stay declared.",
    ),
    _item(
        "know-datasheets",
        "knowledge",
        "Hashed manufacturer datasheets (STEP+PDF+curves)",
        "present_not_dor",
        "Current datasheets as hashed attachments.",
        what_exists="Envelopes and standard designations.",
    ),
    _item(
        "know-auto-declared",
        "knowledge",
        "Automatic declared-because-not-computed stamp",
        "present_not_dor",
        "Every number Franklin did not compute stamped declared without author action.",
        what_exists="Fidelity tags; authors must still attach provenance.",
    ),
    # --- refused (product law) ---
    _item(
        "ref-purchase",
        "refused",
        "Purchasing / checkout / carts",
        "refused",
        "Do not add. Invariant 8.",
    ),
    _item(
        "ref-unrestricted-fab",
        "refused",
        "Unrestricted fabrication and hazardous bio/chem",
        "refused",
        "Do not add. Invariant 8.",
    ),
    _item(
        "ref-weapons",
        "refused",
        "Weapon, targeting, autonomous engagement",
        "refused",
        "Do not add. Invariant 8.",
    ),
    _item(
        "ref-safety-paths",
        "refused",
        "Agent edits to e-stop / torque-limit / collision-stop / authorization",
        "refused",
        "Do not add. Invariant 9.",
    ),
    _item(
        "ref-sim-as-physval",
        "refused",
        "Claiming sim or fab_ready as physical validation",
        "refused",
        "Do not add. Honesty rule.",
    ),
    _item(
        "ref-voxel-certified",
        "refused",
        "Claiming voxel FEA or MuJoCo as certified analysis",
        "refused",
        "Do not add. Honesty rule.",
    ),
    _item(
        "ref-cloud-cad",
        "refused",
        "Paid cloud CAD replacing the local kernel",
        "refused",
        "Hosted PhysIDE is a limited demo.",
    ),
)


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def inventory_items() -> list[RobotDesignGap]:
    """Validated gap rows. Duplicate ids are a defect."""

    seen: set[str] = set()
    items: list[RobotDesignGap] = []
    for row in _GAP_ROWS:
        item = RobotDesignGap.model_validate(row)
        if item.id in seen:
            raise ValueError(f"duplicate gap id {item.id!r}")
        seen.add(item.id)
        items.append(item)
    return items


def robot_design_sufficiency_schema() -> dict[str, Any]:
    """Orientation schema for agents. Not a claim that the stack is complete."""

    return {
        "schema": SCHEMA_ID,
        "sufficient_for_end_to_end_robot_design": False,
        "physical_validation": False,
        "gap_classes": {
            "absent": "Not in the product.",
            "named_missing": "Declared in adapters/registry.py as missing/unbound.",
            "present_not_dor": (
                "A module exists at estimated/declared/envelope fidelity; "
                "an engineer still needs another tool as design-of-record."
            ),
            "refused": "Intentionally out of scope (invariants).",
        },
        "domains": [{"id": key, "title": title} for key, title in DOMAINS],
        "named_missing_adapter_ids": list(NAMED_MISSING_ADAPTER_IDS),
        "tools": {
            "mcp": [
                "get_robot_design_sufficiency_schema",
                "get_robot_design_sufficiency",
            ],
            "cli": "python3 -m physical_agent robot-design-sufficiency",
        },
        "note": _VERDICT,
    }


def _adapter_cross_check(items: list[RobotDesignGap]) -> dict[str, Any]:
    """Every named-missing adapter id must exist in the registry as missing."""

    from physical_agent.adapters.registry import (
        get_adapter_capability,
        list_adapter_capabilities,
    )

    cited: set[str] = set()
    issues: list[str] = []
    named_rows: list[dict[str, Any]] = []
    for adapter_id in NAMED_MISSING_ADAPTER_IDS:
        cap = get_adapter_capability(adapter_id)
        if cap is None:
            issues.append(f"named adapter {adapter_id} is not in the registry")
            continue
        payload = cap.as_dict()
        named_rows.append(
            {
                "id": adapter_id,
                "status": payload["status"],
                "fidelity": payload["fidelity"],
                "foundation": payload["foundation"],
            }
        )
        if payload["status"] != "missing":
            issues.append(
                f"named adapter {adapter_id} has status {payload['status']!r}; "
                "inventory expects missing"
            )
        if payload.get("physical_validation"):
            issues.append(f"adapter {adapter_id} claimed physical_validation")

    for item in items:
        for adapter_id in item.adapter_ids:
            cited.add(adapter_id)
            if adapter_id in NAMED_MISSING_ADAPTER_IDS:
                continue
            cap = get_adapter_capability(adapter_id)
            if cap is None:
                issues.append(
                    f"gap {item.id} cites unknown adapter {adapter_id}"
                )

    registry_missing = {
        item["id"] for item in list_adapter_capabilities(status="missing")
    }
    uncited = sorted(registry_missing - cited - set(NAMED_MISSING_ADAPTER_IDS))
    unused_named = sorted(set(NAMED_MISSING_ADAPTER_IDS) - cited)
    if unused_named:
        issues.append(
            "named missing adapters not cited on any gap: "
            + ", ".join(unused_named)
        )

    return {
        "ok": not issues,
        "issues": issues,
        "named_missing_adapters": named_rows,
        "registry_missing_uncited": uncited,
        "physical_validation": False,
    }


def robot_design_sufficiency_report(
    *,
    domain: str | None = None,
    gap_class: str | None = None,
) -> dict[str, Any]:
    """Full honesty report. End-to-end sufficiency is always false."""

    items = inventory_items()
    if domain is not None:
        if domain not in DOMAIN_TITLES:
            raise ValueError(
                f"unknown domain {domain!r}; expected one of {sorted(DOMAIN_TITLES)}"
            )
        items = [item for item in items if item.domain == domain]
    if gap_class is not None:
        allowed: set[str] = {"absent", "named_missing", "present_not_dor", "refused"}
        if gap_class not in allowed:
            raise ValueError(
                f"unknown gap_class {gap_class!r}; expected one of {sorted(allowed)}"
            )
        items = [item for item in items if item.gap_class == gap_class]

    by_class: dict[str, int] = {}
    by_domain: dict[str, dict[str, int]] = {}
    for item in inventory_items():
        by_class[item.gap_class] = by_class.get(item.gap_class, 0) + 1
        bucket = by_domain.setdefault(
            item.domain, {"total": 0, "absent": 0, "named_missing": 0,
                          "present_not_dor": 0, "refused": 0}
        )
        bucket["total"] += 1
        bucket[item.gap_class] += 1

    cross = _adapter_cross_check(inventory_items())
    item_payloads = [item.model_dump(mode="json") for item in items]
    digest = _hash_payload(
        {
            "schema": SCHEMA_ID,
            "items": [item.model_dump(mode="json") for item in inventory_items()],
            "named_missing_adapter_ids": list(NAMED_MISSING_ADAPTER_IDS),
        }
    )
    report = RobotDesignSufficiencyReport(
        sufficient_for_end_to_end_robot_design=False,
        sufficient_for_shop_scale_physical_ide=True,
        hosted_physide_sufficient=False,
        physical_validation=False,
        fidelity="declared",
        verdict=_VERDICT,
        bottom_line=_BOTTOM_LINE,
        how_to_read={
            "absent": "Not in the product.",
            "named_missing": "Declared in the adapter registry until a real backend is bound.",
            "present_not_dor": (
                "Exists at estimated/declared/envelope fidelity; not design-of-record."
            ),
            "refused": "Product law — do not implement as a feature.",
        },
        domain_titles=dict(DOMAIN_TITLES),
        counts={
            "items": len(inventory_items()),
            "shown": len(items),
            "domains": len(DOMAINS),
            "by_class": by_class,
            "by_domain": by_domain,
        },
        named_missing_adapters=cross["named_missing_adapters"],
        adapter_cross_check={
            "ok": cross["ok"],
            "issues": cross["issues"],
            "registry_missing_uncited": cross["registry_missing_uncited"],
        },
        items=[RobotDesignGap.model_validate(row) for row in item_payloads],
        digest_sha256=digest,
    )
    payload = report.model_dump(mode="json")
    payload["schema"] = SCHEMA_ID
    payload["ok"] = True
    return payload


def assess_robot_design_sufficiency() -> dict[str, Any]:
    """The verdict an agent should read before claiming it can design a robot here."""

    report = robot_design_sufficiency_report()
    return {
        "schema": SCHEMA_ID,
        "ok": True,
        "sufficient_for_end_to_end_robot_design": False,
        "sufficient_for_shop_scale_physical_ide": True,
        "hosted_physide_sufficient": False,
        "physical_validation": False,
        "fidelity": "declared",
        "verdict": report["verdict"],
        "bottom_line": report["bottom_line"],
        "item_count": report["counts"]["items"],
        "by_class": report["counts"]["by_class"],
        "digest_sha256": report["digest_sha256"],
        "recovery_options": [
            "Use PhysIDE for shop-scale assemblies, mates, typed checks, and estimated sim.",
            "Keep missing data missing; attach hashed external evidence for specialist tools.",
            "Call get_robot_design_sufficiency for the full gap list.",
            "Call list_adapter_capabilities for the open-stack foundation map.",
        ],
    }


__all__ = [
    "DOMAIN_TITLES",
    "DOMAINS",
    "NAMED_MISSING_ADAPTER_IDS",
    "SCHEMA_ID",
    "RobotDesignGap",
    "RobotDesignSufficiencyReport",
    "assess_robot_design_sufficiency",
    "inventory_items",
    "robot_design_sufficiency_report",
    "robot_design_sufficiency_schema",
]
