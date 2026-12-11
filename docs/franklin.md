# Franklin

A physical IDE. You build a machine as an editable assembly — parts, ports,
mates, joints, drives, nets — and every claim about that machine is computed
from the assembly rather than asserted in prose. A hole exists because a cut
removed material. A bolt is on the schedule because a hole was measured. A
design holds a pose because a simulator was handed the same geometry and asked.

What makes it usable by an agent as well as a person with a mouse: every
operation is a tool call with a typed result, every failure names a cause, and
every session hashes to something you can replay without the model that wrote it.

The browsable docs library lives in `docs/library/` (TOC:
`docs/library/manifest.md`) and is served in Design Studio at `/reference`.
Public research notes live in `docs/research/` (TOC:
`docs/research/manifest.md`) and are served at `/research` **without
sign-in** — that is the board for working notes such as rewrite space or
semantic-space / brain work. A note is not `measured` evidence and does
not close `physical_validation`.
This file remains a long-form product narrative for agents reading the repo.

Milestone chronology: `docs/status.md`. Design decisions: `docs/decisions.md`.
Working on the code: `docs/development.md`. Resuming a session:
`docs/continuing.md`. Safety boundaries: `docs/safety.md`.

---

## What it is, and what it is not

Franklin is:

- A **Physical IDE** for shop-scale articulated machines and related assemblies
  (frames, axes, arms, electronics packages, provisional aerial sizing).
- An **agent-native** tool surface over MCP: the model proposes; deterministic
  verifiers decide.
- A place where **missing data stays missing** and `physical_validation`
  stays false until something physical closes it.

Franklin is not:

- A replacement for certified FEA, PCB CAD, UL listing, or airworthiness.
- A gait / walking-robot product. Balance and locomotion sims exist as estimated
  research surfaces; they do not qualify a plant.
- A purchasing or checkout system. Shopping lists name designations, not carts.
- Connected robot deployment. Actuation of real hardware is outside this repo.
- A paid cloud CAD. The product is a **local install**. `https://physide.org`
  is a limited public demo. Franklin Bio is also at
  `https://biologysimulator.org` on that same demo. Hosted compute for everyone
  would be billed; it is not offered yet.

If a sentence in a report could be true of any CAD package after you delete the
evidence column, distrust it.

---

## How you run it

The public [PhysIDE homepage](https://physide.org) links to the browser
editor, local setup, and the [Hardware Repository](https://physide.org/designs).
Repository entries include CAD previews, downloadable packages, and the
recorded state of physical validation.

The [Setup page](https://physide.org/setup) has a copyable README for
terminal-capable coding agents and a manual install guide for Linux and macOS.

The UI is a browser. The kernel (verifiers, MuJoCo, FEA, MCP) is a Python
process on the same machine — the same shape as Jupyter or ComfyUI, not
Onshape.

```bash
python3 -m pip install -e '.[dev]'
make design-studio
# → http://127.0.0.1:8788/
```

Optional extras (`cad`, `simulation`, `agent`) and MCP are local power tools.
See `docs/library/install.md`.

`FRANKLIN_STUDIO_PROFILE=demo` changes the landing
page and a Studio chip so visitors are told to install. Default is
`workstation`. Do not put realtime sim or a live AI loop on the demo VM.

---

## PhysIDE Drones

The [airframe configurator](https://physide.org/drones) offers fixed-wing,
lift-and-cruise hybrid, and quadcopter projects. Adjust settings in the left
panel and inspect the assembly or an individual part on the print bed. The
fixed-wing and hybrid models include separate control surfaces and an adjustable
battery tray. Save
or reopen the parameter project as JSON. The export ZIP contains both part
STLs in print orientation and an assembled reference mesh for Franklin Studio,
a preliminary parts list, geometry checks, estimates, and SHA-256 hashes.

Comparisons use entered mass, cruise speed, drag coefficient, and static
thrust where relevant. Wing estimates use a steady-flight drag polar and
rotor estimates use ideal actuator-disk power. Geometry, slicer behavior,
part compatibility, structural joints, and physical flight behavior need
separate verification. Printed parts, components kits, and AI-assisted
reviews can be requested through the build quote form. Projects stay in the
browser unless exported, attached to a quote, or submitted for an AI review.

## Two loops that share one idea

Franklin grew as two vertical slices that now share sessions, hashes, and MCP.

### Task loop (MuJoCo block-move)

A plan is built from **measured** simulator state, validated, executed against a
pinned MuJoCo model, and judged from the resulting state. Failures return a
cause code, evidence, and recovery options. The planner in-repo is deterministic
Python; an external MCP client can be the planner instead.

```bash
python3 -m physical_agent run-task --fixture nominal
python3 -m physical_agent run-task --fixture blocked-grasp
python3 -m physical_agent run-fab-ready "a short free-standing biped" --seed 3
```

Fixtures include `nominal`, `blocked-grasp`, `stale-pose`, `interrupted`,
`tall-obstacle`, `unreachable`. Sessions land under `runs/<session_id>/` with
scene parameters, MJCF hash, plans, observations, and outcomes. Motion is
checked before actuation (`sim/planning.py`): an obstruction is a rejection, not
a collision discovered by stalling into it.

``run-fab-ready`` is the Part-0 fabrication analogue: propose → judge
``fab_ready`` → revise typed causes → re-judge. It is not locomotion and not
``physical_validation``.

Nothing in this path hardcodes success. `task/objective.py` is a pure function
of observed state. `MuJoCoRuntime.step` in `sim/runtime.py` is the only code
allowed to advance physical time.

### Design loop (assemblies)

A design session holds one editable assembly. You place catalogue (or custom)
parts, mate ports, declare drives, set requirements, and run verifiers against
the **live** session — not only against named samples. Transcripts replay
without a model and must reproduce scene and design digests.

```bash
make design-studio    # http://127.0.0.1:8788/
python -m physical_agent.mcp_server
```

The Design Studio and the MCP design tools talk to the same `EditSession` /
`DesignSession` stack. The UI cannot reach a state the Python API would reject.

---

## Concepts that decide whether you can trust an answer

**Ports and mates.** Parts expose named ports (faces, bores, shafts, patterns).
A mate joins two ports. Joints are `fixed`, `prismatic`, or `revolute` with
explicit limits. Closure mates record a second attachment that would otherwise
cycle the tree. Incompatible ports are refused rather than silently stacked.

**Constructive geometry.** Solids are `add` or `cut`. A cut is real absence
through the same containment used for mass and voxel FEA. That is why fastener
and drill schedules can read holes instead of labels.

**Fidelity tags.** Figures are `measured`, `computed`, `declared`, `estimated`,
or `missing`. Nothing upgrades itself. A missing datasheet number stays missing;
model confidence is not evidence.

**Typed faults.** Failures carry a cause, measured vs required values, and often
recovery options. That is what makes a fix mechanical.

**Scene vs design hash.** `scene_sha256` is collision geometry. `design_sha256`
also covers non-geometric evidence. Adding provenance moves the design hash and
leaves the scene hash alone — so a geometry regression cannot hide inside an
evidence change.

**MuJoCo as an oracle, not a rubber stamp.** The simulator gets the same
geometry and is allowed to disagree with a static check. A pass that falls over
in sim is a finding.

---

## Design Studio

Local, offline WebGL workbench (`pa design-studio`, port **8788**). Bundled
fonts, no CDN required locally. **This is the product.** The public site
(`https://physide.org`) is the same Studio with `FRANKLIN_STUDIO_PROFILE=demo`
for trying the editor. Use the local installation for full simulation and CAD workflows.

The public robotics roadmap at `https://physide.org/roadmap` describes the
research stages and links to the current drone design in the Hardware
Repository. The roadmap distinguishes design targets from physical results.

Each browser gets a cookie-scoped `EditSession` (`franklin_sid`); mutations stay
on the server. In the hosted demo, saved designs, uploads, and generated files
belong to the current browser session. Use local Studio for designs you need to
reopen across server restarts. Typical layout: catalogue and workbench stages on the left,
viewport in the centre, properties and joint motion on the right, timeline /
validation / terminal / sim results along the bottom. Stages include Assembly,
Mechanical, Electronics, Requirements, System graph, and Build. Chrome is
local appearance (segmented modes, glass overlays); it does not change
evidence or `physical_validation`.

On the hosted editor, select **AI**, then **Open local Studio for Claude Code**
to open your local workspace. Once the local launcher is running, Studio AI
uses the installed Claude Code CLI and its existing sign-in for model requests.
Franklin checks and stages design proposals in the local workspace.

**AI mode** is an opt-in cockpit mode (header toggle next to Design / Simulate /
Build — click **AI**, or Help → AI mode, or welcome “Open AI mode”). Left
becomes a chat for prose goals; right keeps the WebGL viewport, validation
strip, and an AI proposal panel (MorphologyBrief + CapabilityBrief). With an
LLM key, **Propose** does not dump mates. For a serial-arm or hand+arm goal
Franklin compiles one connected ``compile_codesign`` chain — it does not
stage the model's N copies of a 1-DoF joint module. A "3 DoF arm" is a
pedestal with yaw then pitch along reach; Studio Propose skips interposed
drive stacks so the viewport shows one dressed machine, not a green parts
bucket on top of the live demo. For other goals the
model must fill a three-layer tree — what kinds of parts the machine needs,
which catalogue builders fill those kinds, and where each part goes (parent
+ ports, or a world pose).
Franklin checks every node against the live catalogue, compiles
`add_part` / `mate_parts` (or an allowlisted compound after kinds are listed),
and stages a digest-gated proposal. After a successful dry-run, Franklin
**judges the solved AABBs**: one world-pose root, consecutive structural
tree-mate gaps within 50 mm (interposed `_drive_` stacks occupy the joint
and are skipped), no heap of parts at the origin. A connected mate graph is not
geometric correctness. Failures come back as typed residuals
(`geometry_judge/mated_bodies_separated … measured=0.083 m`) for one revise
turn — not “make it look more like an arm.” Apply is one undoable `replace_assembly`.
One-shot `batch_design_tools` is rejected. **Propose** and **Build from goal**
still work without an LLM key (offline morphology / fab_ready). After a dry-run
preview, Franklin runs deterministic `apply_revise` on the staged assembly (no
extra LLM turn). **Build from goal** uses the same design-tree harness when an
LLM is configured, except serial-arm / hand+arm goals which compile codesign.
If that tree does not stage, Franklin reports the failure
instead of substituting the canned Part-0 serial-arm boxes. Offline (no LLM
key) still runs `run_prompt_to_fab_ready` for non-arm goals. The welcome card hides in AI mode,
while a proposal is staged, and when dismissed. `fab_ready` is software
fabrication gates only — never `physical_validation`. When
`FRANKLIN_LLM_URL` is unset the rail reports unavailable for commentary — no
fake completions. Chat never invents evidence or claims `physical_validation`.

What you can do there:

- Browse and search the catalogue; set builder parameters; place instances.
- Move / rotate with gizmos, snap increments, measure, mate by ports, isolate,
  section, snapshot.
- Import STEP; export STEP / STL / DXF profiles (STL is mesh compile output;
  DXF is estimated flat XY cut profiles; STEP/JSON remain source of truth for
  edits). DXF import is not supported.
- Download a **shop kit zip** from File → Shop kit or AI mode (`GET /api/shop-package`).
  The zip is built on the Studio host disk. Meshes over 512 KiB are
  omitted to keep downloads small.
- **Whole-device sharing (`.fdev.zip`):** Publish from Studio's header **Publish**
  button or File → Publish device package… (private-by-default under session
  storage, separate HW/SW/docs SPDX licenses), inspect `/package` (3D view,
  ORDER vs FABRICATE BOM, assembly guide generated from the build sequence,
  harness/WireViz, evidence summary and import diff,
  local Fork), and import `.fdev.zip` files via File → Import device package.
  See `docs/device-package-spec.md`.
- Run live rules (interference, stability, deflection, fastener access).
- Drive joints with sliders; play recorded motion.
- Open Buildability, Drawing, Fabrication, Shopping, Guide pages.
- Inspect the system graph (dependency / energy / signal views).
- Use Aerial Lab and Physical Compiler entry points for those slices.
- Open Documentation at `/reference`.

Undo/redo covers the edit history. Every mutation goes through validated
editor code.

The older planar-reach / printer-axis review app on **8787** (`pa studio`) is
still there for that slice. Prefer 8788 for machine design.

---

## Catalogue, assemblies, and documents

**Catalogue** (`hardware/catalogue.py`, `partdata/`): structure, fasteners,
bearings and guidance, feed and transmission, actuation, control board outlines,
cells, panels, printed/custom builders, coil springs, pneumatic/hydraulic
cylinders, structural channel, and rolled I-beam. Designations cite standards
or de-facto footprints. Vendor, price, and availability are intentionally
absent.

**Samples** (`hardware/samples.py`): `linear-axis`, `robot-arm`, furniture
fixtures (`desk`, `chair`, …), and others used in tests. Open with
`--sample NAME` or `open_design_session(sample=…)`.

**Library compounds**: `add_linear_axis`, revolute joint stacks, rotary drive
stacks — place a whole driven axis or joint package rather than reinventing the
BOM each time. Springs, cylinders, channel, and I-beam rows are generated from
published dimension tables alongside the existing families.

**Documents** (`hardware/document.py`): designs save under `designs/` as hashed
JSON. Diffable and reloadable. Projects group multiple documents
(`open_project`).
The saved `designs/dji_like_physide_quad.json` document is an editable camera
quadcopter example with grounded propulsion/electronics and kernel-lofted custom
geometry; it appears in Design Studio File/Open.

Design Studio opens large assemblies progressively: a compact collision-proxy
manifest draws first, then per-instance `FSC1` binary assets arrive with
quantized positions, preserved normals, material IDs, and smallest-safe
indices. This keeps CAD source and collision fidelity separate from the
GPU-friendly display transport. Curve-authored lofts retain an optional
procedural vertex-shader surface path from their section recipes, while the
default viewport uses cached high-fidelity loft BREP for browser-independent
visual correctness.
The viewport toolbar also has an independent `Ground` toggle; disabling it
removes the floor plane and cast shadow without hiding the drafting grid, axes,
or the assembly, which is useful for inspecting the underside of an aircraft.
Sculpt is opt-in: Insert → Sculpt printed part, the command palette, or `B`.
The brush panel stays hidden until that mode is on.
The viewport scale bar sits in the tool column above the buttons so the tool
row cannot cover it.

**Printed / custom parts**: geometric printability checks (wall, overhang,
bridge, hole, build volume) against a nozzle/machine profile. Rules of thumb,
not a slicer. `analyse_printability` stamps measured checks for custom parts.

---

## Requirements, graph, diagnose, revise

Requirements (`hardware/requirements.py`) are typed contracts on the assembly:
travel, mass, interference, motion clearance, power budget, actuator margin,
harness/support/service kinds, and more. `check_requirements` evaluates them;
unevaluated is not a silent pass.

**System graph** (`hardware/system_graph.py`): typed projection of instances,
joints, nets, requirements, evidence, and adapters. `satisfies` edges appear
only when a verifier passed. Hashed.

**Traceability / diagnose** (`hardware/traceability.py`): open failures with
measured vs target and recovery hints. `diagnose_design` is the fail-and-fix
entry point.

**Revise** (`hardware/revise_loop.py`, `revise_mutators.py`):

- `plan_revise` — ordered steps from open failures (plan only).
- `apply_revise` — unambiguous mutators only: widen `joint_travel_min`,
  grow `reach_span_min_m` via the nearest prismatic ancestor (revolute-only
  stays plan-only), raise a free `length_m` / driving parameter for
  `link_length_min_m`. Never weakens the requirement. Prismatic travel
  also rebuilds a free `travel` parameter so rail/beam follow.
- `set_mate_limits` — explicit limit edit, tracked in the transcript.
- Other failure kinds stay plan-only until an unambiguous mutator exists.
- Computed travel/length values stamp `franklin_geometry` citations
  (`method=computed`, not handbook text).

---

## Design campaign harness

Agents waste time free-roaming Studio tabs. The campaign harness
(`hardware/design_campaign.py`) is a **director**: named goal, staged playbook,
revise budget, checkpoint, resume.

```text
run_design_campaign(goal_id)
  → declare contract → diagnose → budgeted apply_revise → verify → checkpoint
```

Built-in goals today: `stroke_revise_robot_arm`, `stroke_revise_linear_axis`,
`shop_kit_linear_axis` (same stroke contract, then a **local-disk** shop zip —
local storage). Playbook `stroke_revise_v1` allowlists tools per stage. Auto-executes
only unambiguous steps. Place / mate / remove remain plan-only; blocked runs
return `next_actions`. Checkpoints and transcripts land under
`runs/design_campaigns/`.

MCP: `list_design_goals`, `list_design_playbooks`, `run_design_campaign`,
`resume_design_campaign`, prompt `design_campaign`.

This is not a general LLM planner. It is a budgeted state machine over existing
verifiers.

### General engineering episode

For an agent-authored machine, use the morphology-neutral episode director in
`hardware/engineering_harness.py`:

```text
run_engineering_episode(contract)
  → validate requirements and candidate source programs
  → compile each functional / articulated / intent candidate in isolation
  → run requested requirements, motion, MuJoCo, dynamics, fab, and release checks
  → preserve typed failure traces and recovery options
  → select the best candidate or return blocked for an explicit revision
  → compile the selected candidate into the live session and persist hashes
```

The contract is `franklin.engineering_episode_contract.v1`. Each candidate is
an ordinary `franklin.codesign.v1` source, so the same harness can evaluate a
linear mechanism, a drone, a manipulator, or a future humanoid without a
product-specific body plan. `revision_of` connects a new candidate to the
failure it addresses; Franklin never invents the revision or weakens a
requirement. Artifacts and checkpoints are written under
`runs/engineering_episodes/`.

MCP: `get_engineering_episode_schema`, `run_engineering_episode`, and
`resume_engineering_episode`. A passed episode means the requested model and
simulation checks passed. It is not physical validation, calibrated plant
identification, or a manufacturing release unless the corresponding evidence
checks are explicitly present and closed.

### Autonomous designer

The autonomous designer is **FEL-first**. An open-ended goal seeds a FEL Core
IR design (components, parameters, requirements, assumptions). Franklin then
runs ``elaborate`` / ``assess``, optionally projects into a domain backend
(codesign compile, aerial multirotor sizing + wind/flight), and revises the
FEL design without weakening requirement demands.

Work **compounds** across runs: each episode can save into FEL `DesignStore`
(`designs/fel/store/`), ingest the design into the creative graph, archive
blocked/provisional patterns, and promote graph edges only when a projection
supplies a passed validation artifact hash. The next run with
`resume_prior=True` loads the latest durable revision
(`auto_<domain>_<goal_slug>`) and records prior unmet requirements as
assumptions — never by weakening demands. Stdlib / `fel_library` stays
code-authored and is not runtime-learned.

Keyword hints ("drone", "arm", "humanoid", "biped", "legged", "dextrous hand")
only seed which FEL parts and projections to try — they are not a closed
template catalogue. Dextrous / multi-finger hand+arm language maps to a branched
``architecture_intent`` (arm → palm → finger chains) via ``MorphologyBrief``,
not a 1-DoF ``auto_arm`` and not ``body_plan`` hand stubs. Capability targets
(grasp DoF, reach, payload, fingertip force) stamp as assembly requirements
after codesign; ``fingertip_force_min_n`` stays missing until evidence exists,
and unmet capability rows block ``fab_ready``. Free-standing multi-limb language
maps to the **mechanism** domain and seeds
``body_plan.propose`` → ``to_functional_spec`` → codesign
``functional_morphology`` (anthropometric proposal with declared robot
corrections). The FEL design lists **segment components** (``seg_torso``,
``seg_l_thigh``, …) from that proposal — not only ``system`` + ``mechanism``.
Walk / carry language adds ``locomotion_hold``, ``locomotion_walk``, and
``payload_capacity`` requirements that demand ``simulated`` evidence;
``goal_stated`` remains assumed capture of the brief, not a functional pass.
Hold evidence attaches from ``simulate_free_base_hold`` after codesign;
tip-load carry from ``mjcf.simulate_assembly``; walk runs when
``run_walk_check`` (default true) via ``walk.execute_plan`` on the compiled
assembly. ``fab_close`` stamps supply reviews and declared DFM screens so
empty inventories cannot pass. Full ``fab_ready`` still fails when screens
fail. Free-base hold is attempted at
near-rest joint targets; tip or pass is recorded honestly (bring-up auto
follows the hold result). Drive-module stand-offs search both signs and may
inflate past housing overlap so opposite limbs do not collapse inboard. Not a
walking certificate, and ``physical_validation`` stays false.

**Task-shaped fab_ready.** Prefer ``run_prompt_to_fab_ready`` (MCP) or
``python3 -m physical_agent run-fab-ready "…"`` when the acceptance criterion
is Part-0 ``fab_ready`` — same product shape as ``run-task``: propose → judge
→ revise typed causes → re-judge. On a live session, ``run_fab_ready_loop`` /
``DesignSession.run_fab_ready_loop`` is the inner loop. Gate closers stay
internal; continuous torque, stock, gait, and ``physical_validation`` are
never invented. Kit emission runs that loop once.

When a projection produces an assembly, ``emit_kit_package`` (default true)
adopts it into a design session and writes a **provisional kit** under the
workspace: shopping list, build guide, STL compile output, ORDER vs
FABRICATE/PRINT README (from shopping ``order``/``fabricate`` lists), and
either ``write_aerial_build_package`` (aerial) or ``write_assembly_build_package``
(mechanism / free-standing) with ISO fastener designations from
``fastener_schedule``. Status stays blocked/provisional/passed from FEL
honesty — kit emission does not claim airworthiness, locomotion, or
``physical_validation``.

Aerial projection supports ``rotor_count`` ``1|4|6|8``. A single-prop craft uses
central-mast geometry. With ``attitude_actuation="none"`` (API default),
differential-thrust attitude authority stays ``missing`` and the 6-DoF mixer
sim refuses underactuated layouts. Autonomy defaults single-prop projection to
``attitude_actuation="control_vanes"`` with **estimated** vane bounds so FEL
``attitude_control_authority`` can be satisfied at ``bounded`` assurance —
still provisional, never airworthy, and ``physical_validation`` stays false.
``reaction_torque`` is the alternate estimated model. Kit packages separate
ORDER (catalogue + ISO fastener designations) from FABRICATE/PRINT (custom
frame STLs). Single-prop cut lists omit zero-length arms.

MCP: `get_autonomous_designer_schema`, `propose_autonomous_design_candidates`,
`run_autonomous_designer_tool` (`persist_fel` / `resume_prior` /
`emit_kit_package` default true; optional `height_m` / `body_plan` for
free-standing multi-limb seeds), `run_prompt_to_fab_ready`, and session tool
`run_fab_ready_loop`.

### Creative connection engine

`creative_connections.py` adds a general, bounded search loop for design ideas
that cross engineering, physical effects, mechanisms, materials, manufacturing,
mathematics, biology, prior designs, and failures:

```text
typed problem → constrained graph search → explicit transfer mechanism
→ provisional FEL design → falsification test → simulation/calculation
→ scored candidate → quality-diversity archive
```

The local MVP is a readable, content-addressed JSON graph under
`runs/creative_connections/`. Nodes and edges are typed. New edges always start
`hypothesized`; `promote_verified_graph_edge` requires evidence identifiers and
a passed validation artifact hash. A score is only a search ranking signal.

`creative_search` returns a `CreativeHypothesis` containing the remote concept,
shared structure, proposed transfer, assumptions, predicted advantages, likely
failure modes, and minimum test. `formalize_hypothesis` converts it to a
provisional FEL `Design` and runs the existing elaborator. It intentionally
leaves assurance unresolved and `physical_validation=false`. `critique_hypothesis`,
`design_falsification_test`, `run_hypothesis_test`, `compare_creative_candidates`,
`ingest_creative_catalogue` and `ingest_creative_fel_design` project grounded
Franklin records into the same graph. `archive_candidate` and
`reject_graph_edge` keep the Explorer, Skeptic,
Formalizer, Experiment Designer, and Archivist roles explicit without requiring
an LLM hidden inside Franklin. Rejections retain the path and reason in the
graph; they do not silently delete a failed idea.

Formalization also writes a declared hypothesis node and a provisional
`FELDefinition` edge into the same hashed graph, so the formal object is not a
detached response blob.

`evaluate_creative_benchmarks` runs six reproducible transfer problems (biological
attachment, load-path optimization, event-based sensing, compliant joints,
acoustic filtering, and distributed routing). It reports concept-hit,
structure-match, usefulness, distance, diversity, reproducibility,
falsifiability, technical-formalization, and fabricated-claim metrics. External
LLM/RAG/embedding baselines are reported as not configured rather than invented;
`run_creative_baselines` can run them when a model/embedding provider is set.

`creative_corpus.py` provides a 931-entry local corpus: 176 addressable Franklin
documentation sections, 88 declared mechanism-transfer records, and 667
grounded catalogue component records. Every item has a source reference and
remains `declared`. `creative_retrieval.py` provides
graph-community, learned embedding, and hybrid retrieval. Set
`FRANKLIN_EMBEDDING_URL` (plus optional API key/model) for an OpenAI-compatible
learned embedding service; otherwise the deterministic lexical fallback is
explicitly labeled `fallback`.

`creative_roles.py` exposes Explorer, Mechanism Translator, Skeptic, FEL
Formalizer, Experiment Designer, and Archivist adapters. Set `FRANKLIN_LLM_URL`
to enable the OpenAI-compatible model adapter. Role responses are hashed,
schema-bounded proposals and cannot mutate evidence or release state.
Set `FRANKLIN_RAG_URL` to enable the external `/search` baseline; without it,
the comparison is labeled Franklin-local rather than reported as an external
RAG result.

Design Studio exposes the same loop at `/connections` with distance,
testability, evidence, complexity, domain, and retrieval-backend controls. The
page displays the connection path and retained graph-edge statuses, and lets an
engineer formalize, critique, run role adapters, compare baselines, plan a
test, archive a candidate, or record a skeptic rejection. It does not claim
novelty, truth, or a build release.

---

## Evidence, fab readiness, qualification, release

**Evidence ledger** (`hardware/evidence.py`): hashed records
(`continuous_torque`, `structural_fea`, duty, exports, …). Stall / holding /
peak cannot attach as continuous. Measured / manufacturer / external FEA need
content hashes.

**Structural honesty** (`hardware/structural.py`): analytic deflection,
buckling, fastener shear, or a hashed FEA bag / waiver. Articulated free-standing
machines without structure/panel members cannot silently pass analytics — attach
FEA or an explicit waiver (unless waivers are disallowed).

**Structural solver adapter** (`adapters/structural_fea.py`):

| Backend | Behaviour |
| --- | --- |
| `analytic` | Honesty only; no FEA bag |
| `fea_solid` | Voxel tet FEA; bag `status=estimated` + hash |
| `calculix` | Skips until deck is bound; never invents results |

Prefer `run_structural_fea` when closing gates. Raw `solve_solid_fea` returns
JSON only.

**Stress topology thin** (`hardware/topology_thin.py`): voxel FEA → mark
lightly loaded voxels (threshold vs p95 von Mises) → propose constructive
`cut` boxes → optional apply + re-solve. Protects fixed/load keep-outs.
Session/MCP: `thin_unloaded_material`. Estimated only; not SIMP lattice
optimisation and not physical validation.

**Fab readiness** (`fabrication_readiness.py`): gate set for kit, interfaces,
exports, evidence, process, packaging, harness, structural, power, traveler,
supply, DFM. Kit close (`fab_close.py`) packages joints, clears stack
interference (including drive-module housing mounts), declares prismatic Drive
IR, scaffolds harness, and revises against typed fab causes.
`fab_ready` is not locomotion qualification and not physical validation.

**Detailed release evidence** (`release_detail.py`): an opt-in
`release_detail_closed` fabrication gate for components that are actually
fabricated. Each instance needs a revisioned current STEP hash, a
manufacturing-detail drawing hash (the built-in general-arrangement SVG is
explicitly insufficient), coverage of every mated interface, a valid tolerance
scheme, and a structural-evidence hash when the author declares it
load-bearing. MCP/design-session tools: `set_release_detail_records`,
`check_release_detail`. This identifies release work; it does not generate
detailed CAD from an envelope or validate a physical part.

**End-effector grasp screen** (`end_effector.py`): arbitrary tactile patches
can declare friction and maximum normal-force evidence, then run authored
payload/acceleration cases through geometric opposition, the existing
friction-cone grasp matrix, and a conservative weakest-pad pinch-force screen.
`require_grasp_screen_pass` makes those static cases a co-design requirement.
It remains a declared quasi-static screen: it does not establish reachability,
tendon-to-pad force transmission, dynamic contact, tactile calibration, or a
successful physical grasp.

**Qualification profiles** (`shop_articulated_v1`): maps continuous + structural
honesty for shop articulated machines. Release refuses when the profile is
active and unevaluated or failing.

**Mechanism duty** (`mechanism_duty.py`): duty load cases, joint service
envelopes, harness-through-ROM, support-cycle contracts, stack covers,
optional refusal of structural waivers.

---

## Electronics and HDL

**System electronics** (`electronics_authoring.py`, `electrical.py`,
`harness.py`, `power_architecture.py`): roles, bus addresses, I/O maps, nets,
harness scaffolds, pin maps on connectors, `evaluate_electronics`, hashed
package export under allowlisted `artifacts/`. This is a system package — not
KiCad, not Gerber, not EMC/UL.

**Control HDL** (`hdl/franklin_ctrl/`): SystemVerilog task-loop co-model
(plan validate, sequence, judge, safety latch). `bind_control_hdl` checks
protocol correspondence to `franklin_ctrl_top`. Not silicon validation and not
a claim that e-stop hardware is certified. CLI: `pa hdl-lint`, `hdl-vectors`,
`hdl-sim`.

---

## Simulation beyond the block-move fixture

**Authored machines → MJCF** (`mjcf.py`, `articulated.py`): compile an assembly
to articulated bodies with mass/inertia from the union sampler, contact
exclusions on mates, critically damped actuators. `check_motion` samples travel
for fouling. `simulate_motion` records trajectories Studio can play back.
`place_part_at` uses IK / search against the live machine.

All MuJoCo-backed domains use the shared runtime (`sim/runtime.py`):
`MuJoCoRuntime` owns model compilation, reset, forward evaluation, time
advancement, raw-state hashing, and `SimulationTrace` provenance. Design motion,
welded assembly tests, task execution, drive sizing, contact, balance,
locomotion, HIL, and the legacy arm adapter keep their domain-specific controls
and judges, but cannot advance a plant outside that lifecycle.

### Morphology-neutral simulation director

`sim/physical_ir.py` defines the adapter-neutral `PhysicalSystemContract`: named
entities and kinds, SI poses and quantities, joints, actuators, sensors,
scenario seed/configuration, objective definitions, and typed failure/recovery
records. Source units and provenance remain explicit, duplicate or unknown
references are rejected, non-finite values are refused, and every contract and
typed observation has a canonical SHA-256 digest.

`sim/director.py` validates a contract, selects a real plant adapter, resets it
with the recorded seed, applies typed actions, collects measured observations,
and judges the objective. `mujoco_blockmove_v1` delegates to the existing
`MuJoCoEngine` and task objective. `mujoco_authored_assembly_v1` delegates to
the existing articulated compiler/runtime and retains its trajectory and motion
metrics. `mujoco_live_assembly_v1` projects the current editable Assembly and
preserves its instance/mate IDs. All emit the shared `SimulationEpisode`
envelope while retaining native task or authored-design payloads.
`SimulationDirector.replay` reruns the serialized action sequence without an
LLM and compares artifact/runtime hashes.

CLI smoke path:

```bash
python3 -m physical_agent sim-episode --fixture nominal
```

This is deterministic simulator evidence only. Contact, mass, actuator gains,
and authored geometry remain estimated or uncalibrated where their existing
adapters say so; no director result is physical validation.

For an editable CAD project, `compile_simulation_contract` projects the live
assembly directly into the IR. `run_design_simulation_episode` then runs typed
joint actions against that source and returns the scene/design hashes with the
episode. The contract is not a detached copy that an agent can silently change.

**Balance / WBC** (`wbc.py`, `zmp.py`): torque whole-body balance with optional
wall-clock pacing (`speed_factor` 0 / 1 / 0.5 / 0.25). Host performance metrics
are not HIL validation.

**Locomotion sim** (`locomotion_sim.py`): continuous plant, scripted CoM
weight-shift under the WBC. Not a gait generator and not
`locomotion_qualified`.

**Contact dynamics** (`contact_dynamics.py`): solver-configured MuJoCo contact
rollouts with friction, normal/tangential forces, penetration, disturbances,
and optional measured calibration references. The trace is replayable and
hashable; calibration is still required before calling it validated.

**Centroidal MPC** (`gait_mpc.py`): a morphology-neutral bounded preview
controller over arbitrary support polygons and CoM targets. It can replay its
schedule through the articulated plant and reports plan error separately from
plant success. It is not a whole-body torque policy or a gait certificate.

**Manufacturing CAD** (`manufacturing_cad.py`): per-fabricated-instance STEP
B-rep export, dimensioned drawing, process plan, inspection characteristics,
and release-detail records. CadQuery availability and missing process,
tolerance, inspection, or structural evidence remain blocking.

**HIL** (`hil.py`): bounded command/telemetry exchange with command limits,
timeouts, trace hashing, and stop-on-fault. The built-in MuJoCo adapter is
software HIL; authorised external adapters can use the same protocol. HIL
evidence never silently becomes safety certification or physical validation.

**Aerial** (`aerial.py`, `sim/aerial.py`): grounded multirotor sizing, wind
sweep, seeded 6-DoF flight. Qualification remains provisional while dyno,
thermal, FC, structural, and airworthiness evidence are missing.

---

## Compilers that replace freeform guessing

**Articulated structure** (`articulated_structure.py`): morphology-neutral IR —
link solids, joint frames, tree + optional closures, limits. Schema → compile →
inspect. No built-in humanoid template.

**Actuation program** (`actuation_program.py`): rotary sources, transmission
stages, series elasticity, cable routes, joint bindings. Technology names are
evidence labels, not hidden presets.

**Architecture synthesis** (`architecture_synthesis.py`): a rooted, general
chain/branch brief — attachments, end offsets, joint contracts, explicit loads,
materials, and sections — compiles to `FunctionalMorphologySpec`. A documented
cantilever screen can size a first section from a declared load and handbook
yield stress; it records its omissions and does not replace detailed joints,
FEA, fatigue, or a physical test.

**Mechanism dress** (`mechanism_dress.py`): generated functional morphology is
compiled as an industrial shell by default — joint housings sized to the
interface (reducer OD after co-design), tapered or round links that fair into
those housings, covers, accent rings, and a declared `cable_exit` on every
movable-joint child. This is estimated constructive geometry, not a released
UR/KUKA product. `envelope_style="prism"` keeps the older rectangular envelope.
`physical_validation` stays false.

**Co-design** (`codesign.py`): architecture intent, functional morphology, or
explicit structure + drive policy → structure rebuild, drive selection from
loads, packaging, tendon mechanics, structural checks, and an optional explicit
MuJoCo torque/contact balance experiment in one atomic compile. Failures do not
partially mutate the caller design. Dynamics run only when requested and remain
estimated, even if the simulator holds the pose.

**FEL co-design contract** (`fel/codesign.py`): a FEL design can embed the exact
`franklin.codesign.v1` source program, bind its named requirements to compiler
requirements, compile it, and retain the resulting evidence coverage. The same
path is available through `fel compile`, `fel_set_compiler_program` /
`fel_compile_codesign`, and Studio's Physical Compiler. Compiler evidence is
`estimated` and enters FEL as `assumed`; a green compile never becomes a
validated simulation, conservative bound, or physical test by translation.

**Complete system specification** (`system_specification.py`) is the general
integration contract above co-design. It binds every compiled movable joint to
actuator, transmission, bearing, driver, encoder, bus, homing, and safety
records; then closes system power, controls, manufacturing evidence, and the
requirements verification matrix. `compile_system_specification` grades the
whole package, while `run_system_specification_campaign` compares explicit
agent-authored candidates and writes a hashed package. It is intentionally
morphology-neutral and works for mechanisms, robots, drones, and other physical
systems. Release-stage checks call the detailed-CAD gate; missing CAD,
calibration, HIL, dynamic-contact, and physical evidence remain blocking rather
than inferred. `synthesize_system_specifications` can ask the configured
SystemsArchitect model to turn a general requirements brief into provisional
typed candidates; no provider means `not_configured`, never a fabricated design.

---

## Physical Language (FEEL intermediate) v1.0

Franklin's intelligence target reasons about **changes in the physical
world**, not pixels, meshes, or free prose. `physical_language.py` +
`physical_language_runtime.py` implement the stable v1.0 contract
(`franklin.physical_language.v1`):

- Closed vocabulary (entities, relations, dynamics properties, capabilities,
  constraints, goals, actions-as-transitions).
- Explicit uncertainty beliefs; v0.1 documents migrate in.
- Compile ↔ WorldModel; ground native observations into `PhysicalState`.
- Forward / plant / trajectory / inverse / optimize / causal attribution.
- Closed loop (`run_physical_language_loop`) and declared curriculum pipeline.
- Cognitive-loop PhysIDE binding for `physical_state` candidates.
- `physical_validation=True` only under measured evidence with provenance.

MCP: `get_physical_language_schema`, check/compile/predict (+ plant), encode/
decode/train codebook, inverse plan, optimize, trajectory, attribute failure,
reconcile/close curriculum, `run_physical_language_loop_tool`,
`run_physical_curriculum_pipeline`.

**Rewrite space** (`rewrite_space.py`) is the finite-graph rung of a declared
ladder (graphs → Cauchy completion → smooth manifolds). Information is
rewrite-compression density: how much world-model extent a rewrite buys
(`E=mc^2` vs small talk). The agent's future state space is the reachable
graphs under allowed rewrites (Levin-shaped cognitive light cone; horizon in
rewrite depth). Merge without contact is outside the cone. Cauchy completion,
the manifold limit, and Ricci-CD geometry stay `missing`. MCP:
`get_rewrite_space_schema`, `measure_rewrite_information`, `future_state_cone`.

**Non-invasive brain interface** (`brain_interface.py` +
`brain_interface_build.py`) authors a wearable, not a catalogue pick.
The catalogue is a declared coupling library (EEG, MEG, fNIRS, fMRI, TCD)
plus hypothesized next-generation couplings whose spatial/temporal figures
stay `missing`. Franklin searches channel count, montage, hoop geometry and
hybrid sites, ranks on spatial resolution, safety, temporal resolution, and
cost, and compiles a headset cage + sensor sites + nape pack. Layout spacing
cannot beat the coupling floor (skull-smeared EEG is not millimetre spike
imaging). Hybrids are two instruments, not a fused inverse. Invasive arrays
and stimulation are refused. MCP: `get_brain_interface_schema`,
`list_brain_interface_modalities`, `design_brain_interface`. CLI:
`python3 -m physical_agent brain-interface`. Studio Propose on a
"brain interface" / BCI / EEG-headset goal compiles the wearable. Local
only; not a medical device; `physical_validation` stays false.

**Transducer search** (`modules/interface`, `franklin_interface` 0.2) starts
from physical couplings, not a device. The loop is mechanism → model →
predicted signal → SNR / depth / resolution / safety. v0 models ordinary
EEG, a linear focused-ultrasound beam, and the simplest acousto-electric
coupling (`Δσ/σ ≈ K_ae P`). `neural_passive` is discarded. Optoelectronics
is **scalp transduction**, not laser through skull: neural E/B → optical
property → photodetector. OPM is the existence proof (refine, not keep).
Bulk Faraday discards; Pockels lock-in is the engineering question vs
electrodes. Distinct from wearable authoring in `brain_interface.py`. MCP:
`get_interface_catalogue`, `run_interface_analyze`, `run_interface_search`.
CLI: `python3 -m physical_agent interface-search`. Studio `/modules/interface`.
Not a medical device; `physical_validation` stays false.

**Whole-brain neural field** (`modules/neuro`, `franklin_neuro` 1.8): a
ladder with a clean dividing line, not a complete brain.

**Predictive field (1–8).** Does the brain behave like this predictive
field? Prove `∂t u = F_θ[u]` on synthetic 3D PDEs; score future-state
prediction; fMRI-shaped volumes vs parcels (first paper); EEG/ECoG as
separate experiments; hidden channels; geometry ablations; unfused
`H_EEG`, `H_fMRI`; recover `ν` on a known diffusion.

**Methodological rungs (named, not 17/18).** **M1 identifiability** sits
after the observation operators: many hidden fields fit `y=Hu`, so a
point `û` is not a state. **M2 timescales** sits before cognition: EEG
ms, BOLD seconds, and plasticity cannot share one homogeneous `τ`.

**Cognition / world-model (9–16).** Does that field contain and update a
world model?

9. State estimation `y_{0:t} → û(t)` with uncertainty; human recordings missing.
10. Generalization as *separate* splits (time, trials, stimuli, sessions, subjects).
11. Stimulus-conditioned `∂t u = F(u, I)` vs an autonomous plant.
12. Slow `W`: `∂t W = L(u,W,I)` distinct from fast `u`.
13. Relational/compositional generalization: learn `f(A,B), f(A,C), g(B,D)`
    and ask whether `W` predicts unseen combinations/relations — not concept
    labels; thought decoding refused.
14. After `W_before → experience R → W_after`, predicted `ΔW` must explain
    **new behavior** on questions or situations never presented during
    learning — not merely a bigger A-probe.
15. Natural perturbation (stimulus onset) → predicted `Δu`; TMS/implants missing or refused.
16. Desired `ΔW` → experience/control trajectory. Not encoding, not
    stimulating a semantic unit, not a medical device.

Arc: field dynamics → state estimation → generalization → input-conditioned
dynamics → plasticity → semantic structure → learning → causal intervention.
Human NIfTI, FNO weights, subject MRI, relational human tests, and
safe stimulation policy stay missing. MCP:
`get_brain_field_ladder_schema`, `run_brain_field_ladder`. CLI:
`python3 -m physical_agent neuro-field-ladder --through 3` (paper),
`--through 8` (predictive), `--through 16` (cognition), `--stage m1`.
`physical_validation` stays false.

**Multiscale Brain Foundation Model** (`franklin_neuro` 1.9): BFM as
a hierarchical dynamical model — molecular ↔ cell ↔ circuit ↔ regional
field ↔ whole-brain field — with coarse-graining \(C\), lift \(A\), and
coefficient map \(G\) so \(a(x),D(x),b(x)\) come from composition.
Effective synaptic statistics, not one weight per biological synapse.
Experiments 0–6 are implemented (field discovery, nonlocal kernel,
spatial \(\theta(x)\), multimodal \(H_q\), \(G\), coarse-graining,
downward modulation). MCP: `get_fbfm_schema`, `run_fbfm_experiment`.
CLI: `neuro-fbfm --experiment all`. Spec:
`modules/neuro/franklin_neuro/foundation_model/SPEC.md`.

**Model Discovery Engine** (`physical_agent.model_discovery` v0.2): data
in → ranked executable equations out. Searches model structure (SINDy
library, evolutionary term masks, beam, BIC ensemble), not only
coefficients of a fixed network. v0.1 recovers synthetic Euler ODE/PDE
plants (oscillator, Van der Pol, Lotka–Volterra, diffusion, Burgers,
Fisher–KPP). v0.2 adds Weak-SINDy with spatial integration by parts, a
failure ladder (smear \(H\), delay, nonlocal \(K*u\), hidden \(z\),
missing drive), and an A1-like driven field when \(I\) is observed.
Latent-field discovery \(\{y_m,I\}\to\hat u\to\hat F\) is the research
target; `invention_implemented` is false. Studio: `/discover`. CLI:
`discover --benchmark all`, `discover --benchmark failure-ladder`,
`discover --continuous`. BFM is a domain application; neural fields are
one family. Not the claim “first to learn brain equations.” MCP:
`get_model_discovery_schema`, `run_model_discovery`. Spec:
`src/physical_agent/model_discovery/SPEC.md`.

**Relational motif learner** (`physical_agent.relational_motifs` v0.1):
quantize → lattice + value-paths → greedy ΔRCD on the observation graph
→ motifs of motifs. No neural net. The data-consistency functional is a
provisional rewrite-trace license, not derived from the axioms.
CLI: `rcd --benchmark all`. MCP: `get_relational_motifs_schema`,
`run_relational_motifs`. Spec: `src/physical_agent/relational_motifs/SPEC.md`.
Not a world model. `physical_validation` false.

The atlas plant (cortical, thalamic, striatal, hippocampal, cerebellar,
brainstem masses + delayed connectome) remains available via
`neuro-brain`. A cortical sheet is a geometry *option*.

---

## MCP surface

Server name: `franklin-blockmove` (`python -m physical_agent.mcp_server`).
Wire via `.mcp.json` / `.cursor/mcp.json`. Optional HTTP:
`make franklin-mcp-http`.

Tool groups (not exhaustive):

| Group | Examples |
| --- | --- |
| Task loop | `start_session`, `observe`, `execute`, `judge`, transcripts |
| Design edit | `open_design_session`, `add_part`, `mate_parts`, `declare_drive`, save/export |
| Device package | `export_device_package`, `validate_device_package`, `import_device_package`, `fork_device_package` |
| Physical validation | `get_physical_validation_schema`, `run_contact_dynamics`, `run_gait_mpc`, `generate_manufacturing_cad`, `run_hil_session` |
| Verify | `check_requirements`, `check_motion`, `analyse_session`, collisions |
| Revise / campaign | `diagnose_design`, `plan_revise`, `apply_revise`, `run_design_campaign`, `run_engineering_episode`, `run_autonomous_designer_tool`, `run_prompt_to_fab_ready`, `run_fab_ready_loop` |
| Evidence / fab | `attach_evidence`, `set_structural_fea`, `run_structural_fea`, `thin_unloaded_material`, qualification |
| Electronics | authoring tools, `evaluate_electronics`, harness package |
| Structure / codesign | articulated + actuation schemas/compilers, `compile_codesign`, `fel_compile_codesign` |
| Simulator director | `get_simulation_system_schema`, `run_simulation_episode`, `replay_simulation_episode`, `debug_simulation_episode`, `compile_simulation_contract`, `run_design_simulation_episode`; Python `SimulationDirector` for seeded typed episodes and replay |
| Project lineage | `create_project`, `open_project`, `record_project_revision`, `record_project_job`, `record_project_artifact`, document diff |
| Creative connections | `creative_search`, `formalize_hypothesis`, `critique_hypothesis`, `design_falsification_test`, `run_hypothesis_test`, `ingest_creative_catalogue`, `ingest_creative_fel_design`, `archive_candidate`, `reject_graph_edge`, graph promotion |
| Dynamics | `simulate_session`, balance, `run_locomotion_sim`, aerial |
| Harness gate | `get_harness_instructions`, `acknowledge_harness_instructions` (unlocks MCP tools and nested `@gated` library verifiers for this process) |
| Solver / intelligence | `get_solver_schema`, `run_solver_episode`, `get_physical_language_schema`, `run_physical_language_loop_tool`, `run_physical_curriculum_pipeline`, `optimize_physical_goal`, `attribute_physical_failure`, `get_control_schema`, `train_controller`, `get_gauntlet_schema`, `run_gauntlet_campaign`, `resume_gauntlet_campaign`, `get_rewrite_space_schema`, `measure_rewrite_information`, `future_state_cone`, `get_brain_interface_schema`, `list_brain_interface_modalities`, `design_brain_interface`, `get_whole_brain_schema`, `run_whole_brain_episode`, `get_brain_field_ladder_schema`, `run_brain_field_ladder`, `get_fbfm_schema`, `run_fbfm_experiment`, `get_interface_catalogue`, `run_interface_analyze`, `run_interface_search`, `get_model_discovery_schema`, `run_model_discovery`, `get_relational_motifs_schema`, `run_relational_motifs` |

Prompts: `block_move_task`, `design_machine`, `design_revise`,
`design_campaign`, `design_electronics`. Prefer a prompt that matches the job
instead of improvising a 45-minute tool walk.

Sessions are stateful. `execute` on the task loop does not reset the world.
Design edits continue from the last revision. Saying the task or design is done
does not make it so — call `judge` / `diagnose_design` / campaign status.

---

## CLI map

| Intent | Command |
| --- | --- |
| Help | `python3 -m physical_agent --help` |
| Task loop | `run-task`, `capabilities` |
| Fab-ready loop | `run-fab-ready` |
| Generic simulator | `sim-episode` |
| Design Studio | `design-studio` |
| Older studio | `studio` |
| Catalogue / samples | `catalogue`, `assemble`, `analyse` |
| Sim assembly | `sim-assembly` |
| Guides / shop | `build-guide`, `shopping-list`, `fabricate` |
| Printer-axis slice | `validate-component`, `build-scene`, `plan`, `verify`, `simulate`, `benchmark` |
| Review / export | `render-view`, `review`, `export-build-package`, `report` |
| Whole-device package | `device-package {export,validate,import,fork}` |
| Planar arm design | `design` |
| Brain interface | `brain-interface` |
| Transducer search | `interface-search` (optional extra) |
| Whole-brain field | `neuro-brain` |
| MBFM experiments 0–6 | `neuro-fbfm --experiment all` |
| Model discovery | `discover --benchmark all` (Studio `/discover`; `--continuous` worker) |
| Relational motifs | `rcd --benchmark all` (latent / hierarchy / transfer; not a world model) |
| HDL | `hdl-lint`, `hdl-vectors`, `hdl-sim` |
| MCP helper | `mcp-call` |

Outputs stay under configured allowlists (`artifacts/`, `runs/`, …). See
`docs/safety.md` and `configs/default.yaml`.

---

## Adapter registry

`adapters/registry.py` is a capability map, not a second physics engine.
Franklin paths are `wired` or `partial` at estimated fidelity. Open-stack names
(OpenFOAM, KiCad, Code_Aster, CalculiX, Capella, …) stay `missing` until a real
adapter lands. The registry refuses `physical_validation=True`.

Use `list_adapter_capabilities` before assuming a foundation is integrated.

---

## Episodes and regression without a model

**Task episodes** under `benchmarks/agent_episodes/`: recorded MCP/tool
sequences for the block-move loop. `recorded_by=model` is the only class that
counts as model recovery evidence for STATUS Q3.

**Design episodes** under `benchmarks/design_episodes/`: design transcripts that
must replay with identical digests. Geometry-preserving evidence changes use
`scripts/rerecord_design_episode_digests.py --write`. Geometry corrections that
move `scene_sha256` require `--accept-scene-change` and a stated
`scene_rerecord_reason`.

---

## Check reference (what each family answers)

`measured` = from geometry or simulator · `computed` = closed-form or standard ·
`estimated` = assumption the design has not earned · `missing` = absent.

### Geometry and fabrication

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| Constructive solids | `constructive.py` | measured | Fillets/drafts a kernel would add |
| Collision proxy | `collision.py` | computed | Over-approx; bores under-size by up to a grid cell |
| Fastener schedule | `fasteners.py` | computed | Torque nut factor scatters with finish |
| Drill schedule | `shopfloor.py` | measured | Operation order and workholding |
| 2D drawing | `drawing.py` | measured | Undimensioned features are drawn, not toleranced |
| Tolerances / fits | `gdt.py`, `fits.py` | computed | Nominal temperature; process holds class |
| Printability | printability helpers | estimated | Not a slicer |

### Mass and structure

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| Mass provenance | `materials.py`, `massprops.py` | measured | Declared mass overrides geometry by design |
| Frame FEA | `fea.py` | computed | Beam theory; local buckling excluded |
| Solid FEA | `fea_solid.py` | estimated | Tet4 stiff; stair-step boundary; design to p95 |
| Structural honesty | `structural.py` | estimated / external / waived | Not certified; not airworthiness |
| Fatigue / impact | `loads.py` | computed | Needs a real duty cycle |

### Actuation and drives

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| Drive sizing | `actuators.py` | computed | Gearbox backlash not modelled |
| Torque–speed | `actuator_physics.py` | computed | Assumes declared bus V/I |
| Thermal | `thermal.py` | estimated | Lumped nodes; airflow assumed |
| Bearings | `bearings.py` | computed | L10 excludes lube / dirt / misalignment |

### Electrical

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| Library / nets | `electronics.py`, authoring | measured / declared | Firmware behaviour |
| Completeness | `completeness.py` | measured | Existence ≠ working controller |
| Power architecture | `power_architecture.py` | computed | Ratings assume routed geometry |
| Harness | `harness.py`, `routing.py` | computed | No flex life / stiffness |

### Control and dynamics

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| WBC / balance | `wbc.py`, `zmp.py` | measured in sim | Uncalibrated contact model; flat ground |
| Locomotion sim | `locomotion_sim.py` | estimated | Not gait; not qualified |
| Estimation / accuracy | `estimation.py`, `accuracy.py` | computed | Bias, thermal, backlash separate |
| Functional safety | `functional_safety.py` | computed | Limits are author-declared |

### Determinism

| Check | Module | Evidence | Does not know |
| --- | --- | --- | --- |
| Scene / design hashes | `digest.py` | measured | Equal scene ≠ equal evidence |
| Replay | `design_session.py`, episodes | measured | Reproducibility ≠ correctness |
| Mate convention | `mate_convention.py` | measured | Catches inside-out chains only |

---

## Reading a result honestly

1. Look at the evidence column first. Estimated pass ≠ measured pass.
2. Treat missing as a finding. Empty fastener schedule usually means features
   were never modelled.
3. Ask what the check cannot see. Every row above has a “does not know” column
   on purpose.

`build_ready` means the kit/shopping story is complete enough to talk about.
`fab_ready` means readiness gates closed under their contract. Neither means
the machine is safe, certified, or physically validated.

---

## Where the code lives (short map)

| Area | Path |
| --- | --- |
| MCP server | `src/physical_agent/mcp_server.py` |
| CLI | `src/physical_agent/cli.py` |
| Design Studio | `hardware/app.py`, `hardware/ui.py` |
| Sessions / transcript | `hardware/design_session.py` |
| Assembly / mates | `hardware/assembly.py` |
| Catalogue | `hardware/catalogue.py` |
| Requirements / graph | `hardware/requirements.py`, `system_graph.py` |
| Revise / campaign | `hardware/revise_loop.py`, `design_campaign.py` |
| Evidence / fab | `hardware/evidence.py`, `fabrication_readiness.py` |
| Structural / FEA | `hardware/structural.py`, `fea_solid.py`, `topology_thin.py`, `adapters/structural_fea.py` |
| Electronics | `hardware/electronics_authoring.py` |
| Task / sim | `task/`, `sim/` |
| Shared plant lifecycle | `sim/runtime.py` |
| Simulation episodes | `sim/episode.py` |
| Simulation debugger | `sim/debugger.py` |
| Project lineage | `hardware/project.py` |
| Physical-system IR / director | `sim/physical_ir.py`, `sim/director.py` |
| Adapters registry | `adapters/registry.py` |
| HDL | `hdl/franklin_ctrl/` |
| Optional Bio (ScaleLayer) | `modules/bio/` (`franklin_bio`) — cell wired; tissue is a bioelectric-only bridge; organ is a brain BOM (atlas slots, cell-type labels; `brain` design preset); constructible design loop refuses FBA↔tissue and FBA↔brain mates; ENS/heart/organism/pattern-suit declared; public host `https://biologysimulator.org` |
| Optional Nano | `modules/nano/` (`franklin_nano`) — physics-level planner; absent engines stay missing |
| Optional Neuro | `modules/neuro/` (`franklin_neuro`) — **3D brain-field ladder** (predictive 1–8 + world-model 9–16; M1 identifiability / M2 timescales insert in scientific order) plus **MBFM** (multiscale operators through the whole-brain field; Experiment 0 is synthetic field discovery) plus **whole-brain** atlas plant; thought decoding and human stimulation refused |
| Optional Interface | `modules/interface/` (`franklin_interface`) — transducer search over physical couplings; AE neural-passive discarded; optoelectronics is scalp transduction (OPM / Pockels / Faraday), not laser through skull; not a wearable layout, not a BCI claim |
| Brain-interface authoring | `hardware/brain_interface.py` + `brain_interface_build.py` — wearable layouts over declared couplings; not a decoder |
| Agent rules | `AGENTS.md` |

For a longer map and how to extend Franklin without lying about fidelity, see
`docs/development.md`.
