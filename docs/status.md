# Implementation status

Chronological log of what landed. For **what Franklin is and how to use it**,
read [franklin.md](franklin.md). For **how to extend it**, read
[development.md](development.md).

Entries below are historical. Newer work should update those guides when
behaviour changes, and append here only what shipped and what is still missing
— without promoting estimated adapters to validated ones.

## Hosted Studio workspace

Hosted designs, uploads, and generated files use a per-browser workspace.
Local Studio continues to use the configured workstation directory.
Hosted browser sessions last for the lifetime of the server process.

## PhysIDE Drones

The airframe workspace exposes nine starting templates across fixed-wing,
hybrid, and quadcopter geometry, a live assembly and print-bed preview,
component lists, separate wing control surfaces, individual STLs and ZIP export,
and reduced-order comparison
tools. The quote form accepts printed-parts, kit, and AI-review requests.
Airframes are geometry prototypes. Structural joinery, physical assembly,
and flight validation remain open. Hosted online AI commentary requires
approved Studio accounts and a configured model provider.

## Public Studio setup page

PhysIDE serves Linux and macOS Studio setup at `/setup`. It includes a
copyable setup README for a terminal-capable coding agent, a manual install
path, and optional AI and maintenance steps.

## Public robotics roadmap (2026-12-10)

PhysIDE publishes the seven-stage civilian robotics roadmap at `/roadmap`.
The homepage and design catalog link to it. The roadmap links Small Drone
v0.1 and states that physical build and flight validation are pending.

## Public PhysIDE site refresh (2026-12-10)

The live homepage, design catalog, package page, submission form, hosting
specification, and quadcopter concept share a responsive layout. The live
design download still matches the catalog SHA-256.

## Whole-device sharing (`.fdev.zip` v0.1) (2026-12-08)

- **Spec:** `docs/device-package-spec.md` (`franklin.device_package.v0.1`, extension `.fdev.zip`, deterministic ZIP, canonical `package_sha256`, explicit 9-section `present`/`partial`/`missing`, WireViz YAML conversion, OKH v1.0 `okh.yaml` projection + unmapped fields list, strict non-upgrade invariant).
- **Engine:** `src/physical_agent/hardware/device_package.py` (`export_device_package`, `validate_device_package`, `import_device_package`, `fork_device_package`, `harness_to_wireviz_yaml`, `build_okh_manifest`) and `src/physical_agent/hardware/device_package_page.py`.
- **Surfaces:** CLI `pa device-package {export,validate,import,fork}`; MCP tools `export_device_package`, `validate_device_package`, `import_device_package`, `fork_device_package`; Studio Publish button/modal, Import `.fdev.zip`, local Fork, and `/package` viewer page (3D WebGL solid view, ORDER vs FABRICATE BOM, harness, plain-English evidence & import diff, SPDX badges, private workspace `index.json`).
- **Round-trip verified:** tested `export -> validate -> import -> re-export` with identical canonical `package_sha256` on both `aether5-v2` and `kestrel4-sub300` without hand edits, plus tamper detection (`hash_mismatch`, `package_digest_mismatch`, `unlisted_archive_file`, `unsafe_archive_path`, `invalid_spdx_license`), anti-upgrade enforcement (`evidence_upgrade_forbidden`), missing-section validation, fork lineage preservation, CLI, MCP, and Studio HTTP tests. `physical_validation` remains `false`.
- **Still missing:** public gallery or remote package hosting (`visibility: "private"` local-only), cryptographic author key signing/attestation beyond SHA-256 integrity, native KiCad schematic/Gerber visual renderer and PCB ERC/DRC runner, firmware compile/flash toolchain and external HIL test runner, and `physical_validation` closure on physical hardware.

## Hosted Studio Claude sign-in shortcut (2026-12-06)

The hosted Studio AI panel opens the local Claude Code workspace. The local
launcher connects the regular Studio AI chat to Claude Code and runs Franklin’s
proposal tools on the same machine.

## Relational motif learner v0.1 (2026-08-29)

- Spec: `src/physical_agent/relational_motifs/SPEC.md`. CLI `pa rcd`.
- MVP: quantize, lattice + value-paths, merge/diverge, RCD / ΔRCD,
  greedy licensed agglomeration, recursive coarse-grain (mean + temporal pool).
- Synthetic suite: unlabeled latent systems, objects-of-objects, embedding transfer.
- Motif search is on the **observation graph**. Unconstrained RCD on the
  lattice prefers chains, so ΔRCD there cannot discover couplings.
- `G ~ D` is a rewrite-trace + quantized-trace license vs a permutation
  null — provisional, not an axiom. `physical_validation` false.
- Still missing: axiom-derived Φ, local rewrite gradients, Studio UI.

## Transducer search / Franklin Interface v0.2 (2026-08-29)

- Optoelectronics is a first-class search: neural E/B → optical property →
  photodetector. Light stays outside the brain. Not laser → skull → neuron.
- Search space: quantity × electro/magneto/acousto-optic effect × material
  × resonator geometry × readout. Objectives include manufacturability.
- OPM: declared ~15 fT/√Hz vs typical MEG → **refine** (existence proof).
  Bulk Faraday **discard**. Pockels RF-bias lock-in **refine** (marginal at
  F=1); baseband thermal discarded. Photoacoustic through-skull discarded
  as electrophysiological BCI. Acousto-optic array multiplex still missing SNR.
- v0 models still cannot **keep**. `physical_validation` false.

## Transducer search / Franklin Interface v0.1 (2026-08-29)

- Optional extra `modules/interface/` (`franklin_interface`). Core does not
  import it. First artifact is the coupling table (electric, magnetic,
  ultrasound, acousto-electric, optical, RF, magnetoelectric).
- v0 physics: ordinary EEG dipole, linear focused ultrasound through a
  1D skull layer, simplest AE coupling `Δσ/σ ≈ K_ae P`.
- `neural_passive` is the BCI hypothesis; `injected_current` is AET, not
  a neural decoder. Verdict keep / refine / discard. `physical_validation`
  false. Not a medical device.
- CLI `pa interface-search`, Studio `/modules/interface`, MCP
  `get_interface_catalogue` / `run_interface_analyze` / `run_interface_search`.
- Still missing: 3-sphere lead field, full-wave skull, measured `K_ae`,
  subject geometry, other couplings' physics, `physical_validation`.

## A1 corpus Phase 1 (2026-08-29)

- Configure a data workspace with `A1_WORKSPACE` or `--workspace`.
  Linux root has ~9 GB free; this is not the 1 TB scratch disk.
- Phase 1 OpenNeuro total **~275 GB** (GraphQL snapshot sizes). Largest is
  ds006928 (189 GB laminar 7T). CLI `pa neuro-a1`.
- Train is delayed-envelope ridge vs persistence. Not a recovered PDE.
  `physical_validation` false.

## Model Discovery Engine v0.2 (2026-08-29)

- Equation discovery treated as a research direction, not a solved
  import. Baselines: SINDy → PDE-FIND → Weak SINDy (Messenger & Bortz
  IBP: do not form \(u_{xx}\) of \(u+\epsilon\)).
- `pa discover --benchmark failure-ladder` constructs smear \(H\),
  delay, nonlocal \(K*u\), hidden \(z\), and missing-\(I\) plants.
  Several rungs are supposed to fail. A1-like 1D driven field recovers
  when \(I\) is observed; not a subject.
- Named target \(\{y_m,I\}\to\hat u\to\hat F\) is **not** implemented.
  `invention_implemented` false. `physical_validation` false.
- Spec: `src/physical_agent/model_discovery/SPEC.md`.

## Model Discovery Engine v0.1 (2026-08-29)

- `physical_agent.model_discovery`: structure search (SINDy / Weak-SINDy /
  evolutionary / beam / BIC ensemble) on synthetic Euler ODE and 1D PDE
  plants. v0.1 gate: oscillator, Van der Pol, Lotka–Volterra, diffusion,
  Burgers, Fisher–KPP. CLI `pa discover --benchmark all` and
  `discover --continuous`. Studio `/discover`. MCP
  `get_model_discovery_schema`, `run_model_discovery`. Neural-field
  `equation_search` now calls this engine. BFM is a domain application.
  Not human data. `physical_validation` false. Spec:
  `src/physical_agent/model_discovery/SPEC.md`.

## Multiscale BFM program (2026-08-28)

- Franklin Neuro **v1.9.0**. Experiments 0–6 are implemented: field
  discovery, delayed kernel \(K\), shared \(\theta(x)\), observers
  \(H_q\), coefficient map \(G\), coarse-graining \(C\)/\(A\), downward
  gain. Operators are SINDy / lstsq / SGD on a synthetic cube.
  `pa neuro-fbfm --experiment all`. Encoder weights
  (`FoundationModelAdapter`) stay missing. `physical_validation` false.
- Spec: `modules/neuro/franklin_neuro/foundation_model/SPEC.md`.

## Brain foundation model Experiment 0 (2026-08-28)

- Franklin Neuro **v1.8**, schema `franklin.neuro.foundation_model.experiment0.v1`.
- Stage A synthetic discovery: known coupled `(u, W)` plant on a cube,
  strong-form SINDy, spatial coefficient polynomials, hashed artifact.
- Ten acceptance criteria: beats persistence and parcels, recovers the
  term set and spatial maps, long-rollout stability, fast `u` vs slow `W`,
  hidden-`W` ablation, hashed manifest.
- A pass is `SYNTHETICALLY_VALIDATED`. Encoder weights
  (`FoundationModelAdapter`) stay **missing**. `W` is not a synapse.
  FNO, Weak-SINDy, NWB/NIfTI, human data, nonlocal kernels (Experiment 1),
  and a complete brain stay missing or refused.
- Studio `/modules/neuro` FBFM panel; MCP `get_fbfm_schema`,
  `run_fbfm_experiment0`; CLI `pa neuro-fbfm`. Spec:
  `modules/neuro/franklin_neuro/foundation_model/SPEC.md`.
- Still missing: FNO/GINO weights, Weak-SINDy, human recordings, subject
  MRI, DTI, causal perturbation datasets, `physical_validation`.

## Relational cognition + named methodological rungs (2026-08-27)

- Franklin Neuro **v1.7**, schema `franklin.neuro.brain_field_ladder.v3`.
- Methodological rungs are **M1 identifiability** and **M2 timescales**
  (ids `m1`/`m2`, orders 4.5 and 8.5). Integers 17/18 are refused, not
  aliases. `run_through(8)` is still exactly stages 1–8; `run_through(9+)`
  inserts M1 and M2 in scientific order.
- Stage 13 is **relational/compositional generalization**: train
  `f(A,B), f(A,C), g(B,D)` and ask whether `W` predicts unseen `f∘g(A,D)`
  while rejecting embedding false-friends such as `f(B,C)`. Concept-template
  matching is not the metric.
- Stage 14's human criterion is explicit: `W_before → experience R → W_after`;
  predicted `ΔW` must explain **new behavior** (novel situation A+C, untrained
  question `argmax_j W[A,j]`) — a bigger A-probe is not enough.
- Stage 16 is then well-defined: desired `ΔW` → experience/control
  trajectory, not "stimulate a semantic unit."
- Dividing line: 1–8 predictive field; 9–16 world-model contents and updates.
- Still missing: human relational tests, learning studies with behavioral
  generalization, safe stimulation policy, `physical_validation`.

## Cognition bridge 9–16 (2026-08-27)

- Franklin Neuro **v1.6**: stages 9–16 in `ladder/cognition.py`. Arc:
  activity → hidden state → world-model `W` → learning → causal control.
- Methodological rungs inserted earlier in display order: **17**
  identifiability (null-space ensemble; point inverse is not a state),
  **18** multi-timescale (one τ fitted on fast `u` loses slow `z`/`W`).
- Stage 9 reports uncertainty and keeps human measurements missing.
- Stage 10 keeps time / trials / stimuli / sessions / subjects as
  *separate* benchmarks.
- Stage 16 is a toy open-loop `I`; `human_stimulation` and
  `thought_encoding` are refused.
- `run_through(8)` is still the predictive program. `run_through(16)`
  inserts 17 and 18 in scientific order.
- Still missing: human EEG/fMRI, cross-subject recordings, learning
  studies, safe stimulation policy, FNO weights, `physical_validation`.

## 3D brain-field prediction ladder (2026-08-27)

- Franklin Neuro **v1.5**: eight-stage ladder in `ladder/`. Every stage
  returns a hashed result. `complete_brain_model` is refused.
- Stage 1: learned local `F_θ(u,∇²u)` on diffusion / wave / Fisher–KPP /
  oscillator fields inside an ellipsoid. Metric is multi-step future-state
  RMSE vs persistence, across initial conditions, with a long-rollout bound.
- Stage 3 (first paper control): synthetic BOLD volumes; field vs parcels
  vs persistence. Human NIfTI / HCP stay missing.
- Stage 6: cube → ellipsoid → schematic brain mask; subject anatomy and
  anisotropic DTI stay missing.
- Studio `/modules/neuro` prediction-ladder panel; MCP
  `get_brain_field_ladder_schema`, `run_brain_field_ladder`; CLI
  `pa neuro-field-ladder --through 3`.
- Still missing: FNO/conv3d/GNN weights, human fMRI, subject MRI, DTI,
  joint EEG lead-field learning, Balloon-Windkessel, `physical_validation`.
  A synthetic pass is not a measured human result.

## Whole-brain neural field + multimodal kernel (2026-08-27)

- Franklin Neuro **v1.4**: the default plant is a **whole-brain** neural
  field — declared atlas (cortical, thalamic, striatal, hippocampal,
  cerebellar, brainstem) plus a delayed connectome of regional masses.
  `geometry=cortical_sheet` / `hybrid` remain options, not the plant.
- Observation operators stay unfused: EEG (analytic 3-sphere of cortical
  sources), ECoG (cortical-surface kernel; observation-eval only, not
  implant authoring), fMRI BOLD (canonical HRF). One hashed plant digest
  is shared. Known failures: `eeg_is_not_region_timeseries`, fused inverse,
  thought decoding.
- `run_multimodal_episode` is the reusable benchmark kernel. A brain
  foundation model is a **missing** adapter (`FoundationModelAdapter`)
  on that kernel — not a trained encoder and not the plant.
- Studio `/modules/neuro` whole-brain panel; MCP `get_whole_brain_schema`,
  `run_whole_brain_episode`; CLI `pa neuro-brain`.
- Still missing: TVB, SimNIBS, EDF/FIF/NIfTI, Balloon-Windkessel, foundation
  model weights, individual MRI, `physical_validation`.

## Lattice discretization of a continuous DMS PDE (2026-08-21)

- The PDE string stays continuum. A separate lattice samples
  Ω=[0,Lₓ]×[0,Lᵧ]×[0,L_z] at (Nₓ,Nᵧ,N_z) with Δx=Lₓ/(Nₓ−1)
  (or isotropic Δr, N=1+L/Δr). A (0.1 m)³ field at 1 mm is 101³≈10⁶
  sites and needs `allow_large`; the default cap is 64³. Resolution is an
  experimental variable (16³→32³→64³→128³). Grid-unit runs (n only)
  still record that physical L is missing.
- Finite-difference ∇² uses those spacings. This is not a lattice map,
  not CAD, and not `physical_validation`.

## Ported PDE plant: cube faces as agent I/O (2026-08-21)

- A DMS PDE can be a Cartesian **interval / square / cube** with a named
  input face and output face. Observations inject on the input section;
  the fixed readout samples the output section. `in_face` / `out_face`
  masks are in the RHS language.
- Cube Laplacian is implemented. Unstructured 3-D and Navier–Stokes stay
  missing. Periodic boundaries are refused on a ported domain (they identify
  opposite faces). Hebbian `matmul` stays 1-D.
- Readout is still not trainable. `physical_validation` stays false.

## Typed PDE systems (LaTeX or arithmetic) on the DMS ladder (2026-08-21)

- `/neural-field` accepts a **system** of first-order PDEs as whitelist
  arithmetic or a LaTeX subset (`\partial_t`, `\nabla^2`, `\frac`, greek,
  `u^{2}`). Coupled fields besides `u,e,m,v` live in `FieldState.extra`.
  Second-order time derivatives become an auxiliary velocity field.
- Compile + Tests 0–6 / milestone run on that system. Readout stays a
  **fixed** spatial threshold on the output face (or colocated `u` in the
  legacy 1-D map). Not Python `eval`, not a TeX engine, not
  equation-structure search.
- Cartesian cube with named faces is implemented. Unstructured 3-D and
  Navier–Stokes stay missing. `ΔI` is software-only.
  `physical_validation` stays false.

## Studio sculpt chrome on hosted PhysIDE (2026-08-15)

- Sculpt panel is hidden until Insert / command palette / ``B``. Scale bar
  sits above the tool row. Hosted ``https://physide.org/studio`` restarted
  after rsync of ``ui.py``.
- Still missing: a persistent sculpt session across reloads.

## LYNX 12-DoF quadruped, catalogue-limited (2026-08-14)

- Hosted Studio Gemini failed on ``tslot_extrusion`` without ``length_m``.
  LYNX was compiled without that mutator path:
  ``scripts/build_lynx_quadruped.py`` → ``designs/lynx_quadruped.json``.
- 12 DoF (abad + hip pitch + knee), 8× Robstride 06 + 4× AK10-9, 210 mm
  links, 0.32 m hip, 12S pack, Jetson, IMU, dual CAN, radio, GNSS, 75 nets.
  Camera solids are envelopes; optical calibration is missing.
- Spot-class 14 kg payload and 0.70 m hip are **unmet**: orderable catalogue
  actuators do not hold that stance. ``physical_validation`` stays false.
  ``fab_ready`` is false (exports, DFM, supply, duty schedule, packaging
  overlap of integrated actuator housings).
- Display-solid mass (~84 kg) is not the bought-parts budget (~17 kg).

## Sculpt is opt-in, not always on the viewport (2026-08-14)

- `#sculptPanel { display: flex }` was beating the `hidden` attribute, so the
  brush panel sat on the viewcube in every session. `#sculptPanel[hidden]`
  now hides it until sculpt mode is on.
- The Sculpt button left the always-on tool row. Open it from Insert →
  Sculpt printed part, the command palette, or `B`.
- The graphical scale bar sits in the `#tools` column above the buttons
  instead of at a fixed `bottom` that landed inside the tool row.
- Still missing: a persistent sculpt session across reloads without
  reopening the panel.

## Bio organ BOM + Neuro brain model / semantic space (2026-08-14)

- Franklin Bio **v1.5**: `compile_brain_organ` emits atlas slots and
  cell-type labels; design preset `brain` places `organ_brain` +
  parcellation + population labels + declared-missing perfusion. Mating
  FBA to the organ (`cell_organ`) stays rejected. CLI `franklin-bio
  organ|brain`. Studio `/modules/bio` preset `brain`.
- Franklin Neuro **v1.3**: ingest hashed records for EEG/MEG/fNIRS/BOLD/
  spikes/connectome/atlas/semantic graphs (JSON/CSV; FIF/EDF/NIfTI
  missing). `semantics/` is the dedicated world-model layer: declared
  region→concept map, linear readout, hypothetical ≠ fact. `models/brain.py`
  composes atlas + one plant + recordings + semantics. Known failures:
  `region_concept_map_missing`, `eeg_is_not_region_timeseries`,
  thought-decoding claimed. Agent cartoon still lists
  `semantic_space_of_the_brain` as missing on *that* object.
- Research note: `docs/research/semantic-space-brain.md`. Not rewrite
  space, not Poincaré retrieval, not thought decoding.
- Still missing: learned maps, real EDF/FIF/NIfTI, individual MRI, TVB,
  SimNIBS, a thought-content decoder, `physical_validation`.

## Problem Solver working memory + geometry judge (2026-08-13)

- `hardware/problem_solver.py`: MVP 0 goal-directed working graph. Candidate
  states are deltas; invalid worlds are pruned with a reason; provenance and
  a hashed reasoning trace are first-class. Ball-color fixture: observe
  `Red.empty` and eliminate Red; the colour assignment stays hypothetical and
  does not become a world-model fact. Capacity knobs
  (`max_candidate_states`, `max_search_depth`, …) are experimental variables.
  LLM is a candidate generator, not the loop; unit tests do not call one.
- `hardware/geometry_judge.py`: AABB judge after `solve`. Mate-graph
  connectedness is not success. Findings: `parts_pile`,
  `multiple_world_roots`, `mated_bodies_separated` with measured / required /
  residual. Interposed ``_drive_`` stack mates are skipped (they occupy the
  joint). Studio Propose runs it on the staged assembly and feeds the
  residual into one fault-revise turn.
- MCP: `get_problem_solver_schema`, `run_problem_solver`, `judge_geometry`.
  CLI: `problem-solver --fixture ball-color`.
- Still missing: Studio debugger UI, learned search policy, FEL-native
  state, embedding retrieval, `physical_validation`.

## Non-invasive brain-interface authoring (2026-08-13)

- `hardware/brain_interface.py` + `brain_interface_build.py`: Franklin
  authors wearable layouts (channel count, montage, hoop geometry, nape
  pack) over a declared coupling library (EEG, MEG, fNIRS, TCD). Catalogue
  rows are physics floors; layout Nyquist cannot beat skull smearing.
  Rank: spatial, safety, temporal, cost. Hybrids sum cost and do not invent
  a fusion operator. The winner compiles to a headset assembly.
- MCP: `get_brain_interface_schema`, `list_brain_interface_modalities`,
  `design_brain_interface`. CLI: `brain-interface`. Studio Propose on a
  BCI / EEG-headset / brain-interface goal.
- Invasive arrays, stimulation, thought decoding, ISO 10993, and
  `physical_validation` stay refused or missing.
- Still missing: subject-specific lead fields, manufacturer quotes, FDA/IEC,
  a fused inverse, a thought-content decoder.

## Studio 3-DoF arm is one machine in the viewport (2026-08-13)

- Serial-arm architecture is a vertical pedestal, base yaw about Z, then
  pitch about Y along reach. Alternating Z/Y/Z is gone.
- Studio Propose sets ``drive_policy.install_modules: false``. Interposed
  NEMA/strain-wave stacks were standing each link off along the joint axis;
  dress already supplies joint housings. Fab-ready co-design still installs
  modules by default.
- A full-replace proposal (``compile_codesign``) hides the live demo and
  draws the candidate with dress colours, then frames its AABB. Uniform
  green "added" ghosts are gone.
- Tests now require consecutive link AABBs to nearly touch, not only a
  connected mate graph.
- Still missing: a UR/KUKA product, installed drives on the Studio preview,
  ``physical_validation``.

## Public research notes (2026-08-13)

- `/research` is a public working-note board (`docs/research/` +
  `hardware/research_notes.py`). It is not the product handbook
  (`/reference`) and not evidence. Manifest rows that claim
  `physical_validation: true` are refused.
- Seed notes: how to post, and rewrite space as **not** the semantic
  space of the brain. Semantic-space / brain work belongs as a new
  markdown note, not as an upgrade of `rewrite_space.py`.
- First cut of that note now exists (`semantic-space-brain.md`) as a
  declared mapping plus linear readout. It does not close
  `physical_validation`.
- Served **before** the Google / invite gate so physide.org visitors can
  read notes without signing in. Login page, landing, and science-page
  headers link here.
- Still missing: a write UI, citations on computed results. The first
  brain semantic-space note exists and stays `physical_validation: false`.

## Studio chrome refresh (2026-08-13)

- Help → AI mode was a dead menu item (`data-cmd="mode-ai"` with no
  ``MENU_ACTIONS`` handler). It now calls ``setStudioMode("ai")``.
- Studio chrome: 48px header, segmented mode switch, quieter header lab
  buttons so Save stays the only filled CTA, glass menus/dialogs/command
  palette, pill command trigger, chat-shaped AI rail.
- Landing and science pages load the bundled Syne / IBM Plex faces they
  already named (they were falling back to system fonts). Hero is a
  two-column panel with a CSS industrial-arm mark matching the dress
  palette. Appearance only — verifiers unchanged.
- ``/`` no longer 500s when ``landing.py`` is missing from the process's
  package path (hosted partial copy of ``app.py``). The studio loads it as
  a sibling file, then a chooser fallback.
- The public demo uses the same sign-in styling as Studio.
- Public research board live at ``https://physide.org/research`` (no
  Google). ``docs/research/`` rsynced with the renderer.

## Industrial dress on generated morphology (2026-08-13)

- Generated functional morphology is no longer a stack of boxes. Default
  ``envelope_style="industrial"`` compiles joint housings (sized to
  ``interface_outer_radius_m``, which co-design adapts to reducer OD), a
  polymer cover and accent ring, a tapered/round link that fairs into those
  modules, and a ``cable_exit`` site on every revolute child.
- Studio Propose of a 3-DoF arm reaches the viewport: each link scene asset
  has triangles, the industrial palette, and nylon covers on aluminium
  housings. Beams overlap their own housing so they read as one product.
- ``mechanism_dress.py`` uses cone/tube/cylinder primitives in the Python
  solids kernel. Explicit articulated IR is unchanged. ``envelope_style="prism"``
  keeps the rectangular envelope for tests.
- Studio chrome: glass HUD/tool overlays, two-tone mark, teal accent option,
  landing hero. Appearance only — verifiers unchanged.
- Known failure: housings that consume the link span.
- Still missing: fillets, casting splits, real cable channels through the
  bore, manufacturer skins, lofted B-rep. This is estimated dress, not a
  released industrial robot. ``physical_validation`` stays false.

## Bio constructible design loop (2026-08-13)

- ``franklin_bio`` 1.4.0: ``design/`` is the CAD loop the solvers were missing.
  Named parts, explicit couplings (wired / missing / rejected), ``check_design``
  typed faults, assumption BOM, experiment sheet of runnable falsifiers,
  knockout delta. Specs are hashed.
- Known failures: ``metabolism_tissue`` → ``undeclared_coupling``;
  ``tissue_em`` → ``missing_coupling``; unknown knockout; asserting
  ``physical_validation``.
- Studio: ``/modules/bio`` leads with Check design / BOM / Experiment sheet.
  ``POST /api/modules/bio/design``, ``GET`` catalogue / BOM / experiment-sheet /
  intervention-delta. CLI: ``franklin-bio design|bom|experiment|delta``.
- Still missing: signalling, replication, perfusion, multicell, ECM,
  ``tissue_em_coupling``, ENS/heart packs, coupling cell ↔ tissue ↔ organ.
  ``physical_validation`` and ``multi_scale_validation`` stay false.

## Studio: connected 3-DoF arm, terrain clear, zoom slider (2026-08-12)

- ``wants_serial_arm`` / ``serial_arm_codesign``: a "3 DoF arm" goal stages
  ``compile_codesign`` as one kinematic chain, not three free modules.
- Propose / Build-from-goal **skip the LLM design tree** for serial-arm and
  hand+arm goals. A configured Flash-Lite was still staging N joint modules.
- Design tree: ``disconnected_mechanism`` when two or more parts have world
  poses and no mates, and when two or more ``add_revolute_joint`` compounds
  are selected.
- Terrain **Remove** is on the tool row; toggle-off and Remove splice
  ``kind: null`` and cancel in-flight generates.
- Visible scrollbars on overflow panels and the tool row; viewport Zoom
  range slider (Design Studio and the older PIDE).
- Still missing: a configured LLM that authors a correct catalogue chain
  without codesign. Hosted PhysIDE does not pick this up until the tree is
  copied to the box. ``physical_validation`` stays false.

## Rewrite space: information (RCD) and future-state cone (2026-08-12)

- `hardware/rewrite_space.py`: project a `WorldModel` to a finite directed
  graph; allowed rewrites (merge only with contact, split as a neighbour
  cover, add-from-input); **rewrite-compression density** (extent per rewrite)
  with fixtures `emc2` > `small_talk` on RCD and the reverse on naive pattern
  count; **cognitive light cone** as BFS of allowed rewrites (rewrite depth).
- MCP: `get_rewrite_space_schema` (open), `measure_rewrite_information` and
  `future_state_cone` (harness-gated).
- Still missing: Cauchy completion of the rewrite metric, smooth-manifold
  limit, Ricci-CD geometry, biological/morphogenetic light cone.
  `physical_validation` stays false. This is not the semantic space of the
  brain and not Shannon bits.

## Agent cartoon, tissue bioelectric, declared pattern-suit (2026-08-12)

- ``franklin_neuro`` 1.2.0: ``divgrad(D, V)``, frozen fields, per-field
  initials (tubes/islands/ring/gradient), named ``agent`` example, and
  ``simulate_agent`` with a 10-equation constitutive set plus a motif
  merge/diverge log. Merge without contact is refused. Known failure:
  isotropic smear vs High-D tubes.
- ``franklin_bio`` 1.3.0: tissue scale is a **bridge** for bioelectric only
  (scramble-and-restore sheet). Pattern-suit adapter stays unavailable.
  WCM is not coupled. ``multi_scale_validation`` false.
- Studio: ``POST /api/modules/neuro/agent``, ``GET /api/modules/neuro/agent-equations``,
  ``POST /api/modules/bio/tissue``, ``GET /api/modules/bio/pattern-suit``.
- Still missing: folded cortex / MRI / TVB / SimNIBS; tissue perfusion /
  multicell / ECM; ``tissue_em_coupling``; ENS/heart packs; coupling cell ↔
  tissue ↔ organ; moving Neuro under ``franklin_bio.organs.brain``.
  ``physical_validation`` stays false.

## Brain as first organ (2026-08-12)

- ``franklin_bio`` 1.2.0: organ scale is a **bridge** for organ ``brain``.
  Catalogue also names ``enteric`` and ``heart`` as declared missing.
- Tissue is a bioelectric-only bridge as of 1.3.0; organism stays declared.
  No organ mechanics / perfusion invented.
  ``multi_scale_validation`` false. Neuro tools still ship as the Neuro extra
  until a package move.
- Still missing: tissue perfusion / multicell / ECM; ENS/heart packs;
  coupling cell ↔ organ; moving ``franklin_neuro`` under
  ``franklin_bio.organs.brain``.

## Franklin Neuro v1.1 — equation compiler (2026-08-12)

- Optional ``franklin_neuro`` bumped to ``1.1.0``. Researchers type a neural-field
  equation (``du/dt``, ``d2u/dt2``, ``conv``, ``laplace``, ``delay``, ``S``);
  a restricted compiler integrates it on a periodic square sheet. No Python
  ``eval``. Named examples: Amari bump, Wilson–Cowan, damped wave.
- Studio ``/modules/neuro`` leads with the equation editor.
  ``GET /api/modules/neuro/field-examples``, ``POST /api/modules/neuro/field``.
  Robinson spectrum / structural / localisation / forward tools remain.
- Known failures: injection, unknown names, empty equations, missing kernels,
  undeclared fields, ``FITTED_TO_SPECTRA`` breaking spectral independence,
  ``dt`` past the stability hint.
- Still missing: folded cortex, individual MRI, TVB connectome, SimNIBS.
  ``physical_validation`` stays false. Geometry class is ``periodic_square_sheet``.

## Welcome overlay + honest Build failure (2026-08-12)

- Welcome card hides in AI mode, while proposal ghosts are staged, when the
  scene is non-empty, and after dismiss (× / Esc). `refresh()` no longer
  re-shows it solely because the live assembly is empty.
- Build from goal no longer substitutes Part-0 serial-arm boxes when a
  configured LLM fails the design tree. Offline (no LLM) still uses Part-0.
- `physical_validation` stays false.
- Still missing: a tree the free Flash-Lite model can fill reliably in one
  turn; the overlay fix does not make the model better at kinds → parts →
  placement.

## LLM design tree for Propose (2026-08-12)

- Studio AI `propose_design_tree`: kinds of parts → specific catalogue
  builders → placement (parent + ports or world pose). Franklin validates
  each node against the context-pack catalogue and compiles mutators.
  One-shot `batch_design_tools` is rejected (typed `skipped_tree` fault).
- Known failures: empty layers, invented builder, invented port, compound
  with no kinds, compound that leaves declared kinds unfilled.
- Offline Propose still uses `morphology_brief` / arm+hand `compile_codesign`.
- `physical_validation` stays false.
- Still missing: multi-turn expansion (one kind at a time) if a single nested
  fill is too hard for the free model; motor/thermal revise mutators; live
  MCP agent.

## Biology Simulator public host (2026-08-12)

- **Live:** `https://biologysimulator.org` (and `www` → apex) shares the
  PhysIDE Studio origin. `/` on that host is Franklin Bio, not the PhysIDE
  chooser. `physide.org` stays canonical for PhysIDE.
- Same Google + invite gates. Google Cloud OAuth client must list
  `https://biologysimulator.org/auth/google/callback` (and the origin).
- No new compute. Unknown Host headers cannot mint an OAuth callback.
- `physical_validation` stays false.

## Local-first product; physide.org is a demo (2026-08-12)

- Product is a local checkout: ``make design-studio`` / MCP on the user's
  machine. ``https://physide.org`` serves a limited public demo.
- ``FRANKLIN_STUDIO_PROFILE=demo|workstation`` (default workstation). Demo
  landing tells visitors to install; Studio shows a “Limited demo — run
  locally” chip. Hosted bootstrap / refresh-env / compose set ``demo``.
- A paid cloud kernel is not offered yet. The August “no install required”
  lock is superseded. ``physical_validation`` stays false.
- Still missing: installer / ``.dmg``; billed hosted compute; deploying this
  copy to physide.org (not done in this change).

## Fail-and-fix loop + local shop kit (2026-08-12)

- ``apply_revise`` mutators: ``joint_travel_min`` (existing), ``reach_span_min_m``
  via nearest prismatic ancestor, ``link_length_min_m`` via free ``length_m`` /
  driving parameter. Revolute-only reach and expression-driven lengths stay
  plan-only. Prismatic widen rebuilds a free ``travel`` parameter so rail/beam
  follow. Never weakens requirements. ``physical_validation`` stays false.
- Computed travel/length stamps ``franklin_geometry`` citations (Franklin ran
  the arithmetic; not a handbook excerpt).
- Campaign goal ``shop_kit_linear_axis`` plus ``emit_shop_package`` writes a
  zip under the campaign workspace (**local disk, no S3**).
- Studio AI runs deterministic ``apply_revise`` on a successful dry-run preview
  with no extra LLM turn. AI rail **Revise contracts** calls ``POST /api/apply-revise``.
- Shop kit download: ``GET /api/shop-package`` and
  ``GET /api/prompt-to-fab-ready/package``. Size-capped zip; meshes >512 KiB
  omitted. Cached by ``design_sha256`` so repeat clicks do not re-run fab
  gates.
- Still missing: live multi-hop MCP agent; kerf CAM / DXF import; manufacturer
  continuous torque; gait / HIL / ``physical_validation``; S3 (intentionally
  not added — cost).

## Studio AI dry-run fault-aware revise (2026-08-11)

- After a non-hollow ``llm_tool_batch`` dry-run fault, Propose / Build harness
  attempt **one** LLM revise with the fault text + assembly rules (no invented
  ``joint_base``; create parts before mates; prefer ``compile_codesign`` for
  multi-DOF arms when allowlisted).
- ``mate_parts.joint`` schema enum is ``fixed|prismatic|revolute``;
  ``joint_axis`` is ``x|y|z``. Context pack + system prompt carry short
  assembly rules.
- If revise still fails: Propose → ``morphology_brief`` fallback (honest);
  Build → Part-0. Not stuck ``ok=false`` on unknown joint alone.
- ``physical_validation`` stays false.

## Studio AI nested anyOf batch tool schema (2026-08-11)

- Root cause of hollow ``arguments: {}`` on Gemini free Flash-Lite: open
  ``{type: object}`` with no nested ``properties``/``required``.
- ``openai_batch_tool_spec`` now uses per-tool ``anyOf`` variants
  (``enum: [tool]`` + nested ``arguments`` properties from
  ``BATCH_TOOL_ARGUMENT_PROPERTIES`` / ``BATCH_TOOL_REQUIRED_KEYS``).
- Omit JSON Schema ``maxItems`` on ``calls`` (Gemini OAI-compat 400 on this
  payload); server still caps via ``validate_tool_batch``.
- HTTP 400 on the anyOf mega-schema falls back to
  ``openai_batch_tool_spec_flat`` (union properties; required still
  server-side). Legacy ``arguments_json`` still parses.
- Live probe (``gemini-3.1-flash-lite``): Propose ``2 DOF arm`` returns
  filled keys; dry-run may fail for real builder args (e.g. missing
  ``length_m``), not hollow ``{}``. Model pin unchanged (free).
- ``physical_validation`` stays false.

## Studio AI mate ports in context pack (2026-08-11)

- ``build_ai_context_pack`` catalogue builders include ``ports`` (mate port
  ids from the same catalogue/printed/machined part definitions
  ``mate_parts`` uses). Session instances also list live ports. Slim
  truncation keeps ports. System prompt forbids inventing ``base``/``tip``
  unless listed. Optional one LLM revise after dry-run mate-port faults.
- ``physical_validation`` stays false.

## Studio AI batch_design_tools uses arguments_json (2026-08-11)

- Superseded by nested anyOf schema (see entry above). ``arguments_json``
  remains a parse-compat path only.

## Studio AI hollow-batch guard + Build harness-first (2026-08-11)

- Propose clears hollow/incomplete ``batch_design_tools`` arguments (optional
  one retry with a filled catalogue few-shot), then falls back to
  ``morphology_brief`` — never presents ``kind=llm_tool_batch`` for empty args.
- Build from goal tries inventory + LLM harness dry-run first; Part-0
  ``run_prompt_to_fab_ready`` remains the honest fallback. Progress stages
  distinguish harness vs part0. ``physical_validation`` stays false.

## Temporary open auth for hosted PhysIDE (2026-08-12)

- Opt-in ``FRANKLIN_AUTH_OPEN=1`` (alias ``FRANKLIN_AUTH_DISABLED=1``) skips
  Google OAuth and invite for Studio UI + ``/api/*``. Google/invite routes stay
  installed; unset/``0`` restores gates. Local studio unchanged when unset.
- Temporary MVP open access — not a permanent auth model. See
  ``docs/continuing.md`` and ``deploy/README.md`` for enable/disable commands.

## Studio AI mode progress feedback (2026-08-11)

- Propose / Build from goal / Apply publish a ``progress`` trail
  (``franklin.studio_ai_progress.v1``): real stages with labels, status, and
  elapsed ms — not decorative spinners.
- Live poll: ``GET /api/ai-mode/progress`` (also embedded in
  ``/api/ai-mode/status`` and ``/api/prompt-to-fab-ready/status``). Session
  ``ai_progress`` updates while the request runs so the AI rail can show the
  current stage.
- AI mode UI: progress panel + elapsed timer; buttons disabled in flight;
  finished trail echoed into the chat log. ``physical_validation`` stays false.
- Still missing: SSE token streaming for commentary; full async job queue when
  runs exceed reverse-proxy timeouts.

## Studio AI inventory-first context pack (2026-08-11)

- Before each Propose LLM turn, ``build_ai_context_pack`` injects tools +
  catalogue builders (with mate ``ports``) + session state + AI constraints
  into the Flash-Lite prompt (``studio_ai_harness.py`` / ``studio_ai_mode.py``).
- Catalogue is never empty: all placeable catalogue/printed/machined builders
  are listed; dimension-table ``spec:*`` rows use category counts + capped
  examples with ``truncated: true`` when not fully enumerated.
- Still one-shot ``batch_design_tools`` dry-run + digest-gated Apply — not a
  live multi-hop MCP agent. Allowlist unchanged (no evidence/HIL/waiver).
- Unit coverage in ``test_studio_ai_harness.py`` + ``test_studio_ai_mode.py``.

## Hosted Gemini free model → 3.1 Flash-Lite (2026-08-11)

- Verified the OpenAI-compatible endpoint with ``gemini-3.1-flash-lite``.
- Endpoint:
  ``https://generativelanguage.googleapis.com/v1beta/openai/``.
- Host caps remain ~20/h ~100/d; Google free-tier RPM/RPD still apply per project.
- ``gemini-2.5-flash-lite`` returns 404 for new users; ``gemini-2.0-flash`` /
  ``gemini-1.5-flash`` retired. Pro stays off free MVP. ``physical_validation``
  unchanged (sim/fab_ready ≠ physical).

## DXF as first-class export (2026-08-11)

- Shared CAD format map in ``hardware/cad_formats.py`` (``.dxf`` →
  ``image/vnd.dxf``; ``application/dxf`` alias). Import stays STEP/STL only.
- ``DesignSession.export_dxf`` + MCP ``export_design_dxf`` + Studio
  ``/api/export-dxf`` and File → Export DXF profiles. Reuses
  ``export_assembly_dxf`` (pure-Python R12; no ezdxf).
- Return declares ``fidelity=estimated``, ``physical_validation=false``.
- Evidence kind ``export_dxf`` may satisfy ``exports_present`` when attached.
- Still missing: DXF import, kerf/toolpaths, freeform B-rep sectioning.

## Studio AI Propose mini-harness (2026-08-11)

- ``studio_ai_harness.batch_design_tools``: LLM emits ≤12 allowlisted design
  mutators; Franklin dry-runs as one digest-gated proposal (not a live MCP
  agent loop). Evidence / HIL / waiver tools stay off the allowlist.
- ``studio_ai_mode`` prefers that path when ``FRANKLIN_LLM_*`` is set; otherwise
  (or on empty/invalid batch) falls back to deterministic ``morphology_brief``.
- Unit coverage in ``test_studio_ai_harness.py`` + ``test_studio_ai_mode.py``.
- ``physical_validation`` stays false; model tool plans are proposals only.

## Hosted PhysIDE invite code + open Google (2026-08-12)

- Hosted auth remains **Google OAuth** for identity.
- Shared beta gate: ``FRANKLIN_INVITE_CODE``.
  After Google, user enters the invite once; cookie ``franklin_invite``.
  Empty/unset invite → no gate (local stays easy).
- Optional ``FRANKLIN_AUTH_ALLOWLIST``: when empty, any Google user who also
  has the invite may enter. Invite is a casual spam filter, not a security
  boundary; determined abusers with the code can still hit the small VM.
- AI mode findability: header **Design | Simulate | Build | AI**, welcome
  “Open AI mode”, Help → AI mode. Propose / Build from goal work without an
  LLM key; commentary needs ``FRANKLIN_LLM_*``.

## Hosted PhysIDE in-app Google OAuth (2026-08-12)

- Hosted auth is **in-app Google OAuth** (`studio_auth.py`, `/auth/google/*`,
  cookie `franklin_auth`). Local studio leaves `GOOGLE_CLIENT_*` unset.
- Shared `?gate=` remains off unless `FRANKLIN_SHARED_GATE_FALLBACK=1`.
- Morphology proposals and fab_ready stay offline-capable.

## Hosted prompt→fab_ready Phase A (2026-08-11)

- Cookie `franklin_sid` → isolated `EditSession` / pending proposal /
  `.studio/<sid>/` workspace (`hardware/studio_sessions.py`).
- Studio API: `POST /api/prompt-to-fab-ready`, `GET …/status`, `GET /api/session`;
  binder `studio_prompt_fab.run_studio_prompt_to_fab_ready` over
  `run_prompt_to_fab_ready` with digest-gated Apply staging.
- AI mode UI: **Build from goal** + honest fab_ready status panel (causes /
  capability unmet|missing; `physical_validation=false`).
- Still missing: package download button, rate limits,
  Google IdP OAuth client paste, real LLM API key in SSM, per-user S3
  prefixes (optional). Live stage progress for Propose/Build/Apply is shipped
  (pollable `progress` trail); full async job queue when runs exceed proxy
  timeouts is still open.

## Bio ScaleLayer registry v1.1 (2026-08-11)

- ``modules/bio/franklin_bio/core/scale.py``: ``ScaleLayer`` ladder
  (subcellular → cell → tissue → organ → organism), ``DeclaredScale``,
  ``ScaleRegistry`` / ``standard_scale_registry``.
- Cell **wired**; expression recorded as the subcellular→cell **bridge**;
  tissue / organ / organism **declared** with provides + reason (no organ twin).
- ``multi_scale_validation`` and ``physical_validation`` stay false.
- Viewer scale switcher greys out declared layers; ``/api/scales`` + model
  payload; ``franklin-bio info`` includes the registry.
- Still missing: tissue perfusion / multicell coupling; organ physiology;
  any multi-scale validation evidence; replication / signalling submodels.

## MorphologyBrief hand+arm + capability gates (2026-08-11)

- ``hardware/morphology_brief.py``: parse dextrous / multi-finger + arm prose
  into ``MorphologyBrief`` + ``CapabilityBrief``; emit branched
  ``architecture_intent`` (arm → palm → fingers).
- Autonomous path: ``_arm_with_hand_codesign_source`` before serial ``auto_arm``;
  stamps ``dof_count_min`` / ``grasp_dof_min`` / ``reach_span_min_m`` /
  ``stands_with_payload_kg`` / ``fingertip_force_min_n`` after codesign.
- New requirement kinds ``grasp_dof_min`` and ``fingertip_force_min_n`` —
  fingertip force stays unevaluated until end-effector evidence exists.
- Kit fab loop gates on capability rows so a hand brief cannot fab-green as a
  1-DoF arm. ``physical_validation`` remains false.
- Still missing: real fingertip-force / grasp qualification evidence;
  anthropometric claims (intentionally absent); SSE token streaming for AI
  chat commentary.

## Design Studio AI mode (2026-08-11)

- Opt-in **AI** mode beside Design / Simulate / Build (cockpit stays default).
- Left: chat rail (``studio_ai_mode.propose_from_goal``); right: existing
  WebGL viewport + validation + AI proposal panel (morphology / capability).
- ``GET /api/ai-mode/status``, ``POST /api/ai-mode/chat``; Apply/Reject reuse
  digest-gated ``proposal_apply`` (``compile_codesign`` added to mutators).
- ``FRANKLIN_LLM_URL`` optional; unset → honest unavailable, offline
  MorphologyBrief proposals still stage. When set, Propose may use the
  ``batch_design_tools`` mini-harness (see entry above). No CDN; no invented
  evidence; ``physical_validation`` stays false.

## Franklin Neuro v1.0 — analytic source imaging (2026-08-11)

- Optional ``franklin_neuro`` bumped to ``1.0.0``: analytic three-sphere
  ``LeadField``, MNE/LORETA baselines, field-informed atom inverse, synthetic
  recovery judge proving better-than-LORETA on pinned metrics only.
- Gaussian ``project_to_scalp`` kept as coherence-filter demo; SimNIBS adapter
  still refuses. No clinical claim; no ``physical_validation``.
- Still missing: SimNIBS / individual MRI forward; real EEG datasets; anything
  beyond synthetic recovery for inverse claims.

## Prompt→fab_ready morphology coverage (2026-08-10)

- Aerial token ``quad`` no longer steals ``quadruped`` (word-boundary /
  ``quadcopter``/``quadrotor`` only).
- Serial-arm default reach scales with DoF so 6-DoF kits survive joint
  clearances.
- New seeds: rotary indexing table; four-leg quadruped (hip+knee per leg).
- Measured: 6-DoF arm, rotary table, quadruped, linear, wheeled, biped →
  ``fab_ready``; drone remains honest ``shop_only`` (aerial Part-0 / release
  still open). ``physical_validation`` false.
- Still missing: aerial fab_ready / airworthiness; gait / HIL; grounded
  wheel/caster SKUs.

## Prompt→fab_ready robotics coverage (2026-08-10)

- Prismatic kits stamp Drive continuous from catalogue frameless BLDC
  (``declared``, not stepper holding). Harness AWG sizes driver buses for
  switched/plant current. Kit-bag parking stays near the machine AABB so
  voltage-drop checks are not false failures from 2.5 m world parking.
- Wheeled / differential-drive goals seed a free-standing two-hub chassis
  (mechanism domain) instead of falling through to generic with no assembly.
- Measured ``run_prompt_to_fab_ready``: linear axis, gantry, wheeled base,
  biped → ``fab_ready`` + ``shop_buildable``; ``physical_validation`` false.
- Still missing: gait / HIL / ``physical_validation``; grounded wheel/caster
  SKUs (hubs remain fabricated segments).

## Dotted-id electrical nets (2026-08-10)

- ``analyse_electrical`` / harness consumers parsed ``instance.port`` on the
  *first* ``.``, so hierarchical ids like ``carriage.link_1_linear_motor``
  looked unconnected even when nets were correct — false ``electrical_*``
  causes blocked linear-axis prompt→fab_ready.
- Fix: ``parse_endpoint`` / ``endpoint_instance_id`` use ``rsplit``; fab revise
  also triggers on ``electrical_reaches_*``.
- Measured after fix: linear axis seed 1 → ``shop_only`` with only
  ``continuous_torque_missing`` (honest); biped seed 3 still ``fab_ready``.
- Still missing: manufacturer continuous on steppers; gait / HIL /
  ``physical_validation``.

## Task-shaped fab_ready loop (2026-08-10)

- ``run_fab_ready_loop`` / ``run_prompt_to_fab_ready`` mirror ``run-task``:
  judge Part-0 fab_ready → revise typed causes → re-judge.
- MCP: ``run_fab_ready_loop``, ``run_prompt_to_fab_ready``; CLI: ``run-fab-ready``.
- Kit emission runs the loop once (not a one-shot revise then a second loop).
- Measured via ``run_prompt_to_fab_ready``: short biped seed 3 →
  ``shop_buildable`` + ``fab_ready`` (status ``success``, ``physical_validation``
  false). Linear axis seed 1 → ``shop_only`` after dotted-id electrical fix
  (only ``continuous_torque_missing`` remains — honest). 3-DOF arm seed 2 →
  ``fab_ready`` via loop recovery.
- Still missing: manufacturer continuous on steppers; gait / HIL /
  ``physical_validation``.

## Prompt→fab_ready packaging + fab-gate revise (2026-08-10)

- ``close_fab_readiness`` packages joints, clears drive-module stack
  interference, declares prismatic Drive IR, mates kit-bag electricals, scrubs
  orphan PSUs.
- Kit emission applies the fab_ready loop on remaining typed fab causes after
  deferred evaluate.
- Measured: short biped seed 3 now ``shop_buildable`` + ``fab_ready``; linear
  axis reaches ``shop_buildable`` (full fab still blocked on stepper
  ``continuous_torque_missing`` — honest, not invented).
- Still missing: manufacturer continuous on steppers for linear full fab_ready;
  gait / HIL / ``physical_validation``.

## MCP harness ack ↔ library gate (2026-08-08)

- ``acknowledge_harness`` now calls ``mark_oriented``, so MCP acknowledgement
  unlocks both the transport gate and nested ``@gated`` verifiers.
- Regression: ``test_mcp_style_acknowledge_opens_library_gate``.
- Still required: restart a long-lived MCP process after deploy so it loads
  this code (and any new tools such as ``run_autonomous_designer_tool``).
- Still missing: releasable / ``fab_ready`` / ``physical_validation`` drones —
  provisional shop kits remain the honest aerial outcome.

## Catalogue: smaller batteries via auto-add family (2026-08-08)

- ``generate_humanoid_catalogue`` battery-pack **auto-add family** fills the
  modular S×Ah grid (modelled, ``available=False``) from transcribed anchors.
- Eight smaller modular ``real_component`` packs (3S–13S, 0.85–5 Ah) so aerial
  inventory is no longer floored at ~1.35 kg / 10 Ah.
- Hardware builders: extra cell sizes (10440…20700) and ``battery_pack``
  presets; default pack is 6S 1.35 Ah rather than 10 Ah.
- Still missing: scraped vendor SKUs for those small packs; stock/price.

## Autonomous designer morphology + claim honesty (2026-08-08)

- Free-standing humanoid/biped seeds expose ``body_plan`` segments as FEL
  components (``seg_*``), not only ``system``/``mechanism``.
- Goal mass / height tokens feed ``payload_kg`` and ``height_m``; walk/carry
  language adds ``locomotion_hold`` / ``locomotion_walk`` / ``payload_capacity``
  with ``demands=simulated``. Hold attaches from ``simulate_free_base_hold``;
  tip-load carry from ``mjcf.simulate_assembly``; walk from
  ``walk.execute_plan`` when ``run_walk_check`` (default true).
- Full ``fab_ready`` fails on never-checked supply / never-screened DFM.
  ``fab_close`` now stamps catalogue supply reviews (``status=unknown``, stock
  not queried) and declared-feature DFM screens (machining for metal shells).
- FH-1: ``mate_not_touching`` closes via declared mate spacers under
  ``fab_close``; interfaces_closed can pass. Full fab_ready still depends on
  remaining Part-0 gates. ``physical_validation`` false.
- Still missing: a gait that does not fall; distributor stock; physical build /
  HIL; any ``physical_validation=true``.

## Physical Language v1.0 (2026-08-08)

- Stable contract ``franklin.physical_language.v1`` / language ``1.0.0``
  (loads v0.1 documents via ``migrate_state_to_v1``).
- Vocabulary includes dynamics properties (velocity/force/torque/energy/charge)
  and explicit ``UncertaintyBelief`` distributions.
- Runtime: encode/decode codebook, finger plant transitions, inverse + beam
  optimize, trajectory search, causal attribution, closed loop, full curriculum
  pipeline declaration, measured sim-to-real seal.
- Cognitive-loop default PhysIDE binding evaluates ``physical_state`` candidates.
- MCP tools cover schema through ``run_physical_language_loop_tool`` and
  curriculum pipeline.
- ``physical_validation=True`` only under measured evidence with provenance.
- Still missing: large neural world models; multi-body MuJoCo plants beyond the
  finger slice; calibrated contact ID without attached evidence.

## Free-standing hold + joint stand-off clearance (2026-08-07)

- Parallel limb ports face outboard: morphology flips mount ``z_axis`` from
  attachment·axis when that carries side, and from the parent's root-frame
  lateral when the attachment is along the limb (knees/elbows/ankles).
- Drive modules try ``±`` stand-off and may inflate past housing AABB dead
  zones, scoring lateral XY spread so opposite limbs do not collapse inboard.
- Wider foot section; hold at near-rest targets. Humanoid kit probe: hold
  passes, ``bringup_auto=True``, symmetric outboard stance, ``shop_buildable``
  + ``fab_ready`` true, ``physical_validation`` false.
- Still missing: gait/WBC, HIL, measured plant ID, any physical validation.

## Part-0 fab_close on kit emission (2026-08-07)

- Non-aerial kits run ``close_fab_readiness`` before shopping/assembly_build:
  declared mate spacers (kit-bag), stepper drivers + scaffold harness, duty
  schedule, PSU continuous capacity, structural waiver, traveler package,
  free-base hold attempt.
- Mate stand-offs close via tagged ``declared_mate_spacer`` height evidence
  (no kinematic remate). Harness bag parts are omitted as MJCF freejoint roots.
- Hold tip/failure is recorded honestly; bring-up auto stays true when hold
  passes, and may be opted out after a recorded tip so Part-0 does not invent
  balance. Not walkable; ``physical_validation`` false.
- Humanoid probe (with stand-off fix): ``shop_buildable=True``, ``fab_ready=True``,
  hold passed, ``physical_validation=false``.
- Still missing: gait/WBC, HIL, measured plant ID, any physical validation.

## Shop-buildable free-standing kits (2026-08-07)

- Kit emission seeds `fabrication/` (exports + fab_process) and evaluates
  `shop_buildable_contract()` → `shop_buildable` on the kit report.
- Shop gates: kit_complete, interfaces (mechanical; electrical deferred),
  exports, process, packaging, supply, dfm. Not harness/power/traveler/
  structural (those close via fab_close for full Part-0).
- `custom` fabricate parts included in fabrication print list for STL hashes.
- Superseded for full Part-0 by fab_close entry above; shop path unchanged.

## Shop-buildable free-standing kit glue (2026-08-07)

- Generated joint carriers/adapters resolve as fabricate (not unresolved).
- Kit packages land under `workspace/artifacts/kits/` so STL exports pass the
  allowlist and can record export hashes.
- Free-standing seeds default `require_grounded_components=True` (explicit
  `False` still allowed for exploratory / CI seeds).
- `fastener_schedule` synthesises holes from `bolt_pattern` ports that declare
  diameter/spacing/count; carriers also carry clearance holes.
- Still missing for true fab_ready: interfaces/power/harness/traveler/
  structural FEA evidence, gait/HIL, any `physical_validation=True`.

## Free-standing multi-limb autonomy + mechanism kit parity (2026-08-07)

- Mechanism domain tokens include biped / humanoid / legged / walker /
  free-standing / multi-limb. No new humanoid product domain.
- Free-standing multi-limb briefs seed via `body_plan.propose` →
  `to_functional_spec` → codesign `functional_morphology` with
  `free_standing=True` and packaging required (honest gaps).
- FEL adds `free_standing_declared` (assumed) plus `dof_min`; never gait/HIL.
- Mechanism kits call `write_assembly_build_package`; README ORDER/FABRICATE
  reads shopping `order`/`fabricate`/`unresolved`; assembly BOM merges ISO
  fasteners from `fastener_schedule`.
- Still missing: measured plant ID, balance/gait certificates, fab_ready
  release, any `physical_validation=True`.

## Stress topology thin + FEL autonomous designer (2026-08-06)

- `fea_solid.solve_solid(..., return_field=True)` retains per-element and
  per-voxel von Mises for topology work (stair-stepped, estimated).
- `hardware/topology_thin.py`: propose/apply stress-driven material removal as
  constructive `Solid(operation="cut")` boxes; protects fixed/load keep-outs;
  re-solves after apply. Session/MCP: `thin_unloaded_material`.
- `hardware/autonomous_designer.py` is **FEL-first**: goal → FEL Core IR seed →
  elaborate/assess → optional aerial or codesign projection → revise FEL
  without weakening demands. Domain keywords are seeds, not a template ceiling.
- **Compounding:** `persist_fel` / `resume_prior` (default on) write/load
  `DesignStore`, ingest creative graph, archive blocked patterns, and promote
  edges only with real projection `artifact_sha256`. MCP persists by default.
- **Kit package:** `emit_kit_package` (default on) adopts the projected
  assembly into a session and writes shopping list, build guide, STL compile
  output, and aerial BOM/cut-list when applicable — provisional, not
  airworthy / not `physical_validation`.
- Aerial `rotor_count=1`: central-mast frame/sizing; `attitude_actuation`
  defaults to `none` on the API and to estimated `control_vanes` under
  autonomy projection. Estimated vanes/reaction close the attitude finding
  and allow a 6-DoF sim (`estimated_control_vanes` /
  `estimated_reaction_torque` fidelity); `physical_validation` stays false.
  Kit BOM merges ISO fastener designations from `fastener_schedule`;
  single-prop cut lists omit zero-length arms; README separates ORDER vs
  FABRICATE/PRINT.

Still missing: SIMP/density-field topology; learned/LLM FEL authoring beyond
seeded briefs; measured vane/reaction aero and dyno envelopes; HIL / flight
test; airworthiness; cognitive-loop experience compile wired into autonomy;
any `physical_validation=True`.

## Estimated single-prop attitude + kit honesty (2026-08-07)

- `AerialRequirement.attitude_actuation`: `none` | `control_vanes` |
  `reaction_torque` with documented estimated knobs when omitted.
- Sizing finding `differential_thrust_attitude_authority` is `missing` for
  `none`, `estimated_pass` when vanes/reaction have finite positive bounds.
- `simulate_multirotor_6dof` runs underactuated craft only when actuation is
  not `none`; mixer maps collective thrust + estimated attitude actuators.
- Autonomy single-prop projection defaults to `control_vanes` and attaches
  bounded FEL evidence (estimated, not measured).
- `aerial_build`: fastener schedule → BOM order lines; honest single-prop
  cut list; kit README ORDER vs FABRICATE sections.

## Intelligent path agent (2026-08-06)

- `hyperbolic_semantics.py`: Poincaré-ball semantic space + univocal definition
  tree (one primary sense per lemma+context). Trees embed with parent-local
  children and depth-as-radius.
- `constraint_simplify.py`: typed operators (`decompose_goal`, `assume_symmetry`,
  `reduce_dof`, `limit_branching`, `freeze_solved_subproblem`, …) that shrink
  estimated branching; each carries an assumption + rollback token.
- `path_inference.py`: solution = path from current world state to a future
  goal state. Combines hyperbolic local edges, heteroclinic field edges, and
  **creative long-distance (per-step) edges**; ranks expansions with a compact
  CfC liquid scorer (efficient recurrent step).
- `intelligent_agent.py` + MCP (`run_intelligent_agent_tool`,
  `infer_solution_path_tool`, `propose_simplifying_constraints_tool`) orchestrate
  constrain → optional creative search → path infer → solver-ready candidates.
- `CognitiveLoop.step_with_path_inference` binds the same path generator into
  the cognitive loop.

Still missing: learned CfC weights on verified path corpora (uses seeded
compact policy today), vision grounding into the univocal tree, and any
`physical_validation` claim. Efficiency comes from low-dim hyperbolic
geometry + small liquid scorer + beam search under constrained branching.

## ASI three-pillar closures (2026-08-06)

- `hardware/cognitive_substrate.py` unifies WorldModel ↔ FEL Core IR ↔ Formal
  English fact projection with hashed reports; never sets
  `physical_validation`.
- `franklin_solver.py` gains `generate_candidates` / `CandidateGenerationSpec`:
  creative search plus deterministic probes so the generate–check–evaluate loop
  can run without a pre-supplied candidate list. Hypothesis candidates get a
  structural screen (not auto-compiled codesign).
- `cognitive_loop.py` default-binds FEL substrate checks, structural PhysIDE
  evaluation, communication questions for open uncertainties, and experience
  compile when callbacks are omitted.
- `world_generation.py` v2 compiles procedural environments through
  `hardware.world` + `MuJoCoRuntime` and can emit difficulty curricula.
- `control_env.py` adds `MuJoCoTwoJointFinger` / `MuJoCoFingerEnvironment`
  (MuJoCoRuntime plant). `control_system.FingerController` accepts
  `plant="mujoco"|"analytic"`.
- `hil.py` adds `AuthorizedExternalHILAdapter` /
  `open_authorized_hil_adapter`: refuses without `authorization_ref` and an
  explicit `exchange_fn`; traces stay non-validating.
- `native_solver.py` trains a compact linear policy on verified solver
  episodes under `runs/solver_episodes/` (Phase 8 propose-only).
- MCP: `unify_cognitive_substrate`, curriculum/env tools, native solver train/
  run/schema. Adapter registry records the new seams.

Still missing: calibrated plants, full PPO/SAC+BPTT, real hardware transport
inside the authorized HIL seam, sensor grounding beyond structured
propositions, and any `physical_validation=True` path. The three pillars now
share a closed estimated loop; physical close-the-loop remains disconnected.

## Franklin intelligence + liquid control (2026-08-03)

- `hardware/world_model.py` adds versioned `WorldModel`/`WorldPattern` records:
  entities, relations, states, observations, assumptions, predictions, goals,
  and uncertainties with confidence and provenance. State is versioned
  (`world://<id>/state/NNNNNN`), supports diff and multi-level summaries, and
  compares predictions against observations with recorded error.
- `hardware/franklin_solver.py` adds the `SolverContract`/`SolverGoal`/
  `SolverCandidate` generate-check-evaluate loop. Each candidate is compiled in
  an isolated scratch session, evaluated through the deterministic check
  allowlist and optional gauntlet, ranked with typed goal functions, and
  written as a hashed solver episode under `runs/solver_episodes/`.
- `hardware/neural_field.py` adds a discrete heteroclinic-style activation
  field: pattern nodes, weighted transitions, activation dynamics with goal
  bias, inhibition, decay, and seeds, decode-to-candidate, and reinforcement
  from verified outcomes. It proposes candidates; it never modifies verified
  knowledge.
- `hardware/communication.py` adds `CommunicationAct` ranking by update
  utility and `question_for_missing` so communication is explicit world-model
  repair rather than unstructured text.
- `hardware/control_interface.py`, `control_policies.py`, `control_env.py`,
  `control_trainer.py`, and `control_system.py` add the liquid robot-control
  vertical slice: observation/action plumbing, deterministic hard-limit safety
  filtering, a PID baseline, a compact Closed-form Continuous-time (CfC)
  policy, a two-joint finger environment, imitation bootstrapping plus a
  lightweight policy-gradient step, skill/evaluation/FailureRecord reporting,
  and MCP/CLI entry points (`control-train`, `train_controller`,
  `evaluate_controller`).
- `harness_gate.py` adds a versioned orientation gate: every non-orientation
  MCP tool refuses to run until the client fetches and acknowledges the harness
  instructions (version + content hash). Schema and orientation discovery stay
  open.

Still missing: full PPO/SAC and recurrent backprop-through-time training,
calibrated contact/friction and plant models, thermal/current dynamics, a
MuJoCo-backed robot environment adapter, physical deployment, and any claim of
physical validation. The liquid controller is a functional prototype whose
measured success rate is honestly low; the pipeline, safety layer, and
reporting are the deliverable.

## MCP harness and test determinism (2026-08-06)

- `src/physical_agent/mcp_server.py` now sets `structured_output=False` on all
  314 MCP tools to satisfy `mcp>=1.28` outputSchema validation. Tools return
  `TextContent` with JSON as the test harness expects (`json.loads(content[0].text)`),
  rather than requiring `structuredContent` with a wrapped `{"result": ...}` schema.
  Verified: `test_acceptance_place_move` (5) + `test_design_control` (1) now pass.
- `tests/integration/test_acceptance_place_move.py` and
  `test_design_control.py` now acknowledge the harness gate via
  `get_harness_instructions` → `acknowledge_harness_instructions` before any
  design tool, matching the 2026-08-03 gate (`harness_gate.py` v4).
- `tests/conftest.py` sets `FRANKLIN_HARNESS_ACK` to the contract's own
  content hash for direct library calls, so `verify()`/`replay_design_transcript()`
  do not fail with `harness_orientation_required` when run via plain `pytest`. This also fixes
  `test_the_fingerprint_survives_a_fresh_process` (Monte Carlo seeding now
  deterministic across processes) and the 4 design-episode replays (basic-humanoid,
  library-arm, limit-humanoid, multi-limb) which are digest-only drift after the
  harness addition. `parts-biped-arms-model` remains correctly skipped as retired.
- **`FRANKLIN_HARNESS_ACK=1` no longer works.** The variable must carry the
  contract's `content_sha256` (a 12+ character prefix is enough), which cannot
  be produced without having been shown the text — the same standard the agent
  path is held to. A flag set to `1` was set 415 times in one session by an
  agent that never read the contract, including while editing it. The value
  changes when the rules change, so a stale export stops working and the rules
  get read again. Evaluations now call `get_and_acknowledge(echo=False)`
  instead, so their results carry `attested: true` rather than the unattested
  stamp a flag earns. The `pytest`-in-`sys.modules` bypass is gone: an agent
  with a shell can `import pytest` in one line, and a bypass the gated thing
  can trigger for itself is not a gate.
- Run `python -m physical_agent.harness_audit` (CI form, exits non-zero) or
  `python -m franklin.evaluations.harness` (the measured version, 6 checks).
  Coverage is 894/894 claim-producing entry points gated, with 100% of 2335
  public callables classified — no silent third bucket.

Still missing: full PPO/SAC and recurrent backprop-through-time training,
calibrated contact/friction and plant models, thermal/current dynamics, a
MuJoCo-backed robot environment adapter, physical deployment, and any claim of
physical validation. The liquid controller is a functional prototype whose
measured success rate is honestly low; the pipeline, safety layer, and
reporting are the deliverable.

## DJI-like PhysIDE camera quad (2026-08-02)

- `designs/dji_like_physide_quad.json` is a saved, editable Franklin document
  containing a four-rotor camera aircraft: lofted central hull, four swept
  booms, four curved nacelles, four landing legs, grounded motors/propellers/
  ESCs, battery, flight controller, power module, radio, GNSS, gimbal, and a
  curved camera fairing.
- The fairing is generated by `scripts/build_dji_like_physide_quad.py` through
  `kernel_features.loft_body` with swept airfoil sections, shell, and fillet;
  its recipe and conservative proxy are retained in the document for reload.
- Component plan, electrical nets, control architecture, verification plan,
  image description, source/fidelity labels, and unresolved interfaces are
  stored under `assembly.parameter_records['physide_design']`.
- The grounded aerial sizing record from `designs/quadcopter_provisional.json`
  is carried into the refined document under `assembly.parameter_records['aerial']`
  with its source document and curve-geometry refinement recorded explicitly.
- Per-part compressed display-mesh caches live under
  `designs/display_cache/dji_like_physide_quad/`; File/Open hydrates them before
  attempting OpenCascade rebuilds, while the loft recipes and collision proxies
  remain the editable source of truth.
- Design Studio now serves `/api/scene-manifest` plus compressed `/api/scene-asset`
  binary chunks. The browser draws proxy geometry immediately and upgrades each
  display mesh with quantized `FSC1` assets, preserving normals/materials while
  avoiding the old all-scene JSON triangle expansion.
- Loft-authored parts retain a procedural parametric surface path for controlled
  GPU rollout. The default main viewport uses cached high-fidelity loft BREP so
  a browser-specific GLSL failure cannot replace the body with a wrong surface;
  the opt-in `?curves=1` path evaluates section interpolation, sweep, rise,
  twist, and analytic normals over a compact grid.
- The main viewport now exposes a persistent `Ground` toggle separate from
  `Grid`, allowing top-and-bottom inspection without the floor plane or cast
  shadow obscuring the assembly.
- `designs/dji_like_physide_quad.md` contains the product-image brief and the
  complete component plan. File/Open can load the JSON document directly.

Still missing for flight claims: firmware behavior, calibrated actuator/contact
models, structural fatigue/modal evidence, fault tolerance, regulatory review,
and physical flight testing. This document is an editable simulator design, not
flight authorization.

## Morphology-neutral simulator director (2026-08-01)

- `sim/physical_ir.py` adds the typed `PhysicalSystemContract` and related
  records for entity IDs/kinds, SI poses and quantities, joints, actuators,
  sensors, scenario seed/configuration, objective checks, typed actions,
  measured observations, and typed failure/recovery evidence. All IR models use
  `extra="forbid"`, reject non-finite values, validate duplicate/unknown
  references, preserve source units/provenance, and expose canonical SHA-256
  content digests.
- `sim/director.py` adds `SimulationDirector`: contract validation, adapter
  selection/compilation, seeded reset, typed action application, native runtime
  execution, measured projection, objective judgement, generic
  `SimulationEpisode` emission, and no-LLM replay. `BlockMoveAdapter` delegates
  to `MuJoCoEngine` and the existing task executor/objective.
  `AuthoredAssemblyAdapter` delegates to the articulated compiler/runtime and
  preserves trajectory/motion metrics.
- `SimulationEpisode` now carries the contract digest, typed measured
  projections, objective checks, typed failure/recovery records, and an
  unflattened native domain payload. The existing task/design episode APIs keep
  their prior native schemas and behavior. `get_simulation_system_schema` is
  available over MCP, and `sim-episode` is available in the CLI.
- `LiveAssemblySource` and `LiveAssemblyAdapter` project the current editable
  `Assembly` directly into the IR. `DesignSession.compile_simulation_contract`
  and `run_simulation_episode` preserve live scene/design hashes, and MCP
  exposes `compile_simulation_contract` and
  `run_design_simulation_episode` for the same source-of-truth path.
- `hardware/project.py` now records project requirements, immutable revisions,
  deterministic jobs, and content-addressed artifacts alongside the existing
  multi-document project manifest. These records remain local and hashable; no
  GitHub or hosted service is required.
- MCP exposes the project lineage operations for revision checkpoints, job
  records, and artifact attachment; the live revision tool uses the current
  unsaved `DesignSession` assembly rather than reloading a stale document.
- `sim/debugger.py` adds recorded-episode timeline inspection, typed
  breakpoints, run comparison, and first-divergence reports; MCP exposes it as
  `debug_simulation_episode`. It inspects measured artifacts and does not rerun
  or fabricate plant state.
- Focused verification covers invalid IR, duplicate/unknown references,
  deterministic replay, failure evidence/recovery, task execution,
  authored-design motion, cross-adapter envelope/hash checks, MCP discovery,
  and CLI help.

Still missing: additional real plant adapters, calibrated contact/actuator
identification, multi-action authored trajectories with richer controls,
hardware deployment, and physical validation. These are simulator lineage and
estimated dynamics surfaces, not qualification or release evidence.

## Shared simulator lifecycle (2026-08-01)

- `sim/runtime.py` adds `MuJoCoRuntime` as the common compiled-plant boundary:
  reset, forward, time advancement, raw-state hashing, seeds, and model
  provenance are now handled in one place. It is the only source of
  `mujoco.mj_step` in the source tree.
- Task execution, authored articulated motion, welded assembly tests, drive
  sizing, contact dynamics, WBC, locomotion, software HIL, path validation, and
  the legacy planar-arm adapter use the runtime while retaining their own
  controls, observations, and judges.
- `SimulationTrace` is attached to task traces and simulation results. It
  records the adapter, MuJoCo version, compiled-model hash, seed, timestep,
  step count, duration, and raw initial/final state hashes.
- A cross-domain acceptance test proves the task and authored-design paths emit
  the same trace schema. This establishes simulator lineage; it does not claim
  the domains have identical physics or physical validation.
- `sim/episode.py` adds `SimulationEpisode`, `SimulationAction`, and
  `SimulationObservation`. Task `ExecutionTrace` and authored `MotionSimulation`
  now expose the same episode envelope while retaining their specialized
  operation and trajectory records.
- Fixed a repository-wide collection blocker in `hardware/actuator_thermal.py`
  (`is_overheating` had invalid Python syntax).

The runtime remains the foundation for higher-fidelity plant adapters; the new
director above it does not claim that all physical phenomena are simulated.

## Creative connection engine (2026-08-01)

- `creative_connections.py` adds typed problems, requirements, graph nodes and
  provisional edges; a readable content-addressed JSON graph and archive live
  under `runs/creative_connections/`.
- Deterministic distance-guided search emits explicit mechanism-transfer
  hypotheses with assumptions, failure modes, minimum tests, and the specified
  distance/utility/novelty/evidence/testability score. The archive bins
  candidates across quality-diversity dimensions rather than retaining only a
  single winner.
- FEL formalization, direct FEL/catalogue ingestion, skeptic critique,
  falsification-test planning, optional engineering-harness execution, and
  evidence-gated edge promotion are exposed over MCP. Design Studio
  `/connections` presents the same loop with controls, retained edge statuses,
  and candidate actions.
- All seed edges remain `hypothesized`; score, FEL elaboration, or simulation
  does not set `physical_validation` or release assurance. Edge promotion needs
  evidence identifiers, `validation.passed`, and a validation artifact hash.
- A six-problem benchmark runner reports expected-concept hit rate, structural
  transfer, usefulness, technical formalization, distance, diversity,
  reproducibility, falsifiability, and fabricated-claim rate. External LLM/RAG/
  embedding baselines remain explicitly `not_run` until configured.

- `creative_corpus.py` now provides 931 declared entries (176 documentation
  sections, 88 curated mechanism rows, and 667 grounded catalogue components)
  with provenance and ontology types.
- `creative_retrieval.py` provides graph-community and hybrid retrieval plus an
  OpenAI-compatible learned embedding adapter. Without `FRANKLIN_EMBEDDING_URL`
  it uses an explicitly labeled deterministic fallback.
- `creative_roles.py` provides six structured role adapters and an
  OpenAI-compatible chat adapter. Without `FRANKLIN_LLM_URL` roles use a
  deterministic fallback; they never mutate graph evidence.
- `creative_baselines.py` runs internal RAG/graph/embedding comparisons and
  external model baselines when configured (`FRANKLIN_LLM_URL`,
  `FRANKLIN_RAG_URL`, and `FRANKLIN_EMBEDDING_URL`); unavailable external
  baselines stay `not_run`.

Still missing: a 1,000–10,000-entry externally curated/licensed literature
corpus, citation snapshot ingestion, and validated domain-specific experiment
adapters. The shipped system is a grounded creative-search platform, not an
autonomous novelty claim.

## Complete physical-system specification compiler (2026-08-01)

- `hardware/system_specification.py` adds a morphology-neutral top-level
  contract for co-design, parts, movable-joint resources, power, controls,
  manufacturing, and verification. It preserves manufacturer/custom-part
  provenance and rejects invented real-component identities.
- `compile_system_specification` compiles the authored co-design source, maps
  logical joints through installed drive modules, aggregates Franklin's
  completeness and maturity reports, and returns typed recovery options for
  uncovered resources, power, controls, release detail, calibration, HIL, and
  plant/contact/tendon/balance/task simulation evidence.
- `synthesize_system_specifications` provides a model-backed, schema-validating
  SystemsArchitect boundary from a general requirements brief. It is opt-in
  through `FRANKLIN_LLM_URL` and returns `not_configured` when unavailable.
- `run_system_specification_campaign` compares candidate specifications without
  weakening requirements and writes a hashed `specification.json`, assembly,
  verification matrix, report, and manifest under `runs/system_specifications/`.
- MCP exposes `get_system_specification_schema`,
  `compile_system_specification`, and `run_system_specification_campaign`.
  Studio exposes `/api/system-specification/schema` and an atomic, opt-in
  `/api/system-specification` compile/apply route.

This closes the integration and traceability gap, not the physical one:
automatic detailed CAD, calibrated contact/actuator plants, gait/MPC
qualification, HIL, and physical validation remain explicitly absent.

## General engineering episode harness (2026-08-01)

- `hardware/engineering_harness.py` adds the morphology-neutral
  `franklin.engineering_episode_contract.v1`: an LLM supplies one or more
  complete co-design candidates and explicit checks. Franklin validates each
  source, compiles it in an isolated session, overlays the requirements,
  executes the requested deterministic checks (including the real MJCF/MuJoCo
  simulator), and preserves a typed failure trace and recovery options.
- Candidate revisions use `revision_of`; Franklin compares candidates by
  required/optional verifier score, adopts the best candidate into the live
  session even when blocked, and never invents parts, requirements, or design
  edits. Episode JSON, checkpoints, and optional transcripts are hashed under
  `runs/engineering_episodes/`.
- MCP exposes `get_engineering_episode_schema`,
  `run_engineering_episode`, and `resume_engineering_episode`; the public
  `design_campaign` module re-exports the same API and playbook.

Still missing: language-to-candidate synthesis, automatic topology search,
calibrated plant/contact identification, whole-body control, and physical
validation. This is a real, replayable vertical director over the existing
compiler/verifiers, not a claim that Franklin can yet autonomously engineer a
certified humanoid.

---

## Architecture, tendon, and dynamic co-design extension (2026-08-01)

- `architecture_intent` now compiles a generic rooted chain/branch brief into
  `FunctionalMorphologySpec`, then enters the existing drive/packaging/rebuild
  loop. It has no built-in robot/product topology. The optional bending screen
  is explicitly computed from authored loads and material strength, not a
  structural-release claim.
- Tendon programs now screen cable rated tension, conservative capstan loss,
  joint-output load, and authored bend radii. Missing route/cable data remains
  a named gap; this does not qualify a grasp, cable life, or tactile sensor.
- Co-design can explicitly request the registered MuJoCo centroidal
  torque/contact balance run and preserve it as estimated compiler evidence.
  FEL, MCP, and Studio expose the verdict; it is not automatically selected and
  cannot set `physical_validation`.

Still missing: detailed release CAD authoring/import (the new gate only checks
supplied evidence), broad grounded actuator/sensor/power catalogue coverage,
calibrated contact/actuator plants, footstep/gait/MPC control, dynamic grasp
qualification, and physical validation.

---

## Detailed release and grasp-screen integration (2026-08-01)

- `release_detail.py` now makes release CAD a strict, hashable, instance-level
  contract: current STEP, manufacturing-detail drawing, mated-interface
  coverage, tolerance scheme, and load-bearing structural evidence. The
  opt-in `release_detail_closed` fab gate, replayable DesignSession calls, and
  MCP tools expose it without treating existing general-arrangement SVGs or
  envelope geometry as a release.
- `end_effector.py` now links generic tactile pads to Franklin's existing
  friction-cone grasp-matrix kernel. Authored payload screens check opposition,
  weakest-pad friction, normal-force capacity, and optional force closure;
  `require_grasp_screen_pass` makes the result a co-design gate. It stays a
  declared quasi-static screen and always leaves `grasp_qualified` and
  `physical_validation` false.
- Episode replay now reports a stale final design digest in `mismatches`.
  The `library-arm-model` fixture was safely rerecorded after the guarded tool
  proved all scene hashes unchanged (one design-evidence hash only).

Still missing: automatic detailed CAD creation, object/reach/contact dynamics,
calibrated grasp force transmission, physical trials, and broadly sourced
humanoid components.

---

## FEL ↔ physical co-design integration (2026-08-01)

- FEL Core IR now stores a typed, round-trippable `CompilerProgram` containing
  the exact `franklin.codesign.v1` source and explicit requirement bindings.
- `fel/codesign.py` compiles that source, brings unbound Franklin requirements
  and explicit convergence/packaging/structural verdicts into FEL coverage,
  and refuses unknown bindings rather than guessing by prose.
- MCP: `fel_set_compiler_program`, `fel_list_compiler_programs`,
  `fel_compile_codesign`; the latter can commit the same program into a live
  DesignSession and checks the two compiler digests agree.
- CLI: `python -m physical_agent.fel.cli compile design.fel --program …`;
  Studio Physical Compiler now defaults to the FEL evidence path.
- Evidence honesty: current co-design results import as FEL `assumed` because
  they are estimated; a passing numerical check does not satisfy a stronger
  simulated/bounded/tested requirement or set `physical_validation`.

Still missing: requirements-to-morphology search, detailed release CAD,
calibrated plant/contact, WBC/MPC, and physical validation.


## Aerial quadcopter campaign (2026-07-29)

- Campaign goal ``aerial_quadcopter_provisional`` builds and saves
  ``designs/quadcopter_provisional.json`` (frame, 4× motor/ESC/prop, battery,
  Cube Orange+, radio, GNSS, power module, power/signal nets).
- Qualification remains provisional; ``physical_validation`` false;
  airworthiness not assessed.

## Docs library (2026-07-29)

- Multi-page product docs under `docs/library/` with TOC in `manifest.md`.
- Design Studio `/reference` serves the library index; `/reference/<slug>` serves pages.
- Covers design, verify, electronics, simulation, MCP, fab, compilers, and reference tables — not only the old single overview.

## Implemented in v0.1

- Initial repository, package, configuration, safety policy, tests, and CLI.
- Typed domain models and deterministic lineage primitives.
- Printer-axis component/tool/robot records and known-failure fixtures.
- Analytic geometry generation, interface/clearance/reach/process checks, state
  transitions, reorder repair, deterministic episode generation, trace tutorial,
  and build-package export.

## M1 additions (2026-07-25)

- Solid shaded offline WebGL viewer with workbench, authored camera, contact
  shadows, explode, and step highlighting (`native_webgl_solid_bench_v1`).
- Analytic scene-kinematics adapter: envelope, support/grounding, drive-train
  continuity, render-containment — wired into adapter verification and `verify`.
- Bench-grounded repaired viewer scene with continuous belt drive inside the
  authored 0.65 m cut length. Missing/estimated pose data stays labeled.

## M2 / M3 additions (2026-07-25)

- README and Makefile document real JSON fixture paths and `render-view`.
- Four scene-kinematics checks are declared acceptance criteria and appear in
  `validation.json` acceptance results.

## M6 additions (2026-07-25)

- Franklin Review full-viewport offline app (`native_webgl_review_app_v2`):
  procedure list, inspect/parts/verify tabs, no sidebar overflow, richer
  multi-solid part displays inside verified AABBs, workbench legs/floor.
- `pa review` serves a completed run locally for interactive use.

## Studio workbench additions (2026-07-25)

- Rebuilt the local Studio as a dense engineering workbench with project and
  requirements editing, the existing interactive WebGL model, deterministic
  verification details, evidence and trace views, provenance, adapter-fidelity
  declarations, command search, and run-history loading.
- Added a read-only workspace inventory endpoint for real component, tool, run,
  safety, and adapter-status presentation.
- The only state-changing Studio operation remains the bounded design workflow;
  physical execution is not connected and is not represented as available.
- Replaced the toy AABB/tube presentation with the estimated
  `mechanical_concept_v2` renderer: closed and oriented solids, finned motor
  base, rectangular links, bearing/fastener detail, routed cable, two-jaw
  gripper, target fixture, industrial work surface, grid, contact shadows, and
  material-aware lighting. Verified kinematics and estimated visual detail are
  labeled separately.
- Added a real planar-arm CadQuery package: 22 component-level part solids,
  per-part and assembly STEP/STL, hashed manifests, conservative collision
  metadata, URDF, and MJCF. MuJoCo compilation evidence is recorded when the
  optional backend is installed.
- Studio run loading now consumes generated per-part STL meshes with authored
  assembly transforms and material colors. Analytic mechanical detail remains
  the explicit fallback for clean environments without CadQuery.

## PIDE product promotion (2026-07-25)

- Franklin's product boundary is now the physical integrated development
  environment, organized as specify → model → compile → test → debug.
- The planar arm is presented as one active physical program and evidence for
  the lifecycle, not as Franklin itself.
- The app exposes the shared physical-program terminology, pipeline fidelity,
  compiled artifact package, revision trace, and disconnected deployment state.

See root `STATUS.md` / `NEXT_TASKS.md` for the live milestone board.

## Design Studio chrome (2026-07-26)

- Professional engineering chrome on :8788: Syne brand mark, IBM Plex UI/mono,
  teal accent, denser toolbar grouping, atmospheric panels. WebGL viewport
  unchanged.

## Design Studio CAD-class polish (2026-07-27)

- Offline OFL fonts actually served (`/static/fonts/*`); brand reads
  **Franklin / Physical IDE**.
- Default-open library linear-axis demo; fidelity chip on display mesh vs
  collision proxy; softer selection, camera settle. Analytic tessellation
  unchanged (episode hash stability).
- Depth pass: selection dim+rim, depth crease, joint-axis overlay, empty
  welcome card, quieter section chrome, industrial catalogue colours.
- Interaction pass: open/sample dialog, ok/err toasts, measure line, settling
  viewcube, category-ordered collapsible palette.
- Geometry fidelity: ``scene_sha256`` is solids-only; axis catalogue builders
  attach CadQuery display BREPs (rail, carriage, SFU, NEMA, coupling, plus
  bearing / shaft / bushing / SK support / idler / corner bracket / SHCS) so
  Design Studio demos are mostly display mesh, not AABB proxies. Crease-split
  BREP normals, depth-tested feature edges, multi-material BREP painting, and
  rehydrate for older docs that omitted ``display_geometry``.
- Studio interaction: click-to-mate connectors (viewport ports + ``/api/mate-intent``),
  triangle hover-pick with rim preview, Isolate/Hide (``I`` / ``H`` / ``Alt+H``).
- Mechanism depth: ``add_linear_axis`` mates coupling↔screw and motor↔coupling;
  default ``library_linear_axis`` regenerated; ``check_motion`` clears.
- Fastener BREP: hex/tee/nyloc nuts, washer, heat-set insert — buyable kit fully
  display-mesh on reopen.
- README frames :8788 Design Studio as the public face; :8787 demoted.

## STL export (2026-07-26)

- MCP ``export_design_stl(session_id, path|output_path, mode=assembly|parts,
  linear_deflection_mm, angular_deflection_rad, binary)``.
- ``mode=parts`` writes ``artifacts/<name>/{instance}.stl`` + ``manifest.json``
  (units mm). Demo: ``artifacts/demo_stand/``.
- Validation + STL round-trip required before ``ok: true``. B-rep check is the
  solid oracle for CadQuery unions; mesh watertight is advisory when B-rep
  passes.

## Buyable catalogue designations (2026-07-26)

- ``components/catalogue/``: 12 real manufacturer SKUs wired to placeable
  builders (corner bracket, T-nut, hex/nyloc nut, 625 bearing, flex coupling,
  shaft/bushing/support, TMC2209, heat-set insert, LRS-350-24).
- Catalogue index, BOM lines, and design ``parts_list`` (via ``inspect`` /
  ``rollup``) cite those designations. Sourcing remains unsourced — no prices
  or checkout.
- Demo document: ``designs/buyable_axis_kit.json``.

## M-PIDE-CAD additions (2026-07-26)

- CadQuery STEP import into `EditSession` with SI conversion and source hashes.
- Imported parts display OCCT tessellation (`display_mesh`); collision stays
  estimated AABB. Meshes rehydrate from the STEP path on document load.
- Studio Import STEP upload, Export STEP, and richer Open design list.
- Fabrication packages include `profiles.dxf` and `cad/` STEP+STL for imports.
- Studio `/api/load` restores saved designs after restart.
- MCP design session tools mutate imported geometry and can export STEP.
- `check_assembly_collisions` uses MuJoCo contacts (not Monte Carlo) as the
  design collision oracle. AABB fits for imported solids stay `estimated`.
- Design MCP parity with the task loop: live `analyse_session` /
  `simulate_session` / `build_guide_session`, undo/redo/remove, design
  transcripts + replay, `open_design_session(sample|path)`, `open_project`.
- Catalogue index / palette / BOM cite grounded `components/printer_axis`
  examples (envelope + mass + manufacturer designations); sourcing stays
  unsourced. Planar-arm dynamics validation now `mj_step`s under gravity.
- Geodesic path planning (`path_planning.py`): mass-matrix discrete geodesics
  between poses, MuJoCo-sampled clearance, wired into `place_part_at`.
- Constrained sketcher (`sketch_constraints.py`): points/lines/arcs with
  coincident, H/V, distance, parallel, perpendicular; successive-projection
  solve (estimated DOF). Studio Custom part panel + sketcher overlay; MCP
  `constrained_sketches` / `solve_custom_sketch`. Compiles into feature-tree
  pads — not a full variational CAD kernel.
- Closed linkages + nested modules (M-LOOP): `Mate.role=closure` +
  `loop_closure.solve_closures`; live `nested_assembly` with enter/exit and
  `flatten_assembly`. Sample `four-bar`. Fidelity `estimated`.
- Actuator sizing curves (M-SIZ): drive friction into MJCF; `size_drives`
  measures effort-speed / effort-accel via `mj_inverse`
  (`measured_from_sim`); torque-speed remains `declared`.
- Geometry fidelity (M-GEOM): tube collision as annulus boxes; STEP annular
  bore; DXF authored box/tube profiles. Import/plate AABB and kerf CAM still
  open.
- Model-authored machine episode (M-DESIGN): design transcripts under
  `benchmarks/design_episodes/`; `linear-axis-model.json` records catalogue
  place → prismatic mate → drive → `check_motion`. `robot-arm-model.json`
  adds a three-revolute serial arm with tool and drives. `stroke-revise-model.json`
  (M-REVISE) fails a stroke contract, remates, and re-passes. Task recovery
  (Q3) still open.

## Library compounds on MCP (2026-07-27)

- ``add_revolute_joint`` / ``attach_to_joint`` / ``add_motor_drive`` /
  ``size_drive`` on the design MCP surface (and design-session replay).
- Hub-on-shaft mates no longer false-fail ``mate_interference`` against the
  shaft they clamp to.
- Demo: ``designs/library_driven_pivot.json`` + episode
  ``benchmarks/design_episodes/library-driven-pivot-model.json``
  (column → revolute → NEMA17 coupling drive, holds 0.2 N·m at 1.57× margin).
- Cursor's long-lived Franklin MCP process may need a restart to list the new
  tools; ``python -m physical_agent mcp-call`` always loads current code.

## PIDE depth compounds (2026-07-27)

- ``add_motor_mount``, finished belt ``add_motor_drive`` (``mount_on`` required),
  ``add_linear_axis`` with BOM completeness.
- Design episodes: ``library-arm-model.json``, ``library-linear-axis-model.json``.
- Task Q3 evidence: ``benchmarks/agent_episodes/blocked-grasp-model.json``
  (``recorded_by=model``, fail→narrow aperture→success, replay identical).

## Catalogue / buyable / build guide (2026-07-27)

- Product layers: catalogue (placeable geometry), buyable (``type_this`` /
  shopping list for distributor search), build guide (assembly sequence).
- Studio: Analyse → Shopping list → ``/shopping``; ``/api/sourcing`` includes
  ``shopping_list`` + markdown; inspector shows stamped ``order_as``.
- MCP ``shopping_list_session`` / ``shopping_list``; CLI ``shopping-list``.
- Still no prices, availability, or checkout.
- Obtainability invariant: every placeable builder is SKU, published standard,
  or fabricate (FFF / metal-print upload). Envelope-only COTS without SKUs are
  withdrawn (``WITHDRAWN_UNTIL_SKU``: caster, clevis, levelling_foot,
  suction_cup, wheel).
- PartSpec pack regenerated by ``scripts/generate_partdata.py`` (≥1000
  designations from ISO/DIN grids). Grounded manufacturer SKUs: 17 catalogue
  records including CSF-17, PLE040, HS-645MG, Pololu 3207, IKO CRB4010.

## Part / library previews (2026-07-28)

- Offline isometric PNG thumbs for catalogue + printed builders and three
  library compounds (``library_linear_axis``, ``library_driven_pivot``,
  ``library_arm``), hashed in ``static/thumbs/manifest.json``.
- Studio: Parts palette shows thumbs; **Library** tab opens packaged
  compounds via ``/api/open-library``. CLI ``generate-thumbs``.


## Commanded motion in Design Studio (2026-07-28)

- Articulated MuJoCo drive (``simulate_motion``) with ``smooth`` / ``hold``
  profiles; Studio/MCP request smooth cosine ramp + settle, library default
  remains hold for tracking checks.
- ``/api/simulate-motion`` ships sparse pose deltas; viewport playbar applies
  movers via ``bufferSubData`` without re-uploading static meshes.
- ``auto_stroke`` when target equals current pose (slider already applied
  ``/pose``) so Physics test / Simulate move always show travel.
- Per-frame contact markers in the viewport; live joint ticks + Motion-panel
  sync during scrub/play; interpolated playback with stop / step / loop.
- Physics test / Simulate move play in-workspace; welded drop page remains for
  free-fall.
- MCP ``simulate_design_motion`` and ``DesignSession.simulate_motion`` return
  the same sparse frames (estimated dynamics).


## Range-of-motion in default verify (2026-07-28)

- Analysis lane: mid-travel fouls are no longer an opt-in afterthought.
  ``verify`` / Studio / MCP default ``include_motion=True``.
- Sweeps use non-mutating ``solve(poses)``. Rest-pose
  ``check_design_collisions`` is explicitly scoped as incomplete for travel.
- Known false-negative fixture locked in ``test_robot_design.py``.
- Broken floating assemblies now error both ``analyse`` and ``motion`` (both
  consume ``solve()``); the crash-verifier test expects both.
- Triaged the two documented mission/reach pre-existing failures (not mating):
  fault-diff needed forearm 0.30 to close the waypoint; mission-search
  monotonicity was wrong for a 2-D product grid (assert per-forearm instead).
  Withdrawn ``suction_cup`` episode remains.


## Euler buckling for vertical members (2026-07-28)

- Analysis lane: ``check_buckling`` complements deflection (which skips
  verticals). Euler ``P_cr = π² E I_min / (K L)²``, default K=1 and safety
  factor 3, assumptions in ``scope_note``.
- Wired into ``analyse``, variant sweeps, and ``buckling_risk`` faults.
- Known-failure fixture: 2.5 m of 2020 under 30 kg fails; 0.3 m stocky post
  passes. Critical load scales as ``1/L²``. Estimated, not FEA.


## Estimated dynamics: contact + pose balance (2026-07-28)

- ``MotionSimulation.as_dict`` always reports ``fidelity=estimated``,
  ``physical_validation=False``, and uncalibrated contact/actuator gains.
- Known-failure: commanded carriage into a mid-path post → ``self_collisions>0``
  and ``tracked=False`` (clear twin still tracks).
- ``pose_balance`` / ``mechanics.balance``: static CoM-over-support at joint
  pose ``q``; free-standing upright boom passes, pitched boom fails; bolted
  designs are not judged. Wired into ``analyse`` for free-standing samples.
- Still estimated: no walking, dynamic balance, soft tissue, or validated
  contact parameters. Hardware deploy remains disconnected.


## In-scope Control finished (2026-07-28)

- DesignSession parity: ``set_joint``, ``solve_inverse_kinematics``,
  ``check_motion_path``, ``place_part_at``, ``simulate_motion(commit=)`` —
  all recorded and replayable; MCP tools thin-wrap the session.
- Pose commit: successful drive/placement can write measured joints onto mates
  (Studio playback still defaults ``commit=False``).
- WBC / gait / hardware perception remain out of scope.


## Library wrist limb compound (2026-07-28)

- ``add_wrist``: 2-DOF pitch/yaw segment from existing catalogue + grounded
  bearings; nests onto an arm via flange. Packaged as ``library_wrist`` on the
  Studio Library surface. Pitch RoM capped so flange clears housing.
- Path to “thousands of configurations” is compound composition × parameter
  grids, not inventing PartSpec rows.


## SystemVerilog control verification (2026-07-28)

- ``hdl/franklin_ctrl``: SV package, RTL (task-loop FSM, plan preflight,
  operation sequencer, objective judge + scoreboard, joint drive, safety
  latch), port-based SVA, directed TB.
- Python co-model ``physical_agent.hdl`` is cycle-accurate to registered
  FSM/sequencer handshakes; ``pa hdl-lint`` / ``pa hdl-vectors`` / ``pa hdl-sim``.
- Verilator 5 ``--binary`` (host or ``make sim-docker``) is the checked HDL
  sim path — TB reports ``TB_FRANKLIN_CTRL PASS``. Icarus is not used (SV
  packages/structs incomplete there).
- Positions in micrometres at the HDL boundary. Fidelity ``estimated`` —
  not silicon-validated. WBC/gait/perception remain out of scope.


## Adapter fidelity

| Capability | v0.1 / M1–M6 implementation | Status |
| --- | --- | --- |
| CAD | Analytic fallback + CadQuery generate/import STEP; design AABB collision estimated | Import working; tolerances missing |
| Physics | Seeded symbolic/contact + planar-arm MJCF + **design commanded motion** (sparse viewport playback) | Structural + driven dynamics estimated |
| Motion | Workspace-radius, target-pose, and articulated trajectory playback | Conservative approximation |
| Kinematics / review | Support, drive-train, containment + Franklin Review app | Implemented + acceptance |
| Dataset | Internal JSONL plus LeRobot-oriented converter layout | Implemented |
| Tutorial | Markdown and standalone trace-replay HTML | Implemented |
| Video | Blender adapter | Deferred |
| Robot execution (simulation) | Task loop `execute` + design `simulate_motion` / Studio viewport | **In scope** — PIDE differentiator vs CAD; fidelity estimated |
| Robot execution (hardware) | None | Deployment disconnected until an authorized adapter exists |

No approximation is labeled as physically verified. Validation reports retain
adapter names, assumptions, and uncertainty.

## Next smallest simulation milestone

Continue estimated dynamics without promoting them to validated: sourced
actuator/transmission mass and friction where catalogue evidence exists,
series/soft compliance as labeled estimates (not tissue models), and more
commanded-motion settle/contact fixtures. Contact-rich walking and WBC/gait
remain out of scope; hardware robot deployment stays disconnected.

Landed 2026-07-28: motion fidelity labels, mid-path contact known-failure,
and static pose balance (upright vs tipped boom).

## Aerial physical-program vertical slice (2026-07-28)

- Grounded aerial catalogue: generator-owned powertrain records (cells, packs,
  motors, ESCs, propellers) plus curated avionics/ESC rows (Cube Orange+, SiK
  radio, Here4 GNSS, PM02D, AIR 40A 6S, FLAME 60A 12S) and a dyno pairing table
  with explicit evidence labels.
- Placeable builders: battery pack, brushless outrunner, ESC, parametric
  propeller display plus swept collision disc, and fabricable 4/6/8-rotor
  frame. Grounded records retain manufacturer, part number, source URLs,
  published envelope, mass, performance, models, uncertainty, and provenance.
- Preliminary sizing: enumerates grounded combinations; checks cell/voltage,
  ESC and battery current, motor peak current, mass, rotor clearance, wind
  thrust, thrust-to-weight, usable energy, and endurance. Default requirement
  evaluates 2,208 combinations and finds passing provisional candidates.
- Analytical tunnel: deterministic speed/yaw sweep with area, Reynolds number,
  drag, tilt, thrust, power, current, and margin at every point. It is labelled
  quasi-steady analytical flow, not CFD.
- Flight simulation: seeded rotor-level 6-DoF rigid body, individual actuator
  lag/saturation, mixer, drag, takeoff/position controller, gust process,
  acceptance findings, decimated replay trace, and stable trace/artifact hash.
- Agent surfaces: ``pa design-drone`` runs sizing → assembly → wind → flight;
  optional workspace-bound output writes JSON, visual/collision STL, viewer
  scene, full trace, and a hash manifest. MCP ``design_aerial_vehicle`` exposes
  the same read-only/stateless simulation loop.
- Assembly verification: battery, motors, propellers, and ESCs are attached by
  typed mates; ESCs use explicit arm-top ports. Generic Franklin interference
  analysis is a blocking CLI/MCP check and its report is exported in the
  workspace package.
- Viewport material coverage includes the LiPo pouch, polyimide, copper leads
  and windings, potted electronics, carbon composite, and the deliberately
  distinct propeller swept-volume collision proxy; none silently fall back to
  the generic grey material.
- Known-failure regressions cover voltage mismatch, insufficient payload
  thrust, insufficient wind-sweep thrust, and unrecovered excessive-wind
  position error.

Verification on 2026-07-28: generator reproducibility checked all 51 aerial
records; 55 focused aerial/catalogue/renderer/MCP tests passed; the complete
suite finished with 805 passed and the same three unrelated pre-existing
failures (robot-arm episode ``suction_cup``, fault-diff expectation, and
mission-search ordering).

Still missing before flight authorization: validated CFD or physical tunnel
data, battery sag/thermal models, structural FEA/fatigue/modal checks,
estimator/firmware behaviour, fault tolerance, and regulatory/airworthiness
review. Hardware deployment remains disconnected.

Build-ready shop package (2026-07-28 close-out): curated avionics (Cube Orange+,
SiK radio, Here4 GNSS, PM02D), additional 6S/12S ESCs, dyno pairing table with
explicit estimated/published evidence labels, continuous-current gates, frame
cut list, and ``build/`` BOM under ``pa design-drone --output``. Qualification
remains ``provisional``; ``airworthiness_status`` stays ``not_assessed``.

## Visible Aerial Lab in Design Studio (2026-07-28)

- The current Studio header, Analyse menu, and right inspector expose an
  ``Aerial Lab`` instead of leaving aerial work only on CLI/MCP surfaces.
- ``POST /api/aerial-design`` runs the same grounded catalogue enumeration,
  solved typed assembly, blocking interference analysis, quasi-steady wind
  sweep, and seeded rotor-level 6-DoF adapter used by the agent surfaces.
- The active viewport is replaced only after every adapter completes. Invalid
  requirements return HTTP 400 and leave the prior assembly unchanged.
- Results show exact manufacturer/part-number selections, candidate counts,
  mass/endurance/thrust metrics, five acceptance gates, drag and altitude
  traces, artifact/trace hashes, findings, and missing evidence.
- The UI explicitly labels qualification as provisional, airworthiness as not
  assessed, and analytical wind as not CFD or physical testing.

Focused Studio/aerial verification: 19 passed, including JavaScript parse,
HTTP vertical-slice, stable seeded simulation, and atomic invalid-input tests.

## Agent-defined articulated structure compiler (2026-07-28)

- New morphology-neutral physical IR for arbitrary rigid links, compound
  primitive geometry, materials/mass evidence, named local frames, arbitrary
  frame axes, fixed/revolute/prismatic joints, limits/poses, branched trees,
  and optional closure edges.
- Deterministic compiler validates identifiers, SI/finiteness, geometry,
  frames, interfaces, joint ranges, one-root connectivity, one tree parent per
  non-root link, and acyclicity before replacing the active assembly.
- Output is a normal Franklin ``Assembly`` with preserved agent joint IDs,
  source units, parametric-envelope fidelity, missing-evidence records,
  topology/geometry/specification SHA-256 hashes, and an undoable atomic edit.
- Python/session API: ``compile_articulated_structure`` and
  ``inspect_articulated_structure``. REST:
  ``GET /api/articulated-structure/schema``,
  ``GET/POST /api/articulated-structure``. MCP: matching schema, compile, and
  inspect tools plus ``franklin://schemas/articulated-structure``.
- Transcript replay now treats a reproduced exception-based rejection as a
  match, while retaining support for verifier-returned failures. This makes
  invalid-input evidence replayable without breaking existing episodes.
- Production code contains no humanoid template. A test-side generator builds
  a 46-link, 45-DoF bipedal manipulator with torso, legs, arms, feet, palms,
  and two branching five-finger hands through the public IR. Its real
  articulated MJCF compiles and loads in MuJoCo with 45 joints and 46 bodies.
- Focused verification: 8 unit compiler/known-failure/closure/replay tests,
  3 MCP surface/resource/atomic tests, and 1 REST atomic test passed.

Current fidelity: geometry is a parametric structural envelope and rigid-body
mass is estimated from declared material density unless explicit mass evidence
is supplied. Tolerances, load ratings, actuator/transmission selection, cable
routing, closure kinematics qualification, whole-body control, and validated
contact dynamics remain missing. This milestone enables an agent to author a
humanoid-scale structure; it does not claim Franklin has designed a safe or
fabricable humanoid.

Repository-wide verification after this milestone: 824 passed, with the same
three pre-existing failures documented above (the withdrawn ``suction_cup``
robot-arm episode, fault-diff expectation, and mission-search ordering).

## Generic actuation-program compiler (2026-07-28)

- New public physical IR models arbitrary rotary effort sources, ordered
  transmission paths, rotary/linear coordinate domains, efficiency, reflected
  rotor inertia, friction, effort limits, series stiffness/damping, and
  link-local cable routes. No robot morphology, gear technology, manufacturer,
  part number, or joint count is built in.
- The compiler resolves both agent-authored joint IDs and ordinary assembly
  child IDs, checks every reference and coordinate-domain transition, can
  require complete movable-joint coverage, and atomically replaces the drive
  records only after the candidate assembly solves.
- Compiled actuation feeds the existing articulated MuJoCo adapter: each joint
  receives its own armature, damping/friction, controller gain capped by series
  stiffness, and optional force/torque limit. Rotary-to-linear paths also feed
  motor-speed and torque sizing with explicit metres per motor radian.
- Python/session API: ``compile_actuation_program`` and
  ``inspect_actuation_program``. REST: ``GET /api/actuation-program/schema``
  and ``GET/POST /api/actuation-program``. MCP: matching schema, compile, and
  inspect tools plus ``franklin://schemas/actuation-program``.
- Compiles are undoable and transcript-replayable. Design calls now include a
  complete assembly-state SHA-256 in addition to the collision-geometry hash,
  so a missing or altered non-geometric actuation program is detected.
- Tests cover multistage reduction, rotary-to-linear conversion, reflected
  inertia, effort saturation, series compliance, cable measurement, missing
  coverage/reference/domain failures, atomicity, undo, full-state replay,
  REST/MCP access, and a loop-generated 24-DoF actuation graph.

Current fidelity is ``estimated_equivalent_joint_model``. Cable geometry is
evidence only; MuJoCo tendon/wrap dynamics, nonlinear compliance and backlash,
thermal/continuous-duty models, differential/shared-actuator coupling,
electrical power networks, packaging, and measured actuator/transmission data
remain explicit missing work. This lets an agent describe and simulate the
joint-level actuation architecture for a humanoid-scale design without
hardcoding a humanoid or claiming the mechanism is fabrication-ready.

Verification after this milestone: all changed files pass Ruff and the
consolidated actuation/drivetrain/MJCF/session/REST/MCP set passes 47 tests.
The complete suite reports 834 passed with the same three documented
pre-existing failures (withdrawn ``suction_cup`` episode, fault-diff
expectation, and mission-search ordering). The required
``python -m physical_agent --help`` smoke test passes in the project virtual
environment.

## Geometric mechanics (2026-07-28)

Structure-preserving analytic physics adapters (estimated, not validated):

- Package ``hardware/geometric_mechanics``: SO(3)/SE(3) hat/vee/exp/log,
  Adjoint, free rigid-body Lie–Euler step, Christoffel Coriolis + inverse
  dynamics ``τ = M q̈ + C q̇ + g`` on the existing ``Chain`` / ``M(q)`` oracle.
- Aerial 6-DoF flight (``franklin.aerial.rigid_body_6dof.v2``) integrates
  attitude on SO(3) via matrix exponential — no Euler-rate gimbal lock.
  Fidelity remains ``structure_preserving_so3_estimated``;
  ``physical_validation=False``.
- ``size_drives`` attaches a contact-free geometric ID snapshot at the probe
  pose as ``geometric_oracle`` (informational). MuJoCo hold peaks remain the
  sizing pass/fail oracle. MuJoCo remains the contact oracle everywhere else.

Not claimed: calibrated plant models, blade-element aero, validated flight
dynamics, or replacing MuJoCo contact/friction.

## Standing foundation (2026-07-28)

Estimated floating-base standing slice for free-standing assemblies:

- ``hardware/morphology.py`` expands agent-supplied envelope/mass/payload/DoF/
  travel/ZMP fields into ordinary ``Requirement`` records (no body template).
- Articulated ``simulate_motion(float_base=True)`` records foot–floor
  ``ground_contacts``, world CoM, and root tilt; session/MCP default
  ``float_base`` to ``assembly.free_standing``.
- ``motion_balance.judge_motion_balance`` — CoM/CoP vs contact-hull margin
  (estimated, settle window). Requirement kinds ``floating_base_holds``,
  ``zmp_margin_min_m``, ``dof_count_min``.
- Known-failure: pitched boom fails floating-base hold; upright chair holds.

Still missing from earlier standing slice: multi-contact gait planning, WBC,
tendon/differential MuJoCo fidelity, thermal continuous-duty models, IMU/FT
adapters, parallel-limb dynamics beyond kinematic closure.

## General free-base unlock (2026-07-28)

Morphology-neutral completion of free-base author → hold/step → judge → shop
package (no body templates, no biped-named APIs):

- Physics: ``simulate_free_base_hold`` + structured ``failure_evidence``
  (``no_ground_contact`` / ``negative_support_margin`` / ``tilt_exceeded``).
- DesignSession/MCP: ``hold_configuration``, ``step_joint``, ``judge_free_base``
  (judge reads last simulator snapshot only).
- ``drive_stack.add_rotary_drive_stack`` — hobby_servo + strain_wave compound
  with bind/refuse; unmounted stacks stay ``capability_status=missing``.
- ``assembly_build.write_assembly_build_package`` — hashed BOM + shopping list
  + optional balance/requirements; ``build_ready`` is kit completeness only
  (see Part-0 ``fab_ready`` for fabrication gates).

Deferred (general, not morphology-branded): gait planning, WBC, tendons,
thermal models, sensing adapters, parallel-limb MuJoCo dynamics.

## Remaining free-base physics unlock (2026-07-28)

Morphology-neutral plant, thermal, electrical, sensing, and schedule gaps:

- Phase 1 plant: ``compile_articulated`` emits MuJoCo ``connect`` equalities for
  closed ``Mate.role=="closure"`` (refuse open residual); shared-actuator /
  multi-joint cable routes emit fixed tendons with per-joint actuators stripped
  (``dynamics_fidelity=articulated_loop_tendon_estimated``). Wrap/capstan still
  missing.
- Phase 2 continuous duty: optional ``continuous_torque_nm`` on Drive /
  ``RotaryActuatorSpec``; RMS vs continuous in ``size_drives``; requirement
  ``continuous_margin_min`` unevaluated when evidence missing. Hobby servo
  continuous stays ``missing``; strain-wave catalogue carries manufacturer
  continuous-class rating on the gearset. Drive-stack ``thermal_gap`` is
  explicit (stall peak ≠ continuous).
- Phase 3 electrical: declared AWG → resistive drop + branch ampacity on
  harness nets; known-fail long/thin or overloaded branches; missing AWG stays
  unevaluated (no invented gauge). Still not included: EMC, pinouts, SI.
- Phase 4 sensing: catalogue envelopes ``rotary_encoder`` / ``imu_module`` /
  ``force_torque_sensor`` (+ limit_switch sensing tag); ``observe_sensors`` /
  ``sensing.observe_assembly_state`` mark calibration ``missing``.
- Phase 4 schedule: ``run_contact_schedule`` / ``judge_contact_schedule``
  (session + MCP) — open-loop support phases + joint targets; not WBC.

Still deferred: full WBC/MPC, calibrated plant ID, nonlinear I²t, soft tissue /
validated contact friction.

## Fab-ready Part 0 — contract & gates (2026-07-28)

``hardware/fabrication_readiness.py`` defines hashed
``FabricationReadinessReport`` with gates:

- ``kit_complete``, ``interfaces_closed``, ``exports_present``,
  ``evidence_status``, ``process_complete``, ``packaging_closed``,
  ``harness_closed``, ``structural_closed``, ``power_closed``,
  ``traveler_closed``

``build_ready`` remains shop-kit completeness. ``fab_ready`` requires every
contracted gate to pass — kit alone never implies fab-ready, locomotion, or
``physical_validation``. Build packages write ``fabrication_readiness.json``
and surface both flags on the manifest. Session/MCP:
``check_fabrication_readiness``.

Known-fails: missing continuous torque evidence, unexported fabricate
instance, open electrical role, unmated clearance hole. Process requires an
explicit ``fab_process.steps`` record. ``packaging_closed`` is vacuous when
no drive stacks are declared.

## Fab-ready Part 1 — purchased-component evidence (2026-07-28)

Purchased lines carry honest procurement depth without inventing commerce:

- ``LineResolution`` / shopping list: ``alternates`` (other grounded SKUs),
  ``lead_time_status=missing`` (never invented days), evidence bag with
  ``continuous_torque_status``, ``shaft_diameter_m``, ``sku_match``.
- Assembly rollup attaches continuous + shaft fields from catalogue parts.
- Stepper holding torque remains distinct from continuous (status ``missing``);
  strain-wave gearset keeps manufacturer continuous-class rating; hobby servo
  continuous stays ``missing``.
- Drive compile propagates continuous from source-instance parameters when
  present; drive stacks re-read placed part continuous stamps.

Still never asserted: prices, stock, vendor URLs, lead-time days.

## Fab-ready Part 2 — custom-part fab pipeline (2026-07-28)

``hardware/fab_records.py`` writes the export / process evidence Part 0 reads:

- Session ``export_stl`` / ``export_step`` record hashed ``parameter_records['exports']``
  (parts-mode STL is per-instance; assembly STEP/STL is compound with an
  explicit estimated process note).
- ``write_fabrication_package`` records printed/imported hashes and seeds
  ``fab_process.steps`` from cut list, prints, hole schedule, and procure lines.
- ``exports_present`` fails on ``geometry_process_gap`` (display-only /
  ``boolean_holes=False`` hole ports).
- ``process_complete`` fails when declared printability checks fail (no invented
  wall/overhang/bridge limits).

Known-fails: display-only holes, undeclared/thin printability, missing process
before package write. Desk/chair remain not ``fab_ready`` from kit alone.

## Fab-ready Part 3 — joint-stack packaging & fits (2026-07-28)

``hardware/joint_packaging.py`` evaluates declared drive stacks for assemble-able
CAD packaging (not IR-only):

- Mount status, envelope interference vs unmated neighbours, flange/link
  clearance, cable-exit probe, fastener access on stack-related fasteners.
- ``packaging_closed`` fab gate (vacuous with no stacks); hashed
  ``franklin.joint_packaging.v1`` reports.
- ``add_joint_module`` builds a nested ``joint_module`` (bearing stack + drive)
  with ``enter_subassembly`` / ``exit_subassembly``; MCP:
  ``add_joint_module``, ``check_joint_packaging``.

Known-fails: unmounted stack, gearset/link envelope interference, inaccessible
fastener path. No morphology-branded module APIs.

## Fab-ready Part 4 — harness, connectors, pin maps (2026-07-28)

``hardware/harness.py`` extends AWG branch physics with cuttable wiring evidence:

- Catalogue ``electrical_connector`` envelopes (series, gender, pins; mating
  cycles declared or ``missing``).
- Pin maps (signal ↔ pin) via ``set_pin_map``; ``missing``/``partial`` allowed
  until ``fab_ready_contract.require_pin_maps``.
- Loom grouping + labeled cut list; hashed ``franklin.harness_package.v1``.
- ``harness_closed`` gate: overload/gender mismatch always fail; undeclared
  power AWG fails only when ``require_power_awg``.

Session/MCP: ``check_harness``, ``set_pin_map``, ``write_harness_package``.
Still not included: EMC/SI, UL legal ampacity.

## Fab-ready Part 5 — structural honesty (2026-07-28)

``hardware/structural.py`` stops “mates resolved ⇒ holds a person”:

- Analytic deflection / buckling from ``analysis.py`` plus estimated fastener
  shear; capability ``estimated`` | ``external_fea`` | ``missing`` | ``waived``.
- Payload from ``structural_load`` (declared), free-base tip mass, or an
  explicit furniture-class estimate (status ``estimated``).
- Hashed ``structural_waiver`` or attached FEA with ``content_sha256`` — never
  silent skip. ``structural_closed`` fab gate (vacuous without load-bearing
  scope).

Known-fails: chair under heavy declared load; slender post buckling; FEA
without hash. No airworthiness / certified approval claims.

## Fab-ready Part 6 — machine power & continuous duty (2026-07-28)

``hardware/power_architecture.py`` budgets whole-plant electrical rails beyond
single-net AWG:

- Rails bucketed by voltage (logic ≤5.5 V vs actuator); peak demand vs catalogue
  PSU/battery ``capacity_a`` only.
- Declared duty schedule → continuous RMS; ``continuous_capacity_a`` required
  when ``require_continuous_duty`` (else reported ``missing``).
- Inrush stays ``missing`` unless declared; fails only under ``require_inrush``.
- Mixed-voltage nets without declared converters / converter parts fail.
- ``power_closed`` fab gate (vacuous with no electrical roles).

Session/MCP: ``check_power_architecture``, ``set_duty_schedule``,
``set_converters``. Known-fails: PSU undersized; peak OK / continuous overload;
mixed voltage without converter. Not included: battery chemistry, UL legal
ampacity, EMC, nonlinear I²t.

## Fab-ready Part 7 — assembly traveler & bring-up (2026-07-28)

``hardware/assembly_traveler.py`` turns the verified build sequence into shop
process artifacts:

- Work instructions with torque (declared only), adhesives (``missing`` unless
  specified), and inspection steps.
- Bring-up tests from the live design: continuity, joint ROM, free-base hold,
  limit-switch trip. Sensor checks with ``calibration=missing`` are
  ``unevaluated``, never a silent pass.
- Bring-up checklist seeds morphology-neutral requirement kinds.
- ``traveler_closed`` fab gate: skipped mates / unmated fasteners always fail;
  bring-up pass required only under ``require_bringup_pass``.

Session/MCP: ``check_assembly_traveler``, ``set_fastener_torque``,
``set_adhesive``, ``write_traveler_package``, ``seed_bringup_requirements``.
Known-fails: missing fastener in sequence; declared traveler skip; limit-switch
trip unevaluated without calibration.

## Fab-ready Part 8 — humanoid-scale fab stress fixture (2026-07-28)

Test-only multi-limb free-standing fixture under ``tests/fixtures/fab_scale/``:

- Morphology-neutral articulated IR (``base_pad`` + ``trunk`` + ``limb_*``
  chains). No anthropometry table and no product template in ``src/``.
- Optional electrical bus + proximal drive stacks for harness / packaging
  stress.
- ``run_fab_scale_stress`` metrics: DoF, fab_ready-by-gate, hold judge
  (optional), packaging collisions, harness length, BOM line count. Explicit
  ``locomotion_claim=False`` / ``physical_validation=False``.
- Known-fails: open electrical residual; undersized continuous; missing export.

Not a walk claim. Production APIs stay morphology-neutral.

## Fab-ready scale honesty (2026-07-28)

Scoped auto-hardening so multi-DoF free-standing machines cannot pass via
vacuous packaging / harness / bring-up or stall-as-continuous:

- ``packaging_closed`` requires a drive stack per movable tree joint (waiver
  only via ``allowed_unpackaged_joints``). Vacuous only with zero movable joints.
- ``evidence_status`` fails when continuous evidence is required (default) and
  drives or drive stacks lack manufacturer continuous torque, or stacks have no
  compiled drives IR (holding/stall is never continuous).
- ``power_closed`` auto-requires continuous duty for free-standing assemblies
  with drives or stacks.
- ``harness_closed`` is non-vacuous when roles or stacks exist; AWG + connectors
  + pin maps are required (no invented pin maps).
- ``traveler_closed`` auto-requires bring-up for free-standing **machine** scope
  (movable joints or drives); free-standing furniture without DoF stays soft.
- Custom plates collide as sketch ``convex_boxes``; multi-solid STEP imports use
  per-solid AABBs when the kernel enumerates children (still estimated).

Still not claimed: nonlinear I²t, plant ID, EMC/UL, calibrated friction, walking.

## Fab-ready Part 9 — sim ↔ fab release bundle (2026-07-28)

``hardware/release_bundle.py`` connects estimated sim evidence to an honest
ship decision:

- Release checklist: fab gates, free-base hold, contact schedule (opt-in),
  collision, electrical, continuous evidence, structural.
- Provenance: design / BOM / readiness / export / sim hashes.
- ``physical_validation=False``, ``hil_status=missing`` always until HIL.
- ``emit_release_bundle`` (session/MCP) emits a hashed bundle or refuses with
  causes. Strict mode raises on refuse.

Known-fails: ship while continuous still unevaluated; ship while structural
reported-only / unevaluated; missing hold evidence on free-standing designs.

## Fab-ready Part 10 — optional locomotion research (2026-07-28)

**Not required for fab_ready.** ``hardware/locomotion_research.py`` is a
separate product-risk track:

- **10a** friction / plant-ID campaign — ``measured`` needs ``content_sha256``
- **10b** open-loop step schedules with stricter support-margin judges
- **10c** WBC/MPC behind ``BalanceControllerAdapter`` (default null → unevaluated);
  adapters cannot assert ``locomotion_qualified`` / ``physical_validation``
- **10d** HIL sensor evidence — stays non-validating even when hashed

Session/MCP: ``check_locomotion_research``, ``set_friction_id_evidence``,
``run_step_schedule``, ``solve_balance_controller``, ``list_balance_adapters``,
``set_hil_sensor_evidence``. No locomotion fab gate; no walk claim.

## Design Studio cockpit 1A (2026-07-28)

Engineering cockpit shell on :8788 (not a chat wrapper):

- Grid: Project rail (tree + catalogue) | WebGL viewport | Inspector |
  bottom workbench (Timeline / Validation / AI activity / Terminal / Sim) |
  permanent validation status bar
- Modes: Design · Simulate · Build (filter rails; one EditSession graph)
- ⌘K command palette (offline, ported pattern from demoted PIDE)
- Selection cross-highlight from validation / requirements / faults / transcript
  calls via ``select(instance_id)``
- AI activity is **read-only MCP design transcripts**
  (``/api/design-transcripts`` over ``benchmarks/design_episodes`` and
  ``artifacts/design_transcripts``). Apply / Reject are disabled stubs.
- ``/api/validation-summary`` aggregates report + requirements + electrical
  without inventing evidence; ``physical_validation`` stays false

## Design Studio visual overhaul (2026-07-28)

Chrome moved off the teal “AI dashboard” look toward quiet modern CAD/IDE
neutrals (cool slate panels, 4px radius, blue selection only, state colors for
pass/fail/warn). Franklin wordmark is Syne + blue mark. Left rail is domain-nav
(Assembly / Mechanical / Electronics / Requirements / System graph / Build).
Status bar shows Requirements · Geometry · Dynamics · Electrical · Buildability.
AI proposals render as effect cards (Preview / Apply / Modify / Reject).
Viewport-first sizing (thinner header, shorter bottom workbench default).
Settings → Appearance persists text size / font / theme / accent in
``localStorage`` (``franklin.studio.appearance``); base UI type is 13.5px.


Past the shell: proposal transactions, ghosts, and system graph.

- Studio owns a ``DesignSession`` wrapping the live ``EditSession`` (same
  object identity) — not a silent merge with a remote MCP registry.
- ``POST /api/proposal-preview`` dry-runs mutating transcript calls on a
  scratch copy when live digests match the transcript initial hashes
  (``force=true`` labels provenance ``forced``).
- ``POST /api/proposal-apply`` commits via one ``replace_assembly`` (single
  Undo); ``POST /api/proposal-reject`` discards the pending proposal.
- ``GET /api/proposal-ghost`` tessellates before/after for viewport ghosts
  (removed / changed / added roles).
- ``GET /api/system-graph`` projects mates + drives + electrical nets; click
  selects instances.

Still deferred: co-hosting MCP registry with Studio in one process; rich
energy/signal/failure graph views; aerial ``fab_ready`` traveler wiring.

## Agent fab loop — package / harness / MCP (2026-07-29)

Closing the gap so an MCP/API agent can iterate a multi-limb free-standing
machine through honest fab gates:

- ``package_all_movable_joints`` (session/MCP): batch rotary stacks + merged
  actuation compile; ``clear_interference`` searches mount slide/offset until
  neighbouring links clear.
- ``scaffold_harness`` (session/MCP): place PSU (optional), plug/receptacle
  pairs, declared pin maps, chassis-table AWG nets from load roles / stacks.
- ``connect_net`` (session/MCP): explicit ``electrical.connect`` wrapper.
- ``check_fabrication_readiness`` records ``ok`` from ``fab_ready`` (fail→pass
  visible in transcripts).
- Model episode ``multi-limb-fab-gates-model.json``: structure → fail fab →
  package → scaffold → structural waiver → hold → pass fab.
- Gate ``episode_closes_fab_gates`` in design episode CI.

Still estimated: chassis AWG, soft STEP collision, FEA is attach-or-waiver.

## Mechanism catalogue expansion — automated grids (2026-07-29)

- PartSpec pack grown to ~1426 rows via ``scripts/generate_partdata.py``:
  actuation (NEMA body lengths, servos, gear-motors, planetary × ratio,
  strain-wave × ratio), connectors (series × gender × pin grid), sensors
  (limit / encoder / IMU / F-T envelopes), frame stock (T-slot + tube + angle).
- Catalogue size tables: NEMA11/34, giant servo, gear-motor frames, connector
  series, sensor envelopes; palette + ``VARIANT_FAMILIES`` wired.
- ``generate_partdata.py --check`` asserts byte-identical regeneration.
- Grounded manufacturer SKUs unchanged as a separate layer; no invented
  part numbers.

## Mesh-measured FFF print orientation (2026-07-29)

Custom / printed parts can answer "which face on the bed?" without a slicer:

- ``analyse_printability`` (session + MCP): six axis-aligned bed normals,
  mesh overhang measure, support-volume estimate, hashed report.
- Stamps ``parameters["printability"]`` so fab printability gates use measured
  checks; bridge detection remains ``missing``; not physical validation.
- Recommends by fit → support → bed height (fewer layers) → overhang.

Still deferred: continuous orientation search; deposition / bridge detection.

Studio GUI: Analyse menu → Analyse printability; Faults → Printability;
Build rail button; ⌘K command. Calls ``POST /api/analyse-printability`` and
renders recommended bed normals into Faults + the Build printability panel.

## Mechanism duty envelope (2026-07-29)

Morphology-neutral close-the-loop for articulated machines (not a body
template):

- ``apply_duty_load_case`` — activity impact → structural load + RMS duty
  schedule (demand only; never invents continuous from stall).
- ``check_joint_service`` — service envelopes + declared cable exits (covers
  count); ``add_stack_cover`` printed shell with ``cable_exit`` port.
- ``check_harness_through_motion`` — pose-sampled route length/slack/bends.
- ``set_support_cycle_contract`` / ``check_support_cycle`` — open-loop contact
  schedule or static support-margin fallback.
- ``set_disallow_structural_waiver`` — analytic/FEA must pass; waivers cannot
  close structural honesty.
- Morphology contract gains link length, CoM height, footprint, and
  support/harness/service requirement kinds.
- Aggregate ``check_mechanism_duty`` + MCP/session tools.

Still estimated / not locomotion qualification.

## Evidence ledger + shop qualification (2026-07-29)

Morphology-neutral evidence spine for fab/release:

- ``attach_evidence`` / ``list_evidence`` — hashed ledger on
  ``parameter_records["evidence_ledger"]``.
- ``set_structural_fea`` — typed external FEA attach (ledger + bag).
- ``set_qualification_profile`` / ``check_qualification`` —
  ``shop_articulated_v1`` maps continuous + structural honesty; release
  refuses when the profile is active and unevaluated/failing.
- ``evidence_status`` accepts ledger continuous for driven joints (bag
  fallback retained). Stall/holding/peak cannot attach as continuous.

Still not locomotion/HIL qualification; ``physical_validation`` stays false.

## LLM-implementable system electronics (2026-07-29)

Agent authoring loop for robot electronics (system package, not PCB CAD):

- ``set_electrical_role`` / ``set_bus_address`` / ``set_io_map`` /
  ``bind_control_hdl`` — mutable contracts an LLM can write.
- ``evaluate_electronics`` — aggregate oracle (electrical, completeness, I/O,
  HDL binding, optional harness; power architecture opt-in).
- ``write_electronics_package`` — hashed ``electronics.md`` /
  ``electronics.json`` under allowlisted ``artifacts/``.
- MCP prompt ``design_electronics``; ``list_electronics`` lists builders +
  authoring tools. Prefer ``electrical_connector`` for harness pin maps.
- Authored records retain ``pin_maps``, ``io_maps``, ``control_hdl_bindings``.
- Cells stamp ``electrical.capacity_a`` (supply budget); reports expose
  ``plant_demand_a`` separately from quiescent ``demand_a``.

Still estimated. Not Gerber/schematic/EMC/UL-legal. HDL binding is protocol
correspondence to ``franklin_ctrl_top`` only — not silicon.

## Physical-system graph + open-stack registry (2026-07-29)

Foundation slice toward the integration-layer vision (not another CAD/CFD
kernel):

- ``hardware/system_graph.py`` — typed projection (instances, joints, nets,
  requirements, evidence, adapters) with stable ``artifact_sha256``.
  ``satisfies`` edges only when a verifier passed. Studio
  ``/api/system-graph`` stays compatible via cockpit projection.
- ``hardware/traceability.py`` — requirement↔subject↔evidence rows +
  ``diagnose_design`` recovery options.
- ``hardware/revise_loop.py`` — ``plan_revise`` / ``record_revise_cycle``
  (agents edit; verifiers decide).
- ``adapters/registry.py`` — capability map: Franklin wired/partial + named
  open foundations (OpenFOAM, KiCad, OpenMDAO, Capella, …) as ``missing``.
  Registry refuses ``physical_validation=True``.
- MCP: ``inspect_system_graph``, ``diagnose_design``, ``plan_revise``,
  ``record_revise_cycle``, ``link_requirement_evidence``,
  ``list_adapter_capabilities``. ``design_revise`` prompt uses the loop.

Still estimated. Does not bind OpenFOAM/KiCad/etc. yet — that is the next
adapter work, behind this registry.

## Closed-loop locomotion sim + realtime pacing (2026-07-29)

Laptop-feasible MuJoCo loop for free-standing designs:

- ``run_balance_controller(..., speed_factor=)`` — ``0`` uncapped; ``1.0`` /
  ``0.5`` / ``0.25`` wall-clock pacing with ``achieved_realtime_factor`` and
  ``pace_missed_ticks`` (host performance only — not HIL validation).
- ``run_locomotion_sim`` — continuous plant, scripted CoM weight-shift schedule
  under the torque WBC; phases graded by ZMP/tilt. Not a gait generator.
- MCP/session tools; adapter registry entry ``locomotion_sim_balance``.

Still estimated / not ``locomotion_qualified``. No footstep planner or
capture-point stepping.

## Structural solver adapter + apply revise (2026-07-29)

Close the FEA→gate and fail→revise loops without inventing evidence:

- ``adapters/structural_fea.py`` — ``run_structural_fea`` backends
  ``analytic`` / ``fea_solid`` / ``calculix`` (skip when unbound; never invent).
- ``attach_structural_solver_report`` — ``fea_solid`` stamps
  ``status=estimated`` + hash; external/CalculiX path stays ``external_fea``.
- Honesty/fab/qualification honor hashed estimated solver bags
  (``physical_validation`` stays false).
- ``apply_revise`` / ``set_mate_limits`` — auto-widen ``joint_travel_min``;
  other kinds stay plan-only. Requirements are never weakened.
- MCP/session: ``run_structural_fea``, ``list_structural_backends``,
  ``apply_revise``, ``set_mate_limits``.

Still estimated. CalculiX deck adapter not bound; missing stays missing.

## Design campaign agent harness (2026-07-29)

Director layer so agents stop free-roaming Studio for 45 minutes:

- ``hardware/design_campaign.py`` — ``GoalContract``, staged
  ``stroke_revise_v1`` playbook, ``run_design_campaign`` /
  ``resume_design_campaign``, hashed checkpoints under
  ``runs/design_campaigns/``.
- Auto: set requirements, diagnose, budgeted ``apply_revise``
  (``joint_travel_min``), verify, transcript.
- Plan-only: place/mate/remove — blocked campaigns return ``next_actions``.
- Built-in goals: ``stroke_revise_robot_arm``, ``stroke_revise_linear_axis``.
- MCP: ``list_design_goals``, ``list_design_playbooks``,
  ``run_design_campaign``, ``resume_design_campaign``, prompt
  ``design_campaign``.

Still estimated. Not a general LLM planner; verifiers decide pass/fail.

## Documentation pass (2026-07-29)

Reoriented docs around a complete product reference:

- ``docs/franklin.md`` — features, honesty, CLI/MCP/Studio maps, check tables.
- ``docs/development.md`` — where to extend code without inventing evidence.
- ``docs/architecture.md`` — current layers and verification order.
- ``docs/README.md`` — index. Root ``README.md`` shortened to a front door.
- ``docs/status.md`` remains the chronological log, not the feature guide.

## 2026-08-01: general contact, MPC, manufacturing CAD, and HIL adapters

The complete-system compiler now has executable seams for the four remaining
integration gaps:

* ``contact_dynamics.py`` configures MuJoCo contact friction/solver settings,
  records normal and tangential force, penetration, friction utilisation, and
  disturbance response, and compares the result with an optional measured
  calibration reference.
* ``gait_mpc.py`` solves a bounded centroidal preview problem over arbitrary
  support polygons and CoM targets, then optionally replays the schedule on
  the articulated plant. Plan and rollout errors are separate evidence.
* ``manufacturing_cad.py`` generates per-fabricated-instance STEP B-reps when
  CadQuery is available, dimensioned drawings, process/inspection manifests,
  and release-detail records. Missing process, tolerance, inspection, or
  structural evidence remains blocking.
* ``hil.py`` provides bounded command/telemetry exchange, limit checking,
  timeouts, hashed traces, and stop-on-fault. The built-in MuJoCo adapter is
  software HIL; external adapters remain explicitly authorised and opt-in.

Live DesignSession, Studio, MCP, adapter-registry, and transcript-replay
surfaces are wired for all four. The system-specification report now grades
contact dynamics, gait/MPC, detailed CAD, and HIL evidence independently.

Still missing for a true release: calibrated material/contact/actuator
parameters from representative hardware, a whole-body torque-level gait
controller, reviewed manufacturing drawings and inspected parts, authorised
external-HIL traces, and physical safety validation. None of the new adapters
promotes a simulator result to ``physical_validation``.
