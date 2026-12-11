# Architecture decisions

## Hosted Studio workspace

Use a browser-scoped workspace for files created or opened in the hosted
editor. Keep packaged samples and the operator-managed catalog available
through their own routes. Local Studio keeps access to the configured
workstation workspace and explicitly selected local files.

## PhysIDE Drones design workspace

Use one browser-side parameter project as the source for the preview,
deterministic part geometry, fit checks, and exports. Comparison results
carry estimated evidence and hold manually entered inputs constant between
revisions. AI may comment on structured comparison metrics. It cannot
apply changes or promote validation status. Use the existing quote workflow
for review and fulfillment. The hosted API uses the existing Studio sign-in,
a comma-separated `FRANKLIN_DRONES_REVIEW_EMAILS` entitlement list, and
Studio's configured LLM provider and limits.

## DIY actuator budget for the robotics roadmap

Use about $7,800 in new parts across all eight stages as the working target.
The target depends on the shared DIY actuator family. Cost any commercial
reference or fallback units separately. The
[robot specification](robot-spec.md#12-cost) also records the direct humanoid estimate.

## Public Studio setup

Keep the setup README visible as text in the public setup page. The copy
button uses the same text and selects it for manual copying when browser
clipboard access fails. The setup page uses the public PhysIDE stylesheet.

## 2026-12-10 — Public robotics roadmap

Serve the public roadmap as a static page on the existing PhysIDE site. Use
the staged program in `robot-spec.md` and keep the public page focused on
design goals and test milestones. Publish design evidence through the
Hardware Repository.

## 2026-12-10 — Public PhysIDE site layout

The PhysIDE hostnames serve a dedicated landing page from
`hardware/static/site/index.html`. Public design pages and the submission
form share `hardware/static/site/physide.css`. The local Studio chooser uses
its existing profile settings. Repository archives and CAD previews remain
independent of the page layout.

## 2026-12-08: Whole-device sharing container uses `.fdev.zip` extending shop-package

A whole-device package (`franklin.device_package.v0.1`, spec in
`docs/device-package-spec.md`) bundles geometry, electronics, harness +
WireViz YAML, firmware/config, split ORDER vs FABRICATE/PRINT vs MISSING BOM,
fastener schedule, assembly traveler, requirements, and verification evidence
into one content-addressed ZIP with extension `.fdev.zip` (`application/vnd.franklin.device+zip`).

Rejected: bespoke uninspectable extensions (`.fdp` conflicts with existing
formats; `.fpkg` conflicts with BSD/Fuchsia packages); replacing or mutating
`franklin.assembly.build_package.v1` / `/api/shop-package` (whose
512 KiB/8 MiB caps serve hosted kit downloads — instead `.fdev.zip` embeds the
complete shop package verbatim under `shop-package/` without size stripping).

## 2026-12-08: Canonical `package_sha256` and deterministic ZIP layout

Every member except `device-manifest.json` is recorded in `manifest.files`
with exact byte count and SHA-256; `package_sha256` hashes canonical JSON of
`device-manifest.json` with `package_sha256` omitted; and archives write
members in sorted path order with fixed `1980-01-01 00:00:00` ZIP timestamps.
Combined with preserving extracted archive payloads cleanly on `import`, this
makes `export → validate → import → re-export` yield an identical
`package_sha256`.

Rejected: zip-file-level hashes over wall-clock timestamps (breaks round-trip
determinism) or unsigned archive indices.

## 2026-12-08: Private-by-default 3-way SPDX licenses and explicit `missing` sections

`provenance.licenses` separates `hardware`, `software`, and `documentation`
SPDX expressions and defaults all three to `LicenseRef-Franklin-Private`. All 9
canonical sections (`geometry`, `electronics`, `harness`, `firmware`, `bom`,
`fastener_schedule`, `assembly_traveler`, `requirements`, `verification_evidence`)
must explicitly declare `present`, `partial`, or `missing` with `missing_items`.
No custom PCB CAD or firmware binary is fabricated when absent (`electronics`
stays `missing`; `.param`-only firmware stays `partial`).

Rejected: single repository license (conflates CERN-OHL hardware with Apache-2.0
code and CC-BY-SA docs); defaulting export licenses to open-source (accidental
publication risk); omitting empty sections silently.

## 2026-12-08: Non-destructive import diffing and `evidence_upgrade_forbidden`

Importing a `.fdev.zip` reruns deterministic Franklin checks (static
interference, cable route bend radii, cable route solid clearance, rotor
swept-disk clearance when rotors exist, BOM completeness, and fabrication
readiness) and reports an explicit `evidence_diff` against recorded package
evidence. Recorded files and `device-manifest.json` are never silently
overwritten, and any attempt to promote `evidence_class` or `physical_validation`
fails with typed fault `evidence_upgrade_forbidden`.

Rejected: mutating `assembly.json` or stored reports on import, or silently
promoting `estimated`/`declared` claims to `measured`.

## 2026-12-08: Deterministic WireViz YAML and Open Know-How (OKH v1.0) projection

`harness/harness.wireviz.yaml` is deterministically derived from
`harness/harness.json` without guessing missing pin labels or AWG gauges. Every
package also emits `okh.yaml` aligned with IoPA OKH v1.0 (`okh-manifest-version: "1.0.0"`)
for open-hardware index discoverability, while recording fields that have no
OKH counterpart (`package_sha256`, `files.*.sha256`, per-claim `evidence_class`,
`build_ready`/`fab_ready`/`physical_validation`, explicit `missing` declarations,
ORDER vs FABRICATE/PRINT no-SKU BOM contract, executable `assembly.json`, and
`evidence_upgrade_forbidden`) both in `docs/device-package-spec.md` and under
`manifest.okh_unmapped_fields`.

Rejected: treating OKH YAML as the primary manifest (loses cryptographic tree
integrity and epistemic distinctions).

## 2026-12-08: Local-only Studio `/package` page and gallery-ready index schema

Design Studio adds Publish, Import `.fdev.zip`, Local Fork, and `/package`
(3D WebGL view, ORDER vs FABRICATE BOM, Harness/WireViz, plain-English
evidence & import diff, SPDX badges) backed strictly by session-local disk
storage (`artifacts/device-packages/index.json` with `visibility: "private"` and
`registry_uri: null`). Zero remote hosting, gallery publication, or network
calls are enabled; the index schema simply keeps room for a future registry.

Rejected: building remote storage or public upload into v0.1.

## 2026-12-06: Studio can use the local Claude Code sign-in

The hosted AI panel links to local Studio. Local Studio invokes the installed
Claude Code CLI for model proposals and runs the existing Franklin harness on
the local workspace. Claude Code manages its own sign-in.

## 2026-08-29: Optoelectronics is transduction at the scalp, not illumination

Visible/NIR is far above neuronal electrical bandwidth. The interesting BCI
architecture is brain EM → a novel scalp transducer → optical
amplification/readout (OPM is the existence proof), not laser → skull →
neuron. Franklin Interface searches quantity × electro/magneto/acousto-optic
effect × material × resonator × readout. Bulk Faraday at MEG fields discards.
Pockels has to beat electrodes after thermal is removed by lock-in. A million
passive optical sensors on a helmet is a manufacturing objective, not a
physics pass.

Rejected: treating fNIRS/optogenetics as this search; calling high-Finesse
Pockels a keep from a crude F multiplier; putting light into the brain as the
default optical BCI.

## 2026-08-29: Transducer search starts from couplings, not a device

A next-generation brain interface is a physics problem before it is a
headset. Franklin Interface (`modules/interface`) searches
carrier × effect × frequency × geometry × sensor × reconstruction and
returns estimated SNR, resolution, depth, bandwidth, and a safety screen.
`hardware/brain_interface.py` still authors wearables over *declared*
couplings; it does not compute this physics.

First candidate: acousto-electric / ultrasound-localized electrical sensing,
because it attacks EEG volume conduction. If the stated model says
neural-passive SNR is hopeless, discard it. Injected-current AET is a
different instrument (conductivity imaging), not a neural decoder.

Rejected: starting from a named device; promoting estimated SNR to
measured; treating injected AET as thought decoding.

## 2026-08-29: Equation discovery is a research direction; fail the baseline on purpose

SINDy / PDE-FIND / Weak SINDy are the first three papers to implement,
not a finished brain solver. They work when you observe \(u\) in known
coordinates with a local PDE and a small library. The brain problem is
\(y_m=H_m[u,z]+\epsilon\) with hidden fields, delays, nonlocal coupling,
and unknown \(H_m\). Franklin v0.2 implements the baseline (including
spatial IBP Weak SINDy) and a failure ladder. The invention target is
latent-field equation discovery; it is named, not shipped.

Rejected: spending months inventing a new method before a WSINDy
baseline; treating training reconstruction as success; calling a
local PDE on smeared \(y=H[u]\) the recovered law; promoting synthetic
A1 cartoons to Heschl’s gyrus.

## 2026-08-29: Model Discovery is a core engine; BFM is a domain

PhysIDE does not have to know all physics in advance. The Model
Discovery Engine (`physical_agent.model_discovery`) searches model
structure and returns hashed, executable equations. BFM, BioSimulator,
and reduced-order engineering models are domain applications of the same
loop. v0.1 is synthetic ODE/PDE recovery, not human-data identification.

Rejected: a frozen neural net as the only “model”; treating reconstruction
as success; pitching this as first-to-learn-brain-equations.

## 2026-08-29: Novelty is neural-field discovery, not first brain equations

Do not pitch MBFM as the first system to learn equations of whole-brain
dynamics. Kashyap et al. 2025 already fit ROI-level nonlinear network
ODEs from HCP fMRI. Omejc et al. 2026 (ENEEGMA) already searches
interpretable equation structure on EEG, as single-node models, and
leaves whole-brain coupling and PDE/neural-field grammars as future
work.

The open target is automated discovery of a **multiscale whole-brain
neural-field** dynamical system: continuous \(\partial_t u=\mathcal F[u]\),
spatially heterogeneous laws, hidden states, unfused \(H_q\), search
over model structure. Synthetic experiments 0–6 recover a known plant
of that form. They are not that discovery result.

## 2026-08-28: MBFM is the scale hierarchy

“Brain Foundation Model” in the literature is a pretrained model over
EEG/fMRI/iEEG or imaging. Franklin’s BFM is that plus mechanistic
operators at each scale, coarse-graining \(C_k\), and
\(G(\text{composition})\rightarrow a(x),D(x),b(x)\). Synapses enter as
effective statistics. Experiments 0–6 are the program.

Rejected: treating reconstruction as success; jumping to a complete
brain; thought decoding. The hierarchy is not a later extra.
Experiments 0–6 are implemented as SINDy / lstsq / SGD on synthetic
trajectories. Encoder weights stay a separate missing adapter.

## 2026-08-28: FBFM Experiment 0 is synthetic discovery, not encoder weights

The research spec for a brain foundation model (observations → latent
field → future state, then sparse neural-field equations) starts as
**Stage A / Experiment 0**: recover a known coupled `(u, W)` plant on a
cube. That is equation discovery with hashed artifacts and scientific
status labels.

It does **not** fill `FoundationModelAdapter`. That slot remains missing
until encoder weights are bound. Experiment 0 must not be reported as a
trained foundation model, as human-data support, or as
`BIOLOGICALLY_IDENTIFIED`. `W` stays a latent learned-state field.

Rejected: empty file stubs for every later backend; treating SINDy
recovery on synthetic data as a complete brain; promoting reconstruction
to the primary metric.

## 2026-08-27: M1/M2 names; composition not concepts; ΔW must explain new behavior

Keep numeric stages 1–16 so the first paper stays stage 3. Methodological
rungs are named by slot — **M1 identifiability** after observation models,
**M2 timescales** before cognition — rather than leftover ids 17/18.

Stage 13 tests relational/compositional generalization
(`learn f(A,B), f(A,C), g(B,D)` → predict unseen combinations/relations).
A model that only learns another semantic embedding can still match a
held-out concept template; that is not world-model structure.

Stage 14 is the decisive cognition benchmark. After
`W_before → experience R → W_after`, predicted `ΔW` must explain new
behavior on questions or situations never presented during learning, not
merely a changed neural response on a training probe. That makes stage 16
a map from a desired `ΔW` to an input/control trajectory rather than
stimulation of a semantic unit.

The dividing line is: 1–8 *does the brain behave like this predictive
field?* 9–16 *does that field contain and update a world model?*

Rejected: numbering methodological rungs 17/18; scoring stage 13 as
concept prediction; treating a bigger A-probe as learning success.

## 2026-08-27: cognition bridge after system identification

Stages 1–8 remain a predictive neural-field program. They stop at system
identification. The missing half is the bridge

activity dynamics → hidden brain state → world-model dynamics → learning
→ causal control

implemented as stages 9–16, with two methodological rungs inserted
*earlier* in display order: identifiability (a point `û` from `y=Hu` is
not unique) after the observation operators, and multi-timescale (EEG /
BOLD / plasticity cannot share one `τ`) before semantics.

Stage 16 is an open-loop input on a toy plant that moves a slow `W`. It
is not thought encoding, not implant authoring, and not stimulation of a
person. Held-out concepts (stage 13) are scored against a declared
template vs a shuffle — train-set classification is not the metric.

Rejected: treating a synthetic field forecast as a world model; collapsing
cross-subject/session/stimulus splits into one score; scoring semantics
as classification of concepts seen in training; shipping a stimulator
under the name "control."

## 2026-08-27: brain field is a prediction ladder, not a complete model

A learned continuous 3D brain field is a sequence of hashed experiments,
each of which can stand alone:

1. synthetic 3D PDEs on an ellipsoid (prove `F_θ`)
2. future-state prediction as the metric (not reconstruction)
3. one modality, fMRI-shaped volumes (the first paper)
4. EEG and ECoG as separate fast-dynamics experiments
5. hidden coupled fields when `u` is not Markovian
6. cube → ellipsoid → brain mask → subject anatomy → DTI, one at a time
7. unfused `H_EEG`, `H_fMRI` of the same latent field
8. inference only after prediction works

The first paper is stage 3: *can a learned 3D field predict unseen activity
better than parcel and latent-state models?* A synthetic win on known PDEs
does not close that question. Human volumes, FNO weights, subject MRI, and
a "complete brain" run are missing or refused. This ladder is not the DMS
cube-face agent (`neural_field_env`).

Rejected: jumping to a complete brain model; scoring autoencoder
reconstruction as success; concatenating EEG+fMRI as the latent field;
treating a synthetic stage-1 pass as human fMRI evidence.

## 2026-08-27: whole-brain field, unfused observers, foundation model as a slot

The neural-field plant is a whole brain: regional masses on a declared
atlas with delayed long-range coupling. A cortical sheet is a geometry
option for selected cortical regions. EEG, ECoG, and fMRI are
*observation operators* of that plant, not fused inverses and not a
thought decoder. ECoG is allowed only as evaluation of a synthetic (or
later, public) recording — `brain_interface` still refuses implant
authoring. The hashed multimodal episode is what is reusable as a brain
foundation-model benchmark; the encoder itself stays `missing` until
weights are bound.

Rejected: making the 2-D cortical sheet the plant; treating EEG as region
timeseries; fusing EEG+ECoG+BOLD into one inverse; training a foundation
model in-repo; claiming `physical_validation`; using ECoG as an excuse to
author grids.

## 2026-08-21: field resolution is a lattice, not a PDE

The DMS plant is still a continuous PDE. (L, N, Δr) only choose how that
field is sampled: x_ijk=(iΔx,jΔy,kΔz), u_ijk(t)≈u(x_ijk,t). Putting N
or Δr in the equation string would make a lattice dynamical system.
Isotropic Δr is the usual experiment; (Lx,Ly,Lz,Nx,Ny,Nz) remains
available. 101³ is allowed only with `allow_large`. Coefficients in the
PDE are in the same units as L and Δ. Missing L stays missing (grid
units), not a silent metre.

Rejected: folding Δr into the RHS language; silently rounding L/Δr;
silently downsampling 10⁶-site lattices.

## 2026-08-21: agentic PDE means named I/O faces, not colocated bumps

A PDE is an agent here when observations enter on a specified input
section and actions are read from a specified output section — even just
the xmin and xmax faces of a Cartesian cube. The volume in between is the
plant. Periodic BC is refused because it glues those faces together.
Hebbian `matmul(m,u)` stays 1-D; a cube uses local fields and
`in_face`/`out_face` masks. The readout is still a fixed integral, not a
trained controller. Navier–Stokes stays missing.

## 2026-08-21: typed PDE systems, not free Python and not a trained readout

Users can enter a system of PDEs (ASCII or a LaTeX subset) and run the
DMS learning ladder on that system. The language is an AST whitelist
with empty builtins. Unknown TeX macros are refused. Action selection
stays a documented spatial threshold on `u`. `ΔI` remains a software
comparison on a synthetic graph. 3-D and Navier–Stokes stay missing.

Rejected: `eval` of user Python; a trained neural controller; claiming
the LaTeX path is a TeX engine; treating a compile/Test-0 pass as
intelligence or `physical_validation`.

## 2026-08-14: Sculpt is a mode, not a standing viewport chrome

The brush panel is for authoring a printed mesh. Most sessions are looking at
a machine. Keeping that panel (and a Sculpt tool-row button) on screen for
every document was chrome in the way: it covered the viewcube because
`#sculptPanel { display: flex }` overrode `hidden`.

Sculpt now follows Terrain: hidden until asked for. Insert, the command
palette, and `B` still reach the same `btnSculpt` click target. Done turns
the mode off. Mate, Section, and Terrain stay where they are.

The scale bar had the same class of problem: a fixed `bottom: 2.6rem` sat
inside the tool row. It now lives in that column, above the buttons, and
the column passes clicks through empty space beside the bar.

Rejected: leaving the tool-row button while only fixing CSS; hiding Mate.

## 2026-08-13: The LLM is a generator inside the loop, not the loop

An LLM predicts tokens; it does not occupy space and it cannot hold
authoritative engineering state in a context window. Franklin already saw
the failure mode: a connected mate graph with tests green, and a viewport
full of parts piled at the origin.

The Problem Solver MVP keeps a working graph as the authority. Candidate
worlds are deltas on that graph. Constraints prune with a typed reason.
Geometry is one constraint engine (AABB lower-bound gaps), not a second
architecture. The model may emit frames, joints, and small parameter
vectors; the compiler places solids; the judge returns numbers
(“0.083 m apart, required ≤ 0.05 m”). Hypothetical candidate facts never
become persistent world-model facts.

This is MVP 0 — ball-color plus assembly geometry — not the thirty-section
end state. It exists so the hypothesis (goal-directed transformation over
structured possible states) can be tested, not assumed.

Rejected: prompting the model into being a CAD kernel; treating
mate-graph-only as geometric correctness; a Studio debugger / Neo4j /
learned search policy in this batch; setting `physical_validation`.

## 2026-08-13: A next-gen brain interface is a wearable layout, not a catalogue pick

The request was a designer for a next-generation non-invasive brain
interface: physical modalities, cost, space, biocompatibility; optimize
spatial resolution, safety, temporal resolution, and cost.

Franklin authors headset architectures — channel count, montage, hoop
geometry, hybrid sites — against a declared coupling library. The
catalogue is the physics floor (skull-smeared EEG is not millimetre spike
imaging). The compiled assembly is a cage + sensor pucks + nape pack worn
on a cranial envelope, not a ranked JSON row. Hypothesized couplings
(walk-around OPM, acousto-electric, RF scattering) get layouts with
`missing` performance so they cannot win by invention. Hybrids are two
instruments. Stimulation and penetrating arrays are refused.

Rejected: treating a Pareto list of EEG/MEG/fNIRS as the product; putting
a public LLM auto-research farm on physide.org; claiming ISO 10993 or FDA
from the ranking; treating haemodynamic millimetres as spike-timing
millimetres without saying so; setting `physical_validation`.

## 2026-08-13: A 3-DoF arm must look like one arm

Mate-graph connectedness was not the remaining product problem. Propose
already emitted one floating body and three revolute mates, and the tests
passed, while the viewport showed four green gadgets piled on the linear-axis
demo. Drive modules stood each child off along alternating Z/Y/Z axes;
ghosts painted every added solid uniform green; ``frameAll`` still framed
the live demo.

Studio serial-arm Propose now compiles a pedestal + yaw/pitch chain and
skips drive interposition (``install_modules: false``). A full-replace
proposal draws only the candidate, in dress colours, and frames it. The
mate-graph checks stay; spatial AABB contact is now required too.

Rejected: treating a passing mate-graph test as "it looks like an arm";
claiming a UR/KUKA; setting ``physical_validation``; relaxing viewport
tests instead of fixing the machine.

## 2026-08-13: Research notes are a public board, not the handbook

There was nowhere on physide.org to post working research (semantic-space
work on the human brain, rewrite-space write-ups, and the like) without
mixing it into the product handbook or inventing a paper.

`/research` is that board. Markdown under `docs/research/`, listed in
`manifest.md`, rendered with the public science-page chrome. It is served
**without** Google sign-in so a note can be read as a public URL. The
product handbook stays at `/reference` (`docs/library/`). A note cannot
set `physical_validation`.

Rejected: dumping research into `docs/library/`; a CMS / write UI in this
batch; claiming rewrite space is the semantic space of the brain; seeding
a fake brain paper so the board looks populated. Post the work when it
exists.

## 2026-08-13: Studio chrome is product CAD, not a dashboard

The dress compiler made generated machines look like machines. The shell
around them still read as an unfinished cockpit: a 42px header packed with
four filled primary buttons, an underline mode switch, system fonts on the
landing page (IBM Plex was named but never loaded), and a Help → AI item
that clicked nothing.

Chrome is now quieter CAD: one filled Save in the header, a segmented mode
control, glass overlays over the viewport, and the bundled OFL faces on
landing/science pages. Accent remains selection/state. The landing hero
graphic is CSS, not a screenshot of a claimed robot.

Rejected: teal “AI dashboard” glow (see 2026-07-28); putting four lab
actions back on the same visual weight as Save; loading webfonts from a
CDN. Appearance only — no verifier, evidence, or ``physical_validation``
change.

## 2026-08-13: Generated robots get industrial dress, not nicer boxes

Propose already built a connected machine. What it did not do was look like
one. Every generated link was a box (or four-wall hollow rectangle) plus a
tube collar, with a uniform section and no joint-to-link continuity. Drive
covers and CadQuery lofts existed off that path and were not the default.

Dress is now a compiler pass on functional morphology, not an opt-in garnish
and not a second CAD kernel. Joint modules are tubes about the joint axis,
sized from the declared interface (which co-design already rewrites to
reducer OD). Links are cones or tubes along the span that fair into those
radii. Covers and accent rings are cosmetic (``collides=False``). Cable
egress is a named ``cable_exit`` port. One palette is the visual language
when the author left the default grey.

Rejected: treating connectedness as the remaining product problem; making
dress an off-by-default Studio flag; depending on CadQuery loft for the
default path; claiming a UR/KUKA product or setting ``physical_validation``.
``envelope_style="prism"`` remains for tests that need the envelope.

Studio chrome (glass overlays, two-tone mark, teal accent, landing hero) is
appearance only. It does not change evidence, gates, or
``physical_validation``.

## 2026-08-14: semantic space is a declared world-model graph, not rewrite space

The first cut of a brain world model lives in Franklin Neuro as its own
object: a typed concept graph, an activation vector, and a **declared**
region→concept map with a linear readout from region means. Recordings
ingest as hashed kinds. A brain model composes atlas + one plant +
recordings + semantics. Bio's organ layer is the BOM (atlas slots,
cell-type labels, missing perfusion), not a coupled cortex.

The High-D tube agent cartoon remains not-the-space and still lists
``semantic_space_of_the_brain`` in its own ``missing``. Rewrite space and
Poincaré embeddings stay Core retrieval/info-geometry objects. Bio still
must not import Neuro; Core still reaches both only through
``importlib``.

Known failures: activating without a map
(``region_concept_map_missing``); projecting scalp EEG as if it were
region activity (``eeg_is_not_region_timeseries``); claiming thought
decoding; mating FBA to the brain organ (``cell_organ`` rejected).

Rejected: upgrading ``rewrite_space.py`` into a brain model; inferring a
map from EEG; fusing EEG+MEG+fNIRS into one inverse; coupling *E. coli*
FBA to cortex; setting ``physical_validation``.

## 2026-08-13: Bio gets a CAD loop, not more solvers

The useful missing piece in Franklin Bio was not another submodel. It was the
constructible loop CAD actually provides: named parts, explicit joints, a
checker that returns typed faults, a bill of the assumptions the answer rests
on, and an experiment sheet of tests that would kill the claim.

``franklin_bio.design`` is that loop. Couplings are a closed catalogue:
``growth_dilution_atp`` is wired; ``tissue_em`` is missing; ``metabolism_tissue``
is **rejected**. Rejected is not a research gap — mating FBA to the tissue
sheet would invent shared state and launder ``multi_scale_validation``.
Declared-missing parts (replication, signalling, pattern-suit) sit on the BOM
as notes until someone mates them as if they produced values.

The experiment sheet runs negative controls the pack can actually express
(no-carbon, known-essential knockout, burden below ceiling). Passing them does
not close ``physical_validation``. Core still reaches Bio only through
``importlib`` in ``science_modules``.

Rejected: silently coupling WCM to tissue; treating a held falsifier as
physical validation; adding signalling/replication/perfusion as if they existed.

## 2026-08-12: 3-DoF arm is a chain; Terrain off clears; visible scrollbars

Asking for a 3-DoF arm was staging three unmated joint modules (green
proposal ghosts). A serial-arm or hand+arm goal now **skips the LLM design
tree** and compiles one connected ``compile_codesign`` chain. Flash-Lite was
still emitting N ``add_revolute_joint`` compounds that could pass the tree
checker with a dummy parent in parameters. ``disconnected_mechanism`` also
rejects two or more of those compounds.

The Terrain **Remove** button raced an in-flight generate, so ground came
back after clear. Clear now bumps a generation epoch and splices
``kind: null``. Remove is on the tool row (not only on the hidden terrain
strip). Viewport zoom is a range slider; overflowing tool rows keep a
visible horizontal scrollbar.

Rejected: treating N copies of a 1-DoF module as N-DoF; leaving terrain in
the document when Remove is pressed.
``physical_validation`` stays false.

## 2026-08-12: Information as rewrite-compression density; futures as a cone

The user's formalization is a ladder: finite graphs, then a Cauchy-complete
graph limit, then smooth manifolds. Franklin implements the first rung.

**Information** is rewrite-compression density (RCD): world-model *extent*
gained per graph rewrite. Extent is dominated by directed descendant fan-out,
not by node count. One causal rewrite that widely extends the model (`E=mc^2`)
outranks many isolated observations (small talk). Shannon
`expected_information_gain` on a `CommunicationAct` stays a free float / new-
proposition count; it is not this measure. If "RCD" was also meant as
Lott–Sturm–Villani Ricci-curvature-dimension, that geometry is declared
missing with the Cauchy/manifold rungs.

**Future state space** is the agent's reachable graphs under *allowed*
rewrites within a horizon of rewrite depth, not seconds. Merge without contact
is refused and listed as blocked — outside the cone. The shape is Levin-like
(a cognitive light cone). It is not a biological or morphogenetic certificate.
`path_inference` remains a single proposed trajectory; Poincaré embeddings
remain a retrieval metric. Neither is the manifold limit.

Rejected: inventing a continuum or Ricci flow; calling this the semantic space
of the brain; treating utterance count as information; coupling to WCM/FBA;
importing Neuro into Core (contact/merge is mirrored on graphs, not shared).
`physical_validation` stays false.

## 2026-08-12: Agent constitutive set, tissue bioelectric, declared pattern-suit

The ~10 equations are an **agent cartoon** (voltage, High-D conductance,
Hebbian ``D``, decay, sigmoid, input, contact, merge/diverge). They are not a
whole-cell model. WCM stays the Bio cell stack (FBA + expression + evidence).

Tissue is now a **bridge for bioelectric only**: a 2-D voltage/conductance
sheet that can restore a scrambled pattern from frozen ``D`` / ``Vstar``.
That is the tissue-level object a Levin-shaped body-maintenance garment would
need. Perfusion, multicell coupling, and ECM stay missing.

The EM **pattern-suit** is a declared-missing adapter (``tissue_em_coupling``,
individual anatomy, safety limits). No coil geometries, stimulation
parameters, or clinical claims. The tissue sheet accepts a declared stimulus
``I`` so a future coupling has a place to plug in.

Rejected: implementing a working body-control suit; coupling FBA to the tissue
sheet; calling the agent cartoon "the semantic space of the brain"; importing
Neuro from Bio (operators are duplicated on purpose).
``physical_validation`` and ``multi_scale_validation`` stay false.

## 2026-08-12: Brain is the first organ, not a sibling of Bio

Neurons are not a unique scale (Levin). The brain is an organ; the enteric
nervous system is another; a heart is another. Franklin Bio's organ layer is
now a **bridge** for the brain as the first organ instance. Tissue stays
declared missing. ENS and heart stay declared organs. ``multi_scale_validation``
stays false: an *E. coli* cell pack plus a cortical field are not a coupled
organism. No perfusion or general organ twin is invented.

Rejected: keeping Neuro as an ontological layer above biology; filling tissue
because organ is named; merging the pip extras in the same commit (tools still
live in ``franklin_neuro`` until a package move).

## 2026-08-12: Neuro equation compiler instead of another hidden preset

Franklin Neuro was a fixed Robinson demo. A researcher could not type a neural
field equation and run it. Adding a second hard-coded model would have repeated
the same problem under a new name.

Shipped a **restricted equation language** (no ``eval`` / ``exec`` / import)
plus a 2-D periodic-sheet integrator. Kernels are declared (gaussian /
exponential / mexican-hat). Stimulus and initial data are explicit. The
program is hashed. Folded cortex, individual MRI, TVB, and SimNIBS stay
``missing``. Parameters tagged ``FITTED_TO_SPECTRA`` still cannot be cited as
evidence about spectra.

Rejected: ``eval`` of researcher Python; silently substituting the Robinson
loop when the typed equation fails; claiming a sheet is a brain; upgrading
geometry class without an adapter.

## 2026-08-12: Welcome overlay + no Part-0 boxes after a failed LLM tree

The Design Studio welcome card re-showed on every refresh while the live
scene was empty. AI mode stages digest-gated ghosts without mutating the
live assembly, so the card sat on top of the three green preview boxes and
had no dismiss control.

Fix: hide the card in AI mode, while a pending proposal / ghosts exist, when
the scene is non-empty, or when the user dismisses it (× / Esc, session).
`refresh()` no longer ties visibility only to `scene.empty`.

Separately, Build from goal was falling through to Part-0 after a configured
LLM returned a hollow/skipped tree. Part-0's default serial arm is the same
few box links every time (`seed=0`), which looked like a successful machine
(`fab_ready` recovered) and was a canned recipe in all but name.

Fix: Part-0 remains the **offline** path (`unavailable` / `unconfigured`).
A configured model that fails the design tree is an honest harness failure
and does not stage those boxes. `physical_validation` stays false.

Rejected: auto-applying ghosts; keeping the card until Apply; substituting
Part-0 boxes so Build always "produces geometry."

## 2026-08-12: LLM design tree (kinds → parts → placement)

Consistently good machines are not a canned recipe that skips the model, and
they are not a one-shot `mate_parts` dump. The model has to reason through a
tree: what kinds of parts the machine needs, which catalogue builders fill
those kinds, and where each part goes. Franklin checks every node against the
live catalogue (unknown SKU, skipped layer, invented port) and only then
compiles `add_part` / `mate_parts`. A library compound
(`add_linear_axis`, `compile_codesign`, `design_aerial_vehicle`) is allowed
only after `kinds[]` still names the constituent roles.

Rejected: auto-emitting a morphology recipe when the goal matches "drone" or
"linear axis" (that skips the reasoning); accepting `batch_design_tools` as
the primary Propose path; inventing builders or ports. `physical_validation`
stays false.

## 2026-08-12: Local-first product; hosted is a limited demo

Keep the hosted demo bounded. Run real-time simulation and extended AI sessions locally.

**Product:** require a local checkout. Design Studio is a browser UI over a
kernel on the same machine (Jupyter / ComfyUI / self-hosted n8n shape). MCP
is a local power tool. ``https://physide.org`` is brochure + capacity-capped
demo (``FRANKLIN_STUDIO_PROFILE=demo``), not the place to do real work.

**Later:** a paid cloud option if/when hosted compute is billed. That is a
new product (quotas, isolation, bigger machines), not a flag on this VM.

Supersedes the 2026-08-11 lock “users must not need to install Franklin.”
The demo and workstation use the same codebase.

## 2026-08-12: Fail-and-fix mutators + local shop zip

The mechanical hole was that ``apply_revise`` only widened ``joint_travel_min``
and Studio AI stopped after one LLM batch. Shipped three requirement-preserving
mutators (travel, prismatic reach, free ``length_m``), deterministic
``apply_revise`` on AI previews (no extra model turn), and a shop-kit zip
streamed from the session workspace.

Shop kits use local storage, with an 8 MiB archive cap. Meshes over 512 KiB
are omitted. Archives are cached by design hash. ``include_balance`` is false on the download path so a click does
not start MuJoCo. ``physical_validation`` stays false.

Rejected: auto-swapping motors or deleting mass to close ``mass_max_kg``;
inventing continuous torque; promoting the zip to a release; extra LLM revise
loops on Propose.

## 2026-08-11: Dry-run fault-aware LLM revise (unknown joint / ports)

Non-hollow ``llm_tool_batch`` dry-run failures (e.g. ``unknown joint
'joint_base'`` when ``mate_parts.joint`` was treated as a name) get **one**
fault-aware LLM revise turn: fault text + assembly rules (create parts before
mates; joint types are ``fixed|prismatic|revolute``; prefer
``compile_codesign`` / ``add_linear_axis``; do not invent ``joint_base``).
``mate_parts.joint`` / ``joint_axis`` are enum-constrained in the batch schema.
If revise still fails, Propose falls back to ``morphology_brief`` (honest;
may be informational); Build falls through to Part-0. Still not a live MCP
agent; ``physical_validation`` stays false.

Rejected: stuck ``ok=false`` on invented joint names without revise or
fallback; silently inventing ``joint_base``; claiming dry-run success equals
``physical_validation``.

## 2026-08-11: Nested anyOf arguments schema for Gemini batch tools

Gemini free Flash-Lite fills tool args when nested ``properties`` +
``required`` are declared; open ``{type: object}`` yields hollow ``{}``.
Studio AI ``openai_batch_tool_spec`` therefore uses one
``batch_design_tools`` tool whose ``calls[]`` items are ``anyOf`` per
allowlisted mutator (single-value ``enum``, not ``const`` — Gemini rejects
``const``). Each variant declares nested ``arguments`` properties from
``BATCH_TOOL_ARGUMENT_PROPERTIES`` and ``required`` from
``BATCH_TOOL_REQUIRED_KEYS``. JSON Schema ``maxItems`` is omitted on
``calls`` because Gemini OAI-compat returns 400 for that combo; length is
still capped server-side. On HTTP 400, Propose falls back to
``openai_batch_tool_spec_flat`` (union of known properties). Legacy
``arguments_json`` remains parse-compatible only.

Rejected: staying on open object schemas; relying on ``arguments_json`` as
the primary fill path; switching to paid/Pro models; ``const`` discriminators;
claiming dry-run success equals ``physical_validation``.

## 2026-08-11: Mate port inventory in Studio AI context pack

``build_ai_context_pack`` now includes ``ports`` on catalogue/printed/
machined builder rows (and session instances) from the same part
definitions Studio/MCP ``mate_parts`` resolves. The LLM must mate only
listed port ids — not invent ``base``/``tip``. Budget truncation may drop
envelope/params but keeps ports on listed builders. Optional one revise
turn after a dry-run unknown-port fault feeds the error into the nudge.

Rejected: silently inventing default ports; omitting ports under slim
compression; claiming physical_validation from a successful mate dry-run.

## 2026-08-11: Gemini OAI-compat → arguments_json for batch tools

Superseded by nested anyOf (see entry above). Kept as historical context:
string-JSON was an interim workaround while the fill-path root cause was
open nested objects.

## 2026-08-11: Hollow batch_design_tools rejected; Build tries harness first

Gemini Flash-Lite often returned ``batch_design_tools`` with empty
``arguments: {}``, which dry-ran into ``KeyError`` and produced no geometry.
Studio AI now validates required keys before dry-run, optionally retries once
with a catalogue few-shot nudge, clears hollow calls, and falls back to
``morphology_brief`` on Propose. Build from goal reuses the same harness
attempt before Part-0 ``run_prompt_to_fab_ready``. Still not a live MCP agent;
``physical_validation`` stays false.

Rejected: presenting ``kind=llm_tool_batch`` for hollow calls; skipping Part-0
without an honest harness failure path; claiming fab_ready from the harness
alone.

## 2026-08-12: Temporary open auth flag (FRANKLIN_AUTH_OPEN)

Hosted PhysIDE may temporarily skip Google OAuth and the invite gate when
operators set ``FRANKLIN_AUTH_OPEN=1``, or
alias ``FRANKLIN_AUTH_DISABLED=1``. Opt-in only; unset/``0`` restores normal
hosted gates. Google and invite code paths stay installed — bypass only.
This is **temporary MVP open access**, not a permanent auth model. Local
``make design-studio`` is unchanged when the flag is unset.

## 2026-08-11: Studio AI inventory-first context pack

Studio AI Propose / Build LLM turns inject a per-build
``build_ai_context_pack`` (``hardware/studio_ai_harness.py``): allowlisted
batch tools with arg hints, compact ``list_parts`` catalogue inventory
(all catalogue/printed/machined builders; dimension-table ``spec:*`` rows
compressed with ``truncated`` + counts), session digests/instances/mates/
requirements, and AI-mode constraints (``physical_validation=false``,
missing stays missing). System prompt requires using only listed builders
and tools. Still one-shot ``batch_design_tools`` (not a live multi-hop MCP
agent). Evidence / HIL / waiver stampers stay off the batch allowlist.

Rejected: thin goal+digest-only prompts; inventing catalogue SKUs; expanding
the allowlist to evidence stampers; claiming ``physical_validation`` from the
pack or model plan.

## 2026-08-11: Studio AI Propose mini-harness (batch_design_tools)

Studio AI **Propose** may ask a configured OpenAI-compatible LLM for one
``batch_design_tools`` call: an ordered list of allowlisted design mutators
(``hardware/studio_ai_harness.py``). Franklin dry-runs the batch as a single
digest-gated proposal (same Apply/Reject path as cockpit). It is **not** a
live multi-hop MCP agent and **not** a “prime harness” over the whole tool
surface.

Evidence stampers, HIL, and waiver tools stay off the allowlist. When the LLM
is unset, rate-limited, or returns an empty/invalid batch, Propose falls back
to deterministic ``morphology_brief``. Chat never claims
``physical_validation`` from a model tool plan.

Rejected: unrestricted MCP tool loops from chat; promoting LLM batches to
measured evidence or ``physical_validation``.

## 2026-08-11: MorphologyBrief for dextrous hand+arm (not body_plan stubs)

Prompt briefs like "dextrous robot hand with arm" were falling through to a
1-DoF ``auto_arm`` seed — wrong morphology that could still Part-0 fab-green.
Phase 1 inserts a small ``MorphologyBrief`` / ``CapabilityBrief`` layer
(``hardware/morphology_brief.py``) before seed selection:

1. **Branched IR** — ``architecture_intent`` with arm chain → palm → N finger
   chains (not anthropometric ``body_plan`` hand stubs). Wired through
   ``_arm_with_hand_codesign_source`` in the autonomous designer.
2. **Capability requirements** — parse grasp DoF / reach / payload / fingertip
   force from the goal; stamp after codesign via ``set_requirements``. New
   kinds ``grasp_dof_min`` and ``fingertip_force_min_n`` stay unevaluated /
   missing until finger joints or tactile/actuator evidence exist.
3. **Fab gate** — kit emission re-checks capability rows and refuses
   ``fab_ready`` when they fail or remain missing (so a hand brief cannot
   fab-green as a 1-DoF serial arm).

Rejected: inventing fingertip force from holding torque; claiming
anthropometric human-hand geometry; contact/grasp simulation certificates;
``physical_validation`` from the seed.

## 2026-08-11: Neuro v1.0 analytic geometry over inventing SimNIBS

Franklin Neuro needed a forward operator for inverse research without
pretending subject MRI exists. Shipped a **declared analytic three-sphere**
lead field (literature conductivities, 10–20 subset, radial cortical shell)
plus LORETA/MNE baselines and a **field-informed** inverse whose prior is the
same linearised neural-field step used generatively.

“Better than LORETA” is defined only by the pinned synthetic recovery suite
(mean localisation error and dispersion, matched λ protocol). SimNIBS stays
an unavailable adapter — no silent geometry-class upgrade. Gaussian scalp
projection remains a coherence-filter demo, not a localisation path.

Rejected: inventing individual anatomy; claiming clinical millimetre accuracy;
setting Core-style ``physical_validation`` from simulation.

## 2026-08-10: more robotics morphologies for prompt→fab_ready

Closing remaining seed gaps without inventing evidence:

1. **``quad`` vs ``quadruped``** — bare aerial ``quad`` used substring match and
   classified quadrupeds as aerial. Legged/wheeled intent is checked first;
   aerial uses ``quadcopter``/``quadrotor``/``\bquad\b``.
2. **High-DoF arms** — default reach scales as ``max(0.20, 0.12 * dof)`` so
   joint clearances do not consume every link.
3. **Rotary indexer** and **quadruped** architecture_intent seeds (mechanism
   domain). Quadruped is not anthropometric body_plan.

Aerial drones stay ``shop_only`` until real aerial fab/release evidence exists.
Rejected: claiming gait or airworthiness; inventing continuous from holding.

## 2026-08-10: prompt→fab_ready for linear + wheeled robotics

Two remaining prompt→fab gaps closed without inventing evidence:

1. **Prismatic continuous** — ``ensure_prismatic_drives`` prefers catalogue
   frameless BLDC and stamps Drive continuous as ``declared`` from the part's
   published continuous (not stepper holding). Driver harness AWG uses
   switched/plant current. Kit-bag parking is just outside the machine AABB
   so IR-drop checks stay meaningful.
2. **Wheeled base seed** — ``wheel`` / ``mobile`` / ``differential drive``
   keywords map to mechanism and a two-revolute-hub free-standing
   architecture_intent (catalogue wheel SKUs stay withdrawn).

Rejected: promoting holding torque to continuous; claiming locomotion or
``physical_validation``; inventing McMaster wheel SKUs.

## 2026-08-10: dotted instance ids must not break electrical nets

Endpoints are ``instance.port``. Hierarchical kits use dotted instance ids
(``carriage.link_1_linear_motor``). Parsing on the first ``.`` made wired
loads look unconnected and falsely failed ``interfaces_closed`` after a
successful harness scaffold.

``electrical.parse_endpoint`` / ``endpoint_instance_id`` split on the last
``.`` (ports do not contain dots). Same helper is used from harness, power,
system graph, and fab_close orphan-PSU scrub.

Rejected: inventing continuous torque to clear the remaining linear-axis
``evidence_status`` cause; claiming the electrical pass is physical validation.

## 2026-08-10: task-shaped fab_ready loop

Part-0 fabrication readiness now has the same product shape as the block-move
task loop: judge ``fab_ready`` → revise typed causes → re-judge until pass,
no progress, or budget. Gate closers stay inside ``close_fab_readiness`` /
``apply_fab_gate_revisions``; the agent-facing surface is
``run_fab_ready_loop`` / ``run_prompt_to_fab_ready`` (MCP + CLI
``run-fab-ready``). Kit emission uses that loop once.

Rejected: inventing continuous torque or stock to force a pass; claiming
gait / HIL / ``physical_validation`` from Part-0 gates.

## 2026-08-10: prompt→fab_ready packaging + fab-gate revise

``close_fab_readiness`` now packages movable joints
(``package_all_movable_joints`` + clear stack interference), declares Drive IR
for unpackaged prismatic joints, mates kit-bag electricals, scaffolds harness,
and scrubs orphan ``harness_psu`` when no loads were wired. Kit emission runs
the fab_ready loop against typed fab causes after deferred evaluate.

``remount_drive_stack`` clears both rotary-stack (gearset→joint) and
drive-module (housing→parent) topologies. Prismatic joints with a Drive IR
count as packaged. Structural waivers make the structural gate applicable so
they are examined rather than vacuous.

Rejected: inventing stepper continuous torque; renaming shop-buildable to
fab_ready; claiming gait / physical_validation.

## 2026-08-08: MCP harness ack opens library @gated verifiers

``acknowledge_harness`` (used by MCP ``acknowledge_harness_instructions``)
now calls ``mark_oriented``. Previously only the transport gate unlocked, so
nested ``@gated`` entry points (e.g. ``analysis.check_interference`` inside
``design_aerial_vehicle``) still raised ``HarnessNotAcknowledged`` after a
correct MCP acknowledgement. ``get_and_acknowledge`` remains the one-shot
CLI/helper path; it no longer double-marks.

Rejected: leaving library orientation only on ``get_and_acknowledge`` /
``FRANKLIN_HARNESS_ACK`` while MCP agents use a separate ack path.

## 2026-08-08: the library door must match the MCP door

``FRANKLIN_HARNESS_ACK`` must carry the contract's content hash; ``=1`` is
refused. Every claim-producing entry point across ``physical_agent.hardware``,
``franklin`` and ``fel`` is gated (894), and every public callable is
classified by one of three signals — structural (touches design state), lexical
(the name says it decides or mutates), or a read of the body (does it assign to
a parameter, write a file, rebind a global). The third exists because the first
two left 595 callables described as "pure formulas, correctly left open", which
was an assertion; reading the bodies found 10 that were not.

Rejected: a single lexical rule over name prefixes. It classified 23% of the
surface and reported 100% coverage of that 23%.

## 2026-08-08: battery pack auto-add family + smaller modular packs

``generate_humanoid_catalogue`` gains a battery-pack family that auto-fills
the modular S×Ah grid from transcribed anchors (mass ∝ Wh, envelope from mean
pack density). Modelled rows stay ``estimated`` / not orderable. Eight smaller
modular ``real_component`` packs (down to 3S 0.85 Ah / 72 g) make aerial
inventory light-craft capable without inventing vendor SKUs. Hardware
``BATTERY_CELLS`` and ``BATTERY_PACK_PRESETS`` expose the same sizes to builders.

Rejected: screening small packs as available Tattu SKUs without a snapshot;
letting modelled packs into aerial ``real_component`` inventory.

## 2026-08-08: fab_close stamps supply + DFM; spacers close FH-1 mates

``close_fab_readiness`` records a supply look on every placed instance
(``status=unknown`` — designation noted, distributor stock not queried) and
runs declared-feature DFM screens on fabricate parts (machining for metal
constructive shells / spacers; injection only for clear plastics). Empty
``never_checked`` / ``never_screened`` inventories no longer pass full
``fab_ready`` by silence. Mate spacers already bridged kit stand-offs; FH-1's
``mate_not_touching`` list closes the same way under fab_close.

Autonomous designer walk/carry claims attach simulated evidence from
``simulate_free_base_hold``, ``mjcf.simulate_assembly`` (tip payload), and
``walk.execute_plan`` (``run_walk_check``).

Rejected: inventing ``active`` stock; screening aluminium shells as castings
because fabrication notes mention FFF; claiming gait or physical_validation.

## 2026-08-08: empty supply/DFM inventories fail full fab_ready

``supply_closed`` and ``dfm_closed`` used to pass when nothing had been
checked, while reporting "N never checked / never screened". That made
``fab_ready=true`` on kits that had never looked at procurement or process
screens. Default ``FabReadyContract`` now requires supply checks and DFM
reviews; unchecked / unreviewed parts fail with ``supply_never_checked:*`` /
``dfm_never_screened:*``. ``shop_buildable_contract`` keeps those soft so a
shop kit can still mean buy/make + geometric process without claiming an
obsolescence audit.

Rejected: inventing supply/DFM pass marks in fab_close; treating
``goal_stated`` (assumed) as walk/carry satisfaction.

## 2026-08-08: body_plan morphology visible on FEL + functional claims

Free-standing multi-limb autonomous seeds project ``body_plan`` segments onto
the FEL design as ``seg_*`` components and bind walk/carry language to
``locomotion_hold`` / ``locomotion_walk`` / ``payload_capacity`` requirements
that demand simulated evidence. Hold attaches from
``simulate_free_base_hold``; walk only when ``run_simulate``; payload stays
unresolved until a tip-load check exists.

Rejected: leaving morphology only inside the codesign compiler program;
satisfying walk/carry from the goal text.

## 2026-08-08: Physical Language v1.0 stable FEEL intermediate

Pixels, meshes, CAD, equations, and natural language stay interfaces. The
canonical intelligence object is a structured physical state plus transitions
(`franklin.physical_language.v1`). Actions are effects on relations/properties
(e.g. grasp → contact + constrain_relative). v1.0 freezes the vocabulary and
state IR, adds dynamics properties and uncertainty beliefs, bidirectional
WorldModel projection, observation grounding, trajectory/optimize/causal
runtime ops, a declared curriculum pipeline, and cognitive-loop binding.
`physical_validation=True` only when measured evidence with provenance seals
all facts — simulation alone cannot seal. v0.1 documents migrate in.

Rejected: free-text-only world propositions as the long-term IR; claiming
plant rollouts as physical validation without measured evidence; silent
curriculum completion past deploy/sim-to-real without evidence.

## 2026-08-07: joint stand-off inflates past housing AABB dead zones

``interpose_drive_module`` tries both stand-off signs and a few larger
magnitudes when the nominal offset still overlaps the housing AABB. Clear
poses prefer larger lateral (XY) distance from the world root so opposite
parallel pitch limbs go outboard instead of stacking the same world way.
Morphology flips parent-mount ``z_axis`` when attachment and joint axis
anti-align (hips/shoulders), and when distal attachments are limb-axial it
uses the parent's root-frame lateral so knees/elbows/ankles on the opposite
branch do not all face the same world ``+Y``.

Rejected: inventing hold pass; claiming gait; silently allowing stack
interference; morphology-hardcoded limb offsets inside the drive module.

## 2026-08-07: fab_close closes Part-0 without inventing balance

Kit emission for non-aerial assemblies runs ``close_fab_readiness``:
declared mate spacers (kit-bag fabricate evidence tagged ``closes_mate``),
stepper drivers + ``scaffold_harness``, duty schedule, PSU
``continuous_capacity_a``, hashed structural waiver for articulated analytic
scope, traveler package, and an explicit free-base hold attempt.

Hold tip/failure is recorded. When hold passes, bring-up auto stays true.
When it tips, ``FabReadyContract.auto_free_standing_bringup`` may be set false
so traveler bring-up does not block Part-0 after that attempt — balance stays
open (not walkable, not physical validation).
MJCF float-base omits harness-bag roots so far-away PSU/connectors do not
poison mass sampling or CoM.

Rejected: remating revolute joints through spacers; inventing hold pass;
gait/HIL; ``physical_validation=True``.

## 2026-08-07: shop-buildable kits vs full fab_ready

Shop-buildable means the shop gate set passes: complete buy/make BOM,
mechanical interfaces (electrical deferred), exports with hashes, fab process,
packaging, supply, and DFM. Kit emission seeds fabrication packages and
evaluates ``shop_buildable_contract()``.

Full ``fab_ready`` is closed by ``fab_close`` under the default Part-0 contract
(with free-standing bring-up auto optionally relaxed after a recorded hold).
``physical_validation`` stays false.

``custom``/``procurement=fabricate`` parts are treated as print/machine lines in
``build_fabrication_package`` so export hashes land. Joint stand-offs are
bridged by tagged kit-bag spacers for fab_ready mate-contact evidence.

Rejected: renaming shop-buildable to fab_ready; inventing SKUs; gait certificates.

## 2026-08-07: shop-buildable free-standing kits (still not fab_ready)

One-sentence free-standing multi-limb goals already emitted provisional kits,
but shopping left generated carriers/adapters unresolved, kit STLs often
failed allowlist writes, and fastener schedules were empty because gearsets
only carried ``bolt_pattern`` ports.

Fixes (morphology-neutral):
* generated joint carriers/adapters are ``custom`` / ``procurement=fabricate``
* kit packages write under ``workspace/artifacts/kits/``
* free-standing seeds default ``require_grounded_components=True`` (opt-out via
  brief ``False``)
* ``fastener_schedule`` expands ``bolt_pattern`` ports that declare
  ``hole_diameter_m`` / ``spacing_m`` / ``count`` into ISO designations

Rejected: claiming ``fab_ready`` or walkable; inventing vendor SKUs; flipping
``physical_validation``; humanoid product domain.

## 2026-08-07: free-standing multi-limb autonomy is mechanism + body_plan

Humanoid/biped/walker language must not invent a humanoid product domain.
Autonomy maps those goals to **mechanism**, seeds morphology with the existing
agent helper `body_plan.propose` → `to_functional_spec` → codesign
`functional_morphology`, and emits the same provisional kit path as other
mechanisms (`write_assembly_build_package`, shopping ORDER/FABRICATE, STLs).

FEL requirements stay light (`dof_min`, `free_standing_declared`). Balance,
gait, and HIL remain session/research tools and never auto-set
`physical_validation`. Kit emission does not claim walkable or fab_ready.

Rejected: production humanoid topology tables; silent gait certificates;
inventing vendor SKUs; promoting anthropometric proposals to measured mass.

## 2026-08-06: stress thinning via constructive cuts, not density fields

Printed-part lightening is stress-driven voxel removal: run estimated linear
elastic FEA, threshold against p95 von Mises (not peak corner artefacts),
protect fixed/load keep-outs, and write unloaded clusters back as
`Solid(operation="cut")` so mass properties and later FEA see real voids.

Rejected: silent mesh surgery that digests do not see; claiming
`physical_validation` from voxel FEA; inventing manufacturer lattice SKUs;
full SIMP density optimisation before a constructive write-back path existed.

## 2026-08-07: estimated single-prop attitude actuators (not airworthy)

Single-prop craft cannot invent differential-thrust attitude. Franklin now
accepts an explicit `attitude_actuation` of `control_vanes` or
`reaction_torque` with estimated torque bounds (documented defaults when
knobs are omitted). That finding is `estimated` / `estimated_pass` only; the
6-DoF sim may run with fidelity tags `estimated_control_vanes` or
`estimated_reaction_torque`, and `physical_validation` remains false.

Autonomy defaults single-prop projection to estimated control vanes so FEL
`attitude_control_authority` can be met with bounded evidence without
promoting attitude from thrust sizing. Kit packages merge ISO fastener
designations from `fastener_schedule` (no vendor SKUs) and omit zero-length
arms from single-prop cut lists.

Rejected: silent measured defaults; claiming airworthiness or fab_ready from
estimated vanes; inventing McMaster/MISUMI SKUs; setting
`physical_validation=True`.

## 2026-08-07: autonomous designer emits provisional kit packages

After a FEL episode that projects an assembly, autonomy can adopt that
assembly into a design session and write shopping list, build guide, STL
compile artifacts, and (for aerial) BOM/cut-list packages. Emission does not
upgrade episode status or set `physical_validation`.

Rejected: treating kit files as airworthiness; inventing fastener SKUs or
prices; skipping honesty blockers just to make the kit look complete.

## 2026-08-06: autonomous designer compounds via DesignStore + creative graph

Autonomy was one-shot: each run re-seeded from the brief and left only an
optional JSON dump that nothing reloaded. Compounding now reuses existing
durable surfaces:

* `DesignStore.save` / `load` under `auto_<domain>_<goal_slug>`
* `CreativeGraphStore.ingest_fel_design` after every run
* `archive_candidate` for blocked/provisional unmet patterns
* `promote_edge` only when a projection supplies `passed` + `artifact_sha256`

Rejected: a parallel autonomy memory DB; promoting hypothesized edges on
ranking alone; runtime mutation of stdlib / `fel_library`; auto-weakening
requirements when resuming a prior unmet gap.

## 2026-08-06: autonomous designer is FEL-general; domains are projections

Autonomy’s public contract is goal → FEL Core IR episode (elaborate / assess /
optional revise), not a growing pile of morphology templates. Aerial
`design_multirotor` and mechanism `compile_program` are backends invoked when
the seeded FEL design asks for them. Keyword hints only choose which parts and
projections to try.

Single-prop aerial is supported as `rotor_count=1` with central-mast geometry.
Without `attitude_actuation`, differential-thrust attitude authority remains
`missing` and the 6-DoF mixer sim refuses underactuated layouts. With
estimated vanes/reaction, authority is estimated only — never measured.

Rejected: template-only autonomy as the ceiling of design; silent SKU
invention; claiming physical validation from FEL or aerial projection;
weakening requirement demands on revise.

## 2026-08-06: autonomous designer is a template proposer, not a free author

Superseded by the FEL-general decision above. Kept for history: the first cut
used declared architecture_intent templates into the engineering harness.

## 2026-08-06: inference as current→future paths with liquid + hyperbolic + creativity

Problem solving is modeled as generating a path in the world model from the
current state to a future goal state. Four mechanisms share that graph:

1. **Univocal definition tree in hyperbolic space** — one primary sense per
   lemma+context; Poincaré embeddings keep hierarchy compact (depth → radius,
   children near parents).
2. **Heteroclinic dynamics** — sequential activation edges for local cognitive
   transitions.
3. **Creativity as long-distance per-step edges** — a creative transfer is one
   graph step that jumps hyperbolic distance, not a free rewrite of the world.
4. **Liquid CfC scoring** — a small closed-form continuous-time net ranks the
   next edge cheaply (matmul-scale), instead of sampling a large LLM at every
   branch.

**Constraints that make problems easier** are first-class: operators reduce
estimated branching and are recorded as assumptions with rollback tokens. They
never silently weaken requirements; verifiers still judge the original goal.

Rejected: replacing FEL checking with neural scores; promoting creative jumps
to verified knowledge without evidence; claiming physical validation from path
inference alone.

## 2026-08-06: close the ASI three-pillar seams without inventing validation

The ASI architecture names FEL, Solver, and PhysIDE as one loop. Franklin had
grown three world-model stacks and left generation, env curricula, MuJoCo
control, authorized HIL, and a learned native solver as stubs or disconnected
prototypes. This change binds those seams while keeping the honesty rule:

* Substrate projections are structural and lossy where assurance collapses.
* Solver generation may propose creative hypotheses; verifiers still decide,
  and hypotheses are not silently promoted to codesign sources.
* Cognitive-loop defaults are estimated structural bindings, not a substitute
  for `run_solver_episode` compile/gauntlet.
* MuJoCo envgen and the MuJoCo finger plant use `MuJoCoRuntime` exclusively.
* External HIL requires an authorization ref and a caller-supplied exchange
  function — Franklin never invents a hardware bus.
* The native solver trains only on verified hashed episodes and only ranks;
  it cannot self-certify.

Rejected: collapsing Formal English and Core IR into one type system in this
pass (too large; projection is the safe intermediate), auto-setting
`physical_validation` from software HIL, and requiring an LLM for every
solver episode (deterministic probes keep the loop offline-testable).

## 2026-08-03: intelligence and liquid control are verifier-protected layers

Franklin's solver, world model, neural field, communication, and liquid-control
subsystems follow the same rule as everything else: they propose, and the
deterministic verifiers decide. The CfC controller outputs raw actions that the
safety filter constrains before any actuator; the neural field emits candidate
sequences that are decoded and then checked; the world model records
predictions and compares them with observations. None of these layers can
self-certify. Physical deployment stays behind an explicit `missing` boundary,
and the measured success rate of the prototype controller is reported honestly
rather than tuned to pass.

The MCP surface is gated by a versioned harness-orientation step: every
non-orientation tool refuses to run until the client acknowledges the harness
instructions and content hash, so a model cannot skip the operating rules by
never being shown them.

## 2026-08-02: progressive binary display transport

Design Studio no longer needs to receive one JSON document containing every
display triangle before it can draw. `/api/scene-manifest` sends cheap collision
proxies and metadata first; `/api/scene-asset` sends compressed `FSC1` chunks per
instance. Positions are quantized inside per-chunk bounds, normals use signed
16-bit values, and indices use 16 or 32 bits as required. This follows the
runtime-delivery principles of glTF and meshoptimizer while retaining
Franklin's own source and collision representations.

Rejected: replacing editable CAD with a render-only mesh, using a neural or
image-based approximation for an engineering viewport, or quantizing collision
geometry. The binary asset is display transport only; assembly solids, loft
recipes, mass, hashes, and simulation inputs remain authoritative.

Loft recipes additionally have a procedural viewport surface behind an opt-in
flag. This is the correct interpretation of "render with curves" for WebGL:
the source remains section curves, the vertex shader evaluates the surface, and
the rasterizer still consumes triangles. The default is cached high-fidelity
BREP so browser-specific shader differences cannot damage the engineering view.

## 2026-08-01: the live editable assembly is the simulator source of truth

The generic simulator director accepts `LiveAssemblySource` through
`mujoco_live_assembly_v1`. `DesignSession.compile_simulation_contract` projects
the current assembly, tree mates, movable joints, actuators, scene hash, and
design hash directly into that source. `run_design_simulation_episode` uses the
same path for typed actions and returns the contract and episode lineage.

Rejected: asking an agent to reconstruct a second simulator contract from a
saved description, using a stale copied assembly after a CAD edit, or reporting
a simulation result without the design digests that produced it.

## 2026-08-01: project records are local immutable lineage

The existing multi-document `Project` is extended with `ProjectRevision`,
`ProjectJob`, and `ProjectArtifact` records. A revision binds a document to
scene/design/contract hashes; a job binds an operation to a revision and input
digest; an artifact binds an output to its source job/revision and fidelity.
This is deliberately local JSON state. Franklin does not require GitHub or a
remote service to provide project lineage.

## 2026-08-01: morphology-neutral simulator orchestration above the runtime

The shared `MuJoCoRuntime` establishes plant lifecycle and lineage, but it is
not by itself an agent-facing physical-system contract. `sim/physical_ir.py`
adds typed IDs, entity kinds, SI poses/quantities, joints, actuators, sensors,
scenario seeds/configuration, typed actions, measured projections, objective
checks, and failure/recovery records. Pydantic `extra="forbid"`, finite-value
checks, reference validation, source-unit/provenance retention, and canonical
SHA-256 digests apply before an adapter is selected.

`SimulationDirector` is a deterministic state machine above that IR. The task
adapter uses the existing `MuJoCoEngine`/`TaskExecutor` and task objective; the
authored adapter uses `ArticulatedStructureSpec`, `compile_articulated`, and
`simulate_motion`. Native observations and judges stay in their domain payloads
while `SimulationEpisode` gains the common contract digest, measured
projection, objective checks, and typed failure. Replay rebuilds a fresh plant
from the serialized source and actions, with no LLM or hidden success branch.

Rejected: replacing domain observations with a universal flattened state,
routing authored designs through the block-move scene, adding a second MuJoCo
stepping implementation, or treating a simulator pass as physical validation.
The current adapters remain estimated/uncalibrated and hardware deployment is
still disconnected.

## 2026-08-01: shared plant lifecycle across physical domains

Franklin's LLM-CAD phase and its expanding simulator domains now share a
low-level MuJoCo lifecycle in `sim/runtime.py`. `MuJoCoRuntime` owns model
compilation, reset, forward evaluation, time advancement, raw-state hashing,
and `SimulationTrace` provenance. Task, authored-design, welded-assembly,
contact, balance, locomotion, HIL, drive-sizing, and legacy arm adapters keep
their own controls, observations, and judges while using that common plant
boundary.

This is deliberately a lifecycle contract, not a forced common observation
model. A block-move task and a balance controller do not share the same state
schema, but their compiled plants do share reproducible model/seed/time/state
lineage. `mj_step` is centralized in the runtime so a new domain cannot quietly
create a second stepping policy.

Rejected: routing authored designs through the block-move engine, merging all
domain observations into a false universal schema, or allowing each simulator
adapter to compile and advance MuJoCo independently.

## 2026-08-01: complete specifications are a general integration contract

The complete-system boundary is implemented as a morphology-neutral
`PhysicalSystemSpecification`, not as a humanoid template. It binds a compiled
co-design source to joint resources, catalogue provenance, power, controls,
manufacturing, and verification rows. Candidate campaigns select only among
agent-authored alternatives and preserve all unresolved evidence as blocking
findings. A model-backed SystemsArchitect may propose candidates, but release-
stage detailed-CAD checks, calibration, HIL, dynamic-contact evidence, and
physical validation cannot be inferred from an estimated simulation.

Rejected: treating a valid kinematic tree as a complete machine, accepting
unidentified real parts, silently mapping drive-module-generated joint IDs, or
calling a hashed package a fabrication release.

## 2026-08-01: creative providers are opt-in and provenance-bearing

The creative engine now has a 931-entry local corpus, graph-community and
embedding retrieval, structured role adapters, and baseline runners. The local
corpus is deliberately declared context: Franklin documentation, curated
mechanism rows, and grounded catalogue records are not silently upgraded to
literature evidence. Learned
embeddings, chat models, and external RAG use OpenAI-compatible endpoints only
when `FRANKLIN_EMBEDDING_URL`, `FRANKLIN_LLM_URL`, or `FRANKLIN_RAG_URL` is
configured; otherwise the deterministic fallback or internal-only comparison
is returned with an explicit status.

Rejected: pretending a hash vector is a learned embedding, reporting an
unconfigured external baseline as a score, or allowing a model role to mutate
graph edges. Provider requests and responses are hashed, while edge promotion
still requires deterministic validation and evidence.

## 2026-08-01: creative connections remain provisional until validation

The creative connection engine uses a typed local JSON graph first. This keeps
the MVP inspectable, deterministic, replayable, and usable in a clean checkout
without requiring Neo4j, PostgreSQL/AGE, an embedding service, or an LLM
runtime. Concepts from Franklin's catalogue and FEL can be ingested as declared
or grounded nodes; search edges are always `hypothesized`.

`promote_verified_graph_edge` is deliberately stricter than a score or model
opinion: it requires evidence identifiers, a passed deterministic validation,
and the hash of the resulting artifact. FEL formalization records assumptions
and unresolved assurance, while optional candidate execution reuses the general
engineering episode harness. The quality-diversity archive stores alternatives
across novelty, utility, manufacturability, cost, risk, energy, readiness, and
speculativeness rather than collapsing creativity to one scalar winner.

Rejected: letting an LLM write permanent graph edges, treating graph distance as
novelty proof, or marking a hypothesis validated because its simulation or FEL
elaboration succeeded. A later graph database/embedding adapter must preserve
the same typed schema and promotion gate.

## 2026-08-01: candidate-driven general engineering episodes

The general LLM workflow is implemented as a deterministic director over
validated `CoDesignSpec` candidates, not as a hidden humanoid planner. Each
candidate is compiled in isolation, checked through an explicit adapter
allowlist, scored by required/optional verifier results, and persisted with a
typed failure trace. `revision_of` makes the agent's proposed repair visible;
the harness never invents a part, weakens a requirement, or upgrades model or
simulation evidence to physical validation.

Rejected: arbitrary verifier names or executable callbacks supplied by the
agent. The MCP boundary must remain auditable, and new checks belong in a
deterministic Franklin adapter with a known failure fixture.

## 2026-07-25: implement the verifier loop before heavy solvers

The workspace was empty and CadQuery/MuJoCo were not installed. The first
vertical slice therefore uses the specified Pydantic world model plus a
deterministic analytic CAD/scene adapter. CadQuery is a lazy optional adapter
behind the same boundary. This keeps component grounding, failure detection,
repair, lineage, datasets, and tutorials executable without claiming
high-fidelity physics.

Rejected: installing a large solver stack before any typed representation or
known-failure test. That would weaken the specification's priority order and
make clean-checkout validation depend on external binaries.

## 2026-07-25: structured predicates, not expression evaluation

Operation conditions use field paths and enumerated comparison operators.
Arbitrary Python/YAML expressions are rejected. This makes agent tools bounded,
auditable, and deterministic.

## 2026-07-25: deterministic reorder is the first repair

The benchmark's first repair moves rail tightening before cable-cover
installation. Fixture/bracket generation remains available through the CAD
adapter, but the smallest passing change gives a clearer before/after proof.

## 2026-07-25: M1 grounded solid bench review

See root `DECISIONS.md`. The review surface is treated as part of the verifier
loop: solid analytic rendering plus deterministic support/drive-train checks,
without claiming CadQuery/MuJoCo fidelity.

## 2026-07-25: M2/M3 docs and acceptance promotion

Documented CLI paths must match the repository tree (JSON fixtures). Kinematics
checks belong in `acceptance_criteria.json` so benchmark acceptance fails on
support/drive-train regressions, not only adapter unit tests.

## 2026-07-25: M6 Franklin Review app

See root `DECISIONS.md`. The review surface becomes a local app shell with
scrollable panels and richer analytic solids, still offline and AABB-bounded.

## 2026-07-25: Studio becomes an engineering workbench, not an arm demo shell

The local Studio now presents the implemented design loop as one surface of a
larger engineering workbench: project objective, explicit requirements,
parametric inputs, 3D model, deterministic findings, evidence, operation trace,
provenance, adapter fidelity, and versioned run history. The interface reads
component, tool, and run counts from the workspace and shows the real proposal
seed and hash instead of using decorative dashboard metrics.

The broader navigation is intentionally honest about current scope. Implemented
surfaces open real data; future adapter surfaces identify themselves as planned,
and physical execution remains visibly disconnected with human review required.
This lets the product architecture grow without turning an interface concept
into a false fidelity claim.

## 2026-07-25: separate verified kinematics from estimated mechanical display detail

The Studio renderer now uses a `mechanical_concept_v2` display profile instead
of directly drawing each analytic AABB as a box or uncapped cylinder. Verified
link centerlines, lengths, joint locations, and target coordinates remain the
source of placement. Motor housing detail, bearing caps, fasteners, cable
routing, gripper geometry, workcell dressing, and contact shadows are estimated
display semantics and are serialized as such in the scene.

This keeps the review surface visually useful without promoting a concept mesh
to manufacturing evidence. Hashed analytic CAD artifacts remain authoritative;
the improved WebGL mesh is a human-review aid.

## 2026-07-25: exact CAD is a generated artifact, not buildability evidence

Accepted planar-arm revisions now produce 22 component-level CadQuery solids,
per-part and assembly STEP/STL files, conservative collision primitives, URDF,
MJCF, source-unit metadata, seeds, and artifact hashes. The Studio loads the
per-part generated meshes and falls back to analytic display geometry only when
the optional CAD kernel is unavailable.

The geometry boundary converts SI metres to the OpenCascade millimetre kernel
explicitly. Kinematics and package-contract checks are deterministic; STEP
serialization is recorded as kernel-version-dependent. Material, density, mass,
and collision envelopes remain `estimated`. Motor sizing, fasteners,
manufacturing tolerances, and physical validation remain `missing`. Successful
STEP export therefore means generated B-rep geometry, not a fabrication-ready
robot.

## 2026-07-25: Franklin is the PIDE; mechanisms are physical programs

Franklin's primary abstraction is a tested executable physical state
transformation. CAD, simulation, robot models, task plans, datasets, and
instructions are compiler artifacts inside that lifecycle. The planar arm and
printer axis remain vertical-slice programs rather than defining the product.

The product shell therefore follows specify, shared physical IR, compile, test,
debug, and eventually deploy. Capabilities are compiler inputs and may also be
developed as versioned outputs, enabling the recursive skill-development loop.

**Simulation execution is in scope** — that is what makes Franklin a PIDE rather
than CAD with a BOM. The block-move task loop (`execute` / observe / judge) and
design-session MJCF (`simulate_session`, drive sizing, motion checks) are the
current vertical slice. **Hardware robot deployment** remains disconnected until
an authorized adapter exists; that is not the same as leaving simulation out.

## 2026-07-26: M-PIDE-CAD STEP import and MuJoCo design collision

See root `DECISIONS.md`. Design Studio and MCP can load a real STEP file through
CadQuery, place it, persist the transform across restart, and ask MuJoCo for
contacts. Display uses OpenCascade tessellation; collision geoms remain
estimated AABB fits — not a B-rep editor.

## 2026-07-26: constrained sketcher (not JSON-only custom CAD)

See root `DECISIONS.md`. Custom parts keep the feature tree; sketches are now
authored as entities + constraints with a successive-projection solver
(fidelity `estimated`), then compiled to the existing closed-loop `Sketch`.
Studio pad-rectangle and 2D sketcher overlay; MCP accepts freehand or
`constrained_sketches`.

## 2026-07-26: closed linkages + nested modules (M-LOOP)

See root `DECISIONS.md`. Spanning-tree mates plus `role=closure` and estimated
loop closure; live nested subassemblies with flatten / enter-exit.

## 2026-07-26: inverse-dynamics drive sizing (M-SIZ)

See root `DECISIONS.md`. Friction/accel effort from `mj_inverse` curves;
torque-speed still declared.

## 2026-07-26: catalogue geometry fidelity (M-GEOM)

See root `DECISIONS.md`. Tubes keep an open bore in MuJoCo (annulus boxes) and
STEP (annular extrusion); DXF uses authored box/tube profiles.

## 2026-07-26: model-authored machine episode (M-DESIGN)

See root `DECISIONS.md`. Design-episode harness + committed
`linear-axis-model.json` (`recorded_by=model`). Not Q3 task recovery.

## 2026-07-26: model-authored serial arm

See root `DECISIONS.md`. `robot-arm-model.json` + `slide_m` on mate replay.

## 2026-07-26: Cursor MCP config path

See root `DECISIONS.md`. Franklin for Cursor lives in `.cursor/mcp.json`
(stdio + optional HTTP). Private-worker chats need Agents MCP enable / new turn.

## 2026-07-26: requirement fail → revise (M-REVISE)

See root `DECISIONS.md`. `stroke-revise-model.json` + `set_requirements` MCP.

## 2026-07-26: buyable catalogue designations (no commerce)

The placeable catalogue was specification-families only for most builders; only
the printer-axis bench inventory cited real manufacturer part numbers. That made
"design a buildable machine" dishonest — you could place a corner bracket, but
not know which SKU to order.

Added ``components/catalogue/`` with verified buyable designations (MISUMI
HBLFSN5 / HNTT5-5 / PSFJ8-300 / LMU8, McMaster 91828A241 / 90582A112 /
94459A140, SKF 625-2RS1, StepperOnline MH2025-5-8, BIGTREETECH TMC2209 V1.2,
MEAN WELL LRS-350-24, SK8 outline). ``grounded_catalogue`` loads both
``printer_axis`` and ``catalogue``. Assembly ``rollup`` / design ``inspect``
attach those designations as ``catalogue_examples``.

Still deliberately *not* a purchasing system: ``sourcing`` stays unsourced, no
prices/URLs in serialised catalogue or BOM, no cart. Designations are a shopping
specification to source against. Some masses remain estimated. T8 lead-screw
cut-length still has no single verified SKU recorded.

## 2026-07-26: STL is compile output; STEP/JSON stay source of truth

Added ``export_design_stl`` (MCP + ``DesignSession.export_stl``) on the same
CadQuery path as STEP export. Modes: ``assembly`` (one mesh) and ``parts``
(per-instance STL + ``manifest.json`` with materials/ids/hashes). Files are
written in millimetres. Validation runs before success: nonempty mesh, positive
volume, triangle bounds, welded-mesh watertight/winding, OCCT ``BRepCheck``
(authoritative for complex unions), AABB wall-thickness proxy, extent check vs
Franklin kernel, and binary STL round-trip. Tessellation topology of unioned
catalogue solids may be non-manifold even when the B-rep is valid — those mesh
topology failures downgrade to warnings when B-rep passes.

STL deliberately loses parameters, mates, and exact curves; the Franklin
document and STEP remain authoritative.

## 2026-07-26: Design Studio chrome pass

Refined the Design Studio (:8788) visual system without touching WebGL logic:
Syne + IBM Plex typography, teal/steel accent tokens, branded header mark,
grouped toolbar, atmospheric background, and matching secondary report pages.
Functional IDs and layout grid preserved.

## 2026-07-27: library compounds on MCP (joint + motor drive)

The placeable catalogue was not enough for agents: stacking a revolute by hand
failed for domain reasons (bore vs OD, axial offsets, hub-on-shaft interference).
``joints.add_revolute_joint`` already encoded that stack; ``drivetrain.add_motor_drive``
was incomplete (motor never coupled).

Finished direct-drive coupling with measured standoffs, fixed mating so a
**bore on a shaft** is not counted as interference against that shaft, exposed
``add_revolute_joint`` / ``attach_to_joint`` / ``add_motor_drive`` / ``size_drive``
over MCP + design-session replay, and recorded
``benchmarks/design_episodes/library-driven-pivot-model.json`` plus
``designs/library_driven_pivot.json``.

Direct drive omits structure ``mount_on`` (needs coaxial shafts); belt
reduction + mount plate remains the path for off-axis motors. Holding torque
stays derated / not thermal.

## 2026-07-27: PIDE depth — mount, belt, axis, arm episode, Q3 model

Library depth track:

* ``add_motor_mount`` — NEMA plate + stepper on structure (MCP + tests).
* Belt ``add_motor_drive`` finished: requires ``mount_on``, pulley standoffs,
  ``timing_belt`` length_m (not bogus ``teeth``).
* ``add_linear_axis`` — screw-driven axis compound; stamps SFU/MGN designations
  so BOM completeness passes (catalogue screws previously left holes).
* Episodes: ``library-arm-model.json`` (2-DOF + mount), ``library-linear-axis-model.json``.
* **M-A / Q3:** ``benchmarks/agent_episodes/blocked-grasp-model.json`` with
  ``recorded_by=model`` — fail ``grasp_blocked_by_collision``, narrow
  ``approach_opening_m``, succeed; replay identical.

## 2026-07-27: Design Studio as CAD-class public face

Before open-sourcing, the first impression is Design Studio (:8788), not the
task-loop or :8787 review shell.

* Bundled OFL Syne + IBM Plex (served from ``/static/fonts``, no CDN).
* Default-open ``designs/library_linear_axis.json`` when present; ``--empty`` /
  ``--document`` / ``--sample`` override.
* Scene API exposes ``display_fidelity`` / per-instance ``display_source`` so
  the viewport chip stays honest about display mesh vs collision proxy.
* Viewport tuned toward Fusion/Onshape-class shaded CAD (PBR, soft selection,
  camera settle) — not path-traced photoreal. Analytic chord tessellation left
  unchanged so verified episode scene hashes stay stable; display meshes carry
  the high-fidelity path.
* Secondary UIs (:8787 studio, :8766 review) stay available but are demoted in
  README framing.

## 2026-07-27: Display BREP vs collision digests

``scene_sha256`` now hashes solids-only collision proxies
(``Assembly.collision_mesh``), not ``display_mesh``. That lets catalogue
builders attach CadQuery display BREPs for the viewport without churning
verified design-episode digests.

Axis builders now call ``modelled()`` from published envelope numbers only:
``linear_rail``, ``linear_carriage``, ``ball_screw``, ``ball_screw_nut``,
``stepper_motor``, ``flexible_coupling``, plus motion accessories
``ball_bearing``, ``linear_shaft``, ``linear_bushing``, ``shaft_support``,
``idler_pulley``, and kit staples ``corner_bracket`` / ``socket_head_screw``.
Raceway sections and screw helices are still not invented.

Display tessellation uses crease-split normals (35° dihedral) so pad corners
stay hard in the shaded view. The Design Studio draws depth-tested feature
edges on ``display_mesh`` instances for CAD-class silhouette readability.
Scene painting partitions BREP triangles by catalogue solid AABB so
multi-material parts (NEMA caps vs stack) keep their colours. Rehydrate
rebuilds BREP for known builders even when older documents omit
``display_geometry``.

## 2026-07-27: Mechanism depth + fastener catalogue fidelity

``add_linear_axis`` now concentrically mates the flexible coupling to the
ball-screw shaft and the NEMA motor to the coupling (with end-of-shaft and
standoff offsets), then ``check_motion`` clears. The default Studio document
``designs/library_linear_axis.json`` was regenerated from that compound.

Fastener builders ``hex_nut``, ``tee_nut``, ``washer``, ``nyloc_nut``, and
``heat_set_insert`` attach CadQuery display BREPs from DIN / published
envelope numbers only (no thread or knurl helix). Buyable-kit reopen is all
display mesh.


Three FreeCAD-class UX gaps closed in Design Studio without inventing
engineering data:

1. **Click-to-mate connectors** — scene ports carry world ``origin_m`` /
   ``z_axis``; Mate mode (``C``) picks two connectors and calls existing
   ``/api/mate-intent``.
2. **Triangle hover-pick** — Möller–Trumbore over display meshes with hover
   rim; AABB remains only a reject / fallback.
3. **Isolate / Hide** — ``I`` / ``H`` / ``Alt+H`` filter ``buildBuffers`` and
   picking so dense assemblies can be read.

## 2026-07-27: every catalogue part must be obtainable

Placeable catalogue rule: each builder has at least one of (a) a grounded
manufacturer SKU, (b) a published standard designation you type into a
distributor search, or (c) fabricate — export STEP/STL for FFF or metal-print
upload.

Envelope-only COTS without SKUs (``caster``, ``levelling_foot``, ``clevis``,
``suction_cup``, ``wheel``) stay withdrawn until grounded. Restored with one
real SKU each: ``strain_wave_gearset`` (Harmonic Drive CSF-17-100-2A-R),
``planetary_gearhead`` (Neugart PLE040), ``hobby_servo`` (Hitec HS-645MG),
``gear_motor`` (Pololu 3207). Crossed-roller grounded via IKO CRB4010.

Custom plates stamp ``procurement=fabricate``. Everything else stamps
``procurement=standard`` with ``order_as``. Enforced by
``test_every_catalogue_builder_is_buyable_or_fabricable``.

## 2026-07-27: automate PartSpec grids (~1k designations)

``scripts/generate_partdata.py`` regenerates fastener / bearing / structure /
linear_motion / transmission tables from published ISO/DIN dimension grids
(not invented vendor SKUs). PartSpec pack is ≥1000 rows; manufacturer grounding
remains a separate ``components/catalogue`` layer.

## 2026-07-27: three layers — catalogue / buyable / build guide

Product framing for a while: catalogue = placeable geometry; buyable layer =
what to type into McMaster/MISUMI; build guide = how to put it together.
Commerce (prices, carts, checkout) stays out.

Wired the missing surfaces:

* ``resolve_order_text`` prefers stamped ``order_as``, then exact catalogue
  example SKUs, then standard/designation (profile matches keep length text).
* ``shopping_list`` exposes ``type_this`` / ``order_as_source``;
  ``shopping_list_markdown`` for copy-paste.
* Studio ``/shopping`` + Analyse → Shopping list; ``/api/sourcing`` embeds the
  list; inspector shows ``order_as``.
* Build guide parts table + shopping section use ``type_this``.
* MCP ``shopping_list`` / ``shopping_list_session``; CLI ``shopping-list``.

## 2026-07-28: RoM clearance is default verify (analysis lane)

Rest-pose interference alone is a known false-negative for mid-travel fouls
(carriage clear at the stop, collides at −90 mm / mid-travel). Analysis lane
owns the consumer side:

* ``check_motion_clearance`` now sweeps via ``assembly.solve(poses)`` +
  ``check_assembly_collisions(..., poses=)`` without mutating mates.
* ``verify`` / Studio Verify / MCP ``verify_design`` default ``include_motion=True``.
  Skipping is still allowed and recorded as incomplete.
* ``check_design_collisions`` documents rest-pose-only scope.
* Fixture:
  ``test_rest_pose_clearance_misses_a_mid_travel_collision_that_verify_motion_catches``.
* Crash-verifier: broken floating assemblies error ``analyse`` and ``motion``.
* Cleared two documented mission/reach pre-existing failures (analysis lane,
  not geometry/mating): fault-diff fixture lengthens forearm to 0.30 m so the
  waypoint actually closes; mission-search asserts score monotonicity per
  fixed forearm on the 2-D grid, not across the whole product trail.

## 2026-07-28: Euler buckling for vertical members (analysis lane)

Deflection already skipped verticals ("compression, not bending"). Added the
matching compression check:

* ``check_buckling`` — Euler ``P_cr = π² E I_min / (K L)²``, default K=1
  (pinned–pinned), capacity ``P_cr/3``. Load shared equally across upright
  structure/panel members whose longest AABB axis is Z.
* ``analyse`` / variant ``evaluate`` / ``buckling_risk`` fault code.
* Fixtures: stocky 0.3 m 2020 passes under 30 kg; slender 2.5 m fails;
  ``P_cr`` scales as ``1/L²``.

Same fidelity bar as deflection: estimated, assumptions in ``scope_note``, not
FEA / frame analysis / local plate buckling. Does not author geometry.

## 2026-07-28: estimated dynamics — contact known-failure + pose balance

Dynamics was the least-done of {dynamics, control, catalogue} toward
contact-rich / balance / compliance. Increment stays labeled estimated:

* ``MotionSimulation`` payloads declare ``fidelity=estimated`` and uncalibrated
  contact friction / actuator gains; never ``physical_validation``.
* Known-failure commanded-motion fixture: mid-path obstruction → observed
  ``self_collisions`` and failed tracking (clear twin still tracks).
* ``pose_balance(assembly, q)`` wraps pose-aware static CoM-over-support;
  upright vs pitched boom fixture; bolted designs ``applicable=False``.
  Reported from ``analyse`` for free-standing assemblies.

Out of scope still: walking, WBC/gait, soft tissue, validated contact. Does
not touch drivetrain / mating / partspec.

## 2026-07-28: in-scope Control + wrist library compound

**Control** (block-move + joint drive; WBC/gait/perception out of scope):

* ``DesignSession`` owns ``set_joint``, ``solve_inverse_kinematics``,
  ``check_motion_path``, ``place_part_at``, and ``simulate_motion(commit=)``.
* MCP tools call the session (transcript + replay), not ad-hoc library wrappers.
* ``commit=True`` writes measured joint values onto mates after a successful
  drive or placement.

**Catalogue / limbs** (composition, not PartSpec inflation):

* ``hardware/wrist.py`` ``add_wrist`` — 2-DOF pitch/yaw from existing builders
  and grounded bearings; ``library_wrist`` packaged for Studio Library.
* Pitch limits default ±0.5 rad so flange clears housing (known foul above).
* Honest “thousands of SKUs” path: nest wrist/gripper compounds × parameter
  grids × ``add_subassembly``, while PartSpec stays ~1k standards.

## 2026-07-28: SystemVerilog control verification tree

Control contracts (observe → validate → execute → judge, unreachable reject,
objective-from-state, sticky e-stop, unauthorized clear ignored, joint limit
clamp + commit) are now also expressed in SystemVerilog under
``hdl/franklin_ctrl/``:

* Port-based RTL (no interfaces on the elaboration path) + sequencer +
  scoreboard + SVA + directed TB.
* Python co-model matches registered FSM/sequencer timing for CI.
* CLI ``pa hdl-lint`` / ``pa hdl-vectors`` / ``pa hdl-sim``.
* Checked sim path: Verilator 5 ``--binary`` via ``make sim-docker``
  (``verilator/verilator`` image). Icarus is explicitly non-target.

Estimated fidelity only — not a claim of synthesizable plant dynamics or
validated silicon. Does not modify Python e-stop / torque-limit code paths;
it models the straps the agent layer must not clear.

Does not author parts; does not touch drivetrain / actuation_program seam.

Studio catalogue was text-only. Added offline isometric PNG previews:

* ``hardware/thumbnails.py`` rasterises analytic collision meshes (numpy
  z-buffer + PIL) for catalogue/printed builders and the three library
  compounds; every PNG is SHA-256'd into ``static/thumbs/manifest.json``.
* PartSpec rows (1000+) are not individually rendered — they share builder
  silhouettes; missing thumbs stay text-only.
* ``/static/thumbs/...`` and packaged ``static/library/*.json`` are served
  offline; ``/api/meta`` exposes ``thumb_url`` + ``library``; ``/api/open-library``
  loads a compound into the live session.
* Studio left rail: **Parts | Library** — palette shows 44px thumbs; Library
  is a card strip with Open, not a dashboard.
* CLI: ``pa generate-thumbs``. Studio also calls ``ensure_thumbs()`` on start
  and on ``/api/meta`` so missing PNGs are written automatically under
  ``hardware/static/thumbs/{builders,library}/*.png`` (hashed in the manifest).
  Format is PNG (offline raster); SVG is not used because the mesh pipeline is
  triangle-soup, not paths.

## 2026-07-28: commanded motion sim in the Studio viewport

Simulation execution stays in-scope as a PIDE differentiator. Design Studio
now plays MuJoCo commanded motion in the live viewport rather than only on the
welded ``/simulate`` report page:

* ``simulate_motion`` library default remains ``hold`` (settle / tracking).
  Studio / MCP playback request ``smooth`` (cosine ramp ~50% of duration,
  then hold).
* ``/api/simulate-motion`` returns sparse 12-float pose deltas for movers only
  (20 Hz frames). Static parts never leave the wire.
* Viewport playback restores/transforms only dirty instance ranges and uses
  ``bufferSubData`` when ≤8 movers — mesh buffers stay resident.
* Analyse → Physics test drives the in-viewport playbar when joints exist;
  welded free-fall stays available as a fallback tab.
* Studio sliders apply ``/pose`` before Simulate, so equal target/pose would
  be a no-op; ``auto_stroke`` commands the farther travel limit instead.
* ``DesignSession.simulate_motion`` + MCP ``simulate_design_motion`` expose the
  same sparse-frame contract (replay-safe).

## 2026-07-28: simulator playback depth

Three viewport upgrades on the commanded-motion path:

1. **Per-frame contacts** — MuJoCo contacts sampled into trajectory frames and
   drawn as world-space crosses while scrubbing/playing (floor/world omitted).
2. **Live joint feedback** — Motion-panel sliders/labels track ``frame.joints``;
   joint overlays show a moving pose tick (prismatic) or rotating arm (revolute).
3. **Smooth playbar** — client interpolates sparse pose deltas between samples;
   play stops at the end by default; step prev/next + loop toggle on the bar.

Fidelity remains estimated. Hardware deploy stays disconnected.

## 2026-07-28: aerial engineering is a qualified analytical vertical slice

Franklin now treats a multirotor as another physical program, not as a new
renderer preset. Grounded battery-pack, brushless-motor, ESC, and propeller
records instantiate placeable geometry with typed mechanical/electrical ports.
The generated frame is a fabricable parametric concept. Propellers render as
twisted blades while collision uses the complete rotating swept disc.

The verifier keeps three evidence levels separate:

1. Published record values: component envelope, mass, voltage/cell range,
   capacity/C-rate, power/current limits, propeller diameter/pitch/thrust.
2. Deterministic derivations: mass roll-up, voltage/current checks, rotor
   clearance, momentum-theory power, drag, thrust margin, and endurance.
3. Explicit estimates: frame mass, drag coefficient, propulsive efficiency,
   power-to-air efficiency, inertia, and a provisional motor/prop scale gate.

Automatic selection may pass numerical requirements but remains
``qualification=provisional`` while aerodynamic efficiency, frame mass, and
dyno continuous-current rows remain estimated. Shop-ready BOM coverage now
includes curated flight-controller / radio / GNSS / power-module records,
dyno pairing rows with explicit evidence labels, continuous-current gates,
and a hashed ``build/`` package (BOM + frame cut list + shopping list) from
``pa design-drone --output``. Missing evidence is not converted into an
airworthiness claim; ``airworthiness_status`` stays ``not_assessed``.

## 2026-07-28: quadcopter build package closes shop-readiness gaps

To make Franklin sufficient to *shop and fabricate* a benign civilian
quadcopter (not fly it as certified hardware):

* Curated avionics catalogue rows (Cube Orange+, SiK telemetry, Here4, PM02D)
  plus 6S/12S ESC coverage beyond the heavy 24S scrape set.
* ``components/catalogue/data/aerial_dyno_pairings.json`` with explicit
  ``evidence`` / ``basis`` — never a silent compatibility invent.
* Assembly places avionics on frame ports; mass roll-up uses selected masses
  plus a labeled wiring allowance.
* ``write_aerial_build_package`` emits BOM, cut list, shopping list, and
  hashes under the design-drone output tree.

Still out of scope: FEA, CFD/tunnel validation, firmware qualification, fault
tolerance, regulatory approval, and hardware deployment.

``analytic_wind_tunnel.v1`` is a uniform-flow bluff-body sweep, explicitly not
CFD. ``rigid_body_6dof.v1`` integrates translation and rotation, individual
rotor thrust states, an X mixer, motor lag, drag, PID reference control, and
seeded Ornstein-Uhlenbeck gusts. It is a deterministic regression simulator,
not flight-qualified firmware or an airworthiness result. The full loop is
available through ``pa design-drone`` and MCP ``design_aerial_vehicle``; both
retain seeds and hashes, and neither deploys hardware.

The aerial source generator also now parses KV only from explicit KV tokens.
T-MOTOR table rows that put ``KV580`` in a label and ``APC 13*8`` in its value
previously risked turning propeller diameter into motor KV. The committed local
snapshot and all 51 generator-owned records were canonicalized and rehashed.

Assembly collision is part of the aerial acceptance gate, not a later visual
check. ESCs use explicit arm-top face ports and fixed mates; an earlier free
placement penetrated all four frame arms and was rejected by the existing
interference analyzer. CLI and MCP results now block on that analyzer and the
workspace package retains its full interference report.

## 2026-07-28: the aerial Studio must render adapter evidence, not demo telemetry

The first aerial implementation was real behind CLI/MCP but invisible in the
running Design Studio. That is not an acceptable product surface: a backend
capability cannot be inferred from a stale renderer or a dead browser port.

The Studio therefore calls one ``/api/aerial-design`` vertical slice. The
server owns requirements validation and invokes the existing sizing, assembly,
interference, analytical-wind, and flight adapters directly. The browser only
renders their returned evidence; it does not generate flight paths, invent
telemetry, or substitute an animation for a verifier result. Failed numerical
gates remain inspectable, while malformed inputs are atomic and cannot replace
the live design.

The visible result retains the fidelity boundary: catalogue records are
grounded, derived quantities are deterministic, estimates remain estimated,
missing evidence remains missing, and neither an analytical tunnel pass nor a
seeded 6-DoF regression is an airworthiness claim.

## 2026-07-28: articulated robots are programs, not built-in samples

A pre-authored humanoid sample would only prove that Franklin can display one
chosen mesh and mate graph. It would not let an agent design a new robot. The
structure milestone therefore adds a morphology-neutral physical IR instead:

* A link is an agent-supplied set of SI parametric solids, explicit material,
  optional mass evidence, and named local frames.
* A frame is supplied as position, +X reference, and +Z mating/joint axis.
  Degenerate frames are rejected; axes are retained in topology evidence.
* A joint connects two frames and declares fixed/revolute/prismatic kind,
  range, current pose, and spanning-tree or closure role.
* The complete graph must have one root, exactly one tree parent per non-root
  link, no tree cycle, and no disconnected branch. Validation and assembly
  solving finish before the live design is replaced.

``compile_articulated_structure`` produces the ordinary Franklin ``Assembly``
rather than a parallel robot type. Existing scene, mass, collision, persistence,
articulated-MJCF, and later analysis adapters therefore operate on the same
compiled object. The specification and topology are SHA-256 hashed. Agent joint
IDs and source SI units survive compilation.

The interface is available as Python API, REST
``GET/POST /api/articulated-structure``, MCP schema/tool/resource, and a tracked
``DesignSession`` operation with undo and deterministic transcript replay. A
failed compile is recorded but leaves the previous scene unchanged.

No humanoid dimensions, link names, joint count, or topology live in production
code. The regression fixture generates a 46-link, 45-DoF bipedal manipulator
with two five-finger branching hands entirely from the public schema, then
loads the compiled articulated model in MuJoCo. This is capability evidence,
not a qualified humanoid design: actuator selection, joint stacks, cables,
load/tolerance evidence, closure solving, balance control, and validated
dynamics remain explicit missing work.

## 2026-07-28: actuation is a compiled physical program, not a servo preset

The next general capability is a morphology- and SKU-neutral actuation IR.
An actuator declares its evidence and rotary capability; an ordered path of
physics-typed stages transforms its coordinate and effort to an existing
joint. ``technology`` is a free evidence label. Calling a stage ``strain_wave``,
``planetary``, or ``cable_spool`` never selects hidden product behavior.

The compiler supports arbitrary rotary reductions, rotary-to-linear
conversion, coordinate-preserving coupling, series elastic elements, and
link-local cable-route polylines. It reduces each binding to the existing
``Drive`` adapter with efficiency, reflected inertia, joint effort limit,
friction, position gain, and equivalent series stiffness/damping. The
articulated MJCF adapter consumes those parameters per joint. Full-joint
coverage can be required and is validated before the live assembly changes.

Actuation-only changes previously escaped design transcript verification
because replay compared collision geometry alone. Each tool call and transcript
now also retains a SHA-256 of the complete serialized assembly, including
drives and parameter evidence. Older transcripts without the new optional hash
continue to replay under their original geometry contract.

This does not promote an equivalent-joint model to detailed transmission
dynamics. Cable paths are measured and hashed; when a shared actuator or
multi-joint cable route is compiled, ``compile_articulated`` may emit fixed
MuJoCo tendons (estimated). Wrap contacts, capstan friction, and differential
control remain missing. Backlash is retained as evidence but not simulated.
Nonlinear thermal I²t, bearing losses, packaging, and measured validation stay
explicitly missing unless continuous ratings are separately declared. Hardware
deployment and safety paths remain untouched.

## 2026-07-28: geometric mechanics behind adapters (estimated)

Agents asked for "real and efficient" physics. The honest increment is
structure-preserving geometric mechanics as labeled analytic adapters, not a
fidelity promotion:

* ``hardware/geometric_mechanics`` — SO(3)/SE(3) primitives, Lie–Euler free
  rigid body, Christoffel inverse dynamics on existing ``M(q)`` / gravity
  oracles.
* Aerial flight integrates attitude on SO(3) (adapter v2) so Euler-rate
  singularities are not the plant model; traces still export XYZ Euler for
  metrics only.
* Drive sizing keeps MuJoCo as the pass/fail oracle and attaches geometric ID
  at rest as a second, estimated cross-check.

Rejected: claiming all physics is validated, replacing MuJoCo contact, or
inventing silent defaults for missing aero/actuator data. Missing stays
missing; efficiency comes from closed-form Lie maps and sparse finite
differences on ``M(q)``, not from a larger black-box solver.

## 2026-07-28: standing foundation — float base + estimated ZMP, no walking

Freejoint and floor geoms already existed on the articulated compile path;
design-session motion never passed ``float_base``, and floor contacts were
stripped from trajectories. Standing judgment stayed static ``pose_balance``.

This slice wires the missing path without promoting a humanoid product:

* Agent ``MorphologyContract`` → ordinary requirements (envelope, mass, DoF,
  travel, floating-base hold, ZMP margin). No anthropometry table in
  production.
* ``simulate_motion(float_base=…)`` records ground contacts, CoM, root tilt;
  session defaults float for ``free_standing`` assemblies.
* ``judge_motion_balance`` estimates CoM/CoP vs foot–floor contact hull.
  New checks: ``floating_base_holds``, ``zmp_margin_min_m``, ``dof_count_min``.

Rejected: WBC/gait, capture-point control, built-in body-template sample, or
claiming validated push recovery. Capture / walking remain ``not_included``.

## 2026-07-28: general free-base unlock (no morphology specials)

Physics problems stay in the articulated / motion-balance adapters. Product
APIs stay morphology-neutral:

* ``simulate_free_base_hold`` and failure evidence codes are shared oracles.
* Session ops ``hold_configuration`` / ``step_joint`` / ``judge_free_base`` —
  judge never trusts agent assertion.
* ``add_rotary_drive_stack`` is technology-typed (servo + strain wave), not
  limb-typed; unmounted stacks refuse binding.
* ``write_assembly_build_package`` exports any assembly's shop kit.

Rejected: humanoid/biped/leg-named modules, anthropometry tables in
production, or promoting ``build_ready`` to validated locomotion.

## 2026-07-28: remaining free-base physics unlock (morphology-neutral)

Close plant, thermal, electrical, sensing, and schedule gaps without product-
named layers:

* Closures that solve kinematically become MuJoCo ``connect`` equalities;
  open residual refuses dynamics compile. Shared actuators / multi-joint cable
  routes become fixed tendons (estimated); wrap/capstan stay missing.
* Continuous torque is optional evidence on Drive/actuator. RMS demand vs
  continuous fails sizing when present; absent → ``missing`` /
  ``continuous_margin_min`` unevaluated. Hobby-servo stall peak is never
  treated as continuous.
* Power nets with declared AWG get resistive drop and branch ampacity checks
  (estimated chassis table). No AWG → unevaluated, not invented.
* Sensor catalogue envelopes + ``observe_sensors`` are geometry/ports/proxies
  with calibration ``missing``. Contact schedules are open-loop phase holds +
  support constraints — explicitly not WBC.

Rejected: humanoid/biped/gait-branded APIs, inventing continuous ratings or
sensor noise, QP whole-body control in this slice.

## 2026-07-28: fab-ready Part 0 — gates, not slogans

``build_ready`` answered "can I shop the kit?" That is necessary and not
sufficient for fabrication. Part 0 introduces ``fab_ready`` as a separate
hashed verdict over morphology-neutral gates (kit, interfaces, exports,
continuous evidence, fab process; later extended with packaging). Locomotion and physical validation are
explicitly out of scope for these gates.

Kit-only packages must not claim fab-ready. Missing continuous ratings,
unexported printed parts, open electrical roles, and unmated clearance holes
fail with structured causes and recovery options.

Rejected: promoting ``build_ready`` to fab-ready or walking; inventing export
hashes or process steps; humanoid-branded readiness APIs.

## 2026-07-28: fab-ready Part 1 — purchased evidence without commerce fiction

Shopping and BOM lines now carry alternates from grounded catalogue examples,
an explicit ``lead_time_status=missing`` (no invented days), and a compact
evidence bag (continuous torque status, shaft diameter, SKU match). Continuous
ratings propagate from catalogue parameters onto drives only when manufacturer
evidence exists; hobby-servo and stepper holding figures stay distinct from
continuous and remain ``missing`` for continuous duty.

Rejected: inventing lead times, prices, vendor URLs, or continuous tables for
parts whose datasheets only publish stall/holding.

## 2026-07-28: fab-ready Part 2 — export/process writers, not silent hashes

Part 0 gates already required export hashes and ``fab_process.steps``. Part 2
adds the writers: STL/STEP session export and ``write_fabrication_package``
populate ``parameter_records['exports']`` and seed cut/print/hole process steps
from the verified package. Display-only holes (``boolean_holes=False``) fail
``exports_present`` as ``geometry_process_gap``. Printability only fails when
wall/overhang/bridge are already declared — limits are never invented.

Rejected: inventing per-part hashes from compound meshes without noting
compound; treating display hole ports as machined cuts; silent printability
pass without declared geometry.

## 2026-07-28: fab-ready Part 3 — packaging in CAD, not IR-only

Drive stacks are assemble-able only when envelopes, cable exit, and fastener
access pass (or fail explicitly). Part 3 adds ``joint_packaging`` reports and a
``packaging_closed`` fab gate; nested ``joint_module`` packages reuse
enter/exit subassembly without morphology names.

Rejected: hip/knee/gait-branded packaging APIs; silent pass for unmounted
stacks; inventing cable-exit clearance when no lead port exists.

## 2026-07-28: fab-ready Part 4 — harness beyond AWG without EMC fiction

Wiring becomes a hashed cut-list package: connector gender/series envelopes,
optional pin maps, loom groups, and branch overload/drop from Part-1 electrical
physics. ``require_power_awg`` / ``require_pin_maps`` on the fab contract make
those gaps hard fails; otherwise they stay reported ``missing``.

Rejected: inventing mating-cycle counts; treating missing AWG as a voltage-drop
pass; EMC/SI certification claims; morphology-branded harness APIs.

## 2026-07-28: fab-ready Part 5 — structural honesty, not mate theater

A frame that mates is not a frame that holds load. Part 5 adds a hashed
structural honesty report (deflection, buckling, estimated fastener shear)
with capability status, declared/estimated payload provenance, optional
external FEA only when hashed, and explicit waivers. ``structural_closed``
gates fab_ready for load-bearing scope.

Rejected: silent pass when analytic checks fail; inventing FEA numbers;
airworthiness or certified structural approval claims; promoting geometry
resolve to person-holding evidence.

## 2026-07-28: fab-ready Part 6 — peak OK is not continuous OK

Machine power is a hashed rail/duty/PSU report, not a slogan that the BOM
includes a supply. Peak headroom can pass while continuous RMS from a declared
duty schedule overloads continuous capacity evidence. Mixed-voltage nets
without converters fail; missing duty/inrush stay reported unless the fab
contract requires them. ``power_closed`` blocks ``fab_ready`` on evidenced
overload.

Rejected: inventing continuous ratings or duty cycles; treating catalogue peak
amps as continuous; UL ampacity as a legal claim; morphology-branded power APIs.

## 2026-07-28: fab-ready Part 7 — traveler is process evidence, not a PDF slogan

Assembly time and deployment checks become hashed traveler + bring-up artifacts
from the verified mate/build sequence. Torque and adhesives stay ``missing``
unless declared. Limit-switch / sensor bring-up tests with missing calibration
are ``unevaluated`` (not pass). ``traveler_closed`` blocks on skipped mates or
unmated fasteners; requiring bring-up pass is opt-in on the fab contract.

Rejected: inventing torque tables or cure schedules; treating calibration-missing
sensor checks as pass; humanoid/Dextra-branded traveler APIs; silent skip of
mates in the sequence.

## 2026-07-28: fab-ready Part 8 — scale proof stays under tests/

Humanoid-scale fab stress is a **test fixture**, not a production morphology.
``tests/fixtures/fab_scale`` builds a free-standing multi-limb graph through the
public articulated IR, instruments electrical/drives for gate stress, and emits
hashed metrics (DoF, gates, harness, BOM, optional hold). ``src/`` gains no
anthropometry table and no walk claim.

Rejected: shipping a humanoid product template in production; treating stress
metrics as locomotion qualification; inventing continuous/export evidence so the
fixture looks fab_ready.

## 2026-07-28: fab-ready Part 9 — release is refuse-capable, not a slogan

A release bundle ties free-base / schedule / collision / electrical evidence to
fab gates with hashed provenance. ``physical_validation`` stays false. Shipping
while continuous or structural evidence is unevaluated is a hard refuse, even if
the fab contract only reported those gaps. One MCP tool
(``emit_release_bundle``) emits or refuses with causes.

Rejected: promoting estimated plant to validated; silent ship when continuous /
structural gates are unevaluated; walk or airworthiness claims on release.

## 2026-07-28: fab-ready Part 10 — locomotion research is opt-in risk

Walking research stays off the fab-ready critical path. Part 10 adds evidence
bags and adapter seams (friction/ID, strict open-loop step schedules, WBC/MPC
behind ``BalanceControllerAdapter``, HIL attach) without a fab gate and without
allowing adapters to claim ``locomotion_qualified`` or ``physical_validation``.

Rejected: inventing calibrated friction; silent null WBC that passes; promoting
research track results into fab_ready; humanoid product templates in ``src/``.

## 2026-07-28: fab-ready scale honesty — close vacuous gates

Humanoid-scale fab readiness failed honesty when zero stacks, missing continuous,
or missing harness/bring-up still passed. Scoped auto-hardening (morphology-
neutral):

* Movable joints ⇒ packaging coverage (explicit ``allowed_unpackaged_joints``
  waiver only).
* Free-standing + drives/stacks ⇒ ``power_closed`` continuous duty hard;
  ``evidence_status`` still respects ``require_continuous_evidence`` but scans
  drive stacks (no vacuous pass when stacks lack continuous / compiled drives);
  stall≠continuous.
* Electrical roles or drive stacks ⇒ AWG + connectors + pin maps required.
* Free-standing + machine scope (joints/drives) ⇒ traveler bring-up required;
  free-standing furniture without DoF stays soft.
* Plates reuse M-GEOM sketch boxes; multi-solid STEP gets per-solid AABBs.

Rejected: inventing continuous/AWG/pin maps; promoting holding to continuous;
treating furniture chairs as bring-up machines; walk/WBC claims; full nonconvex
mesh contact as validated.

## 2026-07-28: Design Studio cockpit 1A — shell first, transcripts read-only

Design Studio (:8788) becomes an engineering cockpit: Project | Viewport |
Inspector + bottom workbench, Design·Simulate·Build modes, validation bar, and
⌘K. AI activity reads MCP ``DesignTranscript`` JSON from allowlisted dirs; it
does not replay into the live EditSession and does not offer Apply/Reject yet.
Validation summary fans out existing report/requirements/electrical — missing
and unevaluated stay labeled. Full verify remains an explicit action so ordinary
edits stay responsive.

Rejected: chatbot-first shell; inventing engineering evidence in the UI;
silently merging MCP DesignSession with Studio EditSession; CDN assets.

## 2026-07-28: Design Studio post-1A — Apply is a digest-gated transaction

Studio wraps the live ``EditSession`` in a local ``DesignSession`` for digests.
Proposal preview dry-runs mutating MCP transcript calls on a scratch copy and
refuses when live digests do not match the transcript initial hashes (unless
``force``). Commit is one ``replace_assembly`` so Undo reverts the whole Apply;
Reject drops the pending proposal. Ghost meshes come from before/after
tessellation roles (removed / changed / added). System graph is a projection of
mates, drives, and nets — not a new solver.

Rejected: applying a foreign episode onto an unrelated open document without
digest checks; multi-step undo for a single Apply; claiming physical_validation
from a UI preview.

## 2026-07-28: Quiet modern CAD chrome, not industrial Win32

After stripping teal “AI dashboard” chrome, the first industrial pass read as
early Blender / flat gray Win32. Finish is cool slate neutrals, 4px radius,
modern selection blue (`#3b82f6`), and a stronger Syne Franklin wordmark.
Accent stays selection/state only — no glow, no pill clusters, no teal hover
on catalogue cards. Domain-nav / workbench / aside tabs use the same select
token so later CSS rules cannot reintroduce `#ddd` / `#303030` overrides.

Rejected: purple-on-dark AI themes; charcoal-only selection; inventing evidence
in the chrome.

## 2026-07-28: Appearance settings are local chrome only

Settings → Appearance changes text scale, UI font, theme neutrals, and selection
accent via CSS variables / ``data-*`` on ``documentElement``, persisted in
``localStorage``. It does not alter catalogue data, verifier thresholds, or
serialized evidence. Default base type size is 13.5px (was 12.5) so the cockpit
is readable before anyone opens the dialog.

Rejected: server-side theme profiles; tying accent color to pass/fail semantics.

## 2026-07-28: fit is decided on the geometry, not on the bounding box

The interference check sampled each part's primitive ``solids``. For a modelled
part those are a proxy envelope -- a motor mount plate is one solid box, pilot
bore and clearance holes included -- so no hole existed for the purpose of
deciding whether anything fitted. Every insertion therefore read as
interference, and the only way to get a mate past the check was to leave a gap.

That gap became the house style. A stepper was "flush" to its plate across
50 mm of air; a bearing housing stood 30 mm off the column it was bolted to;
the driving pulley sat 30 mm past the end of the shaft it was clamped to; and
the timing belt was added to the assembly as a straight bar of stock and never
mated to anything at all, so it stood at the world origin, through the machine.
All of it passed, because a part suspended in space interferes with nothing.

Two changes, and everything above follows from them:

* ``check_interference`` samples the modelled tessellation when a part has one
  and it is closed, falling back to the primitives otherwise. Holes exist.
  Parts joined through an insertion (shaft in bore, hub on shaft, screw in its
  tapped hole) share that volume on purpose and are no longer counted, since
  the size of the shared volume is set by the length of the shaft.
* ``check_mate`` measures the gap between the two envelopes and refuses a mate
  that leaves one. A mate is a joint between two parts; if the parts do not
  meet, nothing has been joined. ``interfaces_closed`` re-measures it on the
  whole assembly, along with instances that are in no mate at all.

Consequences, all of them things that were previously true and unreported: a
NEMA23 on a 2020 column has to hang off the side, because a shaft normal to a
face has nowhere else to go; a belt drive needs its motor on the same face as
its joint, because a belt runs in one plane; a joint shaft has to be seated
forward or it comes out the back of its housing into the structure; and a
direct-drive coupling needs more proud shaft than a link does.

The belt is now measured rather than estimated: centre distance from where the
structure actually put the two pulleys, cut length and tooth count from the
standard open-belt geometry on that distance, wrap angles reported. The old
length was ``0.002 * (small + large) * 2.5``.

Rejected: tolerating the gap with a larger allowance; keeping the proxy path
and special-casing the drivetrain; modelling the belt as a straight bar and
excluding it from checks.

Gates: ``tests/integration/test_belt_drive_geometry.py``,
``tests/unit/test_interfaces_closed_gate.py``.

## 2026-07-29: agent fab loop tools, not a morphology product

Expose batch packaging, harness scaffold, and connect_net on DesignSession/MCP
so an agent can drive multi-limb free-standing machines through fab gates without
a product template. Packaging clearance is a search over mount slide/offset
(evidence stays estimated). Harness scaffold declares pin signals and chassis
AWG from declared currents — never invents continuous, UL, or mating cycles.

Rejected: humanoid sample; silent packaging pass; inventing hobby continuous.

Gates: ``tests/unit/test_fab_agent_loop.py``,
``tests/integration/test_design_episodes.py``
(``multi-limb-fab-gates-model.json``).

## 2026-07-29: automate mechanism PartSpec + size tables

Grow the catalogue for machines via generators, not hand rows or invented
SKUs:

* ``scripts/generate_partdata.py`` now emits ``actuation.json``,
  ``connectors.json``, ``sensors.json``, denser spur-gear tooth counts, and
  frame-stock grids (T-slot including 2060/2080/4040, round/square tube, angle)
  from published size tables in ``catalogue.py``.
* Placeable builders expose the same tables: NEMA11/34, giant servo,
  ``GEAR_MOTOR_FRAMES``, ``CONNECTOR_SERIES``, encoder/IMU/F-T envelopes,
  ``PLANETARY_RATIOS``, wired into ``VARIANT_FAMILIES`` and the Studio palette.
* Manufacturer grounding remains ``components/catalogue/`` only when a real
  designation + envelope exists. Sensor capability and mating cycles stay
  ``missing`` until declared.

Rejected: McMaster-scale dump without ports/obtainability; synthesizing vendor
part numbers; claiming ``pack.covers`` for a machine not yet proven.

Gates: ``tests/unit/test_mechanism_catalogue_expansion.py``,
``python3 scripts/generate_partdata.py --check``.

## 2026-07-29: mesh-measured FFF bed orientation for custom parts

Agents can model custom / printed parts and export STL, but still needed an
honest answer to "which face on the bed?" without pretending to be a slicer.

* New ``hardware/print_orientation.py``: sweep six axis-aligned bed normals,
  measure overhang from triangle facets (bed-plane faces excluded), estimate
  support volume, recommend by fit → support → print height → overhang.
* ``DesignSession.analyse_printability`` / MCP ``analyse_printability`` stamp
  measured checks onto ``part.parameters["printability"]`` so
  ``fab_records.printability_failures`` consumes evidence instead of invented
  wall/overhang/bridge declarations.
* Bridge spans stay ``missing``. ``physical_validation`` stays false. Reports
  are content-hashed.

Rejected: continuous (non-axis) orientation search; slicer/deposition
simulation; inventing bridge/wall declarations from the mesh sweep.

Studio exposes the same call via ``POST /api/analyse-printability`` (Analyse
menu, Faults → Printability, Build rail, command palette).

Gates: ``tests/unit/test_print_orientation.py``,
``tests/integration/test_design_editor.py::test_analyse_printability_api_stamps_custom_parts``.

## 2026-07-29: mechanism duty envelope (morphology-neutral)

Close the remaining articulated-machine gaps without body-plan presets:

* ``hardware/mechanism_duty.py`` — duty load cases, joint service envelopes +
  cable exits, harness-through-ROM, support-cycle contracts, printed stack
  covers, structural waiver refusal, aggregate ``check_mechanism_duty``.
* Morphology contract extensions: link length, CoM height, footprint,
  ``require_support_cycle`` / ``require_harness_rom`` / ``require_joint_service``,
  ``disallow_structural_waiver``.
* New requirement kinds evaluated from stamped reports or geometry.
* MCP/session tools mirror the module; ``PortKind`` gains ``cable_exit``.

Rejected: humanoid/biped product templates; inventing continuous from
stall/holding; silent structural waiver when disallowed; claiming locomotion
qualification.

Gates: ``tests/unit/test_mechanism_duty.py``.

## 2026-07-29: evidence ledger + shop qualification profile

Unify ad-hoc evidence bags without inventing measured data:

* ``hardware/evidence.py`` — ``EvidenceRecord`` ledger, ``set_structural_fea``,
  Drive continuous projection, ``QualificationProfile``
  (``shop_articulated_v1``), ``evaluate_qualification``.
* Fab ``evidence_status`` and release consult the ledger when a profile is
  set; bag fallback preserved for one migration step.
* Stall/holding/peak rejected as ``continuous_torque``; measured/manufacturer/
  external_fea require ``content_sha256``.

Rejected: inventing dyno/FEA; promoting estimated→measured; locomotion
qualification profiles in this slice; humanoid branding.

Gates: ``tests/unit/test_evidence_qualification.py``.

## 2026-07-29: LLM-implementable system electronics

Verify-and-scaffold electrical already existed; agents could not *implement*
electronics end-to-end without mutating roles/addresses/I/O or exporting a
system package.

* ``hardware/electronics_authoring.py`` — ``set_electrical_role``,
  ``set_bus_address``, ``set_io_map`` / ``check_io_maps``,
  ``bind_control_hdl`` / ``check_control_hdl_binding``,
  ``evaluate_electronics``, ``write_electronics_package``.
* Session + MCP tools + ``design_electronics`` prompt.
* ``AUTHORED_RECORDS`` keeps ``pin_maps`` / ``io_maps`` /
  ``control_hdl_bindings`` across recompile.
* ``cell()`` stamps ``capacity_a``; electrical report adds ``plant_demand_a``.

Rejected: PCB schematic/Gerber product; inventing pinouts; claiming HDL binding
as silicon or e-stop certification; modifying safety code paths.

Gates: ``tests/unit/test_electronics_authoring.py``.

## 2026-07-29: physical-system graph + adapter registry + revise loop

Open source already has CAD/CFD/MBSE/MDO pieces; Franklin's gap is the
agent-operable integration layer. First slice:

* Typed ``PhysicalSystemGraph`` projection (shared identity across geometry,
  requirements, evidence, nets, adapters) — not a second mutable IR.
* Traceability + ``diagnose_design`` / ``plan_revise`` / ``record_revise_cycle``.
* ``adapters/registry.py`` capability map naming open foundations while they
  remain ``missing``; wired Franklin paths stay ``estimated``.
* MCP tools + ``design_revise`` prompt update.

Rejected: claiming OpenFOAM/KiCad/etc. are integrated; inventing ``satisfies``
edges; promoting estimated→validated; auto-weakening requirements.

Gates: ``tests/unit/test_system_graph_traceability.py``.

## 2026-07-29: paced balance + closed-loop CoM locomotion sim

Need: fail→revise qualification path for free-standing machines on a laptop
(1× / ½× / ¼× realtime), without inventing a Boston-Dynamics gait stack.

* ``wbc.run_balance_controller`` gains ``speed_factor`` wall pacing + RT
  metrics.
* ``locomotion_sim.run_locomotion_sim`` — continuous MuJoCo plant, scripted
  CoM schedule, measured hold/fall per phase; training-trace metadata.
* MCP ``run_locomotion_sim``; session wrappers; registry capability.

Rejected: gait/footstep planners as product; claiming locomotion_qualified;
promoting pace_met to physical_validation; humanoid templates in ``src/``.

Gates: ``tests/unit/test_locomotion_sim.py``.

## 2026-07-29: structural solver adapter + apply-capable revise

Gap: solid FEA returned JSON only (no gate stamp); revise was plan-only
(tests mutated ``mate.limits`` by hand).

* ``adapters/structural_fea.run_structural_fea`` — analytic / fea_solid /
  calculix. CalculiX skips when ``ccx`` missing or deck unbound — never
  invents stress fields.
* ``attach_structural_solver_report`` — estimated bag for Franklin FEA;
  ``external_fea`` only for real external hashes.
* Honesty accepts hashed ``status=estimated`` solver reports without
  promoting them to external/validated.
* ``revise_mutators`` + ``apply_revise`` — unambiguous ``joint_travel_min``
  widen; ``set_mate_limits`` tracked; cycle hashes recorded.

Rejected: labeling voxel FEA as ``external_fea``; inventing CalculiX; auto-
weakening requirements; auto-fixing mass/interference without unambiguous
mutators.

Gates: ``tests/unit/test_structural_solver_adapter.py``,
``tests/unit/test_revise_apply.py``.

## 2026-07-29: design campaign agent harness

Need: agents waste tens of minutes free-roaming Studio tabs. Franklin already
has tools + verifiers; missing was a director with goals, stages, budgets,
and checkpoints.

* ``hardware/design_campaign.py`` — ``GoalContract`` + predicates,
  ``stroke_revise_v1`` playbook with tool allowlists, ``run_design_campaign``
  / ``resume_design_campaign``, hashed checkpoints under
  ``runs/design_campaigns/``.
* MVP auto-executes only unambiguous steps (declare contract, diagnose,
  ``apply_revise`` for ``joint_travel_min``, verify, persist). Place/mate
  remain plan-only via ``next_actions``.
* MCP tools + ``design_campaign`` prompt; registry capability
  ``design_campaign_harness``.

Rejected: inventing geometry; auto-weakening requirements; claiming
physical_validation; turning Studio chrome into the agent API.

Gates: ``tests/unit/test_design_campaign.py``.

## 2026-07-29: documentation reoriented as product reference

Problem: status/changelog prose was hard to use as development context, and
read like stacked feature dumps.

* ``docs/franklin.md`` rewritten as the complete product reference (loops,
  Studio, catalogue, revise/campaign, evidence/FEA, electronics, sim,
  MCP/CLI, check tables with “does not know”).
* ``docs/development.md`` added for extenders; ``architecture.md`` brought to
  current layers; ``docs/README.md`` index; root README shortened.
* ``status.md`` kept as chronology with a pointer to the guides.

Rejected: deleting the chronological log; inventing validated fidelity in
docs.

Follow-up the same day: Studio ``/reference`` now renders ``docs/franklin.md``
via ``hardware/doc_render.py`` (the old hardcoded ``_DOC_SECTIONS`` /
``_REFERENCE`` copy is removed). A unit test fails if the in-app page drifts
from the markdown.

## 2026-07-29: aerial quadcopter campaign builder

Need: agents asked to design a full quadcopter through the campaign harness,
not only stroke-revise fixtures.

* ``GoalContract.builder=aerial_multirotor`` + ``aerial_multirotor_v1`` playbook.
* Builtin goal ``aerial_quadcopter_provisional`` sizes from the grounded aerial
  catalogue, builds the assembly (propulsion + avionics + nets), stamps
  mass/interference requirements, verifies electrical/interference/diagnose,
  saves ``designs/quadcopter_provisional.json``.
* ``build_aerial_assembly`` no longer writes ``AerialRequirement`` into
  ``requirement_records`` (invalid for Franklin ``Requirement``); avionics
  5 V and FC control nets are wired when selection is complete. GNSS CAN
  remains an explicit open terminal.

Rejected: claiming airworthiness or ``physical_validation``; inventing FC CAN
ports; purchasing/checkout.

Gates: ``tests/unit/test_design_campaign.py`` aerial case;
``tests/unit/test_aerial_engineering.py``.

## 2026-07-30: engineering-guidelines citation harness

Need: campaign harness must reject LLM-invented parts/sources. A general
director should require real published locators per procured instance.

* ``hardware/engineering_citations.py`` — ``EngineeringCitation``,
  ``seed_citations_from_catalogue``, ``attach_part_citation``,
  ``check_part_citations``, builtin guidelines.
* Policy: ``standard`` from PartSpec/CatalogPart; ``datasheet`` /
  ``manufacturer_page`` need http(s) URLs; ``journal_article`` needs DOI/URL
  **and** ``content_sha256`` of a retrieved snapshot. No invented DOIs.
* Playbook ``engineering_guidelines_v1`` + goal ``engineering_cited_design``.
* MCP: list/seed/attach/check citation tools; design_campaign prompt updated.

Rejected: auto-minting DOIs; passing on empty agent prose; claiming
physical_validation from a cite.

Gates: ``tests/unit/test_engineering_citations.py``.

## 2026-08-01: FEL owns contracts; Franklin owns physical compilation

Need: FEL and Franklin co-design were parallel surfaces. A requirement could be
formal without driving geometry, while a compiler result could be green without
appearing in FEL coverage.

* Store a typed ``CompilerProgram`` in the FEL Core IR. It carries the exact
  target compiler schema as JSON and explicit requirement bindings. FEL does
  not reimplement a second morphology grammar.
* Compile through ``fel/codesign.py``. Franklin produces geometry, catalogue
  selections and checks; FEL records the source/output hashes, requirements,
  assumptions and evidence graph. The MCP path may commit the identical source
  to a live ``DesignSession`` and compares output digests.
* Co-design is estimated. Import its verdicts as FEL ``assumed`` evidence, so a
  stronger authored demand stays unsupported. Add explicit compiler verdict
  requirements for convergence, packaging and structural evidence.

Rejected: treating a compiler pass as ``simulated`` or physical validation;
matching requirements by similar text; copying generated CAD topology into FEL
as a second serialisation that its source language cannot round-trip.

Gates: ``tests/unit/test_fel_codesign.py``;
Studio and MCP FEL co-design integration tests.

## 2026-08-01: architecture briefs compile into the existing physical IR

Need: `FunctionalMorphologySpec` was general but too low-level for a design
agent deciding a rooted topology. At the other extreme, a product-shaped body
generator would bake in the outcome rather than improve Franklin's abstraction.

* Add `ArchitectureIntentSpec`: root member plus ordered generic serial chains,
  explicit attachments/end offsets/joints, materials and section policy. It
  expands deterministically to the existing functional IR, then enters the
  ordinary module-selection/rebuild path.
* Permit an opt-in, declared-load cantilever section screen as a first geometry
  candidate. Record inputs and omissions; structural release still requires the
  normal evidence gate.
* Treat tendon capacity, capstan loss, bend radius, and required output torque
  as separate evidence inputs. A missing coefficient or bend radius is a gap,
  not an assumption. Dynamic balance is likewise an opt-in estimated MuJoCo
  experiment and becomes a FEL verdict only when requested.

Rejected: an implicit body template; silently running balance on every design;
turning polyline route turns into pulley-contact or grasp validation; using a
simulator pass as physical validation.

Gates: `tests/unit/test_architecture_synthesis.py` and
`tests/unit/test_codesign_pipeline.py`.

## 2026-08-01: release and grasp screens remain evidence gates, not release claims

Need: Franklin could export an envelope and display opposed tactile pads, but
neither result identified the release work left before a fabricated limb or the
force evidence needed to hold a stated payload.

* Add instance-level `ReleaseDetailRecord` and the opt-in
  `release_detail_closed` fabrication gate. A pass needs the current STEP hash,
  a manufacturing-detail drawing hash, every mated interface covered, a valid
  tolerance scheme, and structural evidence when the author marks the part
  load-bearing. General-arrangement SVGs and constructive-shell geometry are
  deliberately refused.
* Extend generic tactile patches with explicit normal-force evidence and add
  authored `GraspScreenSpec` cases. Reuse the existing friction-cone grasp
  matrix plus a conservative weakest-pad pinch calculation; make the screen
  optional unless the source asks `require_grasp_screen_pass`.
* Make DesignSession/MCP tools replay these release records and report final
  design-digest drift explicitly, rather than returning `ok=false` with an
  empty mismatch list.

Rejected: converting a generic SVG or STEP export into a manufacturing-release
claim; assuming tendon tension reaches a pad; treating static force closure as
a successful grasp; promoting any result to `physical_validation`.

Gates: `tests/unit/test_release_detail.py`,
`tests/unit/test_codesign_pipeline.py`, and committed design-episode replay.
## 2026-08-01: validation adapters are executable but evidence-gated

Contact dynamics, centroidal MPC, detailed manufacturing CAD, and HIL now
share one morphology-neutral adapter boundary. Each emits a typed, hashed
artifact and a deterministic status. MuJoCo solver output is not calibrated
contact evidence; a preview MPC is not a whole-body gait policy; generated
drawings are not inspected parts; and software HIL is not hardware validation.
The complete-system compiler grades these artifacts independently so an agent
can close one uncertainty without silently upgrading another.

The built-in HIL path is a software plant adapter. External command/telemetry
adapters must be authorised by the caller, obey command limits and timeouts,
and receive an emergency-stop call on a fault. No MCP or Studio route writes
emergency-stop or deployment code.

## 2026-08-11: Design Studio AI mode is opt-in, digest-gated

Phase 2 of the morphology / AI / Bio roadmap adds an **AI** cockpit mode
(chat left, WebGL viewer + validation right) without replacing Design /
Simulate / Build as the default landing. Chat authors MorphologyBrief +
CapabilityBrief proposals and stages the same digest-gated Apply transaction
as AI activity transcripts (`proposal_apply`); Undo reverts the whole Apply.
`FRANKLIN_LLM_URL` is optional — when unset the UI reports unavailable and
does not fake completions; offline `morphology_brief` still stages proposals.

Rejected: chatbot-first default shell; silent chat mutations; inventing
evidence or `physical_validation` from commentary; CDN chat widgets.

## 2026-08-11: Bio ScaleLayer declared before implemented

Phase 3 of the morphology / AI / Bio roadmap adds an explicit `ScaleLayer`
registry in optional `franklin_bio` (v1.1): subcellular → cell → tissue →
organ → organism. Cell remains the wired v1.0 surface; expression is recorded
as the only real subcellular→cell bridge (ATP demand into metabolism). Tissue,
organ, and organism are `DeclaredScale` entries that list what they would
provide (perfusion, multicell coupling, organ mechanics, …) and why they are
unavailable. `multi_scale_validation` and `physical_validation` stay false —
a cell-only pack must not read as an organ twin. The Bio viewer greys out
unimplemented scales rather than hiding them. Core still never imports Bio.

Rejected: inventing organ physiology; claiming multi-scale validation from
cell FBA/expression alone; promoting simulation to `physical_validation`.

## 2026-08-11: Hosted Studio is the web product

Locked product constraint: Franklin’s core experience is **completely
web-based** (hosted Design Studio). Users must not need to install Franklin,
MuJoCo, Python, or MCP for edit / verify / sim-preview / AI. User-friendliness
wins; cache/CDN/service-worker/WASM only when they improve snappy UX without
hurting first paint.

Chosen split: browser owns WebGL viewer + progressive mesh/thumb/font cache;
server owns `EditSession`, verifiers, MuJoCo (`/api/simulate-motion` default),
FEA, save/load, and LLM keys. Official MuJoCo WASM (~20 MB) is **not** the
default — evaluate only as lazy post-Simulate if it beats stream latency; never
verifier authority. MCP/CLI become power-user optional.

Honesty: web sim/FEA stay `estimated` / `physical_validation=false`. Session
isolation + auth are prerequisites for multi-user. Plan:
`docs/plans/hosted-studio-webapp.md`.

Rejected: requiring local installs for core UX; WASM on critical path; keys in
the browser; claiming physical validation from hosted preview.

## 2026-08-11: Hosted prompt→fab_ready is in scope for the web product

The hosted Design Studio product path includes **prompt → morphology →
requirements → kit/package → Part-0 `fab_ready` judge** in the browser
(AI mode or a dedicated “Build from goal” action). Server runs
`run_prompt_to_fab_ready` / `run_fab_ready_loop` against a session-scoped
workspace; the UI shows typed pass/blocked causes and capability
unmet/missing rows, then digest-gated Apply into the live `EditSession`.

`fab_ready` means software fabrication gates only — not
`physical_validation`, not a claim that a robot was built, and never
invented evidence. Plan: `docs/plans/hosted-prompt-to-fab-ready.md`.

Rejected: a parallel fab stack beside the existing loop; greenwashing
missing capability rows; asserting physical validation from Studio.

## 2026-08-11: PhysIDE public host is physide.org apex

PhysIDE (Physical IDE) public host is the **apex** `physide.org`, not
`studio.physide.org`. Optional later: `www.physide.org` → apex redirect.
Shorter name; product face is the apex.

**Domain strategy lock:** `physide.org` stays **canonical**. Optional later,
when convenient: `physide.dmsinstitute.org` → **301 redirect only** to
`physide.org`. Do **not** switch the primary public host to the institute
subdomain — the product is not institute-branded as the main face yet
(unlike `planner.dmsinstitute.org`). Deploy / Tunnel / Access target
`physide.org`.

## 2026-08-12: Shared beta invite after Google

Hosted PhysIDE keeps Google for identity and adds a shared invite gate:

- Environment setting: `FRANKLIN_INVITE_CODE`
- After Google OAuth, `/auth/invite` once per browser; cookie `franklin_invite`
- Empty invite = no gate (local/dev)
- Empty `FRANKLIN_AUTH_ALLOWLIST` = any Google user **who also has the invite**
- Invite filters casual drive-by spam; it is **not** a security boundary.
  Email OTP skipped for MVP (more infra). Abuse risk remains on one small VM.

## 2026-08-11: Hosted free LLM default is gemini-3.1-flash-lite

PhysIDE MVP commentary stays on **Google AI Studio free tier** (no billing
required). Prefer Flash / Flash-Lite over Pro: Pro free RPM/RPD is tighter.

Chosen model id: **`gemini-3.1-flash-lite`**

- Live-checked against the MVP key on the OpenAI-compatible base
  `https://generativelanguage.googleapis.com/v1beta/openai/`
  (`GET …/models/…` + `POST …/chat/completions`).
- Flash-Lite class for request volume; alias `gemini-flash-lite-latest` also
  works. `gemini-2.5-flash` works but is the higher-capability / lower-RPD lane.
- Rejected for this key: `gemini-2.5-flash-lite` (“no longer available to new
  users”), `gemini-2.0-flash` / `gemini-2.0-flash-lite` (retired),
  `gemini-1.5-flash` (not found).
- Free RPM/RPD are project-specific — confirm in AI Studio; published snapshots
  are not a contract. Host still enforces `FRANKLIN_LLM_MAX_PER_HOUR/DAY`
  (~20/h, ~100/d) under Google’s limits.

Local unset `FRANKLIN_LLM_*` stays offline for commentary; morphology /
fab_ready do not require Gemini. Do not set `physical_validation` from chat.

## 2026-08-11: DXF is a first-class export format

DXF already existed inside fabrication packages (`profiles.dxf`) and shopfloor
flat patterns, but Design Studio / MCP only exposed STEP and STL. Agents and
operators had no direct `export_design_dxf` surface.

Added a shared CAD format map (`cad_formats.py`) with `.dxf` → `image/vnd.dxf`
(`application/dxf` accepted as alias), wired `DesignSession.export_dxf`, MCP
`export_design_dxf`, and Studio File → Export DXF / `/api/export-dxf` onto the
existing pure-Python R12 writer. No `ezdxf` dependency.

Import stays STEP/STL only: a DXF profile has no thickness, ports, or mates, and
inventing those on import would inflate fidelity. Export returns
`fidelity=estimated` and `physical_validation=false` — XY footprints from
authored solids and hole ports, not kerf-compensated toolpaths or measured
shop evidence.

## 2026-08-12: biologysimulator.org is the Franklin Bio public host

`https://biologysimulator.org` is the public face of Franklin Bio. It is the
same hosted Studio as `physide.org` (same tunnel, same process). `/` on that
host serves Bio. `physide.org` stays canonical for PhysIDE.

Rejected: a second VM, a Worker that only 301s, or treating Bio as a separate
product with its own origin. Google OAuth callbacks are allowlisted
(`physide.org`, `biologysimulator.org`); unknown Host headers keep the default
callback. The Google Cloud client still has to list the Bio redirect URI —
Franklin cannot invent that consent.

`physical_validation` stays false.

