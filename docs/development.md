# Developing Franklin

This is the map for continuing work on the repo — humans and agents. Product
behaviour and honesty rules live in `docs/franklin.md`. Do not invent evidence
or promote estimated results to measured.

Operating invariants are in `AGENTS.md`. Read that before changing safety,
e-stop, torque-limit, collision-stop, or authorization paths (you may not).

---

## Before you edit

1. Skim `docs/franklin.md` for the feature you think you are touching.
2. Find the module in the table below; read neighbouring tests.
3. Prefer a small batch that includes a known-failure fixture when you add a
   verifier or adapter.
4. Run:

```bash
pytest
python3 -m physical_agent --help
```

5. Record real decisions in `docs/decisions.md`. Update `docs/status.md` with
   what landed and what is still missing — without overstating fidelity.

---

## Package layout

```text
src/physical_agent/
  mcp_server.py          MCP transport (thin)
  cli.py                 CLI
  hardware/              Design IDE: assembly, studio, fab, electronics, …
    system_specification.py General complete-system contract/campaign/package
    contact_dynamics.py   solver-configured contact rollouts/calibration
    gait_mpc.py           general centroidal preview MPC + rollout
    manufacturing_cad.py  per-part STEP/drawing/process/inspection package
    hil.py                bounded command/telemetry HIL adapters
  creative_connections.py Typed cross-domain hypothesis graph/search/FEL bridge
  task/                  Block-move agent session + planner + judge
  sim/                   Physical IR/director, shared MuJoCo runtime, engine, planning, aerial dynamics
  adapters/              CAD, physics, motion, structural FEA, registry
  agent/                 Older planar-arm propose/repair policies
  core/                  Shared hashing, artifacts, models (benchmark slice)
  hdl/                   (repo root) franklin_ctrl SystemVerilog
benchmarks/
  design_episodes/       Replayable design transcripts
  agent_episodes/        Replayable task transcripts
docs/                    Product + development docs (you are here)
configs/default.yaml     Allowlists, seeds, adapter policy
```

Studio static UI is mostly `hardware/ui.py` (large) plus `hardware/static/`.
Do not “fix” viewport tests by relaxing material table checks — add the
material entry instead.

---

## Where to put new work

| If you are adding… | Prefer |
| --- | --- |
| A catalogue part | `catalogue.py` + `partdata/` + unit test; materials for viewport |
| A requirement kind | `requirements.py` checker + morphology/contract if needed + test |
| Prose → branched morphology / capability | `morphology_brief.py` + wire `autonomous_designer._mechanism_codesign_source`; stamp after `_project_codesign` |
| A fab / release gate | `fabrication_readiness.py` / `release_detail.py` / `evidence.py` + known failure |
| Structural evidence | `structural.py` + solver adapter; never label voxel FEA as `external_fea` |
| Electronics authoring | `electronics_authoring.py`; keep PCB/Gerber out of scope |
| An open-source backend | `adapters/registry.py` as `missing` until callable; then wire behind an adapter module |
| Agent automation | Extend `design_campaign.py` / `engineering_harness.py`; do not auto-weaken requirements |
| Creative search | `creative_connections.py`, `creative_corpus.py`, `creative_retrieval.py`, `creative_roles.py`, `creative_baselines.py` + tests; keep graph edges hypothesized until evidence and validation |
| Physical language (FEEL IR) | `hardware/physical_language.py` + `physical_language_runtime.py` — v1.0 stable vocabulary/IR, transitions, encode/decode, plants, inverse/optimize/causal, closed loop, curriculum pipeline; measured seal only |
| Complete system specification | `hardware/system_specification.py` + unit/MCP/Studio tests; bind every domain and preserve missing evidence |
| Contact dynamics | `hardware/contact_dynamics.py`; configure solver/contact traces and calibration references; never infer calibrated friction |
| Gait / MPC | `hardware/gait_mpc.py`; keep support polygons and CoM targets generic; distinguish preview planning from plant rollout |
| Detailed manufacturing CAD | `hardware/manufacturing_cad.py` + `cad_export.py`; per-part B-rep/drawing/process/inspection artifacts; release remains reviewed |
| HIL | `hardware/hil.py`; use bounded adapters, hashed traces, limits/timeouts, and stop-on-fault; external hardware is opt-in |
| Task-loop recovery | `task/planner.py` + fixture episode; keep `judge` pure |
| Studio chrome | `ui.py` / `app.py`; keep mutations on `EditSession` |
| Design Studio AI mode | `studio_ai_mode.py` + `ui.py` / `app.py`; digest-gated Apply via `proposal_apply.py`; LLM optional via `FRANKLIN_LLM_URL` |
| Hosted Studio sessions | `studio_sessions.py` — cookie `franklin_sid` → EditSession; prerequisite for multi-user |
| Prompt → fab_ready (Studio) | `studio_prompt_fab.py` + `/api/prompt-to-fab-ready`; wraps `run_prompt_to_fab_ready`; honest status panel |
| Bio multi-scale layers | `modules/bio/franklin_bio/core/scale.py` (`ScaleLayer`, `DeclaredScale`, `ScaleRegistry`); extend declared layers before inventing tissue/organ twins; Core must not import Bio |
| Whole-brain neural field | `modules/neuro/franklin_neuro/ladder/` (predictive rungs 1–8 + world-model 9–16; M1 identifiability / M2 timescales insert in scientific order; complete brain refused; stage 13 is compositional relations; stage 14 requires ΔW to explain new behavior; stage 16 is a desired-ΔW trajectory, not encoding) + `foundation_model/` (MBFM: scale hierarchy, \(G\), experiments 0–6) + `models/whole_brain.py` + `observe/` + `benchmark/episode.py`; Core must not import Neuro |
| Transducer search | `modules/interface/franklin_interface/` — catalogue of couplings, EEG + ultrasound + acousto-electric + optoelectronic (OPM / Pockels / Faraday) models, grid search with keep/refine/discard; Core must not import Interface |
| Model discovery | `src/physical_agent/model_discovery/` (v0.2 ODE/PDE structure search, Weak-SINDy IBP, failure ladder; BFM is a domain; PhysIDE consumes discovered models); Core must not import Neuro |
| Relational motifs | `src/physical_agent/relational_motifs/` (v0.1 RCD motif learner: lattice encode, rewrite-trace license, greedy ΔRCD on the observation graph, recursive coarse-grain). Synthetic suite `latent` / `hierarchy` / `transfer`. `physical_validation` false. Φ is provisional. |

Keep CAD, physics, motion, and datasets behind adapters. Core and hardware
verifiers should not import a vendor SDK directly.

The intelligence layer (`world_model`, `physical_language`, `franklin_solver`, `neural_field`,
`communication`) and the liquid control stack (`control_interface`,
`control_policies`, `control_env`, `control_trainer`, `control_system`) are
verifier-protected: they propose candidates or actions and the deterministic
checks decide. New controller/solver work must include a known-failure fixture
and an honest fidelity/`physical_validation` label. Do not mark a learned
controller as validated from a simulator rollout.

Every MCP tool that can mutate, verify, simulate, or produce evidence runs
behind the harness gate: it refuses until the client fetches and acknowledges
the versioned harness instructions. New tools stay gated automatically at the
transport boundary; only schema and orientation discovery remain open.

MuJoCo-backed adapters must use `sim.runtime.MuJoCoRuntime` for model
construction, reset, forward evaluation, and stepping. The runtime is the only
source of `mj_step`; domain modules own controls, observations, and judges. Add
the resulting `SimulationTrace` to any persisted simulation result so a run can
be compared across domains without pretending their observations are identical.
For agent-facing runs, add the `SimulationEpisode` envelope from
`sim/episode.py`; it carries typed actions and measured observations without
flattening domain-specific payloads.

The morphology-neutral simulator orchestration surface is `sim/physical_ir.py`
and `sim/director.py`. Use `PhysicalSystemContract` for adapter-neutral IDs,
SI poses/quantities, joints, actuators, sensors, scenario seeds, and objective
configuration. Use `TaskPlanAction` or `AssemblyMotionAction` rather than
untyped command dictionaries. `SimulationDirector.validate_contract` is the
non-throwing schema/adapter preflight; `run` raises `SimulationDirectorError`
with a `FailureRecord` when a contract or action cannot be executed; `replay`
rebuilds the plant from the serialized contract and action list. Add a new
adapter only when it has a real compiler/runtime path, a native observation and
judge, a known failure fixture, and a replay test. Preserve the native payload
in `SimulationEpisode.domain_payload` and `SimulationObservation.payload`.
Do not turn an estimated simulator result into `physical_validation`.

For the live CAD-to-plant path, use `physical_agent.sim.live_assembly_contract`
rather than serialising a separate hand-authored source. The
`DesignSession.compile_simulation_contract` and
`DesignSession.run_simulation_episode` methods preserve the live scene/design
digests; MCP exposes them as `compile_simulation_contract` and
`run_design_simulation_episode`.

Project lifecycle records belong in `hardware/project.py`: revisions identify
the design and optional system-contract digests, jobs identify deterministic
compile/verify/simulate/export operations, and artifacts identify their source
revision/job and evidence fidelity. Do not store a result without its source
revision.

Episode inspection belongs in `sim/debugger.py`. Keep debugger operations pure
over recorded `SimulationEpisode` data: timeline navigation, breakpoint
matching, comparison, and divergence reporting must not mutate a live plant or
upgrade evidence.

---

## Design session and MCP conventions

- Mutations go through `DesignSession._tracked` so transcripts replay.
- Return structured `ok` / causes / recovery; never let the agent assert pass.
- SI at boundaries; keep source units on evidence records.
- Writes only under allowlisted roots (`resolve_output_path` / config).
- New MCP tools: thin wrappers in `mcp_server.py`, logic in `hardware/` or
  `task/`, dispatch arm in `_dispatch_design_call` if the tool must replay.
- New prompts: state the contract and the verifier that decides — not the fix.

Campaign harness: freeze absolute requirements into checkpoints (already done
for stroke goals). Resume must not re-apply `stroke_delta` on widened travel.

The general engineering episode (`hardware/engineering_harness.py`) is the
preferred extension point for new morphology-neutral agent workflows. Keep the
candidate source as a validated `CoDesignSpec`, add a deterministic adapter to
the explicit check allowlist, and preserve its failure causes/recovery options
in the episode artifact. Candidate revisions are inputs, not hidden mutators.

The autonomous designer (`hardware/autonomous_designer.py`) is FEL-first:
seed Core IR from a goal, elaborate/assess, optionally project into aerial or
codesign backends, revise FEL without weakening demands. Free-standing
multi-limb language stays in the **mechanism** domain and seeds via
`body_plan.propose` → `functional_morphology` (not a humanoid product domain).
Mechanism kits use `write_assembly_build_package`; aerial kits use
`write_aerial_build_package`. Extend by improving FEL seeding and projection
hooks — do not grow a closed template list as the architecture, and do not
promote path-inference hypotheses or gait sims to assemblies or
`physical_validation`.

Stress topology thinning (`hardware/topology_thin.py`) must write constructive
cuts (or an equally digest-visible geometry change), re-solve, and keep
`physical_validation=False`. Do not silently edit meshes outside the solid IR.

The complete system specification (`hardware/system_specification.py`) is the
integration boundary when a candidate must carry its parts, joint resources,
power, controls, manufacturing evidence, and verification matrix together.
Keep it morphology-neutral. It may aggregate domain reports, but it must not
upgrade estimated dynamics, envelope geometry, or model output into release or
physical evidence.

The creative connection engine (`creative_connections.py`) is the extension
point for cross-domain hypothesis generation. Corpus, retrieval, role, and
baseline adapters live in the adjacent `creative_*` modules and preserve the
same typed schemas. Provider endpoints are opt-in and their configured/fallback
status is recorded. Do not let a model write a permanent edge, infer evidence
from a score, or turn FEL formalization into a release. Add a falsification test
and a deterministic validation artifact before calling
`promote_verified_graph_edge`.

---

## Testing expectations

- Unit tests next to the behaviour (`tests/unit/…`).
- Integration for end-to-end design/task paths (`tests/integration/…`).
- Known failures are first-class: a gate that can fail needs a fixture that
  fails for the right reason.
- Episode replay tests are sacred. If you change digests, use the rerecord
  scripts with an honest reason — see `docs/franklin.md` § Episodes.
- The simulator director tests must cover invalid IR/reference rejection,
  deterministic replay, typed failure/recovery evidence, one task adapter, one
  authored-assembly motion, and a cross-adapter envelope/hash comparison.

Some older suite failures (viewport CSS expectations, battery Wh constants,
episode schema extras) may pre-exist; do not “fix” them by inventing physics.
Prefer updating the golden or the constant with a decision note.

---

## Fidelity vocabulary (use these words)

| Word | Meaning |
| --- | --- |
| `missing` | Not provided; do not invent |
| `estimated` | Model/assumption; useful, not earned |
| `declared` | Author stated; not measured |
| `computed` | Closed-form or deterministic from geometry/standards |
| `measured` | From geometry sampling or simulator observation |
| `external_fea` | Hashed report from outside Franklin’s estimated solvers |
| `physical_validation` | Only when hardware/HIL evidence exists — almost never here |

Promoting estimated → measured without new evidence is a bug.

---

## Documentation maintenance

| File | Role |
| --- | --- |
| `docs/franklin.md` | Product reference — features, honesty, maps |
| `docs/continuing.md` | Resume / handoff for new sessions (setup, surfaces, hosted) |
| `docs/development.md` | This file — how to extend |
| `docs/architecture.md` | Layer diagram and verification order (current) |
| `docs/decisions.md` | Why we chose X; rejected Y |
| `docs/status.md` | Chronological what landed |
| `docs/safety.md` | Capability tier and write policy |
| `README.md` | Front door and quick start |
| `AGENTS.md` | Hard invariants for any agent in the repo |
| `STATUS.md` / `NEXT_TASKS.md` | Milestone board (acceptance questions) |

When you ship a feature: update `franklin.md` if users need to know it exists;
append `decisions.md` if the trade-off matters; append `status.md` with an
honest “still missing” line. Avoid stacking synonym bullet lists that read like
a changelog of adjectives.

**Studio Documentation (`/reference`) renders `docs/franklin.md`.** Editing
only `app.py` hardcoded strings used to leave the help page stale — that path
is gone. If the in-app Docs button does not show your change, you edited the
wrong file or the Studio process was not restarted.
