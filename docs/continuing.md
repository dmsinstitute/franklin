# Continuing work on Franklin

Practical resume / handoff guide for humans and Cursor agents picking up this
repo. Operating invariants live in `AGENTS.md` — this file does not replace
them. Product behaviour: `docs/franklin.md`. Code map: `docs/development.md`.

---

## What this is

Franklin is a **Physical IDE**: editable assemblies (parts, mates, joints,
drives, nets) plus deterministic verifiers. Agents propose; checkers decide.
Missing data stays `missing`. `physical_validation` stays false until something
physical earns it — sim, LLM output, and Part-0 `fab_ready` never promote it.

Franklin runs locally as Design Studio, CLI, and MCP tools. [PhysIDE](https://physide.org) also serves a hosted demo and the [Drones configurator](https://physide.org/drones).

---

## Mandatory first reads

1. **`AGENTS.md`** — invariants (no silent defaults, no weapon/purchase flows,
   no agent edits to e-stop / torque-limit / collision-stop / auth paths).
2. **`docs/franklin.md`** — what the product does and honesty rules.
3. **`docs/development.md`** — where code lives and how to extend it.
4. Skim recent tops of **`docs/status.md`** and **`docs/decisions.md`** so you
   do not rediscover what already shipped or was rejected.

Then inspect the tree and neighbouring tests for the feature you will touch.

---

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
# agents / MCP:  pip install -e '.[agent]'
# CAD / sim extras as needed — see docs/library/install.md

pytest
python3 -m physical_agent --help
```

Design Studio: `make design-studio` → `http://127.0.0.1:8788/`.

**Harness ack:** claim-producing library / MCP entry points refuse until the
versioned harness is acknowledged. Prefer MCP
`get_harness_instructions` → `acknowledge_harness_instructions`, or:

```bash
FRANKLIN_HARNESS_ACK=$(.venv/bin/python -c \
  "from physical_agent.harness_gate import harness_instructions_payload as p; print(p()['content_sha256'])")
```

`FRANKLIN_HARNESS_ACK=1` is refused — the value must be the contract content
hash. Details: `docs/USING_FRANKLIN.md`.

---

## Key surfaces

| Surface | Role |
| --- | --- |
| **Design Studio** | Human UI on the same `EditSession` stack as MCP (`make design-studio`) |
| **MCP** (`user-franklin-stdio` / `python -m physical_agent.mcp_server`) | Agent tool surface; harness-gated mutators and verifiers |
| **Studio AI mode** | Opt-in Propose / Build-from-goal; Apply is digest-gated |
| **`batch_design_tools`** | AI Propose mini-harness: ≤12 allowlisted mutators dry-run as one proposal — **not** a live MCP agent loop (`hardware/studio_ai_harness.py`). Each LLM turn gets an inventory-first **context pack** (tools + catalogue + session). |
| **`fab_ready`** | Part-0 fabrication gates only. Pass ≠ locomotion ≠ `physical_validation` |
| **Task loop** | MuJoCo block-move: observe → execute → judge from measured state |

---

## Where truth lives

| Doc | Trust it for |
| --- | --- |
| `docs/status.md` | What landed recently and what is still missing |
| `docs/decisions.md` | Why X; what was rejected |
| `docs/franklin.md` | User-visible behaviour and honesty |
| `docs/development.md` | Module map and extension rules |
| `docs/plans/` | Hosted / multi-step design (e.g. PhysIDE MVP) |
| `docs/library/` | In-app `/reference` product docs |

When you ship: update `franklin.md` if behaviour changed; append
`decisions.md` / `status.md` without overstating fidelity.

---

## Development loop

- Small coherent batches; add or update a **known-failure fixture** with each
  verifier / adapter.
- Run `pytest` and `python3 -m physical_agent --help` before calling done.
- Do not invent `missing` evidence or silent defaults; do not turn LLM
  confidence into measured / `physical_validation`.
- Mutations through tracked design sessions so transcripts replay.
- Details and package layout: `docs/development.md`.

---

## Hosted PhysIDE

The public site offers a limited Studio demo. The workbench supports local
operation. Google OAuth and invite checks are optional deployment features.
Design proposals work offline, and optional model commentary requires a
configured server-side provider.

---

## Recent capabilities worth knowing

- **Model Discovery** — `physical_agent.model_discovery` v0.2.
  `pa discover --benchmark all` (v0.1 gate),
  `--benchmark failure-ladder`, `--benchmark latent-gap`.
  Studio `/discover`. Spec: `src/physical_agent/model_discovery/SPEC.md`.
- **MBFM** — `franklin_neuro` 1.9.0. Experiments 0–6 implemented
  (`pa neuro-fbfm --experiment all`). Spec:
  `modules/neuro/franklin_neuro/foundation_model/SPEC.md`.
- **Studio AI Propose mini-harness** — `batch_design_tools` with inventory-first
  `build_ai_context_pack` (catalogue + tools + session + **mate `ports`** per
  builder); tool schema uses per-tool `anyOf` + nested `arguments`
  properties/`required` so Gemini Flash-Lite fills keys (open `{type:object}`
  hollows to `{}`; legacy `arguments_json` still parses); evidence / HIL /
  waiver tools stay off the allowlist; hollow/empty args → one retry then
  `morphology_brief` fallback (never `llm_tool_batch` for empty args);
  non-hollow dry-run fault (e.g. invented `joint_base`) → one fault-aware
  revise, then morphology / Part-0. Build from goal tries the same harness
  first, then Part-0. Still one-shot batch, not a live MCP agent.
- **Studio AI progress panel** — Propose / Build / Apply show real stages +
  elapsed via `progress` trail / `GET /api/ai-mode/progress` (not SSE yet).
- **DXF export** — MCP `export_design_dxf` / Studio File → Export DXF;
  export-only (`fidelity=estimated`, `physical_validation=false`). No DXF
  import.
- **Gemini via `FRANKLIN_LLM_*`** — optional OpenAI-compatible URL + key +
  model; unset stays honest offline for commentary.

---

## What not to do

From `AGENTS.md` (read the full list there):

- Invent silent defaults or promote estimated / LLM output to measured /
  `physical_validation`.
- Add purchasing, unrestricted fabrication, weapon / targeting / autonomous
  engagement, or hazardous bio/chem workflows.
- Let the agent layer modify emergency-stop, torque-limit, collision-stop, or
  authorization code paths.
- Claim `fab_ready` or a sim pass as physical validation.
- Overstate adapter fidelity in docs or chat.

---

## Start-of-session checklist (agents)

1. Read `AGENTS.md` (invariants).
2. Skim recent `docs/status.md` + `docs/decisions.md`.
3. Open `docs/franklin.md` / `docs/development.md` for the area you will touch.
4. Activate `.venv`; confirm `pytest` / `python3 -m physical_agent --help` (or
   a focused subset once you know the suite is green).
5. If using MCP: acknowledge harness instructions before gated tools.
6. Prefer small batches + failure fixtures; write honest status/decision notes
   when behaviour or trade-offs change.
7. Do not commit or deploy unless the user asks.
