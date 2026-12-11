# Repository operating rules

Rules for contributors and coding agents working on Franklin, the open-source
engineering agent and verification platform behind PhysIDE
(https://physide.org), part of the Dynamical Motif Systems Institute
(https://dmsinstitute.org). Human setup is in `README.md`.

## What Franklin is for

Engineering is general problem solving applied to the physical world:

```
engineering = search through constructible designs
            + reasoning under constraints
            + empirical correction
```

You begin with a desired state, a current state, constraints, the available
actions and components, and an imperfect model of reality. Then you decompose
the goal, generate candidates, predict their consequences, reject the ones that
violate constraints, combine the compatible partial solutions, build or
simulate the best, and use the failures to correct the model — repeating until
the real system reaches the target reliably.

This repository is that loop, made mechanical: design-generation tools,
constraint checkers, a simulator that is allowed to disagree, hashed memory of
previous attempts, and typed faults connecting a prediction to what actually
happened. Every invariant below exists to keep one of those honest.

Two consequences worth stating outright, because they are what the codebase is
organised around:

- **The physical world is the final evaluator.** A mathematically coherent
  design still fails on friction, tolerances, heat, fatigue, wiring, assembly
  access, or human misuse. This is why `missing` is a first-class result and
  why `physical_validation` stays false until something physical closes it.
- **Partial solutions are the unit of progress.** A verified torque bound, a
  mount that clears packaging, a harness that fits — each one shrinks the
  remaining problem space. Preserve solved constraints while modifying the
  unresolved parts. Anything that silently invalidates a solved sub-problem
  (a digest that moves for no stated reason, an evidence class that quietly
  upgrades itself) destroys work that was already paid for, which is why those
  are treated as defects rather than noise.

## Where knowledge comes from

There is no single engineering handbook, because a robot is mechanical design,
electronics, controls, software, manufacturing, safety and systems engineering
at once. Knowledge enters Franklin in layers, and the layers are ordered by how
much they can actually settle:

```
handbooks → design methods → component datasheets → calculation and simulation → physical testing
```

A handbook tells you *how to size a bearing*. A manufacturer's catalogue tells
you *which bearing exists*. A physical test tells you *whether the assembly
works*. Each layer constrains the next and none of them substitutes for the one
after it.

The general layer is a small, deliberately chosen shelf:

| Reference | Covers |
| --- | --- |
| NASA Systems Engineering Handbook | requirements, decomposition, trade studies, verification and validation, lifecycle — **public domain, can be used directly** |
| Machinery's Handbook | threads, fits, tolerances, fasteners, gears, bearings, materials, machining |
| Marks' Standard Handbook for Mechanical Engineers | broad mechanical calculations and engineering data |
| Shigley's Mechanical Engineering Design | shafts, bearings, gears, springs, bolts, fatigue and failure |
| Roark's Formulas for Stress and Strain | closed-form beams, plates, columns, torsion |
| The Art of Electronics | practical circuit design, power conversion, interfaces, real component behaviour |
| Springer Handbook of Robotics | kinematics, dynamics, control, sensing, manipulation, locomotion, planning |

Everything specific comes from elsewhere: current motor, battery, sensor and
controller datasheets; manufacturer application notes; STEP models and exact
dimensions; material and printer-specific test data; the applicable safety and
electrical standards; and the growing record of previous failures and physical
test results — which is the only layer Franklin generates itself, and the
reason episodes and evidence ledgers are worth keeping.

**Retrieve; do not memorise.** For a given design decision, pull the relevant
section, extract the equation *and its stated assumptions*, run the
calculation, cite the source, and attach the result to the part or requirement
it justifies. An equation applied without its assumptions is how a coherent
design fails in the shop.

**Licensing is a hard constraint.** Everything on that shelf except the NASA
handbook is copyrighted. Use licensed copies or licensed database access. Store
the *derived value* with a citation — designation, table or clause, edition,
page — never bulk-copied handbook text or reproduced tables. A citation that
lets a licensed reader check the number is worth more than a copy of it, and it
is the only form that stays lawful.

Franklin does not yet have a retrieval layer or a citation field on computed
results. Until it does, a value taken from a reference is `declared` evidence
with the source recorded in its provenance string — not `measured`, and not
`computed` unless Franklin ran the calculation itself.

## Invariants

1. An agent may propose a design or repair; deterministic verifiers decide
   whether it passes.
2. Missing engineering data remains `missing` or `estimated`. Never invent a
   silent default or turn language-model confidence into evidence.
3. Normalize physical quantities to SI at system boundaries and retain the
   source unit in serialized evidence.
4. Store every random seed and hash every generated artifact.
5. Keep CAD, physics, motion, tutorial, and dataset details behind adapters.
6. Every operation has explicit preconditions, effects, checks, failure modes,
   and recovery options.
7. Generated instructions and datasets must come from the verified operation
   trace.
8. Do not add purchasing, unrestricted fabrication, weapon design, targeting,
   autonomous engagement, or hazardous biological/chemical workflows.
9. Do not allow the agent layer to modify emergency-stop, torque-limit,
   collision-stop, or authorization code paths.
10. Keep output writes within configured local allowlists.

## Resuming work

For a practical handoff checklist (setup, surfaces, hosted PhysIDE pointers,
what not to do), read `docs/continuing.md`. This file remains the invariants
source of truth.

## Development loop

Before editing, read `docs/franklin.md` (product) and `docs/development.md`
(code map). Inspect the current tree and tests. Work in small coherent
batches. Add or update a known failure fixture with each verifier/adapter. Run:

```bash
pytest
python3 -m physical_agent --help
```

Record meaningful decisions in `docs/decisions.md` and update
`docs/status.md` rather than overstating adapter fidelity. Keep
`docs/franklin.md` accurate when user-visible behaviour changes.

