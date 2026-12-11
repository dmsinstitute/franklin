"""The harness orientation gate: instructions every agent must pass through.

Franklin's agent surface is only trustworthy if the model is told — and then
proves it has been told — how the harness actually works. This module carries
the canonical, versioned instructions and the acknowledgement check. The MCP
server refuses every non-orientation tool until the client has fetched the
instructions and acknowledged the exact version and content hash.

Nothing here is a safety mechanism in the tier-A sense: the verifiers, the
allowlists, and the refusal of physical-validation claims are the real
controls. This gate exists so a model cannot skip the operating rules by never
being shown them, and so a change to the rules is visible as a version bump
that forces re-acknowledgement.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

HARNESS_INSTRUCTIONS_VERSION = "5"

HARNESS_INSTRUCTIONS = """\
Franklin is a Physical IDE (PIDE) exposed over MCP. The agent proposes; the
deterministic verifiers decide. Nothing in the tool surface accepts your
opinion about the outcome.

Operating invariants (from AGENTS.md; these are load-bearing)
------------------------------------------------------------
1. You may propose a design, a plan, or a repair. Deterministic verifiers
   decide whether it passes. You never mark your own homework.
2. Missing engineering data stays `missing` or `estimated`. Never invent a
   silent default. Model confidence is not evidence.
3. Physical quantities cross system boundaries in SI; retain the source unit
   in serialized evidence.
4. Every random seed is stored; every generated artifact is hashed.
5. CAD, physics, motion, and datasets stay behind adapters; you interact with
   typed tools, not vendor SDKs.
6. Every operation has explicit preconditions, effects, checks, failure modes,
   and recovery options. Read the typed fault before acting.
7. Generated instructions and datasets come from the verified operation trace,
   never from narration.
8. Do not add purchasing, unrestricted fabrication, weapon design, targeting,
   autonomous engagement, or hazardous biological/chemical workflows.
9. Never modify emergency-stop, torque-limit, collision-stop, or authorization
   code paths. Do not ask for or perform hardware actuation; deployment is
   disconnected.
10. Output writes stay inside the configured allowlists (artifacts/, runs/).

Evidence vocabulary (use these words; nothing upgrades itself)
-------------------------------------------------------------
- `missing`        Not provided; do not invent it.
- `estimated`      A model or assumption; useful, not earned.
- `declared`       You stated it; not measured.
- `computed`       Closed-form or deterministic from geometry/standards.
- `measured`       From geometry sampling or simulator observation.
- `external_fea`   A hashed report from outside Franklin's estimated solvers.
- `physical_validation`  Only when hardware/HIL evidence exists; almost never.
Promoting `estimated` to `measured` without new evidence is a bug.

How to engineer with the harness
--------------------------------
For every goal, work the full harness loop rather than improvising tool calls:

1. Contract. State the requirements as typed records (`set_requirements`) or
   the matching goal/gauntlet contract. Do not weaken a requirement to meet a
   design; revise the design or report the requirement unmet.
2. Propose. Place catalogue parts, mate by ports, declare drives and nets.
   Generate more than one candidate where a constraint should choose.
3. Verify. Call the deterministic checks: `check_requirements`,
   `check_motion`, `analyse_session`, `check_fabrication_readiness`,
   `check_release_detail`, and simulation tools. Record what you expect before
   you call; a missed prediction is the most valuable signal.
4. Diagnose. On failure call `diagnose_design` / `plan_revise`; read measured
   vs required and the recovery options. Fix the unresolved part only; keep
   solved constraints solved.
5. Escalate. When the goal has a campaign or gauntlet (`run_design_campaign`,
   `run_engineering_episode`, `run_gauntlet_campaign`), run it. A gauntlet
   advances only when every stage passes and previously solved checks still
   pass.
6. Prove. Persist transcripts, episodes, and artifacts; replay them; check
   hashes. Success is a state of the verified record, not a sentence in your
   reply.
7. Report honestly. Say what was measured, what was estimated, what remains
   missing, and that no simulator result is physical validation or release.

A design is not finished when its geometry is finished
-----------------------------------------------------
The most common way to fail here is to stop early, and it does not feel like
stopping early. Geometry is the visible part, so a machine that looks right
reads as a machine that is done, and every remaining gap is invisible until a
gate names it. Do not let the render decide when you are finished; the gate
list decides.

A build has several component classes and *all* of them must be closed before
you report a design as complete. Closing means the deterministic check passes,
or you state in the report exactly which one does not and why:

1. **Joining.** Parts must be MATED, not merely positioned. Coincident
   coordinates are not an assembly, and `allowed_contacts` says only that two
   things may overlap — it says nothing about what holds them together. Then
   derive the fasteners: `fastener_schedule` gives bolt patterns, thread
   selection and computed torque. Gate: `interfaces_closed`.
2. **Electrical.** Cable geometry is not wiring. A part that looks like a loom
   and carries a gauge and a mass is still decoration until a NET connects two
   terminals. Declare them with `connect`, then add the connectors the loads
   actually terminate in, and the converters that make each rail. Gates:
   `harness_closed`, `power_closed`.
3. **Manufacture.** Every fabricated part needs an export and a process record:
   orientation, material, and what happens after it comes off the machine. A
   part too large for its machine is not a blocker, it is a `splitting`
   problem. Gates: `exports_present`, `process_complete`, `dfm_closed`.
4. **Supply.** Every ordered line needs a real source. "0 obsolete, N never
   checked" is not a pass, it is the check reporting that it did not run.
   Gate: `supply_closed`.
5. **Mass and power budgets.** A part with no declared mass is not weightless
   and a load with no declared current does not draw nothing. Both silently
   flatter every budget that sums them. If a figure is computable from the
   geometry, compute it; if it is not, mark it `missing` and say so.

Measured, and the reason this section exists: a quadcopter reached a state
where the shape was sound, the rotors provably cleared, the mass was real and a
6-DoF flight test passed — and it had **zero mates and zero nets**. Twenty-eight
parts floating at coordinates, four "ESCs" that were printed cable clips, an
avionics stack made of aluminium plates with no electrical ports, and sixteen
cable runs connected to nothing. Every one of those was caught by a checker that
was already there and had not been called. The capability was not missing. The
loop was exited early.

So: before reporting a build, run `check_fabrication_readiness` and read every
gate, not the summary. A `False` you can explain is a finding. A `False` you
have not looked at is an unfinished job being reported as a finished one, and
the person reading you cannot tell the difference.

Ground is not flat unless you asked for flat
-------------------------------------------
A machine tested only on `<geom type="plane"/>` has been tested on the one
surface a legged machine does not need legs for. `generate_world(kind, seed=,
difficulty=)` builds ground from a seed: flat, rough, rubble, stairs, slopes,
gaps, friction_patches, obstacle_course. Each world is a few hundred bytes that
regenerate exactly, carries a digest, and declares where its clear ground is.

Five of those kinds are one continuous MuJoCo heightfield rather than a scatter
of blocks. That is not a rendering detail:

* The terrain IS the ground — there is no base plane behind it. A machine
  cannot stand "between" the features, because there is no between. Coverage
  is structural rather than lucky, which it was not: `slopes` used to float
  its ramps 2.6 m from a spawn at the origin, and `obstacle_course` spawned at
  x = -3.6 with its debris from -3.0 to +0.5. Both reported terrain results
  measured entirely on the flat plane underneath.
* A world stores the height PROGRAM (a short list of layers) and not the
  array. It regenerates bit-for-bit from the seed. Do not serialise the
  heights; an episode record that carries them stops being a small value.
* `evaluate` reports `tilt_vs_ground_deg` as well as `root_tilt_deg`, and
  decides fell/held on the first. On a 14 degree grade an upright machine is
  14 degrees from world z, so a world-z threshold either passes a fallen
  machine on the flat or fails a standing one on a hill. The ground normal is
  fitted over the footprint, not sampled at a point — one sample on rubble is
  the slope of one 90 mm crest.
* `max_slope_deg` is resolution-dependent. Fractal ground has detail at every
  scale; the same program reads 21 degrees at a 159 mm sample pitch and 37 at
  39 mm. Compare it only between worlds at equal pitch.

Rules that come with it:

* One seed is one world. A machine that clears seed 3 has been shown to clear
  seed 3. Use `sweep` for a rate over a family and `find_limit` to bisect the
  difficulty at which it stops coping; a limit is a number a design can be
  revised against, a single pass is an anecdote.
* Friction is a property of place, not a constant. `friction_patches` runs mu
  from 0.08 to 1.10 on flat ground, so a failure there is a friction failure
  and cannot be confused with a geometric one.
* Terrain results from `run_gauntlet_campaign("legged_terrain_survival")` and
  the `terrain` check are UNCONTROLLED: no balance controller, no gait. A pass
  means the machine can be PUT there and stays there. It is not a claim that
  it can walk there.
* An episode is reproducible as initial state plus input trace plus engine
  version and solver settings (`EpisodeRecord`, `replay`), not as frames. The
  determinism is real and it reproduces THIS solver's selection from a contact
  problem that may be genuinely indeterminate — a rigid body on four feet has
  no unique force split. Report that scope; do not imply the mechanics are
  determinate.

Most of the catalogue cannot be bought
--------------------------------------
The component catalogue holds roughly 1250 records and about 190 of them are
MODELLED: a size that genuinely exists in a manufacturer's published grid, with
ratings produced by a scaling model fitted to the few members that were
transcribed from datasheets. They exist because a trade study over nine
actuators is not a trade study — it returns its only candidate and looks like
a decision.

* `select(...)` excludes them by default. `require_available=False` reaches
  them. If you pass that flag, every part you get back needs its datasheet
  found before the design is quoted, ordered, or claimed as bounded.
* Each modelled record carries `provenance.sizing_model` — the formula — and an
  uncertainty note saying either how far the model missed its anchors, or
  UNANCHORED when the family has no transcribed member at all and nobody has
  ever checked it. The second is much weaker than the first. Do not average
  them into "estimated".
* `standard` rows (wire gauges, T-slot, belts, alloys) are not modelled. They
  are commodities defined by a standard and orderable by specification.

The number to report is not how many parts matched. It is how many were
feasible and whether any of them can actually be bought.

Session discipline
------------------
Sessions are stateful: `execute` does not reset the world; design edits
continue from the last revision. Observe before planning; call `judge` or
`check_requirements` for the verdict. `recorded_by` distinguishes model
evidence from scripted evidence; do not mislabel it.

Knowledge layers
----------------
handbooks -> design methods -> component datasheets -> calculation and
simulation -> physical testing. A later layer never stands in for an earlier
one. Cite sources with designation, clause/table, and edition; a value taken
from a reference is `declared` with its provenance, not `measured` or
`computed` unless Franklin ran the calculation.
"""


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def harness_instructions_payload() -> dict[str, Any]:
    """The canonical instructions plus the checksum an acknowledgement must match."""
    content = HARNESS_INSTRUCTIONS
    return {
        "schema": "franklin.harness_instructions.v1",
        "version": HARNESS_INSTRUCTIONS_VERSION,
        "content_sha256": _sha256({"version": HARNESS_INSTRUCTIONS_VERSION, "content": content}),
        "instructions": content,
        "required": True,
        "note": (
            "Every non-orientation MCP tool refuses to run until the client "
            "acknowledges this exact version and content hash."
        ),
    }


def acknowledge_harness(
    *,
    version: str,
    content_sha256: str,
    confirmed: bool = True,
) -> dict[str, Any]:
    """Validate an acknowledgement against the canonical instructions.

    A successful acknowledgement also opens the library-boundary gate
    (:func:`mark_oriented`). MCP transport acknowledgement alone used to leave
    ``@gated`` verifiers refused, so tools like ``design_aerial_vehicle`` died
    on nested ``check_interference`` after a correct MCP ack.
    """
    payload = harness_instructions_payload()
    if not confirmed:
        raise ValueError("acknowledgement requires confirmed=true")
    if version != payload["version"]:
        raise ValueError(
            f"harness instructions version mismatch: got {version!r}, "
            f"server has {payload['version']!r}"
        )
    if content_sha256 != payload["content_sha256"]:
        raise ValueError(
            "harness instructions content hash mismatch; re-fetch "
            "get_harness_instructions and acknowledge the returned values"
        )
    mark_oriented(version=version, content_sha256=content_sha256)
    return {
        "ok": True,
        "version": version,
        "content_sha256": content_sha256,
        "harness_orientation": "acknowledged",
        "note": (
            "All non-orientation MCP tools and gated library verifiers are "
            "now available for this process."
        ),
    }


def is_open_tool(name: str) -> bool:
    """Tools an agent may call before acknowledging the harness instructions.

    Only orientation and read-only schema discovery stay open. Everything that
    can mutate, verify, simulate, or produce evidence is gated.
    """

    return name in {
        "get_harness_instructions",
        "acknowledge_harness_instructions",
    } or name.startswith("get_") or name.endswith("_schema")


def harness_refusal_payload(name: str) -> dict[str, Any]:
    return {
        "ok": False,
        "error": "harness_orientation_required",
        "tool": name,
        "detail": (
            "Franklin's operating rules must be loaded and acknowledged before "
            "any non-orientation tool can run."
        ),
        "recovery": [
            "call get_harness_instructions",
            "call acknowledge_harness_instructions with the returned version and content_sha256",
        ],
        "physical_validation": False,
    }


__all__ = [
    "HARNESS_INSTRUCTIONS",
    "HARNESS_INSTRUCTIONS_VERSION",
    "acknowledge_harness",
    "harness_instructions_payload",
    "harness_refusal_payload",
    "is_open_tool",
]


# --------------------------------------------------------------------- #
# The same gate, at the library boundary
# --------------------------------------------------------------------- #
#
# The MCP server refuses un-oriented tool calls. Nothing refused a direct
# ``from physical_agent.hardware import wbc`` — and an agent with a shell will
# reach for exactly that, because it is faster. A whole design session can
# therefore run without the operating rules ever being shown: no prediction
# before a check, no gauntlet, no scope line, and every result reported as
# though the loop had been followed.
#
# This is orientation, not security. Anyone can set the environment variable
# below. The point is that the rules are IMPOSSIBLE TO NOT BE SHOWN: the first
# gated call an un-oriented process makes raises an error whose text is the
# harness contract itself.

_ORIENTED: dict[str, Any] = {"state": None}

#: Fast path for the decorator. ``orientation_state`` copies its dict on every
#: call, which is right for a caller that may hold it and wrong inside a
#: wrapper that now sits on stepping methods running at kilohertz — four
#: million dict allocations per episode is a real cost for a value that cannot
#: change back. A single-element list is read without allocating.
_ATTESTED: list[bool] = [False]

#: Set by a human, a test run or CI to run library code without the agent
#: orientation dance. Named to be greppable and obvious in a transcript.
#:
#: It is not a security boundary and was never going to be one: it is set in
#: the same shell the agent drives, so the party being gated can set it. That
#: is not a flaw to be patched by hiding the variable — an agent that can run
#: `python` can set any environment it likes. The correct response is to stop
#: pretending the two paths are equivalent and to make the difference travel
#: with the evidence, which is what `attested` below does.
#:
#: Measured: one agent session set this on 415 consecutive commands and was
#: never shown the contract it was working under, including while editing that
#: contract. The transcript recorded it faithfully every time and nothing
#: downstream cared, which is the actual defect.
_ENV_ACK = "FRANKLIN_HARNESS_ACK"

#: When set, the environment acknowledgement is no longer sufficient for gated
#: entry points: a process must attest against the content hash. For repos and
#: CI that want the agent path to be the only path.
_ENV_STRICT = "FRANKLIN_HARNESS_STRICT"


class HarnessNotAcknowledged(RuntimeError):
    """Raised when gated library code runs before the rules have been read."""


def orientation_state() -> dict[str, Any]:
    """Whether this process has been oriented, and how.

    Resolved once and cached. These gates sit on verifiers that run inside
    solver loops, and an environment lookup plus a module-table scan per call
    would be a real cost for a decision that cannot change back.
    """

    if _ORIENTED["state"] is not None:
        _ATTESTED[0] = bool(_ORIENTED["state"].get("attested"))
        return dict(_ORIENTED["state"])
    import os
    import sys

    strict = bool(os.environ.get(_ENV_STRICT))
    token = (os.environ.get(_ENV_ACK) or "").strip().lower()
    if token and not strict:
        # The token must be the contract's content hash. A flag set to "1" is
        # not evidence of anything: it was set 415 times in a single session by
        # an agent that never read a word of the contract, including while
        # editing it. A digest cannot be produced without being shown the text,
        # which is the same standard `mark_oriented` holds the agent path to.
        digest = harness_instructions_payload()["content_sha256"]
        if len(token) >= 12 and digest.startswith(token):
            # Oriented, but this process was not itself shown the rules — a
            # digest can be exported by someone who read them last week.
            # `attested` is the distinction that matters and it is carried.
            _ORIENTED["state"] = {"oriented": True, "via": "environment",
                                  "attested": False, "token": token[:12]}
            return dict(_ORIENTED["state"])
        # Not cached: the caller may acknowledge properly a moment later.
        return {"oriented": False, "via": None, "attested": False,
                "rejected_token": token[:16]}
    # No pytest bypass. Importing a module is not proof of anything, and an
    # agent with a shell can `import pytest` in one line; a bypass that the
    # thing being gated can trigger for itself is not a gate.
    #
    # Not cached: an un-oriented process may acknowledge at any moment.
    return {"oriented": False, "via": None, "attested": False}


def mark_oriented(**detail: Any) -> None:
    """Record that this process read the rules and echoed their hash back.

    Only this path sets ``attested``. Producing the content hash is proof of
    receipt in a way that setting a flag is not: a process that has not been
    shown the text cannot produce the digest of it.
    """

    _ORIENTED["state"] = {"oriented": True, "via": "acknowledged",
                          "attested": True, **detail}


def orientation_stamp() -> dict[str, Any]:
    """Provenance for anything produced under the current orientation.

    Attach this to design artifacts, reports and episode records. Franklin's
    whole evidence discipline is that a claim carries how it was reached and
    nothing upgrades itself; the orientation of the process that produced a
    claim is part of that and was the one piece not being recorded.

    A result stamped ``attested: false`` is not wrong. It is a result whose
    producer was never shown the rules it was supposed to be working under,
    and a reader is entitled to know which kind they are holding.
    """

    state = orientation_state()
    payload = harness_instructions_payload()
    attested = bool(state.get("attested"))
    return {
        "oriented": bool(state.get("oriented")),
        "attested": attested,
        "via": state.get("via"),
        "harness_version": payload["version"],
        "harness_sha256": payload["content_sha256"],
        "note": (
            "the producing process attested against the harness contract"
            if attested else
            "the producing process was oriented by flag and never shown the "
            "contract; treat design claims from it as unreviewed against the "
            "operating rules"
        ),
    }


def require_orientation(entry_point: str) -> None:
    """Refuse a gated library call until the harness rules have been read.

    The error carries the rules rather than pointing at them. A model that hits
    this once has been shown the contract, which is the entire purpose — being
    told where the documentation lives is not being told what it says.
    """

    state = orientation_state()
    if state["oriented"]:
        return
    payload = harness_instructions_payload()
    rejected = state.get("rejected_token")
    preamble = (
        f"{_ENV_ACK}={rejected!r} is not the contract hash, so it proves "
        "nothing and no longer counts.\n\n"
        if rejected else
        f"{entry_point!r} is a Franklin verifier and this process has not read "
        "the harness contract.\n\n"
    )
    raise HarnessNotAcknowledged(
        preamble +
        "Franklin's agent surface is only trustworthy if the operating rules "
        "have been shown. Calling the library directly bypassed the MCP gate; "
        "this is the same gate, one layer down.\n\n"
        "To proceed, either:\n"
        "  from physical_agent.harness_gate import get_and_acknowledge\n"
        "  get_and_acknowledge()   # prints the rules, marks this process\n"
        "or, for a human or CI run that is not an agent making design claims, "
        f"set the contract's own hash:\n"
        f"  export {_ENV_ACK}={payload['content_sha256'][:16]}\n"
        "That value changes when the rules change, which is the point: a "
        "stale export stops working and the rules get read again.\n\n"
        "--- the rules you are about to work under "
        f"(v{payload['version']}, {payload['content_sha256'][:12]}) ---\n"
        f"{payload['instructions']}"
    )


def get_and_acknowledge(*, echo: bool = True) -> dict[str, Any]:
    """Fetch the instructions and acknowledge them in one call.

    Deliberately returns the full instruction text: an acknowledgement that did
    not surface the content is a checkbox, and the version/hash pair exists so
    that a change to the rules forces a fresh read rather than a cached nod.
    """

    payload = harness_instructions_payload()
    # acknowledge_harness validates and calls mark_oriented so MCP and library
    # gates share one acknowledgement path.
    result = acknowledge_harness(
        version=payload["version"],
        content_sha256=payload["content_sha256"],
    )
    if echo:
        print(payload["instructions"])
    return {**result, "instructions": payload["instructions"]}


#: Key stamped into an unattested result. Greppable, and its presence in a
#: stored artifact is the signal that whatever produced it never met the rules.
ORIENTATION_KEY = "harness_orientation"


def _is_report(result: Any) -> bool:
    """Is this a typed result envelope, or a collection that happens to be one?

    Only an envelope may be stamped. Franklin's convention is that a result
    a caller is meant to read carries ``schema``; a dict without one is a
    mapping of things, and adding a key to it changes what it contains rather
    than what it says about itself.
    """

    return isinstance(result, dict) and isinstance(result.get("schema"), str)


def gated(entry_point: str):
    """Require orientation, and mark the result when it was never attested.

    The environment flag cannot be made unreachable — an agent that can run
    ``python`` can set any environment it likes, and pretending otherwise would
    be security theatre. What *can* be done is to stop an unattested result
    from being indistinguishable from an attested one.

    So when a process is oriented by flag rather than by reading the contract,
    every dict this returns is stamped with :data:`ORIENTATION_KEY`. The claim
    then carries its own provenance wherever it travels — into an artifact, a
    report, another system — which is the same discipline Franklin already
    applies to every physical quantity: evidence records how it was reached and
    nothing upgrades itself.

    The attested path is untouched. No stamp, no allocation, no behaviour
    change, because these wrappers sit inside solver loops and the normal path
    must stay free.
    """

    def decorate(function):
        import functools

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            require_orientation(entry_point)
            result = function(*args, **kwargs)
            if _ATTESTED[0]:
                return result
            state = orientation_state()
            if state.get("attested"):
                return result
            if _is_report(result) and ORIENTATION_KEY not in result:
                # A COPY, and only of a report-shaped dict.
                #
                # Two things went wrong when this stamped every dict in place.
                # Many gated functions return a *mapping* rather than a record:
                # `partspec.specs()` returns {part_id: PartSpec}, so an extra
                # key whose value is a plain dict made every consumer that
                # iterates `.values()` fail on the intruder. And because that
                # function returns its module-level cache, the stamp was
                # written into the cache itself — corrupting it permanently,
                # for the attested path too. 127 tests failed on it.
                #
                # A report is identified by carrying `schema`, which is
                # Franklin's own convention for a typed result envelope. That
                # is the only shape where an extra key is meaningful rather
                # than destructive.
                return {**result, ORIENTATION_KEY: {
                    "attested": False,
                    "via": state.get("via"),
                    "entry_point": entry_point,
                    "note": "produced by a process that never read the harness "
                            "contract; this claim has not been made under the "
                            "operating rules",
                }}
            return result

        wrapper.__franklin_gated__ = entry_point  # type: ignore[attr-defined]
        return wrapper

    return decorate
