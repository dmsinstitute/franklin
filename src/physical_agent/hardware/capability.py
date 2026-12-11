"""Capabilities as versioned artifacts, and the loop that develops missing ones.

``docs/pide-architecture.md`` describes this as the strongest part of the idea:

    requested transformation -> missing capability finding -> capability
    specification -> train / simulate / test / debug -> versioned capability
    artifact -> recompile original transformation

and then says, accurately, that it does not exist. Franklin has skills only in
the sense that its planner has functions. Nothing declares what a skill can do,
nothing notices when a task needs one that is absent, nothing develops one, and
nothing versions the result. A capability is not an artifact here; it is code
somebody wrote.

This module makes it an artifact. Four pieces:

**A capability has an envelope.** Not "can grasp" but "can grasp a block 40 to
70 mm wide, at up to 30 mm/s approach, with a measured success rate of 0.94 over
50 randomised trials". An envelope is what lets a *request* be checked against a
capability instead of hoped about, and it is why a capability that is present
can still be the wrong one.

**Gaps are detected, not discovered.** A requested operation outside every
registered envelope produces a typed finding naming the capability, the
requested point, and which bound it fell outside. That is the "missing
capability finding" of the architecture note, and it is what turns "the robot
failed" into "no capability covers a 78 mm block".

**Development is bounded and randomised.** A capability is developed by
searching its parameter over randomised trials and keeping the result only if
it clears an acceptance bar over a *held-out* set. The held-out split is the
whole integrity of it: a parameter tuned on the trials that scored it will
always look good, and a capability that reports the success rate of its own
training set is not evidence of anything.

**The artifact is versioned and hashed.** A capability that changes gets a new
version rather than mutating in place, because a program that ran against v1
did not run against v2, and a registry that overwrites cannot answer which.

What this deliberately is not: learning. There is no policy, no gradient and no
neural anything. The search is over a declared parameter with a declared range,
which is honest about what it does and — more to the point — is deterministic
and replayable, which a trained policy would not be.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import random
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

#: A capability is not accepted below this measured success rate on held-out
#: trials. Deliberately not 1.0: a capability that has never failed in fifty
#: trials has an unmeasured failure rate, not a zero one.
DEFAULT_ACCEPTANCE = 0.90

#: Fraction of trials reserved for scoring, never used for the search.
HELD_OUT_FRACTION = 0.4

GapKind = Literal["absent", "outside_envelope", "unqualified"]


class CapabilityError(ValueError):
    """A capability that cannot be developed or registered as asked."""


class Envelope(BaseModel):
    """The conditions a capability has been shown to work under."""

    model_config = ConfigDict(extra="forbid")

    #: Inclusive bounds per named condition, in SI.
    bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)

    def covers(self, request: dict[str, float]) -> list[str]:
        """Condition names the request falls outside. Empty means covered."""

        outside: list[str] = []
        for name, value in request.items():
            span = self.bounds.get(name)
            if span is None:
                outside.append(f"{name} (no bound declared)")
                continue
            low, high = span
            if not (low <= float(value) <= high):
                outside.append(
                    f"{name}={value:.6g} outside [{low:.6g}, {high:.6g}]"
                )
        return outside


class Capability(BaseModel):
    """A versioned, evidenced ability to bring about a physical effect."""

    model_config = ConfigDict(extra="forbid")

    id: str
    version: int = 1
    #: What must hold before it runs, and what it brings about.
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    envelope: Envelope = Field(default_factory=Envelope)
    #: The tuned parameter(s) that make it work.
    parameters: dict[str, float] = Field(default_factory=dict)
    #: Measured on held-out trials, never on the search set.
    success_rate: float = 0.0
    trials: int = 0
    held_out_trials: int = 0
    seed: int = 0
    #: ``estimated`` in simulation; only a physical closure lifts it.
    evidence: str = "estimated"
    note: str = ""

    @property
    def key(self) -> str:
        return f"{self.id}@v{self.version}"

    def content_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       separators=(",", ":")).encode()
        ).hexdigest()

    def qualified(self, acceptance: float = DEFAULT_ACCEPTANCE) -> bool:
        return self.success_rate >= acceptance and self.held_out_trials > 0


# ------------------------------------------------------------------ #
# Registry
# ------------------------------------------------------------------ #


def _bag(assembly: Any) -> dict[str, Any]:
    store = assembly.parameter_records.setdefault(
        "capabilities", {"registry": [], "gaps": []}
    )
    store.setdefault("registry", [])
    store.setdefault("gaps", [])
    return store


def list_capabilities(assembly: Any) -> list[Capability]:
    return [Capability.model_validate(row) for row in _bag(assembly)["registry"]]


@gated("physical_agent.hardware.capability.register_capability")
def register_capability(assembly: Any, capability: Capability) -> Capability:
    """Add a capability, refusing to overwrite a version that already exists.

    Overwriting is the failure this guards. A program that ran against v1 did
    not run against v2, and a registry that silently replaced one with the
    other could never say which a recorded result belonged to.
    """

    bag = _bag(assembly)
    existing = list_capabilities(assembly)
    if any(item.key == capability.key for item in existing):
        raise CapabilityError(
            f"{capability.key} already registered; bump the version rather "
            "than replacing an artifact something may have run against"
        )
    bag["registry"].append(capability.model_dump(mode="json"))
    return capability


def latest_capability(assembly: Any, capability_id: str) -> Capability | None:
    candidates = [
        item for item in list_capabilities(assembly) if item.id == capability_id
    ]
    return max(candidates, key=lambda item: item.version) if candidates else None


# ------------------------------------------------------------------ #
# Gap detection
# ------------------------------------------------------------------ #


class CapabilityGap(BaseModel):
    """A requested operation no registered capability covers."""

    model_config = ConfigDict(extra="forbid")

    capability_id: str
    kind: GapKind
    request: dict[str, float] = Field(default_factory=dict)
    outside: list[str] = Field(default_factory=list)
    best_version: int | None = None
    detail: str = ""
    recovery_options: list[str] = Field(default_factory=list)


def detect_gap(
    assembly: Any,
    *,
    capability_id: str,
    request: dict[str, float],
    acceptance: float = DEFAULT_ACCEPTANCE,
) -> CapabilityGap | None:
    """Whether the registry covers this request. ``None`` means it does.

    Three distinct answers, because they need three different responses:
    nothing by that name exists, something exists but this request is outside
    what it was shown to do, or something covers it but has not been qualified.
    """

    capability = latest_capability(assembly, capability_id)
    if capability is None:
        return CapabilityGap(
            capability_id=capability_id, kind="absent", request=request,
            detail=f"no capability named {capability_id!r} is registered",
            recovery_options=[
                "develop_capability to create and qualify one",
                "re-plan using a capability that exists",
            ],
        )
    outside = capability.envelope.covers(request)
    if outside:
        return CapabilityGap(
            capability_id=capability_id, kind="outside_envelope",
            request=request, outside=outside, best_version=capability.version,
            detail=(
                f"{capability.key} does not cover this request: "
                + "; ".join(outside)
            ),
            recovery_options=[
                "develop_capability over a range that includes this request",
                "change the request to sit inside the existing envelope",
            ],
        )
    if not capability.qualified(acceptance):
        return CapabilityGap(
            capability_id=capability_id, kind="unqualified", request=request,
            best_version=capability.version,
            detail=(
                f"{capability.key} covers the request but its measured success "
                f"rate is {capability.success_rate:.2f}, below {acceptance:.2f}"
            ),
            recovery_options=["develop_capability with more trials"],
        )
    return None


# ------------------------------------------------------------------ #
# Development
# ------------------------------------------------------------------ #


class TrialOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    condition: dict[str, float]
    parameter: float
    succeeded: bool


#: A trial function takes the condition and the candidate parameter, and says
#: whether the attempt worked. Everything domain-specific lives behind it —
#: the block-move simulator, a joint rig, a bench — so this module never learns
#: anything about grasping, and grasping never learns anything about registries.
TrialFunction = Callable[[dict[str, float], float], bool]


def develop_capability(
    assembly: Any,
    *,
    capability_id: str,
    parameter_name: str,
    parameter_range: tuple[float, float],
    conditions: dict[str, tuple[float, float]],
    trial: TrialFunction,
    trials: int = 40,
    candidates: int = 9,
    seed: int = 0,
    acceptance: float = DEFAULT_ACCEPTANCE,
    preconditions: list[str] | None = None,
    effects: list[str] | None = None,
) -> dict[str, Any]:
    """Search a parameter over randomised conditions, then score it held out.

    The split is the point. Candidates are ranked on the search trials and the
    winner is scored on trials it has never seen, so the reported success rate
    is a prediction about the next attempt rather than a description of the
    ones used to choose. Reporting the training score is the standard way to
    produce a capability that works exactly once.

    Deterministic given ``seed``: the conditions, the split and the ranking all
    derive from it, so a development run replays. That is what lets a
    capability artifact sit in a design episode.
    """

    if trials < 5:
        raise CapabilityError("a capability needs at least five trials to mean anything")
    low, high = float(parameter_range[0]), float(parameter_range[1])
    if high <= low:
        raise CapabilityError("parameter_range must be increasing")
    if candidates < 2:
        raise CapabilityError("searching one candidate is not a search")

    generator = random.Random(seed)
    sampled: list[dict[str, float]] = []
    for _ in range(trials):
        sampled.append({
            name: generator.uniform(float(span[0]), float(span[1]))
            for name, span in conditions.items()
        })
    split = max(1, int(round(trials * HELD_OUT_FRACTION)))
    held_out, search = sampled[:split], sampled[split:]
    if not search:
        raise CapabilityError("too few trials to both search and score")

    grid = [
        low + (high - low) * index / (candidates - 1) for index in range(candidates)
    ]
    scored: list[tuple[float, float]] = []
    log: list[TrialOutcome] = []
    for parameter in grid:
        wins = 0
        for condition in search:
            ok = bool(trial(condition, parameter))
            log.append(TrialOutcome(condition=condition, parameter=parameter,
                                    succeeded=ok))
            wins += int(ok)
        scored.append((wins / len(search), parameter))
    best_search_rate, best_parameter = max(scored, key=lambda row: (row[0], -row[1]))

    # Score on trials the search never saw.
    held_wins = 0
    for condition in held_out:
        ok = bool(trial(condition, best_parameter))
        log.append(TrialOutcome(condition=condition, parameter=best_parameter,
                                succeeded=ok))
        held_wins += int(ok)
    held_rate = held_wins / len(held_out)

    # The envelope is the range actually exercised, not the range asked for. A
    # capability may only claim conditions it was tried under.
    exercised: dict[str, tuple[float, float]] = {}
    for name in conditions:
        values = [item[name] for item in sampled]
        exercised[name] = (min(values), max(values))

    previous = latest_capability(assembly, capability_id)
    version = (previous.version + 1) if previous else 1
    capability = Capability(
        id=capability_id, version=version,
        preconditions=preconditions or [],
        effects=effects or [],
        envelope=Envelope(bounds=exercised),
        parameters={parameter_name: best_parameter},
        success_rate=round(held_rate, 4),
        trials=trials, held_out_trials=len(held_out), seed=seed,
        evidence="estimated",
        note=(
            f"searched {candidates} candidates on {len(search)} trials, scored "
            f"on {len(held_out)} held out"
        ),
    )

    accepted = capability.qualified(acceptance)
    if accepted:
        register_capability(assembly, capability)

    return {
        "schema": "franklin.capability_development.v1",
        "capability": capability.model_dump(mode="json"),
        "accepted": accepted,
        "acceptance_threshold": acceptance,
        "search_success_rate": round(best_search_rate, 4),
        "held_out_success_rate": round(held_rate, 4),
        # The gap between these two is the honest measure of how much the search
        # overfitted, and it is reported rather than buried.
        "optimism": round(best_search_rate - held_rate, 4),
        "parameter": {parameter_name: best_parameter},
        "trials_run": len(log),
        "registered": accepted,
        "content_sha256": capability.content_sha256(),
        "evidence": "estimated",
        "physical_validation": False,
        "note": (
            "developed in simulation. The success rate is a simulated rate; a "
            "physical closure against a bench is what would make it otherwise."
        ),
    }


def recompile_with_capabilities(
    assembly: Any, requests: list[dict[str, Any]],
    *, acceptance: float = DEFAULT_ACCEPTANCE,
) -> dict[str, Any]:
    """Re-check a program against the registry after development.

    The last arrow in the architecture note. A program that was blocked by a
    missing capability is not automatically unblocked by developing one — the
    new capability's envelope has to actually cover the request, and this is
    what says whether it does.
    """

    resolved: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for request in requests:
        capability_id = str(request.get("capability_id", ""))
        conditions = {
            key: float(value)
            for key, value in (request.get("request") or {}).items()
        }
        gap = detect_gap(
            assembly, capability_id=capability_id, request=conditions,
            acceptance=acceptance,
        )
        if gap is None:
            capability = latest_capability(assembly, capability_id)
            resolved.append({
                "capability": capability.key if capability else capability_id,
                "request": conditions,
                "parameters": capability.parameters if capability else {},
                "success_rate": capability.success_rate if capability else 0.0,
            })
        else:
            blocked.append(gap.model_dump(mode="json"))
    return {
        "schema": "franklin.capability_recompile.v1",
        "requests": len(requests),
        "resolved": resolved,
        "blocked": blocked,
        "ok": not blocked,
        "physical_validation": False,
    }
