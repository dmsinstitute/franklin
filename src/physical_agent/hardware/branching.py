"""Branch a design, work on both, and merge what survives.

``document.diff`` compared two revisions. There was no branch, no merge, and no
concurrency notion anywhere, so Franklin was single-user with a diff viewer. You
could not try three architectures and keep the good parts of each — which is
step 5 of the loop, *combine compatible partial solutions*, at the scale of the
whole design rather than one sub-problem.

(:mod:`variants` is a different thing: it sweeps one parameter of one design to
find where it stops passing. This is about divergent designs and reconciling
them.)

The merge is three-way and structural, not textual. It compares each branch
against the common ancestor and takes a change when exactly one branch made it.
When both branches changed the same thing to different values it stops and says
so, because a design tool that silently picks a winner produces a machine
nobody designed.

"The same thing" is the unit a design is actually made of: an instance and its
part, a mate and its joint parameters, a requirement, a drive. Merging at that
granularity means two people can work on the arm and the base without
conflicting, and cannot both quietly redefine the shoulder.

Change records are the other half. An edit has a *scope*: what moved, and
therefore what must be verified again. :class:`ChangeRecord` keeps that with the
revision instead of leaving it for somebody to remember, which is the difference
between an engineering change and a file save.
"""

from __future__ import annotations

from ..harness_gate import gated

import copy
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _instances(assembly: Assembly) -> dict[str, Any]:
    return {
        item.instance_id: item.model_dump(mode="json") for item in assembly.instances
    }


def _mates(assembly: Assembly) -> dict[str, Any]:
    return {
        f"{item.parent}->{item.child}": item.model_dump(mode="json")
        for item in assembly.mates
    }


def _requirements(assembly: Assembly) -> dict[str, Any]:
    return {
        str(item.get("id") or index): item
        for index, item in enumerate(assembly.requirement_records or [])
    }


def _drives(assembly: Assembly) -> dict[str, Any]:
    return {
        str(item.get("joint") or index): item
        for index, item in enumerate(assembly.parameter_records.get("drives") or [])
    }


#: The units a merge reasons about: name → payload views of a design.
FACETS: dict[str, Any] = {
    "instance": _instances,
    "mate": _mates,
    "requirement": _requirements,
    "drive": _drives,
}


class Change(BaseModel):
    """One thing that differs between two designs."""

    model_config = ConfigDict(extra="forbid")

    facet: str
    key: str
    kind: Literal["added", "removed", "modified"]
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Conflict(BaseModel):
    """Both branches changed the same thing, differently."""

    model_config = ConfigDict(extra="forbid")

    facet: str
    key: str
    ours: str
    theirs: str
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ChangeRecord(BaseModel):
    """A revision, what it changed, and what that obliges you to re-check."""

    model_config = ConfigDict(extra="forbid")

    id: str
    reason: str
    changes: list[Change] = Field(default_factory=list)
    reverify: list[str] = Field(default_factory=list)
    scene_sha256_before: str = ""
    scene_sha256_after: str = ""
    physical_validation: bool = False

    @property
    def geometry_changed(self) -> bool:
        return bool(
            self.scene_sha256_after
            and self.scene_sha256_before != self.scene_sha256_after
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["changes"] = [item.as_dict() for item in self.changes]
        payload["geometry_changed"] = self.geometry_changed
        payload["artifact_sha256"] = _sha256(payload)
        return payload


class MergeReport(BaseModel):
    """What a three-way merge did, or why it would not."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = False
    applied: list[Change] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    #: Changes both branches made identically. Not conflicts, and worth seeing:
    #: two people solving one problem the same way is a signal.
    concurrent_agreements: list[str] = Field(default_factory=list)
    reverify: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["applied"] = [item.as_dict() for item in self.applied]
        payload["conflicts"] = [item.as_dict() for item in self.conflicts]
        payload["conflict_count"] = len(self.conflicts)
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.branching.branch")
def branch(assembly: Assembly, name: str) -> Assembly:
    """A deep, independent copy. Editing one must not touch the other."""

    clone = Assembly.model_validate(assembly.model_dump(mode="json"))
    clone.id = name
    clone.parameter_records = copy.deepcopy(assembly.parameter_records)
    clone.requirement_records = copy.deepcopy(assembly.requirement_records)
    clone.constraint_records = copy.deepcopy(assembly.constraint_records)
    return clone


def _describe(old: Any, new: Any) -> str:
    """Name the fields that actually differ, not the whole payload."""

    if not isinstance(old, dict) or not isinstance(new, dict):
        return "value changed"
    fields = sorted(
        key
        for key in set(old) | set(new)
        if _sha256(old.get(key)) != _sha256(new.get(key))
    )
    return ", ".join(fields[:6]) if fields else "value changed"


def diff(before: Assembly, after: Assembly) -> list[Change]:
    """Structural difference, by the units a design is made of."""

    changes: list[Change] = []
    for facet, view in FACETS.items():
        old, new = view(before), view(after)
        for key in sorted(set(old) | set(new)):
            if key not in old:
                changes.append(Change(facet=facet, key=key, kind="added"))
            elif key not in new:
                changes.append(Change(facet=facet, key=key, kind="removed"))
            elif _sha256(old[key]) != _sha256(new[key]):
                changes.append(
                    Change(
                        facet=facet, key=key, kind="modified",
                        detail=_describe(old[key], new[key]),
                    )
                )
    return changes


def _reverify_for(changes: list[Change]) -> list[str]:
    """What a change set obliges you to check again."""

    needed: set[str] = set()
    for change in changes:
        if change.facet in {"instance", "mate"}:
            needed |= {"interference", "mass properties", "motion"}
        if change.facet == "mate":
            needed.add("joint travel")
        if change.facet == "drive":
            needed |= {"drive sizing", "continuous duty"}
        if change.facet == "requirement":
            needed.add(f"requirement:{change.key}")
    return sorted(needed)


def _splice(items: list[Any], position: int | None, payload: Any) -> list[Any]:
    """Replace at ``position`` when it exists, else append; remove when None.

    Position is preserved deliberately. Removing and re-appending a merged unit
    reorders the list, and order is part of what the design digests hash — so a
    merge that only changed one drive's ratio would also move it, and every
    downstream hash would shift for a reason nobody could see in the diff.
    """

    if position is None:
        return [*items, payload] if payload is not None else list(items)
    if payload is None:
        return [item for index, item in enumerate(items) if index != position]
    out = list(items)
    out[position] = payload
    return out


def _apply(assembly: Assembly, facet: str, key: str, payload: Any) -> None:
    """Write one merged unit into the target design, in place."""

    from .assembly import Instance, Mate

    if facet == "instance":
        position = next(
            (
                index
                for index, item in enumerate(assembly.instances)
                if item.instance_id == key
            ),
            None,
        )
        typed = Instance.model_validate(payload) if payload is not None else None
        assembly.instances = _splice(assembly.instances, position, typed)
    elif facet == "mate":
        parent, _, child = key.partition("->")
        position = next(
            (
                index
                for index, item in enumerate(assembly.mates)
                if item.parent == parent and item.child == child
            ),
            None,
        )
        typed = Mate.model_validate(payload) if payload is not None else None
        assembly.mates = _splice(assembly.mates, position, typed)
    elif facet == "requirement":
        records = list(assembly.requirement_records or [])
        position = next(
            (
                index
                for index, item in enumerate(records)
                if str(item.get("id")) == key
            ),
            None,
        )
        assembly.requirement_records = _splice(records, position, payload)
    elif facet == "drive":
        drives = list(assembly.parameter_records.get("drives") or [])
        position = next(
            (
                index
                for index, item in enumerate(drives)
                if str(item.get("joint")) == key
            ),
            None,
        )
        assembly.parameter_records["drives"] = _splice(drives, position, payload)


@gated("physical_agent.hardware.branching.merge")
def merge(
    base: Assembly, ours: Assembly, theirs: Assembly
) -> tuple[Assembly, MergeReport]:
    """Three-way merge: take a change when exactly one side made it.

    On conflict the returned design is ``ours`` unchanged. A partial merge is
    worse than none, because it produces a design that looks reconciled and is
    not.
    """

    report = MergeReport()
    ours_changes = {(item.facet, item.key): item for item in diff(base, ours)}
    theirs_changes = {(item.facet, item.key): item for item in diff(base, theirs)}

    merged = branch(ours, ours.id)
    for facet, view in FACETS.items():
        ours_view, theirs_view = view(ours), view(theirs)
        for key in sorted(set(ours_view) | set(theirs_view) | set(view(base))):
            theirs_change = theirs_changes.get((facet, key))
            if theirs_change is None:
                continue
            ours_change = ours_changes.get((facet, key))
            if ours_change is None:
                report.applied.append(theirs_change)
                _apply(merged, facet, key, theirs_view.get(key))
                continue
            if _sha256(ours_view.get(key)) == _sha256(theirs_view.get(key)):
                report.concurrent_agreements.append(f"{facet}:{key}")
                continue
            report.conflicts.append(
                Conflict(
                    facet=facet,
                    key=key,
                    ours=ours_change.kind,
                    theirs=theirs_change.kind,
                    detail=(
                        "both branches changed this since the common ancestor, "
                        "to different values. Choose one deliberately: a merge "
                        "that guessed would produce a machine nobody designed"
                    ),
                )
            )

    report.ok = not report.conflicts
    report.reverify = _reverify_for(report.applied)
    if not report.ok:
        return branch(ours, ours.id), report
    return merged, report


@gated("branching.record_change")
def record_change(
    assembly: Assembly,
    *,
    change_id: str,
    reason: str,
    changes: list[Change],
    scene_before: str = "",
) -> ChangeRecord:
    """Attach an engineering change record to the design.

    The reason is required. A revision with no stated reason is a file save,
    and telling those apart is the whole point of change control.
    """

    if not reason.strip():
        raise ValueError(
            "state why this change was made; a revision with no reason cannot "
            "be reviewed, and its re-verification scope cannot be judged"
        )
    record = ChangeRecord(
        id=change_id,
        reason=reason,
        changes=list(changes),
        reverify=_reverify_for(changes),
        scene_sha256_before=scene_before,
        scene_sha256_after=(
            assembly.collision_mesh().content_sha256 if assembly.instances else ""
        ),
    )
    log = assembly.parameter_records.setdefault("change_log", [])
    if isinstance(log, list):
        log.append(record.as_dict())
    return record


@gated("physical_agent.hardware.branching.change_log")
def change_log(assembly: Assembly) -> list[dict[str, Any]]:
    log = assembly.parameter_records.get("change_log")
    return list(log) if isinstance(log, list) else []


__all__ = [
    "FACETS",
    "Change",
    "ChangeRecord",
    "Conflict",
    "MergeReport",
    "branch",
    "change_log",
    "diff",
    "merge",
    "record_change",
]
