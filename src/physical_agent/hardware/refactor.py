"""Rename, replace, and see what it breaks before you do it.

Franklin could analyse a design far better than it could edit one. There was no
``rename_instance``, so renaming a joint meant editing the instance, its mates,
its drive, the requirements that name it as a subject, the parameter bindings
that drive it, the packaging records, and any prediction or citation attached to
it — by hand, with nothing to say when one was missed. Every such edit risked
silently invalidating a sub-problem that had already been solved and verified,
which is precisely what the loop says to preserve.

The design is built around one admission: **this module does not know every
place an instance id can appear.** Modules stash records in
``parameter_records`` freely, and a rename that quietly rewrote every matching
string anywhere would corrupt notes, provenance text and source URLs that
happen to contain the name.

So it does two passes and reports both:

*Known sites* are rewritten. These are keys whose meaning is understood —
``instance_id``, a mate's ``parent`` and ``child``, a drive's ``joint`` and
``motor``, a requirement's ``subject``, and so on.

*Unclassified occurrences* are found and **reported, not touched**: any other
place the old id appears as a whole string value. That list is the honest half
of the impact report. It is the difference between "renamed" and "renamed, and
here are four places I found the old name that I do not understand".

:func:`impact` runs the analysis without changing anything, which is what you
want before agreeing to the edit.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Keys whose string value is an instance id, wherever they appear. Adding a
#: key here is how a new module declares that it holds instance references.
INSTANCE_ID_KEYS: frozenset[str] = frozenset(
    {
        "instance_id",
        "parent",
        "child",
        "joint",
        "motor",
        "gearset",
        "actuator",
        "housing",
        "output_carrier",
        "shaft_adapter",
        "compiled_joint",
        "instance_a",
        "instance_b",
        "payload_on",
        "mount_on",
        "source_instance",
        "target_instance",
    }
)

#: Keys holding a *list* of instance ids.
INSTANCE_LIST_KEYS: frozenset[str] = frozenset({"instances", "members", "children"})

#: Keys whose value is an instance id only sometimes — a requirement's subject
#: may name an instance, a joint, or nothing. Rewritten when it matches, and
#: called out in the report so the author can check.
AMBIGUOUS_KEYS: frozenset[str] = frozenset({"subject", "stack", "name"})


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class ReferenceSite(BaseModel):
    """One place an instance id appears."""

    model_config = ConfigDict(extra="forbid")

    path: str
    key: str
    #: ``known`` = understood and rewritten. ``ambiguous`` = rewritten, but the
    #: key does not always hold an instance id. ``unclassified`` = found and
    #: left alone.
    confidence: str
    context: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RefactorReport(BaseModel):
    """What an edit touched, and what it could not account for."""

    model_config = ConfigDict(extra="forbid")

    operation: str
    subject: str
    replacement: str = ""
    applied: bool = False
    sites: list[ReferenceSite] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    #: Requirements naming this subject. Renaming does not invalidate them, but
    #: replacing a part usually does, and they are the re-verification set.
    affected_requirements: list[str] = Field(default_factory=list)
    #: Solved sub-problems that will need checking again.
    reverify: list[str] = Field(default_factory=list)
    scene_sha256_before: str = ""
    scene_sha256_after: str = ""

    @property
    def known(self) -> list[ReferenceSite]:
        return [item for item in self.sites if item.confidence == "known"]

    @property
    def ambiguous(self) -> list[ReferenceSite]:
        return [item for item in self.sites if item.confidence == "ambiguous"]

    @property
    def unclassified(self) -> list[ReferenceSite]:
        return [item for item in self.sites if item.confidence == "unclassified"]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["sites"] = [item.as_dict() for item in self.sites]
        payload.update(
            {
                "known_count": len(self.known),
                "ambiguous_count": len(self.ambiguous),
                "unclassified_count": len(self.unclassified),
                "geometry_changed": (
                    self.scene_sha256_before != self.scene_sha256_after
                    if self.scene_sha256_after
                    else None
                ),
            }
        )
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _walk(
    node: Any, target: str, path: str, sites: list[ReferenceSite]
) -> None:
    """Find every occurrence of ``target`` as a whole string value."""

    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else key
            if isinstance(value, str) and value == target:
                if key in INSTANCE_ID_KEYS:
                    confidence = "known"
                elif key in AMBIGUOUS_KEYS:
                    confidence = "ambiguous"
                else:
                    confidence = "unclassified"
                sites.append(
                    ReferenceSite(path=here, key=key, confidence=confidence)
                )
            elif isinstance(value, list) and key in INSTANCE_LIST_KEYS:
                for index, item in enumerate(value):
                    if isinstance(item, str) and item == target:
                        sites.append(
                            ReferenceSite(
                                path=f"{here}[{index}]",
                                key=key,
                                confidence="known",
                            )
                        )
                    else:
                        _walk(item, target, f"{here}[{index}]", sites)
            else:
                _walk(value, target, here, sites)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            _walk(item, target, f"{path}[{index}]", sites)


def _rewrite(node: Any, old: str, new: str) -> Any:
    """Rewrite known and ambiguous sites, leaving everything else alone."""

    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if isinstance(value, str) and value == old and (
                key in INSTANCE_ID_KEYS or key in AMBIGUOUS_KEYS
            ):
                out[key] = new
            elif isinstance(value, list) and key in INSTANCE_LIST_KEYS:
                out[key] = [
                    new if isinstance(item, str) and item == old
                    else _rewrite(item, old, new)
                    for item in value
                ]
            else:
                out[key] = _rewrite(value, old, new)
        return out
    if isinstance(node, list):
        return [_rewrite(item, old, new) for item in node]
    return node


def _requirements_naming(assembly: Assembly, subject: str) -> list[str]:
    return sorted(
        str(record.get("id") or "")
        for record in (assembly.requirement_records or [])
        if isinstance(record, dict) and record.get("subject") == subject
    )


@gated("physical_agent.hardware.refactor.impact")
def impact(assembly: Assembly, instance_id: str) -> RefactorReport:
    """What references this instance, without changing anything.

    Run this before agreeing to an edit. The useful number is not how many
    sites will be rewritten but how many will not.
    """

    report = RefactorReport(operation="impact", subject=instance_id)
    try:
        assembly.instance(instance_id)
    except Exception:
        report.problems.append(f"no instance {instance_id!r} in this design")
        return report

    payload = assembly.model_dump(mode="json")
    sites: list[ReferenceSite] = []
    _walk(payload, instance_id, "", sites)
    report.sites = sites
    report.affected_requirements = _requirements_naming(assembly, instance_id)
    report.reverify = sorted(
        {
            "interference" for item in sites if item.key in {"parent", "child"}
        }
        | {"drive sizing" for item in sites if item.key in {"joint", "motor"}}
        | {"packaging" for item in sites if "stack" in item.path}
        | {f"requirement:{name}" for name in report.affected_requirements}
    )
    return report


@gated("physical_agent.hardware.refactor.rename_instance")
def rename_instance(
    assembly: Assembly, old: str, new: str, *, allow_unclassified: bool = False
) -> RefactorReport:
    """Rename one instance and everything that refers to it.

    Refuses by default when references were found that this module cannot
    classify, because renaming half of them leaves a design that looks edited
    and is broken in a way nothing will report. Pass ``allow_unclassified`` to
    proceed once you have read the list and decided they are prose.
    """

    report = impact(assembly, old)
    report.operation = "rename_instance"
    report.replacement = new
    if report.problems:
        return report
    if not new.strip():
        report.problems.append("the new name cannot be empty")
        return report
    if any(item.instance_id == new for item in assembly.instances):
        report.problems.append(
            f"{new!r} is already an instance in this design; renaming onto it "
            "would merge two parts into one silently"
        )
        return report
    if report.unclassified and not allow_unclassified:
        report.problems.append(
            f"{len(report.unclassified)} reference(s) to {old!r} sit at keys "
            "this module does not understand, so a rename would update some "
            "and not others. Read them in `sites`, then either register the "
            "key in INSTANCE_ID_KEYS or pass allow_unclassified=True if they "
            "are prose"
        )
        return report

    report.scene_sha256_before = assembly.collision_mesh().content_sha256
    payload = _rewrite(assembly.model_dump(mode="json"), old, new)
    rebuilt = Assembly.model_validate(payload)
    assembly.instances = rebuilt.instances
    assembly.mates = rebuilt.mates
    assembly.parameter_records = rebuilt.parameter_records
    assembly.requirement_records = rebuilt.requirement_records
    assembly.constraint_records = rebuilt.constraint_records
    assembly.allowed_contacts = rebuilt.allowed_contacts
    report.scene_sha256_after = assembly.collision_mesh().content_sha256
    report.applied = True
    return report


@gated("physical_agent.hardware.refactor.replace_part")
def replace_part(
    assembly: Assembly,
    instance_id: str,
    builder: str,
    parameters: dict[str, Any] | None = None,
) -> RefactorReport:
    """Swap one instance's part, keeping its id, mates and place in the tree.

    The id is kept deliberately: everything that refers to this instance keeps
    referring to it, so the edit is a change of *part* rather than a change of
    topology. What it does invalidate is every result derived from the old
    part's geometry and mass, and those are listed in ``reverify`` rather than
    left for the author to remember.

    Ports are the risk. A replacement without the ports the existing mates use
    is refused: applying it would leave mates pointing at features the new part
    does not have, and the failure would surface later as an unsolvable
    assembly rather than here as a refused edit.
    """

    from .editor import make_part

    report = impact(assembly, instance_id)
    report.operation = "replace_part"
    report.replacement = builder
    if report.problems:
        return report

    instance = assembly.instance(instance_id)
    used_ports = {
        mate.parent_port for mate in assembly.mates if mate.parent == instance_id
    } | {mate.child_port for mate in assembly.mates if mate.child == instance_id}

    try:
        part = make_part(builder, dict(parameters or {}))
    except Exception as exc:
        report.problems.append(f"could not build {builder!r}: {exc}")
        return report

    available = {port.id for port in part.ports}
    missing = sorted(used_ports - available)
    if missing:
        report.problems.append(
            f"{builder!r} has no port(s) {missing}, which existing mates use. "
            f"It offers {sorted(available)}. Re-mate first, or choose a part "
            "with the same interface"
        )
        return report

    report.scene_sha256_before = assembly.collision_mesh().content_sha256
    instance.part = part
    report.scene_sha256_after = assembly.collision_mesh().content_sha256
    report.applied = True
    report.reverify = sorted(
        set(report.reverify)
        | {"interference", "mass properties", "structural", "fit"}
    )
    return report


@gated("physical_agent.hardware.refactor.rename_plan")
def rename_plan(assembly: Assembly, mapping: dict[str, str]) -> list[RefactorReport]:
    """Apply several renames, stopping at the first that will not go cleanly.

    Sequential rather than atomic on purpose: a partially applied batch is
    visible in the returned reports, and stopping leaves a design whose state
    is described by them.
    """

    reports: list[RefactorReport] = []
    for old, new in sorted(mapping.items()):
        report = rename_instance(assembly, old, new)
        reports.append(report)
        if not report.applied:
            break
    return reports


__all__ = [
    "AMBIGUOUS_KEYS",
    "INSTANCE_ID_KEYS",
    "INSTANCE_LIST_KEYS",
    "ReferenceSite",
    "RefactorReport",
    "impact",
    "rename_instance",
    "rename_plan",
    "replace_part",
]
