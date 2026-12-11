"""Engineering memory: what earlier projects establish about this one.

A project's rejected alternatives, working parameter ranges and failure modes
are recorded per project and then lost, because there was nothing to key them
on. Two arms with the same gearbox at the same torque are the same evidence
twice, and a design that failed a thermal requirement at a known duty is telling
the next design something specific — but only if "the same gearbox at the same
torque" is a statement the system can make.

The graph makes it one. A node carries kind, values with units, provenance and
the requirements it bears on, so two nodes from different projects can be
compared on what they *are* rather than on what somebody called them. That is
the whole mechanism here:

**Facts, not files.** A memory entry is a claim with an assurance rung and the
conditions it held under — a parameter range, an outcome, a failure — never a
document to go and read.

**Applicability is checked, not assumed.** A remembered result applies only
inside the range it was established over. Outside it, the entry is returned with
the extrapolation named, because the most expensive way to use engineering
memory is to apply a result past the conditions that produced it.

**Contradictions are surfaced.** Two entries disagreeing about the same thing is
the single most valuable item in a memory and the one a document store buries.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..fel.model import ASSURANCE_RANK
from .model import Graph, Node

SCHEMA = "franklin.graph.memory.v1"

#: Two values of the same quantity within this relative distance are treated as
#: the same operating point, so a result from one is evidence about the other.
SAME_POINT = 0.15


@dataclass
class Entry:
    """One durable claim, and the conditions under which it was established."""

    key: str
    kind: str
    name: str
    project: str
    #: The quantities this entry is about, in SI.
    values: dict[str, float] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    #: The range each quantity was established over, when known.
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    assurance: str = "unresolved"
    #: What happened: "satisfied", "violated", "rejected", "failed".
    outcome: str = ""
    requirements: list[str] = field(default_factory=list)
    rationale: str = ""
    recorded_at: str = ""

    def applies_to(self, other: "Entry") -> tuple[bool, str]:
        """Whether this entry's conditions cover another's operating point."""

        outside: list[str] = []
        overlapping = 0
        for name, value in other.values.items():
            if name not in self.values:
                continue
            overlapping += 1
            low, high = self.ranges.get(
                name, (self.values[name], self.values[name]))
            span = max(abs(high), abs(low), 1e-12)
            if value < low - SAME_POINT * span or value > high + SAME_POINT * span:
                outside.append(
                    f"{name}={value:g} is outside the {low:g}..{high:g} this "
                    "was established over")
        if not overlapping:
            return False, "no quantity in common"
        if outside:
            return False, "; ".join(outside[:2])
        return True, f"matches on {overlapping} quantity(ies)"


class Memory:
    """Facts across projects, keyed on what things are.

    Deliberately a flat store with a strong key rather than a graph of its own:
    the per-project graphs already carry structure, and what is wanted across
    projects is recall, not another topology to maintain.
    """

    def __init__(self) -> None:
        self.entries: dict[str, list[Entry]] = {}

    # -- writing --------------------------------------------------------- #

    @staticmethod
    def key_for(node: Node) -> str:
        """What makes two nodes from different projects the same thing.

        Kind plus name plus the quantities it is described by — not the id,
        which is per-project by construction, and not the name alone, which
        collides across domains.
        """

        quantities = ",".join(sorted(node.values))
        return f"{node.kind}/{node.name.strip().lower()}/{quantities}"

    def learn(self, graph: Graph, *, project: str,
              outcomes: dict[str, str] | None = None) -> dict[str, Any]:
        """Fold a finished project's graph into the memory."""

        verdicts = dict(outcomes or {})
        for node in graph.nodes():
            if node.kind in ("evidence", "test_result") or not node.values:
                continue
            reached: list[str] = []
            outcome = ""
            for downstream, _ in graph.walk(
                    node.id, direction="out", max_depth=4,
                    kinds=("addresses", "supports", "constrains", "refines",
                           "derived_from", "contains")):
                if downstream.kind == "requirement":
                    reached.append(downstream.name)
                    outcome = outcome or verdicts.get(downstream.name, "")
            if not reached:
                continue
            entry = Entry(
                key=self.key_for(node), kind=node.kind, name=node.name,
                project=project,
                values={name: value.magnitude
                        for name, value in node.values.items()},
                units={name: value.unit
                       for name, value in node.values.items()},
                ranges={name: (value.lower, value.upper)
                        for name, value in node.values.items()
                        if value.lower is not None and value.upper is not None},
                assurance=node.worst_assurance, outcome=outcome,
                requirements=sorted(set(reached)),
                rationale=str(node.attributes.get("note", "") or ""),
                recorded_at=node.provenance.recorded_at)
            # A revision loop leaves several runs of one analysis in the
            # graph. They are one fact, learned repeatedly; keeping them all
            # makes recall report the same thing dozens of times and lets a
            # single result outvote genuinely independent evidence.
            held = self.entries.setdefault(entry.key, [])
            existing = next((e for e in held if e.project == project), None)
            if existing is None:
                held.append(entry)
            elif ASSURANCE_RANK.get(entry.assurance, 0) >= ASSURANCE_RANK.get(
                    existing.assurance, 0):
                held[held.index(existing)] = entry

        return {"schema": SCHEMA, "ok": True, "project": project,
                "keys": len(self.entries),
                "entries": sum(len(v) for v in self.entries.values()),
                "detail": (f"learned {sum(len(v) for v in self.entries.values())} "
                           f"entry(ies) under {len(self.entries)} key(s)")}

    # -- reading --------------------------------------------------------- #

    def recall(self, graph: Graph, *, project: str = "",
               limit: int = 12) -> dict[str, Any]:
        """What earlier projects say about the one in hand.

        Splits into what applies and what would be an extrapolation, because
        both are useful and only one is safe to act on.
        """

        applicable: list[dict[str, Any]] = []
        extrapolations: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []

        for node in graph.nodes():
            if not node.values:
                continue
            key = self.key_for(node)
            here = Entry(key=key, kind=node.kind, name=node.name,
                         project=project,
                         values={n: v.magnitude for n, v in node.values.items()})
            for past in self.entries.get(key, []):
                if past.project == project:
                    continue
                ok, why = past.applies_to(here)
                row = {
                    "node": node.id, "name": node.name, "kind": node.kind,
                    "from_project": past.project, "assurance": past.assurance,
                    "outcome": past.outcome, "requirements": past.requirements,
                    "why": why,
                    "values": {n: f"{v:g} {past.units.get(n, '')}".strip()
                               for n, v in list(past.values.items())[:4]},
                }
                (applicable if ok else extrapolations).append(row)
                if ok and past.outcome in ("violated", "failed", "rejected"):
                    warnings.append({
                        **row,
                        "warning": (f"{past.kind} {past.name!r} at these values "
                                    f"{past.outcome} on {past.requirements} in "
                                    f"project {past.project!r}")})

        contradictions = self.contradictions()
        detail = (
            f"{len(applicable)} applicable entry(ies) from earlier projects"
            + (f", {len(warnings)} of them recording a failure at these values"
               if warnings else "")
            + (f"; {len(extrapolations)} more exist but only outside the range "
               "they were established over" if extrapolations else "")
            if applicable or extrapolations else
            "nothing in memory bears on this project yet")

        return {
            "schema": SCHEMA, "ok": True,
            "applicable": applicable[:limit],
            "extrapolations": extrapolations[:limit],
            "warnings": warnings[:limit],
            "contradictions": contradictions[:limit],
            "applicable_count": len(applicable),
            "warning_count": len(warnings),
            "detail": detail,
        }

    def contradictions(self) -> list[dict[str, Any]]:
        """The same thing, at the same operating point, with opposite outcomes.

        Reported rather than resolved. Which entry is right is an engineering
        question, and a memory that silently picks one has destroyed the only
        signal that says somebody should look.
        """

        found: list[dict[str, Any]] = []
        for key, group in self.entries.items():
            outcomes = {entry.outcome for entry in group if entry.outcome}
            if len(outcomes) < 2:
                continue
            good = {"satisfied", "verified"} & outcomes
            bad = {"violated", "failed", "rejected"} & outcomes
            if not (good and bad):
                continue
            for left in group:
                for right in group:
                    if left.project >= right.project:
                        continue
                    if not (left.outcome in good and right.outcome in bad):
                        continue
                    close = all(
                        abs(left.values[n] - right.values[n])
                        <= SAME_POINT * max(abs(left.values[n]), 1e-12)
                        for n in left.values if n in right.values)
                    if close:
                        found.append({
                            "key": key, "name": left.name,
                            "detail": (
                                f"{left.name!r} {left.outcome} in "
                                f"{left.project!r} and {right.outcome} in "
                                f"{right.project!r} at the same values — one of "
                                "these is wrong, or a condition nobody recorded "
                                "differs between them"),
                        })
        return found

    # -- persistence ------------------------------------------------------ #

    def save(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(
            {"schema": SCHEMA,
             "entries": {k: [asdict(e) for e in v]
                         for k, v in self.entries.items()}},
            indent=2, default=str))
        return {"ok": True, "path": str(target), "keys": len(self.entries)}

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        payload = json.loads(Path(path).read_text())
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"expected {SCHEMA!r}, found {payload.get('schema')!r}")
        memory = cls()
        for key, rows in payload.get("entries", {}).items():
            memory.entries[key] = [
                Entry(**{**row,
                         "ranges": {n: tuple(v) for n, v in
                                    (row.get("ranges") or {}).items()}})
                for row in rows]
        return memory
