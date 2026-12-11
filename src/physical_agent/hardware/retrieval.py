"""Search the corpus Franklin actually has, and cite what you find.

:mod:`references` enforces that a computed value carries a locator and its
assumptions. It could not help you *find* either, so every citation was typed
from memory — which is the failure mode citations exist to prevent.

This is the retrieval half, over the corpus that genuinely exists locally:

* the docs library under ``docs/library/``, which states what each check does
  and what it does not know;
* the standards data Franklin already encodes — ISO 286 fits, ISO 273
  clearance holes, ISO 898-1 property classes, ISO 281 bearing life, IPC-2221
  trace widths — as retrievable facts with the standard named.

It deliberately does **not** pretend to reach the licensed shelf. Machinery's
Handbook, Shigley's, Roark's and the rest are not here and cannot be searched
from inside this process; :func:`missing_from_corpus` says so by name when a
query looks like it wants one, rather than returning a confident near-miss from
the local docs. A retriever that quietly answers from the wrong source is worse
than one that admits the gap, because the citation it produces will look
correct.

Ranking is deterministic — term overlap, then title match, then path — so the
same query returns the same passages and a design decision can be replayed.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Words that carry no discriminating power in an engineering corpus.
_STOP = frozenset(
    {
        "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for",
        "that", "this", "on", "with", "as", "by", "be", "are", "from", "at",
        "what", "how", "when", "which", "does", "do", "not", "no",
    }
)

#: Reference ids from :mod:`references` that are licensed works, not present
#: locally. A query aimed at one of these gets told so.
_OFFLINE_HINTS: dict[str, tuple[str, ...]] = {
    "machinerys": ("machinery", "machinist", "tap drill", "surface finish"),
    "shigley": ("shigley", "endurance limit", "goodman", "fatigue factor"),
    "roark": ("roark", "plate formula", "flat plate", "curved beam"),
    "marks": ("marks",),
    "aoe": ("art of electronics", "horowitz", "hill"),
    "springer_robotics": ("springer handbook", "grasp taxonomy"),
    "nasa_se": ("nasa", "systems engineering handbook", "trade study"),
}


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _terms(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in _STOP and len(word) > 1
    ]


class Passage(BaseModel):
    """One retrieved chunk, with the locator a citation needs."""

    model_config = ConfigDict(extra="forbid")

    source: str
    #: What to put in a citation's ``locator``.
    locator: str
    title: str = ""
    text: str = ""
    score: float = 0.0
    #: ``docs`` = Franklin's own documentation. ``standard`` = a table Franklin
    #: encodes, with the standard named. Neither is a handbook.
    kind: str = "docs"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RetrievalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    passages: list[Passage] = Field(default_factory=list)
    #: Licensed works this query looks aimed at, which are not searchable here.
    offline_references: list[str] = Field(default_factory=list)
    corpus_documents: int = 0

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["passages"] = [item.as_dict() for item in self.passages]
        payload["not_included"] = [
            "the licensed shelf: Machinery's, Shigley's, Roark's, Marks', AoE, "
            "Springer Robotics are not present and are not searched",
            "the web: this process makes no network request",
            "a passage is a pointer, not a substitute for reading the source",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


#: Standards Franklin encodes as data, exposed as retrievable facts. Each names
#: the standard so a citation can point at it rather than at Franklin.
def _standard_facts() -> list[Passage]:
    from .fasteners import PROPERTY_CLASSES, THREADS
    from .pcb import IPC_K

    facts: list[Passage] = []
    for name, thread in THREADS.items():
        facts.append(
            Passage(
                source="ISO 261 / ISO 273 / ISO 898-1",
                locator=f"ISO 273 normal series, {name}",
                title=f"{name} thread and clearance hole",
                text=(
                    f"{name}: pitch {thread.pitch_m * 1000:.2f} mm, tensile "
                    f"stress area {thread.stress_area_m2 * 1e6:.2f} mm^2, "
                    f"normal clearance hole {thread.clearance_m['normal'] * 1000:.1f} mm, "
                    f"tapping drill {thread.tap_drill_m * 1000:.2f} mm"
                ),
                kind="standard",
            )
        )
    for name, grade in PROPERTY_CLASSES.items():
        facts.append(
            Passage(
                source="ISO 898-1",
                locator=f"ISO 898-1 property class {name}",
                title=f"property class {name}",
                text=(
                    f"class {name} ({grade.material}): proof "
                    f"{grade.proof_strength_pa / 1e6:.0f} MPa, yield "
                    f"{grade.yield_strength_pa / 1e6:.0f} MPa, tensile "
                    f"{grade.tensile_strength_pa / 1e6:.0f} MPa. {grade.note}"
                ),
                kind="standard",
            )
        )
    facts.append(
        Passage(
            source="ISO 286-1",
            locator="ISO 286-1 tolerance grades and fundamental deviations",
            title="ISO 286 limits and fits",
            text=(
                "Standard tolerance grades IT5-IT12 by nominal size step, with "
                "hole and shaft fundamental deviations. Tabulated to 500 mm; "
                "temperature reference 20 C."
            ),
            kind="standard",
        )
    )
    facts.append(
        Passage(
            source="ISO 281",
            locator="ISO 281 basic rating life",
            title="bearing L10 life",
            text=(
                "L10 = (C/P)^p million revolutions. p = 3 for ball bearings, "
                "10/3 for roller. P = X*Fr + Y*Fa. Excludes lubrication, "
                "contamination and misalignment."
            ),
            kind="standard",
        )
    )
    facts.append(
        Passage(
            source="IPC-2221",
            locator="IPC-2221 conductor sizing chart",
            title="PCB trace width for current",
            text=(
                "I = k * dT^0.44 * A^0.725 with area in square mils. "
                f"k = {IPC_K['external']} external, {IPC_K['internal']} "
                "internal. Table B1 gives conductor spacing by working voltage."
            ),
            kind="standard",
        )
    )
    return facts


@lru_cache(maxsize=1)
def _corpus() -> list[Passage]:
    """Docs library sections plus the encoded standards, chunked by heading."""

    from .doc_render import docs_library_root

    passages: list[Passage] = list(_standard_facts())
    root = docs_library_root()
    if not root.is_dir():
        return passages

    for path in sorted(root.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        heading = path.stem
        buffer: list[str] = []
        for line in text.splitlines():
            if line.startswith("#"):
                if buffer:
                    passages.append(
                        Passage(
                            source=f"docs/library/{path.name}",
                            locator=f"{path.stem}#{heading}",
                            title=heading,
                            text=" ".join(buffer).strip()[:600],
                            kind="docs",
                        )
                    )
                    buffer = []
                heading = line.lstrip("#").strip()
            elif line.strip():
                buffer.append(line.strip())
        if buffer:
            passages.append(
                Passage(
                    source=f"docs/library/{path.name}",
                    locator=f"{path.stem}#{heading}",
                    title=heading,
                    text=" ".join(buffer).strip()[:600],
                    kind="docs",
                )
            )
    return passages


@gated("physical_agent.hardware.retrieval.clear_corpus_cache")
def clear_corpus_cache() -> None:
    _corpus.cache_clear()


def missing_from_corpus(query: str) -> list[str]:
    """Licensed references this query looks aimed at, which are not here."""

    lowered = query.lower()
    return sorted(
        name
        for name, hints in _OFFLINE_HINTS.items()
        if any(hint in lowered for hint in hints)
    )


@gated("physical_agent.hardware.retrieval.search")
def search(query: str, *, limit: int = 5) -> RetrievalReport:
    """Rank local passages against a query, deterministically."""

    corpus = _corpus()
    wanted = set(_terms(query))
    scored: list[tuple[float, str, Passage]] = []
    for passage in corpus:
        body = set(_terms(f"{passage.title} {passage.text}"))
        if not wanted:
            continue
        overlap = len(wanted & body)
        if not overlap:
            continue
        score = overlap / len(wanted)
        if wanted & set(_terms(passage.title)):
            score += 0.5
        scored.append((score, passage.locator, passage))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return RetrievalReport(
        query=query,
        passages=[
            item[2].model_copy(update={"score": round(item[0], 4)})
            for item in scored[:limit]
        ],
        offline_references=missing_from_corpus(query),
        corpus_documents=len(corpus),
    )


@gated("physical_agent.hardware.retrieval.cite_from_search")
def cite_from_search(
    assembly: Any,
    *,
    subject: str,
    quantity: str,
    value: float,
    unit: str,
    query: str,
    assumptions: list[str],
    reference_id: str = "iso",
    method: str = "computed",
) -> dict[str, Any]:
    """Retrieve, then cite the best passage — the whole loop in one call.

    Refuses when the search found nothing, rather than attaching a citation
    with an invented locator. A citation nobody can look up is the thing
    :mod:`references` exists to prevent, and generating one automatically would
    be the fastest possible way to produce a lot of them.
    """

    from .references import cite_computation

    report = search(query, limit=1)
    if not report.passages:
        return {
            "ok": False,
            "query": query,
            "detail": (
                "nothing in the local corpus matched, so there is no locator to "
                "cite. Read the source and cite it by hand"
            ),
            "offline_references": report.offline_references,
        }
    best = report.passages[0]
    citation = cite_computation(
        assembly,
        subject=subject,
        quantity=quantity,
        value=value,
        unit=unit,
        reference_id=reference_id,
        locator=best.locator,
        assumptions=list(assumptions),
        method=method,  # type: ignore[arg-type]
        asserted_by="retrieval",
        note=f"retrieved from {best.source}",
    )
    return {
        "ok": True,
        "citation": citation.as_dict(),
        "passage": best.as_dict(),
        "offline_references": report.offline_references,
    }


__all__ = [
    "Passage",
    "RetrievalReport",
    "cite_from_search",
    "clear_corpus_cache",
    "missing_from_corpus",
    "search",
]
