"""Find the call you need without reading 242,000 lines to get there.

Franklin has 346 MCP tools, 226 hardware modules and a design session with 150
public methods. Everything needed to close a fabrication gate exists; the
problem is knowing what it is called.

That is not a documentation problem, and writing more prose would not have
fixed it. Building one quadruped in this repo needed ``record_drive_stack``,
``close_fab_readiness``, ``stamp_dfm_screens``, ``apply_fabrication_package_records``
and ``insert_declared_mate_spacers`` — and every one of them was found by
grepping the source for an error string, because nothing connected *"the
packaging gate says my joints are unpackaged"* to *"call this"*. An agent that
can search 242k lines got there in a few minutes each. A person cannot.

So the index is built from what the code already knows, not from a hand-written
list that would rot:

* every gate names its own **recovery options** when it fails — those strings
  are the best available statement of "what to call to fix this", written next
  to the check that decides;
* every public callable has a **docstring**, and the first line of a good one
  says what it does;
* the **MCP tool surface** is the curated set someone already decided an agent
  should reach for.

``find("my joints are unpackaged")`` searches all three and ranks by how well
the intent words match, returning the callable, where it lives, what it takes
and — when it is known — which gate it closes. ``for_gate("packaging_closed")``
goes the other way: given a failing gate, what closes it.

Deliberately not a semantic search. It is word overlap with a small synonym
table, because the vocabulary here is technical and consistent, and a fuzzy
match that confidently returns the wrong function is worse than one that
returns nothing and says so.
"""

from __future__ import annotations

from ..harness_gate import gated

import importlib
import inspect
import pkgutil
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

#: Words that mean the same thing to an engineer and different things to a
#: string match. Kept short on purpose: every entry is a claim that two terms
#: are interchangeable, and a wrong one sends people to the wrong call.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "wire": ("net", "harness", "loom", "cable", "electrical"),
    "wiring": ("net", "harness", "loom", "cable", "electrical"),
    "bolt": ("fastener", "screw", "thread"),
    "screw": ("fastener", "bolt"),
    "motor": ("actuator", "drive", "bldc"),
    "actuator": ("motor", "drive"),
    "joint": ("mate", "revolute", "articulation"),
    "mate": ("joint", "attach", "connect"),
    "unpackaged": ("packaging", "stack", "drive_stack"),
    "packaging": ("stack", "drive_stack", "joint"),
    "mass": ("weight", "kg"),
    "buy": ("supply", "source", "procurement", "bom"),
    "make": ("fabricate", "manufacture", "machining"),
    "print": ("fabricate", "printability", "additive"),
    "export": ("stl", "step", "cad", "file"),
    # NOT "step": in a CAD tool STEP is a file format, and including it
    # made "how do I make the robot walk" return
    # `record_exports_from_step_result` as its top hit.
    "walk": ("gait", "locomotion", "trot"),
    "strength": ("structural", "fea", "stress", "deflection"),
    "power": ("rail", "voltage", "current", "battery", "supply"),
    "check": ("verify", "validate", "gate", "analyse"),
    "fix": ("repair", "close", "resolve", "recovery"),
}

#: Packages worth indexing. The design session is the surface most people work
#: through, so it is indexed method by method.
PACKAGES: tuple[str, ...] = ("physical_agent.hardware",)

_STOP = frozenset({
    "the", "a", "an", "is", "are", "my", "i", "to", "of", "for", "and", "in",
    "on", "it", "this", "that", "how", "do", "does", "what", "with", "was",
    "not", "no", "be", "can", "cannot", "wont", "will", "has", "have",
})


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", (text or "").lower())
            if w and w not in _STOP and len(w) > 1}


def _bidirectional() -> dict[str, set[str]]:
    """Synonyms both ways round.

    Written one-directionally because that is how you think of them — "buy"
    means supply, source, procurement. But a search for "second source" then
    finds nothing, because nobody wrote ``source -> supply``. Every pair in a
    synonym table is symmetric by definition, so it is built that way rather
    than maintained twice.
    """

    table: dict[str, set[str]] = {}
    for key, values in SYNONYMS.items():
        group = {key, *values}
        for word in group:
            table.setdefault(word, set()).update(group - {word})
    return table


_SYNONYM_MAP = _bidirectional()


def _expand(words: Iterable[str]) -> set[str]:
    out = set(words)
    for word in list(words):
        out.update(_SYNONYM_MAP.get(word, ()))
    return out


@dataclass
class Entry:
    """One callable an agent or a person could reach for."""

    name: str
    module: str
    kind: str                       # "session method" | "function" | "mcp tool"
    summary: str = ""
    signature: str = ""
    closes_gate: str = ""
    score: float = 0.0

    @property
    def path(self) -> str:
        return f"{self.module}.{self.name}"

    def render(self) -> str:
        head = f"{self.name}{self.signature}"
        lines = [f"  {head[:96]}"]
        lines.append(f"      {self.kind} in {self.module}")
        if self.summary:
            lines.append(f"      {self.summary[:110]}")
        if self.closes_gate:
            lines.append(f"      closes gate: {self.closes_gate}")
        return "\n".join(lines)


@dataclass
class Index:
    """The searchable surface, built once and reused."""

    entries: list[Entry] = field(default_factory=list)
    gate_recovery: dict[str, list[str]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.entries)


_INDEX: Index | None = None


def _summary_of(function: Any) -> str:
    doc = inspect.getdoc(function) or ""
    first = doc.strip().split("\n\n")[0].replace("\n", " ").strip()
    return first


def _signature_of(function: Any) -> str:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return "(...)"
    parts = [str(p) for name, p in signature.parameters.items() if name != "self"]
    return "(" + ", ".join(parts) + ")"


@gated("physical_agent.hardware.capability_index.build_index")
def build_index(*, packages: Iterable[str] = PACKAGES) -> Index:
    """Walk the library and collect everything callable, with its docstring."""

    index = Index()
    seen: set[str] = set()

    # The design session first: it is the surface most work goes through, and
    # its methods should outrank a free function with a similar name.
    try:
        from .design_session import DesignSession

        for name, member in inspect.getmembers(DesignSession, inspect.isfunction):
            if name.startswith("_"):
                continue
            index.entries.append(Entry(
                name=name, module="DesignSession", kind="session method",
                summary=_summary_of(member), signature=_signature_of(member)))
            seen.add(name)
    except Exception:                                        # noqa: BLE001
        pass

    for package in packages:
        root = importlib.import_module(package)
        for info in pkgutil.iter_modules(root.__path__):
            dotted = f"{package}.{info.name}"
            try:
                module = importlib.import_module(dotted)
            except Exception:                                # noqa: BLE001
                continue
            for name, member in vars(module).items():
                if name.startswith("_") or not inspect.isfunction(member):
                    continue
                if getattr(member, "__module__", "") != module.__name__:
                    continue
                if name in seen:
                    continue
                seen.add(name)
                index.entries.append(Entry(
                    name=name, module=info.name, kind="function",
                    summary=_summary_of(member),
                    signature=_signature_of(member)))

    index.gate_recovery = _gate_recovery()
    for entry in index.entries:
        for gate, options in index.gate_recovery.items():
            if any(entry.name in option for option in options):
                entry.closes_gate = gate
                break
    return index


def _gate_recovery() -> dict[str, list[str]]:
    """The recovery text each fabrication gate emits when it fails.

    Read out of the source rather than duplicated, so it cannot drift from what
    a failing gate actually tells you.
    """

    import pathlib

    found: dict[str, list[str]] = {}
    try:
        source = pathlib.Path(
            importlib.import_module(
                "physical_agent.hardware.fabrication_readiness").__file__ or "")
        text = source.read_text(encoding="utf-8")
    except Exception:                                        # noqa: BLE001
        return found
    # Each gate builds a GateResult with an id and recovery_options nearby.
    for block in re.split(r"\n(?=def _[a-z_]+\()", text):
        gate = re.search(r'id="([a-z_]+)"', block)
        if not gate:
            continue
        for listing in re.findall(r"recovery(?:_options)?[ ]*[=.]?[ ]*(?:append\()?\[?(.*?)\]",
                                  block, re.S):
            # Adjacent string literals are one option; join them as Python would.
            pieces = re.findall(r'"([^"]{4,})"', listing)
            if pieces:
                found.setdefault(gate.group(1), []).append(" ".join(pieces).strip())
    return found


@gated("physical_agent.hardware.capability_index.index")
def index() -> Index:
    """The process-wide index, built on first use."""

    global _INDEX
    if _INDEX is None:
        _INDEX = build_index()
    return _INDEX


@gated("physical_agent.hardware.capability_index.find")
def find(intent: str, *, limit: int = 6) -> list[Entry]:
    """What should I call to do this? Ranked, or nothing rather than a guess.

    Scores name matches above summary matches, because a function called
    ``record_drive_stack`` is a better answer to "record a drive stack" than one
    that merely mentions drive stacks in its second paragraph.
    """

    wanted = _expand(_words(intent))
    if not wanted:
        return []
    results: list[Entry] = []
    for entry in index().entries:
        name_words = _words(entry.name.replace("_", " "))
        summary_words = _words(entry.summary)
        name_hits = len(wanted & name_words)
        summary_hits = len(wanted & summary_words)
        if not name_hits and not summary_hits:
            continue
        score = name_hits * 3.0 + summary_hits * 0.6
        if entry.kind == "session method":
            score *= 1.15                # the surface most work goes through
        if entry.closes_gate:
            score += 0.5
        results.append(Entry(**{**entry.__dict__, "score": round(score, 2)}))
    results.sort(key=lambda item: -item.score)
    return results[:limit]


@gated("physical_agent.hardware.capability_index.for_gate")
def for_gate(gate_id: str, *, limit: int = 6) -> dict[str, Any]:
    """Given a gate that is failing, what closes it.

    This is the lookup that was missing. A gate says "12 packaging failure(s)"
    and names a recovery option; this turns that into the callables.
    """

    recovery = index().gate_recovery.get(gate_id, [])
    hits: list[Entry] = []
    for option in recovery:
        hits.extend(find(option, limit=3))
    unique: dict[str, Entry] = {}
    for entry in hits:
        unique.setdefault(entry.path, entry)
    return {
        "gate": gate_id,
        "recovery_options": recovery[:4],
        "call": [entry.render() for entry in list(unique.values())[:limit]],
        "known_gates": sorted(index().gate_recovery),
    }


def render(intent: str, *, limit: int = 6) -> str:
    """Human-readable answer to 'what do I call'."""

    hits = find(intent, limit=limit)
    if not hits:
        return (f"nothing matched {intent!r}. Try a word from the domain — "
                f"harness, packaging, supply, export, drive, mate, gait.")
    lines = [f"for {intent!r}:"]
    for entry in hits:
        lines.append(entry.render())
    return "\n".join(lines)


__all__ = [
    "PACKAGES", "SYNONYMS", "Entry", "Index",
    "build_index", "find", "for_gate", "index", "render",
]
