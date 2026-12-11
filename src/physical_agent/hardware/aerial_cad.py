"""Vendor CAD attachment for grounded aerial components, and the fidelity it earns.

A catalogue record publishes a *bounding box*, and Franklin extruded it. That is
defensible for mass, mates, interference, and harness length, and it is what
every aerial part still is until a real model is attached here. What was not
defensible was the label: the records carry ``geometry_estimated: false``, which
reads as "the geometry is known" and means "the envelope came off a spec table
rather than being guessed". A Cube Orange+ was a truthful 115x57x26.5 mm block
marked as non-estimated geometry.

So this module does two things, and the second is the reason for the first.

**A vocabulary that distinguishes shape from envelope.**
:data:`GeometryFidelity` separates ``shape_vendor`` (a manufacturer CAD model was
loaded) from ``shape_synthetic`` (a stand-in was loaded, and is not the vendor's)
from ``envelope_published`` (a box, off published dimensions) from
``envelope_estimated`` (a box, inferred). Only the first is a claim about what
the part looks like.

**A registry that cannot attach geometry silently.**
CAD lives in ``components/catalogue/cad/`` beside an ``index.json`` that records,
per file: which component it belongs to, whether it came from the vendor, where
it came from, and its SHA-256. A file on disk that the index does not list is
ignored, and a file whose digest does not match its entry is refused. Geometry
that appears in a design without provenance is exactly the failure the fidelity
tags exist to prevent, and dropping a file in a folder is an easy way to cause
it.

Attaching CAD replaces *shape only*. Mass, ports, electrical interfaces, and
performance stay with the manufacturer record, because a STEP file is not a
datasheet: it knows the outline and nothing about what the part does.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: How much is actually known about a component's shape.
GeometryFidelity = Literal[
    "shape_vendor",
    "shape_synthetic",
    "envelope_published",
    "envelope_estimated",
    "missing",
]

#: Fidelities that describe a real outline rather than a box around one.
SHAPE_FIDELITIES: frozenset[str] = frozenset({"shape_vendor", "shape_synthetic"})

_REPO = Path(__file__).resolve().parents[3]
CAD_DIR = _REPO / "components" / "catalogue" / "cad"
CAD_INDEX = CAD_DIR / "index.json"

#: Extensions the STEP reader accepts.
STEP_SUFFIXES: frozenset[str] = frozenset({".step", ".stp"})


class CadEntry(BaseModel):
    """One provenanced CAD file for one component."""

    model_config = ConfigDict(extra="forbid")

    component_id: str
    file: str
    #: ``vendor`` when the manufacturer published it. ``synthetic`` for anything
    #: else, including a model Franklin or an author drew to stand in for one.
    #: The distinction survives into the design, because a synthetic outline
    #: must never be mistaken for the part that will arrive in the post.
    origin: Literal["vendor", "synthetic"]
    #: Where the file came from. Required for vendor files, since a vendor claim
    #: with no source is just an assertion.
    source_url: str = ""
    sha256: str
    note: str = ""

    def fidelity(self) -> GeometryFidelity:
        return "shape_vendor" if self.origin == "vendor" else "shape_synthetic"


class CadResolution(BaseModel):
    """What the registry found, including why it found nothing."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    component_id: str
    entry: CadEntry | None = None
    path: Path | None = None
    #: Why no usable file was resolved. Empty when one was.
    problem: str = ""

    @property
    def resolved(self) -> bool:
        return self.entry is not None and self.path is not None


class CadIndex(BaseModel):
    """The registry, loaded and validated."""

    model_config = ConfigDict(extra="forbid")

    entries: dict[str, CadEntry] = Field(default_factory=dict)
    #: Files present in the directory that no entry claims. Reported rather than
    #: loaded, so an unindexed drop is visible instead of silently effective.
    unindexed: list[str] = Field(default_factory=list)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def _cached_index(root: Path, stamp: float) -> CadIndex:
    """Parsed index, keyed on the file's mtime so edits are picked up.

    The registry is consulted once per part built, which on a full catalogue
    palette is thousands of reads of the same small file.
    """

    return _load_cad_index_uncached(root)


@gated("physical_agent.hardware.aerial_cad.clear_cad_index_cache")
def clear_cad_index_cache() -> None:
    _cached_index.cache_clear()


def load_cad_index(directory: Path | None = None) -> CadIndex:
    """Read the CAD registry. A missing directory is an empty registry."""

    root = Path(directory) if directory is not None else CAD_DIR
    index_path = root / "index.json"
    try:
        stamp = index_path.stat().st_mtime
    except OSError:
        return CadIndex()
    return _cached_index(root, stamp)


def _load_cad_index_uncached(root: Path) -> CadIndex:
    index_path = root / "index.json"
    if not index_path.is_file():
        return CadIndex()

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    entries: dict[str, CadEntry] = {}
    for raw in payload.get("entries") or []:
        entry = CadEntry.model_validate(raw)
        if entry.origin == "vendor" and not entry.source_url.strip():
            raise ValueError(
                f"{entry.component_id}: a vendor CAD entry needs a source_url; "
                "an unsourced vendor claim is not provenance"
            )
        entries[entry.component_id] = entry

    claimed = {entry.file for entry in entries.values()}
    unindexed = sorted(
        item.name
        for item in root.iterdir()
        if item.is_file()
        and item.suffix.lower() in STEP_SUFFIXES
        and item.name not in claimed
    )
    return CadIndex(entries=entries, unindexed=unindexed)


@gated("physical_agent.hardware.aerial_cad.resolve_component_cad")
def resolve_component_cad(
    component_id: str, *, directory: Path | None = None
) -> CadResolution:
    """Find the provenanced CAD file for one component, if there is one.

    Never raises for an ordinary absence: most components have no model, and
    that is the normal case rather than an error.
    """

    root = Path(directory) if directory is not None else CAD_DIR
    index = load_cad_index(root)
    entry = index.entries.get(component_id)
    if entry is None:
        return CadResolution(
            component_id=component_id,
            problem="no CAD entry for this component",
        )
    path = root / entry.file
    if not path.is_file():
        return CadResolution(
            component_id=component_id,
            problem=f"indexed CAD file {entry.file!r} is not present",
        )
    actual = _digest(path)
    if actual != entry.sha256:
        # The index is the record of what was reviewed. A file that no longer
        # matches it is a different file, and loading it would attach geometry
        # nobody vouched for.
        return CadResolution(
            component_id=component_id,
            problem=(
                f"{entry.file!r} does not match its indexed digest "
                f"({actual[:12]} vs {entry.sha256[:12]}); refusing to load "
                "geometry the index does not describe"
            ),
        )
    return CadResolution(component_id=component_id, entry=entry, path=path)


def envelope_fidelity(component: Any) -> GeometryFidelity:
    """The fidelity a component has from its record alone, with no CAD.

    ``uncertainty.geometry_estimated`` is a statement about the *box*: false
    means the dimensions were published, not that the shape is known. It maps
    to an envelope fidelity, never to a shape one.
    """

    uncertainty = getattr(component, "uncertainty", None) or {}
    if not isinstance(uncertainty, dict):
        return "envelope_estimated"
    box = getattr(component, "bounding_box_m", None)
    if not box:
        return "missing"
    estimated = uncertainty.get("geometry_estimated")
    if estimated is None:
        return "envelope_estimated"
    return "envelope_estimated" if bool(estimated) else "envelope_published"


def geometry_evidence(
    component: Any, *, directory: Path | None = None
) -> dict[str, Any]:
    """The full geometry claim for one component: fidelity, and what backs it."""

    component_id = str(getattr(component, "component_id", "") or "")
    resolution = resolve_component_cad(component_id, directory=directory)
    envelope = envelope_fidelity(component)
    if resolution.resolved and resolution.entry is not None:
        entry = resolution.entry
        return {
            "geometry_fidelity": entry.fidelity(),
            "geometry_source": entry.source_url or entry.note or "unstated",
            "cad_origin": entry.origin,
            "cad_file": entry.file,
            "cad_sha256": entry.sha256,
            # Kept even when a shape is attached: the box is what mass, mates
            # and clearance still work from, and it came from a different place.
            "envelope_fidelity": envelope,
            "detail": (
                f"outline from {entry.origin} CAD; mass, ports and electrical "
                "parameters remain those of the manufacturer record"
            ),
        }
    return {
        "geometry_fidelity": envelope,
        "geometry_source": str(
            (getattr(component, "provenance", None) or {}).get("geometry_source")
            or "unstated"
        ),
        "cad_origin": None,
        "cad_file": None,
        "cad_sha256": None,
        "envelope_fidelity": envelope,
        "detail": (
            "a box around the part, not its shape: "
            + (
                "published overall dimensions"
                if envelope == "envelope_published"
                else "inferred overall dimensions"
            )
            + f" ({resolution.problem})"
        ),
    }


@gated("physical_agent.hardware.aerial_cad.attach_cad_to_part")
def attach_cad_to_part(part: Any, key: str) -> str:
    """Give any part its real outline, if the registry has one for ``key``.

    The registry was built for grounded aerial records but nothing about it is
    aerial: it maps an arbitrary key to a provenanced file. A catalogue part is
    entitled to vendor CAD on the same terms — same digest check, same
    vendor/synthetic distinction, same rule that CAD replaces *shape only*.

    Returns the resulting geometry fidelity. Absence is the normal case and is
    not an error: almost nothing has a model attached, and a part without one
    keeps the geometry it was built with.
    """

    resolution = resolve_component_cad(key)
    if not resolution.resolved or resolution.entry is None or resolution.path is None:
        return ""

    entry = resolution.entry
    try:
        from .cad_import import import_step_part

        imported = import_step_part(resolution.path, part_id=getattr(part, "id", key))
    except Exception as exc:
        part.parameters["cad_attach_error"] = (
            f"{type(exc).__name__}: {exc}; the part keeps its built geometry"
        )
        return ""

    part.display_mesh = imported.display_mesh
    part.parameters.update(
        {
            "geometry_evidence": {
                "geometry_fidelity": entry.fidelity(),
                "geometry_source": entry.source_url or entry.note or "unstated",
                "cad_origin": entry.origin,
                "cad_file": entry.file,
                "cad_sha256": entry.sha256,
                "detail": (
                    f"outline from {entry.origin} CAD; collision, mass and "
                    "ports remain those of the built part"
                ),
            },
            "display_status": (
                "vendor_cad" if entry.origin == "vendor" else "synthetic_cad"
            ),
            "collision_note": (
                "collision geometry is unchanged; attached CAD is display only"
            ),
        }
    )
    return entry.fidelity()


__all__ = [
    "CAD_DIR",
    "attach_cad_to_part",
    "clear_cad_index_cache",
    "CAD_INDEX",
    "SHAPE_FIDELITIES",
    "STEP_SUFFIXES",
    "CadEntry",
    "CadIndex",
    "CadResolution",
    "GeometryFidelity",
    "envelope_fidelity",
    "geometry_evidence",
    "load_cad_index",
    "resolve_component_cad",
]
