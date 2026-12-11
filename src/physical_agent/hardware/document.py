"""Designs as documents: save, load, hash, and diff.

Until now an assembly was a Python function, which meant a design could not be
saved, versioned, reviewed, or handed to anyone. A document format is what turns
a modelling script into a project you can keep.

An ``Assembly`` is already fully typed, so serialisation is exact rather than
lossy: reloading a document reproduces the same geometry, the same mates, and
the same content hash. ``diff`` compares two revisions by instance and mate, so
a change to a design is reviewable the way a change to code is.
"""

from __future__ import annotations

from ..harness_gate import gated

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

SCHEMA_VERSION = "1.0"

#: Where saved designs live inside a workspace.
DESIGN_DIRNAME = Path("designs")


class AssemblyDocument(BaseModel):
    """A saved design revision."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    document_id: str
    revision: int = 1
    created_utc: str
    author: str = "unspecified"
    notes: str = ""
    assembly: Assembly
    #: Optional cached analysis, so a reviewer sees the verdict without a rerun.
    analysis: dict[str, Any] | None = None
    #: The source definition a design was compiled from, when it has one — an
    #: articulated-structure spec, including any equation-defined recipes. A
    #: faired part is a few hundred bytes of parameters here and a million
    #: triangles once meshed, so persisting the definition rather than the
    #: result keeps a document readable and lets a dimension change regenerate
    #: the geometry instead of invalidating it.
    specification: dict[str, Any] | None = None

    @property
    def content_sha256(self) -> str:
        """Hash of the design itself, excluding metadata and cached results."""

        return hashlib.sha256(
            json.dumps(
                self.assembly.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = self.content_sha256
        return payload


class DocumentDiff(BaseModel):
    """What changed between two design revisions."""

    model_config = ConfigDict(extra="forbid")

    identical: bool
    added_instances: list[str] = Field(default_factory=list)
    removed_instances: list[str] = Field(default_factory=list)
    changed_instances: list[dict[str, Any]] = Field(default_factory=list)
    added_mates: list[str] = Field(default_factory=list)
    removed_mates: list[str] = Field(default_factory=list)
    before_sha256: str = ""
    after_sha256: str = ""

    def summary(self) -> str:
        if self.identical:
            return "no change"
        pieces = []
        for label, items in (
            ("added", self.added_instances),
            ("removed", self.removed_instances),
            ("changed", [item["instance_id"] for item in self.changed_instances]),
        ):
            if items:
                pieces.append(f"{len(items)} {label}")
        if self.added_mates or self.removed_mates:
            pieces.append(
                f"{len(self.added_mates)}/{len(self.removed_mates)} mates "
                "added/removed"
            )
        return ", ".join(pieces) or "metadata only"


def _mate_key(mate: Any) -> str:
    return (
        f"{mate.child}.{mate.child_port} -> {mate.parent}.{mate.parent_port}"
    )


@gated("physical_agent.hardware.document.new_document")
def new_document(
    assembly: Assembly,
    *,
    document_id: str | None = None,
    author: str = "unspecified",
    notes: str = "",
    revision: int = 1,
    analysis: dict[str, Any] | None = None,
) -> AssemblyDocument:
    return AssemblyDocument(
        document_id=document_id or assembly.id,
        revision=revision,
        created_utc=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        author=author,
        notes=notes,
        assembly=assembly,
        analysis=analysis,
    )


@gated("document.design_root")
def design_root(workspace: str | Path = ".") -> Path:
    return Path(workspace) / DESIGN_DIRNAME


@gated("physical_agent.hardware.document.save_document")
def save_document(
    document: AssemblyDocument, workspace: str | Path = "."
) -> Path:
    root = design_root(workspace)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{document.document_id}.json"
    target.write_text(
        json.dumps(document.as_dict(), indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def _rehydrate_recipe_display_meshes(assembly: Any) -> int:
    """Rebuild ``part.display_mesh`` from recipe-backed mesh solids.

    Only fills a display mesh that is absent: a cached or imported one is
    already authoritative and cost real time to produce.
    """

    from .solids import Mesh

    rebuilt = 0
    for instance in getattr(assembly, "instances", []):
        part = instance.part
        existing = getattr(part, "display_mesh", None)
        if existing is not None and getattr(existing, "triangles", None):
            continue
        vertices: list[tuple[float, float, float]] = []
        triangles: list[tuple[int, int, int]] = []
        for solid in getattr(part, "solids", []):
            if getattr(solid, "shape", None) != "mesh" or not getattr(solid, "recipe", None):
                continue
            try:
                mesh = solid.mesh()
            except Exception:
                continue
            offset = len(vertices)
            vertices.extend(tuple(float(v) for v in row) for row in mesh.vertices)
            triangles.extend(tuple(int(i) + offset for i in row)
                             for row in mesh.triangles)
        if triangles:
            part.display_mesh = Mesh(vertices=vertices, triangles=triangles)
            rebuilt += 1
    return rebuilt



class StaleRuntimeError(ValueError):
    """A document written by newer code than the process trying to read it."""


def _explain_extra_fields(exc: Exception, path: Path) -> str | None:
    """Turn a wall of ``extra_forbidden`` errors into one actionable sentence.

    ``extra="forbid"`` is deliberate and worth keeping — it has caught invented
    keys more than once. But its failure mode is a hundred near-identical
    pydantic lines with a documentation URL, repeated per instance, and the one
    thing they never say is the thing the reader needs: the running process is
    older than the file.

    A long-lived studio holds the classes it imported at start-up. Add a field,
    save a document with it, and the still-running server rejects its own
    project's file. The fix is a restart, so the message should say so.
    """

    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return None
    try:
        rows = exc.errors()
    except Exception:
        return None
    unknown: list[str] = []
    for row in rows:
        if row.get("type") != "extra_forbidden":
            return None  # a real schema problem; do not paper over it
        location = row.get("loc") or ()
        if location:
            name = str(location[-1])
            if name not in unknown:
                unknown.append(name)
    if not unknown:
        return None

    # Is this process older than the code that defines those fields?
    stale: list[str] = []
    started = _PROCESS_START
    source = Path(__file__).parent
    for module in sorted(source.glob("*.py")):
        try:
            if module.stat().st_mtime > started:
                stale.append(module.name)
        except OSError:
            continue

    detail = (
        f"{path.name} uses {len(unknown)} field(s) this process does not know: "
        f"{', '.join(unknown[:6])}"
        + (f" (+{len(unknown) - 6} more)" if len(unknown) > 6 else "")
        + ". "
    )
    if stale:
        detail += (
            "This process started BEFORE "
            f"{', '.join(stale[:4])}"
            + (f" and {len(stale) - 4} other file(s)" if len(stale) > 4 else "")
            + " were last changed, so it is running older code than the "
            "document was written with. Restart the studio (or whatever loaded "
            "this) and open it again — the file is almost certainly fine."
        )
    else:
        detail += (
            "The document was written by a different build of Franklin than "
            "this one. Either update this checkout, or the field was removed "
            "and the document needs migrating."
        )
    return detail


#: When this process began, used to tell "you are running stale code" apart
#: from "this document is genuinely from a different build".
_PROCESS_START = __import__("time").time()


def rehydrate_assembly_geometry(assembly: Any, document_dir: str | Path | None = None) -> None:
    """Restore every display mesh that serialisation left out.

    ``display_mesh`` is excluded from JSON, so any path that rebuilds an
    ``Assembly`` from a file must run this or the modelled parts come back as
    collision proxies. A device-package import that skipped it reported
    interference no saved design actually had.
    """

    # Hydrate trusted local display caches before any optional kernel rebuild.
    # The cache is never the source of truth: a miss falls through to the
    # existing recipe rehydration paths below.
    from .mesh_cache import rehydrate_cached_display_meshes

    if document_dir is not None:
        rehydrate_cached_display_meshes(assembly, Path(document_dir))
    from .cad_import import rehydrate_display_meshes

    rehydrate_display_meshes(assembly)
    # STL parts keep their mesh out of the document too, but unlike a STEP
    # import there is no kernel involved: the file is the geometry, so it is
    # re-read and hash-checked against what was saved.
    from .stl_import import rehydrate_stl_meshes

    rehydrate_stl_meshes(assembly)

    # A solid that carries a recipe can rebuild its own geometry, but the
    # VIEWER reads ``part.display_mesh`` — a different field. Stripping the
    # triangles to keep a document small therefore produced a file that
    # reopened, rebuilt every surface on demand, passed a reopen check, and
    # still rendered as the collision proxy: box chassis, primitive limbs, the
    # lofted skins nowhere. Rebuilding at compile time and not at load time is
    # the whole gap, so close it here.
    _rehydrate_recipe_display_meshes(assembly)
    # A custom part's B-rep is not stored either — but unlike a STEP import it
    # does not need a source file, because the feature tree that made it is in
    # the document. Rebuild it, or the part reloads as its bounding box.
    try:
        from .features import rebuild_part_designs

        rebuild_part_designs(assembly)
    except Exception:
        # No CAD backend, or a tree that no longer builds. The part keeps its
        # envelope solid, which is visibly an envelope rather than a wrong shape.
        pass
    # A constructively-built part keeps its add/cut primitive list in the
    # document but not the kernel result. Without rebuilding it the part
    # reloads still declaring ``display_status: constructive_brep`` while
    # drawing as the primitive union with every void filled in — the same false
    # claim the attached-CAD path used to make, and the reason a shelled body
    # reopens looking like a solid block.
    try:
        from .constructive import attach_constructive_display

        for instance in assembly.instances:
            part = instance.part
            if part.display_mesh is not None and part.display_mesh.triangles:
                continue
            status = part.parameters.get("display_status")
            if status == "constructive_brep":
                attach_constructive_display(part)
            elif status == "lofted_brep" and part.parameters.get("loft_propeller"):
                from .kernel_features import lofted_propeller_mesh

                recipe = part.parameters["loft_propeller"]
                mesh, _ = lofted_propeller_mesh(
                    diameter_m=float(recipe["diameter_m"]),
                    pitch_m=float(recipe["pitch_m"]),
                    blade_count=int(recipe.get("blade_count") or 2),
                )
                if mesh is not None:
                    part.display_mesh = mesh
            elif status == "lofted_brep":
                # A loft is not replayable from primitives — the sections are
                # the recipe, so they travel in the document and the kernel
                # rebuilds from them. Without this a lofted hull reopens as its
                # collision proxy: a stack of cylinders, which is the shape the
                # loft existed to replace.
                from .kernel_features import Section, loft_body

                recipe = part.parameters.get("loft_recipe")
                if isinstance(recipe, dict) and recipe.get("sections"):
                    mesh, _ = loft_body(
                        sections=[
                            Section.model_validate(row)
                            for row in recipe["sections"]
                        ],
                        fillet_m=float(recipe.get("fillet_m") or 0.0),
                        shell_m=float(recipe.get("shell_m") or 0.0),
                        axis=recipe.get("axis") or "z",
                    )
                    if mesh is not None:
                        part.display_mesh = mesh
    except Exception:
        # No kernel: the part keeps its primitive union, which is visibly a
        # proxy rather than a wrong shape.
        pass

    # Catalogue and dimension-table parts keep their kernel geometry out of the
    # document too, and the builder that made them is recorded, so it can be
    # rebuilt. Without this a design saved with real gear teeth reopens as a
    # faceted disc -- the same document rendering differently depending on
    # whether it had been through disk.
    try:
        from .detail import rehydrate_modelled_meshes

        rehydrate_modelled_meshes(assembly)
    except Exception:
        pass


def load_document(path: str | Path) -> AssemblyDocument:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    # content_sha256 is derived; recompute rather than trust the file.
    payload.pop("content_sha256", None)
    try:
        document = AssemblyDocument.model_validate(payload)
    except Exception as exc:
        explained = _explain_extra_fields(exc, Path(path))
        if explained:
            raise StaleRuntimeError(explained) from exc
        raise
    rehydrate_assembly_geometry(document.assembly, Path(path).parent)
    return document


def list_documents(workspace: str | Path = ".") -> list[Path]:
    root = design_root(workspace)
    return sorted(root.glob("*.json")) if root.is_dir() else []


def list_document_summaries(workspace: str | Path = ".") -> list[dict[str, Any]]:
    """Lightweight listing for Studio/MCP open pickers."""

    summaries: list[dict[str, Any]] = []
    for path in list_documents(workspace):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        assembly = payload.get("assembly") or {}
        instances = assembly.get("instances") or []
        mtime = path.stat().st_mtime
        summaries.append(
            {
                "document_id": payload.get("document_id") or path.stem,
                "name": assembly.get("name") or path.stem,
                "revision": int(payload.get("revision") or 1),
                "path": str(path),
                "instance_count": len(instances),
                "mtime": mtime,
                "mtime_utc": _dt.datetime.fromtimestamp(
                    mtime, tz=_dt.UTC
                ).isoformat(timespec="seconds"),
            }
        )
    return summaries


def diff(before: AssemblyDocument, after: AssemblyDocument) -> DocumentDiff:
    """Compare two revisions by instance and mate."""

    before_parts = {
        item.instance_id: item for item in before.assembly.instances
    }
    after_parts = {item.instance_id: item for item in after.assembly.instances}

    added = sorted(set(after_parts) - set(before_parts))
    removed = sorted(set(before_parts) - set(after_parts))
    changed: list[dict[str, Any]] = []
    for name in sorted(set(before_parts) & set(after_parts)):
        old, new = before_parts[name], after_parts[name]
        fields: list[str] = []
        if old.part.id != new.part.id:
            fields.append("part")
        elif old.part.model_dump(mode="json") != new.part.model_dump(
            mode="json"
        ):
            fields.append("geometry")
        if (old.world_transform is None) != (new.world_transform is None) or (
            old.world_transform is not None
            and new.world_transform is not None
            and old.world_transform.model_dump()
            != new.world_transform.model_dump()
        ):
            fields.append("placement")
        if fields:
            changed.append(
                {
                    "instance_id": name,
                    "fields": fields,
                    "before_part": old.part.id,
                    "after_part": new.part.id,
                }
            )

    before_mates = {_mate_key(item) for item in before.assembly.mates}
    after_mates = {_mate_key(item) for item in after.assembly.mates}

    return DocumentDiff(
        identical=(before.content_sha256 == after.content_sha256),
        added_instances=added,
        removed_instances=removed,
        changed_instances=changed,
        added_mates=sorted(after_mates - before_mates),
        removed_mates=sorted(before_mates - after_mates),
        before_sha256=before.content_sha256,
        after_sha256=after.content_sha256,
    )


__all__ = [
    "DESIGN_DIRNAME",
    "SCHEMA_VERSION",
    "AssemblyDocument",
    "DocumentDiff",
    "design_root",
    "diff",
    "list_document_summaries",
    "list_documents",
    "load_document",
    "new_document",
    "save_document",
]
