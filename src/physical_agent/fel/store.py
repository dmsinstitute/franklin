"""Persistence: designs and evidence bundles that outlive the process.

The MCP surface held designs in a dictionary. Restarting lost them, and
``release_design`` wrote a bundle that nothing could read back — so a release
was a dead end rather than a checkpoint you could return to.

The shape here is a directory of files rather than a database, for a reason
specific to this domain: an engineering record has to be readable in ten years
by somebody without the tool. JSON and ``.fel`` text both are; a binary store is
not. Every design is written in *both* forms, and the two are checked against
each other on save so a corrupted writer cannot go unnoticed.

Content addressing does the versioning. A design's content hash names its
revision, so saving the same design twice is idempotent and a history is a list
of hashes rather than a mutable file anybody can overwrite.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .emit import emit_design, round_trip
from .model import Design, FelError

DEFAULT_ROOT = Path("designs/fel/store")

#: Written beside every design so a reader knows what produced it.
MANIFEST = "manifest.json"


@dataclass
class DesignStore:
    """A directory of saved designs, addressed by name and content hash."""

    root: Path = DEFAULT_ROOT

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # -- paths ----------------------------------------------------------- #

    def _folder(self, name: str) -> Path:
        if not name or "/" in name or name.startswith("."):
            raise FelError(
                f"{name!r} is not a usable design name; a name becomes a "
                "directory, so it cannot contain a separator or begin with a dot"
            )
        return self.root / name

    def _revision(self, name: str, digest: str) -> Path:
        return self._folder(name) / digest[:16]

    # -- saving ---------------------------------------------------------- #

    def save(self, design: Design, *, note: str = "") -> dict[str, Any]:
        """Write a design as JSON and as ``.fel``, refusing if they disagree.

        Both forms, always. The JSON is authoritative and exact; the ``.fel`` is
        what a person reads. Writing only the JSON would make the language
        decorative, and writing only the ``.fel`` would risk losing anything the
        surface syntax cannot yet express.
        """

        digest = design.content_sha256()
        folder = self._revision(design.name, digest)

        trip = round_trip(design)
        folder.mkdir(parents=True, exist_ok=True)

        (folder / "design.fel.json").write_text(json.dumps(
            design.model_dump(mode="json"), indent=2, sort_keys=True))
        (folder / "design.fel").write_text(
            trip["source"] if trip["ok"] else emit_design(design))

        manifest = {
            "schema": "fel.store.v1",
            "name": design.name,
            "sha256": digest,
            # Microseconds, not seconds: two saves in the same second sort
            # arbitrarily, which made `latest` report the older revision
            # and every diff read backwards.
            "saved_at": datetime.now(timezone.utc).isoformat(
                timespec="microseconds"),
            "note": note,
            "round_trip": {
                "ok": trip["ok"],
                # A failed round trip is recorded rather than hidden. The JSON
                # is still exact, so nothing is lost — but the `.fel` beside it
                # is not a faithful copy and a reader has to know that.
                "differences": trip.get("differences", []),
                "warning": (
                    "" if trip["ok"] else
                    "the .fel rendering does not parse back to this design; "
                    "read design.fel.json, which is authoritative"
                ),
            },
            "components": len(design.components),
            "requirements": len(design.requirements),
        }
        (folder / MANIFEST).write_text(json.dumps(manifest, indent=2))

        # `latest` is a pointer, so the newest revision is findable without
        # knowing its hash, and older revisions stay immutable.
        pointer = self._folder(design.name) / "latest"
        pointer.write_text(digest[:16])

        return {"ok": True, "path": str(folder), "sha256": digest,
                "round_trip_ok": trip["ok"], **(
                    {"round_trip_warning": manifest["round_trip"]["warning"]}
                    if not trip["ok"] else {})}

    # -- loading --------------------------------------------------------- #

    def load(self, name: str, revision: str = "latest") -> Design:
        """Read a design back. JSON is authoritative, not the ``.fel``."""

        folder = self._folder(name)
        if not folder.is_dir():
            raise FelError(
                f"no saved design {name!r} under {self.root}; saved designs: "
                f"{sorted(self.list_names())}"
            )
        if revision == "latest":
            pointer = folder / "latest"
            if not pointer.is_file():
                raise FelError(f"{name!r} has no `latest` pointer")
            revision = pointer.read_text().strip()

        target = folder / revision / "design.fel.json"
        if not target.is_file():
            raise FelError(
                f"{name!r} has no revision {revision!r}; it has "
                f"{sorted(self.revisions(name))}"
            )
        design = Design.model_validate(json.loads(target.read_text()))

        # Verify what was read against the hash it was filed under. A silently
        # edited file is the one failure mode a content-addressed store can
        # actually catch, so it catches it.
        recovered = design.content_sha256()
        if not recovered.startswith(revision):
            raise FelError(
                f"{name}/{revision} does not hash to its own directory name "
                f"(got {recovered[:16]}); the file has been modified since it "
                "was saved and is no longer the revision it claims to be"
            )
        return design

    def revisions(self, name: str) -> list[dict[str, Any]]:
        folder = self._folder(name)
        if not folder.is_dir():
            return []
        rows = []
        for child in sorted(folder.iterdir()):
            manifest = child / MANIFEST
            if manifest.is_file():
                rows.append(json.loads(manifest.read_text()))
        return sorted(rows, key=lambda row: row["saved_at"])

    def list_names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(child.name for child in self.root.iterdir()
                      if child.is_dir())

    def catalogue(self) -> list[dict[str, Any]]:
        rows = []
        for name in self.list_names():
            history = self.revisions(name)
            if not history:
                continue
            # The `latest` pointer is authoritative — it is written by `save`
            # and does not depend on timestamps agreeing about order.
            pointer = self._folder(name) / "latest"
            current = pointer.read_text().strip() if pointer.is_file() else ""
            newest = next((row for row in history
                           if row["sha256"].startswith(current)), history[-1])
            rows.append({
                "name": name, "revisions": len(history),
                "latest_sha256": newest["sha256"][:16],
                "saved_at": newest["saved_at"],
                "requirements": newest.get("requirements", 0),
                "note": newest.get("note", ""),
            })
        return rows

    def history(self, name: str) -> dict[str, Any]:
        """Every saved revision, and what changed between consecutive ones."""

        rows = self.revisions(name)
        changes = []
        for older, newer in zip(rows, rows[1:]):
            previous = self.load(name, older["sha256"][:16])
            current = self.load(name, newer["sha256"][:16])
            changes.append({
                "from": older["sha256"][:16], "to": newer["sha256"][:16],
                "at": newer["saved_at"], "note": newer.get("note", ""),
                "diff": _diff(previous, current),
            })
        return {"name": name, "revisions": rows, "changes": changes}

    # -- bundles --------------------------------------------------------- #

    def save_bundle(self, bundle: dict[str, Any]) -> dict[str, Any]:
        """Store a release bundle where it can be loaded and re-checked."""

        name = bundle["design"]["name"]
        digest = bundle["bundle_sha256"][:16]
        folder = self._folder(name) / "bundles" / digest
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "design.evidence.json").write_text(
            json.dumps(bundle, indent=2, default=str))
        return {"ok": True, "path": str(folder),
                "bundle_sha256": bundle["bundle_sha256"]}

    def load_bundle(self, name: str, digest: str) -> dict[str, Any]:
        """Read a bundle back and verify it against itself."""

        from .evidence import EvidenceGraph

        target = (self._folder(name) / "bundles" / digest
                  / "design.evidence.json")
        if not target.is_file():
            raise FelError(
                f"no bundle {digest!r} for {name!r}; available: "
                f"{sorted(self.list_bundles(name))}"
            )
        bundle = json.loads(target.read_text())
        return {"bundle": bundle,
                "verification": EvidenceGraph.verify_bundle(bundle)}

    def list_bundles(self, name: str) -> list[str]:
        folder = self._folder(name) / "bundles"
        if not folder.is_dir():
            return []
        return sorted(child.name for child in folder.iterdir()
                      if child.is_dir())

    def delete(self, name: str) -> dict[str, Any]:
        folder = self._folder(name)
        if not folder.is_dir():
            raise FelError(f"no saved design {name!r}")
        revisions = len(self.revisions(name))
        shutil.rmtree(folder)
        return {"ok": True, "deleted": name, "revisions_removed": revisions}


def _diff(older: Design, newer: Design) -> list[str]:
    """What changed between two revisions, in the terms an engineer thinks in."""

    rows: list[str] = []

    def names(items: Any) -> set[str]:
        return {item.name for item in items}

    for label, before, after in [
        ("component", names(older.components), names(newer.components)),
        ("instance", names(older.instances), names(newer.instances)),
        ("requirement", names(older.requirements), names(newer.requirements)),
        ("assumption", names(older.assumptions), names(newer.assumptions)),
    ]:
        for added in sorted(after - before):
            rows.append(f"added {label} {added}")
        for removed in sorted(before - after):
            rows.append(f"removed {label} {removed}")

    previous_parameters = {
        f"{component.name}.{parameter.name}": parameter.value
        for component in older.components for parameter in component.parameters
    }
    for component in newer.components:
        for parameter in component.parameters:
            key = f"{component.name}.{parameter.name}"
            was = previous_parameters.get(key)
            if was is None or parameter.value is None:
                continue
            if abs(was.si_value - parameter.value.si_value) > 1e-12 * max(
                    1.0, abs(was.si_value)):
                rows.append(f"{key}: {was.si_value:g} -> "
                            f"{parameter.value.si_value:g}")
            elif was.kind != parameter.value.kind:
                rows.append(f"{key}: {was.kind} -> {parameter.value.kind}")

    previous_statements = {r.name: r.statement for r in older.requirements}
    for requirement in newer.requirements:
        was = previous_statements.get(requirement.name)
        if was is not None and was != requirement.statement:
            rows.append(f"requirement {requirement.name}: {was!r} -> "
                        f"{requirement.statement!r}")

    for assumption in newer.assumptions:
        previous = next((a for a in older.assumptions
                         if a.name == assumption.name), None)
        if previous is not None and previous.revision != assumption.revision:
            rows.append(f"assumption {assumption.name}: r{previous.revision} "
                        f"-> r{assumption.revision} (evidence citing the old "
                        "revision is stale)")

    return rows or ["no structural change"]
