"""Projects: several design documents under one workspace umbrella.

An ``AssemblyDocument`` is still one design. A ``Project`` groups many of them
with roles (active, reference, module library), records which are open in the
IDE, and can compare two revisions side by side via ``document.diff``.

This does not invent a multi-tab renderer. It gives the agent and Studio a
typed project boundary so "one document per session" stops being the only
story.
"""

from __future__ import annotations

from ..harness_gate import gated

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .document import (
    DocumentDiff,
    design_root,
    diff,
    list_document_summaries,
    load_document,
    new_document,
    save_document,
)
from .editor import EditorError, EditSession

SCHEMA_VERSION = "1.0"
PROJECT_DIRNAME = Path("projects")
Role = Literal["active", "reference", "module", "scratch"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "blocked"]


class ProjectMember(BaseModel):
    """One design that belongs to a project."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    role: Role = "reference"
    notes: str = ""
    open: bool = False


class ProjectRevision(BaseModel):
    """An immutable project checkpoint tying design and simulator inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    revision_id: str
    document_id: str
    parent_revision_id: str | None = None
    scene_sha256: str
    design_sha256: str
    contract_sha256: str | None = None
    author: str = "unspecified"
    reason: str = ""
    created_utc: str
    status: Literal["draft", "verified", "blocked", "released"] = "draft"
    changed_requirements: list[str] = Field(default_factory=list)


class ProjectArtifact(BaseModel):
    """A content-addressed output attributable to one project job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str
    kind: str
    path: str | None = None
    content_sha256: str
    source_revision_id: str
    source_job_id: str | None = None
    fidelity: str = "declared"
    physical_validation: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectJob(BaseModel):
    """A reproducible compile, verify, simulate, or export operation."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    kind: str
    status: JobStatus = "queued"
    revision_id: str
    adapter_id: str | None = None
    seed: int | None = None
    input_sha256: str
    output_sha256: str | None = None
    started_utc: str | None = None
    finished_utc: str | None = None
    failure: dict[str, Any] | None = None
    artifact_ids: list[str] = Field(default_factory=list)


class Project(BaseModel):
    """A named collection of design documents."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    project_id: str
    name: str
    description: str = ""
    created_utc: str
    updated_utc: str
    active_document_id: str | None = None
    members: list[ProjectMember] = Field(default_factory=list)
    active_revision_id: str | None = None
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    revisions: list[ProjectRevision] = Field(default_factory=list)
    jobs: list[ProjectJob] = Field(default_factory=list)
    artifacts: list[ProjectArtifact] = Field(default_factory=list)

    @property
    def content_sha256(self) -> str:
        payload = {
            "project_id": self.project_id,
            "name": self.name,
            "description": self.description,
            "active_document_id": self.active_document_id,
            "members": [item.model_dump(mode="json") for item in self.members],
            "active_revision_id": self.active_revision_id,
            "requirements": self.requirements,
            "revisions": [item.model_dump(mode="json") for item in self.revisions],
            "jobs": [item.model_dump(mode="json") for item in self.jobs],
            "artifacts": [item.model_dump(mode="json") for item in self.artifacts],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()

    @gated("physical_agent.hardware.project.Project.member")
    def member(self, document_id: str) -> ProjectMember:
        for item in self.members:
            if item.document_id == document_id:
                return item
        raise KeyError(f"project {self.project_id!r} has no member {document_id!r}")

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = self.content_sha256
        return payload

    @gated("physical_agent.hardware.project.Project.revision")
    def revision(self, revision_id: str) -> ProjectRevision:
        for item in self.revisions:
            if item.revision_id == revision_id:
                return item
        raise KeyError(f"project {self.project_id!r} has no revision {revision_id!r}")

    @gated("physical_agent.hardware.project.Project.job")
    def job(self, job_id: str) -> ProjectJob:
        for item in self.jobs:
            if item.job_id == job_id:
                return item
        raise KeyError(f"project {self.project_id!r} has no job {job_id!r}")

    @gated("physical_agent.hardware.project.Project.artifact")
    def artifact(self, artifact_id: str) -> ProjectArtifact:
        for item in self.artifacts:
            if item.artifact_id == artifact_id:
                return item
        raise KeyError(f"project {self.project_id!r} has no artifact {artifact_id!r}")


class OpenDocument(BaseModel):
    """An in-memory editor bound to a project member."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    document_id: str
    role: Role
    session: EditSession
    dirty: bool = False


class ProjectSession:
    """Runtime state: one project, several open EditSessions, one active."""

    def __init__(self, project: Project, workspace: str | Path = ".") -> None:
        self.project = project
        self.workspace = Path(workspace)
        self.open_docs: dict[str, OpenDocument] = {}
        self._active: str | None = project.active_document_id

    @property
    def active_document_id(self) -> str | None:
        return self._active

    @property
    def active(self) -> OpenDocument | None:
        if self._active is None:
            return None
        return self.open_docs.get(self._active)

    @gated("physical_agent.hardware.project.ProjectSession.inspect")
    def inspect(self) -> dict[str, Any]:
        return {
            "ok": True,
            "project_id": self.project.project_id,
            "name": self.project.name,
            "description": self.project.description,
            "active_document_id": self._active,
            "active_revision_id": self.project.active_revision_id,
            "content_sha256": self.project.content_sha256,
            "requirements": list(self.project.requirements),
            "revisions": [item.model_dump(mode="json") for item in self.project.revisions],
            "jobs": [item.model_dump(mode="json") for item in self.project.jobs],
            "artifacts": [item.model_dump(mode="json") for item in self.project.artifacts],
            "members": [
                {
                    **item.model_dump(mode="json"),
                    "is_open": item.document_id in self.open_docs,
                    "is_active": item.document_id == self._active,
                    "dirty": (
                        self.open_docs[item.document_id].dirty
                        if item.document_id in self.open_docs
                        else False
                    ),
                }
                for item in self.project.members
            ],
            "open_document_ids": sorted(self.open_docs),
        }

    @gated("physical_agent.hardware.project.ProjectSession.add_member")
    def add_member(
        self,
        document_id: str,
        *,
        role: Role = "reference",
        notes: str = "",
        make_active: bool = False,
    ) -> None:
        if any(item.document_id == document_id for item in self.project.members):
            raise EditorError(f"document {document_id!r} is already in the project")
        path = design_root(self.workspace) / f"{document_id}.json"
        if not path.is_file():
            raise EditorError(f"design document not found: {path}")
        self.project.members.append(
            ProjectMember(document_id=document_id, role=role, notes=notes)
        )
        self._touch()
        if make_active:
            self.open(document_id, activate=True)

    @gated("physical_agent.hardware.project.ProjectSession.remove_member")
    def remove_member(self, document_id: str) -> None:
        self.project.members = [
            item for item in self.project.members if item.document_id != document_id
        ]
        self.open_docs.pop(document_id, None)
        if self._active == document_id:
            self._active = next(iter(self.open_docs), None)
            self.project.active_document_id = self._active
        self._touch()

    @gated("physical_agent.hardware.project.ProjectSession.open")
    def open(self, document_id: str, *, activate: bool = True) -> OpenDocument:
        member = self.project.member(document_id)
        if document_id not in self.open_docs:
            path = design_root(self.workspace) / f"{document_id}.json"
            document = load_document(path)
            session = EditSession(document.assembly)
            self.open_docs[document_id] = OpenDocument(
                document_id=document_id,
                role=member.role,
                session=session,
            )
            member.open = True
        if activate:
            self._active = document_id
            self.project.active_document_id = document_id
            for item in self.project.members:
                item.role = "active" if item.document_id == document_id else (
                    item.role if item.role != "active" else "reference"
                )
            self._touch()
        return self.open_docs[document_id]

    @gated("physical_agent.hardware.project.ProjectSession.close")
    def close(self, document_id: str) -> None:
        self.open_docs.pop(document_id, None)
        try:
            self.project.member(document_id).open = False
        except KeyError:
            pass
        if self._active == document_id:
            self._active = next(iter(self.open_docs), None)
            self.project.active_document_id = self._active
        self._touch()

    @gated("physical_agent.hardware.project.ProjectSession.switch")
    def switch(self, document_id: str) -> OpenDocument:
        return self.open(document_id, activate=True)

    @gated("physical_agent.hardware.project.ProjectSession.mark_dirty")
    def mark_dirty(self, document_id: str | None = None) -> None:
        target = document_id or self._active
        if target is None:
            raise EditorError("no active document")
        self.open_docs[target].dirty = True

    @gated("physical_agent.hardware.project.ProjectSession.save_active")
    def save_active(self, *, author: str = "project") -> dict[str, Any]:
        if self._active is None:
            raise EditorError("no active document")
        opened = self.open_docs[self._active]
        document = new_document(
            opened.session.assembly,
            document_id=self._active,
            author=author,
        )
        path = save_document(document, self.workspace)
        opened.dirty = False
        return {
            "ok": True,
            "document_id": document.document_id,
            "path": str(path),
            "content_sha256": document.content_sha256,
        }

    @gated("physical_agent.hardware.project.ProjectSession.record_revision")
    def record_revision(
        self,
        *,
        document_id: str | None = None,
        contract_sha256: str | None = None,
        author: str = "project",
        reason: str = "",
        status: Literal["draft", "verified", "blocked", "released"] = "draft",
    ) -> ProjectRevision:
        """Persist a revision checkpoint from the currently open design."""

        target_id = document_id or self._active
        if target_id is None or target_id not in self.open_docs:
            raise EditorError("an open active document is required for a revision")
        opened = self.open_docs[target_id]
        assembly = opened.session.assembly
        scene_sha256 = assembly.collision_mesh().content_sha256 if assembly.instances else hashlib.sha256(b"").hexdigest()
        design_sha256 = hashlib.sha256(
            json.dumps(
                assembly.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")
        ).hexdigest()
        parent = self.project.active_revision_id
        revision_id = "rev-" + hashlib.sha256(
            json.dumps(
                {
                    "project": self.project.project_id,
                    "document": target_id,
                    "parent": parent,
                    "scene": scene_sha256,
                    "design": design_sha256,
                    "contract": contract_sha256,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:20]
        revision = ProjectRevision(
            revision_id=revision_id,
            document_id=target_id,
            parent_revision_id=parent,
            scene_sha256=scene_sha256,
            design_sha256=design_sha256,
            contract_sha256=contract_sha256,
            author=author,
            reason=reason,
            created_utc=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
            status=status,
        )
        self.project.revisions.append(revision)
        self.project.active_revision_id = revision.revision_id
        self._touch()
        return revision

    @gated("physical_agent.hardware.project.ProjectSession.record_job")
    def record_job(
        self,
        *,
        kind: str,
        revision_id: str,
        input_sha256: str,
        adapter_id: str | None = None,
        seed: int | None = None,
        status: JobStatus = "queued",
        failure: dict[str, Any] | None = None,
        output_sha256: str | None = None,
        artifact_ids: list[str] | None = None,
    ) -> ProjectJob:
        """Record a deterministic job against an existing revision."""

        self.project.revision(revision_id)
        job_id = "job-" + hashlib.sha256(
            json.dumps(
                {
                    "revision": revision_id,
                    "kind": kind,
                    "input": input_sha256,
                    "seed": seed,
                    "adapter": adapter_id,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:20]
        now = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        job = ProjectJob(
            job_id=job_id,
            kind=kind,
            status=status,
            revision_id=revision_id,
            adapter_id=adapter_id,
            seed=seed,
            input_sha256=input_sha256,
            output_sha256=output_sha256,
            started_utc=now if status != "queued" else None,
            finished_utc=now if status in {"succeeded", "failed", "blocked"} else None,
            failure=failure,
            artifact_ids=list(artifact_ids or []),
        )
        self.project.jobs.append(job)
        self._touch()
        return job

    @gated("physical_agent.hardware.project.ProjectSession.record_artifact")
    def record_artifact(
        self,
        *,
        kind: str,
        content_sha256: str,
        revision_id: str,
        path: str | None = None,
        source_job_id: str | None = None,
        fidelity: str = "declared",
        physical_validation: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ProjectArtifact:
        self.project.revision(revision_id)
        artifact_id = "artifact-" + hashlib.sha256(
            f"{revision_id}:{kind}:{content_sha256}".encode("utf-8")
        ).hexdigest()[:20]
        artifact = ProjectArtifact(
            artifact_id=artifact_id,
            kind=kind,
            path=path,
            content_sha256=content_sha256,
            source_revision_id=revision_id,
            source_job_id=source_job_id,
            fidelity=fidelity,
            physical_validation=physical_validation,
            metadata=dict(metadata or {}),
        )
        self.project.artifacts.append(artifact)
        if source_job_id is not None:
            job = self.project.job(source_job_id)
            if artifact.artifact_id not in job.artifact_ids:
                job.artifact_ids.append(artifact.artifact_id)
        self._touch()
        return artifact

    @gated("physical_agent.hardware.project.ProjectSession.compare")
    def compare(
        self, before_id: str, after_id: str
    ) -> dict[str, Any]:
        before = load_document(design_root(self.workspace) / f"{before_id}.json")
        after = load_document(design_root(self.workspace) / f"{after_id}.json")
        result: DocumentDiff = diff(before, after)
        return {
            "ok": True,
            "before_id": before_id,
            "after_id": after_id,
            "diff": result.model_dump(mode="json"),
            "summary": result.summary(),
        }

    def available_designs(self) -> list[dict[str, Any]]:
        member_ids = {item.document_id for item in self.project.members}
        return [
            {**item, "in_project": item["document_id"] in member_ids}
            for item in list_document_summaries(self.workspace)
        ]

    def _touch(self) -> None:
        self.project.updated_utc = _dt.datetime.now(_dt.UTC).isoformat(
            timespec="seconds"
        )


def project_root(workspace: str | Path = ".") -> Path:
    return Path(workspace) / PROJECT_DIRNAME


@gated("physical_agent.hardware.project.new_project")
def new_project(
    project_id: str,
    name: str,
    *,
    description: str = "",
    members: list[ProjectMember] | None = None,
) -> Project:
    now = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    return Project(
        project_id=project_id,
        name=name,
        description=description,
        created_utc=now,
        updated_utc=now,
        members=list(members or []),
        active_document_id=(
            members[0].document_id if members else None
        ),
    )


@gated("physical_agent.hardware.project.save_project")
def save_project(project: Project, workspace: str | Path = ".") -> Path:
    root = project_root(workspace)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{project.project_id}.json"
    target.write_text(
        json.dumps(project.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def load_project(path: str | Path) -> Project:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload.pop("content_sha256", None)
    return Project.model_validate(payload)


def list_projects(workspace: str | Path = ".") -> list[dict[str, Any]]:
    root = project_root(workspace)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        try:
            project = load_project(path)
        except Exception:
            continue
        entries.append(
            {
                "project_id": project.project_id,
                "name": project.name,
                "member_count": len(project.members),
                "active_document_id": project.active_document_id,
                "path": str(path),
                "content_sha256": project.content_sha256,
            }
        )
    return entries


@gated("physical_agent.hardware.project.open_project_session")
def open_project_session(
    project_id: str, workspace: str | Path = "."
) -> ProjectSession:
    path = project_root(workspace) / f"{project_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"project not found: {path}")
    project = load_project(path)
    session = ProjectSession(project, workspace)
    if project.active_document_id:
        try:
            session.open(project.active_document_id, activate=True)
        except Exception:
            pass
    return session


__all__ = [
    "PROJECT_DIRNAME",
    "SCHEMA_VERSION",
    "OpenDocument",
    "Project",
    "ProjectArtifact",
    "ProjectJob",
    "ProjectMember",
    "ProjectRevision",
    "ProjectSession",
    "list_projects",
    "load_project",
    "new_project",
    "open_project_session",
    "project_root",
    "save_project",
]
