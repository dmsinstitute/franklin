"""Stateful design sessions for MCP (and any other transport).

Mirrors ``task.agent_session``: the transport stays thin, mutations go through
``EditSession``, and every agent call can be recorded and replayed. A design
session holds one editable assembly, can start from a sample or document, run
the same verifiers Studio uses, and persist both the design and the transcript.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .document import (
    load_document,
    new_document,
    save_document,
)
from .editor import EditorError, EditSession
from .mjcf import check_assembly_collisions
from .solids import Transform


class DesignToolCall(BaseModel):
    """One recorded design-tool action, replayable without the agent."""

    model_config = ConfigDict(extra="forbid")

    index: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    error: str | None = None
    scene_sha256: str | None = None
    design_sha256: str | None = None
    revision: int | None = None


class DesignTranscript(BaseModel):
    """A complete design-edit episode."""

    model_config = ConfigDict(extra="forbid")

    _DERIVED_KEYS: ClassVar[frozenset[str]] = frozenset({"transcript_sha256"})

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: item for key, item in value.items() if key not in cls._DERIVED_KEYS}
        return value

    schema_version: str = "1.0"
    session_id: str
    recorded_by: str = "unspecified"
    sample: str | None = None
    source_path: str | None = None
    document_id: str | None = None
    initial_scene_sha256: str = ""
    final_scene_sha256: str = ""
    initial_design_sha256: str = ""
    final_design_sha256: str = ""
    #: Why the recorded *scene* hashes were rewritten, when they ever are.
    #: Design digests move whenever evidence is added and are re-recorded
    #: freely; a scene hash moving means the geometry changed, which is either
    #: a regression or a correction, and the two are indistinguishable without
    #: a stated reason. ``scripts/rerecord_design_episode_digests.py`` refuses
    #: to touch a scene hash unless given one, and writes it here beside the
    #: hashes it explains.
    scene_rerecord_reason: str = ""
    #: Set when an episode can no longer replay and cannot be faithfully
    #: repaired — a stale fixture, not a regression in the code under test.
    #: The replay test skips these and prints the reason rather than reporting
    #: a failure that no change to Franklin could fix. Anything without a
    #: reason still fails loudly, so this cannot be used to silence a real
    #: regression: it takes an explicit, written justification per episode.
    retired_reason: str = ""
    calls: list[DesignToolCall] = Field(default_factory=list)

    @property
    def transcript_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["transcript_sha256"] = self.transcript_sha256
        return payload


class DesignSession:
    """One mutable design bound to a workspace for save/load."""

    def __init__(
        self,
        session_id: str,
        workspace: str | Path,
        editor: EditSession | None = None,
        *,
        document_id: str | None = None,
        sample: str | None = None,
        source_path: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.workspace = Path(workspace)
        self.editor = editor or EditSession()
        self.document_id = document_id
        self.sample = sample
        self.source_path = source_path
        self.project_id: str | None = None
        self.calls: list[DesignToolCall] = []
        self.initial_scene_sha256 = self.scene_sha256()
        self.initial_design_sha256 = self.design_sha256()
        #: Joint builds from ``add_revolute_joint`` — needed so ``add_motor_drive``
        #: can find the output shaft without the agent re-deriving the stack.
        self.library_joints: dict[str, Any] = {}
        #: Last free-base motion/balance snapshot for ``judge_free_base``.
        self.last_free_base: dict[str, Any] | None = None
        self.last_contact_schedule: dict[str, Any] | None = None

    def _record(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        ok: bool,
        error: str | None = None,
    ) -> None:
        self.calls.append(
            DesignToolCall(
                index=len(self.calls),
                tool=tool,
                arguments=arguments,
                ok=ok,
                error=error,
                scene_sha256=self.scene_sha256() if ok else None,
                design_sha256=self.design_sha256() if ok else None,
                revision=self.editor.revision if ok else None,
            )
        )

    def _tracked(
        self,
        tool: str,
        arguments: dict[str, Any],
        action: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            result = action()
        except Exception as exc:
            self._record(tool, arguments, ok=False, error=str(exc))
            raise
        self._record(tool, arguments, ok=True)
        if isinstance(result, dict):
            result.setdefault("session_id", self.session_id)
            result.setdefault("revision", self.editor.revision)
            result.setdefault("can_undo", self.editor.can_undo)
            result.setdefault("can_redo", self.editor.can_redo)
            result.setdefault("scene_sha256", self.scene_sha256())
            result.setdefault("design_sha256", self.design_sha256())
        return result

    @property
    def assembly(self) -> Assembly:
        """The live assembly this session edits.

        ``editor`` is replaced wholesale by ``load_document`` and by every
        compiler that swaps the assembly, so callers must never cache the
        editor's assembly. Reading through the session is what makes
        ``verify_design`` work on a document-loaded session as well as on one
        built up by hand.
        """

        return self.editor.assembly

    @gated("physical_agent.hardware.design_session.DesignSession.design_sha256")
    def design_sha256(self) -> str:
        """Hash the complete assembly state, including non-geometric evidence."""

        payload = self.editor.assembly.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()

    def scene_sha256(self) -> str:
        """Hash of collision-proxy geometry (solids), not display BREP.

        Display meshes are for the viewport. Digests and episode replay must
        stay stable when a kernel tessellation is attached or changes.

        Memoised on ``(asset_epoch, revision)``, because ``_tracked`` calls this
        on every session operation and it meshes every solid in the assembly:
        32 s on a 28-instance quadcopter, uncached, twice per call. Building a
        90-instance machine spent almost all of its time re-hashing geometry
        that had not changed.

        The key is the editor's own revision counter, which ``_touch`` bumps on
        every mutation including undo and redo, paired with the per-session
        ``asset_epoch``. That pairing is not belt-and-braces: the comment on
        ``asset_epoch`` records a live bug where revision alone, restarting at
        zero each server start, served one design's cached geometry to a
        different design at the same revision — silently, and for any part.
        A cache keyed on a counter that restarts is the same bug again.
        """

        if not self.editor.assembly.instances:
            return hashlib.sha256(b"").hexdigest()
        key = (self.editor.asset_epoch, self.editor.revision)
        cached = getattr(self, "_scene_digest", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        digest = self.editor.assembly.collision_mesh().content_sha256
        self._scene_digest = (key, digest)
        return digest

    @gated("physical_agent.hardware.design_session.DesignSession.part_state")
    def part_state(self, instance_id: str) -> dict[str, Any]:
        """The exact placement of one instance, to full float precision."""

        instance = self.editor._instance(instance_id)
        world = self.editor.assembly.solve()[instance_id]
        mesh = instance.part.mesh().transformed(world)
        low, high = mesh.bounds()
        mate = next(
            (item for item in self.editor.assembly.mates if item.child == instance_id),
            None,
        )
        return {
            "ok": True,
            "session_id": self.session_id,
            "instance_id": instance_id,
            "part_id": instance.part.id,
            "part_name": instance.part.name,
            "standard": instance.part.standard,
            "material": instance.part.material,
            "position_m": list(world.position_m),
            "rotation_euler_xyz_rad": list(world.rotation_euler_xyz_rad),
            "rotation_deg": [math.degrees(value) for value in world.rotation_euler_xyz_rad],
            "bounds_m": {"minimum": list(low), "maximum": list(high)},
            "ports": [item.id for item in instance.part.ports],
            "driven_by_mate": (None if mate is None else f"{mate.parent}.{mate.parent_port}"),
            "scene_sha256": self.scene_sha256(),
        }

    @gated("physical_agent.hardware.design_session.DesignSession.add_catalogue_part")
    def add_catalogue_part(
        self,
        builder: str,
        parameters: dict[str, Any] | None = None,
        *,
        instance_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Place a standard part from the catalogue into the design."""

        args = {
            "builder": builder,
            "parameters": parameters or {},
            "instance_id": instance_id,
            "position_m": list(position_m),
            "rotation_deg": list(rotation_deg),
        }

        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            name = self.editor.add(
                builder,
                parameters or {},
                instance_id=instance_id,
                position_m=position_m,
                rotation_deg=rotation_deg,
            )
            state = self.part_state(name)
            return {
                **state,
                "builder": builder,
                "scene_sha256_before": before,
                "scene_changed": state["scene_sha256"] != before,
            }

        return self._tracked("add_part", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.inspect")
    def inspect(self) -> dict[str, Any]:
        if not self.editor.assembly.instances:
            placements: dict[str, Transform] = {}
        else:
            placements = self.editor.assembly.solve()
        instances = []
        for item in self.editor.assembly.instances:
            world = placements[item.instance_id]
            mate = next(
                (entry for entry in self.editor.assembly.mates if entry.child == item.instance_id),
                None,
            )
            instances.append(
                {
                    "instance_id": item.instance_id,
                    "part_id": item.part.id,
                    "category": item.part.category,
                    "standard": item.part.standard,
                    "source_path": item.part.parameters.get("source_path"),
                    "source_sha256": item.part.parameters.get("source_sha256"),
                    "display_status": item.part.parameters.get(
                        "display_status",
                        "tessellated" if item.part.display_mesh is not None else "aabb",
                    ),
                    "display_triangle_count": (
                        item.part.display_mesh.triangle_count
                        if item.part.display_mesh is not None
                        else sum(solid.mesh().triangle_count for solid in item.part.solids)
                    ),
                    "ports": [port.id for port in item.part.ports],
                    "driven_by_mate": (
                        None if mate is None else f"{mate.parent}.{mate.parent_port}"
                    ),
                    "position_m": list(world.position_m),
                    "rotation_euler_xyz_rad": list(world.rotation_euler_xyz_rad),
                    "rotation_deg": [math.degrees(value) for value in world.rotation_euler_xyz_rad],
                }
            )
        return {
            "ok": True,
            "session_id": self.session_id,
            "document_id": self.document_id,
            "project_id": self.project_id,
            "sample": self.sample,
            "source_path": self.source_path,
            "name": self.editor.assembly.name,
            "revision": self.editor.revision,
            "can_undo": self.editor.can_undo,
            "can_redo": self.editor.can_redo,
            "instance_count": len(instances),
            "mate_count": len(self.editor.assembly.mates),
            "constraint_count": len(self.editor.assembly.constraint_records),
            "mates": [
                {
                    "child": item.child,
                    "child_port": item.child_port,
                    "parent": item.parent,
                    "parent_port": item.parent_port,
                }
                for item in self.editor.assembly.mates
            ],
            "constraints": list(self.editor.assembly.constraint_records),
            "instances": instances,
            "parts_list": self.editor.assembly.rollup(),
            "scene_sha256": self.scene_sha256(),
            "call_count": len(self.calls),
        }

    @gated("physical_agent.hardware.design_session.DesignSession.compile_articulated_structure")
    def compile_articulated_structure(
        self,
        specification: dict[str, Any] | None = None,
        *,
        specification_path: str | None = None,
        carry_authored_evidence: bool = True,
    ) -> dict[str, Any]:
        """Replace this session with a validated agent-supplied link graph.

        Compilation happens against a temporary assembly. A malformed graph
        cannot leave half a mechanism in the live design.

        A structure spec is large, so it can be given as ``specification_path``
        pointing at a JSON file instead of inline. Authored evidence —
        requirements, nets, homing, torques, loads — survives the replacement.
        """

        from .specs import (
            capture_authored_records,
            load_specification,
            restore_authored_records,
        )

        resolved = load_specification(specification, specification_path)
        args = {
            "specification": resolved,
            "carry_authored_evidence": carry_authored_evidence,
        }

        def _run() -> dict[str, Any]:
            from .articulated_structure import compile_articulated_structure

            before = self.scene_sha256()
            carried = (
                capture_authored_records(self.editor.assembly)
                if carry_authored_evidence
                else {}
            )
            assembly, report = compile_articulated_structure(resolved)
            restoration = (
                restore_authored_records(assembly, carried) if carried else None
            )
            if restoration is not None:
                report = {**report, "authored_evidence": restoration}
            self.editor.replace_assembly(assembly)
            self.sample = None
            self.source_path = None
            after = self.scene_sha256()
            return {
                **report,
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
                "atomic": True,
            }

        return self._tracked("compile_articulated_structure", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.compile_actuation_program")
    def compile_actuation_program(
        self,
        specification: dict[str, Any] | None = None,
        *,
        specification_path: str | None = None,
    ) -> dict[str, Any]:
        """Compile a validated, agent-supplied actuation graph atomically.

        The link graph remains unchanged. The compiled drives and their source
        evidence are part of the undoable assembly state and replay transcript.

        ``specification_path`` reads the program from a JSON file instead of
        taking it inline.
        """

        from .specs import load_specification

        resolved = load_specification(specification, specification_path)
        args = {"specification": resolved}

        def _run() -> dict[str, Any]:
            from .actuation_program import compile_actuation_program

            previous = self.editor.assembly.parameter_records.get("actuation_program", {}).get(
                "compiled_sha256"
            )
            assembly, report = compile_actuation_program(self.editor.assembly, resolved)
            self.editor.replace_assembly(assembly)
            return {
                **report,
                "compiled_sha256_before": previous,
                "actuation_changed": previous != report["compiled_sha256"],
                "atomic": True,
            }

        return self._tracked("compile_actuation_program", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.compile_codesign")
    def compile_codesign(
        self,
        specification: dict[str, Any] | None = None,
        *,
        specification_path: str | None = None,
        carry_authored_evidence: bool = True,
    ) -> dict[str, Any]:
        """Compile morphology, structure, drives, tendons, and checks atomically.

        The compiled design replaces the session's assembly, because a co-design
        program describes a whole machine. What it no longer takes with it is
        the author's own evidence — requirements, nets, homing, fastener
        torques, structural loads and waivers survive the swap, so iterating a
        morphology does not mean re-declaring every contract afterwards.
        """

        from .specs import (
            capture_authored_records,
            load_specification,
            restore_authored_records,
        )

        resolved = load_specification(specification, specification_path)
        args = {
            "specification": resolved,
            "carry_authored_evidence": carry_authored_evidence,
        }

        def _run() -> dict[str, Any]:
            from .codesign import compile_codesign

            before = self.scene_sha256()
            carried = (
                capture_authored_records(self.editor.assembly)
                if carry_authored_evidence
                else {}
            )
            assembly, report = compile_codesign(resolved)
            restoration = (
                restore_authored_records(assembly, carried) if carried else None
            )
            self.editor.replace_assembly(assembly)
            self.sample = None
            self.source_path = None
            after = self.scene_sha256()
            return {
                **report.as_dict(),
                "scene_sha256_before": before,
                "scene_sha256": after,
                "scene_changed": after != before,
                "atomic": True,
                "authored_evidence": restoration
                or {
                    "restored": [],
                    "note": "carry_authored_evidence was off; the session's own "
                    "declarations were not carried across",
                },
            }

        return self._tracked("compile_codesign", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.import_geometry")
    def import_geometry(
        self,
        path: str,
        *,
        instance_id: str | None = None,
        part_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        args = {
            "path": path,
            "instance_id": instance_id,
            "part_id": part_id,
            "position_m": list(position_m),
            "rotation_deg": list(rotation_deg),
        }

        def _run() -> dict[str, Any]:
            name = self.editor.import_geometry(
                path,
                instance_id=instance_id,
                part_id=part_id,
                position_m=position_m,
                rotation_deg=rotation_deg,
            )
            part = self.editor._instance(name).part
            return {
                "ok": True,
                "session_id": self.session_id,
                "instance_id": name,
                "part_id": part.id,
                "source_path": part.parameters.get("source_path"),
                "source_sha256": part.parameters.get("source_sha256"),
                "backend": part.parameters.get("backend"),
                "size_m": list(part.solids[0].size_m) if part.solids else None,
            }

        return self._tracked("import_geometry", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.place_instance")
    def place_instance(
        self,
        instance_id: str,
        *,
        position_m: tuple[float, float, float] | None = None,
        rotation_deg: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        args = {
            "instance_id": instance_id,
            "position_m": None if position_m is None else list(position_m),
            "rotation_deg": None if rotation_deg is None else list(rotation_deg),
        }

        def _run() -> dict[str, Any]:
            before = self.part_state(instance_id)
            self.editor.place(
                instance_id,
                position_m=position_m,
                rotation_deg=rotation_deg,
            )
            after = self.part_state(instance_id)
            return {
                **after,
                "position_m_before": before["position_m"],
                "rotation_deg_before": before["rotation_deg"],
                "scene_sha256_before": before["scene_sha256"],
                "scene_changed": after["scene_sha256"] != before["scene_sha256"],
                "displacement_m": [
                    round(a - b, 12)
                    for a, b in zip(after["position_m"], before["position_m"], strict=True)
                ],
            }

        return self._tracked("place_instance", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.mate")
    def mate(
        self,
        child: str,
        child_port: str,
        parent: str,
        parent_port: str,
        *,
        offset_m: float = 0.0,
        roll_deg: float = 0.0,
        slide_m: tuple[float, float] = (0.0, 0.0),
        joint: str = "fixed",
        joint_axis: str = "z",
        limits: tuple[float, float] = (0.0, 0.0),
        role: str = "tree",
    ) -> dict[str, Any]:
        # The joint has to be in the recorded arguments as well as applied, or
        # replaying a transcript rebuilds the machine as a weld.
        args = {
            "child": child,
            "child_port": child_port,
            "parent": parent,
            "parent_port": parent_port,
            "offset_m": offset_m,
            "roll_deg": roll_deg,
            "slide_m": [float(slide_m[0]), float(slide_m[1])],
            "joint": joint,
            "joint_axis": joint_axis,
            "limits": [float(limits[0]), float(limits[1])],
            "role": role,
        }

        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            self.editor.mate(
                child,
                child_port,
                parent,
                parent_port,
                offset_m=offset_m,
                roll_deg=roll_deg,
                slide_m=(float(slide_m[0]), float(slide_m[1])),
                joint=joint,
                joint_axis=joint_axis,
                limits=(float(limits[0]), float(limits[1])),
                role=role,
            )
            state = self.part_state(child)
            return {
                **state,
                "parent": parent,
                "parent_port": parent_port,
                "child_port": child_port,
                "joint": joint,
                "joint_axis": joint_axis if joint != "fixed" else None,
                "limits": ([float(limits[0]), float(limits[1])] if joint != "fixed" else None),
                "slide_m": [float(slide_m[0]), float(slide_m[1])],
                "scene_sha256_before": before,
                "scene_changed": state["scene_sha256"] != before,
            }

        return self._tracked("mate_parts", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.declare_drive")
    def declare_drive(
        self,
        joint: str,
        motor: str,
        *,
        transmission: str = "ball_screw",
        lead_m: float = 0.004,
        pulley_pitch_diameter_m: float = 0.0,
        ratio: float = 1.0,
        efficiency: float = 0.9,
        coulomb_friction: float = 0.0,
        viscous_friction: float = 0.0,
        acceleration: float = 0.0,
        duty_cycle: float = 1.0,
        speed_derating: float = 1.0,
        torque_speed_curve: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Record which motor drives which joint (and through what)."""

        from .robotics import Drive, add_drive

        args = {
            "joint": joint,
            "motor": motor,
            "transmission": transmission,
            "lead_m": lead_m,
            "pulley_pitch_diameter_m": pulley_pitch_diameter_m,
            "ratio": ratio,
            "efficiency": efficiency,
            "coulomb_friction": coulomb_friction,
            "viscous_friction": viscous_friction,
            "acceleration": acceleration,
            "duty_cycle": duty_cycle,
            "speed_derating": speed_derating,
            "torque_speed_curve": list(torque_speed_curve or []),
        }

        def _run() -> dict[str, Any]:
            add_drive(
                self.editor.assembly,
                Drive(
                    joint=joint,
                    motor=motor,
                    transmission=transmission,
                    lead_m=lead_m,
                    pulley_pitch_diameter_m=pulley_pitch_diameter_m,
                    ratio=ratio,
                    efficiency=efficiency,
                    coulomb_friction=coulomb_friction,
                    viscous_friction=viscous_friction,
                    acceleration=acceleration,
                    duty_cycle=duty_cycle,
                    speed_derating=speed_derating,
                    torque_speed_curve=list(torque_speed_curve or []),
                ),
            )
            return {
                "ok": True,
                "joint": joint,
                "motor": motor,
                "transmission": transmission,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("declare_drive", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_revolute_joint")
    def add_revolute_joint(
        self,
        name: str,
        parent: str,
        *,
        parent_port: str | None = None,
        designation: str = "6001-2RS",
        limits: tuple[float, float] = (-3.0, 3.0),
        intent: str = "stack",
        housing_offset_m: float = 0.0,
        roll_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Library compound: housing + bearing + shaft as one revolute joint."""

        from .joints import add_revolute_joint as _add

        args = {
            "name": name,
            "parent": parent,
            "parent_port": parent_port,
            "designation": designation,
            "limits": list(limits),
            "intent": intent,
            "housing_offset_m": housing_offset_m,
            "roll_deg": roll_deg,
        }

        def _run() -> dict[str, Any]:
            build = _add(
                self.editor,
                name=name,
                parent=parent,
                parent_port=parent_port,
                designation=designation,
                limits=limits,
                intent=intent,
                housing_offset_m=housing_offset_m,
                roll_deg=roll_deg,
            )
            self.library_joints[build.name] = build
            payload = build.model_dump(mode="json")
            payload["ok"] = build.built
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_revolute_joint", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.attach_to_joint")
    def attach_to_joint(
        self,
        joint_name: str,
        child: str,
        *,
        child_port: str = "pivot_a",
        extra_offset_m: float = 0.0,
    ) -> dict[str, Any]:
        """Mate a link onto a library joint's output shaft."""

        from .joints import attach_to_joint as _attach

        args = {
            "joint_name": joint_name,
            "child": child,
            "child_port": child_port,
            "extra_offset_m": extra_offset_m,
        }

        def _run() -> dict[str, Any]:
            build = self.library_joints.get(joint_name)
            if build is None:
                return {
                    "ok": False,
                    "error": (f"no library joint {joint_name!r}; call add_revolute_joint first"),
                }
            result = _attach(
                self.editor,
                build,
                child,
                child_port=child_port,
                extra_offset_m=extra_offset_m,
            )
            return {
                "ok": bool(result.passed),
                "joint_name": joint_name,
                "child": child,
                "passed": bool(result.passed),
                "failure": result.failure,
                "problems": [
                    {"code": item.code, "detail": item.detail} for item in (result.problems or [])
                ],
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("attach_to_joint", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_motor_drive")
    def add_motor_drive(
        self,
        joint_name: str,
        *,
        frame: str = "NEMA17",
        ratio: float = 1.0,
        required_nm: float = 0.0,
        name: str | None = None,
        mount_on: str | None = None,
        mount_port: str | None = None,
        profile: str = "2020",
    ) -> dict[str, Any]:
        """Library compound: size/mount a motor onto a revolute joint."""

        from .drivetrain import add_motor_drive as _add

        args = {
            "joint_name": joint_name,
            "frame": frame,
            "ratio": ratio,
            "required_nm": required_nm,
            "name": name,
            "mount_on": mount_on,
            "mount_port": mount_port,
            "profile": profile,
        }

        def _run() -> dict[str, Any]:
            build = self.library_joints.get(joint_name)
            if build is None:
                return {
                    "ok": False,
                    "error": (f"no library joint {joint_name!r}; call add_revolute_joint first"),
                }
            drive = _add(
                self.editor,
                build,
                frame=frame,
                ratio=ratio,
                required_nm=required_nm,
                name=name,
                mount_on=mount_on,
                mount_port=mount_port,
                profile=profile,
            )
            payload = drive.as_dict()
            payload["ok"] = drive.built
            payload["joint_name"] = joint_name
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_motor_drive", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_motor_mount")
    def add_motor_mount(
        self,
        parent: str,
        *,
        frame: str = "NEMA17",
        name: str | None = None,
        parent_port: str | None = None,
        profile: str = "2020",
        slide_m: tuple[float, float] = (0.0, 0.0),
    ) -> dict[str, Any]:
        """Library compound: NEMA mount plate + stepper on structure."""

        from .drivetrain import add_motor_mount as _add

        args = {
            "parent": parent,
            "frame": frame,
            "name": name,
            "parent_port": parent_port,
            "profile": profile,
            "slide_m": list(slide_m),
        }

        def _run() -> dict[str, Any]:
            build = _add(
                self.editor,
                parent,
                frame=frame,
                name=name,
                parent_port=parent_port,
                profile=profile,
                slide_m=slide_m,
            )
            payload = build.as_dict()
            payload["ok"] = build.built
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_motor_mount", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_linear_axis")
    def add_linear_axis(
        self,
        *,
        travel_m: float = 0.30,
        rail_series: str = "MGN12",
        name: str = "axis",
        wired: bool = False,
    ) -> dict[str, Any]:
        """Library compound: screw-driven linear axis with BOM completeness."""

        from .axes import add_linear_axis as _add

        args = {
            "travel_m": travel_m,
            "rail_series": rail_series,
            "name": name,
            "wired": wired,
        }

        def _run() -> dict[str, Any]:
            build = _add(
                self.editor,
                travel_m=travel_m,
                rail_series=rail_series,
                name=name,
                wired=wired,
            )
            payload = build.as_dict()
            payload["ok"] = build.built
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_linear_axis", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.design_aerial_vehicle")
    def design_aerial_vehicle(
        self,
        *,
        payload_kg: float = 0.5,
        endurance_min: float = 10.0,
        wind_m_s: float = 8.0,
        rotor_count: int = 4,
        minimum_thrust_to_weight: float = 2.0,
        target_altitude_m: float = 2.0,
        seed: int = 42,
        flight_duration_s: float = 12.0,
        gust_m_s: float = 0.8,
        battery_part_number: str | None = None,
        motor_part_number: str | None = None,
        esc_part_number: str | None = None,
        propeller_part_number: str | None = None,
        include_flight_test: bool = False,
    ) -> dict[str, Any]:
        """Size a grounded multirotor and replace the session assembly.

        Studio recipes skip the seeded 6-DoF flight test (``include_flight_test``
        false) so Propose stays a kit compile. The campaign
        ``aerial_quadcopter_provisional`` still runs wind + flight. Never
        airworthy; ``physical_validation`` stays false.
        """

        from .aerial import AerialRequirement, build_aerial_assembly, design_multirotor

        args = {
            "payload_kg": payload_kg,
            "endurance_min": endurance_min,
            "wind_m_s": wind_m_s,
            "rotor_count": rotor_count,
            "minimum_thrust_to_weight": minimum_thrust_to_weight,
            "target_altitude_m": target_altitude_m,
            "seed": seed,
            "flight_duration_s": flight_duration_s,
            "gust_m_s": gust_m_s,
            "battery_part_number": battery_part_number,
            "motor_part_number": motor_part_number,
            "esc_part_number": esc_part_number,
            "propeller_part_number": propeller_part_number,
            "include_flight_test": include_flight_test,
        }

        def _run() -> dict[str, Any]:
            requirement = AerialRequirement(
                payload_kg=payload_kg,
                endurance_s=endurance_min * 60.0,
                max_wind_speed_m_s=wind_m_s,
                rotor_count=rotor_count,  # type: ignore[arg-type]
                minimum_thrust_to_weight=minimum_thrust_to_weight,
                target_altitude_m=target_altitude_m,
                battery_part_number=battery_part_number,
                motor_part_number=motor_part_number,
                esc_part_number=esc_part_number,
                propeller_part_number=propeller_part_number,
            )
            design = design_multirotor(requirement, workspace=self.workspace)
            sizing = design.report
            assembly = build_aerial_assembly(sizing)
            before = self.scene_sha256()
            self.editor.replace_assembly(assembly)
            self.sample = None
            self.source_path = None
            payload: dict[str, Any] = {
                "ok": design.status == "pass",
                "status": design.status,
                "evaluated_candidates": design.evaluated_candidates,
                "passing_candidates": design.passing_candidates,
                "takeoff_mass_kg": sizing.mass.takeoff_mass_kg,
                "thrust_to_weight": sizing.thrust_to_weight,
                "battery": sizing.selection.battery.part_number,
                "motor": sizing.selection.motor.part_number,
                "esc": sizing.selection.esc.part_number,
                "propeller": sizing.selection.propeller.part_number,
                "scene_sha256_before": before,
                "scene_changed": self.scene_sha256() != before,
                "fidelity": "estimated",
                "physical_validation": False,
                "note": (
                    "Grounded catalogue sizing + assembly. Provisional / "
                    "estimated only — not airworthy and not physically validated."
                ),
            }
            if include_flight_test:
                from physical_agent.sim.aerial import (
                    FlightScenario,
                    analytical_wind_tunnel,
                    simulate_multirotor_6dof,
                )

                tunnel = analytical_wind_tunnel(sizing)
                flight = simulate_multirotor_6dof(
                    sizing,
                    scenario=FlightScenario(
                        duration_s=flight_duration_s,
                        target_altitude_m=target_altitude_m,
                        mean_wind_m_s=(wind_m_s, 0.0, 0.0),
                        gust_standard_deviation_m_s=gust_m_s,
                        seed=seed,
                    ),
                )
                flight_payload = flight.as_dict()
                flight_payload.pop("trace", None)
                payload["wind_tunnel_passed"] = tunnel.passed
                payload["flight_passed"] = flight.passed
                payload["flight"] = flight_payload
                payload["ok"] = bool(
                    payload["ok"] and tunnel.passed and flight.passed
                )
            return payload

        return self._tracked("design_aerial_vehicle", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.design_brain_interface")
    def design_brain_interface(
        self,
        *,
        wearable_required: bool = True,
        max_cost_usd: float | None = None,
        max_envelope_m3: float | None = None,
        allow_hemodynamic_proxy: bool = True,
        allow_hybrids: bool = True,
        skin_contact_allowed: bool = True,
        weight_spatial: float = 0.30,
        weight_safety: float = 0.30,
        weight_temporal: float = 0.20,
        weight_cost: float = 0.20,
        seed: int = 0,
        note: str = "",
    ) -> dict[str, Any]:
        """Author a wearable non-invasive interface and replace the session.

        Catalogue rows are coupling floors. The session gets a headset cage,
        sensor sites, and a nape pack. Not a decoder; physical_validation false.
        """

        from .brain_interface import design_brain_interface as _design
        from .brain_interface_build import (
            assembly_summary,
            build_brain_interface_assembly,
        )

        args = {
            "wearable_required": wearable_required,
            "max_cost_usd": max_cost_usd,
            "max_envelope_m3": max_envelope_m3,
            "allow_hemodynamic_proxy": allow_hemodynamic_proxy,
            "allow_hybrids": allow_hybrids,
            "skin_contact_allowed": skin_contact_allowed,
            "weight_spatial": weight_spatial,
            "weight_safety": weight_safety,
            "weight_temporal": weight_temporal,
            "weight_cost": weight_cost,
            "seed": seed,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            report = _design({**args, "compile_assembly": False})
            before = self.scene_sha256()
            payload: dict[str, Any] = {
                "ok": report.recommendation_id is not None,
                "report": report.as_dict(),
                "fidelity": report.fidelity,
                "physical_validation": False,
                "scene_sha256_before": before,
                "note": (
                    "Authored wearable layout compiled into this session. "
                    "Declared coupling floors; not a medical device."
                ),
            }
            if report.recommendation_id is None:
                payload["scene_changed"] = False
                return payload
            winner = next(
                item for item in report.feasible if item.id == report.recommendation_id
            )
            assembly = build_brain_interface_assembly(winner)
            self.editor.replace_assembly(assembly)
            self.sample = None
            self.source_path = None
            payload["assembly"] = assembly_summary(assembly)
            payload["scene_changed"] = self.scene_sha256() != before
            payload["recommendation_id"] = report.recommendation_id
            return payload

        return self._tracked("design_brain_interface", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_wrist")
    def add_wrist(
        self,
        *,
        name: str = "wrist",
        forearm_length_m: float = 0.30,
        pitch_limits: tuple[float, float] = (-0.5, 0.5),
        yaw_limits: tuple[float, float] = (-1.5, 1.5),
        parent: str | None = None,
        parent_port: str = "slot_yp",
    ) -> dict[str, Any]:
        """Library compound: 2-DOF pitch/yaw wrist for limb composition."""

        from .wrist import add_wrist as _add

        args = {
            "name": name,
            "forearm_length_m": forearm_length_m,
            "pitch_limits": list(pitch_limits),
            "yaw_limits": list(yaw_limits),
            "parent": parent,
            "parent_port": parent_port,
        }

        def _run() -> dict[str, Any]:
            build = _add(
                self.editor,
                name=name,
                forearm_length_m=forearm_length_m,
                pitch_limits=pitch_limits,
                yaw_limits=yaw_limits,
                parent=parent,
                parent_port=parent_port,
            )
            if build.pitch_joint is not None:
                self.library_joints[build.pitch_joint.name] = build.pitch_joint
            if build.yaw_joint is not None:
                self.library_joints[build.yaw_joint.name] = build.yaw_joint
            payload = build.as_dict()
            payload["ok"] = build.built
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_wrist", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_motion")
    def check_motion(self, *, samples: int = 7) -> dict[str, Any]:
        """Sweep joint ranges and ask MuJoCo for contacts."""

        from .motion import check_motion_clearance

        args = {"samples": samples}

        def _run() -> dict[str, Any]:
            report = check_motion_clearance(self.editor.assembly, samples=samples)
            return {
                "ok": report.passed,
                "session_id": self.session_id,
                **report.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("check_motion", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_requirements")
    def set_requirements(self, requirements: list[dict[str, Any]]) -> dict[str, Any]:
        """Store acceptance contracts on the live design."""

        from .requirements import Requirement, set_requirements

        args = {"requirements": list(requirements)}

        def _run() -> dict[str, Any]:
            items = [Requirement.model_validate(item) for item in requirements]
            set_requirements(self.editor.assembly, items)
            return {
                "ok": True,
                "count": len(items),
                "ids": [item.id for item in items],
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_requirements", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.apply_morphology_contract")
    def apply_morphology_contract(self, contract: dict[str, Any]) -> dict[str, Any]:
        """Expand an agent morphology contract into stored requirements."""

        from .morphology import MorphologyContract, apply_morphology_contract

        args = {"contract": dict(contract)}

        def _run() -> dict[str, Any]:
            items = apply_morphology_contract(
                self.editor.assembly, MorphologyContract.model_validate(contract)
            )
            return {
                "ok": True,
                "count": len(items),
                "ids": [item.id for item in items],
                "kinds": [item.kind for item in items],
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("apply_morphology_contract", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_requirements")
    def check_requirements(self, *, fast: bool = True) -> dict[str, Any]:
        """Evaluate stored requirements; record fail when any contract fails."""

        from .requirements import check_requirements as _check

        args = {"fast": fast}
        try:
            report = _check(self.editor.assembly, fast=fast)
        except Exception as exc:
            self._record("check_requirements", args, ok=False, error=str(exc))
            raise
        failures = [f"{item.id}:{item.detail or item.kind}" for item in report.failures]
        error = None if report.passed else "; ".join(failures) or "requirements failed"
        self._record(
            "check_requirements",
            args,
            ok=report.passed,
            error=error,
        )
        return {
            "ok": report.passed,
            "session_id": self.session_id,
            **report.as_dict(),
            "scene_sha256": self.scene_sha256(),
        }

    @gated("physical_agent.hardware.design_session.DesignSession.inspect_system_graph")
    def inspect_system_graph(
        self,
        *,
        include_ports: bool = False,
        run_requirements: bool = True,
        fast: bool = True,
    ) -> dict[str, Any]:
        """Typed physical-system graph with requirements, evidence, adapters."""

        from .requirements import check_requirements
        from .system_graph import build_system_graph

        args = {
            "include_ports": include_ports,
            "run_requirements": run_requirements,
            "fast": fast,
        }

        def _run() -> dict[str, Any]:
            report = None
            if run_requirements:
                report = check_requirements(
                    self.editor.assembly, fast=fast
                ).as_dict()
            graph = build_system_graph(
                self.editor.assembly,
                include_ports=include_ports,
                requirement_report=report,
            )
            payload = graph.as_dict()
            payload["ok"] = True
            payload["session_id"] = self.session_id
            payload["cockpit"] = graph.as_cockpit_dict()
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("inspect_system_graph", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.diagnose_design")
    def diagnose_design(self, *, fast: bool = True) -> dict[str, Any]:
        """Open requirement failures + recovery options + graph hash."""

        from .traceability import diagnose_design

        args = {"fast": fast}

        def _run() -> dict[str, Any]:
            report = diagnose_design(self.editor.assembly, fast=fast)
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("diagnose_design", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.plan_revise")
    def plan_revise(self, *, fast: bool = True) -> dict[str, Any]:
        """Ordered revise plan from diagnose_design (does not edit the design)."""

        from .revise_loop import plan_revise

        args = {"fast": fast}

        def _run() -> dict[str, Any]:
            plan = plan_revise(self.editor.assembly, fast=fast)
            plan["session_id"] = self.session_id
            plan["scene_sha256"] = self.scene_sha256()
            return plan

        return self._tracked("plan_revise", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_mate_limits")
    def set_mate_limits(
        self,
        child: str,
        limits: tuple[float, float] | list[float],
    ) -> dict[str, Any]:
        """Set travel limits on a movable mate (tracked; does not weaken requirements)."""

        from .revise_loop import set_mate_limits

        args = {
            "child": child,
            "limits": [float(limits[0]), float(limits[1])],
        }

        def _run() -> dict[str, Any]:
            result = set_mate_limits(
                self.editor.assembly,
                child,
                (float(limits[0]), float(limits[1])),
            )
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("set_mate_limits", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.apply_revise")
    def apply_revise(
        self,
        *,
        fast: bool = True,
        kinds: list[str] | None = None,
        record_cycle: bool = True,
    ) -> dict[str, Any]:
        """Diagnose → safe mutators → re-diagnose → record cycle."""

        from .revise_loop import apply_revise

        args = {
            "fast": fast,
            "kinds": list(kinds) if kinds is not None else None,
            "record_cycle": record_cycle,
        }

        def _run() -> dict[str, Any]:
            result = apply_revise(
                self.editor.assembly,
                fast=fast,
                kinds=kinds,
                record_cycle=record_cycle,
                editor=self.editor,
            )
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("apply_revise", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.record_revise_cycle")
    def record_revise_cycle(
        self,
        *,
        before_graph_sha256: str,
        after_graph_sha256: str,
        before_ok: bool,
        after_ok: bool,
        actions_taken: list[str] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record one fail→revise→recheck cycle for auditability."""

        from .revise_loop import record_revise_cycle

        args = {
            "before_graph_sha256": before_graph_sha256,
            "after_graph_sha256": after_graph_sha256,
            "before_ok": before_ok,
            "after_ok": after_ok,
            "actions_taken": list(actions_taken or []),
            "note": note,
        }

        def _run() -> dict[str, Any]:
            result = record_revise_cycle(
                self.editor.assembly,
                before_graph_sha256=before_graph_sha256,
                after_graph_sha256=after_graph_sha256,
                before_ok=before_ok,
                after_ok=after_ok,
                actions_taken=actions_taken,
                note=note,
            )
            result["session_id"] = self.session_id
            return result

        return self._tracked("record_revise_cycle", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.link_requirement_evidence")
    def link_requirement_evidence(
        self,
        requirement_id: str,
        evidence_id: str,
        *,
        note: str = "",
        status: str = "declared",
    ) -> dict[str, Any]:
        """Declare that evidence supports a requirement (author link only)."""

        from .traceability import link_requirement_evidence

        args = {
            "requirement_id": requirement_id,
            "evidence_id": evidence_id,
            "note": note,
            "status": status,
        }

        def _run() -> dict[str, Any]:
            record = link_requirement_evidence(
                self.editor.assembly,
                requirement_id,
                evidence_id,
                note=note,
                status=status,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "link": record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("link_requirement_evidence", args, _run)

    def list_adapter_capabilities(
        self, *, layer: str | None = None, status: str | None = None
    ) -> dict[str, Any]:
        """Open-stack + Franklin adapter capability map."""

        from physical_agent.adapters.registry import adapter_registry_report

        args = {"layer": layer, "status": status}

        def _run() -> dict[str, Any]:
            report = adapter_registry_report()
            adapters = list(report["adapters"])
            if layer:
                adapters = [item for item in adapters if item.get("layer") == layer]
            if status:
                adapters = [item for item in adapters if item.get("status") == status]
            return {
                "ok": True,
                "session_id": self.session_id,
                **{**report, "adapters": adapters, "count": len(adapters)},
            }

        return self._tracked("list_adapter_capabilities", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.unmate")
    def unmate(self, instance_id: str) -> dict[str, Any]:
        args = {"instance_id": instance_id}

        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            self.editor.unmate(instance_id)
            state = self.part_state(instance_id)
            return {
                **state,
                "scene_sha256_before": before,
                "scene_changed": state["scene_sha256"] != before,
            }

        return self._tracked("unmate_part", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.remove_instance")
    def remove_instance(self, instance_id: str) -> dict[str, Any]:
        args = {"instance_id": instance_id}

        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            self.editor.remove(instance_id)
            return {
                "ok": True,
                "removed": instance_id,
                "scene_sha256_before": before,
                "scene_sha256": self.scene_sha256(),
                "scene_changed": self.scene_sha256() != before,
                "instance_count": len(self.editor.assembly.instances),
            }

        return self._tracked("remove_instance", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.undo")
    def undo(self) -> dict[str, Any]:
        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            self.editor.undo()
            return {
                "ok": True,
                "scene_sha256_before": before,
                "scene_sha256": self.scene_sha256(),
                "scene_changed": self.scene_sha256() != before,
            }

        return self._tracked("undo_design", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.redo")
    def redo(self) -> dict[str, Any]:
        def _run() -> dict[str, Any]:
            before = self.scene_sha256()
            self.editor.redo()
            return {
                "ok": True,
                "scene_sha256_before": before,
                "scene_sha256": self.scene_sha256(),
                "scene_changed": self.scene_sha256() != before,
            }

        return self._tracked("redo_design", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_collisions")
    def check_collisions(self) -> dict[str, Any]:
        """Rest / current pose only — not a range-of-motion proof.

        Mid-travel fouls need ``check_motion`` (or ``verify`` with motion on).
        """

        report = check_assembly_collisions(self.editor.assembly)
        result = {
            "ok": True,
            "session_id": self.session_id,
            **report.as_dict(),
            "scope_note": (
                "Contacts at the stored joint poses only. This is not a "
                "range-of-motion sweep; call check_motion for travel clearance."
            ),
        }
        self._record("check_design_collisions", {}, ok=True)
        return result

    @gated("physical_agent.hardware.design_session.DesignSession.judge_geometry")
    def judge_geometry(self) -> dict[str, Any]:
        """AABB layout judge: mate-graph pass is not geometric correctness."""

        from .geometry_judge import judge_assembly_geometry

        def _run() -> dict[str, Any]:
            judgement = judge_assembly_geometry(self.editor.assembly)
            return {
                "ok": True,
                "session_id": self.session_id,
                "judgement": judgement.as_dict(),
                "physical_validation": False,
            }

        return self._tracked("judge_geometry", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.analyse")
    def analyse(
        self, *, applied_load_kg: float = 30.0, detail: bool = False
    ) -> dict[str, Any]:
        """Run design rules on the live assembly — not a named sample.

        Returns a summary by default: the verdict, the counts, and *every*
        finding that did not pass. The full report — which for a sixty-part
        design is tens of thousands of pair findings, almost all of them fine —
        is stored and reachable through ``detail_handle``. Set ``detail=True``
        to have it inline anyway.
        """

        from .analysis import analyse
        from .digest import summarise_analysis, summarise_build_plan, summarised
        from .sequence import plan_build

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        report = analyse(self.editor.assembly, applied_load_kg=applied_load_kg)
        plan = plan_build(self.editor.assembly)
        plan_payload = plan.as_dict()
        full = {"analysis": report, "build_plan": plan_payload}
        head = {
            "ok": report["passed"] and plan.passed,
            "session_id": self.session_id,
            "scene_sha256": self.scene_sha256(),
        }
        if detail:
            result = {**head, **full}
        else:
            result = summarised(
                full,
                {
                    **head,
                    "analysis": summarise_analysis(report),
                    "build_plan": summarise_build_plan(plan_payload),
                    "summarised": True,
                    "detail_hint": (
                        "call fetch_detail with detail_handle for the full "
                        "report, or a dotted path such as "
                        "'analysis.interference.findings' for one branch"
                    ),
                },
                label="analyse",
            )
        self._record(
            "analyse_session",
            {"applied_load_kg": applied_load_kg, "detail": detail},
            ok=True,
        )
        return result

    @gated("physical_agent.hardware.design_session.DesignSession.analyse_printability")
    def analyse_printability(
        self,
        *,
        instance_id: str | None = None,
        profile: str | None = None,
        stamp: bool = True,
    ) -> dict[str, Any]:
        """Sweep axis-aligned bed orientations for printed/custom parts.

        Measures overhang and estimates support volume from the mesh. Stamps
        recommended checks onto ``part.parameters["printability"]`` so fab
        gates consume measured evidence. Not a slicer; bridges stay missing.
        """

        from .print_orientation import analyse_assembly_printability
        from .printed import PrintProfile

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        resolved: PrintProfile | None = None
        if profile is not None:
            resolved = PrintProfile(name=str(profile))
        result = analyse_assembly_printability(
            self.editor.assembly,
            instance_id=instance_id,
            profile=resolved,
            stamp=stamp,
        )
        payload = {
            "session_id": self.session_id,
            "scene_sha256": self.scene_sha256(),
            **result,
        }
        self._record(
            "analyse_printability",
            {
                "instance_id": instance_id,
                "profile": profile,
                "stamp": stamp,
            },
            ok=bool(result.get("ok")),
        )
        return payload

    @gated("physical_agent.hardware.design_session.DesignSession.simulate")
    def simulate(
        self,
        *,
        lateral_push_n: float = 0.0,
        payload_kg: float = 0.0,
        duration_s: float = 2.0,
    ) -> dict[str, Any]:
        """Compile the live assembly to MJCF and stand it up in MuJoCo."""

        from .mjcf import simulate_assembly

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        result = simulate_assembly(
            self.editor.assembly,
            duration_s=duration_s,
            lateral_push_n=lateral_push_n,
            payload_kg=payload_kg,
        )
        payload = {
            "ok": result.upright and result.settled,
            "session_id": self.session_id,
            **result.as_dict(),
            "scene_sha256": self.scene_sha256(),
        }
        self._record(
            "simulate_session",
            {
                "lateral_push_n": lateral_push_n,
                "payload_kg": payload_kg,
                "duration_s": duration_s,
            },
            ok=True,
        )
        return payload

    @gated("physical_agent.hardware.design_session.DesignSession.simulate_motion")
    def simulate_motion(
        self,
        targets: dict[str, float] | None = None,
        *,
        duration_s: float = 2.0,
        frame_rate: float = 20.0,
        samples: int = 3000,
        profile: str = "smooth",
        include_frames: bool = True,
        sparse: bool = True,
        auto_stroke: bool = True,
        commit: bool = False,
        float_base: bool | None = None,
    ) -> dict[str, Any]:
        """Drive declared joints in MuJoCo and return tracking + pose frames.

        Studio / MCP playback uses sparse pose deltas so the viewport never
        re-uploads static meshes — only movers leave the wire. When every
        requested target equals the current pose, ``auto_stroke`` commands a
        travel to the farther joint limit so playback is visible.

        When ``commit`` is true, measured ``reached`` joint values are written
        back onto the design mates so the authored pose matches the simulator.

        ``float_base`` defaults to the assembly's ``free_standing`` flag so
        free-standing designs tip on the floor plane instead of staying welded.
        """

        from .articulated import (
            resolve_drive_targets,
            simulate_motion,
            trajectory_deltas,
        )
        from .motion import set_pose
        from .motion_balance import judge_motion_balance

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        resolved, auto_stroked = resolve_drive_targets(
            self.editor.assembly,
            targets,
            auto_stroke=auto_stroke,
        )
        use_float = (
            bool(self.editor.assembly.free_standing) if float_base is None else bool(float_base)
        )
        result = simulate_motion(
            self.editor.assembly,
            resolved,
            duration_s=duration_s,
            frame_rate=frame_rate,
            samples=samples,
            profile=profile,
            float_base=use_float,
        )
        committed: dict[str, float] = {}
        if commit:
            for child, value in result.reached.items():
                committed[child] = set_pose(self.editor.assembly, child, value)
            self.editor.revision += 1
        balance = judge_motion_balance(result) if use_float else {"applicable": False}
        payload = {
            "ok": True,
            "session_id": self.session_id,
            **result.as_dict(include_trajectory=False),
            "frame_interval_s": result.trajectory.frame_interval_s if result.trajectory else None,
            "sparse": bool(sparse and include_frames),
            "auto_stroked": auto_stroked,
            "committed": bool(commit),
            "committed_poses": committed,
            "motion_balance": balance,
            "scene_sha256": self.scene_sha256(),
        }
        if include_frames and result.trajectory is not None:
            payload["frames"] = trajectory_deltas(
                self.editor.assembly,
                result.trajectory,
                sparse=sparse,
            )
        self._record(
            "simulate_design_motion",
            {
                "targets": dict(targets or {}),
                "duration_s": duration_s,
                "frame_rate": frame_rate,
                "profile": profile,
                "sparse": sparse,
                "auto_stroke": auto_stroke,
                "commit": commit,
                "float_base": use_float,
            },
            ok=True,
        )
        return payload

    @gated("physical_agent.hardware.design_session.DesignSession.compile_simulation_contract")
    def compile_simulation_contract(self, *, seed: int = 0) -> dict[str, Any]:
        """Compile the live editable assembly into the PhysIDE system IR."""

        from physical_agent.sim import live_assembly_contract

        args = {"seed": seed}

        def _run() -> dict[str, Any]:
            contract = live_assembly_contract(
                self.editor.assembly,
                system_id=self.document_id or self.session_id,
                name=self.editor.assembly.name,
                seed=seed,
                scene_sha256=self.scene_sha256(),
                design_sha256=self.design_sha256(),
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "contract": contract.as_dict(),
                "contract_sha256": contract.content_sha256,
                "scene_sha256": self.scene_sha256(),
                "design_sha256": self.design_sha256(),
            }

        return self._tracked("compile_simulation_contract", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_simulation_episode")
    def run_simulation_episode(
        self,
        actions: list[dict[str, Any]],
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run typed actions against the live design without copying its source."""

        from physical_agent.sim import (
            SimulationDirectorError,
            live_assembly_contract,
            run_physical_episode,
        )

        args = {"actions": list(actions), "seed": seed}

        def _run() -> dict[str, Any]:
            contract = live_assembly_contract(
                self.editor.assembly,
                system_id=self.document_id or self.session_id,
                name=self.editor.assembly.name,
                seed=seed,
                scene_sha256=self.scene_sha256(),
                design_sha256=self.design_sha256(),
            )
            try:
                episode = run_physical_episode(contract, actions, seed=seed)
            except SimulationDirectorError as exc:
                return {
                    "ok": False,
                    "session_id": self.session_id,
                    "contract_sha256": contract.content_sha256,
                    "failure": exc.failure.as_dict(),
                    "physical_validation": False,
                }
            return {
                "ok": episode.status == "success",
                "session_id": self.session_id,
                "contract_sha256": contract.content_sha256,
                "episode": episode.as_dict(),
                "scene_sha256": self.scene_sha256(),
                "design_sha256": self.design_sha256(),
                "physical_validation": False,
            }

        return self._tracked("run_simulation_episode", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.record_project_revision")
    def record_project_revision(
        self,
        *,
        contract_sha256: str | None = None,
        author: str = "agent",
        reason: str = "",
        status: str = "draft",
    ) -> dict[str, Any]:
        """Checkpoint this live session in its owning local project."""

        from .project import OpenDocument, ProjectSession, load_project, project_root, save_project

        args = {
            "contract_sha256": contract_sha256,
            "author": author,
            "reason": reason,
            "status": status,
        }

        def _run() -> dict[str, Any]:
            if not self.project_id:
                raise EditorError("this design session is not attached to a project")
            path = project_root(self.workspace) / f"{self.project_id}.json"
            project_session = ProjectSession(load_project(path), self.workspace)
            if self.document_id is None:
                raise EditorError("a project revision requires a document-backed session")
            member = project_session.project.member(self.document_id)
            project_session.open_docs[self.document_id] = OpenDocument(
                document_id=self.document_id,
                role=member.role,
                session=self.editor,
                dirty=True,
            )
            revision = project_session.record_revision(
                document_id=self.document_id,
                contract_sha256=contract_sha256,
                author=author,
                reason=reason,
                status=status,  # type: ignore[arg-type]
            )
            save_project(project_session.project, self.workspace)
            return {
                "ok": True,
                "session_id": self.session_id,
                "project_id": self.project_id,
                "revision": revision.model_dump(mode="json"),
                "project_sha256": project_session.project.content_sha256,
            }

        return self._tracked("record_project_revision", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.hold_configuration")
    def hold_configuration(
        self,
        targets: dict[str, float] | None = None,
        *,
        duration_s: float = 1.0,
        samples: int = 2500,
    ) -> dict[str, Any]:
        """Hold joint targets on a floating base; record balance evidence."""

        from .articulated import simulate_free_base_hold

        args = {
            "targets": dict(targets or {}),
            "duration_s": duration_s,
            "samples": samples,
        }

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.instances:
                raise EditorError("design is empty")
            if not self.editor.assembly.free_standing:
                raise EditorError(
                    "hold_configuration requires a free-standing assembly "
                    "(float base); bolted designs use simulate_motion with "
                    "float_base=False"
                )
            payload = simulate_free_base_hold(
                self.editor.assembly,
                targets,
                duration_s=duration_s,
                samples=samples,
            )
            self.last_free_base = payload
            self._stamp_free_base_hold(payload, source="hold_configuration")
            return {
                "ok": bool(payload.get("ok")),
                "session_id": self.session_id,
                **payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("hold_configuration", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.step_joint")
    def step_joint(
        self,
        instance_id: str,
        value: float,
        *,
        duration_s: float = 1.0,
        samples: int = 2500,
    ) -> dict[str, Any]:
        """Command one joint then free-base hold; judge from simulator state."""

        args = {
            "instance_id": instance_id,
            "value": float(value),
            "duration_s": duration_s,
            "samples": samples,
        }

        def _run() -> dict[str, Any]:
            from .articulated import simulate_free_base_hold
            from .motion import motion_axes

            if not self.editor.assembly.instances:
                raise EditorError("design is empty")
            if not self.editor.assembly.free_standing:
                raise EditorError("step_joint free-base hold requires a free-standing assembly")
            axes = {axis.instance_id for axis in motion_axes(self.editor.assembly)}
            if instance_id not in axes:
                raise EditorError(f"{instance_id!r} is not a movable joint")
            targets = {
                axis.instance_id: float(axis.pose) for axis in motion_axes(self.editor.assembly)
            }
            # Prefer mate pose as current.
            for mate in self.editor.assembly.mates:
                if mate.joint != "fixed":
                    targets[mate.child] = float(mate.pose)
            targets[instance_id] = float(value)
            payload = simulate_free_base_hold(
                self.editor.assembly,
                targets,
                duration_s=duration_s,
                samples=samples,
            )
            self.last_free_base = payload
            self._stamp_free_base_hold(payload, source="step_joint")
            return {
                "ok": bool(payload.get("ok")),
                "session_id": self.session_id,
                "stepped_joint": instance_id,
                "commanded_value": float(value),
                **payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("step_joint", args, _run)

    def _stamp_free_base_hold(self, payload: dict[str, Any], *, source: str) -> None:
        """Persist hold evidence for traveler / release / structural tip-mass.

        Does not invent balance — only records what the simulator returned.
        """

        import hashlib
        import json

        balance = payload.get("motion_balance") or {}
        evidence = payload.get("failure_evidence") or {}
        passed = bool(
            evidence.get("passed")
            if "passed" in evidence
            else payload.get("ok") or payload.get("passed")
        )
        body = {
            "passed": passed,
            "source": source,
            "motion_balance": {
                k: balance.get(k)
                for k in (
                    "balanced",
                    "support_margin_m",
                    "tipped",
                    "fidelity",
                    "com_xy_m",
                    "cop_xy_m",
                )
                if k in balance
            },
            "causes": list(evidence.get("causes") or []),
            "fidelity": str(balance.get("fidelity") or payload.get("fidelity") or "estimated"),
            "physical_validation": False,
        }
        tip = balance.get("tip_mass_kg")
        if tip is None:
            tip = payload.get("tip_mass_kg")
        if tip is not None:
            body["tip_mass_kg"] = float(tip)
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
        body["artifact_sha256"] = hashlib.sha256(encoded).hexdigest()
        self.editor.assembly.parameter_records["free_base_hold"] = body

    @gated("physical_agent.hardware.design_session.DesignSession.judge_free_base")
    def judge_free_base(self) -> dict[str, Any]:
        """Pass/fail from the last free-base simulator snapshot only."""

        args: dict[str, Any] = {}
        snapshot = self.last_free_base
        if snapshot is None:
            self._record(
                "judge_free_base",
                args,
                ok=False,
                error="no free-base hold has been run in this session",
            )
            return {
                "ok": False,
                "passed": False,
                "evaluated": False,
                "detail": "no free-base hold has been run in this session",
                "session_id": self.session_id,
                "recovery_options": [
                    "call hold_configuration or step_joint before judge_free_base"
                ],
                "physical_validation": False,
            }
        # Re-stamp so traveler/release see the judged snapshot even if hold
        # ran before this stamp helper existed in older transcripts.
        self._stamp_free_base_hold(snapshot, source="judge_free_base")
        evidence = snapshot.get("failure_evidence") or {}
        passed = bool(evidence.get("passed") or snapshot.get("ok"))
        self._record(
            "judge_free_base",
            args,
            ok=passed,
            error=None if passed else ",".join(evidence.get("causes") or ["failed"]),
        )
        return {
            "ok": passed,
            "passed": passed,
            "evaluated": True,
            "session_id": self.session_id,
            "failure_evidence": evidence,
            "motion_balance": snapshot.get("motion_balance"),
            "physical_validation": False,
            "fidelity": "estimated",
            "scene_sha256": self.scene_sha256(),
        }

    @gated("physical_agent.hardware.design_session.DesignSession.observe_sensors")
    def observe_sensors(self) -> dict[str, Any]:
        """Sample catalogue sensors + pose/contact proxies (estimated)."""

        from .sensing import observe_assembly_state

        args: dict[str, Any] = {}

        def _run() -> dict[str, Any]:
            frame = None
            simulation = None
            if self.last_free_base is not None:
                # Prefer last free-base balance snapshot fields without requiring
                # a full trajectory retain.
                simulation = None
            payload = observe_assembly_state(
                self.editor.assembly,
                simulation=simulation,
                frame=frame,
            )
            if self.last_contact_schedule is not None:
                payload["last_contact_schedule_passed"] = bool(
                    self.last_contact_schedule.get("passed")
                )
            return {
                "ok": True,
                "session_id": self.session_id,
                **payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("observe_sensors", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_contact_schedule")
    def run_contact_schedule(
        self,
        phases: list[dict[str, Any]],
        *,
        tip_tilt_deg: float = 35.0,
        samples: int = 2500,
    ) -> dict[str, Any]:
        """Open-loop multi-contact schedule on the free-standing plant."""

        from .contact_schedule import run_contact_schedule

        args = {
            "phases": list(phases),
            "tip_tilt_deg": tip_tilt_deg,
            "samples": samples,
        }

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.instances:
                raise EditorError("design is empty")
            if not self.editor.assembly.free_standing:
                raise EditorError("run_contact_schedule requires a free-standing assembly")
            payload = run_contact_schedule(
                self.editor.assembly,
                phases,
                tip_tilt_deg=tip_tilt_deg,
                samples=samples,
            )
            self.last_contact_schedule = payload
            return {
                "session_id": self.session_id,
                **payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("run_contact_schedule", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.judge_contact_schedule")
    def judge_contact_schedule(self) -> dict[str, Any]:
        """Pass/fail from the last contact-schedule report only."""

        from .contact_schedule import judge_contact_schedule

        args: dict[str, Any] = {}
        snapshot = self.last_contact_schedule
        if snapshot is None:
            self._record(
                "judge_contact_schedule",
                args,
                ok=False,
                error="no contact schedule has been run in this session",
            )
            return {
                "ok": False,
                "passed": False,
                "evaluated": False,
                "detail": "no contact schedule has been run in this session",
                "session_id": self.session_id,
                "recovery_options": ["call run_contact_schedule before judge_contact_schedule"],
                "physical_validation": False,
            }
        verdict = judge_contact_schedule(snapshot)
        self._record(
            "judge_contact_schedule",
            args,
            ok=bool(verdict.get("passed")),
            error=None
            if verdict.get("passed")
            else ",".join((verdict.get("failure_evidence") or {}).get("causes") or ["failed"]),
        )
        return {
            "session_id": self.session_id,
            **verdict,
            "scene_sha256": self.scene_sha256(),
        }

    @gated("physical_agent.hardware.design_session.DesignSession.add_rotary_drive_stack")
    def add_rotary_drive_stack(
        self,
        joint_child: str,
        *,
        actuator_builder: str = "hobby_servo",
        actuator_params: dict[str, Any] | None = None,
        gearset_builder: str = "strain_wave_gearset",
        gearset_params: dict[str, Any] | None = None,
        mount: bool = True,
        parent_port: str | None = None,
        name: str | None = None,
        compile_program: bool = True,
    ) -> dict[str, Any]:
        """Place a morphology-neutral actuator+reduction stack on a joint."""

        from .drive_stack import add_rotary_drive_stack, bind_rotary_drive_stack

        args = {
            "joint_child": joint_child,
            "actuator_builder": actuator_builder,
            "actuator_params": actuator_params or {},
            "gearset_builder": gearset_builder,
            "gearset_params": gearset_params or {},
            "mount": mount,
            "parent_port": parent_port,
            "name": name,
            "compile_program": compile_program,
        }

        def _run() -> dict[str, Any]:
            build = add_rotary_drive_stack(
                self.editor,
                joint_child,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
                mount=mount,
                parent_port=parent_port,
                name=name,
            )
            payload = build.as_dict()
            payload["ok"] = build.built
            binding = bind_rotary_drive_stack(build)
            payload["binding"] = binding.as_dict()
            if compile_program and binding.program is not None:
                from .actuation_program import compile_actuation_program

                compiled_assembly, report = compile_actuation_program(
                    self.editor.assembly, binding.program
                )
                self.editor.replace_assembly(compiled_assembly)
                payload["actuation_compile"] = {
                    "ok": True,
                    "program_id": binding.program.id,
                    "bindings": list(binding.bound),
                    "report": report,
                }
            elif compile_program:
                payload["actuation_compile"] = {
                    "ok": False,
                    "detail": "binding refused; actuation program not compiled",
                    "refused": binding.refused,
                }
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_rotary_drive_stack", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_joint_module")
    def add_joint_module(
        self,
        *,
        name: str = "joint_module",
        parent: str | None = None,
        parent_port: str = "end_b",
        designation: str = "6001-2RS",
        limits: tuple[float, float] = (-1.2, 1.2),
        mount_drive: bool = True,
        actuator_builder: str = "hobby_servo",
        actuator_params: dict[str, Any] | None = None,
        gearset_builder: str = "strain_wave_gearset",
        gearset_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Package a nested joint module (bearing + drive) onto ``parent``."""

        from .joint_packaging import add_joint_module

        args = {
            "name": name,
            "parent": parent,
            "parent_port": parent_port,
            "designation": designation,
            "limits": list(limits),
            "mount_drive": mount_drive,
            "actuator_builder": actuator_builder,
            "actuator_params": actuator_params or {},
            "gearset_builder": gearset_builder,
            "gearset_params": gearset_params or {},
        }

        def _run() -> dict[str, Any]:
            build = add_joint_module(
                self.editor,
                name=name,
                parent=parent,
                parent_port=parent_port,
                designation=designation,
                limits=limits,
                mount_drive=mount_drive,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
            )
            payload = build.as_dict()
            payload["ok"] = build.built
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("add_joint_module", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_joint_packaging")
    def check_joint_packaging(self) -> dict[str, Any]:
        """Evaluate packaging for every declared drive stack."""

        from .joint_packaging import evaluate_joint_packaging

        def _run() -> dict[str, Any]:
            report = evaluate_joint_packaging(self.editor.assembly)
            payload = report.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_joint_packaging", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.package_all_movable_joints")
    def package_all_movable_joints(
        self,
        *,
        mount: bool = True,
        actuator_builder: str = "hobby_servo",
        actuator_params: dict[str, Any] | None = None,
        gearset_builder: str = "strain_wave_gearset",
        gearset_params: dict[str, Any] | None = None,
        compile_program: bool = True,
        clear_interference: bool = True,
    ) -> dict[str, Any]:
        """Mount a rotary drive stack on every unpackaged revolute joint."""

        from .joint_packaging import package_all_movable_joints

        args = {
            "mount": mount,
            "actuator_builder": actuator_builder,
            "actuator_params": actuator_params or {},
            "gearset_builder": gearset_builder,
            "gearset_params": gearset_params or {},
            "compile_program": compile_program,
            "clear_interference": clear_interference,
        }

        def _run() -> dict[str, Any]:
            report = package_all_movable_joints(
                self.editor,
                mount=mount,
                actuator_builder=actuator_builder,
                actuator_params=actuator_params,
                gearset_builder=gearset_builder,
                gearset_params=gearset_params,
                compile_program=compile_program,
                clear_interference=clear_interference,
            )
            payload = dict(report)
            payload["ok"] = bool(
                (report.get("compile") or {}).get("ok", True)
                and all(
                    (item.get("clearance") or {}).get("cleared", True)
                    for item in report.get("packaged") or []
                )
            )
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("package_all_movable_joints", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.connect_net")
    def connect_net(
        self,
        net_id: str,
        endpoints: list[str],
        *,
        kind: str = "power",
        nominal_voltage_v: float = 0.0,
        awg: int | None = None,
        max_voltage_drop_v: float | None = None,
        max_branch_current_a: float | None = None,
    ) -> dict[str, Any]:
        """Wire terminals together (``instance.port`` endpoints)."""

        from .electrical import connect

        args = {
            "net_id": net_id,
            "endpoints": list(endpoints),
            "kind": kind,
            "nominal_voltage_v": nominal_voltage_v,
            "awg": awg,
            "max_voltage_drop_v": max_voltage_drop_v,
            "max_branch_current_a": max_branch_current_a,
        }

        def _run() -> dict[str, Any]:
            net = connect(
                self.editor.assembly,
                net_id,
                list(endpoints),
                kind=kind,  # type: ignore[arg-type]
                nominal_voltage_v=float(nominal_voltage_v),
                awg=awg,
                max_voltage_drop_v=max_voltage_drop_v,
                max_branch_current_a=max_branch_current_a,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "net": net.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("connect_net", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.scaffold_harness")
    def scaffold_harness(
        self,
        *,
        place_supply: bool = True,
        supply_voltage_v: float = 6.0,
        supply_watts: float = 120.0,
        series: str = "jst_xh",
        pin_count: int = 2,
        declare_pin_signals: bool = True,
    ) -> dict[str, Any]:
        """Auto-place connectors, pin maps, and AWG nets from load roles."""

        from .harness import scaffold_harness

        args = {
            "place_supply": place_supply,
            "supply_voltage_v": supply_voltage_v,
            "supply_watts": supply_watts,
            "series": series,
            "pin_count": pin_count,
            "declare_pin_signals": declare_pin_signals,
        }

        def _run() -> dict[str, Any]:
            report = scaffold_harness(
                self.editor,
                place_supply=place_supply,
                supply_voltage_v=supply_voltage_v,
                supply_watts=supply_watts,
                series=series,
                pin_count=pin_count,
                declare_pin_signals=declare_pin_signals,
            )
            payload = dict(report)
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("scaffold_harness", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.close_fab_readiness")
    def close_fab_readiness(
        self,
        *,
        output_dir: str | None = None,
        supply_voltage_v: float = 24.0,
        structural_waiver: bool = True,
        evaluate: bool = True,
    ) -> dict[str, Any]:
        """Close remaining Part-0 fab gates (spacers, harness, power, traveler).

        Never sets physical_validation. Does not claim gait / HIL / walkable.
        """

        from .fab_close import close_fab_readiness

        args = {
            "output_dir": output_dir,
            "supply_voltage_v": supply_voltage_v,
            "structural_waiver": structural_waiver,
            "evaluate": evaluate,
        }

        def _run() -> dict[str, Any]:
            report = close_fab_readiness(
                self,
                output_dir=output_dir,
                supply_voltage_v=supply_voltage_v,
                structural_waiver=structural_waiver,
                evaluate=evaluate,
            )
            payload = dict(report)
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("close_fab_readiness", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_fab_ready_loop")
    def run_fab_ready_loop(
        self,
        *,
        max_revisions: int = 3,
        output_dir: str | None = None,
        seed_close: bool = True,
        write_fabrication: bool = True,
    ) -> dict[str, Any]:
        """Task-shaped Part-0 loop: judge fab_ready → revise causes → re-judge.

        Same product shape as the block-move task session. Never sets
        physical_validation or invents continuous torque / stock.
        """

        from .fab_ready_loop import run_fab_ready_loop as _run_loop

        args = {
            "max_revisions": max_revisions,
            "output_dir": output_dir,
            "seed_close": seed_close,
            "write_fabrication": write_fabrication,
        }

        def _run() -> dict[str, Any]:
            report = _run_loop(
                self,
                max_revisions=max_revisions,
                output_dir=output_dir,
                seed_close=seed_close,
                write_fabrication=write_fabrication,
            )
            payload = dict(report)
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("run_fab_ready_loop", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_harness")
    def check_harness(
        self,
        *,
        require_power_awg: bool | None = None,
        require_pin_maps: bool | None = None,
    ) -> dict[str, Any]:
        """Build/evaluate the harness package for the live design."""

        from .fabrication_readiness import get_fab_ready_contract
        from .harness import build_harness_package

        contract = get_fab_ready_contract(self.editor.assembly)
        awg = contract.require_power_awg if require_power_awg is None else require_power_awg
        pins = contract.require_pin_maps if require_pin_maps is None else require_pin_maps
        args = {"require_power_awg": awg, "require_pin_maps": pins}

        def _run() -> dict[str, Any]:
            package = build_harness_package(
                self.editor.assembly,
                require_power_awg=awg,
                require_pin_maps=pins,
            )
            payload = package.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_harness", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_pin_map")
    def set_pin_map(
        self,
        connector_instance: str,
        pins: list[dict[str, Any]],
        *,
        series: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Declare signal↔pin assignments for a connector instance."""

        from .harness import set_pin_map

        args = {
            "connector_instance": connector_instance,
            "pins": pins,
            "series": series,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            pmap = set_pin_map(
                self.editor.assembly,
                connector_instance,
                pins,
                series=series,
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "pin_map": pmap.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_pin_map", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.write_harness_package")
    def write_harness_package(
        self,
        path: str,
        *,
        require_power_awg: bool | None = None,
        require_pin_maps: bool | None = None,
    ) -> dict[str, Any]:
        """Write harness.md / harness.json for the live design."""

        from .fabrication_readiness import get_fab_ready_contract
        from .harness import write_harness_package

        contract = get_fab_ready_contract(self.editor.assembly)
        awg = contract.require_power_awg if require_power_awg is None else require_power_awg
        pins = contract.require_pin_maps if require_pin_maps is None else require_pin_maps
        args = {
            "path": path,
            "require_power_awg": awg,
            "require_pin_maps": pins,
        }

        def _run() -> dict[str, Any]:
            result = write_harness_package(
                self.editor.assembly,
                path,
                require_power_awg=awg,
                require_pin_maps=pins,
            )
            result["ok"] = True
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("write_harness_package", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_electrical_role")
    def set_electrical_role(
        self,
        instance_id: str,
        role: str,
        *,
        current_a: float | None = None,
        capacity_a: float | None = None,
        continuous_capacity_a: float | None = None,
        voltage_v: float | None = None,
        voltage_min_v: float | None = None,
        voltage_max_v: float | None = None,
        needs_driver: bool | None = None,
        plant_current_a: float | None = None,
        rail: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Stamp ``parameters.electrical`` on a placed instance."""

        from .electronics_authoring import set_electrical_role

        args = {
            "instance_id": instance_id,
            "role": role,
            "current_a": current_a,
            "capacity_a": capacity_a,
            "continuous_capacity_a": continuous_capacity_a,
            "voltage_v": voltage_v,
            "voltage_min_v": voltage_min_v,
            "voltage_max_v": voltage_max_v,
            "needs_driver": needs_driver,
            "plant_current_a": plant_current_a,
            "rail": rail,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            record = set_electrical_role(
                self.editor.assembly,
                instance_id,
                role=role,  # type: ignore[arg-type]
                current_a=current_a,
                capacity_a=capacity_a,
                continuous_capacity_a=continuous_capacity_a,
                voltage_v=voltage_v,
                voltage_min_v=voltage_min_v,
                voltage_max_v=voltage_max_v,
                needs_driver=needs_driver,
                plant_current_a=plant_current_a,
                rail=rail,
                note=note,
            )
            self.editor._touch()
            return {
                "ok": True,
                "session_id": self.session_id,
                **record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_electrical_role", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_bus_address")
    def set_bus_address(
        self,
        instance_id: str,
        address: int | str,
        *,
        bus: str | None = None,
    ) -> dict[str, Any]:
        """Declare a unique bus address on a driver/controller instance."""

        from .electronics_authoring import set_bus_address

        args = {"instance_id": instance_id, "address": address, "bus": bus}

        def _run() -> dict[str, Any]:
            record = set_bus_address(
                self.editor.assembly, instance_id, address, bus=bus
            )
            self.editor._touch()
            return {
                "ok": True,
                "session_id": self.session_id,
                **record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_bus_address", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_io_map")
    def set_io_map(
        self,
        controller_instance: str,
        assignments: list[dict[str, Any]],
        *,
        note: str = "",
        status: str = "declared",
    ) -> dict[str, Any]:
        """Declare controller logical signal ↔ pin/net/endpoint map."""

        from .electronics_authoring import set_io_map

        args = {
            "controller_instance": controller_instance,
            "assignments": assignments,
            "note": note,
            "status": status,
        }

        def _run() -> dict[str, Any]:
            iomap = set_io_map(
                self.editor.assembly,
                controller_instance,
                assignments,
                note=note,
                status=status,  # type: ignore[arg-type]
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "io_map": iomap.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_io_map", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_io_maps")
    def check_io_maps(
        self, *, require_controller_maps: bool = False
    ) -> dict[str, Any]:
        """Validate declared I/O maps against connectors, nets, and endpoints."""

        from .electronics_authoring import check_io_maps

        args = {"require_controller_maps": require_controller_maps}

        def _run() -> dict[str, Any]:
            report = check_io_maps(
                self.editor.assembly,
                require_controller_maps=require_controller_maps,
            )
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("check_io_maps", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.bind_control_hdl")
    def bind_control_hdl(
        self, bindings: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Bind logical signals to franklin_ctrl_top ports (protocol only)."""

        from .electronics_authoring import bind_control_hdl

        args = {"bindings": bindings}

        def _run() -> dict[str, Any]:
            result = bind_control_hdl(self.editor.assembly, bindings)
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("bind_control_hdl", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_control_hdl_binding")
    def check_control_hdl_binding(
        self, *, require_safety: bool = False
    ) -> dict[str, Any]:
        """Check franklin_ctrl safety/host port bindings."""

        from .electronics_authoring import check_control_hdl_binding

        args = {"require_safety": require_safety}

        def _run() -> dict[str, Any]:
            report = check_control_hdl_binding(
                self.editor.assembly, require_safety=require_safety
            )
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("check_control_hdl_binding", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.evaluate_electronics")
    def evaluate_electronics(
        self,
        *,
        require_completeness: bool = True,
        require_controller_maps: bool = False,
        require_hdl_safety: bool = False,
        require_power_awg: bool = False,
        require_pin_maps: bool = False,
        include_harness: bool = True,
        include_power: bool = False,
    ) -> dict[str, Any]:
        """Aggregate electronics gates for the agent implement loop."""

        from .electronics_authoring import evaluate_electronics

        args = {
            "require_completeness": require_completeness,
            "require_controller_maps": require_controller_maps,
            "require_hdl_safety": require_hdl_safety,
            "require_power_awg": require_power_awg,
            "require_pin_maps": require_pin_maps,
            "include_harness": include_harness,
            "include_power": include_power,
        }

        def _run() -> dict[str, Any]:
            report = evaluate_electronics(
                self.editor.assembly,
                require_completeness=require_completeness,
                require_controller_maps=require_controller_maps,
                require_hdl_safety=require_hdl_safety,
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
                include_harness=include_harness,
                include_power=include_power,
            )
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("evaluate_electronics", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.write_electronics_package")
    def write_electronics_package(
        self,
        path: str,
        *,
        require_completeness: bool = True,
        require_controller_maps: bool = False,
        require_hdl_safety: bool = False,
        require_power_awg: bool = False,
        require_pin_maps: bool = False,
        include_harness: bool = True,
        include_power: bool = False,
    ) -> dict[str, Any]:
        """Write electronics.md / electronics.json for the live design."""

        from physical_agent.config import load_config
        from physical_agent.safety import resolve_output_path

        from .electronics_authoring import write_electronics_package

        resolved = resolve_output_path(
            path, load_config(), root=self.workspace.resolve()
        )
        args = {
            "path": str(resolved),
            "require_completeness": require_completeness,
            "require_controller_maps": require_controller_maps,
            "require_hdl_safety": require_hdl_safety,
            "require_power_awg": require_power_awg,
            "require_pin_maps": require_pin_maps,
            "include_harness": include_harness,
            "include_power": include_power,
        }

        def _run() -> dict[str, Any]:
            result = write_electronics_package(
                self.editor.assembly,
                resolved,
                require_completeness=require_completeness,
                require_controller_maps=require_controller_maps,
                require_hdl_safety=require_hdl_safety,
                require_power_awg=require_power_awg,
                require_pin_maps=require_pin_maps,
                include_harness=include_harness,
                include_power=include_power,
            )
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("write_electronics_package", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_homing")
    def set_homing(
        self,
        joint: str,
        *,
        method: str,
        reference: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Declare how a joint establishes absolute position at power-on."""

        from .completeness import set_homing

        args = {
            "joint": joint,
            "method": method,
            "reference": reference,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            record = set_homing(
                self.editor.assembly,
                joint,
                method=method,
                reference=reference,
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "homing": record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_homing", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_completeness")
    def check_completeness(self) -> dict[str, Any]:
        """Cross-domain electronics completeness for every movable joint."""

        from .completeness import check_completeness

        def _run() -> dict[str, Any]:
            report = check_completeness(self.editor.assembly)
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("check_completeness", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_structural_honesty")
    def check_structural_honesty(self, *, applied_load_kg: float | None = None) -> dict[str, Any]:
        """Evaluate structural honesty (deflection/buckling/shear or FEA/waiver)."""

        from .structural import evaluate_structural_honesty

        args = {"applied_load_kg": applied_load_kg}

        def _run() -> dict[str, Any]:
            report = evaluate_structural_honesty(
                self.editor.assembly, applied_load_kg=applied_load_kg
            )
            payload = report.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_structural_honesty", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_structural_waiver")
    def set_structural_waiver(
        self,
        reason: str,
        *,
        author: str = "mcp",
        covers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record an explicit hashed structural waiver (not a silent skip)."""

        from .structural import set_structural_waiver

        args = {"reason": reason, "author": author, "covers": covers}

        def _run() -> dict[str, Any]:
            waiver = set_structural_waiver(
                self.editor.assembly,
                reason=reason,
                author=author,
                covers=covers,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "waiver": waiver.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_structural_waiver", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_structural_load")
    def set_structural_load(
        self,
        applied_load_kg: float,
        *,
        status: str = "declared",
        source: str = "",
    ) -> dict[str, Any]:
        """Declare the payload used by the structural honesty gate."""

        from .structural import set_structural_load

        args = {
            "applied_load_kg": applied_load_kg,
            "status": status,
            "source": source,
        }

        def _run() -> dict[str, Any]:
            record = set_structural_load(
                self.editor.assembly,
                applied_load_kg,
                status=status,
                source=source,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "structural_load": record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_structural_load", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.attach_evidence")
    def attach_evidence(self, record: dict[str, Any]) -> dict[str, Any]:
        """Attach one hashed evidence record to the assembly ledger."""

        from .evidence import attach_evidence

        args = {"record": dict(record)}

        def _run() -> dict[str, Any]:
            item = attach_evidence(self.editor.assembly, record)
            return {
                "ok": True,
                "session_id": self.session_id,
                "evidence": item.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("attach_evidence", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.seed_citations_from_catalogue")
    def seed_citations_from_catalogue(self) -> dict[str, Any]:
        """Seed part citations from grounded URLs / published standards."""

        from .engineering_citations import seed_citations_from_catalogue as _seed

        def _run() -> dict[str, Any]:
            result = _seed(self.editor.assembly, asserted_by="design_session")
            return {
                **result,
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("seed_citations_from_catalogue", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.attach_part_citation")
    def attach_part_citation(
        self, instance_id: str, citation: dict[str, Any]
    ) -> dict[str, Any]:
        """Attach one engineering citation to a placed instance."""

        from .engineering_citations import attach_part_citation as _attach

        args = {"instance_id": instance_id, "citation": dict(citation)}

        def _run() -> dict[str, Any]:
            result = _attach(self.editor.assembly, instance_id, citation)
            return {
                **result,
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("attach_part_citation", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_part_citations")
    def check_part_citations(self) -> dict[str, Any]:
        """Verify every procured part has an acceptable published cite."""

        from .engineering_citations import check_part_citations as _check

        def _run() -> dict[str, Any]:
            report = _check(self.editor.assembly)
            return {
                **report,
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("check_part_citations", {}, _run)

    def list_evidence(self) -> dict[str, Any]:
        """List evidence ledger records on the live assembly."""

        from .evidence import list_evidence

        def _run() -> dict[str, Any]:
            items = list_evidence(self.editor.assembly)
            return {
                "ok": True,
                "session_id": self.session_id,
                "count": len(items),
                "evidence": [item.as_dict() for item in items],
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("list_evidence", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_structural_fea")
    def set_structural_fea(
        self,
        *,
        content_sha256: str,
        passed: bool = True,
        applied_load_kg: float | None = None,
        load_status: str = "declared",
        source: str = "",
        detail: str = "",
        evidence_id: str = "structural_fea",
    ) -> dict[str, Any]:
        """Attach hashed external FEA evidence (ledger + structural_fea bag)."""

        from .evidence import set_structural_fea

        args = {
            "content_sha256": content_sha256,
            "passed": passed,
            "applied_load_kg": applied_load_kg,
            "load_status": load_status,
            "source": source,
            "detail": detail,
            "evidence_id": evidence_id,
        }

        def _run() -> dict[str, Any]:
            item = set_structural_fea(
                self.editor.assembly,
                content_sha256=content_sha256,
                passed=passed,
                applied_load_kg=applied_load_kg,
                load_status=load_status,
                source=source,
                detail=detail,
                evidence_id=evidence_id,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "evidence": item.as_dict(),
                "structural_fea": self.editor.assembly.parameter_records.get(
                    "structural_fea"
                ),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_structural_fea", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_structural_fea")
    def run_structural_fea(
        self,
        *,
        backend: str = "fea_solid",
        instance_id: str | None = None,
        voxel_m: float = 0.005,
        fixed: list[dict[str, Any]] | None = None,
        loads: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any]] | None = None,
        safety_factor: float = 1.5,
        attach: bool = True,
        applied_load_kg: float | None = None,
        evidence_id: str = "structural_fea",
    ) -> dict[str, Any]:
        """Run a structural solver backend and optionally stamp hashed evidence."""

        from physical_agent.adapters.structural_fea import run_structural_fea

        args = {
            "backend": backend,
            "instance_id": instance_id,
            "voxel_m": voxel_m,
            "fixed": list(fixed or []),
            "loads": list(loads or []),
            "regions": list(regions or []) if regions is not None else None,
            "safety_factor": safety_factor,
            "attach": attach,
            "applied_load_kg": applied_load_kg,
            "evidence_id": evidence_id,
        }

        def _run() -> dict[str, Any]:
            result = run_structural_fea(
                self.editor.assembly,
                backend=backend,  # type: ignore[arg-type]
                instance_id=instance_id,
                voxel_m=voxel_m,
                fixed=fixed,
                loads=loads,
                regions=regions,
                safety_factor=safety_factor,
                attach=attach,
                applied_load_kg=applied_load_kg,
                evidence_id=evidence_id,
            )
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("run_structural_fea", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.thin_unloaded_material")
    def thin_unloaded_material(
        self,
        *,
        instance_id: str,
        voxel_m: float = 0.005,
        fixed: list[dict[str, Any]] | None = None,
        loads: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any]] | None = None,
        safety_factor: float = 1.5,
        relative_threshold: float = 0.15,
        keepout_voxels: int = 1,
        max_cuts: int = 64,
        apply: bool = False,
    ) -> dict[str, Any]:
        """Propose (and optionally apply) stress-driven material removal.

        Uses voxel FEA to find lightly loaded regions, proposes constructive
        cut solids, and optionally commits them via ``replace_assembly``.
        Always ``fidelity=estimated``; never sets ``physical_validation``.
        """

        from .topology_thin import apply_stress_thinning

        args = {
            "instance_id": instance_id,
            "voxel_m": voxel_m,
            "fixed": list(fixed or []),
            "loads": list(loads or []),
            "regions": list(regions or []) if regions is not None else None,
            "safety_factor": safety_factor,
            "relative_threshold": relative_threshold,
            "keepout_voxels": keepout_voxels,
            "max_cuts": max_cuts,
            "apply": apply,
        }

        def _run() -> dict[str, Any]:
            if not fixed or not loads:
                raise ValueError(
                    "thin_unloaded_material needs fixed regions and loads — "
                    "unloaded material is only meaningful under a stated BCs"
                )
            result = apply_stress_thinning(
                self.editor.assembly,
                instance_id,
                voxel_m=voxel_m,
                fixed=fixed,
                loads=loads,
                regions=regions,
                safety_factor=safety_factor,
                relative_threshold=relative_threshold,
                keepout_voxels=keepout_voxels,
                max_cuts=max_cuts,
                dry_run=not apply,
            )
            if apply and result.get("applied") and "assembly" in result:
                self.editor.replace_assembly(result["assembly"])
            payload = {
                key: value
                for key, value in result.items()
                if key != "assembly"
            }
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("thin_unloaded_material", args, _run)

    def list_structural_backends(self) -> dict[str, Any]:
        """List structural solver backends and availability."""

        from physical_agent.adapters.structural_fea import list_structural_backends

        def _run() -> dict[str, Any]:
            backends = list_structural_backends()
            return {
                "ok": True,
                "session_id": self.session_id,
                "backends": backends,
                "physical_validation": False,
            }

        return self._tracked("list_structural_backends", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_qualification_profile")
    def set_qualification_profile(
        self, profile: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        """Activate a qualification profile (default shop_articulated_v1)."""

        from .evidence import set_qualification_profile

        args = {"profile": profile}

        def _run() -> dict[str, Any]:
            resolved = set_qualification_profile(self.editor.assembly, profile)
            return {
                "ok": True,
                "session_id": self.session_id,
                "profile": resolved.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_qualification_profile", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_qualification")
    def check_qualification(
        self, profile: dict[str, Any] | str | None = None
    ) -> dict[str, Any]:
        """Evaluate the qualification profile against the evidence ledger."""

        from .evidence import evaluate_qualification

        args = {"profile": profile}

        def _run() -> dict[str, Any]:
            report = evaluate_qualification(self.editor.assembly, profile)
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **report,
            }

        return self._tracked("check_qualification", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.apply_duty_load_case")
    def apply_duty_load_case(self, case: dict[str, Any]) -> dict[str, Any]:
        """Stamp structural load + continuous RMS schedule from an activity case."""

        from .mechanism_duty import apply_duty_load_case

        args = {"case": dict(case)}

        def _run() -> dict[str, Any]:
            record = apply_duty_load_case(self.editor.assembly, case)
            return {
                "ok": True,
                "session_id": self.session_id,
                **record,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("apply_duty_load_case", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_joint_service")
    def check_joint_service(self, *, clearance_m: float = 0.012) -> dict[str, Any]:
        """Service envelopes + declared cable exits for every drive stack."""

        from .mechanism_duty import check_joint_service

        args = {"clearance_m": clearance_m}

        def _run() -> dict[str, Any]:
            report = check_joint_service(
                self.editor.assembly, clearance_m=clearance_m
            )
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **report,
            }

        return self._tracked("check_joint_service", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_harness_through_motion")
    def check_harness_through_motion(
        self, *, samples: int = 5, scaffold_if_missing: bool = True
    ) -> dict[str, Any]:
        """Measure harness routes across joint travel."""

        from .mechanism_duty import check_harness_through_motion

        args = {"samples": samples, "scaffold_if_missing": scaffold_if_missing}

        def _run() -> dict[str, Any]:
            report = check_harness_through_motion(
                self.editor.assembly,
                samples=samples,
                scaffold_if_missing=scaffold_if_missing,
            )
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **report,
            }

        return self._tracked("check_harness_through_motion", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_support_cycle_contract")
    def set_support_cycle_contract(self, contract: dict[str, Any]) -> dict[str, Any]:
        """Store an agent-authored support-cycle contract."""

        from .mechanism_duty import set_support_cycle_contract

        args = {"contract": dict(contract)}

        def _run() -> dict[str, Any]:
            payload = set_support_cycle_contract(self.editor.assembly, contract)
            return {
                "ok": True,
                "session_id": self.session_id,
                "contract": payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_support_cycle_contract", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_support_cycle")
    def check_support_cycle(
        self, contract: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Verify the support-cycle contract (contact schedule or static fallback)."""

        from .mechanism_duty import check_support_cycle

        args = {"contract": contract}

        def _run() -> dict[str, Any]:
            report = check_support_cycle(self.editor.assembly, contract)
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **report,
            }

        return self._tracked("check_support_cycle", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.add_stack_cover")
    def add_stack_cover(
        self,
        stack_name: str,
        *,
        instance_id: str | None = None,
        clearance_m: float = 0.003,
        wall_m: float = 0.003,
    ) -> dict[str, Any]:
        """Place a printed cover that clears a drive stack AABB."""

        from .mechanism_duty import add_stack_cover

        args = {
            "stack_name": stack_name,
            "instance_id": instance_id,
            "clearance_m": clearance_m,
            "wall_m": wall_m,
        }

        def _run() -> dict[str, Any]:
            result = add_stack_cover(
                self.editor.assembly,
                stack_name,
                instance_id=instance_id,
                clearance_m=clearance_m,
                wall_m=wall_m,
            )
            if result.get("ok"):
                self.editor.revision += 1
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **result,
            }

        return self._tracked("add_stack_cover", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_disallow_structural_waiver")
    def set_disallow_structural_waiver(self, disallow: bool = True) -> dict[str, Any]:
        """Refuse structural waivers when true (analytic/FEA must pass)."""

        from .mechanism_duty import set_disallow_structural_waiver

        args = {"disallow": disallow}

        def _run() -> dict[str, Any]:
            payload = set_disallow_structural_waiver(self.editor.assembly, disallow)
            return {
                "ok": True,
                "session_id": self.session_id,
                **payload,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_disallow_structural_waiver", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_mechanism_duty")
    def check_mechanism_duty(self) -> dict[str, Any]:
        """Aggregate service + harness-ROM + support-cycle + structural rollup."""

        from .mechanism_duty import check_mechanism_duty

        def _run() -> dict[str, Any]:
            report = check_mechanism_duty(self.editor.assembly)
            return {
                "session_id": self.session_id,
                "scene_sha256": self.scene_sha256(),
                **report,
            }

        return self._tracked("check_mechanism_duty", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_power_architecture")
    def check_power_architecture(
        self,
        *,
        require_continuous_duty: bool | None = None,
        require_inrush: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate machine-scale power rails, duty, and PSU budget."""

        from .fabrication_readiness import get_fab_ready_contract
        from .power_architecture import evaluate_power_architecture

        contract = get_fab_ready_contract(self.editor.assembly)
        continuous = (
            contract.require_continuous_duty
            if require_continuous_duty is None
            else require_continuous_duty
        )
        inrush = contract.require_inrush if require_inrush is None else require_inrush
        args = {
            "require_continuous_duty": continuous,
            "require_inrush": inrush,
        }

        def _run() -> dict[str, Any]:
            report = evaluate_power_architecture(
                self.editor.assembly,
                require_continuous_duty=continuous,
                require_inrush=inrush,
            )
            payload = report.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_power_architecture", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_duty_schedule")
    def set_duty_schedule(
        self,
        phases: list[dict[str, Any]],
        *,
        source: str = "declared",
        status: str = "declared",
        note: str = "",
    ) -> dict[str, Any]:
        """Record the duty schedule used for continuous RMS sizing."""

        from .power_architecture import set_duty_schedule

        args = {
            "phases": phases,
            "source": source,
            "status": status,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            schedule = set_duty_schedule(
                self.editor.assembly,
                phases,
                source=source,
                status=status,  # type: ignore[arg-type]
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "duty_schedule": schedule.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_duty_schedule", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_converters")
    def set_converters(self, converters: list[dict[str, Any]]) -> dict[str, Any]:
        """Declare DC/DC converters bridging machine voltage rails."""

        from .power_architecture import set_converters

        args = {"converters": converters}

        def _run() -> dict[str, Any]:
            records = set_converters(self.editor.assembly, converters)
            return {
                "ok": True,
                "session_id": self.session_id,
                "converters": [item.model_dump(mode="json") for item in records],
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_converters", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_assembly_traveler")
    def check_assembly_traveler(
        self,
        *,
        require_bringup_pass: bool | None = None,
    ) -> dict[str, Any]:
        """Build/evaluate the assembly traveler and bring-up package."""

        from .assembly_traveler import build_assembly_traveler
        from .fabrication_readiness import get_fab_ready_contract

        contract = get_fab_ready_contract(self.editor.assembly)
        bringup = (
            contract.require_bringup_pass if require_bringup_pass is None else require_bringup_pass
        )
        args = {"require_bringup_pass": bringup}

        def _run() -> dict[str, Any]:
            package = build_assembly_traveler(self.editor.assembly, require_bringup_pass=bringup)
            payload = package.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_assembly_traveler", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.fastener_schedule")
    def fastener_schedule(
        self,
        *,
        property_class: str = "12.9",
        condition: str = "dry",
        store: bool = True,
    ) -> dict[str, Any]:
        """Derive every bolted joint from the design's modelled holes."""

        from .fasteners import fastener_schedule, store_fastener_schedule

        args = {
            "property_class": property_class,
            "condition": condition,
            "store": store,
        }

        def _run() -> dict[str, Any]:
            payload = fastener_schedule(
                self.editor.assembly,
                property_class=property_class,
                condition=condition,
            )
            if store:
                store_fastener_schedule(self.editor.assembly, payload)
            return {
                "ok": not payload["unspecified"],
                "session_id": self.session_id,
                **payload,
            }

        return self._tracked("fastener_schedule", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_fastener_torque")
    def set_fastener_torque(
        self,
        instance_id: str,
        torque_nm: float,
        *,
        source: str = "declared",
        note: str = "",
    ) -> dict[str, Any]:
        """Declare install torque for one fastener on the traveler."""

        from .assembly_traveler import set_fastener_torque

        args = {
            "instance_id": instance_id,
            "torque_nm": torque_nm,
            "source": source,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            spec = set_fastener_torque(
                self.editor.assembly,
                instance_id,
                torque_nm,
                source=source,
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "torque": spec.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_fastener_torque", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_adhesive")
    def set_adhesive(
        self,
        subject: str,
        product: str,
        *,
        step: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Declare an adhesive callout (missing unless specified)."""

        from .assembly_traveler import set_adhesive

        args = {
            "subject": subject,
            "product": product,
            "step": step,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            spec = set_adhesive(
                self.editor.assembly,
                subject=subject,
                product=product,
                step=step,
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "adhesive": spec.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_adhesive", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.write_traveler_package")
    def write_traveler_package(
        self,
        path: str,
        *,
        require_bringup_pass: bool | None = None,
    ) -> dict[str, Any]:
        """Write hashed traveler.md / traveler.json."""

        from .assembly_traveler import write_traveler_package
        from .fabrication_readiness import get_fab_ready_contract

        contract = get_fab_ready_contract(self.editor.assembly)
        bringup = (
            contract.require_bringup_pass if require_bringup_pass is None else require_bringup_pass
        )
        args = {"path": path, "require_bringup_pass": bringup}

        def _run() -> dict[str, Any]:
            result = write_traveler_package(
                self.editor.assembly,
                path,
                require_bringup_pass=bringup,
            )
            result["ok"] = True
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("write_traveler_package", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.seed_bringup_requirements")
    def seed_bringup_requirements(self, *, replace: bool = False) -> dict[str, Any]:
        """Attach bring-up checklist requirement kinds to the design."""

        from .assembly_traveler import seed_bringup_requirements

        args = {"replace": replace}

        def _run() -> dict[str, Any]:
            checklist = seed_bringup_requirements(self.editor.assembly, replace=replace)
            return {
                "ok": True,
                "session_id": self.session_id,
                "bringup_requirements": checklist,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("seed_bringup_requirements", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.emit_release_bundle")
    def emit_release_bundle(
        self,
        *,
        subsystem: str = "",
        contract: dict[str, Any] | None = None,
        allow_refuse: bool = True,
        write_path: str | None = None,
    ) -> dict[str, Any]:
        """Emit a hashed release bundle or refuse with causes (Part 9)."""

        from .release_bundle import (
            ReleaseContract,
            emit_release_bundle,
            set_release_contract,
            write_release_bundle,
        )

        args = {
            "subsystem": subsystem,
            "contract": contract,
            "allow_refuse": allow_refuse,
            "write_path": write_path,
        }

        def _run() -> dict[str, Any]:
            release_contract = None
            if contract is not None:
                release_contract = ReleaseContract.model_validate(contract)
                set_release_contract(self.editor.assembly, release_contract)
            if write_path:
                result = write_release_bundle(
                    self.editor.assembly,
                    write_path,
                    contract=release_contract,
                    subsystem=subsystem,
                )
                result["session_id"] = self.session_id
                result["scene_sha256"] = self.scene_sha256()
                return result
            bundle = emit_release_bundle(
                self.editor.assembly,
                contract=release_contract,
                subsystem=subsystem,
                allow_refuse=allow_refuse,
            )
            payload = bundle.as_dict()
            payload["ok"] = bool(payload.get("released"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("emit_release_bundle", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_locomotion_research")
    def check_locomotion_research(self) -> dict[str, Any]:
        """Optional Part-10 research rollup — never required for fab_ready."""

        from .locomotion_research import evaluate_locomotion_research

        def _run() -> dict[str, Any]:
            report = evaluate_locomotion_research(self.editor.assembly)
            payload = report.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("check_locomotion_research", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_friction_id_evidence")
    def set_friction_id_evidence(
        self,
        *,
        status: str = "declared",
        coulomb_mu: float | None = None,
        viscous: float | None = None,
        source: str = "",
        note: str = "",
        content_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Record friction / plant-ID campaign evidence (Part 10a)."""

        from .locomotion_research import set_friction_id_evidence

        args = {
            "status": status,
            "coulomb_mu": coulomb_mu,
            "viscous": viscous,
            "source": source,
            "note": note,
            "content_sha256": content_sha256,
        }

        def _run() -> dict[str, Any]:
            campaign = set_friction_id_evidence(
                self.editor.assembly,
                status=status,  # type: ignore[arg-type]
                coulomb_mu=coulomb_mu,
                viscous=viscous,
                source=source,
                note=note,
                content_sha256=content_sha256,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "friction_id_campaign": campaign.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_friction_id_evidence", args, _run)

    # -- prediction ledger, maturity, and citations --------------------- #

    @gated("physical_agent.hardware.design_session.DesignSession.record_prediction")
    def record_prediction(
        self,
        *,
        subject: str,
        quantity: str,
        expected: float,
        unit: str,
        basis: str,
        tolerance: float = 0.10,
        note: str = "",
    ) -> dict[str, Any]:
        """Record what a model expects, before the answer is known."""

        from .ledger import record_prediction as _record

        args = {
            "subject": subject, "quantity": quantity, "expected": expected,
            "unit": unit, "basis": basis, "tolerance": tolerance, "note": note,
        }

        def _run() -> dict[str, Any]:
            prediction = _record(
                self.editor.assembly, subject=subject, quantity=quantity,
                expected=expected, unit=unit, basis=basis,
                tolerance=tolerance, note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "prediction": prediction.model_dump(mode="json"),
            }

        return self._tracked("record_prediction", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.record_measurement")
    def record_measurement(
        self,
        *,
        subject: str,
        quantity: str,
        value: float,
        unit: str,
        method: str = "bench_test",
        uncertainty: float = 0.0,
        content_sha256: str = "",
        source: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Record what actually happened, with the artifact behind it."""

        from .ledger import ledger_summary
        from .ledger import record_measurement as _record

        args = {
            "subject": subject, "quantity": quantity, "value": value,
            "unit": unit, "method": method, "uncertainty": uncertainty,
            "content_sha256": content_sha256, "source": source, "note": note,
        }

        def _run() -> dict[str, Any]:
            measurement = _record(
                self.editor.assembly, subject=subject, quantity=quantity,
                value=value, unit=unit, method=method,  # type: ignore[arg-type]
                uncertainty=uncertainty, content_sha256=content_sha256,
                source=source, note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "measurement": measurement.model_dump(mode="json"),
                "evidence_status": measurement.evidence_status,
                "ledger": ledger_summary(self.editor.assembly),
            }

        return self._tracked("record_measurement", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.reconcile_predictions")
    def reconcile_predictions(self) -> dict[str, Any]:
        """Score every prediction that has since been measured."""

        from .ledger import ledger_summary

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                "session_id": self.session_id,
                **ledger_summary(self.editor.assembly),
            }

        return self._tracked("reconcile_predictions", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_maturity")
    def check_maturity(self, stage: str = "concept") -> dict[str, Any]:
        """Grade the design against one stage's evidence contract."""

        from .maturity import maturity_summary

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                "session_id": self.session_id,
                **maturity_summary(self.editor.assembly, stage),  # type: ignore[arg-type]
            }

        return self._tracked("check_maturity", {"stage": stage}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.cite_computation")
    def cite_computation(
        self,
        *,
        subject: str,
        quantity: str,
        value: float,
        unit: str,
        reference_id: str,
        locator: str,
        assumptions: list[str] | None = None,
        method: str = "computed",
        excerpt: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Attach a reference and its assumptions to a computed value."""

        from .references import cite_computation as _cite

        args = {
            "subject": subject, "quantity": quantity, "value": value,
            "unit": unit, "reference_id": reference_id, "locator": locator,
            "assumptions": list(assumptions or []), "method": method,
            "excerpt": excerpt, "note": note,
        }

        def _run() -> dict[str, Any]:
            citation = _cite(
                self.editor.assembly, subject=subject, quantity=quantity,
                value=value, unit=unit, reference_id=reference_id,
                locator=locator, assumptions=list(assumptions or []),
                method=method,  # type: ignore[arg-type]
                excerpt=excerpt, asserted_by="session", note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "citation": citation.as_dict(),
            }

        return self._tracked("cite_computation", args, _run)

    def list_citations(self) -> dict[str, Any]:
        """Every cited computation, and the reference shelf."""

        from .references import citation_summary

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                "session_id": self.session_id,
                **citation_summary(self.editor.assembly),
            }

        return self._tracked("list_citations", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_dfm")
    def check_dfm(
        self,
        features: list[dict[str, Any]],
        process: str = "machining",
        *,
        subject: str = "",
    ) -> dict[str, Any]:
        """Screen declared features against one manufacturing process.

        Naming a ``subject`` records the result against that instance, which is
        what lets the ``dfm_closed`` fabrication gate consult it later. Without
        a subject the screen is a one-off answer and nothing remembers it.
        """

        from .dfm import Feature, record_dfm_review
        from .dfm import check_dfm as _check

        args = {"features": features, "process": process, "subject": subject}

        def _run() -> dict[str, Any]:
            typed = [Feature.model_validate(item) for item in features]
            report = _check(typed, process)  # type: ignore[arg-type]
            payload = {"ok": True, "session_id": self.session_id, **report.as_dict()}
            if subject:
                payload["recorded_for"] = subject
                record_dfm_review(self.editor.assembly, subject, report)
            return payload

        return self._tracked("check_dfm", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_thermal_fits")
    def check_thermal_fits(self, temperature_c: float = 60.0) -> dict[str, Any]:
        """Re-evaluate declared ISO 286 fits at operating temperature."""

        from .coupled import check_thermal_fits as _check

        def _run() -> dict[str, Any]:
            report = _check(self.editor.assembly, temperature_c)
            return {"ok": True, "session_id": self.session_id, **report.as_dict()}

        return self._tracked(
            "check_thermal_fits", {"temperature_c": temperature_c}, _run
        )

    @gated("physical_agent.hardware.design_session.DesignSession.bind_joint_limits_hdl")
    def bind_joint_limits_hdl(self) -> dict[str, Any]:
        """Bind this design's joint limits to the control HDL.

        Named apart from ``bind_control_hdl``, which binds logical *signals* to
        the top-level ports. Both feed the same RTL and they are different
        jobs, so sharing a name meant this one silently replaced the other on
        the class — the signal binder was still reachable over MCP and gone
        from the session.
        """

        from physical_agent.hdl.design_bind import bind_joints

        def _run() -> dict[str, Any]:
            report = bind_joints(self.editor.assembly)
            return {"ok": report.ok, "session_id": self.session_id, **report.as_dict()}

        return self._tracked("bind_joint_limits_hdl", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.refactor_impact")
    def refactor_impact(self, instance_id: str) -> dict[str, Any]:
        """What refers to an instance, without changing anything."""

        from .refactor import impact

        def _run() -> dict[str, Any]:
            report = impact(self.editor.assembly, instance_id)
            return {"ok": not report.problems, "session_id": self.session_id,
                    **report.as_dict()}

        return self._tracked("refactor_impact", {"instance_id": instance_id}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.rename_instance")
    def rename_instance(
        self, old: str, new: str, *, allow_unclassified: bool = False
    ) -> dict[str, Any]:
        """Rename an instance and everything that refers to it."""

        from .refactor import rename_instance as _rename

        args = {"old": old, "new": new, "allow_unclassified": allow_unclassified}

        def _run() -> dict[str, Any]:
            report = _rename(
                self.editor.assembly, old, new,
                allow_unclassified=allow_unclassified,
            )
            return {"ok": report.applied, "session_id": self.session_id,
                    **report.as_dict()}

        return self._tracked("rename_instance", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_modes")
    def check_modes(
        self,
        nodes: list[dict[str, Any]],
        members: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        supports: list[dict[str, Any]],
        *,
        count: int = 6,
        excitations: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Natural frequencies of a frame, and any excitation near one.

        Takes the frame model explicitly, the same way ``solve_frame`` does.
        Franklin has no extractor from an assembly to a frame idealisation —
        deciding which instances are structural members, where the nodes are
        and what restrains them is a modelling judgement, and guessing it would
        produce confident frequencies for a structure nobody described.
        """

        from .modal import solve_modes

        args = {
            "nodes": nodes, "members": members, "sections": sections,
            "supports": supports, "count": count,
            "excitations": dict(excitations or {}),
        }

        def _run() -> dict[str, Any]:
            report = solve_modes(
                nodes, members, sections, supports, count=count,
                excitations=dict(excitations or {}),
            )
            return {"ok": True, "session_id": self.session_id, **report.as_dict()}

        return self._tracked("check_modes", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_board")
    def check_board(
        self,
        traces: list[dict[str, Any]],
        vias: list[dict[str, Any]] | None = None,
        *,
        mains: bool = False,
    ) -> dict[str, Any]:
        """Screen board copper against IPC-2221 and spacing tables."""

        from .pcb import Trace, Via
        from .pcb import check_board as _check

        args = {"traces": traces, "vias": vias or [], "mains": mains}

        def _run() -> dict[str, Any]:
            report = _check(
                [Trace.model_validate(item) for item in traces],
                [Via.model_validate(item) for item in (vias or [])],
                mains=mains,
            )
            return {"ok": True, "session_id": self.session_id, **report.as_dict()}

        return self._tracked("check_board", args, _run)

    def explain_value(self, subject: str, quantity: str) -> dict[str, Any]:
        """Trace a value back to the inputs and relations that produced it."""

        from .explain import explain_summary

        args = {"subject": subject, "quantity": quantity}

        def _run() -> dict[str, Any]:
            return {"ok": True, "session_id": self.session_id,
                    **explain_summary(self.editor.assembly, subject, quantity)}

        return self._tracked("explain_value", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_supply")
    def check_supply(self) -> dict[str, Any]:
        """Which parts are a procurement risk, and which nobody has checked."""

        from .lifecycle import check_supply as _check

        def _run() -> dict[str, Any]:
            return {"session_id": self.session_id, **_check(self.editor.assembly)}

        return self._tracked("check_supply", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_service_access")
    def check_service_access(
        self, instance_id: str, *, direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    ) -> dict[str, Any]:
        """Can this component be withdrawn without fouling its neighbours?"""

        from .lifecycle import check_service_access as _check

        args = {"instance_id": instance_id, "direction": list(direction)}

        def _run() -> dict[str, Any]:
            return {"session_id": self.session_id,
                    **_check(self.editor.assembly, instance_id, direction=direction)}

        return self._tracked("check_service_access", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.ingest_telemetry")
    def ingest_telemetry(
        self,
        *,
        subject: str,
        quantity: str,
        samples: list[float],
        unit: str,
        content_sha256: str,
        source: str = "",
    ) -> dict[str, Any]:
        """Fold a running machine's log into the prediction ledger."""

        from .lifecycle import ingest_telemetry as _ingest

        args = {"subject": subject, "quantity": quantity,
                "samples": list(samples), "unit": unit,
                "content_sha256": content_sha256, "source": source}

        def _run() -> dict[str, Any]:
            return {"session_id": self.session_id,
                    **_ingest(self.editor.assembly, subject=subject,
                              quantity=quantity, samples=list(samples), unit=unit,
                              content_sha256=content_sha256, source=source)}

        return self._tracked("ingest_telemetry", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.search_references")
    def search_references(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        """Search the local corpus for a locator a citation can use."""

        from .retrieval import search as _search

        def _run() -> dict[str, Any]:
            return {"ok": True, "session_id": self.session_id,
                    **_search(query, limit=limit).as_dict()}

        return self._tracked("search_references", {"query": query, "limit": limit}, _run)

    def describe_scene(self, *, relate_to: str = "") -> dict[str, Any]:
        """What the 3D scene looks like, for a caller that cannot see it."""

        from .scene_report import scene_summary

        args = {"relate_to": relate_to}

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                "session_id": self.session_id,
                **scene_summary(self.editor.assembly, relate_to=relate_to or None),
            }

        return self._tracked("describe_scene", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_acoustics")
    def check_acoustics(
        self,
        *,
        rotor_speed_rpm: float,
        blade_count: int = 2,
        diameter_m: float = 0.0,
        thrust_n: float = 0.0,
        rotor_count: int = 4,
    ) -> dict[str, Any]:
        """Blade-passage tones and an estimated level for the rotors."""

        from .vibro_acoustics import rotor_noise

        args = {"rotor_speed_rpm": rotor_speed_rpm, "blade_count": blade_count,
                "diameter_m": diameter_m, "thrust_n": thrust_n,
                "rotor_count": rotor_count}

        def _run() -> dict[str, Any]:
            noise = rotor_noise(
                rotor_speed_rpm=rotor_speed_rpm, blade_count=blade_count,
                diameter_m=diameter_m, thrust_n=thrust_n,
            )
            payload = noise.as_dict()
            # Incoherent rotors add on power, not pressure.
            import math as _math

            payload["fleet_db_at_1m"] = (
                noise.sound_pressure_db_at_1m + 10.0 * _math.log10(max(rotor_count, 1))
            )
            payload["rotor_count"] = rotor_count
            return {"ok": True, "session_id": self.session_id, **payload}

        return self._tracked("check_acoustics", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_damped_modes")
    def check_damped_modes(
        self,
        frequencies_hz: list[float],
        *,
        structure: str = "printed_polymer",
        excitations: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Attach damping to modal frequencies and check excitation clearance."""

        from .vibro_acoustics import check_resonance_separation, damp_modes

        args = {"frequencies_hz": list(frequencies_hz), "structure": structure,
                "excitations": dict(excitations or {})}

        def _run() -> dict[str, Any]:
            modes = damp_modes(list(frequencies_hz), structure=structure)
            payload = check_resonance_separation(modes, dict(excitations or {}))
            payload["modes"] = [item.as_dict() for item in modes]
            return {"ok": True, "session_id": self.session_id, **payload}

        return self._tracked("check_damped_modes", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_step_schedule")
    def run_step_schedule(
        self,
        phases: list[dict[str, Any]] | None = None,
        *,
        tip_tilt_deg: float = 20.0,
        min_support_margin_m: float = 0.01,
        settle_fraction: float = 0.6,
    ) -> dict[str, Any]:
        """Open-loop step schedule with stricter judges (Part 10b)."""

        from .locomotion_research import run_step_schedule

        args = {
            "phases": phases,
            "tip_tilt_deg": tip_tilt_deg,
            "min_support_margin_m": min_support_margin_m,
            "settle_fraction": settle_fraction,
        }

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.free_standing:
                return {
                    "ok": False,
                    "passed": False,
                    "evaluated": False,
                    "error": "run_step_schedule requires a free-standing assembly",
                    "session_id": self.session_id,
                    "scene_sha256": self.scene_sha256(),
                }
            payload = run_step_schedule(
                self.editor.assembly,
                phases,
                tip_tilt_deg=tip_tilt_deg,
                min_support_margin_m=min_support_margin_m,
                settle_fraction=settle_fraction,
            )
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("run_step_schedule", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.solve_balance_controller")
    def solve_balance_controller(self, request: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke the active WBC/MPC adapter seam (default: unevaluated)."""

        from .locomotion_research import solve_balance_controller

        args = {"request": request}

        def _run() -> dict[str, Any]:
            result = solve_balance_controller(self.editor.assembly, request)
            payload = result.as_dict()
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("solve_balance_controller", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_balance_controller")
    def run_balance_controller(
        self,
        *,
        duration_s: float = 1.5,
        push_n: list[float] | None = None,
        push_at_s: float = 0.4,
        torque_limit_nm: float = 200.0,
        friction: float = 0.7,
        target_com_xy_m: list[float] | None = None,
        speed_factor: float = 0.0,
        control_rate_hz: float = 250.0,
    ) -> dict[str, Any]:
        """Torque-level balance controller with optional wall-clock pacing."""

        from .wbc import run_balance_controller

        args = {
            "duration_s": duration_s,
            "push_n": push_n,
            "push_at_s": push_at_s,
            "torque_limit_nm": torque_limit_nm,
            "friction": friction,
            "target_com_xy_m": target_com_xy_m,
            "speed_factor": speed_factor,
            "control_rate_hz": control_rate_hz,
        }

        def _run() -> dict[str, Any]:
            report = run_balance_controller(
                self.editor.assembly,
                duration_s=duration_s,
                push_n=tuple(push_n or (0.0, 0.0, 0.0)),  # type: ignore[arg-type]
                push_at_s=push_at_s,
                torque_limit_nm=torque_limit_nm,
                friction=friction,
                target_com_xy_m=(
                    tuple(target_com_xy_m) if target_com_xy_m else None  # type: ignore[arg-type]
                ),
                speed_factor=speed_factor,
                control_rate_hz=control_rate_hz,
            )
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("run_balance_controller", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_locomotion_sim")
    def run_locomotion_sim(
        self,
        phases: list[dict[str, Any]] | None = None,
        *,
        speed_factor: float = 0.0,
        control_rate_hz: float = 250.0,
        torque_limit_nm: float = 200.0,
        friction: float = 0.7,
        lateral_m: float = 0.03,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Continuous closed-loop CoM schedule locomotion sim."""

        from .locomotion_sim import default_weight_shift_schedule, run_locomotion_sim

        args = {
            "phases": phases,
            "speed_factor": speed_factor,
            "control_rate_hz": control_rate_hz,
            "torque_limit_nm": torque_limit_nm,
            "friction": friction,
            "lateral_m": lateral_m,
            "seed": seed,
        }

        def _run() -> dict[str, Any]:
            schedule = phases
            if schedule is None:
                schedule = [
                    item.model_dump(mode="json")
                    for item in default_weight_shift_schedule(lateral_m=lateral_m)
                ]
            report = run_locomotion_sim(
                self.editor.assembly,
                schedule,
                speed_factor=speed_factor,
                control_rate_hz=control_rate_hz,
                torque_limit_nm=torque_limit_nm,
                friction=friction,
                seed=seed,
            )
            report["session_id"] = self.session_id
            report["scene_sha256"] = self.scene_sha256()
            return report

        return self._tracked("run_locomotion_sim", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_contact_dynamics")
    def run_contact_dynamics(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run contact-rich MuJoCo dynamics on the live assembly."""

        from .contact_dynamics import run_contact_dynamics

        args = {"config": config or {}}

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.instances:
                return {"ok": False, "status": "empty_design", "physical_validation": False}
            payload = run_contact_dynamics(self.editor.assembly, config)
            payload["ok"] = bool(payload.get("status") == "simulated")
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("run_contact_dynamics", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_gait_mpc")
    def run_gait_mpc(
        self,
        phases: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
        *,
        validate_rollout: bool = True,
        speed_factor: float = 0.0,
    ) -> dict[str, Any]:
        """Plan and optionally replay a general centroidal MPC schedule."""

        from .gait_mpc import run_gait_mpc

        args = {
            "phases": phases,
            "config": config or {},
            "validate_rollout": validate_rollout,
            "speed_factor": speed_factor,
        }

        def _run() -> dict[str, Any]:
            payload = run_gait_mpc(
                phases,
                config,
                assembly=self.editor.assembly,
                validate_rollout=validate_rollout,
                speed_factor=speed_factor,
            )
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("run_gait_mpc", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.generate_manufacturing_cad")
    def generate_manufacturing_cad(
        self, config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Generate a per-part detailed-CAD candidate package."""

        from .manufacturing_cad import generate_manufacturing_cad_package

        args = {"config": config or {}}

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.instances:
                return {"ok": False, "status": "empty_design", "physical_validation": False}
            from physical_agent.safety import load_config, resolve_output_path

            package_config = dict(config or {})
            requested = package_config.get(
                "output_dir",
                self.workspace / "artifacts" / "manufacturing_cad",
            )
            package_config["output_dir"] = str(
                resolve_output_path(requested, load_config(), root=self.workspace.resolve())
            )
            payload = generate_manufacturing_cad_package(
                self.editor.assembly, package_config
            )
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("generate_manufacturing_cad", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.run_hil_session")
    def run_hil_session(
        self,
        commands: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a bounded software-HIL command/telemetry loop."""

        from .hil import HILConfig, MuJoCoHILAdapter, run_hil_session

        args = {"commands": commands, "config": config or {}}

        def _run() -> dict[str, Any]:
            if not self.editor.assembly.instances:
                return {"ok": False, "status": "empty_design", "physical_validation": False}
            resolved = HILConfig.model_validate(config or {})
            adapter = MuJoCoHILAdapter(self.editor.assembly)
            payload = run_hil_session(adapter, commands, resolved)
            payload["ok"] = bool(payload.get("passed"))
            payload["session_id"] = self.session_id
            payload["scene_sha256"] = self.scene_sha256()
            return payload

        return self._tracked("run_hil_session", args, _run)

    def list_balance_adapters(self) -> dict[str, Any]:
        """List registered balance-controller adapters (Part 10c)."""

        from .locomotion_research import list_balance_adapters

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                "session_id": self.session_id,
                "adapters": list_balance_adapters(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("list_balance_adapters", {}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_balance_adapter")
    def set_balance_adapter(self, adapter_id: str) -> dict[str, Any]:
        """Select one registered controller for this server process."""

        from .locomotion_research import list_balance_adapters, set_active_balance_adapter

        args = {"adapter_id": adapter_id}

        def _run() -> dict[str, Any]:
            set_active_balance_adapter(adapter_id)
            return {
                "ok": True,
                "session_id": self.session_id,
                "adapter_id": adapter_id,
                "adapters": list_balance_adapters(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_balance_adapter", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_hil_sensor_evidence")
    def set_hil_sensor_evidence(
        self,
        *,
        status: str = "declared",
        content_sha256: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Attach HIL/calibrated sensor evidence status (Part 10d)."""

        from .locomotion_research import set_hil_sensor_evidence

        args = {
            "status": status,
            "content_sha256": content_sha256,
            "note": note,
        }

        def _run() -> dict[str, Any]:
            bundle = set_hil_sensor_evidence(
                self.editor.assembly,
                status=status,  # type: ignore[arg-type]
                content_sha256=content_sha256,
                note=note,
            )
            return {
                "ok": True,
                "session_id": self.session_id,
                "hil_sensors": bundle.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_hil_sensor_evidence", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.export_assembly_build_package")
    def export_assembly_build_package(
        self,
        path: str,
        *,
        include_balance: bool = True,
    ) -> dict[str, Any]:
        """Write a hashed shop package for the live assembly."""

        from .assembly_build import write_assembly_build_package
        from .requirements import check_requirements, get_requirements

        args = {"path": path, "include_balance": include_balance}

        def _run() -> dict[str, Any]:
            balance = None
            if include_balance and self.last_free_base is not None:
                balance = self.last_free_base.get("motion_balance")
            requirements = None
            if get_requirements(self.editor.assembly):
                requirements = check_requirements(self.editor.assembly, fast=True).as_dict()
            result = write_assembly_build_package(
                self.editor.assembly,
                path,
                balance=balance,
                requirements=requirements,
            )
            result["ok"] = True
            result["session_id"] = self.session_id
            result["scene_sha256"] = self.scene_sha256()
            return result

        return self._tracked("export_assembly_build_package", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_fabrication_readiness")
    def check_fabrication_readiness(
        self,
        *,
        subsystem: str = "",
        contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate Part-0 fab-ready gates; kit-only is never fab_ready alone."""

        from .fabrication_readiness import (
            FabReadyContract,
            evaluate_fabrication_readiness,
            set_fab_ready_contract,
        )

        args = {"subsystem": subsystem, "contract": contract}
        try:
            if contract is not None:
                set_fab_ready_contract(
                    self.editor.assembly, FabReadyContract.model_validate(contract)
                )
            report = evaluate_fabrication_readiness(
                self.editor.assembly,
                contract=(
                    FabReadyContract.model_validate(contract) if contract is not None else None
                ),
                subsystem=subsystem,
            )
        except Exception as exc:
            self._record("check_fabrication_readiness", args, ok=False, error=str(exc))
            raise
        payload = report.as_dict()
        payload["ok"] = bool(payload.get("fab_ready"))
        payload["session_id"] = self.session_id
        payload["scene_sha256"] = self.scene_sha256()
        error = None
        if not payload["ok"]:
            causes = list(payload.get("causes") or [])
            error = "; ".join(causes) or "fabrication readiness failed"
        self._record(
            "check_fabrication_readiness",
            args,
            ok=bool(payload["ok"]),
            error=error,
        )
        return payload

    @gated("physical_agent.hardware.design_session.DesignSession.set_release_detail_records")
    def set_release_detail_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Attach revisioned detailed-CAD evidence for fabricated instances."""

        from .release_detail import check_release_detail, set_release_detail_records

        args = {"records": records}

        def _run() -> dict[str, Any]:
            set_release_detail_records(self.editor.assembly, records)
            report = check_release_detail(self.editor.assembly)
            return {
                "ok": True,
                "session_id": self.session_id,
                "release_detail": report,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_release_detail_records", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_release_detail")
    def check_release_detail(self) -> dict[str, Any]:
        """Check detailed-CAD release evidence without claiming physical validation."""

        from .release_detail import check_release_detail

        args: dict[str, Any] = {}
        try:
            report = check_release_detail(self.editor.assembly)
        except Exception as exc:
            self._record("check_release_detail", args, ok=False, error=str(exc))
            raise
        payload = {
            "ok": bool(report["passed"]),
            "session_id": self.session_id,
            "scene_sha256": self.scene_sha256(),
            "release_detail": report,
        }
        self._record(
            "check_release_detail",
            args,
            ok=bool(payload["ok"]),
            error=None if payload["ok"] else "; ".join(report["causes"]),
        )
        return payload

    @gated("physical_agent.hardware.design_session.DesignSession.set_joint")
    def set_joint(self, instance_id: str, value: float) -> dict[str, Any]:
        """Move one joint to a value, clamped to its declared limits."""

        from .motion import set_pose

        args = {"instance_id": instance_id, "value": float(value)}

        def _run() -> dict[str, Any]:
            pose = set_pose(self.editor.assembly, instance_id, value)
            self.editor.revision += 1
            return {
                "ok": True,
                "instance_id": instance_id,
                "pose": pose,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("set_joint", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.solve_inverse_kinematics")
    def solve_inverse_kinematics(
        self,
        instance_id: str,
        target_m: tuple[float, float, float],
        *,
        avoid_self_collision: bool = True,
        restarts: int = 8,
        preferred_joints: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Joint values that put a part at a world point (recorded)."""

        from .kinematics import solve_ik

        args = {
            "instance_id": instance_id,
            "target_m": [float(v) for v in target_m],
            "avoid_self_collision": avoid_self_collision,
            "restarts": restarts,
            "preferred_joints": dict(preferred_joints or {}),
        }

        def _run() -> dict[str, Any]:
            result = solve_ik(
                self.editor.assembly,
                instance_id,
                (float(target_m[0]), float(target_m[1]), float(target_m[2])),
                avoid_self_collision=avoid_self_collision,
                restarts=restarts,
                preferred_joints=preferred_joints,
            )
            return {
                "ok": result.converged,
                "session_id": self.session_id,
                **result.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("solve_inverse_kinematics", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.check_motion_path")
    def check_motion_path(
        self,
        targets: dict[str, float] | None = None,
        *,
        samples: int = 17,
        metric: str = "mass_matrix",
    ) -> dict[str, Any]:
        """Plan a geodesic to ``targets`` and sample it for contacts."""

        from .path_planning import current_configuration, plan_motion_path

        if metric not in {"mass_matrix", "euclidean"}:
            raise ValueError("metric must be 'mass_matrix' or 'euclidean'")
        args = {
            "targets": {key: float(value) for key, value in (targets or {}).items()},
            "samples": samples,
            "metric": metric,
        }

        def _run() -> dict[str, Any]:
            plan = plan_motion_path(
                self.editor.assembly,
                current_configuration(self.editor.assembly),
                args["targets"] or None,
                samples=samples,
                metric=metric,  # type: ignore[arg-type]
            )
            return {
                "ok": plan.collision_free,
                "session_id": self.session_id,
                **plan.as_dict(),
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("check_motion_path", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.place_part_at")
    def place_part_at(
        self,
        instance_id: str,
        target_m: tuple[float, float, float],
        *,
        tolerance_m: float = 0.002,
        commit: bool = True,
        samples: int = 4000,
    ) -> dict[str, Any]:
        """IK → path check → MuJoCo move; optionally commit reached poses."""

        from .motion import set_pose
        from .robotics import run_placement_task

        args = {
            "instance_id": instance_id,
            "target_m": [float(v) for v in target_m],
            "tolerance_m": tolerance_m,
            "commit": commit,
        }

        def _run() -> dict[str, Any]:
            attempt = run_placement_task(
                self.editor.assembly,
                instance_id,
                (float(target_m[0]), float(target_m[1]), float(target_m[2])),
                tolerance_m=tolerance_m,
                samples=samples,
            )
            committed: dict[str, float] = {}
            if commit and attempt.passed and attempt.commanded:
                for child, value in attempt.commanded.items():
                    committed[child] = set_pose(self.editor.assembly, child, float(value))
                self.editor.revision += 1
            return {
                "ok": attempt.passed,
                "session_id": self.session_id,
                **attempt.as_dict(),
                "committed": bool(commit and attempt.passed),
                "committed_poses": committed,
                "scene_sha256": self.scene_sha256(),
            }

        return self._tracked("place_part_at", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.build_guide")
    def build_guide(self) -> dict[str, Any]:
        from .sequence import build_guide_markdown, plan_build

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        plan = plan_build(self.editor.assembly)
        text = build_guide_markdown(self.editor.assembly, plan)
        result = {
            "ok": plan.passed,
            "session_id": self.session_id,
            "markdown": text,
            "build_plan": plan.as_dict(),
            "scene_sha256": self.scene_sha256(),
        }
        self._record("build_guide_session", {}, ok=True)
        return result

    @gated("physical_agent.hardware.design_session.DesignSession.shopping_list")
    def shopping_list(self) -> dict[str, Any]:
        from .sourcing import (
            shopping_list as build_shopping_list,
        )
        from .sourcing import shopping_list_markdown

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        payload = build_shopping_list(self.editor.assembly)
        result = {
            "ok": payload["complete"],
            "session_id": self.session_id,
            **payload,
            "markdown": shopping_list_markdown(self.editor.assembly),
            "scene_sha256": self.scene_sha256(),
        }
        self._record("shopping_list_session", {}, ok=True)
        return result

    @gated("physical_agent.hardware.design_session.DesignSession.export_step")
    def export_step(self, path: str | Path | None = None) -> dict[str, Any]:
        from .cad_export import export_assembly_step

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        if path is None:
            slug = (
                "".join(c if c.isalnum() else "_" for c in self.editor.assembly.name.lower()).strip(
                    "_"
                )
                or "untitled"
            )
            path = self.workspace / "artifacts" / "exports" / f"{slug}.step"
        result = export_assembly_step(self.editor.assembly, path)
        from .fab_records import record_exports_from_step_result

        recorded = record_exports_from_step_result(self.editor.assembly, result)
        out = {
            "ok": True,
            "session_id": self.session_id,
            **result,
            "recorded_export_instances": recorded,
        }
        self._record("export_design_step", {"path": str(path)}, ok=True)
        return out

    @gated("physical_agent.hardware.design_session.DesignSession.export_stl")
    def export_stl(
        self,
        path: str | Path | None = None,
        *,
        mode: str = "assembly",
        linear_deflection: float = 0.1,
        angular_deflection: float = 0.5,
        binary: bool = True,
    ) -> dict[str, Any]:
        """Compile the live design to STL (mm). STEP/JSON remain authoritative."""

        from physical_agent.safety import load_config, resolve_output_path

        from .fab_records import record_exports_from_stl_result
        from .stl_export import export_assembly_stl

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        slug = (
            "".join(c if c.isalnum() else "_" for c in self.editor.assembly.name.lower()).strip("_")
            or "untitled"
        )
        if path is None:
            if mode == "parts":
                path = self.workspace / "artifacts" / "exports" / slug
            else:
                path = self.workspace / "artifacts" / "exports" / f"{slug}.stl"
        # Keep writes inside configured allowlisted roots (artifacts/, runs/).
        resolved = resolve_output_path(path, load_config(), root=self.workspace.resolve())
        result = export_assembly_stl(
            self.editor.assembly,
            resolved,
            mode=mode,  # type: ignore[arg-type]
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
            binary=binary,
        )
        recorded = record_exports_from_stl_result(self.editor.assembly, result)
        out = {
            "session_id": self.session_id,
            **result,
            "recorded_export_instances": recorded,
        }
        self._record(
            "export_design_stl",
            {
                "path": str(resolved),
                "mode": mode,
                "linear_deflection": linear_deflection,
                "angular_deflection": angular_deflection,
                "binary": binary,
            },
            ok=bool(result.get("ok")),
        )
        return out

    @gated("physical_agent.hardware.design_session.DesignSession.export_dxf")
    def export_dxf(
        self,
        path: str | Path | None = None,
        *,
        include_all: bool = False,
        kerf_m: float = 0.0,
    ) -> dict[str, Any]:
        """Export millimetre XY DXF profiles for flat parts (laser/router handoff).

        DXF is estimated 2D geometry from authored solids and hole ports — not
        a CAM toolpath and not physical validation. Optional kerf_m insets by
        kerf/2. STEP/JSON remain the engineering source; STL remains the mesh
        compile output.
        """

        from physical_agent.safety import load_config, resolve_output_path

        from .cad_export import export_assembly_dxf

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        slug = (
            "".join(c if c.isalnum() else "_" for c in self.editor.assembly.name.lower()).strip(
                "_"
            )
            or "untitled"
        )
        if path is None:
            path = self.workspace / "artifacts" / "exports" / f"{slug}.dxf"
        resolved = resolve_output_path(path, load_config(), root=self.workspace.resolve())
        result = export_assembly_dxf(
            self.editor.assembly,
            resolved,
            include_all=include_all,
            kerf_m=kerf_m,
        )
        out = {
            "ok": True,
            "session_id": self.session_id,
            **result,
        }
        self._record(
            "export_design_dxf",
            {"path": str(resolved), "include_all": include_all, "kerf_m": kerf_m},
            ok=bool(result.get("ok")),
        )
        return out

    @gated("physical_agent.hardware.design_session.DesignSession.export_urdf")
    def export_urdf(
        self, path: str | Path | None = None, *, xacro: bool = False
    ) -> dict[str, Any]:
        """Export the live mate tree as estimated URDF (AABB collision)."""

        from physical_agent.safety import load_config, resolve_output_path

        from .urdf_export import export_assembly_urdf

        if not self.editor.assembly.instances:
            raise EditorError("design is empty")
        slug = (
            "".join(c if c.isalnum() else "_" for c in self.editor.assembly.name.lower()).strip(
                "_"
            )
            or "untitled"
        )
        if path is None:
            path = self.workspace / "artifacts" / "exports" / f"{slug}.urdf"
        resolved = resolve_output_path(path, load_config(), root=self.workspace.resolve())
        result = export_assembly_urdf(self.editor.assembly, resolved, xacro=xacro)
        out = {"ok": True, "session_id": self.session_id, **result}
        self._record(
            "export_design_urdf",
            {"path": str(resolved), "xacro": xacro},
            ok=bool(result.get("ok")),
        )
        return out

    @gated("physical_agent.hardware.design_session.DesignSession.assembly_product_tree")
    def assembly_product_tree(self) -> dict[str, Any]:
        from .assembly_tree import assembly_tree

        return self._tracked("assembly_product_tree", {}, lambda: assembly_tree(self.editor.assembly))

    @gated("physical_agent.hardware.design_session.DesignSession.exploded_view")
    def exploded_view(self, factor: float = 1.5) -> dict[str, Any]:
        from .exploded import exploded_transforms

        args = {"factor": factor}

        def _run() -> dict[str, Any]:
            return exploded_transforms(self.editor.assembly, factor=factor)

        return self._tracked("exploded_view", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.reorder_custom_features")
    def reorder_custom_features(self, part_id: str, ordered_ids: list[str]) -> dict[str, Any]:
        from .features import get_part_designs, rebuild_part_designs, save_part_design

        args = {"part_id": part_id, "ordered_ids": list(ordered_ids)}

        def _run() -> dict[str, Any]:
            designs = {item.id: item for item in get_part_designs(self.editor.assembly)}
            design = designs.get(part_id)
            if design is None:
                raise EditorError(f"no custom part design {part_id!r}")
            design.reorder_features(list(ordered_ids))
            save_part_design(self.editor.assembly, design)
            rebuild = rebuild_part_designs(self.editor.assembly)
            self.editor.revision += 1
            return {"ok": not rebuild.get("failed"), "part_id": part_id, "rebuild": rebuild}

        return self._tracked("reorder_custom_features", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.suppress_custom_feature")
    def suppress_custom_feature(
        self, part_id: str, feature_id: str, suppressed: bool = True
    ) -> dict[str, Any]:
        from .features import get_part_designs, rebuild_part_designs, save_part_design

        args = {"part_id": part_id, "feature_id": feature_id, "suppressed": suppressed}

        def _run() -> dict[str, Any]:
            designs = {item.id: item for item in get_part_designs(self.editor.assembly)}
            design = designs.get(part_id)
            if design is None:
                raise EditorError(f"no custom part design {part_id!r}")
            design.suppress_feature(feature_id, suppressed)
            save_part_design(self.editor.assembly, design)
            rebuild = rebuild_part_designs(self.editor.assembly)
            self.editor.revision += 1
            return {
                "ok": not rebuild.get("failed"),
                "part_id": part_id,
                "feature_id": feature_id,
                "suppressed": suppressed,
                "rebuild": rebuild,
            }

        return self._tracked("suppress_custom_feature", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_conops")
    def set_conops(self, conops: dict[str, Any]) -> dict[str, Any]:
        from .systems_engineering import Conops, set_conops

        args = {"conops": dict(conops)}

        def _run() -> dict[str, Any]:
            return {"ok": True, **set_conops(self.editor.assembly, Conops.model_validate(conops))}

        return self._tracked("set_conops", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_vv_plan")
    def set_vv_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        from .systems_engineering import VvPlan, set_vv_plan

        args = {"plan": dict(plan)}

        def _run() -> dict[str, Any]:
            return {"ok": True, **set_vv_plan(self.editor.assembly, VvPlan.model_validate(plan))}

        return self._tracked("set_vv_plan", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.record_eco")
    def record_eco(self, eco: dict[str, Any]) -> dict[str, Any]:
        from .systems_engineering import EcoRecord, record_eco

        args = {"eco": dict(eco)}

        def _run() -> dict[str, Any]:
            payload = dict(eco)
            payload.setdefault("before_scene_sha256", self.scene_sha256())
            return {
                "ok": True,
                **record_eco(self.editor.assembly, EcoRecord.model_validate(payload)),
            }

        return self._tracked("record_eco", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_iso12100_register")
    def set_iso12100_register(self, register: dict[str, Any]) -> dict[str, Any]:
        from .systems_engineering import Iso12100Register, set_iso12100_register

        args = {"register": dict(register)}

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                **set_iso12100_register(
                    self.editor.assembly, Iso12100Register.model_validate(register)
                ),
            }

        return self._tracked("set_iso12100_register", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.bind_firmware")
    def bind_firmware(self, artifact: dict[str, Any]) -> dict[str, Any]:
        from .firmware_artifact import FirmwareArtifact, bind_firmware

        args = {"artifact": dict(artifact)}

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                **bind_firmware(self.editor.assembly, FirmwareArtifact.model_validate(artifact)),
            }

        return self._tracked("bind_firmware", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.set_plant_identification")
    def set_plant_identification(self, record: dict[str, Any]) -> dict[str, Any]:
        from .plant_identification import PlantIdentification, set_plant_identification

        args = {"record": dict(record)}

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                **set_plant_identification(
                    self.editor.assembly, PlantIdentification.model_validate(record)
                ),
            }

        return self._tracked("set_plant_identification", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.save_cad_configuration")
    def save_cad_configuration(self, config: dict[str, Any]) -> dict[str, Any]:
        from .cad_configurations import CadConfiguration, save_configuration

        args = {"config": dict(config)}

        def _run() -> dict[str, Any]:
            return {
                "ok": True,
                **save_configuration(
                    self.editor.assembly, CadConfiguration.model_validate(config)
                ),
            }

        return self._tracked("save_cad_configuration", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.apply_cad_configuration")
    def apply_cad_configuration(self, config_id: str) -> dict[str, Any]:
        from .cad_configurations import apply_configuration

        args = {"config_id": config_id}

        def _run() -> dict[str, Any]:
            result = apply_configuration(self.editor.assembly, config_id)
            self.editor.revision += 1
            return result

        return self._tracked("apply_cad_configuration", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.screen_harness_bends")
    def screen_harness_bends(
        self,
        waypoints_m: list[list[float]] | None,
        *,
        min_radius_m: float,
        harness_id: str = "",
    ) -> dict[str, Any]:
        from .harness_bends import screen_harness_bends

        args = {
            "waypoints_m": waypoints_m,
            "min_radius_m": min_radius_m,
            "harness_id": harness_id,
        }

        def _run() -> dict[str, Any]:
            return screen_harness_bends(
                waypoints_m, min_radius_m=min_radius_m, harness_id=harness_id
            )

        return self._tracked("screen_harness_bends", args, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.pattern_instances")
    def pattern_instances(self, source_id: str, **kwargs: Any) -> dict[str, Any]:
        from .instance_patterns import pattern_instances

        if kwargs.get("offset_m") is not None:
            kwargs = dict(kwargs)
            kwargs["offset_m"] = tuple(float(v) for v in kwargs["offset_m"])
        if kwargs.get("axis") is not None:
            kwargs = dict(kwargs)
            kwargs["axis"] = tuple(float(v) for v in kwargs["axis"])
        if kwargs.get("origin_m") is not None:
            kwargs = dict(kwargs)
            kwargs["origin_m"] = tuple(float(v) for v in kwargs["origin_m"])

        def _run() -> dict[str, Any]:
            result = pattern_instances(self.editor.assembly, source_id, **kwargs)
            self.editor.revision += 1
            return result

        return self._tracked(
            "pattern_instances",
            {"source_id": source_id, **kwargs},
            _run,
        )

    @gated("physical_agent.hardware.design_session.DesignSession.unfold_sheet_metal")
    def unfold_sheet_metal(self, kind: str, **kwargs: Any) -> dict[str, Any]:
        from .sheet_metal import unfold_brake_bend, unfold_open_box

        numeric = {
            key: float(value)
            for key, value in kwargs.items()
            if value is not None and key != "kind"
        }

        def _run() -> dict[str, Any]:
            if kind == "open_box":
                return unfold_open_box(**numeric)
            if kind == "brake_bend":
                return unfold_brake_bend(**numeric)
            raise EditorError("kind must be brake_bend or open_box")

        return self._tracked("unfold_sheet_metal", {"kind": kind, **kwargs}, _run)

    @gated("physical_agent.hardware.design_session.DesignSession.mesh_independence_study")
    def mesh_independence_study(self, **kwargs: Any) -> dict[str, Any]:
        from .mesh_study import mesh_independence_study

        size = kwargs.get("size_m")
        if size is not None:
            kwargs = dict(kwargs)
            kwargs["size_m"] = tuple(float(v) for v in size)
        if kwargs.get("tip_load_n") is not None:
            kwargs = dict(kwargs)
            kwargs["tip_load_n"] = tuple(float(v) for v in kwargs["tip_load_n"])
        if kwargs.get("coarse") is not None:
            kwargs = dict(kwargs)
            kwargs["coarse"] = tuple(int(v) for v in kwargs["coarse"])
        if kwargs.get("fine") is not None:
            kwargs = dict(kwargs)
            kwargs["fine"] = tuple(int(v) for v in kwargs["fine"])

        return self._tracked(
            "mesh_independence_study", kwargs, lambda: mesh_independence_study(**kwargs)
        )

    @gated("physical_agent.hardware.design_session.DesignSession.compare_trade")
    def compare_trade(self, challenger_sample: str, **kwargs: Any) -> dict[str, Any]:
        from physical_agent.hardware.samples import build_sample

        from .trade_matrix import compare_trade

        def _run() -> dict[str, Any]:
            return compare_trade(
                self.editor.assembly, build_sample(challenger_sample), **kwargs
            )

        return self._tracked(
            "compare_trade", {"challenger_sample": challenger_sample, **kwargs}, _run
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_joining_spec")
    def set_joining_spec(self, spec: dict[str, Any]) -> dict[str, Any]:
        from .joining import JoiningSpec, set_joining_spec

        return self._tracked(
            "set_joining_spec",
            {"spec": spec},
            lambda: set_joining_spec(self.editor.assembly, JoiningSpec.model_validate(spec)),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_product_cm")
    def set_product_cm(self, record: dict[str, Any]) -> dict[str, Any]:
        from .product_cm import ProductConfiguration, set_product_cm

        return self._tracked(
            "set_product_cm",
            {"record": record},
            lambda: set_product_cm(
                self.editor.assembly, ProductConfiguration.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_regulatory_dossier")
    def set_regulatory_dossier(self, dossier: dict[str, Any]) -> dict[str, Any]:
        from .regulatory import RegulatoryDossier, set_regulatory_dossier

        return self._tracked(
            "set_regulatory_dossier",
            {"dossier": dossier},
            lambda: set_regulatory_dossier(
                self.editor.assembly, RegulatoryDossier.model_validate(dossier)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.declare_pinhole_optics")
    def declare_pinhole_optics(self, floor: dict[str, Any]) -> dict[str, Any]:
        from .optical import OpticalFloor, declare_pinhole_optics

        return self._tracked(
            "declare_pinhole_optics",
            {"floor": floor},
            lambda: declare_pinhole_optics(
                self.editor.assembly, OpticalFloor.model_validate(floor)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_sto_proof_test")
    def set_sto_proof_test(self, record: dict[str, Any]) -> dict[str, Any]:
        from .safety_process import StoProofTest, set_sto_proof_test

        return self._tracked(
            "set_sto_proof_test",
            {"record": record},
            lambda: set_sto_proof_test(
                self.editor.assembly, StoProofTest.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_safety_workflow")
    def set_safety_workflow(self, record: dict[str, Any]) -> dict[str, Any]:
        from .safety_process import SafetyWorkflow, set_safety_workflow

        return self._tracked(
            "set_safety_workflow",
            {"record": record},
            lambda: set_safety_workflow(
                self.editor.assembly, SafetyWorkflow.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_iec62443")
    def set_iec62443(self, record: dict[str, Any]) -> dict[str, Any]:
        from .safety_process import Iec62443Register, set_iec62443

        return self._tracked(
            "set_iec62443",
            {"record": record},
            lambda: set_iec62443(
                self.editor.assembly, Iec62443Register.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_env_hazards")
    def set_env_hazards(self, record: dict[str, Any]) -> dict[str, Any]:
        from .safety_process import EnvHazardRegister, set_env_hazards

        return self._tracked(
            "set_env_hazards",
            {"record": record},
            lambda: set_env_hazards(
                self.editor.assembly, EnvHazardRegister.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_board_stackup")
    def set_board_stackup(self, stackup: dict[str, Any]) -> dict[str, Any]:
        from .electronics_board import BoardStackup, set_board_stackup

        return self._tracked(
            "set_board_stackup",
            {"stackup": stackup},
            lambda: set_board_stackup(
                self.editor.assembly, BoardStackup.model_validate(stackup)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_pin_mux")
    def set_pin_mux(self, table: dict[str, Any]) -> dict[str, Any]:
        from .electronics_board import PinMuxTable, set_pin_mux

        return self._tracked(
            "set_pin_mux",
            {"table": table},
            lambda: set_pin_mux(self.editor.assembly, PinMuxTable.model_validate(table)),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_emc_plan")
    def set_emc_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        from .electronics_board import EmcPlan, set_emc_plan

        return self._tracked(
            "set_emc_plan",
            {"plan": plan},
            lambda: set_emc_plan(self.editor.assembly, EmcPlan.model_validate(plan)),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_highspeed")
    def set_highspeed(self, register: dict[str, Any]) -> dict[str, Any]:
        from .electronics_board import HighSpeedRegister, set_highspeed

        return self._tracked(
            "set_highspeed",
            {"register": register},
            lambda: set_highspeed(
                self.editor.assembly, HighSpeedRegister.model_validate(register)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.screen_pinout_completeness")
    def screen_pinout_completeness(self) -> dict[str, Any]:
        from .electronics_board import screen_pinout_completeness

        return self._tracked(
            "screen_pinout_completeness",
            {},
            lambda: screen_pinout_completeness(self.editor.assembly),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.monte_carlo_tool_pose")
    def monte_carlo_tool_pose(self, instance_id: str, **kwargs: Any) -> dict[str, Any]:
        from .monte_carlo import monte_carlo_tool_pose

        return self._tracked(
            "monte_carlo_tool_pose",
            {"instance_id": instance_id, **kwargs},
            lambda: monte_carlo_tool_pose(self.editor.assembly, instance_id, **kwargs),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.measure_geometry")
    def measure_geometry(
        self, instance_id: str, other_id: str | None = None
    ) -> dict[str, Any]:
        from .geometry_measure import measure_aabb_features, measure_pair

        def _run() -> dict[str, Any]:
            if other_id:
                return measure_pair(self.editor.assembly, instance_id, other_id)
            return measure_aabb_features(self.editor.assembly, instance_id)

        return self._tracked(
            "measure_geometry",
            {"instance_id": instance_id, "other_id": other_id},
            _run,
        )

    @gated("physical_agent.hardware.design_session.DesignSession.ballooned_explode")
    def ballooned_explode(self, factor: float = 1.5) -> dict[str, Any]:
        from .balloon_bom import ballooned_explode

        return self._tracked(
            "ballooned_explode",
            {"factor": factor},
            lambda: ballooned_explode(self.editor.assembly, factor=factor),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.plate_buckling")
    def plate_buckling(self, **kwargs: Any) -> dict[str, Any]:
        from .local_buckling import plate_buckling_stress

        kwargs = {key: (float(value) if value is not None else None) for key, value in kwargs.items()}

        return self._tracked(
            "plate_buckling", kwargs, lambda: plate_buckling_stress(**kwargs)
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_print_anisotropy")
    def set_print_anisotropy(self, record: dict[str, Any]) -> dict[str, Any]:
        from .materials_closing import PrintAnisotropy, set_print_anisotropy

        return self._tracked(
            "set_print_anisotropy",
            {"record": record},
            lambda: set_print_anisotropy(
                self.editor.assembly, PrintAnisotropy.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_thermal_path")
    def set_thermal_path(self, record: dict[str, Any]) -> dict[str, Any]:
        from .materials_closing import ThermalPath, set_thermal_path

        return self._tracked(
            "set_thermal_path",
            {"record": record},
            lambda: set_thermal_path(
                self.editor.assembly, ThermalPath.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_fluid_circuit")
    def set_fluid_circuit(self, circuit: dict[str, Any]) -> dict[str, Any]:
        from .energy_closing import FluidCircuit, set_fluid_circuit

        return self._tracked(
            "set_fluid_circuit",
            {"circuit": circuit},
            lambda: set_fluid_circuit(
                self.editor.assembly, FluidCircuit.model_validate(circuit)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_battery_abuse")
    def set_battery_abuse(self, record: dict[str, Any]) -> dict[str, Any]:
        from .energy_closing import BatteryAbuse, set_battery_abuse

        return self._tracked(
            "set_battery_abuse",
            {"record": record},
            lambda: set_battery_abuse(
                self.editor.assembly, BatteryAbuse.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_harness_route")
    def set_harness_route(self, route: dict[str, Any]) -> dict[str, Any]:
        from .harness_route import HarnessRoute, set_harness_route

        return self._tracked(
            "set_harness_route",
            {"route": route},
            lambda: set_harness_route(
                self.editor.assembly, HarnessRoute.model_validate(route)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.gearbox_plant")
    def gearbox_plant(self) -> dict[str, Any]:
        from .gearbox_plant import gearbox_plant_from_design

        return self._tracked(
            "gearbox_plant", {}, lambda: gearbox_plant_from_design(self.editor.assembly)
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_material_temperature")
    def set_material_temperature(self, table: dict[str, Any]) -> dict[str, Any]:
        from .materials_temperature import MaterialTemperatureTable, set_material_temperature

        return self._tracked(
            "set_material_temperature",
            {"table": table},
            lambda: set_material_temperature(
                self.editor.assembly, MaterialTemperatureTable.model_validate(table)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.interpolate_material_e")
    def interpolate_material_e(
        self, table_id: str, temperature_c: float
    ) -> dict[str, Any]:
        from .materials_temperature import interpolate_e_pa

        return self._tracked(
            "interpolate_material_e",
            {"table_id": table_id, "temperature_c": temperature_c},
            lambda: interpolate_e_pa(
                self.editor.assembly, table_id, float(temperature_c)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_supplier_qa")
    def set_supplier_qa(self, record: dict[str, Any]) -> dict[str, Any]:
        from .shop_closing import SupplierQa, set_supplier_qa

        return self._tracked(
            "set_supplier_qa",
            {"record": record},
            lambda: set_supplier_qa(
                self.editor.assembly, SupplierQa.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.set_packaging")
    def set_packaging(self, record: dict[str, Any]) -> dict[str, Any]:
        from .shop_closing import PackagingRecord, set_packaging

        return self._tracked(
            "set_packaging",
            {"record": record},
            lambda: set_packaging(
                self.editor.assembly, PackagingRecord.model_validate(record)
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.screen_identified_flex")
    def screen_identified_flex(self) -> dict[str, Any]:
        from .plant_identification import screen_identified_flex

        return self._tracked(
            "screen_identified_flex",
            {},
            lambda: screen_identified_flex(self.editor.assembly),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.screen_control_bandwidth")
    def screen_control_bandwidth(
        self,
        bandwidth_fraction: float,
        first_mode_hz: float | None = None,
    ) -> dict[str, Any]:
        from .resonance_bandwidth import screen_control_bandwidth

        return self._tracked(
            "screen_control_bandwidth",
            {
                "bandwidth_fraction": bandwidth_fraction,
                "first_mode_hz": first_mode_hz,
            },
            lambda: screen_control_bandwidth(
                self.editor.assembly,
                bandwidth_fraction=float(bandwidth_fraction),
                first_mode_hz=first_mode_hz,
            ),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.screen_scanner_reach")
    def screen_scanner_reach(self, **kwargs: Any) -> dict[str, Any]:
        from .scanner_reach import screen_scanner_reach

        kwargs = {
            key: (float(value) if key != "scanner_id" and value is not None else value)
            for key, value in kwargs.items()
        }
        return self._tracked(
            "screen_scanner_reach", kwargs, lambda: screen_scanner_reach(**kwargs)
        )

    @gated("physical_agent.hardware.design_session.DesignSession.save")
    def save(self, document_id: str | None = None, *, author: str = "mcp") -> dict[str, Any]:
        doc_id = document_id or self.document_id or self.editor.assembly.id
        document = new_document(
            self.editor.assembly,
            document_id=doc_id,
            author=author,
        )
        path = save_document(document, self.workspace)
        self.document_id = document.document_id
        result = {
            "ok": True,
            "session_id": self.session_id,
            "document_id": document.document_id,
            "path": str(path),
            "content_sha256": document.content_sha256,
        }
        self._record("save_design", {"document_id": doc_id}, ok=True)
        return result

    def load_document(self, path: str | Path) -> dict[str, Any]:
        document = load_document(path)
        self.editor = EditSession(document.assembly)
        self.document_id = document.document_id
        self.source_path = str(Path(path).resolve())
        self.sample = None
        self.initial_scene_sha256 = self.scene_sha256()
        result = {
            "ok": True,
            "session_id": self.session_id,
            "document_id": document.document_id,
            "content_sha256": document.content_sha256,
            "instance_count": len(document.assembly.instances),
            "scene_sha256": self.scene_sha256(),
        }
        self._record("load_design", {"path": str(path)}, ok=True)
        return result

    @gated("physical_agent.hardware.design_session.DesignSession.transcript")
    def transcript(self, *, recorded_by: str = "unspecified") -> DesignTranscript:
        return DesignTranscript(
            session_id=self.session_id,
            recorded_by=recorded_by,
            sample=self.sample,
            source_path=self.source_path,
            document_id=self.document_id,
            initial_scene_sha256=self.initial_scene_sha256,
            final_scene_sha256=self.scene_sha256(),
            initial_design_sha256=self.initial_design_sha256,
            final_design_sha256=self.design_sha256(),
            calls=list(self.calls),
        )

    @gated("physical_agent.hardware.design_session.DesignSession.save_transcript")
    def save_transcript(
        self,
        path: str | Path | None = None,
        *,
        recorded_by: str = "unspecified",
    ) -> dict[str, Any]:
        record = self.transcript(recorded_by=recorded_by)
        if path is None:
            target_dir = self.workspace / "benchmarks" / "design_episodes"
            target_dir.mkdir(parents=True, exist_ok=True)
            path = target_dir / f"{self.session_id}.json"
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(record.as_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "ok": True,
            "path": str(path.resolve()),
            "call_count": len(record.calls),
            "transcript_sha256": record.transcript_sha256,
            "final_scene_sha256": record.final_scene_sha256,
        }


@gated("physical_agent.hardware.design_session.replay_design_transcript")
def replay_design_transcript(
    path: str | Path,
    workspace: str | Path = ".",
) -> dict[str, Any]:
    """Re-execute a saved design transcript against a fresh session."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    transcript = DesignTranscript.model_validate(payload)
    registry = DesignSessionRegistry(workspace)
    if transcript.sample:
        session = registry.create_from_sample(transcript.sample)
    elif transcript.source_path and Path(transcript.source_path).is_file():
        session = registry.open_document(transcript.source_path)
    else:
        session = registry.create()

    mismatches: list[dict[str, Any]] = []
    for call in transcript.calls:
        try:
            _dispatch_design_call(session, call)
        except Exception as exc:  # pragma: no cover - surfaced in report
            if call.ok:
                mismatches.append(
                    {
                        "index": call.index,
                        "tool": call.tool,
                        "error": str(exc),
                        "expected_ok": True,
                    }
                )
            continue
        actual = session.scene_sha256()
        if call.ok and call.scene_sha256 and actual != call.scene_sha256:
            mismatches.append(
                {
                    "index": call.index,
                    "tool": call.tool,
                    "expected_scene_sha256": call.scene_sha256,
                    "actual_scene_sha256": actual,
                }
            )
        actual_design = session.design_sha256()
        if call.ok and call.design_sha256 and actual_design != call.design_sha256:
            mismatches.append(
                {
                    "index": call.index,
                    "tool": call.tool,
                    "expected_design_sha256": call.design_sha256,
                    "actual_design_sha256": actual_design,
                }
            )

    final = session.scene_sha256()
    final_design = session.design_sha256()
    design_matches = (
        not transcript.final_design_sha256 or final_design == transcript.final_design_sha256
    )
    if not design_matches:
        # Keep final design drift visible to callers and the guarded rerecord
        # utility.  Previously ``ok`` could be false while ``mismatches`` was
        # empty, which concealed the only useful diagnosis for a digest-only
        # episode update.
        mismatches.append(
            {
                "index": "final",
                "tool": "finalize",
                "expected_design_sha256": transcript.final_design_sha256,
                "actual_design_sha256": final_design,
            }
        )
    return {
        "ok": (not mismatches and final == transcript.final_scene_sha256 and design_matches),
        "session_id": session.session_id,
        "call_count": len(transcript.calls),
        "final_scene_sha256": final,
        "expected_final_scene_sha256": transcript.final_scene_sha256,
        "final_design_sha256": final_design,
        "expected_final_design_sha256": transcript.final_design_sha256,
        "mismatches": mismatches,
    }


def _dispatch_design_call(session: DesignSession, call: DesignToolCall) -> None:
    """Replay one recorded tool without appending a second transcript entry."""

    args = call.arguments
    # Temporarily bypass recording by calling editor/methods then stripping the
    # auto-recorded duplicate if present.
    before_count = len(session.calls)
    tool = call.tool
    if tool == "add_part":
        session.add_catalogue_part(
            args["builder"],
            args.get("parameters") or {},
            instance_id=args.get("instance_id"),
            position_m=tuple(args.get("position_m") or (0.0, 0.0, 0.0)),
            rotation_deg=tuple(args.get("rotation_deg") or (0.0, 0.0, 0.0)),
        )
    elif tool == "place_instance":
        pos = args.get("position_m")
        rot = args.get("rotation_deg")
        session.place_instance(
            args["instance_id"],
            position_m=None if pos is None else tuple(pos),
            rotation_deg=None if rot is None else tuple(rot),
        )
    elif tool == "mate_parts":
        limits = args.get("limits") or (0.0, 0.0)
        slide = args.get("slide_m") or (0.0, 0.0)
        session.mate(
            args["child"],
            args["child_port"],
            args["parent"],
            args["parent_port"],
            offset_m=float(args.get("offset_m") or 0.0),
            roll_deg=float(args.get("roll_deg") or 0.0),
            slide_m=(float(slide[0]), float(slide[1])),
            joint=str(args.get("joint") or "fixed"),
            joint_axis=str(args.get("joint_axis") or "z"),
            limits=(float(limits[0]), float(limits[1])),
            role=str(args.get("role") or "tree"),
        )
    elif tool == "compile_articulated_structure":
        session.compile_articulated_structure(args["specification"])
    elif tool == "compile_actuation_program":
        session.compile_actuation_program(args["specification"])
    elif tool == "compile_codesign":
        session.compile_codesign(args["specification"])
    elif tool == "declare_drive":
        session.declare_drive(
            args["joint"],
            args["motor"],
            transmission=str(args.get("transmission") or "ball_screw"),
            lead_m=float(args.get("lead_m") if args.get("lead_m") is not None else 0.004),
            pulley_pitch_diameter_m=float(args.get("pulley_pitch_diameter_m") or 0.0),
            ratio=float(args.get("ratio") if args.get("ratio") is not None else 1.0),
            efficiency=float(args.get("efficiency") if args.get("efficiency") is not None else 0.9),
            coulomb_friction=float(args.get("coulomb_friction") or 0.0),
            viscous_friction=float(args.get("viscous_friction") or 0.0),
            acceleration=float(args.get("acceleration") or 0.0),
            duty_cycle=float(args.get("duty_cycle") if args.get("duty_cycle") is not None else 1.0),
            speed_derating=float(
                args.get("speed_derating") if args.get("speed_derating") is not None else 1.0
            ),
            torque_speed_curve=args.get("torque_speed_curve"),
        )
    elif tool == "add_revolute_joint":
        limits = args.get("limits") or (-3.0, 3.0)
        session.add_revolute_joint(
            args["name"],
            args["parent"],
            parent_port=args.get("parent_port"),
            designation=str(args.get("designation") or "6001-2RS"),
            limits=(float(limits[0]), float(limits[1])),
            intent=str(args.get("intent") or "stack"),
            housing_offset_m=float(args.get("housing_offset_m") or 0.0),
            roll_deg=float(args.get("roll_deg") or 0.0),
        )
    elif tool == "attach_to_joint":
        session.attach_to_joint(
            args["joint_name"],
            args["child"],
            child_port=str(args.get("child_port") or "pivot_a"),
            extra_offset_m=float(args.get("extra_offset_m") or 0.0),
        )
    elif tool == "add_motor_drive":
        session.add_motor_drive(
            args["joint_name"],
            frame=str(args.get("frame") or "NEMA17"),
            ratio=float(args.get("ratio") if args.get("ratio") is not None else 1.0),
            required_nm=float(args.get("required_nm") or 0.0),
            name=args.get("name"),
            mount_on=args.get("mount_on"),
            mount_port=args.get("mount_port"),
            profile=str(args.get("profile") or "2020"),
        )
    elif tool == "add_motor_mount":
        slide = args.get("slide_m") or (0.0, 0.0)
        session.add_motor_mount(
            args["parent"],
            frame=str(args.get("frame") or "NEMA17"),
            name=args.get("name"),
            parent_port=args.get("parent_port"),
            profile=str(args.get("profile") or "2020"),
            slide_m=(float(slide[0]), float(slide[1])),
        )
    elif tool == "add_linear_axis":
        session.add_linear_axis(
            travel_m=float(args.get("travel_m") if args.get("travel_m") is not None else 0.30),
            rail_series=str(args.get("rail_series") or "MGN12"),
            name=str(args.get("name") or "axis"),
            wired=bool(args.get("wired") or False),
        )
    elif tool == "design_aerial_vehicle":
        session.design_aerial_vehicle(
            payload_kg=float(args.get("payload_kg") if args.get("payload_kg") is not None else 0.5),
            endurance_min=float(
                args.get("endurance_min") if args.get("endurance_min") is not None else 10.0
            ),
            wind_m_s=float(args.get("wind_m_s") if args.get("wind_m_s") is not None else 8.0),
            rotor_count=int(args.get("rotor_count") if args.get("rotor_count") is not None else 4),
            minimum_thrust_to_weight=float(
                args.get("minimum_thrust_to_weight")
                if args.get("minimum_thrust_to_weight") is not None
                else 2.0
            ),
            target_altitude_m=float(
                args.get("target_altitude_m")
                if args.get("target_altitude_m") is not None
                else 2.0
            ),
            seed=int(args.get("seed") if args.get("seed") is not None else 42),
            flight_duration_s=float(
                args.get("flight_duration_s")
                if args.get("flight_duration_s") is not None
                else 12.0
            ),
            gust_m_s=float(args.get("gust_m_s") if args.get("gust_m_s") is not None else 0.8),
            battery_part_number=args.get("battery_part_number"),
            motor_part_number=args.get("motor_part_number"),
            esc_part_number=args.get("esc_part_number"),
            propeller_part_number=args.get("propeller_part_number"),
            include_flight_test=bool(args.get("include_flight_test") or False),
        )
    elif tool == "design_brain_interface":
        session.design_brain_interface(
            wearable_required=bool(
                True if args.get("wearable_required") is None else args.get("wearable_required")
            ),
            max_cost_usd=args.get("max_cost_usd"),
            max_envelope_m3=args.get("max_envelope_m3"),
            allow_hemodynamic_proxy=bool(
                True
                if args.get("allow_hemodynamic_proxy") is None
                else args.get("allow_hemodynamic_proxy")
            ),
            allow_hybrids=bool(
                True if args.get("allow_hybrids") is None else args.get("allow_hybrids")
            ),
            skin_contact_allowed=bool(
                True
                if args.get("skin_contact_allowed") is None
                else args.get("skin_contact_allowed")
            ),
            weight_spatial=float(args.get("weight_spatial") if args.get("weight_spatial") is not None else 0.30),
            weight_safety=float(args.get("weight_safety") if args.get("weight_safety") is not None else 0.30),
            weight_temporal=float(
                args.get("weight_temporal") if args.get("weight_temporal") is not None else 0.20
            ),
            weight_cost=float(args.get("weight_cost") if args.get("weight_cost") is not None else 0.20),
            seed=int(args.get("seed") if args.get("seed") is not None else 0),
            note=str(args.get("note") or ""),
        )
    elif tool == "add_wrist":
        pitch = args.get("pitch_limits") or (-0.5, 0.5)
        yaw = args.get("yaw_limits") or (-1.5, 1.5)
        session.add_wrist(
            name=str(args.get("name") or "wrist"),
            forearm_length_m=float(
                args.get("forearm_length_m") if args.get("forearm_length_m") is not None else 0.30
            ),
            pitch_limits=(float(pitch[0]), float(pitch[1])),
            yaw_limits=(float(yaw[0]), float(yaw[1])),
            parent=args.get("parent"),
            parent_port=str(args.get("parent_port") or "slot_yp"),
        )
    elif tool == "check_motion":
        session.check_motion(samples=int(args.get("samples") or 7))
    elif tool == "set_joint":
        session.set_joint(args["instance_id"], float(args["value"]))
    elif tool == "solve_inverse_kinematics":
        target = args.get("target_m") or (0.0, 0.0, 0.0)
        session.solve_inverse_kinematics(
            args["instance_id"],
            (float(target[0]), float(target[1]), float(target[2])),
            avoid_self_collision=bool(args.get("avoid_self_collision", True)),
            restarts=int(args.get("restarts") or 8),
            preferred_joints=dict(args.get("preferred_joints") or {}),
        )
    elif tool == "check_motion_path":
        session.check_motion_path(
            args.get("targets") or {},
            samples=int(args.get("samples") or 17),
            metric=str(args.get("metric") or "mass_matrix"),
        )
    elif tool == "place_part_at":
        target = args.get("target_m") or (0.0, 0.0, 0.0)
        session.place_part_at(
            args["instance_id"],
            (float(target[0]), float(target[1]), float(target[2])),
            tolerance_m=float(args.get("tolerance_m") or 0.002),
            commit=bool(args["commit"]) if "commit" in args else True,
        )
    elif tool == "set_requirements":
        session.set_requirements(list(args.get("requirements") or []))
    elif tool == "set_conops":
        session.set_conops(dict(args.get("conops") or {}))
    elif tool == "set_vv_plan":
        session.set_vv_plan(dict(args.get("plan") or {}))
    elif tool == "record_eco":
        session.record_eco(dict(args.get("eco") or {}))
    elif tool == "set_iso12100_register":
        session.set_iso12100_register(dict(args.get("register") or {}))
    elif tool == "pattern_instances":
        source = str(args["source_id"])
        extras = {k: v for k, v in args.items() if k != "source_id"}
        session.pattern_instances(source, **extras)
    elif tool == "set_joining_spec":
        session.set_joining_spec(dict(args.get("spec") or {}))
    elif tool == "set_product_cm":
        session.set_product_cm(dict(args.get("record") or {}))
    elif tool == "set_regulatory_dossier":
        session.set_regulatory_dossier(dict(args.get("dossier") or {}))
    elif tool == "declare_pinhole_optics":
        session.declare_pinhole_optics(dict(args.get("floor") or {}))
    elif tool == "set_sto_proof_test":
        session.set_sto_proof_test(dict(args.get("record") or {}))
    elif tool == "set_safety_workflow":
        session.set_safety_workflow(dict(args.get("record") or {}))
    elif tool == "set_iec62443":
        session.set_iec62443(dict(args.get("record") or {}))
    elif tool == "set_env_hazards":
        session.set_env_hazards(dict(args.get("record") or {}))
    elif tool == "set_board_stackup":
        session.set_board_stackup(dict(args.get("stackup") or {}))
    elif tool == "set_pin_mux":
        session.set_pin_mux(dict(args.get("table") or {}))
    elif tool == "set_emc_plan":
        session.set_emc_plan(dict(args.get("plan") or {}))
    elif tool == "set_highspeed":
        session.set_highspeed(dict(args.get("register") or {}))
    elif tool == "set_print_anisotropy":
        session.set_print_anisotropy(dict(args.get("record") or {}))
    elif tool == "set_thermal_path":
        session.set_thermal_path(dict(args.get("record") or {}))
    elif tool == "set_fluid_circuit":
        session.set_fluid_circuit(dict(args.get("circuit") or {}))
    elif tool == "set_battery_abuse":
        session.set_battery_abuse(dict(args.get("record") or {}))
    elif tool == "set_harness_route":
        session.set_harness_route(dict(args.get("route") or {}))
    elif tool == "set_material_temperature":
        session.set_material_temperature(dict(args.get("table") or {}))
    elif tool == "set_supplier_qa":
        session.set_supplier_qa(dict(args.get("record") or {}))
    elif tool == "set_packaging":
        session.set_packaging(dict(args.get("record") or {}))
    elif tool == "bind_firmware":
        session.bind_firmware(dict(args.get("artifact") or {}))
    elif tool == "set_plant_identification":
        session.set_plant_identification(dict(args.get("record") or {}))
    elif tool == "save_cad_configuration":
        session.save_cad_configuration(dict(args.get("config") or {}))
    elif tool == "apply_cad_configuration":
        session.apply_cad_configuration(str(args["config_id"]))
    elif tool == "reorder_custom_features":
        session.reorder_custom_features(str(args["part_id"]), list(args.get("ordered_ids") or []))
    elif tool == "suppress_custom_feature":
        session.suppress_custom_feature(
            str(args["part_id"]),
            str(args["feature_id"]),
            suppressed=bool(args["suppressed"]) if "suppressed" in args else True,
        )
    elif tool == "apply_morphology_contract":
        session.apply_morphology_contract(dict(args.get("contract") or args))
    elif tool == "hold_configuration":
        session.hold_configuration(
            args.get("targets") or {},
            duration_s=float(args.get("duration_s") or 1.0),
            samples=int(args.get("samples") or 2500),
        )
    elif tool == "step_joint":
        session.step_joint(
            args["instance_id"],
            float(args["value"]),
            duration_s=float(args.get("duration_s") or 1.0),
            samples=int(args.get("samples") or 2500),
        )
    elif tool == "judge_free_base":
        session.judge_free_base()
    elif tool == "observe_sensors":
        session.observe_sensors()
    elif tool == "run_contact_schedule":
        session.run_contact_schedule(
            list(args.get("phases") or []),
            tip_tilt_deg=float(args.get("tip_tilt_deg") or 35.0),
            samples=int(args.get("samples") or 2500),
        )
    elif tool == "judge_contact_schedule":
        session.judge_contact_schedule()
    elif tool == "add_rotary_drive_stack":
        session.add_rotary_drive_stack(
            args["joint_child"],
            actuator_builder=str(args.get("actuator_builder") or "hobby_servo"),
            actuator_params=dict(args.get("actuator_params") or {}),
            gearset_builder=str(args.get("gearset_builder") or "strain_wave_gearset"),
            gearset_params=dict(args.get("gearset_params") or {}),
            mount=bool(args["mount"]) if "mount" in args else True,
            parent_port=args.get("parent_port"),
            name=args.get("name"),
            compile_program=bool(args["compile_program"]) if "compile_program" in args else True,
        )
    elif tool == "add_joint_module":
        limits = args.get("limits") or (-1.2, 1.2)
        session.add_joint_module(
            name=str(args.get("name") or "joint_module"),
            parent=args.get("parent"),
            parent_port=str(args.get("parent_port") or "end_b"),
            designation=str(args.get("designation") or "6001-2RS"),
            limits=(float(limits[0]), float(limits[1])),
            mount_drive=bool(args["mount_drive"]) if "mount_drive" in args else True,
            actuator_builder=str(args.get("actuator_builder") or "hobby_servo"),
            gearset_builder=str(args.get("gearset_builder") or "strain_wave_gearset"),
        )
    elif tool == "check_joint_packaging":
        session.check_joint_packaging()
    elif tool == "package_all_movable_joints":
        session.package_all_movable_joints(
            mount=bool(args["mount"]) if "mount" in args else True,
            actuator_builder=str(args.get("actuator_builder") or "hobby_servo"),
            gearset_builder=str(args.get("gearset_builder") or "strain_wave_gearset"),
            compile_program=bool(args["compile_program"]) if "compile_program" in args else True,
            clear_interference=bool(args["clear_interference"])
            if "clear_interference" in args
            else True,
        )
    elif tool == "connect_net":
        session.connect_net(
            str(args["net_id"]),
            list(args.get("endpoints") or []),
            kind=str(args.get("kind") or "power"),
            nominal_voltage_v=float(args.get("nominal_voltage_v") or 0.0),
            awg=args.get("awg"),
            max_voltage_drop_v=args.get("max_voltage_drop_v"),
            max_branch_current_a=args.get("max_branch_current_a"),
        )
    elif tool == "scaffold_harness":
        session.scaffold_harness(
            place_supply=bool(args["place_supply"]) if "place_supply" in args else True,
            supply_voltage_v=float(args.get("supply_voltage_v") or 6.0),
            supply_watts=float(args.get("supply_watts") or 120.0),
            series=str(args.get("series") or "jst_xh"),
            pin_count=int(args.get("pin_count") or 2),
            declare_pin_signals=bool(args["declare_pin_signals"])
            if "declare_pin_signals" in args
            else True,
        )
    elif tool == "check_harness":
        session.check_harness(
            require_power_awg=args.get("require_power_awg"),
            require_pin_maps=args.get("require_pin_maps"),
        )
    elif tool == "set_pin_map":
        session.set_pin_map(
            args["connector_instance"],
            list(args.get("pins") or []),
            series=str(args.get("series") or ""),
            note=str(args.get("note") or ""),
        )
    elif tool == "write_harness_package":
        session.write_harness_package(
            args["path"],
            require_power_awg=args.get("require_power_awg"),
            require_pin_maps=args.get("require_pin_maps"),
        )
    elif tool == "set_electrical_role":
        session.set_electrical_role(
            str(args["instance_id"]),
            str(args["role"]),
            current_a=(
                float(args["current_a"]) if args.get("current_a") is not None else None
            ),
            capacity_a=(
                float(args["capacity_a"])
                if args.get("capacity_a") is not None
                else None
            ),
            voltage_v=(
                float(args["voltage_v"]) if args.get("voltage_v") is not None else None
            ),
            voltage_min_v=(
                float(args["voltage_min_v"])
                if args.get("voltage_min_v") is not None
                else None
            ),
            voltage_max_v=(
                float(args["voltage_max_v"])
                if args.get("voltage_max_v") is not None
                else None
            ),
            needs_driver=(
                bool(args["needs_driver"]) if "needs_driver" in args else None
            ),
            plant_current_a=(
                float(args["plant_current_a"])
                if args.get("plant_current_a") is not None
                else None
            ),
            rail=str(args.get("rail") or ""),
            note=str(args.get("note") or ""),
        )
    elif tool == "set_bus_address":
        session.set_bus_address(
            str(args["instance_id"]),
            args["address"],
            bus=args.get("bus"),
        )
    elif tool == "set_io_map":
        session.set_io_map(
            str(args["controller_instance"]),
            list(args.get("assignments") or []),
            note=str(args.get("note") or ""),
            status=str(args.get("status") or "declared"),
        )
    elif tool == "check_io_maps":
        session.check_io_maps(
            require_controller_maps=bool(args.get("require_controller_maps") or False),
        )
    elif tool == "bind_control_hdl":
        session.bind_control_hdl(list(args.get("bindings") or []))
    elif tool == "check_control_hdl_binding":
        session.check_control_hdl_binding(
            require_safety=bool(args.get("require_safety") or False),
        )
    elif tool == "evaluate_electronics":
        session.evaluate_electronics(
            require_completeness=bool(args["require_completeness"])
            if "require_completeness" in args
            else True,
            require_controller_maps=bool(args.get("require_controller_maps") or False),
            require_hdl_safety=bool(args.get("require_hdl_safety") or False),
            require_power_awg=bool(args.get("require_power_awg") or False),
            require_pin_maps=bool(args.get("require_pin_maps") or False),
            include_harness=bool(args["include_harness"])
            if "include_harness" in args
            else True,
            include_power=bool(args.get("include_power") or False),
        )
    elif tool == "write_electronics_package":
        session.write_electronics_package(
            str(args["path"]),
            require_completeness=bool(args["require_completeness"])
            if "require_completeness" in args
            else True,
            require_controller_maps=bool(args.get("require_controller_maps") or False),
            require_hdl_safety=bool(args.get("require_hdl_safety") or False),
            require_power_awg=bool(args.get("require_power_awg") or False),
            require_pin_maps=bool(args.get("require_pin_maps") or False),
            include_harness=bool(args["include_harness"])
            if "include_harness" in args
            else True,
            include_power=bool(args.get("include_power") or False),
        )
    elif tool == "set_homing":
        session.set_homing(
            str(args["joint"]),
            method=str(args["method"]),
            reference=str(args.get("reference") or ""),
            note=str(args.get("note") or ""),
        )
    elif tool == "check_completeness":
        session.check_completeness()
    elif tool == "check_structural_honesty":
        load = args.get("applied_load_kg")
        session.check_structural_honesty(applied_load_kg=float(load) if load is not None else None)
    elif tool == "set_structural_waiver":
        session.set_structural_waiver(
            str(args["reason"]),
            author=str(args.get("author") or "mcp"),
            covers=list(args["covers"]) if args.get("covers") is not None else None,
        )
    elif tool == "set_structural_load":
        session.set_structural_load(
            float(args["applied_load_kg"]),
            status=str(args.get("status") or "declared"),
            source=str(args.get("source") or ""),
        )
    elif tool == "attach_evidence":
        session.attach_evidence(dict(args.get("record") or args))
    elif tool == "list_evidence":
        session.list_evidence()
    elif tool == "set_structural_fea":
        session.set_structural_fea(
            content_sha256=str(args["content_sha256"]),
            passed=bool(args["passed"]) if "passed" in args else True,
            applied_load_kg=(
                float(args["applied_load_kg"])
                if args.get("applied_load_kg") is not None
                else None
            ),
            load_status=str(args.get("load_status") or "declared"),
            source=str(args.get("source") or ""),
            detail=str(args.get("detail") or ""),
            evidence_id=str(args.get("evidence_id") or "structural_fea"),
        )
    elif tool == "run_structural_fea":
        session.run_structural_fea(
            backend=str(args.get("backend") or "fea_solid"),
            instance_id=args.get("instance_id"),
            voxel_m=float(args["voxel_m"]) if "voxel_m" in args else 0.005,
            fixed=list(args.get("fixed") or []),
            loads=list(args.get("loads") or []),
            regions=list(args["regions"]) if args.get("regions") is not None else None,
            safety_factor=float(args["safety_factor"])
            if "safety_factor" in args
            else 1.5,
            attach=bool(args["attach"]) if "attach" in args else True,
            applied_load_kg=(
                float(args["applied_load_kg"])
                if args.get("applied_load_kg") is not None
                else None
            ),
            evidence_id=str(args.get("evidence_id") or "structural_fea"),
        )
    elif tool == "list_structural_backends":
        session.list_structural_backends()
    elif tool == "set_qualification_profile":
        session.set_qualification_profile(args.get("profile"))
    elif tool == "check_qualification":
        session.check_qualification(args.get("profile"))
    elif tool == "check_power_architecture":
        session.check_power_architecture(
            require_continuous_duty=args.get("require_continuous_duty"),
            require_inrush=args.get("require_inrush"),
        )
    elif tool == "set_duty_schedule":
        session.set_duty_schedule(
            list(args.get("phases") or []),
            source=str(args.get("source") or "declared"),
            status=str(args.get("status") or "declared"),
            note=str(args.get("note") or ""),
        )
    elif tool == "set_converters":
        session.set_converters(list(args.get("converters") or []))
    elif tool == "check_assembly_traveler":
        session.check_assembly_traveler(
            require_bringup_pass=args.get("require_bringup_pass"),
        )
    elif tool == "set_fastener_torque":
        session.set_fastener_torque(
            str(args["instance_id"]),
            float(args["torque_nm"]),
            source=str(args.get("source") or "declared"),
            note=str(args.get("note") or ""),
        )
    elif tool == "set_adhesive":
        step = args.get("step")
        session.set_adhesive(
            str(args["subject"]),
            str(args["product"]),
            step=int(step) if step is not None else None,
            note=str(args.get("note") or ""),
        )
    elif tool == "write_traveler_package":
        session.write_traveler_package(
            args["path"],
            require_bringup_pass=args.get("require_bringup_pass"),
        )
    elif tool == "seed_bringup_requirements":
        session.seed_bringup_requirements(
            replace=bool(args["replace"]) if "replace" in args else False
        )
    elif tool == "emit_release_bundle":
        session.emit_release_bundle(
            subsystem=str(args.get("subsystem") or ""),
            contract=dict(args["contract"]) if args.get("contract") is not None else None,
            allow_refuse=bool(args["allow_refuse"]) if "allow_refuse" in args else True,
            write_path=str(args["write_path"]) if args.get("write_path") else None,
        )
    elif tool == "check_locomotion_research":
        session.check_locomotion_research()
    elif tool == "set_friction_id_evidence":
        mu = args.get("coulomb_mu")
        visc = args.get("viscous")
        session.set_friction_id_evidence(
            status=str(args.get("status") or "declared"),
            coulomb_mu=float(mu) if mu is not None else None,
            viscous=float(visc) if visc is not None else None,
            source=str(args.get("source") or ""),
            note=str(args.get("note") or ""),
            content_sha256=(str(args["content_sha256"]) if args.get("content_sha256") else None),
        )
    elif tool == "run_step_schedule":
        session.run_step_schedule(
            list(args["phases"]) if args.get("phases") is not None else None,
            tip_tilt_deg=float(args.get("tip_tilt_deg") or 20.0),
            min_support_margin_m=float(args.get("min_support_margin_m") or 0.01),
            settle_fraction=float(args.get("settle_fraction") or 0.6),
        )
    elif tool == "solve_balance_controller":
        session.solve_balance_controller(
            dict(args["request"]) if args.get("request") is not None else None
        )
    elif tool == "run_balance_controller":
        session.run_balance_controller(
            duration_s=float(args.get("duration_s") or 1.5),
            push_n=list(args["push_n"]) if args.get("push_n") is not None else None,
            push_at_s=float(args.get("push_at_s") or 0.4),
            torque_limit_nm=float(args.get("torque_limit_nm") or 200.0),
            friction=float(args.get("friction") or 0.7),
            target_com_xy_m=(
                list(args["target_com_xy_m"])
                if args.get("target_com_xy_m") is not None
                else None
            ),
            speed_factor=float(args.get("speed_factor") or 0.0),
            control_rate_hz=float(args.get("control_rate_hz") or 250.0),
        )
    elif tool == "run_locomotion_sim":
        session.run_locomotion_sim(
            list(args["phases"]) if args.get("phases") is not None else None,
            speed_factor=float(args.get("speed_factor") or 0.0),
            control_rate_hz=float(args.get("control_rate_hz") or 250.0),
            torque_limit_nm=float(args.get("torque_limit_nm") or 200.0),
            friction=float(args.get("friction") or 0.7),
            lateral_m=float(args.get("lateral_m") or 0.03),
            seed=int(args.get("seed") or 0),
        )
    elif tool == "compile_simulation_contract":
        session.compile_simulation_contract(seed=int(args.get("seed") or 0))
    elif tool == "run_simulation_episode":
        session.run_simulation_episode(
            list(args.get("actions") or []),
            seed=int(args.get("seed") or 0),
        )
    elif tool == "run_contact_dynamics":
        session.run_contact_dynamics(dict(args.get("config") or {}))
    elif tool == "run_gait_mpc":
        session.run_gait_mpc(
            list(args.get("phases") or []),
            dict(args.get("config") or {}),
            validate_rollout=bool(args["validate_rollout"])
            if "validate_rollout" in args
            else True,
            speed_factor=float(args.get("speed_factor") or 0.0),
        )
    elif tool == "generate_manufacturing_cad":
        session.generate_manufacturing_cad(dict(args.get("config") or {}))
    elif tool == "run_hil_session":
        session.run_hil_session(
            list(args.get("commands") or []), dict(args.get("config") or {})
        )
    elif tool == "list_balance_adapters":
        session.list_balance_adapters()
    elif tool == "set_balance_adapter":
        session.set_balance_adapter(str(args["adapter_id"]))
    elif tool == "set_hil_sensor_evidence":
        session.set_hil_sensor_evidence(
            status=str(args.get("status") or "declared"),
            content_sha256=(str(args["content_sha256"]) if args.get("content_sha256") else None),
            note=str(args.get("note") or ""),
        )
    elif tool == "export_assembly_build_package":
        session.export_assembly_build_package(
            args["path"],
            include_balance=bool(args["include_balance"]) if "include_balance" in args else True,
        )
    elif tool == "check_fabrication_readiness":
        session.check_fabrication_readiness(
            subsystem=str(args.get("subsystem") or ""),
            contract=dict(args["contract"]) if args.get("contract") is not None else None,
        )
    elif tool == "set_release_detail_records":
        session.set_release_detail_records(list(args.get("records") or []))
    elif tool == "check_release_detail":
        session.check_release_detail()
    elif tool == "check_requirements":
        session.check_requirements(fast=bool(args["fast"]) if "fast" in args else True)
    elif tool == "inspect_system_graph":
        session.inspect_system_graph(
            include_ports=bool(args.get("include_ports") or False),
            run_requirements=bool(args["run_requirements"])
            if "run_requirements" in args
            else True,
            fast=bool(args["fast"]) if "fast" in args else True,
        )
    elif tool == "diagnose_design":
        session.diagnose_design(fast=bool(args["fast"]) if "fast" in args else True)
    elif tool == "plan_revise":
        session.plan_revise(fast=bool(args["fast"]) if "fast" in args else True)
    elif tool == "set_mate_limits":
        limits = args.get("limits") or (0.0, 0.0)
        session.set_mate_limits(
            str(args["child"]),
            (float(limits[0]), float(limits[1])),
        )
    elif tool == "apply_revise":
        session.apply_revise(
            fast=bool(args["fast"]) if "fast" in args else True,
            kinds=list(args["kinds"]) if args.get("kinds") is not None else None,
            record_cycle=bool(args["record_cycle"])
            if "record_cycle" in args
            else True,
        )
    elif tool == "record_revise_cycle":
        session.record_revise_cycle(
            before_graph_sha256=str(args["before_graph_sha256"]),
            after_graph_sha256=str(args["after_graph_sha256"]),
            before_ok=bool(args["before_ok"]),
            after_ok=bool(args["after_ok"]),
            actions_taken=list(args.get("actions_taken") or []),
            note=str(args.get("note") or ""),
        )
    elif tool == "link_requirement_evidence":
        session.link_requirement_evidence(
            str(args["requirement_id"]),
            str(args["evidence_id"]),
            note=str(args.get("note") or ""),
            status=str(args.get("status") or "declared"),
        )
    elif tool == "list_adapter_capabilities":
        session.list_adapter_capabilities(
            layer=args.get("layer"),
            status=args.get("status"),
        )
    elif tool == "unmate_part":
        session.unmate(args["instance_id"])
    elif tool == "remove_instance":
        session.remove_instance(args["instance_id"])
    elif tool == "undo_design":
        session.undo()
    elif tool == "redo_design":
        session.redo()
    elif tool == "import_geometry":
        session.import_geometry(
            args["path"],
            instance_id=args.get("instance_id"),
            part_id=args.get("part_id"),
            position_m=tuple(args.get("position_m") or (0.0, 0.0, 0.0)),
            rotation_deg=tuple(args.get("rotation_deg") or (0.0, 0.0, 0.0)),
        )
    elif tool in {
        "check_design_collisions",
        "judge_geometry",
        "analyse_session",
        "analyse_printability",
        "simulate_session",
        "simulate_design_motion",
        "compile_simulation_contract",
        "run_simulation_episode",
        "record_project_revision",
        "build_guide_session",
        "shopping_list_session",
        "export_design_step",
        "export_design_stl",
        "export_design_dxf",
        "export_design_urdf",
        "assembly_product_tree",
        "exploded_view",
        "screen_harness_bends",
        "unfold_sheet_metal",
        "mesh_independence_study",
        "compare_trade",
        "screen_pinout_completeness",
        "monte_carlo_tool_pose",
        "measure_geometry",
        "ballooned_explode",
        "plate_buckling",
        "gearbox_plant",
        "interpolate_material_e",
        "screen_identified_flex",
        "screen_control_bandwidth",
        "screen_scanner_reach",
        "save_design",
        "load_design",
    }:
        # Read-only / side-effect tools: re-run the verifier for digest, but
        # do not require identical side files on replay.
        if tool == "check_design_collisions":
            session.check_collisions()
        elif tool == "judge_geometry":
            session.judge_geometry()
        elif tool == "analyse_session":
            session.analyse(applied_load_kg=float(args.get("applied_load_kg") or 30.0))
        elif tool == "analyse_printability":
            session.analyse_printability(
                instance_id=args.get("instance_id"),
                profile=args.get("profile"),
                stamp=bool(args["stamp"]) if "stamp" in args else True,
            )
        elif tool == "simulate_session":
            session.simulate(
                lateral_push_n=float(args.get("lateral_push_n") or 0.0),
                payload_kg=float(args.get("payload_kg") or 0.0),
                duration_s=float(args.get("duration_s") or 2.0),
            )
        elif tool == "simulate_design_motion":
            session.simulate_motion(
                args.get("targets") or {},
                duration_s=float(args.get("duration_s") or 2.0),
                frame_rate=float(args.get("frame_rate") or 20.0),
                profile=str(args.get("profile") or "smooth"),
                include_frames=bool(args.get("include_frames", True)),
                sparse=bool(args.get("sparse", True)),
                auto_stroke=bool(args.get("auto_stroke", True)),
                commit=bool(args.get("commit") or False),
                float_base=(None if "float_base" not in args else bool(args.get("float_base"))),
            )
        elif tool == "compile_simulation_contract":
            session.compile_simulation_contract(seed=int(args.get("seed") or 0))
        elif tool == "run_simulation_episode":
            session.run_simulation_episode(
                list(args.get("actions") or []),
                seed=int(args.get("seed") or 0),
            )
        elif tool == "record_project_revision":
            session.record_project_revision(
                contract_sha256=(
                    str(args["contract_sha256"])
                    if args.get("contract_sha256")
                    else None
                ),
                author=str(args.get("author") or "agent"),
                reason=str(args.get("reason") or ""),
                status=str(args.get("status") or "draft"),
            )
        elif tool == "build_guide_session":
            session.build_guide()
        elif tool == "shopping_list_session":
            session.shopping_list()
        elif tool == "save_design":
            session.save(document_id=args.get("document_id"))
        elif tool == "load_design":
            session.load_document(args["path"])
        elif tool == "export_design_step":
            session.export_step(path=args.get("path"))
        elif tool == "export_design_stl":
            session.export_stl(
                path=args.get("path") or args.get("output_path"),
                mode=str(args.get("mode") or "assembly"),
                linear_deflection=float(args.get("linear_deflection") or 0.1),
                angular_deflection=float(args.get("angular_deflection") or 0.5),
                binary=bool(args["binary"]) if "binary" in args else True,
            )
        elif tool == "export_design_dxf":
            session.export_dxf(
                path=args.get("path"),
                include_all=bool(args.get("include_all") or False),
                kerf_m=float(args.get("kerf_m") or 0.0),
            )
        elif tool == "export_design_urdf":
            session.export_urdf(
                path=args.get("path"), xacro=bool(args.get("xacro") or False)
            )
        elif tool == "assembly_product_tree":
            session.assembly_product_tree()
        elif tool == "exploded_view":
            session.exploded_view(factor=float(args.get("factor") or 1.5))
        elif tool == "screen_harness_bends":
            session.screen_harness_bends(
                args.get("waypoints_m"),
                min_radius_m=float(args["min_radius_m"]),
                harness_id=str(args.get("harness_id") or ""),
            )
        elif tool == "unfold_sheet_metal":
            kind = str(args.get("kind") or "brake_bend")
            extras = {k: v for k, v in args.items() if k != "kind"}
            session.unfold_sheet_metal(kind, **extras)
        elif tool == "mesh_independence_study":
            session.mesh_independence_study(**{
                k: v for k, v in args.items() if k != "session_id"
            })
        elif tool == "compare_trade":
            session.compare_trade(str(args["challenger_sample"]))
        elif tool == "screen_pinout_completeness":
            session.screen_pinout_completeness()
        elif tool == "monte_carlo_tool_pose":
            session.monte_carlo_tool_pose(
                str(args["instance_id"]),
                samples=int(args.get("samples") or 200),
                seed=int(args.get("seed") or 20260820),
            )
        elif tool == "measure_geometry":
            session.measure_geometry(
                str(args["instance_id"]),
                other_id=args.get("other_id"),
            )
        elif tool == "ballooned_explode":
            session.ballooned_explode(factor=float(args.get("factor") or 1.5))
        elif tool == "plate_buckling":
            session.plate_buckling(**{k: v for k, v in args.items() if k != "session_id"})
        elif tool == "gearbox_plant":
            session.gearbox_plant()
        elif tool == "interpolate_material_e":
            session.interpolate_material_e(
                str(args["table_id"]), float(args["temperature_c"])
            )
        elif tool == "screen_identified_flex":
            session.screen_identified_flex()
        elif tool == "screen_control_bandwidth":
            session.screen_control_bandwidth(
                float(args["bandwidth_fraction"]),
                first_mode_hz=(
                    None
                    if args.get("first_mode_hz") is None
                    else float(args["first_mode_hz"])
                ),
            )
        elif tool == "screen_scanner_reach":
            session.screen_scanner_reach(
                **{k: v for k, v in args.items() if k != "session_id"}
            )
    else:
        raise ValueError(f"cannot replay design tool {tool!r}")

    # Collapse the replay's own recordings so digests compare to the original
    # call sequence length, not a doubled log.
    del session.calls[before_count:]


class DesignSessionRegistry:
    """In-process registry of live design sessions."""

    def __init__(self, workspace: str | Path = ".") -> None:
        self.workspace = Path(workspace)
        self._sessions: dict[str, DesignSession] = {}

    @gated("physical_agent.hardware.design_session.DesignSessionRegistry.create")
    def create(
        self,
        *,
        document_id: str | None = None,
        editor: EditSession | None = None,
        sample: str | None = None,
        source_path: str | None = None,
    ) -> DesignSession:
        session_id = f"design-{uuid.uuid4().hex[:12]}"
        session = DesignSession(
            session_id,
            self.workspace,
            editor=editor,
            document_id=document_id,
            sample=sample,
            source_path=source_path,
        )
        self._sessions[session_id] = session
        return session

    @gated("physical_agent.hardware.design_session.DesignSessionRegistry.create_from_sample")
    def create_from_sample(self, name: str) -> DesignSession:
        editor = EditSession.from_sample(name)
        return self.create(editor=editor, sample=name, document_id=name)

    def get(self, session_id: str) -> DesignSession:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError(f"unknown design session {session_id!r}") from exc

    @gated("physical_agent.hardware.design_session.DesignSessionRegistry.open_document")
    def open_document(self, path: str | Path) -> DesignSession:
        document = load_document(path)
        session = self.create(
            editor=EditSession(document.assembly),
            document_id=document.document_id,
            source_path=str(Path(path).resolve()),
        )
        session.initial_scene_sha256 = session.scene_sha256()
        return session

    @gated("physical_agent.hardware.design_session.DesignSessionRegistry.open_project")
    def open_project(
        self,
        project_id: str,
        *,
        document_id: str | None = None,
    ) -> DesignSession:
        """Load a project member into a live ``DesignSession`` agents can edit."""

        from .document import design_root
        from .project import open_project_session

        project = open_project_session(project_id, self.workspace)
        doc_id = document_id or project.project.active_document_id
        if doc_id is None:
            session = self.create()
            session.project_id = project_id
            return session
        opened = project.open(doc_id, activate=True)
        path = design_root(self.workspace) / f"{doc_id}.json"
        session = self.create(
            editor=opened.session,
            document_id=doc_id,
            source_path=str(path.resolve()) if path.is_file() else None,
        )
        session.project_id = project_id
        session.initial_scene_sha256 = session.scene_sha256()
        return session

    @gated("physical_agent.hardware.design_session.DesignSessionRegistry.register")
    def register(self, session: DesignSession) -> DesignSession:
        self._sessions[session.session_id] = session
        return session


def transform_snapshot(transform: Transform | None) -> dict[str, Any]:
    world = transform or Transform()
    return {
        "position_m": list(world.position_m),
        "rotation_euler_xyz_rad": list(world.rotation_euler_xyz_rad),
    }


__all__ = [
    "DesignSession",
    "DesignSessionRegistry",
    "DesignToolCall",
    "DesignTranscript",
    "EditorError",
    "replay_design_transcript",
    "transform_snapshot",
]
