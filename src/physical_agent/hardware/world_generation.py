"""Procedural environment generation from FEL constraints (spec §13, §38).

FEL environment specification → scene graph → MuJoCo world instantiation →
validity checks → hashed curriculum record.

Uses :mod:`physical_agent.hardware.world` for real MuJoCo MJCF (heightfields /
primitives) via :class:`~physical_agent.sim.runtime.MuJoCoRuntime`. Generated
environments remain estimated curricula — not physical validation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import random
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


GENERATOR_VERSION = "franklin.envgen.v2"

#: Map EnvironmentSpec hints onto hardware.world kinds.
_KIND_ALIASES: dict[str, str] = {
    "table": "flat",
    "flat": "flat",
    "floor": "flat",
    "rough": "rough",
    "rubble": "rubble",
    "stairs": "stairs",
    "slopes": "slopes",
    "gaps": "gaps",
    "friction": "friction_patches",
    "friction_patches": "friction_patches",
    "obstacle": "obstacle_course",
    "obstacle_course": "obstacle_course",
    "obstruction": "obstacle_course",
    "clutter": "rubble",
}


class EnvironmentDifficulty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    obstruction: float = Field(default=0.0, ge=0.0, le=1.0)
    clutter: float = Field(default=0.0, ge=0.0, le=1.0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    overall: float = Field(default=0.0, ge=0.0, le=1.0)


class EnvironmentSpec(BaseModel):
    """FEL environment specification — what the world must contain."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    description: str = ""
    required_entities: list[dict[str, Any]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    intended_alternatives: int = Field(default=1, ge=1)
    difficulty_target: float = Field(default=0.5, ge=0.0, le=1.0)
    learning_objective: str = ""
    world_kind: str | None = None
    compile_mujoco: bool = True

    @model_validator(mode="after")
    def _validate_spec(self) -> EnvironmentSpec:
        if not self.spec_id.strip():
            raise ValueError("spec_id must be non-empty")
        return self


class GeneratedEnvironment(BaseModel):
    """One generated native environment with provenance and difficulty."""

    model_config = ConfigDict(extra="forbid")

    environment_id: str
    spec_id: str
    generator_version: str = GENERATOR_VERSION
    seed: int
    fel_spec: dict[str, Any] = Field(default_factory=dict)
    native_scene: dict[str, Any] = Field(default_factory=dict)
    scene_graph: dict[str, Any] = Field(default_factory=dict)
    difficulty: EnvironmentDifficulty = Field(default_factory=EnvironmentDifficulty)
    validity_passed: bool = True
    validity_notes: list[str] = Field(default_factory=list)
    mujoco_compiled: bool = False
    mujoco_model_hash: str = ""
    world_kind: str = "flat"
    world_digest: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False
    content_sha256: str = ""

    @model_validator(mode="after")
    def _hash(self) -> GeneratedEnvironment:
        if self.physical_validation:
            raise ValueError("generated environments cannot claim physical_validation=True")
        if not self.content_sha256:
            self.content_sha256 = _sha256(
                {
                    "environment_id": self.environment_id,
                    "spec_id": self.spec_id,
                    "seed": self.seed,
                    "fel_spec": self.fel_spec,
                    "native_scene": self.native_scene,
                    "world_digest": self.world_digest,
                    "mujoco_model_hash": self.mujoco_model_hash,
                }
            )
        return self


def environment_schema() -> dict[str, Any]:
    return {
        "spec": EnvironmentSpec.model_json_schema(),
        "environment": GeneratedEnvironment.model_json_schema(),
        "generator_version": GENERATOR_VERSION,
        "physical_validation": False,
    }


def _resolve_world_kind(spec: EnvironmentSpec) -> str:
    if spec.world_kind:
        key = spec.world_kind.strip().lower()
        return _KIND_ALIASES.get(key, key if key in _KIND_ALIASES.values() else "flat")
    blob = " ".join(
        [
            spec.description,
            *spec.constraints,
            *[str(item.get("kind") or item) for item in spec.required_entities],
        ]
    ).lower()
    for token, kind in _KIND_ALIASES.items():
        if token in blob:
            return kind
    if spec.difficulty_target >= 0.75:
        return "obstacle_course"
    if spec.difficulty_target >= 0.45:
        return "rubble"
    return "flat"


def _scene_graph_from_world(world: Any, spec: EnvironmentSpec, *, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    entities: list[dict[str, Any]] = [
        {
            "entity_id": "ground",
            "kind": "ground",
            "properties": {"world_kind": world.kind, "digest": world.digest},
            "pose": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
    ]
    for idx, ent in enumerate(spec.required_entities):
        entities.append(
            {
                "entity_id": f"e_{idx}_{str(ent.get('kind') or 'object')}",
                "kind": str(ent.get("kind") or "object"),
                "properties": dict(ent),
                "pose": {
                    "x": round(rng.uniform(-0.3, 0.3), 4),
                    "y": round(rng.uniform(-0.3, 0.3), 4),
                    "z": round(rng.uniform(0.0, 0.25), 4),
                },
            }
        )
    relations: list[dict[str, Any]] = []
    for ent in entities[1:]:
        relations.append({"subject": ent["entity_id"], "relation": "supported_by", "object": "ground"})
    return {
        "entities": entities,
        "relations": relations,
        "alternatives": spec.intended_alternatives,
        "geom_count": len(getattr(world, "geoms", []) or []),
        "has_heightfield": getattr(world, "heightfield", None) is not None,
    }


@gated("world_generation.generate_environment")
def generate_environment(spec: EnvironmentSpec, *, seed: int = 0) -> GeneratedEnvironment:
    """Deterministic MuJoCo-backed procedural generation from FEL spec.

    Compiles a :func:`physical_agent.hardware.world.generate_world` instance into
    MJCF and loads it through ``MuJoCoRuntime`` when ``compile_mujoco`` is True.
    Failures stay typed; missing MuJoCo does not invent a plant.
    """
    from .world import WORLD_KINDS, generate_world, world_assets_mjcf, world_mjcf

    env_id = f"env_{_sha256([spec.spec_id, seed])[:10]}"
    kind = _resolve_world_kind(spec)
    if kind not in WORLD_KINDS:
        kind = "flat"

    world = generate_world(kind, seed=seed, difficulty=float(spec.difficulty_target))
    scene_graph = _scene_graph_from_world(world, spec, seed=seed)

    obstruction = 0.7 if any("obstruction" in c.lower() for c in spec.constraints) or kind in {
        "obstacle_course",
        "gaps",
        "rubble",
    } else 0.15
    clutter = min(1.0, (len(scene_graph["entities"]) + scene_graph["geom_count"]) / 12.0)
    precision = 0.6 if any("fragile" in str(e).lower() for e in spec.required_entities) else 0.2
    overall = round(obstruction * 0.4 + clutter * 0.3 + precision * 0.3, 4)
    overall = round(overall * 0.7 + spec.difficulty_target * 0.3, 4)
    difficulty = EnvironmentDifficulty(
        obstruction=obstruction,
        clutter=clutter,
        precision=precision,
        overall=overall,
    )

    validity_notes: list[str] = []
    mujoco_compiled = False
    model_hash = ""
    body = world_mjcf(world)
    assets = world_assets_mjcf(world)
    # world_mjcf is a <worldbody> fragment; wrap it into a compileable model.
    xml = (
        f'<mujoco model="franklin_env_{kind}">\n'
        f'  <option timestep="0.002" gravity="0 0 -9.81"/>\n'
        f"{assets}"
        f"  <worldbody>\n{body}  </worldbody>\n"
        f"</mujoco>\n"
    )
    native_scene: dict[str, Any] = {
        "seed": seed,
        "world_kind": kind,
        "world_digest": world.digest,
        "spec_id": spec.spec_id,
        "generator_version": GENERATOR_VERSION,
        "mjcf_sha256": _sha256(xml),
        "entity_count": len(scene_graph["entities"]),
    }

    if spec.compile_mujoco:
        try:
            from physical_agent.sim.runtime import MuJoCoRuntime

            runtime = MuJoCoRuntime(xml, adapter="envgen_mujoco_v1")
            runtime.reset(seed=seed)
            runtime.forward()
            # One free dynamics step proves the plant advances.
            runtime.step()
            model_hash = runtime.model_sha256
            mujoco_compiled = True
            native_scene["nq"] = int(runtime.model.nq)
            native_scene["nv"] = int(runtime.model.nv)
            native_scene["nbody"] = int(runtime.model.nbody)
            native_scene["time_s"] = float(runtime.data.time)
        except Exception as exc:
            validity_notes.append(f"mujoco_compile_failed: {type(exc).__name__}: {exc}")

    validity_passed = bool(scene_graph["entities"]) and (
        mujoco_compiled if spec.compile_mujoco else True
    )
    if not scene_graph["entities"]:
        validity_notes.append("no entities")

    return GeneratedEnvironment(
        environment_id=env_id,
        spec_id=spec.spec_id,
        seed=seed,
        fel_spec=spec.model_dump(mode="json"),
        native_scene=native_scene,
        scene_graph=scene_graph,
        difficulty=difficulty,
        validity_passed=validity_passed,
        validity_notes=validity_notes,
        mujoco_compiled=mujoco_compiled,
        mujoco_model_hash=model_hash,
        world_kind=kind,
        world_digest=world.digest,
    )


@gated("world_generation.generate_curriculum")
def generate_curriculum(
    base_spec: EnvironmentSpec,
    *,
    levels: int = 3,
    seed: int = 0,
) -> list[GeneratedEnvironment]:
    """Generate an increasing-difficulty curriculum for design-failure search."""
    if levels < 1:
        raise ValueError("levels must be >= 1")
    envs: list[GeneratedEnvironment] = []
    for index in range(levels):
        target = min(1.0, max(0.0, base_spec.difficulty_target * 0.4 + index / max(levels - 1, 1) * 0.6))
        level_spec = base_spec.model_copy(
            update={
                "spec_id": f"{base_spec.spec_id}_L{index}",
                "difficulty_target": round(target, 4),
                "learning_objective": base_spec.learning_objective
                or f"curriculum level {index} of {levels}",
            }
        )
        envs.append(generate_environment(level_spec, seed=seed + index))
    return envs


__all__ = [
    "GENERATOR_VERSION",
    "EnvironmentDifficulty",
    "EnvironmentSpec",
    "GeneratedEnvironment",
    "environment_schema",
    "generate_curriculum",
    "generate_environment",
]
