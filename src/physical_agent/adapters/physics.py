"""A deterministic analytic physics-style adapter for bounded MVP checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .geometry import AABBClearanceAdapter, DeterministicSceneAdapter
from .types import ClearanceReport, SceneManifest, SceneObject


@dataclass(frozen=True)
class StaticSceneResult:
    """Typed output of deterministic scene construction and broad-phase checks."""

    scene: SceneManifest
    clearance: ClearanceReport

    @property
    def passed(self) -> bool:
        return self.clearance.passed

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": "deterministic_static_scene",
            "backend": "analytic_aabb",
            "passed": self.passed,
            "scene": self.scene.as_dict(),
            "clearance": self.clearance.as_dict(),
        }


class DeterministicPhysicsAdapter:
    """Bounded scene/AABB verifier used when a rigid-body engine is unavailable."""

    def __init__(self, *, collision_tolerance_m: float = 1e-12) -> None:
        self._scene = DeterministicSceneAdapter()
        self._clearance = AABBClearanceAdapter(
            collision_tolerance_m=collision_tolerance_m
        )

    def build_and_check(
        self,
        objects: Iterable[SceneObject | Mapping[str, Any] | Any],
        *,
        seed: int,
        minimum_clearance_m: float,
        ignored_pairs: Iterable[tuple[str, str]] = (),
        frame: str = "world",
    ) -> StaticSceneResult:
        scene = self._scene.build_scene(objects, seed=seed, frame=frame)
        report = self._clearance.check(
            scene,
            minimum_clearance_m,
            ignored_pairs=ignored_pairs,
        )
        return StaticSceneResult(scene=scene, clearance=report)

