"""Bounded loaders and deterministic verification for bundled benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from .cad import AnalyticCadAdapter, standard_part_request
from .geometry import (
    AABBClearanceAdapter,
    DeterministicSceneAdapter,
    ToolAccessibilityAdapter,
)
from .kinematics import verify_scene_kinematics
from .motion import DeterministicReachabilityAdapter
from .types import AccessibilityQuery, ReachabilityQuery, Vector3


def _read_json(root: Path, reference: str) -> dict[str, Any]:
    if not reference or Path(reference).is_absolute():
        raise ValueError("benchmark references must be non-empty repository-relative paths")
    candidate = (root / reference).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError(f"benchmark reference escapes repository root: {reference}")
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing benchmark fixture: {reference}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"benchmark fixture must contain a JSON object: {reference}")
    return payload


@dataclass(frozen=True)
class PrinterAxisBenchmark:
    repository_root: Path
    scenario: Mapping[str, Any]
    components: tuple[Mapping[str, Any], ...]
    tools: tuple[Mapping[str, Any], ...]
    robot: Mapping[str, Any]
    initial_operations: Mapping[str, Any]
    repaired_operations: Mapping[str, Any]
    initial_access_scene: Mapping[str, Any]
    repaired_access_scene: Mapping[str, Any]
    viewer_scene: Mapping[str, Any]
    reachability_targets: Mapping[str, Any]
    invalid_variants: tuple[Mapping[str, Any], ...]
    acceptance_criteria: Mapping[str, Any]
    seeds: Mapping[str, Any]


@dataclass(frozen=True)
class PrinterAxisAdapterReport:
    payload: Mapping[str, Any]

    @property
    def passed(self) -> bool:
        return bool(self.payload["passed"])

    def as_dict(self) -> dict[str, Any]:
        return dict(self.payload)

    def canonical_json(self) -> str:
        return json.dumps(self.payload, indent=2, sort_keys=True) + "\n"


def load_printer_axis_benchmark(
    repository_root: str | Path = ".",
) -> PrinterAxisBenchmark:
    """Load only the allowlisted printer-axis fixture graph beneath a repository."""

    root = Path(repository_root).resolve()
    scenario = _read_json(root, "benchmarks/printer_axis/scenario.json")
    component_manifest = _read_json(root, str(scenario["component_manifest"]))
    component_refs = component_manifest.get("component_records")
    if not isinstance(component_refs, list) or len(component_refs) < 10:
        raise ValueError("printer-axis benchmark requires at least ten component records")
    components = tuple(_read_json(root, str(reference)) for reference in component_refs)
    component_ids = [str(item.get("id")) for item in components]
    if len(component_ids) != len(set(component_ids)):
        raise ValueError("printer-axis component IDs must be unique")

    tool_refs = scenario.get("tools")
    if not isinstance(tool_refs, list) or len(tool_refs) != 3:
        raise ValueError("printer-axis benchmark requires exactly three tools")
    tools = tuple(_read_json(root, str(reference)) for reference in tool_refs)

    invalid_refs = scenario.get("invalid_variants")
    if not isinstance(invalid_refs, list) or len(invalid_refs) < 2:
        raise ValueError("printer-axis benchmark requires two invalid variants")
    invalid_variants = tuple(
        _read_json(root, str(reference)) for reference in invalid_refs
    )

    seeds = _read_json(root, str(scenario["seeds"]))
    required_seeds = {
        "master",
        "cad",
        "initial_scene",
        "repaired_scene",
        "reachability",
        "nominal_episode",
        "failure_episode",
        "recovery_episode",
    }
    available_seed_aliases = set(seeds)
    if "dropped_fastener_failure" in available_seed_aliases:
        available_seed_aliases.add("failure_episode")
    if "dropped_fastener_recovery" in available_seed_aliases:
        available_seed_aliases.add("recovery_episode")
    missing_seeds = required_seeds - available_seed_aliases
    if missing_seeds:
        raise ValueError(f"printer-axis seed manifest is incomplete: {sorted(missing_seeds)}")

    return PrinterAxisBenchmark(
        repository_root=root,
        scenario=scenario,
        components=components,
        tools=tools,
        robot=_read_json(root, str(scenario["robot"])),
        initial_operations=_read_json(
            root, str(scenario["initial_operation_sequence"])
        ),
        repaired_operations=_read_json(
            root, str(scenario["repaired_operation_sequence"])
        ),
        initial_access_scene=_read_json(root, str(scenario["initial_access_scene"])),
        repaired_access_scene=_read_json(root, str(scenario["repaired_access_scene"])),
        viewer_scene=_read_json(root, str(scenario["viewer_scene"])),
        reachability_targets=_read_json(
            root, str(scenario["reachability_targets"])
        ),
        invalid_variants=invalid_variants,
        acceptance_criteria=_read_json(root, str(scenario["acceptance_criteria"])),
        seeds=seeds,
    )


def _access_result(scene_record: Mapping[str, Any]) -> dict[str, Any]:
    raw_objects = scene_record.get("scene_objects")
    raw_query = scene_record.get("accessibility_query")
    if not isinstance(raw_objects, list) or not isinstance(raw_query, Mapping):
        raise ValueError("access-scene fixture is missing objects or a query")
    scene = DeterministicSceneAdapter().build_scene(
        raw_objects,
        seed=int(scene_record["seed"]),
        frame=str(scene_record.get("frame", "world")),
    )
    query = AccessibilityQuery(
        query_id=str(raw_query["query_id"]),
        target_m=Vector3.from_value(raw_query["target_m"]),
        approach_direction=Vector3.from_value(raw_query["approach_direction"]),
        approach_distance_m=float(raw_query["approach_distance_m"]),
        tool_radius_m=float(raw_query["tool_radius_m"]),
        ignored_object_ids=frozenset(
            str(item) for item in raw_query.get("ignored_object_ids", [])
        ),
    )
    return ToolAccessibilityAdapter().check_access(scene, query).as_dict()


def verify_printer_axis_adapters(
    benchmark: PrinterAxisBenchmark,
) -> PrinterAxisAdapterReport:
    """Run the portable, deterministic subset of the printer-axis benchmark."""

    initial_access = _access_result(benchmark.initial_access_scene)
    repaired_access = _access_result(benchmark.repaired_access_scene)

    clearance_criterion = next(
        item
        for item in benchmark.acceptance_criteria["criteria"]
        if item["id"] == "repaired_scene_clearance"
    )
    repaired_scene = DeterministicSceneAdapter().build_scene(
        benchmark.viewer_scene["scene_objects"],
        seed=int(benchmark.viewer_scene["seed"]),
        frame=str(benchmark.viewer_scene.get("frame", "world")),
    )
    repaired_clearance = AABBClearanceAdapter().check(
        repaired_scene,
        float(clearance_criterion["threshold"]),
        ignored_pairs=[
            (str(pair[0]), str(pair[1]))
            for pair in clearance_criterion["ignored_assembled_contact_pairs"]
        ],
    )

    reachability_adapter = DeterministicReachabilityAdapter.from_robot_record(
        benchmark.robot,
        seed=int(benchmark.seeds["reachability"]),
    )
    raw_targets = benchmark.reachability_targets.get("targets")
    if not isinstance(raw_targets, list):
        raise ValueError("reachability fixture requires a targets list")
    reachability = tuple(
        reachability_adapter.check(
            ReachabilityQuery(
                query_id=str(item["query_id"]),
                target_m=Vector3.from_value(item["target_m"]),
                allowed_arms=tuple(str(arm) for arm in item.get("allowed_arms", [])),
            )
        ).as_dict()
        for item in raw_targets
    )

    cad_adapter = AnalyticCadAdapter()
    cad_artifacts = []
    for kind in ("frame", "rail", "carriage", "bracket"):
        artifact = cad_adapter.generate(
            standard_part_request(
                kind,  # type: ignore[arg-type]
                seed=int(benchmark.seeds["cad"]),
            )
        )
        cad_artifacts.append(
            {
                "part_id": artifact.request.part_id,
                "part_kind": artifact.request.part_kind,
                "backend": artifact.backend,
                "dimensions_m": artifact.request.dimensions_m.as_list(),
                "primitive_count": len(artifact.primitives),
                "facet_count": artifact.stl_ascii.count("facet normal"),
                "mesh_sha256": artifact.mesh_sha256,
            }
        )

    expected_initial = benchmark.initial_access_scene.get("expected_result", {})
    expected_repaired = benchmark.repaired_access_scene.get("expected_result", {})
    access_passed = (
        initial_access["accessible"] is expected_initial.get("accessible")
        and initial_access["blocked_by"] == expected_initial.get("blocked_by")
        and repaired_access["accessible"] is expected_repaired.get("accessible")
        and repaired_access["blocked_by"] == expected_repaired.get("blocked_by")
    )
    reachability_passed = all(result["reachable"] for result in reachability)
    kinematics = verify_scene_kinematics(benchmark.viewer_scene)
    payload = {
        "schema_version": "1.0",
        "benchmark_id": benchmark.scenario["id"],
        "passed": (
            access_passed
            and reachability_passed
            and repaired_clearance.passed
            and bool(kinematics["passed"])
        ),
        "seeds": {
            "cad": int(benchmark.seeds["cad"]),
            "initial_scene": int(benchmark.seeds["initial_scene"]),
            "repaired_scene": int(benchmark.seeds["repaired_scene"]),
            "reachability": int(benchmark.seeds["reachability"]),
        },
        "checks": {
            "initial_fastener_access": initial_access,
            "repaired_fastener_access": repaired_access,
            "repaired_scene_clearance": repaired_clearance.as_dict(),
            "reachability": list(reachability),
            "cad_artifacts": cad_artifacts,
            "scene_kinematics": kinematics,
        },
        "scope": {
            "cad": "deterministic box tessellation",
            "physics": "static AABB and straight capsule sweep",
            "motion": "spherical workspace pre-filter",
            "kinematics": "support, drive-train continuity, render containment",
            "not_claimed": ["rigid-body dynamics", "IK", "self-collision", "grasp success"],
        },
    }
    return PrinterAxisAdapterReport(payload)
