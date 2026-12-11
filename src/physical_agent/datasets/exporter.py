"""Deterministic episode generation and local dataset export."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

from physical_agent.datasets.models import Episode, EpisodeKind, EpisodeStep


class DatasetValidationError(ValueError):
    """Raised when an exported dataset fails its own schema or hash checks."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _trace_hash(trace: list[dict[str, Any]]) -> str:
    return _sha256(_canonical_bytes(trace))


def _kind_for_index(index: int) -> EpisodeKind:
    return (
        EpisodeKind.NOMINAL,
        EpisodeKind.PERTURBATION,
        EpisodeKind.FAILURE,
        EpisodeKind.RECOVERY,
    )[index % 4]


def _failure_family(index: int) -> str:
    """Pair one failure and recovery, alternating causal family per cycle."""

    return ("shifted_rail", "dropped_fastener")[(index // 4) % 2]


def _randomization(rng: random.Random, kind: EpisodeKind) -> dict[str, float]:
    if kind == EpisodeKind.NOMINAL:
        return {"friction_scale": 1.0, "mass_scale": 1.0, "pose_offset_mm": 0.0}
    return {
        "friction_scale": round(rng.uniform(0.75, 1.25), 6),
        "mass_scale": round(rng.uniform(0.98, 1.02), 6),
        "pose_offset_mm": round(rng.uniform(-2.0, 2.0), 6),
    }


def generate_episodes(
    trace: Iterable[dict[str, Any]],
    *,
    scenario_id: str,
    count: int,
    base_seed: int,
    model_version: str,
    source_hashes: dict[str, str],
    episode_specs: Iterable[Mapping[str, Any]] | None = None,
) -> list[Episode]:
    """Generate replayable labeled episodes from a verified transition trace."""

    if count < 1:
        raise ValueError("episode count must be positive")
    records = list(trace)
    if not records:
        raise ValueError("a verified transition trace is required")
    failed = [record for record in records if record.get("status") != "pass"]
    if failed:
        raise ValueError("dataset generation requires a fully verified trace")

    authored_schedule = list(episode_specs or [])
    if authored_schedule and count > len(authored_schedule):
        raise ValueError(
            f"episode count {count} exceeds the authored seed schedule "
            f"of {len(authored_schedule)} episodes"
        )

    lineage_hash = _trace_hash(records)
    episodes: list[Episode] = []
    for episode_index in range(count):
        authored = authored_schedule[episode_index] if authored_schedule else None
        seed = int(authored["seed"]) if authored is not None else base_seed + episode_index
        rng = random.Random(seed)
        kind = (
            EpisodeKind(str(authored["kind"]))
            if authored is not None
            else _kind_for_index(episode_index)
        )
        randomization = _randomization(rng, kind)
        failure_at = (
            len(records) // 2
            if kind in {EpisodeKind.FAILURE, EpisodeKind.RECOVERY}
            else -1
        )
        failure_family = (
            str(authored.get("failure_family", ""))
            if authored is not None
            else (
                _failure_family(episode_index)
                if kind in {EpisodeKind.FAILURE, EpisodeKind.RECOVERY}
                else ""
            )
        )
        if kind in {EpisodeKind.FAILURE, EpisodeKind.RECOVERY} and failure_family not in {
            "shifted_rail",
            "dropped_fastener",
        }:
            raise ValueError(
                "failure and recovery schedule entries require failure_family "
                "shifted_rail or dropped_fastener"
            )
        if kind in {EpisodeKind.NOMINAL, EpisodeKind.PERTURBATION} and failure_family:
            raise ValueError("nominal and perturbation schedule entries cannot name a failure")
        steps: list[EpisodeStep] = []
        for step_index, record in enumerate(records):
            event = None
            predicates = {"operation_verified": True}
            inspection: dict[str, Any] = {
                "verifier_status": record.get("status", "pass"),
                "checks": record.get("checks", []),
            }
            if step_index == failure_at:
                if kind == EpisodeKind.FAILURE:
                    predicates["operation_verified"] = False
                    event = failure_family
                    if failure_family == "shifted_rail":
                        inspection["rail_shift_mm"] = round(
                            0.65 + rng.random() * 0.2, 6
                        )
                    else:
                        inspection["fastener_retained"] = False
                elif kind == EpisodeKind.RECOVERY:
                    event = (
                        "rail_realigned"
                        if failure_family == "shifted_rail"
                        else "dropped_fastener_regrasped"
                    )
                    inspection["recovery_attempts"] = 1
            operation_id = str(record.get("operation_id", f"operation_{step_index}"))
            state_hash = str(record.get("after_hash") or record.get("state_hash") or lineage_hash)
            steps.append(
                EpisodeStep(
                    index=step_index,
                    timestamp_s=round(step_index * 0.5, 6),
                    operation_id=operation_id,
                    task=f"assemble {scenario_id}",
                    subgoal=str(record.get("description") or operation_id.replace("_", " ")),
                    assembly_state_hash=state_hash,
                    observation={
                        "rgb_ref": f"synthetic://{scenario_id}/{seed}/{step_index}/rgb",
                        "depth_ref": f"synthetic://{scenario_id}/{seed}/{step_index}/depth",
                        "segmentation_ref": (
                            f"synthetic://{scenario_id}/{seed}/{step_index}/segmentation"
                        ),
                        "object_pose_frame": "workspace",
                    },
                    robot_state={
                        "left_gripper_open": float(step_index % 2 == 0),
                        "right_gripper_open": float(step_index % 2 != 0),
                    },
                    action={
                        "operation": operation_id,
                        "control_mode": "symbolic_replay",
                    },
                    tool_state={
                        "occupied_by": record.get("tool"),
                        "available": True,
                    },
                    success_predicates=predicates,
                    inspection_results=inspection,
                    event=event,
                )
            )

        success = kind != EpisodeKind.FAILURE
        episodes.append(
            Episode(
                episode_id=f"{scenario_id}-{episode_index:06d}",
                scenario_id=scenario_id,
                seed=seed,
                kind=kind,
                model_version=model_version,
                provenance={**source_hashes, "trace_sha256": lineage_hash},
                randomization=randomization,
                steps=steps,
                success=success,
                failure_type=failure_family if kind == EpisodeKind.FAILURE else None,
                causal_hypothesis=(
                    (
                        "rail moved outside alignment tolerance during tightening"
                        if failure_family == "shifted_rail"
                        else "fastener escaped the gripper during cover installation"
                    )
                    if kind == EpisodeKind.FAILURE
                    else None
                ),
                intervention=(
                    (
                        "loosen fasteners, realign rail, and reverify parallelism"
                        if failure_family == "shifted_rail"
                        else "retrieve fastener and regrasp"
                    )
                    if kind == EpisodeKind.RECOVERY
                    else None
                ),
                recovery_outcome=(
                    "operation resumed from a reverified state"
                    if kind == EpisodeKind.RECOVERY
                    else None
                ),
            )
        )
    return episodes


def _write_json(path: Path, payload: Any) -> str:
    data = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _sha256(data)


def write_dataset(
    episodes: Iterable[Episode],
    output_dir: str | Path,
    *,
    format_name: str = "internal",
) -> Path:
    """Write internal JSONL and, optionally, a LeRobot-oriented adapter layout."""

    items = list(episodes)
    if not items:
        raise ValueError("at least one episode is required")
    if format_name not in {"internal", "lerobot"}:
        raise ValueError(f"unsupported dataset format: {format_name}")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    jsonl_path = root / "episodes.jsonl"
    lines = [
        json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=True)
        for item in items
    ]
    jsonl_data = ("\n".join(lines) + "\n").encode()
    jsonl_path.write_bytes(jsonl_data)

    files = {"episodes.jsonl": _sha256(jsonl_data)}
    if format_name == "lerobot":
        adapter_root = root / "lerobot"
        for index, item in enumerate(items):
            relative = Path("lerobot") / "episodes" / f"episode_{index:06d}.json"
            files[str(relative)] = _write_json(
                root / relative,
                {
                    "episode_index": index,
                    "task": item.steps[0].task,
                    "seed": item.seed,
                    "kind": item.kind.value,
                    "success": item.success,
                    "frames": [
                        {
                            "frame_index": step.index,
                            "timestamp": step.timestamp_s,
                            "observation": step.observation,
                            "state": step.robot_state,
                            "action": step.action,
                            "operation_id": step.operation_id,
                            "assembly_state_hash": step.assembly_state_hash,
                        }
                        for step in item.steps
                    ],
                },
            )
        info_relative = Path("lerobot") / "meta" / "info.json"
        files[str(info_relative)] = _write_json(
            adapter_root / "meta" / "info.json",
            {
                "codebase_version": "v0.1",
                "adapter": "physical_agent_lerobot_json_v0",
                "episode_count": len(items),
                "features": {
                    "observation": "structured_refs",
                    "state": "robot_state",
                    "action": "symbolic_operation",
                },
                "note": "Converter-ready JSON adapter; media encoding is a later solver milestone.",
            },
        )

    kind_counts = {kind.value: 0 for kind in EpisodeKind}
    for item in items:
        kind_counts[item.kind.value] += 1
    manifest = {
        "schema_version": "1.0",
        "format": format_name,
        "episode_count": len(items),
        "kinds": kind_counts,
        "seeds": [item.seed for item in items],
        "files": files,
        "source_trace_sha256": items[0].provenance["trace_sha256"],
    }
    _write_json(root / "manifest.json", manifest)
    validate_dataset(root)
    return root


def validate_dataset(root: str | Path) -> dict[str, Any]:
    """Validate every episode and every manifest hash."""

    dataset_root = Path(root)
    manifest_path = dataset_root / "manifest.json"
    jsonl_path = dataset_root / "episodes.jsonl"
    if not manifest_path.is_file() or not jsonl_path.is_file():
        raise DatasetValidationError("dataset is missing manifest.json or episodes.jsonl")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lines = [line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    episodes = [Episode.model_validate_json(line) for line in lines]
    if len(episodes) != manifest.get("episode_count"):
        raise DatasetValidationError("episode count does not match manifest")
    for relative, expected in manifest.get("files", {}).items():
        path = dataset_root / relative
        if not path.is_file():
            raise DatasetValidationError(f"manifest file is missing: {relative}")
        actual = _sha256(path.read_bytes())
        if actual != expected:
            raise DatasetValidationError(f"hash mismatch for {relative}")
    if len({item.seed for item in episodes}) != len(episodes):
        raise DatasetValidationError("episode seeds must be unique")
    return {
        "status": "pass",
        "episode_count": len(episodes),
        "format": manifest["format"],
        "kinds": manifest["kinds"],
    }
