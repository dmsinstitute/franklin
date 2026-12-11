"""Local capability and output-path boundaries for the MVP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class SafetyViolation(ValueError):
    """Raised when a requested scenario crosses an MVP safety boundary."""


class AppConfig(BaseModel):
    """Validated local configuration."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    capability_tier: str = "A"
    private_by_default: bool = True
    random_seed: int
    artifact_root: str
    run_root: str
    allowed_output_roots: list[str]
    allowed_adapters: list[str]
    deny_goal_terms: list[str] = Field(default_factory=list)


def repository_root() -> Path:
    """Return the repository root from the installed/source package location."""

    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load the local configuration without performing interpolation."""

    config_path = Path(path) if path else repository_root() / "configs" / "default.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        payload: Any = yaml.safe_load(handle)
    return AppConfig.model_validate(payload)


def assert_safe_goal(goal: str, config: AppConfig) -> None:
    """Reject goals outside the benign tier-A implementation boundary."""

    if config.capability_tier != "A":
        raise SafetyViolation(
            f"this build implements capability tier A only, not {config.capability_tier!r}"
        )
    normalized = " ".join(goal.lower().split())
    matched = sorted(term for term in config.deny_goal_terms if term.lower() in normalized)
    if matched:
        raise SafetyViolation(
            "scenario rejected by local capability policy; matched prohibited term(s): "
            + ", ".join(matched)
        )


def resolve_output_path(
    requested: str | Path,
    config: AppConfig,
    *,
    root: Path | None = None,
) -> Path:
    """Resolve an output path and enforce configured repository-local roots."""

    repo = (root or repository_root()).resolve()
    raw = Path(requested)
    resolved = (raw if raw.is_absolute() else repo / raw).resolve()
    allowed = [(repo / entry).resolve() for entry in config.allowed_output_roots]
    if not any(resolved == base or resolved.is_relative_to(base) for base in allowed):
        raise SafetyViolation(
            f"output path {resolved} is outside configured roots: "
            + ", ".join(str(path) for path in allowed)
        )
    return resolved

