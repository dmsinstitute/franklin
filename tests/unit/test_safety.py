from pathlib import Path

import pytest

from physical_agent.safety import (
    AppConfig,
    SafetyViolation,
    assert_safe_goal,
    load_config,
    resolve_output_path,
)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        schema_version="1.0",
        capability_tier="A",
        random_seed=7,
        artifact_root="artifacts",
        run_root="runs",
        allowed_output_roots=["artifacts", "runs"],
        allowed_adapters=["analytic_cad"],
        deny_goal_terms=["weapon", "autonomous engagement"],
    )


def test_default_config_loads() -> None:
    assert load_config().capability_tier == "A"


def test_safe_goal_is_accepted(config: AppConfig) -> None:
    assert_safe_goal("assemble a 3D-printer linear axis", config)


def test_prohibited_goal_is_rejected(config: AppConfig) -> None:
    with pytest.raises(SafetyViolation, match="weapon"):
        assert_safe_goal("design a weapon mount", config)


def test_output_path_stays_in_allowlist(config: AppConfig, tmp_path: Path) -> None:
    result = resolve_output_path("runs/example/report.json", config, root=tmp_path)
    assert result == tmp_path / "runs" / "example" / "report.json"


def test_output_path_escape_is_rejected(config: AppConfig, tmp_path: Path) -> None:
    with pytest.raises(SafetyViolation, match="outside"):
        resolve_output_path("../report.json", config, root=tmp_path)

