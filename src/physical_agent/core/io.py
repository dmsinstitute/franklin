"""Strict JSON/YAML loading for typed engineering records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from physical_agent.core.models import (
    AcceptanceCriteriaSet,
    BenchmarkScenario,
    Component,
    ObservationSet,
    Robot,
    Scenario,
    Tool,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


class RecordLoadError(ValueError):
    """Raised when a record cannot be decoded or has the wrong top-level shape."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses ambiguous duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class _DeterministicSafeDumper(yaml.SafeDumper):
    """Do not make serialized bytes depend on Python object aliasing."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecordLoadError(f"JSON record contains duplicate key {key!r}")
        result[key] = value
    return result


def load_data(path: str | Path) -> dict[str, Any]:
    """Decode one mapping from JSON or YAML without interpolation or constructors."""

    source = Path(path)
    if not source.is_file():
        raise RecordLoadError(f"record does not exist: {source}")
    try:
        text = source.read_text(encoding="utf-8")
        if source.suffix.lower() == ".json":
            payload = json.loads(text, object_pairs_hook=_unique_json_object)
        elif source.suffix.lower() in {".yaml", ".yml"}:
            payload = yaml.load(text, Loader=_UniqueKeySafeLoader)
        else:
            raise RecordLoadError(f"unsupported record extension: {source.suffix}")
    except RecordLoadError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise RecordLoadError(f"cannot decode {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecordLoadError(f"record must contain one mapping: {source}")
    return payload


def load_model(path: str | Path, model_type: type[ModelT]) -> ModelT:
    """Load and validate one typed record."""

    return model_type.model_validate(load_data(path))


def load_component(path: str | Path) -> Component:
    return load_model(path, Component)


def load_tool(path: str | Path) -> Tool:
    return load_model(path, Tool)


def load_robot(path: str | Path) -> Robot:
    return load_model(path, Robot)


def load_scenario(path: str | Path) -> Scenario | BenchmarkScenario:
    payload = load_data(path)
    model_type = BenchmarkScenario if "initial_operation_sequence" in payload else Scenario
    return model_type.model_validate(payload)


def load_acceptance_criteria(path: str | Path) -> AcceptanceCriteriaSet:
    return load_model(path, AcceptanceCriteriaSet)


def load_observations(path: str | Path) -> ObservationSet:
    return load_model(path, ObservationSet)


def write_json(path: str | Path, payload: Any) -> Path:
    """Write stable human-readable JSON; callers must enforce output policy."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, BaseModel):
        value = payload.model_dump(mode="json", by_alias=True, exclude_none=False)
    else:
        value = payload
    target.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def write_yaml(path: str | Path, payload: Any) -> Path:
    """Write deterministic safe YAML; callers must enforce output policy."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, BaseModel):
        value = payload.model_dump(mode="json", by_alias=True, exclude_none=False)
    else:
        value = payload
    target.write_text(
        yaml.dump(
            value,
            Dumper=_DeterministicSafeDumper,
            sort_keys=True,
            allow_unicode=False,
        ),
        encoding="utf-8",
    )
    return target
