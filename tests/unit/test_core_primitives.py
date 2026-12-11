import hashlib
from pathlib import Path

import pytest

from physical_agent.core import (
    ArtifactStore,
    AssemblyState,
    AuditLog,
    RecordLoadError,
    UnitValue,
    canonical_json,
    content_hash,
    load_data,
    write_yaml,
)


def test_unit_value_normalizes_to_si_without_losing_source() -> None:
    value = UnitValue(value=42, unit="mm", quantity="length")
    assert value.si_value == pytest.approx(0.042)
    assert value.si_unit == "m"
    assert value.value == 42


def test_unit_quantity_mismatch_is_visible() -> None:
    with pytest.raises(ValueError, match="not declared quantity"):
        UnitValue(value=2, unit="kg", quantity="length")


def test_affine_temperature_normalization_is_si_and_source_is_retained() -> None:
    value = UnitValue(value=20, unit="°C", quantity="temperature")
    assert value.si_value == pytest.approx(293.15)
    assert value.si_unit == "K"
    assert value.value == 20
    assert value.unit == "°C"


def test_content_hash_uses_canonical_ordering() -> None:
    assert content_hash({"b": 2, "a": [1, 3]}) == content_hash(
        {"a": [1, 3], "b": 2}
    )
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_content_hash_rejects_ambiguous_non_string_mapping_keys() -> None:
    with pytest.raises(TypeError, match="string keys"):
        content_hash({1: "numeric", "1": "text"})


def test_model_set_order_does_not_affect_content_hash() -> None:
    first = AssemblyState(installed_components={"rail", "motor", "cover"})
    second = AssemblyState(installed_components={"cover", "rail", "motor"})
    assert content_hash(first) == content_hash(second)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("duplicate.json", '{"id": "first", "id": "second"}'),
        ("duplicate.yaml", "id: first\nid: second\n"),
    ],
)
def test_record_loading_rejects_duplicate_keys(
    tmp_path: Path,
    name: str,
    text: str,
) -> None:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RecordLoadError, match="duplicate"):
        load_data(path)


def test_yaml_output_does_not_depend_on_shared_object_identity(tmp_path: Path) -> None:
    shared = {"value": 1}
    aliased_path = write_yaml(tmp_path / "aliased.yaml", {"a": shared, "b": shared})
    copied_path = write_yaml(
        tmp_path / "copied.yaml",
        {"a": {"value": 1}, "b": {"value": 1}},
    )
    assert aliased_path.read_bytes() == copied_path.read_bytes()
    assert b"&id" not in aliased_path.read_bytes()


def test_artifact_store_is_content_addressed(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    first = store.put_bytes(b"verified trace\n", media_type="application/json")
    second = store.put_bytes(b"verified trace\n", media_type="application/json")
    assert first == second
    assert Path(first.path).read_bytes() == b"verified trace\n"
    assert store.verify(first)
    assert store.read_bytes(first) == b"verified trace\n"


def test_artifact_store_rejects_precreated_symlink_and_manifest_override(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    data = b"do not redirect\n"
    digest = hashlib.sha256(data).hexdigest()
    target = tmp_path / "artifacts" / "sha256" / digest[:2] / digest
    target.parent.mkdir(parents=True)
    redirected = tmp_path / "redirected"
    target.symlink_to(redirected)
    with pytest.raises(RuntimeError, match="symlink"):
        store.put_bytes(data)
    assert not redirected.exists()
    with pytest.raises(ValueError, match="reserved"):
        store.write_manifest(tmp_path / "manifest.json", [], schema_version="2.0")


def test_audit_log_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("plan", {"candidate": "a"})
    log.append("verify", {"status": "pass"})
    assert log.verify() is True
    text = path.read_text(encoding="utf-8").replace('"status": "pass"', '"status": "fail"')
    path.write_text(text, encoding="utf-8")
    assert log.verify() is False
    with pytest.raises(RuntimeError, match="corrupt"):
        log.append("export", {"status": "pass"})


def test_audit_log_malformed_content_is_a_failed_verification(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    log = AuditLog(path)
    assert log.verify() is False
    with pytest.raises(RuntimeError, match="integrity"):
        log.count()
