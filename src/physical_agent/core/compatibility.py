"""Cheap deterministic provenance and interface verifiers."""

from __future__ import annotations

import math
from typing import Any

from physical_agent.core.models import (
    Component,
    Port,
    ValidationResult,
    ValidationStatus,
)


_COMPLEMENTARY_PORT_TYPES: dict[frozenset[str], str] = {
    frozenset({"electrical.endstop", "electrical.spdt_switch"}): "endstop_switch",
    frozenset(
        {"mechanical.linear_guide_carriage", "mechanical.linear_guide_race"}
    ): "linear_guide",
    frozenset({"mechanical.rotary_shaft", "mechanical.shaft_bore"}): "shaft_bore",
    frozenset(
        {"mechanical.synchronous_belt", "mechanical.synchronous_pulley"}
    ): "synchronous_belt_drive",
    frozenset({"mechanical.t_slot", "mechanical.t_slot_bracket"}): "t_slot_mount",
    frozenset({"tool.hex_key", "tool.hex_socket"}): "hex_drive",
}


def _result(
    *,
    passed: bool,
    code: str,
    message: str,
    subject: str | None = None,
    details: dict[str, Any] | None = None,
    assumptions: list[str] | None = None,
) -> ValidationResult:
    return ValidationResult(
        verifier="core.interface_rules",
        status=ValidationStatus.PASS if passed else ValidationStatus.FAIL,
        code=code,
        message=message,
        subject=subject,
        details=details or {},
        assumptions=assumptions or [],
    )


def validate_component_grounding(component: Component) -> list[ValidationResult]:
    """Validate provenance/model visibility without requiring physical validation."""

    results: list[ValidationResult] = []
    real = component.status == "real_component"
    if real and not component.source_urls:
        results.append(
            _result(
                passed=False,
                code="missing_source_url",
                message="real components require at least one source URL",
                subject=component.id,
            )
        )
    if not component.provenance.record_source or not component.provenance.geometry_source:
        results.append(
            _result(
                passed=False,
                code="missing_provenance",
                message="component record and geometry sources are required",
                subject=component.id,
            )
        )
    missing_models = sorted(key for key, status in component.models.items() if status == "missing")
    if missing_models:
        results.append(
            ValidationResult(
                verifier="core.provenance",
                status=ValidationStatus.WARNING,
                code="model_explicitly_missing",
                message="one or more engineering models are explicitly missing",
                subject=component.id,
                details={"models": missing_models},
            )
        )
    if component.status == "invalid_fixture" and component.expected_validation is None:
        results.append(
            _result(
                passed=False,
                code="invalid_fixture_without_expectation",
                message="invalid fixtures must declare the expected validation failure",
                subject=component.id,
            )
        )
    if not any(result.status == ValidationStatus.FAIL for result in results):
        results.insert(
            0,
            _result(
                passed=True,
                code="component_grounded",
                message="component schema and provenance are present",
                subject=component.id,
                details={
                    "status": component.status,
                    "physical_validation": component.provenance.physical_validation,
                    "cad_file": component.geometry.cad_file,
                },
            ),
        )
    return results


def find_port(component: Component, port_id: str) -> Port:
    try:
        return next(item for item in component.interfaces if item.id == port_id)
    except StopIteration as exc:
        raise KeyError(f"component {component.id!r} has no port {port_id!r}") from exc


def _parameter_pairs(first: dict[str, Any], second: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    pairs: list[tuple[str, Any, Any]] = []
    for key in sorted(first.keys() & second.keys()):
        pairs.append((key, first[key], second[key]))
    return pairs


def _fit_mismatches(
    first: Port,
    second: Port,
    relationship: str,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Check directional male/female fits with explicit minimum clearance."""

    result: dict[str, dict[str, Any]] = {}
    consumed: set[str] = set()
    fits = (("pilot_diameter_m", "center_bore_diameter_m", 0.0005),)
    for male_key, female_key, clearance in fits:
        male_raw: Any | None = None
        female_raw: Any | None = None
        if male_key in first.parameters and female_key in second.parameters:
            male_raw = first.parameters[male_key]
            female_raw = second.parameters[female_key]
        elif male_key in second.parameters and female_key in first.parameters:
            male_raw = second.parameters[male_key]
            female_raw = first.parameters[female_key]
        if male_raw is not None and female_raw is not None:
            consumed.update({male_key, female_key})
            valid = (
                isinstance(male_raw, (int, float))
                and not isinstance(male_raw, bool)
                and math.isfinite(float(male_raw))
                and isinstance(female_raw, (int, float))
                and not isinstance(female_raw, bool)
                and math.isfinite(float(female_raw))
            )
            if not valid:
                result[female_key] = {
                    "female_value": female_raw,
                    "male_value": male_raw,
                    "reason": "fit_dimensions_must_be_finite_numbers",
                }
            elif float(female_raw) < float(male_raw) + clearance:
                result[female_key] = {
                    "male_diameter_m": float(male_raw),
                    "female_diameter_m": float(female_raw),
                    "required_minimum_clearance_m": clearance,
                }

    if relationship == "shaft_bore":
        shaft = first if first.type == "mechanical.rotary_shaft" else second
        bore = first if first.type == "mechanical.shaft_bore" else second
        shaft_key = "shaft_diameter_m" if "shaft_diameter_m" in shaft.parameters else "diameter_m"
        bore_key = "bore_diameter_m" if "bore_diameter_m" in bore.parameters else "diameter_m"
        if shaft_key in shaft.parameters and bore_key in bore.parameters:
            male_raw = shaft.parameters[shaft_key]
            female_raw = bore.parameters[bore_key]
            clearance_raw = bore.parameters.get(
                "minimum_clearance_m",
                0.0001 if bore_key == "bore_diameter_m" else 0.0,
            )
            consumed.update({shaft_key, bore_key, "minimum_clearance_m"})
            numeric_values = (male_raw, female_raw, clearance_raw)
            valid = all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in numeric_values
            ) and float(clearance_raw) >= 0
            if not valid:
                result["shaft_bore_diameter_m"] = {
                    "bore_value": female_raw,
                    "minimum_clearance_value": clearance_raw,
                    "reason": "fit_dimensions_must_be_finite_non_negative_numbers",
                    "shaft_value": male_raw,
                }
            elif float(female_raw) < float(male_raw) + float(clearance_raw):
                result["shaft_bore_diameter_m"] = {
                    "male_diameter_m": float(male_raw),
                    "female_diameter_m": float(female_raw),
                    "required_minimum_clearance_m": float(clearance_raw),
                }
    return result, consumed


def check_interface_compatibility(
    first: Port,
    second: Port,
    *,
    relative_tolerance: float = 0.02,
    absolute_tolerance: float = 1e-6,
) -> ValidationResult:
    """Compare two typed ports and return exact machine-readable mismatches."""

    subject = f"{first.id}<->{second.id}"
    if not math.isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError("relative_tolerance must be finite and non-negative")
    if not math.isfinite(absolute_tolerance) or absolute_tolerance < 0:
        raise ValueError("absolute_tolerance must be finite and non-negative")

    relationship = "same_type"
    if first.type != second.type:
        relationship = _COMPLEMENTARY_PORT_TYPES.get(
            frozenset({first.type, second.type}),
            "",
        )
    if not relationship:
        return _result(
            passed=False,
            code="incompatible_port_type",
            message=f"port types differ: {first.type!r} vs {second.type!r}",
            subject=subject,
            details={"first_type": first.type, "second_type": second.type},
        )

    mismatches, consumed_keys = _fit_mismatches(first, second, relationship)
    exact_keys = {"standard", "thread", "profile", "series", "phase_count", "protocol"}
    for key, left, right in _parameter_pairs(first.parameters, second.parameters):
        if key in consumed_keys:
            continue
        if key in exact_keys or isinstance(left, (str, bool)) or isinstance(right, (str, bool)):
            compatible = left == right
        elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
            left_number = float(left)
            right_number = float(right)
            compatible = (
                math.isfinite(left_number)
                and math.isfinite(right_number)
                and math.isclose(
                    left_number,
                    right_number,
                    rel_tol=relative_tolerance,
                    abs_tol=absolute_tolerance,
                )
            )
        else:
            compatible = left == right
        if not compatible:
            mismatches[key] = {"first": left, "second": right}

    if mismatches:
        if set(mismatches) <= {"center_bore_diameter_m", "shaft_bore_diameter_m"}:
            code = "insufficient_shaft_clearance"
        elif first.type == second.type == "mechanical.bolt_pattern":
            code = "incompatible_bolt_pattern"
        else:
            code = "incompatible_interface_parameters"
        return _result(
            passed=False,
            code=code,
            message="interface parameters are incompatible",
            subject=subject,
            details={
                "first_type": first.type,
                "mismatches": mismatches,
                "relationship": relationship,
                "second_type": second.type,
            },
        )
    return _result(
        passed=True,
        code="interfaces_compatible",
        message="interface types and shared parameters are compatible",
        subject=subject,
        details={
            "compared_parameters": sorted(
                (first.parameters.keys() & second.parameters.keys()) | consumed_keys
            ),
            "first_type": first.type,
            "relationship": relationship,
            "second_type": second.type,
        },
    )
