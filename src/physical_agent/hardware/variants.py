"""Parametric sweeps: find the range of a design that still passes.

A parametric design is only useful if you know where it stops working. A sweep
rebuilds the assembly at each value of one parameter, runs every design rule,
and reports the feasible band — so "how wide can this desk get before it sags
past L/360" has an answer rather than an opinion.

Sweeps are deterministic: the same parameters give the same verdicts, which
makes a feasible range something you can regression-test.
"""

from __future__ import annotations

from ..harness_gate import gated

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .analysis import analyse
from .assembly import Assembly
from .sequence import plan_build


class VariantResult(BaseModel):
    """One point in a sweep."""

    model_config = ConfigDict(extra="forbid")

    value: float
    passed: bool
    failures: list[str] = Field(default_factory=list)
    mass_kg: float
    stability_margin_m: float
    worst_deflection_m: float
    worst_buckling_utilization: float = 0.0
    interference_failures: int
    blocked_fasteners: int


class SweepReport(BaseModel):
    """A parameter sweep with its feasible range."""

    model_config = ConfigDict(extra="forbid")

    design: str
    parameter: str
    unit: str = "m"
    results: list[VariantResult] = Field(default_factory=list)

    @property
    def passing(self) -> list[VariantResult]:
        return [item for item in self.results if item.passed]

    @property
    def feasible_range(self) -> tuple[float, float] | None:
        values = [item.value for item in self.passing]
        return (min(values), max(values)) if values else None

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        band = self.feasible_range
        payload["feasible_range"] = list(band) if band else None
        payload["passing_count"] = len(self.passing)
        payload["evaluated_count"] = len(self.results)
        return payload

    def to_markdown(self) -> str:
        band = self.feasible_range
        lines = [
            f"# {self.design} — {self.parameter} sweep",
            "",
            (
                f"Feasible from {band[0]:.3f} to {band[1]:.3f} {self.unit} "
                f"({len(self.passing)} of {len(self.results)} evaluated)."
                if band
                else "No evaluated value passes every design rule."
            ),
            "",
            f"| {self.parameter} ({self.unit}) | Verdict | Mass (kg) | "
            "Stability (mm) | Deflection (mm) | Failures |",
            "| ---: | --- | ---: | ---: | ---: | --- |",
        ]
        for item in self.results:
            lines.append(
                f"| {item.value:.3f} | {'PASS' if item.passed else 'FAIL'} | "
                f"{item.mass_kg:.2f} | {item.stability_margin_m * 1000:.0f} | "
                f"{item.worst_deflection_m * 1000:.2f} | "
                f"{', '.join(item.failures) or '-'} |"
            )
        return "\n".join(lines)


@gated("physical_agent.hardware.variants.evaluate")
def evaluate(
    assembly: Assembly, *, applied_load_kg: float = 30.0
) -> tuple[bool, list[str], dict[str, Any]]:
    """Run every rule against one assembly and name what failed."""

    report = analyse(assembly, applied_load_kg=applied_load_kg)
    plan = plan_build(assembly)
    failures: list[str] = []
    if not report["interference"]["passed"]:
        failures.append("interference")
    if not report["stability"]["passed"]:
        failures.append("stability")
    if not report["deflection"]["passed"]:
        failures.append("deflection")
    if not report["buckling"]["passed"]:
        failures.append("buckling")
    if not plan.passed:
        failures.append("fastener_access")
    return (not failures), failures, {"analysis": report, "plan": plan}


@gated("variants.sweep")
def sweep(
    builder: Callable[..., Assembly],
    parameter: str,
    values: Sequence[float],
    *,
    design: str | None = None,
    unit: str = "m",
    applied_load_kg: float = 30.0,
    **fixed: Any,
) -> SweepReport:
    """Rebuild a design across ``values`` of one parameter and check each."""

    if not values:
        raise ValueError("a sweep needs at least one value")

    results: list[VariantResult] = []
    for value in values:
        assembly = builder(**{parameter: value, **fixed})
        passed, failures, detail = evaluate(
            assembly, applied_load_kg=applied_load_kg
        )
        report = detail["analysis"]
        deflections = [
            item["deflection_m"] for item in report["deflection"]["findings"]
        ]
        utilizations = [
            item["utilization"] for item in report["buckling"]["findings"]
        ]
        results.append(
            VariantResult(
                value=float(value),
                passed=passed,
                failures=failures,
                mass_kg=report["stability"]["mass_kg"],
                stability_margin_m=report["stability"]["margin_m"],
                worst_deflection_m=max(deflections, default=0.0),
                worst_buckling_utilization=max(utilizations, default=0.0),
                interference_failures=len(
                    [
                        item
                        for item in report["interference"]["findings"]
                        if not item["passed"]
                    ]
                ),
                blocked_fasteners=len(detail["plan"].blocked),
            )
        )

    return SweepReport(
        design=design or getattr(builder, "__name__", "design"),
        parameter=parameter,
        unit=unit,
        results=results,
    )


__all__ = ["SweepReport", "VariantResult", "evaluate", "sweep"]
