"""Run Franklin's gates on geometry Franklin did not create.

The idea this exists to test: *generation is commoditising, verification is not.*
Anyone can produce a STEP file — text-to-cad, Fusion, Onshape, Zoo, a human.
Nobody tells you whether the thing in it will actually work. Franklin's checks
do not care who made the geometry, so they should not require that Franklin did.

The honest part, which is most of the value
-------------------------------------------
A STEP file contains shape. It does not contain intent. You cannot know from
geometry whether a conductor carries 40 A, whether a part is load-bearing,
whether anything was ever meant to move, or where a component is bought. So a
review of foreign geometry can answer some gates and must refuse the rest.

Three buckets, and the third is the one that matters:

* **answered** — decided from the geometry, honestly
* **needs intent** — cannot be decided without declarations the file does not
  carry, and the reviewer says exactly which
* **vacuous** — would have "passed" with nothing to check

That last bucket is why this is not a green-tick generator. A drone imported as
bare geometry will show `power_closed` with no rails and `packaging_closed` with
no joints, and reporting those as passes is how a machine gets approved for
having no wiring. Franklin now treats vacuity as unproven, and so does this.
"""

from __future__ import annotations

from ..harness_gate import gated

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Gates that a shape alone can legitimately speak to.
GEOMETRIC_GATES = frozenset({
    "kit_complete", "exports_present", "process_complete", "dfm_closed",
})

#: Gates that need declared intent no geometry file carries, and what is missing.
NEEDS_INTENT: dict[str, str] = {
    "interfaces_closed": "electrical roles and mates — a STEP has faces, not nets",
    "harness_closed": "connectors, pin maps and branch currents",
    "power_closed": "rails, sources and per-load current draw",
    "packaging_closed": "which joints are meant to move, and their drive stacks",
    "structural_closed": "which parts are load-bearing, and under what load",
    "supply_closed": "what each part is, and where it is bought",
    "traveler_closed": "assembly order and bring-up tests",
    "evidence_status": "continuous torque ratings for anything driven",
}


@dataclass
class ForeignReview:
    """What could be judged about geometry from outside, and what could not."""

    source: str = ""
    parts: int = 0
    triangles: int = 0
    bounds_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass_kg: float = 0.0
    answered: list[dict[str, Any]] = field(default_factory=list)
    needs_intent: list[dict[str, Any]] = field(default_factory=list)
    vacuous: list[str] = field(default_factory=list)
    machine_fit: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    reviewed_at: float = field(default_factory=time.time)

    @property
    def verdict(self) -> str:
        failed = [g for g in self.answered if not g["passed"]]
        if failed:
            return (f"{len(failed)} of {len(self.answered)} checkable gate(s) "
                    f"FAIL; {len(self.needs_intent)} cannot be judged from "
                    f"geometry alone")
        return (f"all {len(self.answered)} checkable gate(s) pass; "
                f"{len(self.needs_intent)} cannot be judged from geometry alone"
                + (f"; {len(self.vacuous)} would have passed with nothing to "
                   f"check and are not counted" if self.vacuous else ""))

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": "franklin.foreign_review.v1", "source": self.source,
            "parts": self.parts, "triangles": self.triangles,
            "bounds_mm": list(self.bounds_mm), "mass_kg": round(self.mass_kg, 4),
            "answered": self.answered, "needs_intent": self.needs_intent,
            "vacuous": self.vacuous, "machine_fit": self.machine_fit,
            "errors": self.errors, "verdict": self.verdict,
            "scope": ("geometry-only review. Gates listed under needs_intent "
                      "were NOT evaluated and their absence is not a pass."),
        }

    def render(self) -> str:
        lines = [f"foreign geometry review: {Path(self.source).name}",
                 f"  {self.parts} part(s), {self.triangles:,} triangles, "
                 f"{self.bounds_mm[0]:.0f} x {self.bounds_mm[1]:.0f} x "
                 f"{self.bounds_mm[2]:.0f} mm, {self.mass_kg:.3f} kg est."]
        if self.machine_fit:
            for machine, fits in self.machine_fit.items():
                lines.append(f"  {'fits' if fits['fits'] else 'TOO BIG for'} "
                             f"{machine}{'' if fits['fits'] else ': ' + fits['over']}")
        lines.append("  gates answerable from geometry:")
        for gate in self.answered:
            lines.append(f"    [{'PASS' if gate['passed'] else 'FAIL'}] "
                         f"{gate['id']:<20} {str(gate['detail'])[:64]}")
        if self.vacuous:
            lines.append(f"  passed with nothing to check (NOT evidence): "
                         f"{', '.join(self.vacuous)}")
        lines.append("  cannot be judged from geometry — declare these to check them:")
        for item in self.needs_intent:
            lines.append(f"    {item['id']:<20} needs {item['needs']}")
        return "\n".join(lines)


@gated("physical_agent.hardware.foreign_review.review_geometry")
def review_geometry(paths: list[str] | str, *, workspace: str | None = None,
                    machines: tuple[str, ...] = ("bambu_x1c", "prusa_mk4"),
                    ) -> ForeignReview:
    """Import geometry from anywhere and report what Franklin can decide about it.

    Accepts STEP or STL. Builds a throwaway session, imports each file as a
    part, runs the gates, and sorts the results into what the geometry actually
    supports versus what would need intent the file cannot carry.
    """

    import tempfile

    from .design_session import DesignSessionRegistry
    from .gcode import MACHINES

    files = [paths] if isinstance(paths, str) else list(paths)
    review = ForeignReview(source=", ".join(files))
    root = Path(workspace or tempfile.mkdtemp())
    session = DesignSessionRegistry(root).create(document_id="foreign_review")

    for file in files:
        try:
            session.import_geometry(str(file))
        except Exception as exc:                              # noqa: BLE001
            review.errors.append(f"{Path(file).name}: {type(exc).__name__}: {exc}"[:160])

    assembly = session.assembly
    review.parts = len(assembly.instances)
    if not review.parts:
        review.errors.append("nothing imported; no geometry to review")
        return review

    try:
        mesh = assembly.collision_mesh()
        review.triangles = len(mesh.triangles)
        low, high = mesh.bounds()
        review.bounds_mm = tuple(float(high[i] - low[i]) * 1000 for i in range(3))
        review.mass_kg = sum(i.part.estimated_mass_kg() or 0.0
                             for i in assembly.instances)
        size_m = tuple(v / 1000.0 for v in review.bounds_mm)
        for name in machines:
            machine = MACHINES.get(name)
            if machine is None:
                continue
            fits, over = machine.fits(size_m)
            review.machine_fit[machine.name] = {"fits": fits, "over": over}
    except Exception as exc:                                  # noqa: BLE001
        review.errors.append(f"geometry: {type(exc).__name__}: {exc}"[:160])

    try:
        report = session.check_fabrication_readiness()
    except Exception as exc:                                  # noqa: BLE001
        review.errors.append(f"gates: {type(exc).__name__}: {exc}"[:160])
        return review

    vacuous = set(str(v) for v in (report.get("vacuous_gates") or []))
    for gate in (report.get("gates") or []):
        gate_id = str(gate.get("id"))
        row = {"id": gate_id, "passed": bool(gate.get("passed")),
               "detail": str(gate.get("detail"))[:140],
               "causes": [str(c) for c in (gate.get("causes") or [])[:4]]}
        if gate_id in vacuous:
            review.vacuous.append(gate_id)
        elif gate_id in GEOMETRIC_GATES:
            review.answered.append(row)
        elif gate_id in NEEDS_INTENT:
            review.needs_intent.append({"id": gate_id, "needs": NEEDS_INTENT[gate_id],
                                        "reported": row["detail"]})
        else:
            review.answered.append(row)
    return review


__all__ = ["GEOMETRIC_GATES", "NEEDS_INTENT", "ForeignReview", "review_geometry"]
