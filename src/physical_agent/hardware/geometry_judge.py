"""Spatial geometry judge: mate-graph connectedness is not the picture.

A connected mate graph can still be a parts pile in the viewport — drive
stacks standing links off along the joint axis, N joint modules dropped at
the origin, sensors stacked at a point. This judge measures world-space
AABBs after ``solve`` and returns typed residuals.

Fidelity: box-to-box clearance is a **lower bound** on true surface
clearance (see :mod:`physical_agent.hardware.spatial`). Overlapping boxes
mean *may touch*; separated boxes mean the bodies are at least that far
apart. ``physical_validation`` stays false.

Not a certified GD&T check. Not a substitute for ``check_interference``.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .spatial import box_clearance

ConstraintStatus = Literal["VALID", "INVALID", "UNKNOWN", "PARTIALLY_VALID"]

#: Consecutive *structural* tree-mated bodies whose AABBs are farther than
#: this (metres) look like an empty stand-off. Interposed ``_drive_`` stack
#: instances are skipped: those solids occupy the joint on purpose. Intentional
#: spacers longer than this on a non-drive mate will trip the same rule.
MATE_GAP_LIMIT_M = 0.050

#: Centres closer than this (metres) count as stacked on the same point.
PILE_RADIUS_M = 0.040

#: Three or more world-posed wearable bodies is the "N joint modules at
#: world poses" failure. Two far-apart world anchors (airframe + payload
#: envelope) are allowed; two stacked at the origin are not.
MULTI_ROOT_LIMIT = 3

_SKIP_GEOMETRY_STATUS = frozenset(
    {
        "missing",
        "envelope_from_assumed_density",
        "layout_reference",
        "allowance",
    }
)


class GeometryFinding(BaseModel):
    """One measured spatial defect or a passing check."""

    model_config = ConfigDict(extra="forbid")

    code: str
    status: ConstraintStatus
    detail: str
    measured: dict[str, Any] = Field(default_factory=dict)
    required: dict[str, Any] = Field(default_factory=dict)
    residual: dict[str, Any] = Field(default_factory=dict)
    instances: list[str] = Field(default_factory=list)
    fidelity: str = "bounding_box_lower_bound"


class GeometryJudgement(BaseModel):
    """Assembly-level spatial verdict. Mate-graph pass is not success."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.geometry_judge.v1"
    ok: bool
    status: ConstraintStatus
    findings: list[GeometryFinding] = Field(default_factory=list)
    wearable_ids: list[str] = Field(default_factory=list)
    floating_roots: list[str] = Field(default_factory=list)
    tree_mate_count: int = 0
    fidelity: str = "bounding_box_lower_bound"
    physical_validation: bool = False
    note: str = (
        "AABB lower-bound gaps after solve. A connected mate graph is not "
        "geometric correctness. Not physical_validation."
    )

    def fault_text(self) -> str:
        """One-line residual for an LLM revise nudge."""

        bad = [item for item in self.findings if item.status == "INVALID"]
        if not bad:
            return "geometry_judge: layout invalid"
        item = bad[0]
        measured = item.measured.get("gap_m")
        required = item.required.get("max_gap_m")
        residual = item.residual.get("gap_m")
        numbers = ""
        if measured is not None and required is not None:
            numbers = (
                f" measured={measured} m required≤{required} m"
                + (f" residual={residual} m" if residual is not None else "")
            )
        elif item.measured:
            numbers = " " + ", ".join(
                f"{key}={value}" for key, value in item.measured.items()
            )
        who = ", ".join(item.instances[:6])
        where = f" ({who})" if who else ""
        return f"geometry_judge/{item.code}{where}:{numbers}. {item.detail}"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _is_wearable(instance: Any) -> bool:
    part = instance.part
    if getattr(part, "category", "") == "environment":
        return False
    status = str((part.parameters or {}).get("geometry_status") or "")
    if status in _SKIP_GEOMETRY_STATUS:
        return False
    if not getattr(part, "solids", None) and getattr(part, "display_mesh", None) is None:
        return False
    return True


def _is_drive(instance_id: str) -> bool:
    """Interposed drive-stack instances. They occupy joint space on purpose."""

    return "_drive_" in str(instance_id)


def _centre(
    low: tuple[float, float, float], high: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        (low[0] + high[0]) / 2.0,
        (low[1] + high[1]) / 2.0,
        (low[2] + high[2]) / 2.0,
    )


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return (
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    ) ** 0.5


def _boxes(
    assembly: Any,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    placements = assembly.solve()
    boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    for instance in assembly.instances:
        if not _is_wearable(instance):
            continue
        mesh = instance.part.collision_mesh().transformed(
            placements[instance.instance_id]
        )
        if not mesh.vertices:
            continue
        boxes[instance.instance_id] = mesh.bounds()
    return boxes


def _floating_roots(assembly: Any, wearable_ids: set[str]) -> list[str]:
    children = {
        mate.child
        for mate in assembly.tree_mates()
        if mate.child in wearable_ids
    }
    return [
        item.instance_id
        for item in assembly.instances
        if item.instance_id in wearable_ids and item.instance_id not in children
    ]


def _pile_cluster(
    ids: list[str],
    boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> list[str]:
    centres = {iid: _centre(*boxes[iid]) for iid in ids if iid in boxes}
    names = list(centres)
    best: list[str] = []
    for iid in names:
        cluster = [
            other
            for other in names
            if _distance(centres[iid], centres[other]) <= PILE_RADIUS_M
        ]
        if len(cluster) > len(best):
            best = cluster
    return best


@gated("physical_agent.hardware.geometry_judge.judge_assembly_geometry")
def judge_assembly_geometry(assembly: Any) -> GeometryJudgement:
    """Measure whether the solved assembly occupies space like one machine."""

    if assembly is None or not getattr(assembly, "instances", None):
        return GeometryJudgement(
            ok=True,
            status="VALID",
            note="Empty assembly; nothing to judge. physical_validation false.",
        )

    boxes = _boxes(assembly)
    wearable_ids = list(boxes)
    wearable_set = set(wearable_ids)
    floating = _floating_roots(assembly, wearable_set)
    tree_mates = [
        mate
        for mate in assembly.tree_mates()
        if mate.parent in wearable_set
        and mate.child in wearable_set
        and not _is_drive(mate.parent)
        and not _is_drive(mate.child)
    ]
    findings: list[GeometryFinding] = []

    pile = _pile_cluster(floating, boxes)
    if len(pile) >= 2:
        findings.append(
            GeometryFinding(
                code="parts_pile",
                status="INVALID",
                detail=(
                    f"{len(pile)} world-posed bodies have AABB centres "
                    f"within {PILE_RADIUS_M} m — a parts pile, not a "
                    "machine. Mate them into one chain from a single root."
                ),
                measured={
                    "cluster_size": len(pile),
                    "pile_radius_m": PILE_RADIUS_M,
                    "floating_roots": len(floating),
                },
                required={
                    "max_stacked_world_roots": 1,
                    "max_centre_gap_m": PILE_RADIUS_M,
                },
                residual={"extra_stacked": max(0, len(pile) - 1)},
                instances=list(pile),
            )
        )

    if len(floating) >= MULTI_ROOT_LIMIT:
        findings.append(
            GeometryFinding(
                code="multiple_world_roots",
                status="INVALID",
                detail=(
                    f"{len(floating)} wearable bodies are world-posed rather "
                    "than tree-mated. An N-DoF machine is one root plus mates, "
                    "not N copies dropped at world poses."
                ),
                measured={"floating_roots": len(floating), "ids": list(floating)},
                required={"max_floating_roots": MULTI_ROOT_LIMIT - 1},
                residual={"extra_roots": len(floating) - (MULTI_ROOT_LIMIT - 1)},
                instances=list(floating),
            )
        )

    for mate in tree_mates:
        parent_box = boxes.get(mate.parent)
        child_box = boxes.get(mate.child)
        if parent_box is None or child_box is None:
            continue
        clearance = box_clearance(parent_box, child_box)
        gap = float(clearance["gap_m"])
        separated = bool(clearance["separated"])
        if separated and gap > MATE_GAP_LIMIT_M:
            findings.append(
                GeometryFinding(
                    code="mated_bodies_separated",
                    status="INVALID",
                    detail=(
                        f"{mate.child} is tree-mated to {mate.parent} but their "
                        f"AABBs are {gap} m apart (axis {clearance['axis']}). "
                        "A mate graph can pass while the viewport shows a gap."
                    ),
                    measured={
                        "gap_m": gap,
                        "axis": clearance["axis"],
                        "per_axis_gap_m": clearance["per_axis_gap_m"],
                        "parent_port": mate.parent_port,
                        "child_port": mate.child_port,
                    },
                    required={"max_gap_m": MATE_GAP_LIMIT_M},
                    residual={"gap_m": round(gap - MATE_GAP_LIMIT_M, 6)},
                    instances=[mate.parent, mate.child],
                )
            )

    invalid = [item for item in findings if item.status == "INVALID"]
    if invalid:
        status: ConstraintStatus = "INVALID"
        ok = False
    elif not wearable_ids:
        status = "UNKNOWN"
        ok = True
        findings.append(
            GeometryFinding(
                code="no_wearable_geometry",
                status="UNKNOWN",
                detail=(
                    "No wearable solids to judge (environment / missing "
                    "geometry skipped)."
                ),
            )
        )
    else:
        status = "VALID"
        ok = True
        findings.append(
            GeometryFinding(
                code="spatial_layout",
                status="VALID",
                detail=(
                    f"{len(wearable_ids)} wearable bodies, "
                    f"{len(floating)} world root(s), "
                    f"{len(tree_mates)} tree mates within {MATE_GAP_LIMIT_M} m."
                ),
                measured={
                    "wearable": len(wearable_ids),
                    "floating_roots": len(floating),
                    "tree_mates": len(tree_mates),
                },
                required={"max_gap_m": MATE_GAP_LIMIT_M},
                residual={"gap_m": 0.0},
                instances=list(floating[:8]),
            )
        )

    return GeometryJudgement(
        ok=ok,
        status=status,
        findings=findings,
        wearable_ids=wearable_ids,
        floating_roots=floating,
        tree_mate_count=len(tree_mates),
        physical_validation=False,
    )


def looks_like_geometry_fault(error: str) -> bool:
    lower = str(error or "").lower()
    return "geometry_judge" in lower or any(
        code in lower
        for code in ("parts_pile", "multiple_world_roots", "mated_bodies_separated")
    )
