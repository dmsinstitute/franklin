"""Stress-driven material removal for printed / chunky solids.

Workflow: voxel FEA → mark unloaded voxels → propose constructive cut boxes →
optionally apply and re-solve. Results stay ``fidelity=estimated`` and never
set ``physical_validation``. Stair-stepped voxel stress is a mesh artefact near
boundaries; design decisions should prefer the 95th percentile, not the peak.

This is not SIMP topology optimisation with density fields and manufacturing
filters. It is an honest first cut: remove material the linear-elastic voxel
solve reports as lightly loaded, protect fixed/load keep-outs, and write back
as ``Solid(operation="cut")`` so mass properties and later FEA see the voids.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

import numpy as np

from .assembly import Assembly
from .fea_solid import Region, SolidLoad, solve_part, solve_solid
from .solids import Solid, Transform


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


def _region_list(
    items: list[Region] | list[dict[str, Any]] | None,
) -> list[Region]:
    return [
        item if isinstance(item, Region) else Region.model_validate(item)
        for item in (items or [])
    ]


def _voxel_centre(
    origin_m: list[float], voxel_m: float, ijk: tuple[int, int, int]
) -> np.ndarray:
    return np.asarray(origin_m, dtype=float) + (
        np.asarray(ijk, dtype=float) + 0.5
    ) * float(voxel_m)


def _protect_mask(
    filled_ijk: np.ndarray,
    origin_m: list[float],
    voxel_m: float,
    fixed: list[Region],
    named_regions: dict[str, Region],
    loads: list[SolidLoad],
    keepout_voxels: int,
) -> np.ndarray:
    """True where material must stay (supports, load patches, keep-out halo)."""

    protect = np.zeros(len(filled_ijk), dtype=bool)
    centres = np.stack(
        [
            _voxel_centre(origin_m, voxel_m, (int(i), int(j), int(k)))
            for i, j, k in filled_ijk
        ]
    )
    for region in fixed:
        protect |= region.contains(centres)
    for load in loads:
        region = named_regions.get(load.region)
        if region is not None:
            protect |= region.contains(centres)

    if keepout_voxels <= 0:
        return protect

    # Expand protected set by Chebyshev distance in voxel index space.
    index_of = {
        (int(i), int(j), int(k)): n for n, (i, j, k) in enumerate(filled_ijk)
    }
    seed = {tuple(map(int, filled_ijk[n])) for n in np.flatnonzero(protect)}
    grown = set(seed)
    frontier = set(seed)
    for _ in range(keepout_voxels):
        nxt: set[tuple[int, int, int]] = set()
        for i, j, k in frontier:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        key = (i + di, j + dj, k + dk)
                        if key in index_of and key not in grown:
                            nxt.add(key)
        grown |= nxt
        frontier = nxt
        if not frontier:
            break
    for key in grown:
        protect[index_of[key]] = True
    return protect


def _grow_maximal_box(
    seed: tuple[int, int, int],
    remaining: set[tuple[int, int, int]],
) -> tuple[int, int, int, int, int, int]:
    """Grow an axis-aligned box of only-remaining voxels around ``seed``."""

    i0 = i1 = seed[0]
    j0 = j1 = seed[1]
    k0 = k1 = seed[2]

    def filled(i_lo: int, i_hi: int, j_lo: int, j_hi: int, k_lo: int, k_hi: int) -> bool:
        return all(
            (i, j, k) in remaining
            for i in range(i_lo, i_hi + 1)
            for j in range(j_lo, j_hi + 1)
            for k in range(k_lo, k_hi + 1)
        )

    while filled(i0 - 1, i0 - 1, j0, j1, k0, k1):
        i0 -= 1
    while filled(i1 + 1, i1 + 1, j0, j1, k0, k1):
        i1 += 1
    while filled(i0, i1, j0 - 1, j0 - 1, k0, k1):
        j0 -= 1
    while filled(i0, i1, j1 + 1, j1 + 1, k0, k1):
        j1 += 1
    while filled(i0, i1, j0, j1, k0 - 1, k0 - 1):
        k0 -= 1
    while filled(i0, i1, j0, j1, k1 + 1, k1 + 1):
        k1 += 1
    return i0, i1, j0, j1, k0, k1


def _box_to_cut(
    bounds: tuple[int, int, int, int, int, int],
    *,
    origin_m: list[float],
    voxel_m: float,
    material: str,
) -> Solid:
    i0, i1, j0, j1, k0, k1 = bounds
    size = (
        (i1 - i0 + 1) * voxel_m,
        (j1 - j0 + 1) * voxel_m,
        (k1 - k0 + 1) * voxel_m,
    )
    centre = _voxel_centre(origin_m, voxel_m, (i0, j0, k0)) + 0.5 * (
        np.asarray((i1 - i0, j1 - j0, k1 - k0), dtype=float) * voxel_m
    )
    return Solid(
        shape="box",
        size_m=(float(size[0]), float(size[1]), float(size[2])),
        transform=Transform(
            position_m=(float(centre[0]), float(centre[1]), float(centre[2]))
        ),
        material=material,
        operation="cut",
        color_hex="#3A3A3A",
    )


def _cuts_from_removable(
    removable_ijk: list[tuple[int, int, int]],
    *,
    origin_m: list[float],
    voxel_m: float,
    material: str,
    max_cuts: int,
    min_removable_voxels: int,
) -> tuple[list[Solid], list[dict[str, Any]]]:
    """Pack removable voxels into solid AABB cuts via greedy maximal boxes."""

    remaining = set(removable_ijk)
    cuts: list[Solid] = []
    records: list[dict[str, Any]] = []
    while remaining and len(cuts) < max_cuts:
        # Prefer larger connected leftovers by starting from an arbitrary voxel
        # then growing; volume is recorded after growth.
        seed = next(iter(remaining))
        bounds = _grow_maximal_box(seed, remaining)
        i0, i1, j0, j1, k0, k1 = bounds
        voxels = [
            (i, j, k)
            for i in range(i0, i1 + 1)
            for j in range(j0, j1 + 1)
            for k in range(k0, k1 + 1)
        ]
        for item in voxels:
            remaining.discard(item)
        if len(voxels) < min_removable_voxels:
            continue
        cut = _box_to_cut(
            bounds, origin_m=origin_m, voxel_m=voxel_m, material=material
        )
        cuts.append(cut)
        records.append(
            {
                "kind": "maximal_aabb",
                "voxel_count": len(voxels),
                "ijk_min": [i0, j0, k0],
                "ijk_max": [i1, j1, k1],
                "size_m": list(cut.size_m or ()),
                "position_m": list(cut.transform.position_m),
            }
        )
    return cuts, records


@gated("topology_thin.propose_stress_thinning")
def propose_stress_thinning(
    solids: list[Any],
    material: str,
    *,
    voxel_m: float,
    fixed: list[Region] | list[dict[str, Any]],
    loads: list[SolidLoad] | list[dict[str, Any]],
    regions: list[Region] | list[dict[str, Any]] | None = None,
    safety_factor: float = 1.5,
    relative_threshold: float = 0.15,
    keepout_voxels: int = 1,
    max_cuts: int = 64,
    min_removable_voxels: int = 1,
) -> dict[str, Any]:
    """Propose constructive cuts that remove lightly loaded voxels.

    ``relative_threshold`` is applied to the field's p95 von Mises (not the
    peak corner artefact). Voxels below that stress and outside fixed/load
    keep-outs are candidates for removal.
    """

    if not (0.0 < relative_threshold < 1.0):
        raise ValueError("relative_threshold must be in (0, 1)")
    if keepout_voxels < 0:
        raise ValueError("keepout_voxels must be non-negative")

    fixed_regions = _region_list(fixed)
    named = {item.id: item for item in _region_list(regions) + fixed_regions}
    load_items = [
        item if isinstance(item, SolidLoad) else SolidLoad.model_validate(item)
        for item in loads
    ]

    before = solve_solid(
        solids,
        material,
        voxel_m=voxel_m,
        fixed=fixed_regions,
        loads=load_items,
        regions=list(named.values()),
        safety_factor=safety_factor,
        return_field=True,
    )
    field = before.get("field")
    if not field:
        raise RuntimeError("FEA field was not returned; cannot thin")

    filled_ijk = np.asarray(field["filled_ijk"], dtype=int)
    stresses = np.asarray(field["voxel_von_mises_pa"], dtype=float)
    p95 = float(before["p95_von_mises_pa"])
    threshold_pa = relative_threshold * p95 if p95 > 0 else 0.0

    protect = _protect_mask(
        filled_ijk,
        field["origin_m"],
        field["voxel_m"],
        fixed_regions,
        named,
        load_items,
        keepout_voxels,
    )
    removable = (stresses < threshold_pa) & (~protect) & (stresses >= 0.0)
    removable_ijk = [
        (int(i), int(j), int(k))
        for keep, (i, j, k) in zip(removable, filled_ijk, strict=True)
        if keep
    ]

    cuts, cut_records = _cuts_from_removable(
        removable_ijk,
        origin_m=field["origin_m"],
        voxel_m=float(field["voxel_m"]),
        material=material,
        max_cuts=max_cuts,
        min_removable_voxels=min_removable_voxels,
    )

    removed_volume_m3 = len(removable_ijk) * float(field["voxel_m"]) ** 3
    payload = {
        "schema": "franklin.topology.stress_thin.v1",
        "ok": True,
        "material": material,
        "relative_threshold": relative_threshold,
        "threshold_pa": threshold_pa,
        "p95_von_mises_pa": p95,
        "max_von_mises_pa": float(before["max_von_mises_pa"]),
        "filled_voxel_count": int(len(filled_ijk)),
        "removable_voxel_count": int(len(removable_ijk)),
        "protected_voxel_count": int(protect.sum()),
        "proposed_cut_count": len(cuts),
        "removed_volume_estimate_m3": removed_volume_m3,
        "cuts": cut_records,
        "cut_solids": [item.model_dump(mode="json") for item in cuts],
        "before": {
            "max_displacement_m": before["max_displacement_m"],
            "p95_von_mises_pa": before["p95_von_mises_pa"],
            "utilisation": before.get("utilisation"),
            "mesh": before.get("mesh"),
        },
        "fidelity": "estimated",
        "physical_validation": False,
        "warnings": [
            "Voxel FEA is stair-stepped; do not treat corner peaks as truth.",
            "Cuts are proposals until applied and re-solved.",
            "Printed anisotropy, residual stress, and fatigue are not modelled.",
        ],
    }
    payload["artifact_sha256"] = _sha256(
        {key: value for key, value in payload.items() if key != "cut_solids"}
    )
    # Keep solids available to callers without hashing triangle-scale noise twice.
    payload["_cut_solid_objects"] = cuts
    return payload


@gated("topology_thin.apply_stress_thinning")
def apply_stress_thinning(
    assembly: Assembly,
    instance_id: str,
    *,
    voxel_m: float,
    fixed: list[Region] | list[dict[str, Any]],
    loads: list[SolidLoad] | list[dict[str, Any]],
    regions: list[Region] | list[dict[str, Any]] | None = None,
    safety_factor: float = 1.5,
    relative_threshold: float = 0.15,
    keepout_voxels: int = 1,
    max_cuts: int = 64,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Propose (and optionally apply) stress thinning on one assembly instance.

    When ``dry_run`` is False, constructive cut solids are appended to the
    instance part and the FEA is re-run. The returned assembly is a deep copy;
    callers must ``replace_assembly`` to commit into an edit session.
    """

    instance = assembly.instance(instance_id)
    solids = list(instance.part.solids)
    proposal = propose_stress_thinning(
        solids,
        instance.part.material,
        voxel_m=voxel_m,
        fixed=fixed,
        loads=loads,
        regions=regions,
        safety_factor=safety_factor,
        relative_threshold=relative_threshold,
        keepout_voxels=keepout_voxels,
        max_cuts=max_cuts,
    )
    cuts: list[Solid] = list(proposal.pop("_cut_solid_objects", []))
    result: dict[str, Any] = {
        "schema": "franklin.topology.stress_thin.apply.v1",
        "instance_id": instance_id,
        "part_id": instance.part.id,
        "dry_run": dry_run,
        "proposal": proposal,
        "applied": False,
        "fidelity": "estimated",
        "physical_validation": False,
    }

    if dry_run or not cuts:
        result["ok"] = True
        result["assembly"] = assembly
        result["artifact_sha256"] = _sha256(
            {k: v for k, v in result.items() if k != "assembly"}
        )
        return result

    updated = assembly.model_copy(deep=True)
    target = updated.instance(instance_id)
    new_part = target.part.model_copy(deep=True)
    new_part.solids = list(new_part.solids) + cuts
    # Replace the instance's part in-place on the copied assembly.
    for index, item in enumerate(updated.instances):
        if item.instance_id == instance_id:
            updated.instances[index] = item.model_copy(update={"part": new_part})
            break

    after = solve_part(
        updated,
        instance_id,
        voxel_m=voxel_m,
        fixed=fixed,
        loads=loads,
        regions=regions,
        safety_factor=safety_factor,
        return_field=False,
    )
    result.update(
        {
            "ok": bool(after.get("ok", True)),
            "applied": True,
            "cut_count": len(cuts),
            "after": {
                "max_displacement_m": after["max_displacement_m"],
                "p95_von_mises_pa": after["p95_von_mises_pa"],
                "max_von_mises_pa": after["max_von_mises_pa"],
                "utilisation": after.get("utilisation"),
                "mesh": after.get("mesh"),
                "problems": after.get("problems", []),
            },
            "assembly": updated,
        }
    )
    result["artifact_sha256"] = _sha256(
        {k: v for k, v in result.items() if k != "assembly"}
    )
    return result


__all__ = [
    "apply_stress_thinning",
    "propose_stress_thinning",
]
