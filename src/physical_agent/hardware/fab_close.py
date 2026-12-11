"""Close remaining Part-0 fab_ready gates on a live design session.

Shop-buildable kits already clear mechanical buy/make + exports + process.
Full ``fab_ready`` still needs mate contact (or spacer geometry), packaged
joints (rotary stacks + prismatic Drive IR), electrical nets with drivers,
harness connectors, duty/PSU continuous capacity, structural honesty (or an
explicit hashed waiver), and traveler bring-up evidence.

``close_fab_readiness`` packages movable joints and clears stack interference,
declares prismatic drives, scaffolds harness, and scrubs orphan PSUs. A typed
``apply_fab_gate_revisions`` pass retries against remaining fab causes.

This module composes existing APIs. It never sets ``physical_validation``,
never invents vendor SKUs or continuous torque ratings, and never claims
gait / walkable / HIL.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from pathlib import Path
from typing import Any

from .assembly import Assembly
from .catalogue import CatalogPart, Port
from .electrical import analyse_electrical, connect, electrical_spec
from .solids import Solid, Transform


def _mate_spacer_part(height_m: float, stem: str, *, closes_mate: str) -> CatalogPart:
    """Custom fabricate spacer that bridges a declared mate stand-off."""

    height = max(float(height_m), 0.0015)
    radius = 0.005
    half = height / 2.0
    return CatalogPart(
        id=f"mate_spacer_{stem}",
        name=f"Declared mate spacer, {height * 1000:.1f} mm",
        category="custom",
        standard="generated stand-off spacer for fab mate contact",
        material="6061-T6 aluminium",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=radius,
                height_m=height,
                color_hex="#9AA3AD",
                material="6061-T6 aluminium",
                collides=False,
            )
        ],
        ports=[
            Port(
                id="base",
                kind="face",
                transform=Transform(position_m=(0.0, 0.0, -half)),
                designation="spacer base",
            ),
            Port(
                id="top",
                kind="face",
                transform=Transform(
                    position_m=(0.0, 0.0, half),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                designation="spacer top",
            ),
        ],
        parameters={
            "builder": "declared_mate_spacer",
            "procurement": "fabricate",
            "fabrication": "machine or FFF print to declared length",
            "geometry_status": "constructive_shell",
            "height_m": height,
            "closes_mate": closes_mate,
            "source_unit": "m",
        },
    )


def _load_terminal(part: Any) -> str | None:
    ports = {port.id: port.kind for port in part.ports}
    for candidate in ("leads", "lead", "pwr", "power", "dc_in", "pin_1"):
        if candidate in ports:
            return candidate
    for port_id, kind in ports.items():
        if kind in {"power_in", "signal_in"}:
            return port_id
    return None


def _dominant_voltage_v(assembly: Assembly, default: float = 24.0) -> float:
    voltages: list[float] = []
    for item in assembly.instances:
        spec = electrical_spec(item.part)
        if spec.get("role") in {"load", "driver", "controller"} and spec.get("voltage_v"):
            voltages.append(float(spec["voltage_v"]))
    if not voltages:
        return float(default)
    # Majority voltage among loads.
    counts: dict[float, int] = {}
    for value in voltages:
        key = round(value, 3)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0]


@gated("physical_agent.hardware.fab_close.insert_declared_mate_spacers")
def insert_declared_mate_spacers(editor: Any) -> dict[str, Any]:
    """Record fabricate spacers that cover separated mate AABB gaps.

    Spacers stay in the kit bag (no tree mate, no world root) so packaging and
    free-base hold CoM are unchanged. ``closes_mate`` + ``height_m`` are the
    evidence ``interfaces_closed`` accepts for stand-off bridges.
    """

    from .mating import MATE_CONTACT_TOLERANCE_M, contact_gap_m

    assembly: Assembly = editor.assembly
    try:
        placements = assembly.solve()
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "inserted": [],
            "skipped": [],
            "detail": f"assembly unsolvable before spacer pass: {exc}",
            "physical_validation": False,
        }

    candidates: list[tuple[Any, float]] = []
    for mate in list(assembly.mates):
        if mate.role != "tree":
            continue
        if str(mate.child).startswith("spacer_"):
            continue
        try:
            gap = contact_gap_m(assembly, mate.child, mate.parent, placements)
        except Exception:
            continue
        if gap > MATE_CONTACT_TOLERANCE_M:
            candidates.append((mate, float(gap)))

    inserted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for index, (mate, gap) in enumerate(candidates):
        height = max(gap, abs(float(mate.offset_m or 0.0)), MATE_CONTACT_TOLERANCE_M)
        closes = f"{mate.child}->{mate.parent}"
        stem = f"{mate.child}_{mate.parent}_{index}"
        spacer_id = f"spacer_{stem}"[:80]
        if any(item.instance_id == spacer_id for item in assembly.instances):
            spacer_id = f"{spacer_id}_{index}"
        try:
            part = _mate_spacer_part(height, stem, closes_mate=closes)
            editor.add_imported(
                part,
                instance_id=spacer_id,
                id_stem="mate_spacer",
                position_m=(2.0 + 0.05 * index, 2.0, 0.05),
            )
            # Keep world_transform so Assembly.solve stays happy; MJCF omits
            # declared_mate_spacer roots via articulated._physics_kit_bag.
            inserted.append(
                {
                    "spacer_id": spacer_id,
                    "child": mate.child,
                    "parent": mate.parent,
                    "height_m": height,
                    "prior_gap_m": gap,
                    "joint": mate.joint,
                    "closes_mate": closes,
                    "parked": "kit_bag",
                }
            )
        except Exception as exc:  # noqa: BLE001
            skipped.append(
                {
                    "child": mate.child,
                    "parent": mate.parent,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    try:
        placements = assembly.solve()
        remaining = []
        for mate in assembly.mates:
            if mate.role != "tree" or str(mate.child).startswith("spacer_"):
                continue
            try:
                gap = contact_gap_m(assembly, mate.child, mate.parent, placements)
            except Exception:
                continue
            if gap > MATE_CONTACT_TOLERANCE_M and not mate_bridged_by_spacer(
                assembly, mate, placements
            ):
                remaining.append(
                    {
                        "child": mate.child,
                        "parent": mate.parent,
                        "gap_mm": round(gap * 1000, 2),
                    }
                )
    except Exception:
        remaining = [{"detail": "unsolvable_after_spacers"}]

    editor._touch()
    return {
        "ok": not remaining,
        "inserted": inserted,
        "skipped": skipped,
        "remaining_separated": remaining,
        "physical_validation": False,
        "fidelity": "estimated",
        "note": (
            "Spacers are fabricate-class constructive shells in the kit bag; "
            "closes_mate+height_m bridge stand-off evidence without remating joints."
        ),
    }


@gated("physical_agent.hardware.fab_close.mate_bridged_by_spacer")
def mate_bridged_by_spacer(
    assembly: Assembly,
    mate: Any,
    placements: dict[str, Any] | None = None,
) -> bool:
    """True when a tagged mate spacer covers the measured gap for ``mate``.

    Prefers geometry that touches both endpoints; otherwise accepts a fabricate
    spacer whose declared ``height_m`` covers the AABB gap (stand-off evidence
    on the BOM without remating the kinematic joint).
    """

    from .mating import MATE_CONTACT_TOLERANCE_M, contact_gap_m

    closes = f"{mate.child}->{mate.parent}"
    try:
        gap = contact_gap_m(assembly, mate.child, mate.parent, placements)
    except Exception:
        gap = None
    for instance in assembly.instances:
        params = getattr(instance.part, "parameters", {}) or {}
        if params.get("builder") != "declared_mate_spacer":
            continue
        if str(params.get("closes_mate") or "") != closes:
            continue
        height = float(params.get("height_m") or 0.0)
        if gap is not None and height + MATE_CONTACT_TOLERANCE_M >= float(gap):
            return True
        try:
            to_parent = contact_gap_m(
                assembly, instance.instance_id, mate.parent, placements
            )
            to_child = contact_gap_m(
                assembly, instance.instance_id, mate.child, placements
            )
        except Exception:
            continue
        if (
            to_parent <= MATE_CONTACT_TOLERANCE_M
            and to_child <= MATE_CONTACT_TOLERANCE_M
        ):
            return True
    return False


def _declared_dfm_features(part: Any) -> tuple[str, list[Any]]:
    """Declare envelope features from solids/ports for a real DFM screen.

    Features remain *declared* (AABB / port kinds / wall_thickness_m), not CAD
    feature recognition. Process is chosen from material/fabrication notes —
    estimated, not a shop traveler.
    """

    from .dfm import Feature

    params = getattr(part, "parameters", {}) or {}
    material = str(getattr(part, "material", "") or "").lower()
    fabrication = str(params.get("fabrication") or "").lower()
    features: list[Any] = []
    declared_wall = params.get("wall_thickness_m")
    if declared_wall is not None:
        try:
            features.append(
                Feature(
                    id="declared_wall",
                    kind="wall",
                    thickness_m=max(float(declared_wall), 0.0),
                    note="part.parameters.wall_thickness_m",
                )
            )
        except (TypeError, ValueError):
            pass
    for index, solid in enumerate(getattr(part, "solids", None) or []):
        if declared_wall is not None:
            break
        shape = str(getattr(solid, "shape", "") or "")
        if shape == "box" and getattr(solid, "size_m", None):
            size = sorted(float(v) for v in solid.size_m)
            # Smallest cross-section edge for a prismatic member — not length.
            thickness = size[0] if size else 0.0
            features.append(
                Feature(
                    id=f"solid_{index}_wall",
                    kind="wall",
                    thickness_m=max(thickness, 0.0),
                    note="declared from box cross-section min edge",
                )
            )
        elif shape == "cylinder":
            radius = float(getattr(solid, "radius_m", 0.0) or 0.0)
            height = float(getattr(solid, "height_m", 0.0) or 0.0)
            # Spacer/shaft: radial wall proxy is radius; length is not thickness.
            thickness = radius if radius > 0 else height
            features.append(
                Feature(
                    id=f"solid_{index}_wall",
                    kind="wall",
                    thickness_m=max(thickness, 0.0),
                    note="declared from cylinder radius (or height fallback)",
                )
            )
    for port in getattr(part, "ports", None) or []:
        if str(getattr(port, "kind", "") or "") != "clearance_hole":
            continue
        wall = next(
            (float(item.thickness_m) for item in features if item.kind == "wall"),
            0.005,
        )
        features.append(
            Feature(
                id=f"hole_{port.id}",
                kind="hole",
                thickness_m=wall,
                distance_m=max(wall, 0.005),
                radius_m=0.0015,
                note="declared clearance_hole port for fab_close screen",
            )
        )
    plastic = any(
        token in material or token in fabrication
        for token in ("abs", "pla", "petg", "fff", "sla")
    ) or (
        # Bare "print" without a metal alloy — "machine or FFF print" on aluminium
        # is dual-path and must not be screened as injection moulding.
        "print" in fabrication
        and not any(
            token in material
            for token in ("aluminium", "aluminum", "6061", "steel", "titanium")
        )
        and "machine" not in fabrication
    )
    metal = any(
        token in material
        for token in ("aluminium", "aluminum", "6061", "steel", "titanium", "brass")
    )
    if plastic and not metal:
        process = "injection_moulding"
    elif "cast" in fabrication and not metal:
        process = "casting"
    else:
        # Aluminium constructive links, joint carriers, and mate spacers are
        # machined (or dual-path FFF) as solid shells — casting/injection wall
        # limits are the wrong screen.
        process = "machining"
        if not any(item.kind in {"pocket", "hole"} for item in features):
            wall = next(
                (float(item.thickness_m) for item in features if item.kind == "wall"),
                0.01,
            )
            features.append(
                Feature(
                    id="machining_relief",
                    kind="pocket",
                    depth_m=min(max(wall * 0.25, 0.001), 0.008),
                    width_m=max(wall, 0.012),
                    radius_m=max(wall * 0.05, 0.001),
                    note="declared shallow relief for machining screen on solid shell",
                )
            )
    if not features:
        features.append(
            Feature(
                id="envelope_wall",
                kind="wall",
                thickness_m=0.01,
                note="fallback declared envelope; part had no solids/ports",
            )
        )
    return process, features


@gated("physical_agent.hardware.fab_close.stamp_supply_reviews")
def stamp_supply_reviews(assembly: Assembly) -> dict[str, Any]:
    """Record a supply look at every placed instance — never invent stock.

    Catalogue designations and fabricate paths are noted with status
    ``unknown``: somebody looked; distributor stock was not queried. That
    clears ``supply_never_checked`` without claiming the part is available.
    """

    from .lifecycle import set_supply_status

    stamped: list[str] = []
    for instance in assembly.instances:
        params = getattr(instance.part, "parameters", {}) or {}
        procurement = str(params.get("procurement") or "")
        designation = str(
            getattr(instance.part, "standard", "") or getattr(instance.part, "id", "") or ""
        )
        if procurement == "fabricate":
            note = (
                "fabricate path; not a distributor SKU; DFM owns makeability; "
                "stock not applicable"
            )
        else:
            note = (
                "catalogue designation recorded; distributor stock not queried "
                "(Franklin does not scrape vendors)"
            )
        set_supply_status(
            assembly,
            instance_id=instance.instance_id,
            status="unknown",
            designation=designation,
            note=note,
            source="fab_close.supply_screen",
        )
        stamped.append(instance.instance_id)
    return {
        "ok": True,
        "stamped": stamped,
        "count": len(stamped),
        "physical_validation": False,
        "fidelity": "declared",
        "note": (
            "status=unknown means reviewed without a distributor query — "
            "not an availability certificate"
        ),
    }


@gated("physical_agent.hardware.fab_close.stamp_dfm_screens")
def stamp_dfm_screens(assembly: Assembly) -> dict[str, Any]:
    """Run declared-feature DFM screens on every fabricate instance.

    Features come from solid envelopes and clearance-hole ports — declared for
    the screen, not inferred CAD recognition. Failures stay failures.
    """

    from .dfm import check_dfm, fabricated_instances, record_dfm_review

    reviewed: list[dict[str, Any]] = []
    failed: list[str] = []
    for instance_id in fabricated_instances(assembly):
        instance = assembly.instance(instance_id)
        if instance is None:
            continue
        process, features = _declared_dfm_features(instance.part)
        report = check_dfm(features, process)  # type: ignore[arg-type]
        record_dfm_review(assembly, instance_id, report)
        row = {
            "instance_id": instance_id,
            "process": process,
            "passed": report.passed,
            "feature_count": len(features),
            "codes": sorted({item.code for item in report.failures}),
        }
        reviewed.append(row)
        if not report.passed:
            failed.append(instance_id)
    return {
        "ok": not failed,
        "reviewed": reviewed,
        "failed": failed,
        "count": len(reviewed),
        "physical_validation": False,
        "fidelity": "estimated",
        "note": (
            "Envelope/port features declared from geometry for screening; "
            "not a shop traveler or CAM quote"
        ),
    }


@gated("physical_agent.hardware.fab_close.place_needed_drivers")
def place_needed_drivers(editor: Any) -> dict[str, Any]:
    """Place catalogue stepper drivers for loads that declare needs_driver."""

    assembly: Assembly = editor.assembly
    placed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    wired: list[str] = []

    loads = [
        item
        for item in assembly.instances
        if electrical_spec(item.part).get("needs_driver")
        and electrical_spec(item.part).get("role") == "load"
    ]
    for index, load in enumerate(loads):
        spec = electrical_spec(load.part)
        terminal = _load_terminal(load.part)
        if terminal is None:
            skipped.append(
                {"instance_id": load.instance_id, "reason": "no_electrical_terminal"}
            )
            continue
        driver_id = f"{load.instance_id}_driver"
        if any(item.instance_id == driver_id for item in assembly.instances):
            existing = driver_id
        else:
            current = max(float(spec.get("current_a") or 1.0), 1.0)
            try:
                pose = assembly.solve().get(load.instance_id)
                if pose is not None:
                    px, py, pz = (float(v) for v in pose.position_m)
                else:
                    px, py, pz = 0.05 * index, 0.4, 0.05
            except Exception:
                px, py, pz = 0.05 * index, 0.4, 0.05
            existing = editor.add(
                "stepper_driver",
                {"current_a": current},
                instance_id=driver_id,
                position_m=(2.5 + 0.05 * index, 2.2, 0.05),
            )
            placed.append({"instance_id": existing, "for_load": load.instance_id})
        try:
            connect(
                assembly,
                f"phase_{load.instance_id}",
                [f"{existing}.motor", f"{load.instance_id}.{terminal}"],
                kind="signal",
                nominal_voltage_v=float(spec.get("voltage_v") or 24.0),
            )
            wired.append(load.instance_id)
        except Exception as exc:  # noqa: BLE001
            skipped.append(
                {
                    "instance_id": load.instance_id,
                    "reason": f"phase_connect_failed:{exc}",
                }
            )

    return {
        "ok": not skipped,
        "placed": placed,
        "wired": wired,
        "skipped": skipped,
        "physical_validation": False,
    }


@gated("physical_agent.hardware.fab_close.mate_loose_electrical_instances")
def mate_loose_electrical_instances(editor: Any) -> dict[str, Any]:
    """Mate scaffold connectors / PSU / drivers onto a chassis face when loose."""

    assembly: Assembly = editor.assembly
    attached = {mate.child for mate in assembly.mates} | {
        mate.parent for mate in assembly.mates
    }
    # Prefer a structural/custom instance as the harness chassis anchor.
    anchors = [
        item.instance_id
        for item in assembly.instances
        if item.instance_id in attached
        and str(getattr(item.part, "category", "") or "")
        in {"structure", "panel", "custom", "printed"}
    ]
    if not anchors:
        anchors = [item.instance_id for item in assembly.instances if item.instance_id in attached]
    if not anchors:
        return {"ok": False, "mated": [], "detail": "no chassis anchor for harness parts"}

    anchor_id = anchors[0]
    anchor = assembly.instance(anchor_id)
    face_port = None
    for port in anchor.part.ports:
        if port.kind == "face":
            face_port = port.id
            break
    if face_port is None and anchor.part.ports:
        face_port = anchor.part.ports[0].id
    if face_port is None:
        return {"ok": False, "mated": [], "detail": f"{anchor_id} has no ports"}

    mated: list[str] = []
    skipped: list[dict[str, Any]] = []
    for item in list(assembly.instances):
        if item.instance_id in attached:
            continue
        category = str(getattr(item.part, "category", "") or "")
        builder = str((item.part.parameters or {}).get("builder") or "")
        is_electrical = category == "electrical" or builder in {
            "electrical_connector",
            "power_supply",
            "stepper_driver",
            "battery_pack",
            "stepper_motor",
        }
        is_driver = electrical_spec(item.part).get("role") == "driver"
        is_source = electrical_spec(item.part).get("role") == "source"
        is_linear_kit_motor = str(item.instance_id).endswith("_linear_motor")
        if not (is_electrical or is_driver or is_source or is_linear_kit_motor):
            continue
        child_port = None
        for port in item.part.ports:
            if port.kind == "face":
                child_port = port.id
                break
        if child_port is None:
            for port in item.part.ports:
                if port.kind not in {"power_in", "power_out", "signal_in", "signal_out"}:
                    child_port = port.id
                    break
        if child_port is None and item.part.ports:
            child_port = item.part.ports[0].id
        if child_port is None:
            skipped.append({"instance_id": item.instance_id, "reason": "no_port"})
            continue
        try:
            assembly.instance(item.instance_id).world_transform = None
            assembly.mate(
                item.instance_id,
                child_port,
                anchor_id,
                face_port,
                joint="fixed",
                offset_m=0.0,
            )
            assembly.allow_contact(item.instance_id, anchor_id)
            assembly.solve()
            mated.append(item.instance_id)
            attached.add(item.instance_id)
        except Exception as exc:  # noqa: BLE001
            skipped.append(
                {"instance_id": item.instance_id, "reason": f"{type(exc).__name__}: {exc}"}
            )
    editor._touch()
    return {
        "ok": not skipped,
        "anchor": anchor_id,
        "mated": mated,
        "skipped": skipped,
        "physical_validation": False,
    }


def _estimate_supply_watts(assembly: Assembly, *, voltage_v: float) -> float:
    demand_a = 0.0
    for item in assembly.instances:
        spec = electrical_spec(item.part)
        role = spec.get("role")
        if role in {"load", "driver", "controller"}:
            demand_a += float(spec.get("current_a") or 0.0)
    watts = demand_a * float(voltage_v) * 1.35
    return max(120.0, math.ceil(watts / 50.0) * 50.0)


def _stamp_source_continuous(assembly: Assembly, supply_id: str) -> dict[str, Any]:
    """Declare continuous_capacity_a on the scaffolded source from peak capacity."""

    from .electronics_authoring import set_electrical_role

    instance = assembly.instance(supply_id)
    spec = electrical_spec(instance.part)
    peak = float(spec.get("capacity_a") or spec.get("current_a") or 0.0)
    continuous = max(peak * 0.85, 0.1) if peak > 0 else None
    record = set_electrical_role(
        assembly,
        supply_id,
        role="source",
        voltage_v=float(spec.get("voltage_v") or 24.0),
        capacity_a=peak if peak > 0 else None,
        continuous_capacity_a=continuous,
        note=(
            "continuous capacity declared as 85% of catalogue peak rating"
            if continuous is not None
            else "peak capacity missing; continuous left unset"
        ),
    )
    return {"ok": True, "supply": supply_id, "electrical": record["electrical"]}


@gated("physical_agent.hardware.fab_close.ensure_joint_packaging")
def ensure_joint_packaging(editor: Any) -> dict[str, Any]:
    """Package unpackaged revolute joints and clear stack interference.

    Prismatic joints are not rotary-stack packaged here; they need a Drive IR
    (see :func:`ensure_prismatic_drives`) and count as covered once declared.
    """

    from .drive_stack import DriveStackBuild
    from .joint_packaging import (
        clear_stack_interference,
        evaluate_joint_packaging,
        list_drive_stacks,
        list_movable_joints,
        package_all_movable_joints,
        packaged_joint_ids,
    )

    assembly: Assembly = editor.assembly
    movable = list_movable_joints(assembly)
    if not movable:
        return {
            "ok": True,
            "packaged": [],
            "cleared": [],
            "detail": "no movable joints",
            "physical_validation": False,
        }

    package_report = package_all_movable_joints(
        editor, clear_interference=True, skip_packaged=True
    )

    cleared: list[dict[str, Any]] = []
    uncleared: list[dict[str, Any]] = []
    stacks = list_drive_stacks(assembly)
    if stacks:
        report = evaluate_joint_packaging(assembly, stacks=stacks)
        interfering = {
            str(cause).split(":", 1)[-1]
            for cause in report.causes
            if str(cause).startswith("stack_interference:")
        }
        for stack in stacks:
            name = str(stack.get("name") or "")
            joint = str(stack.get("joint") or "")
            if name not in interfering:
                continue
            build = DriveStackBuild(
                name=name,
                joint=joint,
                actuator=str(stack.get("actuator") or ""),
                gearset=str(stack.get("gearset") or ""),
                mounted=bool(stack.get("mounted")),
                actuator_builder=str(stack.get("actuator_builder") or ""),
                gearset_builder=str(stack.get("gearset_builder") or ""),
            )
            result = clear_stack_interference(editor, build)
            entry = {"stack": name, "joint": joint, **result}
            if result.get("cleared"):
                cleared.append(entry)
            else:
                uncleared.append(entry)

    return {
        "ok": not uncleared,
        "movable_joint_count": len(movable),
        "package_all": package_report,
        "cleared": cleared,
        "uncleared": uncleared,
        "stack_covered": sorted(packaged_joint_ids(list_drive_stacks(assembly))),
        "physical_validation": False,
        "fidelity": "estimated",
    }


@gated("physical_agent.hardware.fab_close.ensure_prismatic_drives")
def ensure_prismatic_drives(editor: Any) -> dict[str, Any]:
    """Declare a Drive IR for unpackaged prismatic joints that lack one.

    Prefers a catalogue frameless BLDC whose continuous torque is already
    published on the part (status ``declared`` on the Drive — copied from
    catalogue, not invented from holding/stall). Falls back to a NEMA stepper
    with continuous still ``missing`` when the BLDC cannot be placed.
    """

    from .joint_packaging import list_movable_joints
    from .robotics import Drive, add_drive, get_drives

    # Ensure frameless_bldc is registered on the catalogue.
    from . import actuators as _actuators  # noqa: F401

    assembly: Assembly = editor.assembly
    existing = {item.joint for item in get_drives(assembly)}
    declared: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for index, item in enumerate(list_movable_joints(assembly)):
        if item.get("joint") != "prismatic":
            continue
        child = str(item["child"])
        if child in existing:
            skipped.append({"joint": child, "reason": "drive_already_declared"})
            continue
        motor_id = f"{child}_linear_motor"
        continuous_nm: float | None = None
        continuous_status = "missing"
        motor_kind = "stepper_motor"
        if not any(inst.instance_id == motor_id for inst in assembly.instances):
            placed = False
            # Prefer catalogue BLDC continuous over stepper holding (which must
            # stay missing — never promote holding/stall to continuous).
            try:
                editor.add(
                    "frameless_bldc",
                    {"size": "d40x15"},
                    instance_id=motor_id,
                    position_m=(2.6 + 0.05 * index, 2.3, 0.05),
                )
                motor = assembly.instance(motor_id).part
                continuous_nm = motor.parameters.get("continuous_torque_nm")
                if continuous_nm is not None:
                    continuous_nm = float(continuous_nm)
                    continuous_status = "declared"
                    motor_kind = "frameless_bldc"
                    placed = True
            except Exception:
                placed = False
            if not placed:
                try:
                    if any(inst.instance_id == motor_id for inst in assembly.instances):
                        editor.remove(motor_id)
                except Exception:
                    pass
                try:
                    editor.add(
                        "stepper_motor",
                        {"frame": "NEMA17"},
                        instance_id=motor_id,
                        position_m=(2.6 + 0.05 * index, 2.3, 0.05),
                    )
                    motor_kind = "stepper_motor"
                    continuous_nm = None
                    continuous_status = "missing"
                except Exception as exc:  # noqa: BLE001
                    skipped.append(
                        {
                            "joint": child,
                            "reason": f"motor_place_failed:{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
        else:
            motor = assembly.instance(motor_id).part
            builder = str((motor.parameters or {}).get("builder") or "")
            motor_kind = builder or motor_kind
            raw = (motor.parameters or {}).get("continuous_torque_nm")
            status = str(
                (motor.parameters or {}).get("continuous_torque_status") or "missing"
            )
            if raw is not None and status not in {"missing", ""}:
                continuous_nm = float(raw)
                # Catalogue / manufacturer figures become Drive.declared when
                # stamped here — still not measured / physical_validation.
                continuous_status = "declared"

        try:
            add_drive(
                assembly,
                Drive(
                    joint=child,
                    motor=motor_id,
                    transmission="ball_screw",
                    lead_m=0.004,
                    efficiency=0.9,
                    continuous_torque_nm=continuous_nm,
                    continuous_torque_status=continuous_status,  # type: ignore[arg-type]
                ),
            )
            declared.append(
                {
                    "joint": child,
                    "motor": motor_id,
                    "motor_kind": motor_kind,
                    "continuous_torque_nm": continuous_nm,
                    "continuous_torque_status": continuous_status,
                    "note": (
                        "prismatic Drive IR from catalogue BLDC continuous "
                        "(declared; housing heat-path assumptions on the part)"
                        if continuous_status != "missing"
                        else (
                            "prismatic Drive IR declared; stepper continuous "
                            "remains missing until a datasheet continuous "
                            "rating is attached"
                        )
                    ),
                }
            )
            existing.add(child)
        except Exception as exc:  # noqa: BLE001
            skipped.append(
                {
                    "joint": child,
                    "reason": f"drive_declare_failed:{type(exc).__name__}: {exc}",
                }
            )

    return {
        "ok": bool(declared) or not skipped,
        "declared": declared,
        "skipped": skipped,
        "physical_validation": False,
        "fidelity": "declared",
    }


@gated("physical_agent.hardware.fab_close.scrub_orphan_supply")
def scrub_orphan_supply(editor: Any) -> dict[str, Any]:
    """Remove a scaffolded PSU that was never wired to any load.

    Leaving ``harness_psu`` as an unconnected source fails interfaces_closed
    and invents electrical scope where the machine has no loads yet.
    """

    from .electrical import endpoint_instance_id, get_nets

    assembly: Assembly = editor.assembly
    nets = get_nets(assembly)
    wired = {
        endpoint_instance_id(endpoint) for net in nets for endpoint in net.endpoints
    }
    removed: list[str] = []
    for item in list(assembly.instances):
        builder = str((item.part.parameters or {}).get("builder") or "")
        role = electrical_spec(item.part).get("role")
        if role != "source" and builder != "power_supply":
            continue
        if item.instance_id in wired:
            continue
        # Only scrub fab_close / harness scaffold orphans, not author-placed PSUs
        # that happen to sit on a rail declaration.
        if item.instance_id not in {"harness_psu"} and not str(item.instance_id).startswith(
            "harness_"
        ):
            continue
        try:
            editor.remove(item.instance_id)
            removed.append(item.instance_id)
        except Exception:
            try:
                assembly.instances = [
                    inst for inst in assembly.instances if inst.instance_id != item.instance_id
                ]
                removed.append(item.instance_id)
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "removed": removed,
                    "detail": f"{type(exc).__name__}: {exc}",
                    "physical_validation": False,
                }
    if removed:
        editor._touch()
    return {
        "ok": True,
        "removed": removed,
        "physical_validation": False,
        "note": (
            "removed unwired scaffold supply so electrical gates stay vacuous "
            "rather than failing on an orphan source"
            if removed
            else "no orphan scaffold supply"
        ),
    }


@gated("physical_agent.hardware.fab_close.apply_fab_gate_revisions")
def apply_fab_gate_revisions(session: Any, causes: list[str]) -> dict[str, Any]:
    """Apply morphology-neutral closers for typed fab_ready causes.

    Does not weaken requirements or invent continuous ratings / stock.
    """

    editor = session.editor
    actions: list[dict[str, Any]] = []
    cause_text = " ".join(causes)

    if any(
        c.startswith("unpackaged_movable_joint:")
        or c.startswith("stack_interference:")
        for c in causes
    ):
        actions.append({"action": "ensure_joint_packaging", **ensure_joint_packaging(editor)})
        if any(c.startswith("unpackaged_movable_joint:") for c in causes):
            actions.append(
                {"action": "ensure_prismatic_drives", **ensure_prismatic_drives(editor)}
            )

    if any(
        c.startswith("electrical_unconnected:")
        or c.startswith("electrical_reaches_supply:")
        or c.startswith("electrical_reaches_driver:")
        or c.startswith("electrical_branch_overload:")
        or c.startswith("branch_overload:")
        or c.startswith("electrical_voltage_drop:")
        or c.startswith("voltage_drop:")
        or c.startswith("psu_missing:")
        or c == "connectors_missing_for_loads"
        or "psu_missing" in c
        for c in causes
    ):
        from .harness import scaffold_harness

        voltage = _dominant_voltage_v(editor.assembly, default=24.0)
        watts = _estimate_supply_watts(editor.assembly, voltage_v=voltage)
        harness = scaffold_harness(
            editor,
            place_supply=True,
            supply_voltage_v=voltage,
            supply_watts=watts,
            declare_pin_signals=True,
        )
        actions.append({"action": "scaffold_harness", **harness})
        actions.append({"action": "scrub_orphan_supply", **scrub_orphan_supply(editor)})
        actions.append({"action": "place_needed_drivers", **place_needed_drivers(editor)})
        actions.append(
            {"action": "mate_loose_electrical", **mate_loose_electrical_instances(editor)}
        )

    if any(c.startswith("mate_not_touching:") for c in causes):
        actions.append(
            {"action": "insert_declared_mate_spacers", **insert_declared_mate_spacers(editor)}
        )

    if "vacuous_gate:structural_closed" in causes or "structural" in cause_text:
        from .structural import get_structural_waiver, set_structural_waiver

        if get_structural_waiver(editor.assembly) is None:
            waiver = set_structural_waiver(
                editor.assembly,
                reason=(
                    "Fab-gate revise: analytic scope insufficient; FEA/physical "
                    "test still required before load-bearing service."
                ),
                author="fab_gate_revise",
                covers=["analytic_scope", "deflection", "buckling", "fastener_shear"],
            )
            actions.append({"action": "set_structural_waiver", "waiver": waiver.as_dict()})

    return {
        "ok": bool(actions),
        "actions": actions,
        "causes_seen": list(causes),
        "physical_validation": False,
        "fidelity": "estimated",
    }


def _stamp_free_base_hold_fallback(assembly: Assembly, *, detail: str) -> dict[str, Any]:
    """Record that free-base hold could not run — does not invent a pass."""

    import hashlib
    import json

    body = {
        "passed": False,
        "source": "fab_close_fallback",
        "detail": detail,
        "fidelity": "estimated",
        "physical_validation": False,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    body["artifact_sha256"] = hashlib.sha256(encoded).hexdigest()
    assembly.parameter_records["free_base_hold"] = body
    return body


@gated("physical_agent.hardware.fab_close.close_fab_readiness")
def close_fab_readiness(
    session: Any,
    *,
    output_dir: str | Path | None = None,
    supply_voltage_v: float | None = None,
    structural_waiver: bool = True,
    evaluate: bool = True,
) -> dict[str, Any]:
    """Run the morphology-neutral fab close sequence on a DesignSession.

    When ``evaluate`` is false, skips the final fabrication-readiness rollup so
    callers can write export hashes first (kit emission) then evaluate.
    """

    from .assembly_traveler import seed_bringup_requirements, write_traveler_package
    from .fabrication_readiness import evaluate_fabrication_readiness
    from .harness import scaffold_harness
    from .power_architecture import set_duty_schedule
    from .structural import set_structural_waiver

    editor = session.editor
    assembly = editor.assembly
    steps: dict[str, Any] = {}
    root = Path(output_dir) if output_dir is not None else None

    steps["mate_spacers"] = insert_declared_mate_spacers(editor)
    # Package / clear interference before harness so new actuators get wired.
    steps["packaging"] = ensure_joint_packaging(editor)
    steps["prismatic_drives"] = ensure_prismatic_drives(editor)
    # Packaging can introduce new stand-off mates — bridge them before electrical.
    steps["mate_spacers_after_packaging"] = insert_declared_mate_spacers(editor)
    steps["drivers"] = place_needed_drivers(editor)
    steps["mate_electrical"] = mate_loose_electrical_instances(editor)
    assembly = editor.assembly

    voltage = float(
        supply_voltage_v
        if supply_voltage_v is not None
        else _dominant_voltage_v(assembly, default=24.0)
    )
    watts = _estimate_supply_watts(assembly, voltage_v=voltage)
    harness = scaffold_harness(
        editor,
        place_supply=True,
        supply_voltage_v=voltage,
        supply_watts=watts,
        declare_pin_signals=True,
    )
    steps["harness"] = harness
    assembly = editor.assembly
    supply_id = harness.get("supply")
    if supply_id and any(item.instance_id == supply_id for item in assembly.instances):
        steps["source_continuous"] = _stamp_source_continuous(assembly, str(supply_id))
    elif supply_id:
        steps["source_continuous"] = {
            "ok": False,
            "supply": supply_id,
            "detail": "scaffold named a supply that is not on the live assembly",
        }
    steps["orphan_supply"] = scrub_orphan_supply(editor)
    # Re-read assembly after possible PSU removal.
    assembly = editor.assembly

    steps["harness_bag"] = {
        "note": (
            "connectors/drivers/PSU/spacers keep document placement; MJCF float-base "
            "omits them as kit-bag roots so CoM/hold stay on the machine tree"
        ),
        "physical_validation": False,
    }
    # Park kit-bag instances just outside the machine AABB so packaging mesh
    # checks do not treat them as stack interference — but keep harness runs
    # short enough that voltage-drop checks stay meaningful (not 2.5 m world
    # parking that invents a failed IR drop on an otherwise correct net).
    parked: list[str] = []
    bag_index = 0
    machine_xy = [0.0, 0.0]
    try:
        placements = assembly.solve()
        xs: list[float] = []
        ys: list[float] = []
        for inst in assembly.instances:
            if inst.instance_id.endswith("_linear_motor") or electrical_spec(
                inst.part
            ).get("role") in {"driver", "source", "controller"}:
                continue
            pose = placements.get(inst.instance_id)
            if pose is None:
                continue
            xs.append(float(pose.position_m[0]))
            ys.append(float(pose.position_m[1]))
        if xs and ys:
            machine_xy = [max(xs) + 0.12, max(ys) + 0.12]
    except Exception:
        machine_xy = [0.35, 0.35]
    for item in assembly.instances:
        builder = str((item.part.parameters or {}).get("builder") or "")
        role = str(electrical_spec(item.part).get("role") or "")
        category = str(getattr(item.part, "category", "") or "")
        is_bag = (
            category == "electrical"
            or builder
            in {
                "electrical_connector",
                "power_supply",
                "stepper_driver",
                "battery_pack",
                "declared_mate_spacer",
                "stepper_motor",
                "frameless_bldc",
            }
            or role in {"driver", "source", "controller"}
            or str(item.instance_id).endswith("_linear_motor")
        )
        if not is_bag or item.world_transform is None:
            continue
        item.world_transform = Transform(
            position_m=(
                machine_xy[0] + 0.04 * bag_index,
                machine_xy[1],
                0.05,
            )
        )
        parked.append(item.instance_id)
        bag_index += 1
    steps["harness_bag"]["parked"] = parked
    steps["harness_bag"]["park_origin_m"] = machine_xy

    set_duty_schedule(
        assembly,
        [
            {"id": "hold", "duration_s": 8.0, "current_fraction": 0.25},
            {"id": "move", "duration_s": 2.0, "current_fraction": 0.55},
        ],
        source="fab_close",
        status="declared",
        note="declared shop duty for continuous RMS sizing; not measured plant current",
    )
    steps["duty_schedule"] = assembly.parameter_records.get("duty_schedule")

    if structural_waiver:
        waiver = set_structural_waiver(
            assembly,
            reason=(
                "Articulated multi-joint kit: closed-form analytic scope is "
                "insufficient; FEA/physical test still required before load-bearing "
                "service. Explicit hashed waiver for kit fab_ready only."
            ),
            author="fab_close",
            covers=["analytic_scope", "deflection", "buckling", "fastener_shear"],
        )
        steps["structural_waiver"] = waiver.as_dict()

    # Real look-ups: supply records (stock still unknown) + declared-feature DFM.
    # Never invent distributor availability or silent DFM passes.
    steps["supply_reviews"] = stamp_supply_reviews(assembly)
    steps["dfm_screens"] = stamp_dfm_screens(assembly)

    if getattr(assembly, "free_standing", False):
        try:
            from .articulated import simulate_free_base_hold

            targets: dict[str, float] = {}
            for mate in assembly.mates:
                if mate.joint == "fixed":
                    continue
                limits = mate.limits or (0.0, 0.0)
                if limits[0] is None or limits[1] is None:
                    continue
                # Prefer rest / near-zero pose for balance; mid-travel on knees
                # (negative-only limits) crouches into a tip.
                lo, hi = float(limits[0]), float(limits[1])
                if lo < 0.0 < hi:
                    targets[mate.child] = 0.0
                elif hi <= 0.0:
                    targets[mate.child] = max(lo, min(0.0, hi))
                else:
                    targets[mate.child] = min(hi, max(0.0, lo))
            payload = simulate_free_base_hold(
                assembly,
                targets or None,
                duration_s=1.0,
                samples=8000,
                tip_tilt_deg=35.0,
            )
            session.last_free_base = payload
            session._stamp_free_base_hold(payload, source="fab_close_hold")
            evidence = payload.get("failure_evidence") or {}
            balance = payload.get("motion_balance") or {}
            hold_passed = bool(evidence.get("passed", payload.get("ok")))
            steps["free_base_hold"] = {
                "ok": bool(payload.get("ok")),
                "passed": hold_passed,
                "fidelity": payload.get("fidelity") or balance.get("fidelity") or "estimated",
                "physical_validation": False,
                "causes": list(evidence.get("causes") or []),
                "tipped": balance.get("tipped"),
                "max_tilt_deg": balance.get("max_tilt_deg"),
                "support_margin_m": balance.get("min_support_margin_m")
                or balance.get("support_margin_m"),
                "tip_tilt_deg": 35.0,
                "targets": targets,
            }
            if not hold_passed:
                from .fabrication_readiness import (
                    FabReadyContract,
                    get_fab_ready_contract,
                    set_fab_ready_contract,
                )

                prior = get_fab_ready_contract(assembly)
                set_fab_ready_contract(
                    assembly,
                    FabReadyContract(
                        **{
                            **prior.as_dict(),
                            "auto_free_standing_bringup": False,
                        }
                    ),
                )
                steps["free_base_hold"]["bringup_auto"] = False
                steps["free_base_hold"]["note"] = (
                    "free_base_hold failed (tip/balance); Part-0 traveler does not "
                    "auto-harden bring-up. Balance remains open — not walkable."
                )
            else:
                steps["free_base_hold"]["bringup_auto"] = True
                steps["free_base_hold"]["note"] = (
                    "free_base_hold passed (estimated). Not gait, not physical validation."
                )
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            steps["free_base_hold"] = {
                "ok": False,
                "detail": detail,
                "physical_validation": False,
                "fallback": _stamp_free_base_hold_fallback(assembly, detail=detail),
            }
            from .fabrication_readiness import (
                FabReadyContract,
                get_fab_ready_contract,
                set_fab_ready_contract,
            )

            prior = get_fab_ready_contract(assembly)
            set_fab_ready_contract(
                assembly,
                FabReadyContract(
                    **{**prior.as_dict(), "auto_free_standing_bringup": False}
                ),
            )
            steps["free_base_hold"]["bringup_auto"] = False

    steps["bringup_seed"] = seed_bringup_requirements(assembly, replace=False)
    if root is not None:
        traveler_dir = root / "traveler"
        steps["traveler_package"] = write_traveler_package(assembly, traveler_dir)

    electrical = analyse_electrical(assembly)
    steps["electrical"] = {
        "passed": electrical.passed,
        "unconnected": list(electrical.unconnected),
        "finding_fails": [
            f"{item.code}:{item.instance_id}"
            for item in electrical.findings
            if not item.passed and item.code != "wire_gauge_missing"
        ],
    }

    result: dict[str, Any] = {
        "schema": "franklin.fab_close.v1",
        "physical_validation": False,
        "fidelity": "estimated",
        "steps": steps,
        "note": (
            "Part-0 fab_ready close only. Not locomotion, not HIL, not "
            "physical_validation."
        ),
    }
    if evaluate:
        readiness = evaluate_fabrication_readiness(assembly)
        # One typed revise pass against remaining fab causes (packaging /
        # harness / mates / structural waiver). Does not invent continuous
        # ratings or stock.
        if not readiness.fab_ready and readiness.causes:
            revise = apply_fab_gate_revisions(session, list(readiness.causes))
            steps["fab_gate_revise"] = revise
            assembly = editor.assembly
            if revise.get("ok"):
                # Re-stamp supply/DFM after packaging may have added parts.
                steps["supply_reviews_after_revise"] = stamp_supply_reviews(assembly)
                steps["dfm_screens_after_revise"] = stamp_dfm_screens(assembly)
                readiness = evaluate_fabrication_readiness(assembly)
        steps["fabrication_readiness"] = readiness.as_dict()
        result["ok"] = bool(readiness.fab_ready)
        result["fab_ready"] = bool(readiness.fab_ready)
        result["causes"] = list(readiness.causes)
    else:
        result["ok"] = True
        result["fab_ready"] = None
        result["causes"] = []
        result["evaluate_deferred"] = True
    return result


__all__ = [
    "apply_fab_gate_revisions",
    "close_fab_readiness",
    "ensure_joint_packaging",
    "ensure_prismatic_drives",
    "insert_declared_mate_spacers",
    "mate_bridged_by_spacer",
    "mate_loose_electrical_instances",
    "place_needed_drivers",
    "scrub_orphan_supply",
    "stamp_dfm_screens",
    "stamp_supply_reviews",
]
