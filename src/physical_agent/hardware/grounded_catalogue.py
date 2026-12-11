"""Crosswalk from grounded component records to the placeable catalogue.

``components/printer_axis/*.json`` holds the linear-axis benchmark inventory.
``components/catalogue/*.json`` holds additional buyable manufacturer
designations for placeable builders. Both are provenance-only: they cite real
part numbers and nominal geometry so a design can be sourced against a
shopping *specification*. They do not assert a purchase, price, stock status,
or cart.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

#: Kind strings from grounded component JSON → catalogue builder name(s).
KIND_TO_BUILDERS: dict[str, tuple[str, ...]] = {
    "structural_extrusion": ("tslot_extrusion",),
    "linear_guide_rail": ("linear_rail",),
    "linear_guide_carriage": ("linear_carriage",),
    "rotary_actuator": ("stepper_motor",),
    "synchronous_linear_belt": ("timing_belt",),
    "synchronous_pulley": ("gt2_pulley",),
    "belt_idler": ("idler_pulley",),
    "fastener_set": ("socket_head_screw",),
    "position_switch": ("limit_switch",),
    "motion_controller": ("controller_board",),
    "belt_clamp": (),  # custom / printed — no catalogue builder yet
    "motor_mount_bracket": ("motor_mount_plate",),  # printed generator
    "safety_cover": (),
    "corner_bracket": ("corner_bracket",),
    "t_nut": ("tee_nut",),
    "hex_nut": ("hex_nut",),
    "nyloc_nut": ("nyloc_nut",),
    "ball_bearing": ("ball_bearing",),
    "flexible_coupling": ("flexible_coupling",),
    "linear_shaft": ("linear_shaft",),
    "linear_bushing": ("linear_bushing",),
    "shaft_support": ("shaft_support",),
    "stepper_driver": ("stepper_driver",),
    "heat_set_insert": ("heat_set_insert",),
    "power_supply": ("power_supply",),
    "strain_wave_gearset": ("strain_wave_gearset",),
    "planetary_gearhead": ("planetary_gearhead",),
    "hobby_servo": ("hobby_servo",),
    "gear_motor": ("gear_motor",),
    "crossed_roller_bearing": ("crossed_roller_bearing",),
    "angular_contact_bearing": ("angular_contact_bearing",),
    "rod_end": ("rod_end",),
    "tapered_roller_bearing": ("tapered_roller_bearing",),
    # Grounded aerial inventory. Builders preserve the published envelope and
    # performance fields; aerodynamic detail remains behind the aerial adapter.
    "battery_cell": ("battery_cell",),
    "battery_pack": ("battery_pack",),
    "brushless_motor": ("brushless_motor",),
    "electronic_speed_controller": ("electronic_speed_controller",),
    "propeller": ("propeller",),
    "flight_controller": ("flight_controller",),
    "radio_receiver": ("radio_receiver",),
    "gnss_module": ("gnss_module",),
    "power_module": ("power_module",),
    # Grounded humanoid inventory.
    "ring_encoder": ("ring_encoder",),
    "ft_sensor": ("ft_sensor",),
    "imu": ("imu",),
    "servo_drive": ("electronic_speed_controller",),
    "frameless_bldc": ("brushless_motor",),
}


#: BOM line id → grounded component filename stems (any inventory dir).
BOM_LINE_TO_COMPONENTS: dict[str, tuple[str, ...]] = {
    "extrusion_2020": ("frame_extrusion",),
    "rail_x": ("linear_rail",),
    "rail_y": ("linear_rail",),
    "rail_z": ("linear_rail",),
    "carriage_mgn12h": ("carriage",),
    "belt_gt2": ("timing_belt",),
    "pulley_gt2_20t": ("drive_pulley",),
    "idler_gt2": ("idler_pulley",),
    "belt_clamp": ("belt_clamp",),
    "stepper_nema17": ("stepper_motor",),
    "limit_switch": ("limit_switch",),
    "controller_board": ("controller",),
    "screw_m5": ("frame_fasteners",),
    "screw_m3": ("rail_fasteners",),
    "corner_bracket_2020": ("corner_bracket_hblfsn5",),
    "bearing_625": ("ball_bearing_625_2rs1",),
    "coupler_flex": ("flexible_coupling_mh2025_5_8",),
    "stepper_driver": ("stepper_driver_tmc2209_v12",),
    "tnut_m5": ("tee_nut_hntt5_5",),
    "heatset_insert_m3": ("heat_set_insert_m3_94459a140",),
    "leadscrew_t8": (),  # no single verified cut-length SKU recorded yet
}

#: BOM line id → placeable catalogue / printed builder.
BOM_LINE_TO_BUILDER: dict[str, str] = {
    "extrusion_2020": "tslot_extrusion",
    "corner_bracket_2020": "corner_bracket",
    "rail_x": "linear_rail",
    "rail_y": "linear_rail",
    "rail_z": "linear_rail",
    "carriage_mgn12h": "linear_carriage",
    "belt_gt2": "timing_belt",
    "pulley_gt2_20t": "gt2_pulley",
    "idler_gt2": "idler_pulley",
    "leadscrew_t8": "lead_screw",
    "bearing_625": "ball_bearing",
    "coupler_flex": "flexible_coupling",
    "stepper_nema17": "stepper_motor",
    "stepper_driver": "stepper_driver",
    "controller_board": "controller_board",
    "limit_switch": "limit_switch",
    "screw_m3": "socket_head_screw",
    "screw_m5": "socket_head_screw",
    "tnut_m5": "tee_nut",
    "heatset_insert_m3": "heat_set_insert",
}

_INVENTORY_RELATIVE = (
    Path("components") / "printer_axis",
    Path("components") / "catalogue",
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def grounded_inventory_dirs(workspace: str | Path | None = None) -> tuple[Path, ...]:
    """Return existing grounded inventory directories (printer_axis + catalogue)."""

    roots: list[Path] = []
    if workspace is not None:
        base = Path(workspace)
        for relative in _INVENTORY_RELATIVE:
            candidate = base / relative
            if candidate.is_dir():
                roots.append(candidate)
    if roots:
        return tuple(roots)
    base = repository_root()
    return tuple(
        path for relative in _INVENTORY_RELATIVE if (path := base / relative).is_dir()
    )


def grounded_components_dir(workspace: str | Path | None = None) -> Path:
    """Primary inventory dir (printer_axis), kept for call-site compatibility."""

    dirs = grounded_inventory_dirs(workspace)
    for path in dirs:
        if path.name == "printer_axis":
            return path
    if dirs:
        return dirs[0]
    return repository_root() / "components" / "printer_axis"


def _record_path_for(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repository_root()))
    except ValueError:
        return f"components/{path.parent.name}/{path.name}"


@lru_cache(maxsize=8)
def load_grounded_components(
    root_key: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Load grounded component records from all inventory directories.

    ``root_key`` is a workspace path string, or None for the repository default.
    Separate inventory roots are joined; stem collisions prefer printer_axis.
    """

    directories = grounded_inventory_dirs(root_key)
    by_stem: dict[str, dict[str, Any]] = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            if path.name == "manifest.json":
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("kind") is None:
                continue
            if payload.get("status") not in {None, "real_component", "standard",
                                             "estimated", "missing"}:
                # Skip non-component JSON (pairings tables, manifests, etc.).
                if "schema_version" not in payload and "id" not in payload:
                    continue
            if "schema_version" not in payload and "geometry" not in payload:
                continue
            geometry = payload.get("geometry") or {}
            performance = payload.get("performance") or {}
            stem = path.stem
            # printer_axis wins on stem collision (loaded first in _INVENTORY_RELATIVE).
            if stem in by_stem:
                continue
            by_stem[stem] = {
                "component_id": payload.get("id") or stem,
                "stem": stem,
                "kind": payload.get("kind"),
                "manufacturer": payload.get("manufacturer"),
                "part_number": payload.get("part_number"),
                "status": payload.get("status"),
                "record_path": _record_path_for(path),
                "mass_kg": geometry.get("mass_kg"),
                "bounding_box_m": geometry.get("bounding_box_m"),
                "performance": performance,
                "interfaces": payload.get("interfaces") or [],
                "source_urls": payload.get("source_urls") or [],
                "models": payload.get("models") or {},
                "uncertainty": payload.get("uncertainty") or {},
                "provenance": payload.get("provenance") or {},
                "builders": list(
                    KIND_TO_BUILDERS.get(str(payload.get("kind")), ())
                ),
            }
    return tuple(by_stem[key] for key in sorted(by_stem))


def grounding_keys(builder: str) -> tuple[str, ...]:
    """Every name a grounding record may be filed under for this builder.

    Grounding is a property of the *family*, not of the row that placed it. A
    ``spec:extrusion_2020_300`` and the ``tslot_extrusion`` builder describe the
    same 2020 profile, so a designation verified against one is equally true of
    the other -- and requiring it to be written twice guarantees the two drift.

    So a spec-backed builder resolves to its own id, its archetype family, and
    the code builder it corresponds to. Grounding stays written once.
    """

    if not builder.startswith("spec:"):
        return (builder,)

    spec_id = builder[5:]
    keys = [builder, spec_id]
    try:
        from .partspec import specs

        spec = specs().get(spec_id)
    except Exception:
        spec = None
    if spec is not None:
        if spec.designation:
            keys.append(spec.designation)
        keys.append(spec.archetype)
        # The code builder this family corresponds to, where one exists, so
        # existing grounding records keep applying to the data-driven parts.
        equivalent = SPEC_FAMILY_BUILDERS.get(spec.archetype)
        if equivalent:
            keys.append(equivalent)
        for prefix, name in SPEC_ID_BUILDERS.items():
            if spec_id.startswith(prefix):
                keys.append(name)
    return tuple(dict.fromkeys(keys))


#: Archetype -> the hand-written builder that describes the same family.
SPEC_FAMILY_BUILDERS: dict[str, str] = {
    "grooved_ring": "ball_bearing",
    "polygon_prism": "hex_nut",
}

#: Spec-id prefix -> the code builder it corresponds to. More specific than the
#: archetype, because one archetype covers several families.
SPEC_ID_BUILDERS: dict[str, str] = {
    "extrusion_": "tslot_extrusion",
    "bearing_6": "ball_bearing",
    "screw_shcs_": "socket_head_screw",
    "screw_bhcs_": "button_head_screw",
    "screw_cs_": "countersunk_screw",
    "nut_hex_": "hex_nut",
    "nut_nyloc_": "nyloc_nut",
    "linear_bushing_": "linear_bushing",
    "rail_": "linear_rail",
    "gear_": "spur_gear",
    "pulley_gt2_": "gt2_pulley",
    "sprocket_": "chain_sprocket",
    "ballscrew_": "ball_screw",
    "ballnut_": "ball_screw_nut",
    "insert_": "heat_set_insert",
    "bushing_": "plain_bushing",
    "board_": "controller_board",
}


#: How far a grounded record's envelope may differ from the placed part and
#: still be the same item: 2 mm or 8%, whichever is larger. Loose enough to
#: absorb how a record rounds its overall size, far tighter than the gap
#: between adjacent sizes in any of these families.
ENVELOPE_TOLERANCE_M = 0.002
ENVELOPE_TOLERANCE_FRACTION = 0.08


#: Families sold as stock and cut to length. For these the run is not part of
#: the identity -- a 2020 profile is the same product at 300 mm as at 400 mm --
#: so only the section is compared. Getting this wrong in the other direction
#: would reject every extrusion whose record happens to list a different bar
#: length, which is nearly all of them.
#:
#: ``timing_belt`` belongs here for the same reason and was missing: open GT2
#: stock is sold by the metre, so a record for a 0.65 m cut was being offered
#: as the exact item for a 0.28 m belt.
CUT_TO_LENGTH = (
    "extrusion_", "rail_", "ballscrew_", "threaded_rod", "tslot_",
    "timing_belt",
)


def _cut_to_length(builder: str) -> bool:
    name = builder[5:] if builder.startswith("spec:") else builder
    return any(name.startswith(prefix) for prefix in CUT_TO_LENGTH)


def _same_size(
    record_box: Any,
    envelope_m: tuple[float, float, float],
    *,
    section_only: bool = False,
) -> bool:
    """Does a grounded record describe the size that was actually placed?

    Family resolution is what makes grounding reusable, and it is also what
    makes it dangerous: ``bearing_6001`` and ``bearing_625`` are both ball
    bearings, so a family match alone happily labelled a 12x28x8 bearing with
    the designation of a 5x16x5 one. A wrong part number is worse than no part
    number, because ``unsourced`` tells the truth and a mismatched SKU does
    not. Comparing envelopes is the cheap check that keeps family grounding
    honest -- sizes within a family differ by far more than this tolerance.
    """

    if not record_box or len(record_box) != 3:
        return False
    placed = sorted(float(v) for v in envelope_m)
    recorded = sorted(float(v) for v in record_box)
    if section_only:
        # Drop the long dimension from each: what identifies the product is its
        # cross-section, and the length is whatever it was cut to.
        placed, recorded = placed[:2], recorded[:2]
    for a, b in zip(placed, recorded, strict=True):
        allowed = max(ENVELOPE_TOLERANCE_M, ENVELOPE_TOLERANCE_FRACTION * max(a, b))
        if abs(a - b) > allowed:
            return False
    return True


def examples_for_builder(
    builder: str,
    *,
    workspace: str | Path | None = None,
    envelope_m: tuple[float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Real catalogue examples that map onto a placeable builder.

    ``envelope_m`` is the bounding box of the part actually placed. Supplying
    it restricts the answer to records of that size, which is what makes it
    safe to resolve grounding by family rather than by exact builder name.
    """

    key = str(Path(workspace).resolve()) if workspace is not None else None
    keys = grounding_keys(builder)
    wanted = set(keys)
    # Anything matched through the family fallback rather than the builder's
    # own name has to prove it is the right size.
    exact = {builder}
    out: list[dict[str, Any]] = []
    for item in load_grounded_components(key):
        matched = wanted.intersection(item["builders"])
        if not matched:
            continue
        cut_stock = False
        if envelope_m is not None and not matched.intersection(exact):
            if _same_size(item.get("bounding_box_m"), envelope_m):
                pass
            elif _cut_to_length(builder) and _same_size(
                item.get("bounding_box_m"), envelope_m, section_only=True
            ):
                # Same profile, different bar length. Kept, because the profile
                # is what identifies the product -- but flagged, or the BOM
                # reads "order HFS5-2020-400" against a 100 mm cut and someone
                # orders four times the material they need.
                cut_stock = True
            else:
                continue
        if not cut_stock and _cut_to_length(builder) and envelope_m is not None:
            # Even a record filed under this builder's own name is only stock
            # for it: a belt SKU is a 0.65 m cut, and the design wants 0.28 m.
            # Length cannot be part of the identity of something sold by the
            # metre, so the flag depends on the size, not on how the record was
            # matched.
            cut_stock = not _same_size(item.get("bounding_box_m"), envelope_m)
        if item["status"] != "real_component":
            # Printed / custom examples stay out of the buyable designation list.
            continue
        out.append(
            {
                "component_id": item["component_id"],
                "manufacturer": item["manufacturer"],
                "part_number": item["part_number"],
                "status": item["status"],
                "record_path": item["record_path"],
                "mass_kg": item["mass_kg"],
                "bounding_box_m": item["bounding_box_m"],
                # "exact" means this designation is the item. "profile" means
                # the section matches and the stock length does not, so it
                # identifies what to buy but not how much.
                "match": "profile" if cut_stock else "exact",
                "note": (
                    "same profile, supplied in a different stock length; cut "
                    "to size"
                    if cut_stock else
                    "buyable manufacturer designation from grounded inventory; "
                    "not a purchase, price, or availability claim"
                ),
            }
        )
    return out


def examples_for_bom_line(
    part_id: str,
    *,
    workspace: str | Path | None = None,
) -> list[dict[str, Any]]:
    stems = BOM_LINE_TO_COMPONENTS.get(part_id, ())
    if not stems:
        return []
    key = str(Path(workspace).resolve()) if workspace is not None else None
    wanted = set(stems)
    out: list[dict[str, Any]] = []
    for item in load_grounded_components(key):
        if item["stem"] not in wanted:
            continue
        out.append(
            {
                "component_id": item["component_id"],
                "manufacturer": item["manufacturer"],
                "part_number": item["part_number"],
                "status": item["status"],
                "record_path": item["record_path"],
                "mass_kg": item["mass_kg"],
                "bounding_box_m": item["bounding_box_m"],
                "catalogue_builders": item["builders"],
                "note": (
                    "matched from grounded inventory; designation only — "
                    "sourcing remains unsourced"
                ),
            }
        )
    return out


def grounded_inventory_summary(
    workspace: str | Path | None = None,
) -> dict[str, Any]:
    key = str(Path(workspace).resolve()) if workspace is not None else None
    records = load_grounded_components(key)
    by_builder: dict[str, int] = {}
    for item in records:
        for builder in item["builders"]:
            by_builder[builder] = by_builder.get(builder, 0) + 1
    return {
        "record_count": len(records),
        "mapped_to_builders": sum(1 for item in records if item["builders"]),
        "unmapped": [item["stem"] for item in records if not item["builders"]],
        "examples_by_builder": dict(sorted(by_builder.items())),
        "inventory_dirs": [str(path) for path in grounded_inventory_dirs(workspace)],
    }


__all__ = [
    "BOM_LINE_TO_BUILDER",
    "BOM_LINE_TO_COMPONENTS",
    "KIND_TO_BUILDERS",
    "examples_for_bom_line",
    "examples_for_builder",
    "grounded_components_dir",
    "grounded_inventory_dirs",
    "grounded_inventory_summary",
    "load_grounded_components",
    "repository_root",
]
