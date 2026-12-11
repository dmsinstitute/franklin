"""Curated aerial dyno pairings and build-package helpers.

Dyno rows never invent a silent pass: each row carries an explicit ``evidence``
label (``published`` or ``estimated``) and a ``basis`` string. Missing pairings
stay ``missing`` in sizing findings.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any

from .sourcing import shopping_list, shopping_list_markdown

_REPO = Path(__file__).resolve().parents[3]
_PAIRINGS_PATH = (
    _REPO / "components" / "catalogue" / "data" / "aerial_dyno_pairings.json"
)


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_dyno_pairings(path: Path | None = None) -> dict[str, Any]:
    target = path or _PAIRINGS_PATH
    if not target.is_file():
        return {
            "schema": "franklin.aerial.dyno_pairings.v1",
            "fidelity": "estimated",
            "physical_validation": False,
            "rows": [],
        }
    return json.loads(target.read_text(encoding="utf-8"))


@gated("aerial_build.find_dyno_row")
def find_dyno_row(
    *,
    motor_part_number: str,
    propeller_part_number: str,
    series_cells: int | None,
    esc_part_number: str | None = None,
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Return the first matching dyno row, or None if absent."""

    if series_cells is None:
        return None
    for row in load_dyno_pairings(path).get("rows") or []:
        if str(row.get("motor_part_number") or "") != motor_part_number:
            continue
        if str(row.get("propeller_part_number") or "") != propeller_part_number:
            continue
        if int(row.get("series_cells") or -1) != int(series_cells):
            continue
        esc = row.get("esc_part_number")
        if esc is not None and esc_part_number is not None and str(esc) != esc_part_number:
            continue
        return dict(row)
    return None


def frame_cut_list(
    *,
    rotor_count: int,
    motor_radius_m: float,
    arm_width_m: float,
    arm_height_m: float,
    centre_diameter_m: float,
    frame_mass_kg: float,
) -> dict[str, Any]:
    """Deterministic cut list for the parametric carbon frame concept."""

    from .catalogue import multirotor_frame_geometry

    # Derived once, in the same place the solids are, so the stock a shop buys
    # is the stock the drawing was projected from.
    geometry = multirotor_frame_geometry(
        rotor_count=rotor_count,
        motor_radius_m=motor_radius_m,
        arm_width_m=arm_width_m,
        arm_height_m=arm_height_m,
        centre_diameter_m=centre_diameter_m,
    )
    parts: list[dict[str, Any]] = [
        {
            "qty": int(geometry["deck_count"]),
            "name": "centre deck",
            "shape": "disk",
            "diameter_m": geometry["deck_diameter_m"],
            "thickness_m": geometry["deck_thickness_m"],
            "how": (
                "cut disk from carbon plate; for multirotors the arms are "
                "sandwiched between the two decks, so both share one drill pattern"
                if rotor_count != 1
                else (
                    "cut disk from carbon plate; single-prop central mast has no "
                    "arm spars — motor pad sits on the centre deck"
                )
            ),
        },
    ]
    # Single-prop central mast: omit zero-length arms; mast/pad only.
    if rotor_count == 1:
        parts.append(
            {
                "qty": 1,
                "name": "motor mount pad",
                "shape": "disk pad",
                "diameter_m": geometry["pad_diameter_m"],
                "thickness_m": geometry["pad_thickness_m"],
                "how": (
                    "central mast pad on the centre deck; match the motor "
                    "bolt pattern — no arm spar stock"
                ),
            }
        )
    else:
        parts.extend(
            [
                {
                    "qty": rotor_count,
                    "name": "arm spar",
                    "shape": "rectangular tube / plate spar",
                    "length_m": geometry["arm_length_m"],
                    "width_m": arm_width_m,
                    "height_m": arm_height_m,
                    "how": "cut to length; drill motor and ESC mount holes",
                },
                {
                    "qty": rotor_count,
                    "name": "motor mount pad",
                    "shape": "disk pad",
                    "diameter_m": geometry["pad_diameter_m"],
                    "thickness_m": geometry["pad_thickness_m"],
                    "how": (
                        "widened arm tip, flush with the spar; match the motor "
                        "bolt pattern"
                    ),
                },
            ]
        )
    return {
        "schema": "franklin.aerial.frame_cut_list.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "material": "carbon-fibre composite plate / tube stock",
        "mass_kg": frame_mass_kg,
        "mass_status": "estimated",
        "rotor_count": rotor_count,
        "parts": parts,
        "fasteners_note": (
            "motor bolts, arm root bolts, and battery strap hardware are not yet "
            "a grounded fastener BOM — select from the catalogue after pattern lock"
        ),
    }


def _fastener_bom_lines(assembly: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """ISO designation order lines from ``fastener_schedule`` — no vendor SKUs."""

    from .fasteners import fastener_schedule

    try:
        schedule = fastener_schedule(assembly)
    except Exception:  # noqa: BLE001 — empty schedule is honest
        return [], None
    lines: list[dict[str, Any]] = []
    for order in schedule.get("order_lines") or []:
        designation = str(order.get("designation") or "").strip()
        if not designation:
            continue
        lines.append(
            {
                "role": "fastener",
                "quantity": int(order.get("quantity") or 0),
                "resolution": "order",
                "part_number": designation,
                "manufacturer": "",
                "component_id": designation,
                "source_urls": [],
                "detail": {
                    "thread": order.get("thread"),
                    "property_class": order.get("property_class"),
                    "length_m": order.get("length_m"),
                    "head_style": order.get("head_style"),
                    "nuts": order.get("nuts"),
                    "washers": order.get("washers"),
                    "torque_nm": order.get("torque_nm"),
                    "torque_status": order.get("torque_status"),
                    "patterns": list(order.get("patterns") or []),
                    "note": (
                        "ISO / metric designation from fastener_schedule; "
                        "not a McMaster or MISUMI SKU"
                    ),
                },
            }
        )
    return lines, schedule


def aerial_bill_of_materials(report: Any, assembly: Any) -> dict[str, Any]:
    """Shop-facing BOM derived from the selected sizing report + assembly."""

    sel = report.selection
    count = report.requirement.rotor_count
    lines: list[dict[str, Any]] = []

    def add(
        *,
        role: str,
        qty: int,
        component: Any | None,
        fabricate: dict[str, Any] | None = None,
    ) -> None:
        if fabricate is not None:
            lines.append(
                {
                    "role": role,
                    "quantity": qty,
                    "resolution": "fabricate",
                    "part_number": fabricate.get("name"),
                    "manufacturer": "",
                    "component_id": fabricate.get("name"),
                    "source_urls": [],
                    "detail": fabricate,
                }
            )
            return
        assert component is not None
        lines.append(
            {
                "role": role,
                "quantity": qty,
                "resolution": "order",
                "part_number": component.part_number,
                "manufacturer": component.manufacturer,
                "component_id": component.component_id,
                "mass_kg_each": component.mass_kg,
                "source_urls": list(component.source_urls),
                "record_path": component.record_path,
            }
        )

    add(role="battery_pack", qty=1, component=sel.battery)
    add(role="brushless_motor", qty=count, component=sel.motor)
    add(role="electronic_speed_controller", qty=count, component=sel.esc)
    add(role="propeller", qty=count, component=sel.propeller)
    for role, attr in (
        ("flight_controller", "flight_controller"),
        ("radio_receiver", "radio_receiver"),
        ("gnss_module", "gnss_module"),
        ("power_module", "power_module"),
    ):
        item = getattr(sel, attr, None)
        if item is not None:
            add(role=role, qty=1, component=item)
    cuts = frame_cut_list(
        rotor_count=count,
        motor_radius_m=report.motor_radius_m,
        arm_width_m=report.assumptions.arm_width_m,
        arm_height_m=report.assumptions.arm_height_m,
        centre_diameter_m=report.assumptions.centre_plate_diameter_m,
        frame_mass_kg=report.mass.frame_kg,
    )
    fastener_lines, schedule = _fastener_bom_lines(assembly)
    if schedule is not None and fastener_lines:
        cuts["fasteners_note"] = (
            f"{len(fastener_lines)} ISO fastener designation(s) merged from "
            "fastener_schedule into the BOM (order resolution); not vendor SKUs"
        )
    lines.append(
        {
            "role": "frame",
            "quantity": 1,
            "resolution": "fabricate",
            "part_number": "parametric_multirotor_frame",
            "manufacturer": "",
            "component_id": "parametric_multirotor_frame",
            "source_urls": [],
            "detail": cuts,
        }
    )
    lines.extend(fastener_lines)
    if report.requirement.payload_kg > 0:
        lines.append(
            {
                "role": "payload",
                "quantity": 1,
                "resolution": "provided_by_operator",
                "part_number": "operator payload",
                "manufacturer": "",
                "mass_kg_each": report.requirement.payload_kg,
                "detail": "geometry and interfaces not selected by Franklin",
            }
        )

    shop = shopping_list(assembly)
    complete = all(line["resolution"] in {"order", "fabricate", "provided_by_operator"} for line in lines)
    avionics_complete = all(
        getattr(sel, name, None) is not None
        for name in ("flight_controller", "radio_receiver", "gnss_module", "power_module")
    )
    from .aerial import aerial_harness_endpoints

    aerial = assembly.parameter_records.get("aerial", {})
    payload = {
        "schema": "franklin.aerial.bom.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "qualification": report.qualification,
        "build_ready": bool(report.passed and avionics_complete and complete and aerial.get("build_ready")),
        "open_terminals": aerial.get("open_terminals", []),
        "harness_endpoints": aerial_harness_endpoints(assembly),
        "harness_endpoint_basis": "Solved catalog port locations. Connector geometry and cable routes are unverified.",
        "build_blockers": aerial.get("build_blockers", []),
        "harness_geometry_status": aerial.get("harness_geometry_status", "missing"),
        "airworthiness": "not_assessed",
        "takeoff_mass_kg": report.mass.takeoff_mass_kg,
        "lines": lines,
        "fastener_schedule_sha256": (schedule or {}).get("artifact_sha256"),
        "shopping_list": shop,
        "disclaimer": (
            "This package is a preliminary shop BOM for a benign civilian multirotor. "
            "It is not an airworthiness certificate, flight-test approval, or "
            "authorization to operate. Firmware, regulatory, and fault-tolerance "
            "evidence remain out of scope. Fastener lines are ISO designations "
            "from the schedule, not invented vendor SKUs."
        ),
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    return payload


@gated("aerial_build.write_aerial_build_package")
def write_aerial_build_package(
    report: Any,
    assembly: Any,
    output_dir: Path,
    *,
    wind: dict[str, Any] | None = None,
    flight: dict[str, Any] | None = None,
    interference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write BOM, cut list, shopping list, and hashed manifest under output_dir."""

    output_dir.mkdir(parents=True, exist_ok=True)
    bom = aerial_bill_of_materials(report, assembly)
    cuts = frame_cut_list(
        rotor_count=report.requirement.rotor_count,
        motor_radius_m=report.motor_radius_m,
        arm_width_m=report.assumptions.arm_width_m,
        arm_height_m=report.assumptions.arm_height_m,
        centre_diameter_m=report.assumptions.centre_plate_diameter_m,
        frame_mass_kg=report.mass.frame_kg,
    )
    # Keep cut-list fasteners_note aligned with BOM when schedule populated.
    if any(line.get("role") == "fastener" for line in bom.get("lines") or []):
        fastener_count = sum(
            1 for line in bom["lines"] if line.get("role") == "fastener"
        )
        cuts["fasteners_note"] = (
            f"{fastener_count} ISO fastener designation(s) listed in "
            "bill_of_materials.json from fastener_schedule; not vendor SKUs"
        )
    shop_md = shopping_list_markdown(assembly)
    files: dict[str, bytes] = {
        "bill_of_materials.json": (
            json.dumps(bom, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8"),
        "frame_cut_list.json": (
            json.dumps(cuts, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8"),
        "shopping_list.md": (shop_md + "\n").encode("utf-8"),
        "sizing_report.json": (
            json.dumps(report.as_dict(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8"),
        "assembly.json": (
            json.dumps(assembly.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=True)
            + "\n"
        ).encode("utf-8"),
        "README.md": (
            "# Aerial build package\n\n"
            f"Qualification: **{report.qualification}**\n\n"
            f"Build-ready BOM: **{bom['build_ready']}**\n\n"
            "## ORDER vs FABRICATE\n\n"
            "- **ORDER**: catalogue powertrain/avionics and ISO fastener "
            "designations (no prices or checkout).\n"
            "- **FABRICATE / PRINT**: parametric frame cut list / custom STL "
            "(central-mast single-prop omits zero-length arms).\n\n"
            f"{bom['disclaimer']}\n"
        ).encode("utf-8"),
    }
    if wind is not None:
        files["wind_tunnel.json"] = (
            json.dumps(wind, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8")
    if flight is not None:
        files["flight_simulation.json"] = (
            json.dumps(flight, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8")
    if interference is not None:
        files["assembly_interference.json"] = (
            json.dumps(interference, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8")

    written: list[str] = []
    hashes: dict[str, str] = {}
    for name, content in sorted(files.items()):
        path = output_dir / name
        path.write_bytes(content)
        written.append(str(path))
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = {
        "schema": "franklin.aerial.build_package.v1",
        "files": hashes,
        "build_ready": bom["build_ready"],
        "qualification": report.qualification,
        "artifact_sha256": _sha256(hashes),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    written.append(str(manifest_path))
    return {
        "output_dir": str(output_dir.resolve()),
        "written_files": written,
        "manifest": manifest,
        "bom": bom,
    }


__all__ = [
    "aerial_bill_of_materials",
    "find_dyno_row",
    "frame_cut_list",
    "load_dyno_pairings",
    "write_aerial_build_package",
]
