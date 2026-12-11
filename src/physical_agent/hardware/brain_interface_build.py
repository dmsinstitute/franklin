"""Author wearable non-invasive brain-interface layouts and compile them.

The catalogue in ``brain_interface`` is a physics library: coupling floors,
safety class, cost order of magnitude. This module searches layout variables
(channel count, montage, hoop geometry, hybrid sites), scores the resulting
**designs**, and compiles the winner into a headset assembly.

It does not invent millimetre spike imaging through skull, does not fuse
channels, and does not set ``physical_validation``. Hypothesized couplings
keep performance ``missing`` and cannot win the rank.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
import random
from typing import Any

from .assembly import Assembly
from .brain_interface import (
    MISSING,
    BrainInterfaceBrief,
    BrainInterfaceReport,
    ChannelScore,
    InterfaceCandidate,
    ModalityRecord,
    OUT_OF_SCOPE_INVASIVE,
    Refusal,
    _BIO_OK,
    _SAFETY_SCORE,
    _pareto,
    _passes_constraints,
    _score_set,
    _sha256,
    catalogue_sha256,
    modality_catalogue,
)
from .catalogue import CatalogPart, Port
from .solids import Solid, Transform

HEAD_RADIUS_M = 0.095
HOOP_SEGMENTS = 12
SHELL_COLOR = "#2C333C"
PACK_COLOR = "#1A1D22"
HEAD_COLOR = "#E6C7A8"
NYLON = "nylon 12"
GOLD = "#D4A017"
OPTICAL_SRC = "#9B2335"
OPTICAL_DET = "#3D5A80"
OPM_COLOR = "#5B8C5A"
ACOUSTIC_COLOR = "#6B5B95"

_NOT_AUTHORED = frozenset({"fmri_bold", "squid_meg"})

_FALSIFY = {
    "walkaround_opm": (
        "Record a known current-dipole phantom at neural amplitudes in an "
        "unshielded room. Ambient-field rejection stays missing until that "
        "measurement exists."
    ),
    "acousto_electric": (
        "Tag a known resistivity dipole through a skull phantom at diagnostic "
        "mechanical index. Through-skull spatial residual stays missing."
    ),
    "rf_scattering_encephalography": (
        "SAR-bounded microwave scattering through a skull phantom. A neural "
        "measurand stays missing; do not score millimetres."
    ),
}

_REF_CHANNELS = {
    "eeg": 32,
    "nirs": 16,
    "meg": 32,
    "ultrasound": 4,
    "mri": 1,
    "hypothesized": 32,
    "stimulation": 1,
}


def _radial_euler(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Map part +Z onto the vector (x, y, z). Intrinsic Y then Z."""

    r = math.hypot(x, y, z)
    if r <= 1e-12:
        return (0.0, 0.0, 0.0)
    theta = math.acos(max(-1.0, min(1.0, z / r)))
    phi = math.atan2(y, x)
    return (0.0, theta, phi)


def _fibonacci_cap(count: int, radius_m: float, *, min_z: float) -> list[tuple[float, float, float]]:
    """Upper-cap points. Builds a dense sphere first, then keeps z >= min_z."""

    if count <= 0:
        return []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    n = max(count * 8, 64)
    kept: list[tuple[float, float, float]] = []
    for index in range(n):
        z_unit = 1.0 - (2.0 * index) / max(n - 1, 1)
        z = radius_m * z_unit
        if z < min_z:
            continue
        theta = golden * index
        ring = math.sqrt(max(0.0, 1.0 - z_unit * z_unit)) * radius_m
        kept.append((ring * math.cos(theta), ring * math.sin(theta), z))
    if len(kept) >= count:
        return kept
    extra = count - len(kept)
    for index in range(extra):
        frac = (index + 0.5) / extra
        az = 2.0 * math.pi * frac
        el = 0.35 * math.pi * (0.15 + 0.7 * frac)
        kept.append(
            (
                radius_m * math.sin(el) * math.cos(az),
                radius_m * math.sin(el) * math.sin(az),
                radius_m * math.cos(el),
            )
        )
    return kept


def _select_sites(
    layout: str,
    count: int,
    radius_m: float,
) -> list[tuple[float, float, float]]:
    min_z = -0.20 * HEAD_RADIUS_M
    cloud = _fibonacci_cap(max(count * 4, 32), radius_m, min_z=min_z)
    if layout == "halo_band":
        band = [p for p in cloud if abs(p[2]) <= 0.35 * HEAD_RADIUS_M]
        pool = band or cloud
    elif layout == "motor_strip":
        strip = [
            p
            for p in cloud
            if abs(p[0]) <= 0.45 * HEAD_RADIUS_M and p[2] >= 0.0
        ]
        pool = strip or cloud
    elif layout == "dense_frontal":
        pool = sorted(cloud, key=lambda p: (-p[0], -p[2]))
    elif layout == "visor_optical":
        front = [p for p in cloud if p[0] > 0.15 * HEAD_RADIUS_M and p[2] > 0.0]
        pool = front or cloud
    else:
        pool = cloud
    if len(pool) >= count:
        step = max(1, len(pool) // count)
        picked = pool[::step][:count]
        if len(picked) < count:
            picked = pool[:count]
        return picked
    return cloud[:count] if len(cloud) >= count else _fibonacci_cap(count, radius_m, min_z=min_z)[:count]


def _mean_spacing_m(points: list[tuple[float, float, float]]) -> float:
    if len(points) < 2:
        return 2.0 * math.pi * HEAD_RADIUS_M
    nearest: list[float] = []
    for index, point in enumerate(points):
        best = min(
            math.dist(point, other)
            for j, other in enumerate(points)
            if j != index
        )
        nearest.append(best)
    return sum(nearest) / len(nearest)


def _layouts_for(family: str) -> tuple[str, ...]:
    if family == "eeg":
        return ("halo_band", "cap_cage", "motor_strip", "dense_frontal")
    if family == "nirs":
        return ("visor_optical", "cap_cage")
    if family == "ultrasound":
        return ("halo_band",)
    if family == "meg":
        return ("cap_cage",)
    if family == "hypothesized":
        return ("cap_cage", "visor_optical")
    return ("cap_cage",)


def _counts_for(family: str, layout: str, rng: random.Random) -> tuple[int, ...]:
    dense = rng.randrange(2) == 1
    if family == "eeg":
        if layout == "halo_band":
            return (8, 16)
        if layout == "motor_strip":
            return (16, 24)
        return (16, 32, 64) if dense else (16, 32)
    if family == "nirs":
        if layout == "visor_optical":
            return (8, 16)
        return (16, 32)
    if family == "ultrasound":
        return (2, 4, 8)
    if family == "meg":
        return (16, 32)
    return (16, 32)


def _scaled_cost_usd(modality: ModalityRecord, channels: int, *, shared_pack: bool) -> float:
    assert modality.cost_usd is not None
    typical = modality.cost_usd.typical
    ref = float(_REF_CHANNELS.get(modality.family, 32))
    electronics = 0.40 * typical
    per = 0.60 * typical / ref
    shell = 90.0
    pack = 0.0 if shared_pack else electronics
    return pack + per * float(channels) + shell


def _effective_spatial_m(physics_floor_m: float, spacing_m: float) -> float:
    """Layout Nyquist cannot beat the coupling floor through intact skull."""

    return max(float(physics_floor_m), float(spacing_m))


def _palettes(brief: BrainInterfaceBrief) -> tuple[list[ModalityRecord], list[Refusal], list[dict[str, Any]]]:
    refused = [Refusal.model_validate(item) for item in OUT_OF_SCOPE_INVASIVE]
    usable: list[ModalityRecord] = []
    hypothesized: list[dict[str, Any]] = []
    for item in modality_catalogue():
        if item.id in _NOT_AUTHORED:
            refused.append(
                Refusal(
                    id=item.id,
                    reason="not_a_wearable_machine",
                    detail=(
                        "Scanners and shielded-room cryostats are catalogue "
                        "physics, not a headset Franklin can author."
                    ),
                )
            )
            continue
        if item.status == "hypothesized":
            hypothesized.append(item.as_dict())
            continue
        hit = _passes_constraints(item, brief)
        if hit is not None:
            refused.append(hit)
            continue
        usable.append(item)
    return usable, refused, hypothesized


def _from_layout(
    *,
    modality: ModalityRecord,
    layout: str,
    channels: int,
    sites: list[tuple[float, float, float]],
    strap_width_m: float,
    extra_ids: tuple[str, ...] = (),
    extra_modalities: tuple[ModalityRecord, ...] = (),
    shared_pack: bool = False,
) -> InterfaceCandidate:
    assert modality.spatial_resolution_m is not None
    assert modality.temporal_resolution_s is not None
    spacing = _mean_spacing_m(sites)
    physics = modality.spatial_resolution_m.typical
    spatial = _effective_spatial_m(physics, spacing)
    cost = _scaled_cost_usd(modality, channels, shared_pack=shared_pack)
    temporal = modality.temporal_resolution_s.typical
    safety = modality.safety_class
    bio = modality.biocompatibility
    measurands = (modality.measurand,)
    names = [modality.name]
    ids = (modality.id,) + extra_ids
    notes = (
        f"Authored {layout.replace('_', ' ')} with {channels} sites. "
        f"Coupling floor {physics:.3f} m; layout spacing {spacing:.3f} m; "
        "effective spatial is max(floor, spacing). Not a thought decoder."
    )
    missing = list(modality.missing)
    complementary = False
    if extra_modalities:
        complementary = True
        for other in extra_modalities:
            assert other.spatial_resolution_m is not None
            assert other.temporal_resolution_s is not None
            other_sites = max(1, len(sites) // 4)
            cost += _scaled_cost_usd(other, other_sites, shared_pack=True)
            spatial = min(
                spatial,
                _effective_spatial_m(other.spatial_resolution_m.typical, spacing),
            )
            temporal = min(temporal, other.temporal_resolution_s.typical)
            if _SAFETY_SCORE[other.safety_class] < _SAFETY_SCORE[safety]:
                safety = other.safety_class
            if _BIO_OK[other.biocompatibility] < _BIO_OK[bio]:
                bio = other.biocompatibility
            measurands = measurands + (other.measurand,)
            names.append(other.name)
            missing.append("fusion_inverse_operator")
        notes = (
            f"Authored hybrid {layout.replace('_', ' ')}: "
            + " + ".join(names)
            + f". {channels} primary sites. Complementary instruments, not a "
            "fused inverse. A joint source map stays missing."
        )
    envelope = (0.24 * 0.22 * 0.26) * (1.0 + 0.002 * channels)
    payload = {
        "layout": layout,
        "channels": channels,
        "modality_ids": list(ids),
        "strap_width_m": strap_width_m,
        "sites": [[round(c, 5) for c in p] for p in sites],
    }
    digest = _sha256(payload)
    ident = f"nibi_{layout}_{'_'.join(ids)}_{channels}_{digest[:10]}"
    return InterfaceCandidate(
        id=ident,
        name=f"{' + '.join(names)} · {layout.replace('_', ' ')} · {channels} ch",
        modality_ids=ids,
        complementary_not_fused=complementary,
        wearable=True,
        spatial_resolution_m=spatial,
        temporal_resolution_s=temporal,
        cost_usd=cost,
        envelope_m3=envelope,
        safety_class=safety,
        biocompatibility=bio,
        measurands=measurands,
        scores=ChannelScore(),
        notes=notes,
        missing=tuple(dict.fromkeys(missing)),
        layout=layout,
        channel_count=channels,
        sensor_spacing_m=spacing,
        physics_floor_m=physics,
        authored=True,
        architecture_sha256=digest,
        strap_width_m=strap_width_m,
        sites=tuple((float(a), float(b), float(c)) for a, b, c in sites),
    )


def _hypothesized_authored(
    row: dict[str, Any],
    *,
    strap_width_m: float,
) -> InterfaceCandidate:
    layout = "cap_cage"
    channels = 32
    sites = _select_sites(layout, channels, HEAD_RADIUS_M + 0.016)
    digest_src = {
        "id": row["id"],
        "layout": layout,
        "channels": channels,
        "strap_width_m": strap_width_m,
        "status": "hypothesized",
    }
    digest = _sha256(digest_src)
    ident = f"nibi_hyp_{row['id']}_{digest[:10]}"
    test = _FALSIFY.get(row["id"], "Name a measurement that could falsify the coupling.")
    return InterfaceCandidate(
        id=ident,
        name=f"{row['name']} · authored cap (unscored)",
        modality_ids=(row["id"],),
        wearable=bool(row.get("wearable")),
        spatial_resolution_m=None,
        temporal_resolution_s=None,
        cost_usd=None,
        envelope_m3=None,
        safety_class=row.get("safety_class") or "unknown",
        biocompatibility=row.get("biocompatibility") or "unknown",
        measurands=(row.get("measurand") or "unknown",),
        scores=ChannelScore(),
        notes=(
            f"Authored layout over a hypothesized coupling. {row.get('notes', '')} "
            f"Minimum falsification test: {test}"
        ),
        missing=tuple(row.get("missing") or ())
        + ("spatial_resolution_m", "temporal_resolution_s", "cost_usd"),
        layout=layout,
        channel_count=channels,
        authored=True,
        architecture_sha256=digest,
        strap_width_m=strap_width_m,
        sites=tuple(sites),
        falsification_test=test,
    )


def generate_architectures(brief: BrainInterfaceBrief) -> tuple[
    list[InterfaceCandidate],
    list[InterfaceCandidate],
    list[Refusal],
    list[dict[str, Any]],
]:
    """Search layout × coupling. Hypothesized rows are authored but unscored."""

    rng = random.Random(int(brief.seed))
    strap = 0.012 + 0.002 * (int(brief.seed) % 5)
    usable, refused, hypothesized_rows = _palettes(brief)
    scored: list[InterfaceCandidate] = []
    hypo_authored: list[InterfaceCandidate] = []
    sensor_radius = HEAD_RADIUS_M + 0.016

    for modality in usable:
        for layout in _layouts_for(modality.family):
            for channels in _counts_for(modality.family, layout, rng):
                sites = _select_sites(layout, channels, sensor_radius)
                candidate = _from_layout(
                    modality=modality,
                    layout=layout,
                    channels=channels,
                    sites=sites,
                    strap_width_m=strap,
                )
                if brief.max_cost_usd is not None and candidate.cost_usd > brief.max_cost_usd:
                    refused.append(
                        Refusal(
                            id=candidate.id,
                            reason="over_cost",
                            detail=f"authored typical {candidate.cost_usd:.0f} USD",
                        )
                    )
                    continue
                if (
                    brief.max_envelope_m3 is not None
                    and candidate.envelope_m3 is not None
                    and candidate.envelope_m3 > brief.max_envelope_m3
                ):
                    refused.append(
                        Refusal(
                            id=candidate.id,
                            reason="over_envelope",
                            detail=f"authored {candidate.envelope_m3:.4f} m3",
                        )
                    )
                    continue
                scored.append(candidate)

    if brief.allow_hybrids:
        by_family: dict[str, list[ModalityRecord]] = {}
        for item in usable:
            by_family.setdefault(item.family, []).append(item)
        eegs = by_family.get("eeg") or []
        nirs = by_family.get("nirs") or []
        vascular = by_family.get("ultrasound") or []
        pairs: list[tuple[ModalityRecord, ModalityRecord, str, int]] = []
        if eegs and nirs:
            pairs.append((eegs[0], nirs[0], "cap_cage", 24))
            pairs.append((eegs[0], nirs[0], "dense_frontal", 16))
        if eegs and vascular:
            pairs.append((eegs[0], vascular[0], "halo_band", 12))
        for left, right, layout, channels in pairs:
            sites = _select_sites(layout, channels, sensor_radius)
            hybrid = _from_layout(
                modality=left,
                layout=layout,
                channels=channels,
                sites=sites,
                strap_width_m=strap,
                extra_ids=(right.id,),
                extra_modalities=(right,),
            )
            if brief.max_cost_usd is not None and hybrid.cost_usd > brief.max_cost_usd:
                refused.append(
                    Refusal(
                        id=hybrid.id,
                        reason="over_cost",
                        detail=f"hybrid authored {hybrid.cost_usd:.0f} USD",
                    )
                )
                continue
            scored.append(hybrid)

    for row in hypothesized_rows:
        if brief.wearable_required and not row.get("wearable"):
            continue
        hypo_authored.append(_hypothesized_authored(row, strap_width_m=strap))

    return scored, hypo_authored, refused, hypothesized_rows


def _hoop_boxes(
    *,
    axis: str,
    radius_m: float,
    thickness_m: float,
    width_m: float,
    color_hex: str,
    material: str,
) -> list[Solid]:
    solids: list[Solid] = []
    arc = 2.0 * math.pi * radius_m / HOOP_SEGMENTS * 1.10
    for index in range(HOOP_SEGMENTS):
        angle = 2.0 * math.pi * index / HOOP_SEGMENTS
        if axis == "z":
            x, y, z = radius_m * math.cos(angle), radius_m * math.sin(angle), 0.02
            rot = (0.0, 0.0, angle)
            size = (thickness_m, arc, width_m)
            if z < -0.03:
                continue
        elif axis == "y":
            x, y, z = radius_m * math.sin(angle), 0.0, radius_m * math.cos(angle)
            if z < -0.02:
                continue
            rot = (0.0, angle, 0.0)
            size = (arc, width_m, thickness_m)
        else:
            x, y, z = 0.0, radius_m * math.sin(angle), radius_m * math.cos(angle)
            if z < -0.02:
                continue
            rot = (angle, 0.0, 0.0)
            size = (width_m, arc, thickness_m)
        solids.append(
            Solid(
                shape="box",
                size_m=size,
                transform=Transform(
                    position_m=(x, y, z),
                    rotation_euler_xyz_rad=rot,
                ),
                color_hex=color_hex,
                material=material,
            )
        )
    return solids


def _shell_part(candidate: InterfaceCandidate) -> CatalogPart:
    radius = HEAD_RADIUS_M + 0.008
    width = float(candidate.strap_width_m or 0.014)
    thickness = 0.006
    layout = candidate.layout or "cap_cage"
    solids: list[Solid] = []
    axes = ("z",) if layout == "halo_band" else ("z", "y", "x")
    if layout == "visor_optical":
        axes = ("z", "y")
    for axis in axes:
        solids.extend(
            _hoop_boxes(
                axis=axis,
                radius_m=radius,
                thickness_m=thickness,
                width_m=width,
                color_hex=SHELL_COLOR,
                material=NYLON,
            )
        )
    if layout in {"visor_optical", "dense_frontal"}:
        solids.append(
            Solid(
                shape="box",
                size_m=(0.018, 0.11, 0.035),
                transform=Transform(
                    position_m=(HEAD_RADIUS_M + 0.018, 0.0, 0.03)
                ),
                color_hex=SHELL_COLOR,
                material=NYLON,
            )
        )
    ports = [
        Port(
            id="origin",
            kind="face",
            transform=Transform(),
            parameters={"role": "headset_origin"},
        ),
        Port(
            id="nape",
            kind="face",
            transform=Transform(
                position_m=(-(HEAD_RADIUS_M + 0.010), 0.0, -0.015),
                rotation_euler_xyz_rad=(0.0, -math.pi / 2.0, 0.0),
            ),
            parameters={"role": "electronics_pack"},
        ),
    ]
    for index, site in enumerate(candidate.sites):
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=0.009,
                height_m=0.005,
                segments=8,
                transform=Transform(
                    position_m=site,
                    rotation_euler_xyz_rad=_radial_euler(*site),
                ),
                color_hex=SHELL_COLOR,
                material=NYLON,
            )
        )
        ports.append(
            Port(
                id=f"sensor_{index:02d}",
                kind="face",
                transform=Transform(
                    position_m=site,
                    rotation_euler_xyz_rad=_radial_euler(*site),
                ),
                parameters={"role": "sensor_site", "index": index},
            )
        )
    return CatalogPart(
        id=f"headset_shell_{candidate.architecture_sha256[:12]}",
        name="Printed headset cage",
        category="printed",
        standard="authored wearable shell; not a certified headset",
        material=NYLON,
        solids=solids,
        ports=ports,
        mass_kg=0.22 + 0.0015 * float(candidate.channel_count),
        parameters={
            "builder": "generated_brain_interface_shell",
            "procurement": "fabricate",
            "fabrication": "FFF print the hoop cage; fit sensors at named ports",
            "geometry_status": "constructive_shell",
            "layout": layout,
            "architecture_sha256": candidate.architecture_sha256,
        },
    )


def _sensor_color(measurand: str, index: int) -> str:
    if measurand == "hemoglobin_absorption":
        return OPTICAL_SRC if index % 2 == 0 else OPTICAL_DET
    if measurand == "scalp_magnetic_field":
        return OPM_COLOR
    if measurand == "cerebral_blood_flow":
        return ACOUSTIC_COLOR
    if measurand == "unknown":
        return "#6E6A62"
    return GOLD


def _sensor_part(candidate: InterfaceCandidate, index: int) -> CatalogPart:
    measurand = candidate.measurands[0] if candidate.measurands else "unknown"
    if candidate.complementary_not_fused and index >= (candidate.channel_count * 3) // 4:
        measurand = candidate.measurands[-1] if candidate.measurands else measurand
    color = _sensor_color(measurand, index)
    height = 0.010 if measurand != "scalp_magnetic_field" else 0.016
    radius = 0.007 if measurand != "hemoglobin_absorption" else 0.006
    return CatalogPart(
        id=f"sensor_{candidate.architecture_sha256[:8]}_{index:02d}",
        name=f"Wearable {measurand} site {index:02d}",
        category="printed",
        standard="authored sensor puck; coupling performance is declared, not measured",
        material="ABS",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=radius,
                height_m=height,
                segments=10,
                transform=Transform(position_m=(0.0, 0.0, height / 2.0)),
                color_hex=color,
                material="ABS",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=Transform(
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                parameters={"role": "skinward_face"},
            )
        ],
        mass_kg=0.006 if measurand != "scalp_magnetic_field" else 0.012,
        parameters={
            "builder": "generated_brain_interface_sensor",
            "procurement": "fabricate",
            "fabrication": "print housing; bond declared transducer; not a medical electrode SKU",
            "measurand": measurand,
            "geometry_status": "constructive_shell",
        },
    )


def _pack_part(candidate: InterfaceCandidate) -> CatalogPart:
    return CatalogPart(
        id=f"nape_pack_{candidate.architecture_sha256[:12]}",
        name="Nape electronics pack",
        category="printed",
        standard="authored enclosure; no pin map, no IEC 60601",
        material="ABS",
        solids=[
            Solid(
                shape="box",
                size_m=(0.038, 0.072, 0.048),
                transform=Transform(position_m=(0.0, 0.0, 0.024)),
                color_hex=PACK_COLOR,
                material="ABS",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=Transform(),
                parameters={"role": "nape_mount"},
            )
        ],
        mass_kg=0.18,
        parameters={
            "builder": "generated_brain_interface_pack",
            "procurement": "fabricate",
            "fabrication": "print enclosure; board and battery selection stay missing",
            "geometry_status": "constructive_shell",
            "pin_map_status": "missing",
        },
    )


def _head_reference() -> CatalogPart:
    return CatalogPart(
        id="cranial_envelope_reference",
        name="Cranial envelope (layout reference, not a part)",
        category="environment",
        standard="declared adult cranial radius 95 mm; not anatomy, not a BOM line",
        material="unspecified",
        solids=[
            Solid(
                shape="sphere",
                radius_m=HEAD_RADIUS_M,
                segments=20,
                color_hex=HEAD_COLOR,
                material="unspecified",
                collides=False,
            )
        ],
        mass_kg=0.0,
        parameters={
            "builder": "cranial_envelope_reference",
            "procurement": "not_applicable",
            "bom_exclude": True,
            "geometry_status": "layout_reference",
        },
    )


@gated("physical_agent.hardware.brain_interface_build.build_brain_interface_assembly")
def build_brain_interface_assembly(candidate: InterfaceCandidate) -> Assembly:
    """Compile one authored layout into a connected headset.

    Environment cranial envelope is a second world anchor so the cage reads as
    worn, not as a pile. It is not a catalogue part and not a BOM line.
    """

    if not candidate.authored or not candidate.sites:
        raise ValueError("build_brain_interface_assembly needs an authored layout with sites")
    shell = _shell_part(candidate)
    pack = _pack_part(candidate)
    head = _head_reference()
    assembly = Assembly(
        id=f"nibi_{candidate.architecture_sha256[:16]}",
        name=candidate.name,
        description=(
            "Authored non-invasive wearable. Coupling figures are declared "
            "order-of-magnitude floors, not measurements. Not ISO 10993, not "
            "a decoder, physical_validation false."
        ),
        free_standing=True,
    )
    # Head centre at z = R so the envelope sits on the table, not through it.
    lift = HEAD_RADIUS_M
    assembly.add(
        "head_reference",
        head,
        world_transform=Transform(position_m=(0.0, 0.0, lift)),
    )
    assembly.add(
        "headset_shell",
        shell,
        world_transform=Transform(position_m=(0.0, 0.0, lift)),
    )
    assembly.add("nape_pack", pack)
    assembly.mate("nape_pack", "mount", "headset_shell", "nape")
    for index in range(len(candidate.sites)):
        iid = f"sensor_{index:02d}"
        assembly.add(iid, _sensor_part(candidate, index))
        assembly.mate(iid, "mount", "headset_shell", f"sensor_{index:02d}")
    assembly.parameter_records = {
        "brain_interface": {
            "candidate_id": candidate.id,
            "architecture_sha256": candidate.architecture_sha256,
            "layout": candidate.layout,
            "channel_count": candidate.channel_count,
            "modality_ids": list(candidate.modality_ids),
            "physical_validation": False,
            "fidelity": "authored_wearable_layout_declared_coupling",
        }
    }
    if candidate.envelope_m3 is not None:
        from .requirements import Requirement

        assembly.requirement_records = [
            Requirement(
                id="nibi_mass_wearable",
                kind="mass_max_kg",
                value=2.5,
                note="wearable headset mass cap; estimated from solids",
            ).as_dict(),
            Requirement(
                id="nibi_envelope_wearable",
                kind="envelope_max_m",
                value=0.40,
                note="backpack-scale AABB span; not a medical envelope claim",
            ).as_dict(),
        ]
    assembly.solve()
    return assembly


def assembly_summary(assembly: Assembly) -> dict[str, Any]:
    low, high = assembly.mesh().bounds()
    wearable = [
        item.instance_id
        for item in assembly.instances
        if item.part.category != "environment"
    ]
    sensors = [iid for iid in wearable if iid.startswith("sensor_")]
    return {
        "assembly_id": assembly.id,
        "name": assembly.name,
        "instance_ids": [item.instance_id for item in assembly.instances],
        "wearable_instance_ids": wearable,
        "sensor_count": len(sensors),
        "mate_count": len(assembly.mates),
        "bounds_m": {"minimum": list(low), "maximum": list(high)},
        "size_m": [round(high[i] - low[i], 4) for i in range(3)],
        "interface_checks": {
            "passed": all(item.passed for item in assembly.check_interfaces()),
        },
        "physical_validation": False,
    }


@gated("physical_agent.hardware.brain_interface_build.author_brain_interfaces")
def author_brain_interfaces(
    brief: BrainInterfaceBrief | dict[str, Any] | None = None,
) -> BrainInterfaceReport:
    """Generate layouts, rank the ones with declared coupling, compile the winner."""

    spec = (
        BrainInterfaceBrief()
        if brief is None
        else brief
        if isinstance(brief, BrainInterfaceBrief)
        else BrainInterfaceBrief.model_validate(brief)
    )
    scored, hypo_authored, refused, hypothesized_rows = generate_architectures(spec)
    _score_set(scored, spec)
    front = _pareto(scored)
    ranked = sorted(
        [item for item in scored if item.scores.weighted is not None],
        key=lambda item: (-float(item.scores.weighted), item.id),
    )
    for index, item in enumerate(ranked, start=1):
        item.rank = index
        item.pareto = item.id in front
    for item in scored:
        if item.scores.weighted is None:
            item.pareto = False
            item.rank = None

    recommendation = None
    if ranked:
        pareto_ranked = [item for item in ranked if item.pareto] or ranked
        pick = pareto_ranked[int(spec.seed) % len(pareto_ranked)]
        recommendation = pick.id

    assembly_payload: dict[str, Any] | None = None
    if spec.compile_assembly and recommendation is not None:
        winner = next(item for item in scored if item.id == recommendation)
        built = build_brain_interface_assembly(winner)
        assembly_payload = assembly_summary(built)
        assembly_payload["architecture_sha256"] = winner.architecture_sha256

    report = BrainInterfaceReport(
        brief=spec.model_dump(mode="json"),
        catalogue_sha256=catalogue_sha256(),
        hypothesized=hypothesized_rows,
        hypothesized_authored=[item.model_dump(mode="json") for item in hypo_authored],
        refused=refused,
        feasible=scored,
        ranked=[item.id for item in ranked],
        pareto_ids=sorted(front),
        recommendation_id=recommendation,
        assembly=assembly_payload,
        missing=MISSING,
        fidelity="authored_wearable_layout_declared_coupling",
        note=(
            spec.note
            or (
                "Franklin authored wearable layouts (channel count, montage, "
                "hoop geometry, nape pack). Coupling floors come from the "
                "declared catalogue; hypothesized couplings stay unscored. "
                "Not a device, not a thought decoder, not ISO 10993, and not "
                "physical_validation."
            )
        ),
    )
    payload = report.as_dict()
    report.artifact_sha256 = payload["artifact_sha256"]
    return report


__all__ = [
    "HEAD_RADIUS_M",
    "assembly_summary",
    "author_brain_interfaces",
    "build_brain_interface_assembly",
    "generate_architectures",
]
