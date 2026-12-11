"""Automated mechanism-family catalogue / PartSpec expansion."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from physical_agent.hardware.catalogue import (
    CONNECTOR_SERIES,
    ENCODER_ENVELOPES,
    FT_SENSOR_ENVELOPES,
    GEAR_MOTOR_FRAMES,
    IMU_ENVELOPES,
    NEMA_FRAMES,
    PLANETARY_RATIOS,
    SERVO_FRAMES,
    STRAIN_WAVE_SIZES,
    TSLOT_PROFILES,
    VARIANT_FAMILIES,
    build,
)
from physical_agent.hardware.partspec import load_specs, load_pack_manifests


ROOT = Path(__file__).resolve().parents[2]


def test_mechanism_size_tables_cover_requested_families() -> None:
    assert {"NEMA11", "NEMA17", "NEMA34"} <= set(NEMA_FRAMES)
    assert {"micro", "standard", "giant"} <= set(SERVO_FRAMES)
    assert len(GEAR_MOTOR_FRAMES) >= 5
    assert {"2020", "4040", "2060"} <= set(TSLOT_PROFILES)
    assert "xt60" in CONNECTOR_SERIES and "jst_xh" in CONNECTOR_SERIES
    assert len(ENCODER_ENVELOPES) >= 3
    assert len(IMU_ENVELOPES) >= 3
    assert len(FT_SENSOR_ENVELOPES) >= 3
    assert 5.0 in PLANETARY_RATIOS and 100.0 in PLANETARY_RATIOS


def test_variant_families_expose_mechanism_builders() -> None:
    for builder in (
        "stepper_motor",
        "hobby_servo",
        "gear_motor",
        "planetary_gearhead",
        "strain_wave_gearset",
        "electrical_connector",
        "rotary_encoder",
        "imu_module",
        "force_torque_sensor",
        "tslot_extrusion",
    ):
        assert VARIANT_FAMILIES.get(builder), f"{builder} missing variants"


def test_new_frames_and_envelopes_build() -> None:
    build("stepper_motor", frame="NEMA11")
    build("stepper_motor", frame="NEMA34")
    build("hobby_servo", frame="giant")
    build("gear_motor", frame="d25x50")
    build("electrical_connector", series="jst_xh", pin_count=4)
    build("rotary_encoder", envelope="d38x12")
    build("imu_module", envelope="20x15x5")
    build("force_torque_sensor", envelope="d45x30")
    build("tslot_extrusion", length_m=0.2, profile="4040")
    build("planetary_gearhead", frame="NEMA17", ratio=50.0)
    build("strain_wave_gearset", size="size-25", ratio=100)


def test_partdata_includes_mechanism_family_rows() -> None:
    specs = load_specs()
    assert len(specs) >= 1500
    assert any(sid.startswith("stepper_nema17_") for sid in specs)
    assert any(sid.startswith("planetary_nema17_") for sid in specs)
    assert any(sid.startswith("strain_wave_") for sid in specs)
    assert any(sid.startswith("extrusion_4040_") for sid in specs)
    assert any(sid.startswith("round_tube_") for sid in specs)
    assert any(sid.startswith("connector_xt60_") for sid in specs)
    assert any(sid.startswith("encoder_") for sid in specs)
    packs = load_pack_manifests()
    assert packs
    assert packs[0].part_count == len(specs)
    # covers stays empty until a machine build is proven against the pack.
    assert packs[0].covers == []


def test_generate_partdata_is_idempotent() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_partdata.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["counts"]["actuation"] >= 90
    assert payload["counts"]["connectors"] >= 70
    assert payload["counts"]["sensors"] >= 10
