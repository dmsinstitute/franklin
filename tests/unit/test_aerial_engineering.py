from __future__ import annotations

import hashlib
import json
import math
import runpy
from pathlib import Path

import pytest

from physical_agent.cli import build_parser, run_cli
from physical_agent.hardware.aerial import (
    AerialRequirement,
    AerialSelection,
    aerial_inventory,
    build_aerial_assembly,
    design_multirotor,
    evaluate_aerial_selection,
    part_from_aerial_component,
)
from physical_agent.hardware.analysis import check_interference
from physical_agent.hardware.catalogue import build
from physical_agent.sim.aerial import (
    FlightScenario,
    analytical_wind_tunnel,
    simulate_multirotor_6dof,
)


@pytest.fixture(scope="module")
def inventory():
    return aerial_inventory()


@pytest.fixture(scope="module")
def nominal_design():
    return design_multirotor(AerialRequirement())


def _part(records, part_number: str):
    return next(item for item in records if item.part_number == part_number)


def test_aerial_catalogue_builders_have_geometry_and_typed_ports() -> None:
    expected_ports = {
        "battery_pack": {"power", "mount"},
        "brushless_motor": {"mount", "shaft", "phases"},
        "electronic_speed_controller": {"dc_in", "motor_out", "control", "mount"},
        "propeller": {"hub"},
        "flight_controller": {"mount", "power_in", "pwm_out"},
        "radio_receiver": {"mount", "uart", "power_in"},
        "gnss_module": {"mount", "can", "power_in"},
        "power_module": {"mount", "battery_in", "5v_out"},
        "multirotor_frame": {
            "battery",
            "motor_1",
            "motor_2",
            "motor_3",
            "motor_4",
            "esc_1",
            "esc_2",
            "esc_3",
            "esc_4",
            "flight_controller",
            "power_module",
            "radio",
            "gnss",
        }
        # Twenty real drilled features: four motor bolt circles and the flight
        # controller's 30.5 mm pattern. They are ports because that is what the
        # fastener and drill schedules read.
        | {f"hole_{index}" for index in range(1, 21)},
    }
    for builder, ports in expected_ports.items():
        part = build(builder)
        assert part.mass_kg is not None and part.mass_kg > 0
        assert part.mesh().triangle_count > 0
        assert {item.id for item in part.ports} == ports

    # A hole port is only worth having if there is a hole under it.
    frame = build("multirotor_frame")
    frame_holes = [item for item in frame.ports if item.kind == "clearance_hole"]
    assert len(frame_holes) == 20
    assert {item.designation for item in frame_holes} == {"M3"}
    assert sum(1 for item in frame.solids if item.subtractive) == 20

    rotor = build("propeller")
    low, high = rotor.collision_mesh().bounds()
    diameter = high[0] - low[0]
    assert diameter == pytest.approx(0.4572, rel=0.01)
    assert rotor.display_mesh is not None


def test_all_grounded_aerial_powertrain_records_are_placeable(inventory) -> None:
    for kind in (
        "battery_pack",
        "brushless_motor",
        "electronic_speed_controller",
        "propeller",
    ):
        assert inventory[kind]
        for component in inventory[kind]:
            part = part_from_aerial_component(component)
            assert part.mass_kg == pytest.approx(component.mass_kg)
            assert part.parameters["grounding_status"] == "real_component"
            assert part.parameters["component_id"] == component.component_id
            assert part.parameters["source_urls"]


def test_aerial_generator_reads_kv_from_kv_field_not_propeller_value() -> None:
    generator = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "components"
            / "catalogue"
            / "generate_aerial_catalogue.py"
        ),
        run_name="aerial_generator_test",
    )
    parse_kv = generator["_kv_rpm_per_v"]
    assert parse_kv([("AT3530 Long Shaft KV580", "APC 13*8")]) == 580.0
    assert parse_kv([("KV", "650")]) == 650.0
    assert parse_kv([("Propeller", "13*8")]) is None

    records = generator["load_snapshot"](
        Path(__file__).resolve().parents[2]
        / "components"
        / "catalogue"
        / "aerial_source_snapshot.jsonl"
    )
    motors = {item.part_number: item for item in records if item.kind == "brushless_motor"}
    assert motors["AT2312 Long Shaft"].performance["kv_rpm_per_v"] == 1150.0
    assert motors["AT3530 Long Shaft"].performance["kv_rpm_per_v"] == 580.0


def test_automatic_design_enumerates_and_passes_without_hiding_gaps(
    nominal_design,
) -> None:
    assert nominal_design.status == "pass"
    assert nominal_design.evaluated_candidates >= 1000
    report = nominal_design.report
    assert report.passed
    assert report.qualification == "provisional"
    assert report.mass.takeoff_mass_kg > report.requirement.payload_kg
    assert report.estimated_endurance_s >= report.requirement.endurance_s
    assert report.thrust_to_weight >= report.requirement.minimum_thrust_to_weight
    assert report.selection.avionics_complete()
    missing = {item.code for item in report.findings if item.status == "missing"}
    # Avionics, dyno pairing, and continuous-current gates are filled for the
    # selected candidate; aerodynamic assumptions remain estimated (not missing).
    assert "flight_controller_and_sensors" not in missing
    assert "motor_propeller_pairing" not in missing or report.selection.motor.part_number
    ratio = (
        report.selection.propeller.performance["diameter_m"]
        / report.selection.motor.bounding_box_m[0]
    )
    assert 4.0 <= ratio <= 12.0


def test_selected_design_is_build_ready_with_avionics_and_dyno(nominal_design) -> None:
    report = nominal_design.report
    codes = {item.code: item for item in report.findings}
    assert codes["flight_controller_and_sensors"].passed
    assert codes["motor_propeller_pairing"].passed
    assert codes["motor_continuous_current"].passed
    assert report.selection.flight_controller is not None
    assert report.selection.flight_controller.part_number == "Cube Orange+"


def test_known_failure_rejects_battery_motor_voltage_mismatch(inventory) -> None:
    selection = AerialSelection(
        battery=_part(inventory["battery_pack"], "TAA10K12S30AU"),
        motor=_part(inventory["brushless_motor"], "AT3530 Long Shaft"),
        esc=_part(inventory["electronic_speed_controller"], "V200A 14S"),
        propeller=_part(inventory["propeller"], "AUZ17*12"),
        rotor_count=4,
    )
    report = evaluate_aerial_selection(AerialRequirement(), selection)
    finding = next(
        item for item in report.findings if item.code == "battery_motor_series_compatible"
    )
    assert not report.passed
    assert report.qualification == "rejected"
    assert not finding.passed
    assert finding.measured["battery_series_cells"] == 12
    assert finding.limit["motor_max_series_cells"] == 6


def test_known_failure_rejects_insufficient_thrust_for_payload(inventory) -> None:
    selection = AerialSelection(
        battery=_part(inventory["battery_pack"], "TAA160004S30X"),
        motor=_part(inventory["brushless_motor"], "Antigravity MN2806 EVO"),
        esc=_part(inventory["electronic_speed_controller"], "V60A 24S"),
        propeller=_part(inventory["propeller"], "AUZ17*12"),
        rotor_count=4,
    )
    report = evaluate_aerial_selection(AerialRequirement(payload_kg=20.0), selection)
    failed = {item.code for item in report.findings if item.blocking and not item.passed}
    assert "thrust_to_weight_margin" in failed
    assert "wind_thrust_capacity" in failed


def test_selected_design_builds_a_solved_mass_consistent_assembly(
    nominal_design,
) -> None:
    report = nominal_design.report
    assembly = build_aerial_assembly(report)
    # frame + battery + 3*N propulsion + payload + 4 avionics + wiring
    expected = 2 + 3 * report.requirement.rotor_count + 1 + 4 + 1
    assert len(assembly.instances) == expected
    assert len(assembly.mates) == 1 + 3 * report.requirement.rotor_count + 4
    assert assembly.mass_kg() == pytest.approx(report.mass.takeoff_mass_kg)
    assert all(item.passed for item in assembly.check_interfaces())
    assert check_interference(assembly).passed
    collision_low, collision_high = assembly.collision_mesh().bounds()
    display_low, display_high = assembly.mesh().bounds()
    collision_size = [hi - lo for lo, hi in zip(collision_low, collision_high, strict=True)]
    display_size = [hi - lo for lo, hi in zip(display_low, display_high, strict=True)]
    assert collision_size[1] > display_size[1]
    assert assembly.parameter_records["aerial"]["flight_control_selection"] == "selected"
    assert assembly.parameter_records["aerial"]["build_ready"] is False
    from physical_agent.hardware.electrical import get_nets

    pwm = next(net for net in get_nets(assembly) if net.id == "fc_control_bus")
    assert "radio_receiver.uart" not in pwm.endpoints
    assert set(assembly.parameter_records["aerial"]["open_terminals"]) == {
        "radio_receiver.uart", "gnss_module.can",
    }


def test_aerial_build_package_writes_bom_and_cut_list(nominal_design, tmp_path) -> None:
    from physical_agent.hardware.aerial_build import write_aerial_build_package

    report = nominal_design.report
    assembly = build_aerial_assembly(report)
    result = write_aerial_build_package(report, assembly, tmp_path / "quad_build")
    assert result["bom"]["build_ready"] is False
    assert (tmp_path / "quad_build" / "bill_of_materials.json").is_file()
    assert (tmp_path / "quad_build" / "frame_cut_list.json").is_file()
    assert (tmp_path / "quad_build" / "shopping_list.md").is_file()
    assert (tmp_path / "quad_build" / "manifest.json").is_file()
    roles = {line["role"] for line in result["bom"]["lines"]}
    assert {
        "battery_pack",
        "brushless_motor",
        "electronic_speed_controller",
        "propeller",
        "flight_controller",
        "radio_receiver",
        "gnss_module",
        "power_module",
        "frame",
    } <= roles


def test_analytical_wind_tunnel_has_quadratic_drag_and_stable_hash(
    nominal_design,
) -> None:
    report = nominal_design.report
    first = analytical_wind_tunnel(report, speeds_m_s=[0.0, 4.0, 8.0], yaw_angles_deg=[0.0])
    second = analytical_wind_tunnel(report, speeds_m_s=[0.0, 4.0, 8.0], yaw_angles_deg=[0.0])
    assert first.passed
    assert first.artifact_sha256 == second.artifact_sha256
    by_speed = {point.speed_m_s: point for point in first.points}
    assert by_speed[0.0].drag_n == 0.0
    assert by_speed[8.0].drag_n == pytest.approx(4.0 * by_speed[4.0].drag_n)
    assert "CFD mesh, turbulence closure, convergence, or residuals" in first.not_included


def test_known_failure_wind_tunnel_rejects_insufficient_available_thrust(
    nominal_design,
) -> None:
    impossible = nominal_design.report.model_copy(update={"available_thrust_n": 1.0})
    result = analytical_wind_tunnel(impossible, speeds_m_s=[8.0], yaw_angles_deg=[0.0])
    assert not result.passed
    assert not result.findings[0].passed


def test_seeded_6dof_flight_passes_and_is_replayable(nominal_design) -> None:
    scenario = FlightScenario(
        duration_s=6.0,
        target_altitude_m=2.0,
        mean_wind_m_s=(8.0, 0.0, 0.0),
        gust_standard_deviation_m_s=0.8,
        seed=42,
    )
    first = simulate_multirotor_6dof(nominal_design.report, scenario=scenario)
    second = simulate_multirotor_6dof(nominal_design.report, scenario=scenario)
    assert first.passed
    assert first.adapter == "franklin.aerial.rigid_body_6dof.v2"
    assert "so3" in first.fidelity
    assert first.physical_validation is False
    assert first.rigid_body["integrator"] == "lie_euler_so3_semi_implicit"
    assert first.trace_sha256 == second.trace_sha256
    assert first.artifact_sha256 == second.artifact_sha256
    assert first.metrics.simulated_steps == 600
    assert first.metrics.final_altitude_error_m < 0.25
    assert first.metrics.maximum_tilt_deg < 50.0
    assert first.scenario.seed == 42


def test_known_failure_6dof_flight_exposes_unrecovered_wind_error(
    nominal_design,
) -> None:
    result = simulate_multirotor_6dof(
        nominal_design.report,
        scenario=FlightScenario(
            duration_s=8.0,
            target_altitude_m=2.0,
            mean_wind_m_s=(20.0, 0.0, 0.0),
            gust_standard_deviation_m_s=0.0,
            seed=7,
        ),
    )
    assert not result.passed
    failed = {item.code for item in result.findings if not item.passed}
    assert "final_horizontal_error" in failed
    assert result.metrics.final_horizontal_error_m > 0.5


def test_design_drone_is_exposed_through_cli() -> None:
    args = build_parser().parse_args(["design-drone"])
    assert args.command == "design-drone"
    assert args.rotors == 4
    assert math.isclose(args.endurance_min, 10.0)


def test_design_drone_cli_writes_a_hashed_workspace_bounded_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_cli(
        [
            "--workspace",
            str(tmp_path),
            "design-drone",
            "--flight-duration-s",
            "6",
            "--output",
            "aerial-package",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    package = tmp_path / "aerial-package"

    assert code == 0
    assert payload["status"] == "pass"
    assert payload["build_ready"] is False
    assert payload["airworthiness_status"] == "not_assessed"
    assert Path(payload["output_dir"]) == package
    assert (package / "build" / "bill_of_materials.json").is_file()
    assert (package / "build" / "frame_cut_list.json").is_file()
    assert payload["build_package"]["build_ready"] is False
    manifest_bytes = (package / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert payload["package_manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    assert manifest["seed"] == 42
    assert set(manifest["files"]) == {
        "assembly.json",
        "assembly_interference.json",
        "assembly.stl",
        "assembly_collision.stl",
        "assembly_manifest.json",
        "flight_simulation.json",
        "sizing_report.json",
        "viewer_scene.json",
        "wind_tunnel.json",
    }
    for name, expected_sha256 in manifest["files"].items():
        assert hashlib.sha256((package / name).read_bytes()).hexdigest() == expected_sha256

    escaped = run_cli(
        [
            "--workspace",
            str(tmp_path),
            "design-drone",
            "--flight-duration-s",
            "6",
            "--output",
            "../outside-workspace",
        ]
    )
    error = json.loads(capsys.readouterr().out)
    assert escaped == 2
    assert error["status"] == "error"
    assert "must remain inside workspace" in error["message"]
