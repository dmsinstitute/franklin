"""LLM-implementable system electronics authoring loop."""

from __future__ import annotations

from pathlib import Path

import physical_agent.hardware.electronics  # noqa: F401 — register builders
from physical_agent.hardware.completeness import check_completeness
from physical_agent.hardware.electrical import analyse_electrical, connect
from physical_agent.hardware.electronics_authoring import (
    CONTROL_HDL_PORTS,
    bind_control_hdl,
    build_electronics_package,
    check_control_hdl_binding,
    check_io_maps,
    evaluate_electronics,
    set_bus_address,
    set_electrical_role,
    set_io_map,
    write_electronics_package,
)
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.specs import (
    AUTHORED_RECORDS,
    capture_authored_records,
    restore_authored_records,
)


def _bare_arm() -> EditSession:
    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    return session


def _joint_ids(session: EditSession) -> list[str]:
    return [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint != "fixed"
    ]


def _fit_out(session: EditSession) -> EditSession:
    assembly = session.assembly
    joints = _joint_ids(session)
    # Sample arm motors are 24 V steppers with leads:power_in.
    motors = {
        "base": "motor_base",
        "shoulder": "motor_shoulder",
        "elbow": "motor_elbow",
    }
    session.add(
        "power_supply",
        {"voltage_v": 24.0, "watts": 600.0},
        instance_id="psu",
    )
    session.add(
        "bus_controller",
        {"designation": "mcu_can_dual"},
        instance_id="brain",
    )
    connect(
        assembly,
        "logic_24v",
        ["psu.dc_out", "brain.supply"],
        kind="power",
        nominal_voltage_v=24.0,
        awg=18,
    )
    for index, joint in enumerate(joints):
        motor = next(
            (motors[key] for key in motors if key in joint),
            None,
        )
        if motor is None:
            # Fall back: first unused motor by order.
            motor = list(motors.values())[index]
        encoder = session.add(
            "encoder",
            {"designation": "magnetic_abs_14bit"},
            instance_id=f"{joint}_enc",
        )
        driver = session.add(
            "motor_driver",
            {"designation": "stepper_closed_loop_6a"},
            instance_id=f"{joint}_drv",
        )
        set_bus_address(assembly, driver, index + 1, bus="rs485")
        assembly.mate(encoder, "shaft_face", joint, "end_b", joint="fixed")
        assembly.mate(driver, "dc_in", encoder, "data", joint="fixed")
        connect(
            assembly,
            f"power_{joint}",
            ["psu.dc_out", f"{driver}.dc_in", f"{motor}.leads", f"{encoder}.supply"],
            kind="power",
            nominal_voltage_v=24.0,
            awg=14,
        )
        connect(
            assembly,
            f"bus_{joint}",
            ["brain.bus_1_can", f"{driver}.bus"],
            kind="signal",
        )
    session.add(
        "electrical_connector",
        {"series": "jst_xh", "gender": "plug", "pin_count": 4},
        instance_id="estop_plug",
    )
    set_io_map(
        assembly,
        "brain",
        [
            {
                "signal": "estop",
                "direction": "in",
                "connector_instance": "estop_plug",
                "pin": 1,
                "hdl_port": "estop_in",
            },
            {
                "signal": "authorized",
                "direction": "in",
                "connector_instance": "estop_plug",
                "pin": 2,
                "hdl_port": "authorized",
            },
            {
                "signal": "fieldbus",
                "direction": "out",
                "endpoint": "brain.bus_1_can",
                "net_id": f"bus_{joints[0]}",
            },
        ],
    )
    bind_control_hdl(
        assembly,
        [
            {"hdl_port": "estop_in", "signal": "estop", "controller_instance": "brain"},
            {
                "hdl_port": "authorized",
                "signal": "authorized",
                "controller_instance": "brain",
            },
        ],
    )
    return session


def test_cell_stamps_capacity_a_for_supply_budget() -> None:
    from physical_agent.hardware.editor import make_part

    part = make_part("cell", {"designation": "li_ion_21700_high_energy"})
    assert "capacity_a" in part.parameters["electrical"]
    assert part.parameters["electrical"]["capacity_a"] > 0
    assert "voltage_v" in part.parameters["electrical"]


def test_set_bus_address_is_visible_to_completeness() -> None:
    session = _fit_out(_bare_arm())
    report = check_completeness(session.assembly)
    assert report["ok"] is True
    for joint in report["joints"]:
        bus = next(
            item for item in joint["resolutions"] if item["requirement"] == "bus_address"
        )
        assert bus["resolved"] is True


def test_io_map_and_hdl_safety_binding() -> None:
    session = _fit_out(_bare_arm())
    io_report = check_io_maps(session.assembly, require_controller_maps=True)
    assert io_report["ok"] is True
    hdl = check_control_hdl_binding(session.assembly, require_safety=True)
    assert hdl["ok"] is True
    assert "estop_in" in hdl["bound_ports"]
    assert "authorized" in hdl["bound_ports"]
    assert set(CONTROL_HDL_PORTS) >= set(hdl["bound_ports"])


def test_io_map_rejects_unknown_hdl_port() -> None:
    session = _bare_arm()
    session.add("bus_controller", {"designation": "mcu_can_dual"}, instance_id="brain")
    try:
        set_io_map(
            session.assembly,
            "brain",
            [{"signal": "x", "hdl_port": "not_a_port"}],
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "unknown hdl_port" in str(exc)


def test_evaluate_and_write_electronics_package(tmp_path: Path) -> None:
    session = _fit_out(_bare_arm())
    # Pin maps optional for this fixture — connector pins referenced but not
    # required unless require_controller_maps checks pin map membership.
    report = evaluate_electronics(
        session.assembly,
        require_completeness=True,
        require_controller_maps=True,
        require_hdl_safety=True,
        require_power_awg=False,
        require_pin_maps=False,
    )
    assert report["ok"] is True
    assert report["gates"]["completeness"] is True
    assert report["gates"]["control_hdl"] is True

    out = write_electronics_package(
        session.assembly,
        tmp_path / "electronics",
        require_completeness=True,
        require_controller_maps=True,
        require_hdl_safety=True,
    )
    assert out["ok"] is True
    assert (tmp_path / "electronics" / "electronics.json").is_file()
    assert (tmp_path / "electronics" / "electronics.md").is_file()
    package = build_electronics_package(session.assembly)
    assert package["artifact_sha256"]
    assert package["schema"] == "franklin.electronics_package.v1"


def test_pin_maps_and_io_maps_survive_authored_capture() -> None:
    assert "pin_maps" in AUTHORED_RECORDS
    assert "io_maps" in AUTHORED_RECORDS
    assert "control_hdl_bindings" in AUTHORED_RECORDS
    session = _fit_out(_bare_arm())
    captured = capture_authored_records(session.assembly)
    assert "nets" in captured
    assert "io_maps" in captured
    assert "control_hdl_bindings" in captured
    blank = EditSession()
    blank.replace_assembly(build_sample("robot-arm"))
    restore_authored_records(blank.assembly, captured)
    assert blank.assembly.parameter_records.get("io_maps")
    assert blank.assembly.parameter_records.get("control_hdl_bindings")


def test_missing_bus_address_remedy_names_set_bus_address() -> None:
    session = _bare_arm()
    joint = _joint_ids(session)[0]
    session.add("encoder", {"designation": "magnetic_abs_14bit"}, instance_id="enc")
    driver = session.add(
        "motor_driver", {"designation": "bldc_can_20a"}, instance_id="drv"
    )
    session.assembly.mate("enc", "shaft_face", joint, "end_b", joint="fixed")
    session.assembly.mate(driver, "dc_in", "enc", "data", joint="fixed")
    report = check_completeness(session.assembly)
    bus = next(
        item
        for item in report["joints"][0]["resolutions"]
        if item["requirement"] == "bus_address"
    )
    assert bus["resolved"] is False
    set_bus_address(session.assembly, driver, 7)
    report2 = check_completeness(session.assembly)
    bus2 = next(
        item
        for item in report2["joints"][0]["resolutions"]
        if item["requirement"] == "bus_address"
    )
    assert bus2["resolved"] is True


def test_analyse_electrical_reports_plant_demand() -> None:
    session = _fit_out(_bare_arm())
    report = analyse_electrical(session.assembly).as_dict()
    assert report["plant_demand_a"] >= report["demand_a"]
    assert report["supply_capacity_a"] > 0
