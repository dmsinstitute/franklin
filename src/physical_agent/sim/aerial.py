"""Deterministic preliminary aerodynamics and multirotor flight adapters.

The wind-tunnel adapter is a quasi-steady analytical sweep, not CFD.  The
flight adapter integrates a free rigid body on SO(3)×ℝ³ (Lie–Euler attitude)
with individual rotor thrust states, a mixer, motor lag, drag, and seeded
stochastic gusts.  Useful for regression and controller/requirement failures;
not blade-resolved or flight-qualified.  MuJoCo remains the contact oracle
elsewhere in Franklin.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from physical_agent.hardware.aerial import (
    GRAVITY_M_S2,
    AerialFinding,
    AerialSizingReport,
)
from physical_agent.hardware.geometric_mechanics import (
    RigidBodyState,
    step_free_rigid_body,
)


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _finding(
    code: str,
    passed: bool,
    detail: str,
    *,
    measured: dict[str, Any] | None = None,
    limit: dict[str, Any] | None = None,
    recovery: list[str] | None = None,
) -> AerialFinding:
    return AerialFinding(
        code=code,
        status="pass" if passed else "fail",
        passed=passed,
        blocking=True,
        evidence="derived",
        detail=detail,
        measured=measured or {},
        limit=limit or {},
        recovery=recovery or [],
    )


class WindTunnelPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed_m_s: float
    yaw_deg: float
    projected_area_m2: float
    reynolds_number: float
    drag_n: float
    required_tilt_deg: float
    required_thrust_n: float
    estimated_power_w: float
    estimated_current_a: float
    thrust_margin_fraction: float
    passed: bool


class WindTunnelReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: str = "franklin.aerial.analytic_wind_tunnel.v1"
    fidelity: str = "quasi_steady_incompressible_bluff_body_drag"
    passed: bool
    sizing_artifact_sha256: str
    speeds_m_s: list[float]
    yaw_angles_deg: list[float]
    points: list[WindTunnelPoint]
    findings: list[AerialFinding]
    assumptions: dict[str, Any]
    not_included: list[str]
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _yaw_projected_area(report: AerialSizingReport, yaw_rad: float) -> float:
    """Projected bluff-body area from the selected published envelopes."""

    count = report.requirement.rotor_count
    battery = report.selection.battery.bounding_box_m
    motor = report.selection.motor.bounding_box_m
    esc = report.selection.esc.bounding_box_m
    assumptions = report.assumptions
    c, s = abs(math.cos(yaw_rad)), abs(math.sin(yaw_rad))

    battery_cross_width = battery[1] * c + battery[0] * s
    central_height = battery[2] + assumptions.arm_height_m * 1.8
    area = (
        max(
            assumptions.centre_plate_diameter_m,
            battery_cross_width,
        )
        * central_height
    )
    area += count * max(motor[0], motor[1]) * motor[2]

    for index in range(count):
        arm_angle = math.pi / 4.0 + 2.0 * math.pi * index / count
        relative = arm_angle - yaw_rad
        area += report.motor_radius_m * assumptions.arm_height_m * abs(math.sin(relative))
        esc_cross_width = esc[1] * abs(math.cos(relative)) + esc[0] * abs(math.sin(relative))
        area += esc_cross_width * esc[2]
    return area


def analytical_wind_tunnel(
    report: AerialSizingReport,
    *,
    speeds_m_s: list[float] | None = None,
    yaw_angles_deg: list[float] | None = None,
) -> WindTunnelReport:
    """Sweep uniform flow around the preliminary design using drag equations."""

    if speeds_m_s is None:
        maximum = max(1.0, report.requirement.max_wind_speed_m_s)
        speeds_m_s = [maximum * index / 8.0 for index in range(9)]
    if yaw_angles_deg is None:
        yaw_angles_deg = [0.0, 45.0, 90.0]
    speeds = sorted({float(value) for value in speeds_m_s})
    yaws = sorted({float(value) for value in yaw_angles_deg})
    if not speeds or any(not math.isfinite(v) or v < 0 for v in speeds):
        raise ValueError("wind-tunnel speeds must be finite and non-negative")
    if not yaws or any(not math.isfinite(v) for v in yaws):
        raise ValueError("wind-tunnel yaw angles must be finite")

    rho = report.assumptions.air_density_kg_m3
    cd = report.assumptions.drag_coefficient
    mass = report.mass.takeoff_mass_kg
    weight = mass * GRAVITY_M_S2
    disk_area = report.disk_area_each_m2
    count = report.requirement.rotor_count
    voltage = float(report.selection.battery.performance["nominal_voltage_v"])
    prop_diameter = float(report.selection.propeller.performance["diameter_m"])
    # 1.81e-5 Pa*s is an explicit sea-level dynamic-viscosity assumption.
    dynamic_viscosity_pa_s = 1.81e-5

    points: list[WindTunnelPoint] = []
    for yaw_deg in yaws:
        yaw = math.radians(yaw_deg)
        area = _yaw_projected_area(report, yaw)
        for speed in speeds:
            drag = 0.5 * rho * cd * area * speed**2
            thrust = math.hypot(weight, drag)
            each = thrust / count
            ideal_each = each**1.5 / math.sqrt(2.0 * rho * disk_area)
            power = (
                count * ideal_each / report.assumptions.hover_propulsive_efficiency
                + report.assumptions.avionics_power_w
            )
            current = power / voltage
            margin = (
                (report.available_thrust_n - thrust) / report.available_thrust_n
                if report.available_thrust_n > 0
                else -math.inf
            )
            reynolds = rho * speed * prop_diameter / dynamic_viscosity_pa_s
            points.append(
                WindTunnelPoint(
                    speed_m_s=speed,
                    yaw_deg=yaw_deg,
                    projected_area_m2=area,
                    reynolds_number=reynolds,
                    drag_n=drag,
                    required_tilt_deg=math.degrees(math.atan2(drag, weight)),
                    required_thrust_n=thrust,
                    estimated_power_w=power,
                    estimated_current_a=current,
                    thrust_margin_fraction=margin,
                    passed=thrust <= report.available_thrust_n,
                )
            )

    worst_drag = max(points, key=lambda item: item.drag_n)
    worst_thrust = max(points, key=lambda item: item.required_thrust_n)
    findings = [
        _finding(
            "wind_sweep_thrust_capacity",
            all(item.passed for item in points),
            (
                f"worst point requires {worst_thrust.required_thrust_n:.1f} N; "
                f"{report.available_thrust_n:.1f} N estimated available"
            ),
            measured={"worst_required_thrust_n": worst_thrust.required_thrust_n},
            limit={"available_thrust_n": report.available_thrust_n},
            recovery=["reduce area or mass", "select higher-thrust propulsion"],
        ),
        _finding(
            "wind_sweep_drag_computed",
            True,
            (
                f"maximum analytical drag {worst_drag.drag_n:.2f} N at "
                f"{worst_drag.speed_m_s:.1f} m/s and {worst_drag.yaw_deg:.0f} deg yaw"
            ),
            measured={"maximum_drag_n": worst_drag.drag_n},
        ),
    ]
    result = WindTunnelReport(
        passed=all(item.passed for item in findings),
        sizing_artifact_sha256=report.artifact_sha256,
        speeds_m_s=speeds,
        yaw_angles_deg=yaws,
        points=points,
        findings=findings,
        assumptions={
            "air_density_kg_m3": rho,
            "dynamic_viscosity_pa_s": dynamic_viscosity_pa_s,
            "drag_coefficient": cd,
            "flow": "uniform, incompressible, quasi-steady",
            "ground_effect": False,
        },
        not_included=[
            "CFD mesh, turbulence closure, convergence, or residuals",
            "blade-resolved rotating flow and rotor/airframe interference",
            "compressibility, acoustic, rain, icing, and ground effects",
            "validated aerodynamic coefficients or physical wind-tunnel data",
        ],
    )
    result.artifact_sha256 = _sha256(result.model_dump(mode="json", exclude={"artifact_sha256"}))
    return result


class FlightScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_s: float = Field(default=12.0, gt=0.0, le=120.0)
    time_step_s: float = Field(default=0.01, gt=0.0, le=0.05)
    target_altitude_m: float = Field(default=2.0, gt=0.0)
    mean_wind_m_s: tuple[float, float, float] = (5.0, 0.0, 0.0)
    gust_standard_deviation_m_s: float = Field(default=0.8, ge=0.0)
    gust_time_constant_s: float = Field(default=1.4, gt=0.0)
    seed: int = 42
    trace_interval_s: float = Field(default=0.05, gt=0.0)


class FlightTraceFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    euler_xyz_rad: tuple[float, float, float]
    angular_velocity_rad_s: tuple[float, float, float]
    wind_m_s: tuple[float, float, float]
    rotor_thrust_n: list[float]
    target_position_m: tuple[float, float, float]
    electrical_power_w: float


class FlightMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    final_position_m: tuple[float, float, float]
    final_velocity_m_s: tuple[float, float, float]
    final_altitude_error_m: float
    final_horizontal_error_m: float
    steady_position_rmse_m: float
    maximum_tilt_deg: float
    maximum_speed_m_s: float
    maximum_rotor_thrust_n: float
    actuator_saturation_fraction: float
    energy_used_wh: float
    mean_electrical_power_w: float
    maximum_electrical_power_w: float
    ground_contacts_after_takeoff: int
    simulated_steps: int


class FlightSimulationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: str = "franklin.aerial.rigid_body_6dof.v2"
    fidelity: str = "6dof_so3_lie_euler_individual_rotors_mixer_pid_seeded_gusts"
    physical_validation: bool = False
    passed: bool
    sizing_artifact_sha256: str
    scenario: FlightScenario
    controller: dict[str, Any]
    rigid_body: dict[str, Any]
    metrics: FlightMetrics
    findings: list[AerialFinding]
    trace: list[FlightTraceFrame]
    trace_sha256: str
    artifact_sha256: str = ""
    termination_reason: str = "completed"
    not_included: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _wrap_angle(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _rotor_mixer(
    rotor_count: int, motor_radius_m: float
) -> tuple[np.ndarray, list[tuple[float, float]], list[int]]:
    """Map rotor thrusts to total thrust and body torques."""

    positions: list[tuple[float, float]] = []
    spin_directions: list[int] = []
    matrix = np.zeros((4, rotor_count), dtype=float)
    yaw_moment_arm = max(0.003, motor_radius_m * 0.018)
    for index in range(rotor_count):
        angle = math.pi / 4.0 + 2.0 * math.pi * index / rotor_count
        x = motor_radius_m * math.cos(angle)
        y = motor_radius_m * math.sin(angle)
        spin = 1 if index % 2 == 0 else -1
        positions.append((x, y))
        spin_directions.append(spin)
        matrix[:, index] = (1.0, y, -x, spin * yaw_moment_arm)
    return matrix, positions, spin_directions


def simulate_multirotor_6dof(
    sizing: AerialSizingReport,
    *,
    scenario: FlightScenario | None = None,
) -> FlightSimulationReport:
    """Integrate takeoff and position hold with individual rotor actuators."""

    from physical_agent.hardware.aerial import resolve_attitude_actuation

    scenario = scenario or FlightScenario(
        target_altitude_m=sizing.requirement.target_altitude_m,
        mean_wind_m_s=(sizing.requirement.max_wind_speed_m_s, 0.0, 0.0),
    )
    count = sizing.requirement.rotor_count
    attitude = resolve_attitude_actuation(sizing.requirement)
    underactuated = count < 3
    if underactuated and attitude["mode"] == "none":
        # A single (or dual) rotor cannot span the 4-row thrust/torque mixer.
        # Refuse the full 6-DoF differential-thrust controller rather than
        # inventing a pass from a rank-deficient pseudoinverse.
        from physical_agent.hardware.aerial import AerialFinding

        findings = [
            AerialFinding(
                code="differential_thrust_mixer_rank",
                status="missing",
                passed=False,
                blocking=True,
                evidence="missing",
                detail=(
                    f"rotor_count={count} cannot provide independent thrust, "
                    "roll, pitch, and yaw from differential thrust alone"
                ),
                measured={"rotor_count": count, "mixer_rows": 4},
                limit={"minimum_rotors_for_full_differential_thrust": 3},
                recovery=[
                    "attach cyclic/vanes/reaction-torque evidence for underactuated craft",
                    "use a 4/6/8 rotor layout when the control plan is differential thrust",
                ],
            ),
            AerialFinding(
                code="attitude_control_authority",
                status="missing",
                passed=False,
                blocking=True,
                evidence="missing",
                detail=(
                    "6-DoF position-hold simulation was not run for an underactuated rotor count"
                ),
                recovery=["provide non-differential attitude actuation evidence"],
            ),
        ]
        metrics = FlightMetrics(
            final_position_m=(0.0, 0.0, 0.0),
            final_velocity_m_s=(0.0, 0.0, 0.0),
            final_altitude_error_m=scenario.target_altitude_m,
            final_horizontal_error_m=0.0,
            steady_position_rmse_m=float("inf"),
            maximum_tilt_deg=0.0,
            maximum_speed_m_s=0.0,
            maximum_rotor_thrust_n=0.0,
            actuator_saturation_fraction=0.0,
            energy_used_wh=0.0,
            mean_electrical_power_w=0.0,
            maximum_electrical_power_w=0.0,
            ground_contacts_after_takeoff=0,
            simulated_steps=0,
        )
        result = FlightSimulationReport(
            passed=False,
            sizing_artifact_sha256=sizing.artifact_sha256,
            scenario=scenario,
            controller={
                "controller_status": "not_applicable_underactuated",
                "reason": "differential_thrust_mixer_rank_deficient",
            },
            rigid_body={
                "rotor_count": count,
                "motor_radius_m": sizing.motor_radius_m,
                "fidelity": "not_run",
                "physical_validation": False,
            },
            metrics=metrics,
            findings=findings,
            trace=[],
            trace_sha256=_sha256({"skipped": True, "rotor_count": count}),
            termination_reason="underactuated_refused",
            not_included=[
                "validated flight-controller firmware and estimator dynamics",
                "cyclic, swashplate, vane, or reaction-torque actuation models",
                "any claim that a rank-deficient mixer can hold attitude",
            ],
        )
        result.artifact_sha256 = _sha256(
            result.model_dump(mode="json", exclude={"artifact_sha256"})
        )
        return result

    dt = scenario.time_step_s
    requested_steps = int(math.ceil(scenario.duration_s / dt))
    trace_stride = max(1, int(round(scenario.trace_interval_s / dt)))
    rng = np.random.default_rng(scenario.seed)

    mass = sizing.mass.takeoff_mass_kg
    count = sizing.requirement.rotor_count
    motor_radius = sizing.motor_radius_m
    rotor_limit = sizing.available_thrust_n / count
    if rotor_limit <= 0:
        raise ValueError("flight simulation requires positive available rotor thrust")
    # Single-prop central mast: use a non-zero inertia scale from disk span.
    inertia_radius = motor_radius if motor_radius > 1e-6 else max(
        0.08, sizing.assumptions.centre_plate_diameter_m * 0.55
    )
    inertia = np.diag(
        [
            max(1e-4, 0.34 * mass * inertia_radius**2),
            max(1e-4, 0.34 * mass * inertia_radius**2),
            max(1e-4, 0.62 * mass * inertia_radius**2),
        ]
    )
    use_attitude_actuators = underactuated and attitude["mode"] != "none"
    if use_attitude_actuators:
        mixer = None
        mixer_inverse = None
        rotor_positions: list[tuple[float, float]] = [(0.0, 0.0)] * count
        spin_directions = [1] * count
        torque_limits = np.array(
            [
                float(attitude["max_roll_torque_nm"]),
                float(attitude["max_pitch_torque_nm"]),
                float(attitude["max_yaw_torque_nm"]),
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(torque_limits)) or np.any(torque_limits <= 0.0):
            raise ValueError(
                "underactuated attitude actuation requires finite positive torque bounds"
            )
    else:
        mixer, rotor_positions, spin_directions = _rotor_mixer(count, motor_radius)
        mixer_inverse = np.linalg.pinv(mixer)
        torque_limits = None

    # Gains are accelerations and angular accelerations rather than raw forces,
    # so the same controller scales with the selected mass and inertia.
    position_kp = np.array([1.6, 1.6, 3.2])
    velocity_kd = np.array([2.5, 2.5, 3.4])
    attitude_kp = np.array([18.0, 18.0, 10.0])
    angular_rate_kd = np.array([7.0, 7.0, 4.5])
    motor_time_constant_s = 0.075
    attitude_actuator_time_constant_s = 0.090
    maximum_horizontal_acceleration_m_s2 = 4.0
    maximum_vertical_acceleration_m_s2 = 5.0

    position = np.zeros(3, dtype=float)
    velocity = np.zeros(3, dtype=float)
    omega = np.zeros(3, dtype=float)
    body = RigidBodyState(
        position_m=position.copy(),
        velocity_m_s=velocity.copy(),
        rotation=np.eye(3, dtype=float),
        omega_body_rad_s=omega.copy(),
    )
    rotor_thrust = np.zeros(count, dtype=float)
    attitude_torque = np.zeros(3, dtype=float)
    gust = np.zeros(3, dtype=float)
    mean_wind = np.asarray(scenario.mean_wind_m_s, dtype=float)

    rho = sizing.assumptions.air_density_kg_m3
    cd = sizing.assumptions.drag_coefficient
    disk_area = sizing.disk_area_each_m2
    efficiency = sizing.assumptions.hover_propulsive_efficiency
    top_area = (
        math.pi * (sizing.assumptions.centre_plate_diameter_m / 2.0) ** 2
        + count * max(motor_radius, inertia_radius) * sizing.assumptions.arm_width_m
    )
    rotational_damping = np.array([0.035, 0.035, 0.018])

    trace: list[FlightTraceFrame] = []
    steady_errors: list[float] = []
    energy_j = 0.0
    total_power_ws = 0.0
    maximum_power = 0.0
    maximum_tilt = 0.0
    maximum_speed = 0.0
    maximum_rotor = 0.0
    saturation_samples = 0
    ground_contacts_after_takeoff = 0
    termination_reason = "completed"
    completed_steps = 0
    takeoff_ramp_s = min(2.5, max(1.0, scenario.duration_s * 0.20))

    for step in range(requested_steps):
        time_s = step * dt
        ramp = min(1.0, time_s / takeoff_ramp_s)
        smooth_ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        target = np.array(
            [0.0, 0.0, scenario.target_altitude_m * smooth_ramp],
            dtype=float,
        )

        # Ornstein-Uhlenbeck gust: reproducible, bounded in correlation time,
        # and stored through the seed plus trace rather than sampled implicitly.
        diffusion = scenario.gust_standard_deviation_m_s * math.sqrt(
            2.0 / scenario.gust_time_constant_s
        )
        noise = rng.standard_normal(3)
        noise[2] *= 0.30
        gust += -gust / scenario.gust_time_constant_s * dt + diffusion * math.sqrt(dt) * noise
        wind = mean_wind + gust

        position_error = target - position
        desired_acceleration = position_kp * position_error - velocity_kd * velocity
        horizontal_norm = float(np.linalg.norm(desired_acceleration[:2]))
        if horizontal_norm > maximum_horizontal_acceleration_m_s2:
            desired_acceleration[:2] *= maximum_horizontal_acceleration_m_s2 / horizontal_norm
        desired_acceleration[2] = float(
            np.clip(
                desired_acceleration[2],
                -maximum_vertical_acceleration_m_s2,
                maximum_vertical_acceleration_m_s2,
            )
        )
        desired_force_world = mass * (desired_acceleration + np.array([0.0, 0.0, GRAVITY_M_S2]))
        desired_total_thrust = float(np.linalg.norm(desired_force_world))
        desired_body_z = desired_force_world / max(desired_total_thrust, 1e-9)
        desired_roll = math.asin(float(np.clip(-desired_body_z[1], -0.75, 0.75)))
        desired_pitch = math.atan2(desired_body_z[0], desired_body_z[2])
        desired_euler = np.array([desired_roll, desired_pitch, 0.0])
        euler = body.euler_xyz_rad()
        omega = body.omega_body_rad_s
        attitude_error = np.array([_wrap_angle(float(value)) for value in desired_euler - euler])
        desired_angular_acceleration = attitude_kp * attitude_error - angular_rate_kd * omega
        desired_torque = inertia @ desired_angular_acceleration
        desired_wrench = np.array([desired_total_thrust, *desired_torque], dtype=float)

        if use_attitude_actuators:
            # Collective thrust on the rotor(s) + independent estimated attitude
            # actuators (vanes or reaction torque). Not a differential-thrust mixer.
            collective = desired_total_thrust / count
            if collective < -1e-9 or collective > rotor_limit + 1e-9:
                saturation_samples += 1
            rotor_command = np.full(count, float(np.clip(collective, 0.0, rotor_limit)))
            rotor_thrust += (rotor_command - rotor_thrust) * dt / (motor_time_constant_s + dt)
            torque_command = np.clip(desired_torque, -torque_limits, torque_limits)
            if np.any(np.abs(desired_torque) > torque_limits + 1e-9):
                saturation_samples += 1
            attitude_torque += (
                (torque_command - attitude_torque)
                * dt
                / (attitude_actuator_time_constant_s + dt)
            )
            actual_wrench = np.array(
                [float(np.sum(rotor_thrust)), *attitude_torque],
                dtype=float,
            )
        else:
            raw_rotor_command = mixer_inverse @ desired_wrench
            if np.any(raw_rotor_command < -1e-9) or np.any(raw_rotor_command > rotor_limit + 1e-9):
                saturation_samples += 1
            rotor_command = np.clip(raw_rotor_command, 0.0, rotor_limit)
            rotor_thrust += (rotor_command - rotor_thrust) * dt / (motor_time_constant_s + dt)
            actual_wrench = mixer @ rotor_thrust

        thrust_world = body.rotation @ np.array([0.0, 0.0, actual_wrench[0]])
        relative_air_velocity = body.velocity_m_s - wind
        horizontal_air_speed = float(np.linalg.norm(relative_air_velocity[:2]))
        if horizontal_air_speed > 1e-12:
            flow_yaw = math.atan2(
                float(relative_air_velocity[1]),
                float(relative_air_velocity[0]),
            )
            horizontal_area = _yaw_projected_area(sizing, flow_yaw)
            drag_xy = (
                -0.5 * rho * cd * horizontal_area * horizontal_air_speed * relative_air_velocity[:2]
            )
        else:
            drag_xy = np.zeros(2)
        drag_z = (
            -0.5
            * rho
            * cd
            * top_area
            * abs(float(relative_air_velocity[2]))
            * float(relative_air_velocity[2])
        )
        external_force = np.array([drag_xy[0], drag_xy[1], drag_z]) + thrust_world
        torque_body = actual_wrench[1:] - rotational_damping * body.omega_body_rad_s
        body = step_free_rigid_body(
            body,
            mass_kg=mass,
            inertia_body=inertia,
            force_world_n=external_force,
            torque_body_nm=torque_body,
            dt_s=dt,
            gravity_m_s2=GRAVITY_M_S2,
        )
        position = body.position_m
        velocity = body.velocity_m_s
        omega = body.omega_body_rad_s
        euler = body.euler_xyz_rad()

        if position[2] < 0.0:
            if time_s > takeoff_ramp_s and velocity[2] < -0.05:
                ground_contacts_after_takeoff += 1
            position = position.copy()
            velocity = velocity.copy()
            position[2] = 0.0
            velocity[2] = max(0.0, velocity[2])
            body = RigidBodyState(
                position_m=position,
                velocity_m_s=velocity,
                rotation=body.rotation,
                omega_body_rad_s=omega,
            )

        induced_power = sum(
            float(thrust) ** 1.5 / math.sqrt(2.0 * rho * disk_area) for thrust in rotor_thrust
        )
        electrical_power = induced_power / efficiency + sizing.assumptions.avionics_power_w
        energy_j += electrical_power * dt
        total_power_ws += electrical_power * dt
        maximum_power = max(maximum_power, electrical_power)
        tilt = math.degrees(math.hypot(float(euler[0]), float(euler[1])))
        speed = float(np.linalg.norm(velocity))
        maximum_tilt = max(maximum_tilt, tilt)
        maximum_speed = max(maximum_speed, speed)
        maximum_rotor = max(maximum_rotor, float(np.max(rotor_thrust)))
        if time_s >= max(takeoff_ramp_s + 1.0, scenario.duration_s * 0.4):
            steady_errors.append(float(np.linalg.norm(target - position)))

        if step % trace_stride == 0 or step == requested_steps - 1:
            trace.append(
                FlightTraceFrame(
                    time_s=round(time_s, 6),
                    position_m=tuple(float(value) for value in position),
                    velocity_m_s=tuple(float(value) for value in velocity),
                    euler_xyz_rad=tuple(float(value) for value in euler),
                    angular_velocity_rad_s=tuple(float(value) for value in omega),
                    wind_m_s=tuple(float(value) for value in wind),
                    rotor_thrust_n=[float(value) for value in rotor_thrust],
                    target_position_m=tuple(float(value) for value in target),
                    electrical_power_w=electrical_power,
                )
            )
        completed_steps = step + 1
        state = np.concatenate([position, velocity, euler, omega, rotor_thrust])
        if not np.all(np.isfinite(state)):
            termination_reason = "non_finite_state"
            break
        if maximum_tilt > 85.0 or float(np.linalg.norm(position)) > 100.0:
            termination_reason = "diverged"
            break

    target_final = np.array([0.0, 0.0, scenario.target_altitude_m])
    final_error = target_final - position
    steady_rmse = (
        math.sqrt(sum(value * value for value in steady_errors) / len(steady_errors))
        if steady_errors
        else math.inf
    )
    metrics = FlightMetrics(
        final_position_m=tuple(float(value) for value in position),
        final_velocity_m_s=tuple(float(value) for value in velocity),
        final_altitude_error_m=abs(float(final_error[2])),
        final_horizontal_error_m=float(np.linalg.norm(final_error[:2])),
        steady_position_rmse_m=steady_rmse,
        maximum_tilt_deg=maximum_tilt,
        maximum_speed_m_s=maximum_speed,
        maximum_rotor_thrust_n=maximum_rotor,
        actuator_saturation_fraction=(
            saturation_samples / completed_steps if completed_steps else 1.0
        ),
        energy_used_wh=energy_j / 3600.0,
        mean_electrical_power_w=(
            total_power_ws / (completed_steps * dt) if completed_steps else 0.0
        ),
        maximum_electrical_power_w=maximum_power,
        ground_contacts_after_takeoff=ground_contacts_after_takeoff,
        simulated_steps=completed_steps,
    )
    findings = [
        _finding(
            "sizing_preconditions_passed",
            sizing.passed,
            f"sizing report qualification is {sizing.qualification}",
            recovery=["repair blocking sizing findings before flight simulation"],
        ),
        _finding(
            "simulation_completed",
            termination_reason == "completed",
            f"termination reason: {termination_reason}",
            recovery=["reduce time step or repair controller/actuator divergence"],
        ),
        _finding(
            "final_altitude_error",
            metrics.final_altitude_error_m <= 0.25,
            f"final altitude error {metrics.final_altitude_error_m:.3f} m",
            measured={"error_m": metrics.final_altitude_error_m},
            limit={"maximum_m": 0.25},
            recovery=["retune vertical controller", "increase thrust headroom"],
        ),
        _finding(
            "final_horizontal_error",
            metrics.final_horizontal_error_m <= 0.50,
            f"final horizontal error {metrics.final_horizontal_error_m:.3f} m",
            measured={"error_m": metrics.final_horizontal_error_m},
            limit={"maximum_m": 0.50},
            recovery=["retune position/attitude control", "reduce wind requirement"],
        ),
        _finding(
            "steady_position_rmse",
            metrics.steady_position_rmse_m <= 0.65,
            f"steady position RMSE {metrics.steady_position_rmse_m:.3f} m",
            measured={"rmse_m": metrics.steady_position_rmse_m},
            limit={"maximum_m": 0.65},
            recovery=["retune controller or increase simulation duration"],
        ),
        _finding(
            "attitude_envelope",
            metrics.maximum_tilt_deg <= 50.0,
            f"maximum tilt {metrics.maximum_tilt_deg:.1f} deg",
            measured={"maximum_tilt_deg": metrics.maximum_tilt_deg},
            limit={"maximum_deg": 50.0},
            recovery=["reduce wind/gusts", "increase thrust and torque authority"],
        ),
        _finding(
            "actuator_saturation",
            metrics.actuator_saturation_fraction <= 0.25,
            (
                f"rotor commands saturated in "
                f"{metrics.actuator_saturation_fraction * 100.0:.1f}% of steps"
            ),
            measured={"fraction": metrics.actuator_saturation_fraction},
            limit={"maximum_fraction": 0.25},
            recovery=["increase actuator authority", "reduce controller demand"],
        ),
        _finding(
            "no_ground_contact_after_takeoff",
            metrics.ground_contacts_after_takeoff == 0,
            f"{metrics.ground_contacts_after_takeoff} ground contacts after takeoff",
            recovery=["repair altitude control or thrust sizing"],
        ),
        _finding(
            "battery_energy_for_simulation",
            metrics.energy_used_wh <= sizing.usable_battery_energy_wh,
            (
                f"used {metrics.energy_used_wh:.3f} Wh of "
                f"{sizing.usable_battery_energy_wh:.1f} Wh usable"
            ),
            measured={"energy_used_wh": metrics.energy_used_wh},
            limit={"usable_energy_wh": sizing.usable_battery_energy_wh},
            recovery=["increase usable energy or shorten mission"],
        ),
    ]
    trace_payload = [item.model_dump(mode="json") for item in trace]
    trace_hash = _sha256(
        {
            "seed": scenario.seed,
            "scenario": scenario.model_dump(mode="json"),
            "frames": trace_payload,
        }
    )
    fidelity_tag = "structure_preserving_so3_estimated"
    report_fidelity = "6dof_so3_lie_euler_individual_rotors_mixer_pid_seeded_gusts"
    not_included = [
        "validated flight-controller firmware and estimator dynamics",
        "motor RPM, torque, back-EMF, ESC switching, or battery voltage sag",
        "blade-element, rotor inflow, wake interaction, ground effect, and acoustics",
        "flexible-body, vibration, structural modes, and sensor noise",
        "GPS, IMU, barometer, radio, latency, and packet loss",
        "fault injection, motor-out control, geofencing, and regulatory compliance",
    ]
    if use_attitude_actuators:
        mode_tag = (
            "estimated_control_vanes"
            if attitude["mode"] == "control_vanes"
            else "estimated_reaction_torque"
        )
        fidelity_tag = f"{fidelity_tag}+{mode_tag}"
        report_fidelity = f"{report_fidelity}+{mode_tag}"
        not_included.extend(
            [
                "measured control-vane / reaction-torque aero or dyno envelopes",
                "any claim that estimated attitude actuators are airworthy",
            ]
        )
    else:
        not_included.append(
            "cyclic, swashplate, vane, or reaction-torque actuation models"
        )

    controller_payload: dict[str, Any] = {
        "position_kp": position_kp.tolist(),
        "velocity_kd": velocity_kd.tolist(),
        "attitude_kp": attitude_kp.tolist(),
        "angular_rate_kd": angular_rate_kd.tolist(),
        "motor_time_constant_s": motor_time_constant_s,
        "maximum_horizontal_acceleration_m_s2": maximum_horizontal_acceleration_m_s2,
        "maximum_vertical_acceleration_m_s2": maximum_vertical_acceleration_m_s2,
        "controller_status": "reference_controller_not_flight_qualified",
    }
    if use_attitude_actuators:
        controller_payload.update(
            {
                "attitude_actuation": attitude["mode"],
                "attitude_actuator_time_constant_s": attitude_actuator_time_constant_s,
                "max_roll_torque_nm": float(attitude["max_roll_torque_nm"]),
                "max_pitch_torque_nm": float(attitude["max_pitch_torque_nm"]),
                "max_yaw_torque_nm": float(attitude["max_yaw_torque_nm"]),
                "defaults_applied": list(attitude.get("defaults_applied") or []),
                "mixer": "collective_thrust_plus_estimated_attitude_actuators",
            }
        )

    result = FlightSimulationReport(
        fidelity=report_fidelity,
        physical_validation=False,
        passed=all(item.passed for item in findings),
        sizing_artifact_sha256=sizing.artifact_sha256,
        scenario=scenario,
        controller=controller_payload,
        rigid_body={
            "mass_kg": mass,
            "inertia_kg_m2": inertia.tolist(),
            "motor_radius_m": motor_radius,
            "rotor_count": count,
            "rotor_thrust_limit_each_n": rotor_limit,
            "rotor_positions_xy_m": [list(item) for item in rotor_positions],
            "spin_directions": spin_directions,
            "drag_coefficient": cd,
            "air_density_kg_m3": rho,
            "inertia_status": "estimated_from_mass_and_motor_radius",
            "integrator": "lie_euler_so3_semi_implicit",
            "attitude_representation": "SO(3)_matrix_exponential",
            "euler_export": "XYZ_intrinsic_for_metrics_only",
            "fidelity": fidelity_tag,
            "attitude_actuation": attitude["mode"],
            "physical_validation": False,
        },
        metrics=metrics,
        findings=findings,
        trace=trace,
        trace_sha256=trace_hash,
        termination_reason=termination_reason,
        not_included=not_included,
    )
    result.artifact_sha256 = _sha256(result.model_dump(mode="json", exclude={"artifact_sha256"}))
    return result


__all__ = [
    "FlightMetrics",
    "FlightScenario",
    "FlightSimulationReport",
    "FlightTraceFrame",
    "WindTunnelPoint",
    "WindTunnelReport",
    "analytical_wind_tunnel",
    "simulate_multirotor_6dof",
]
