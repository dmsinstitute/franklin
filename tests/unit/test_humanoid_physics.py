"""The three that block a humanoid, and the second tier behind them.

Each of these pins a claim that has an independently checkable answer — a
closed-form solution, a textbook worked example, or an invariant like
equilibrium. A simulation that agrees with nothing is not evidence, and these
modules exist to be believed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware.catalogue import resolve_material

ALUMINIUM = "6061-T6 aluminium"


# -- control ---------------------------------------------------------------- #


class TestBalanceController:
    def test_friction_cone_rays_lie_on_the_cone(self) -> None:
        """A ray outside the cone would let the solver slide the foot."""

        from physical_agent.hardware.wbc import friction_basis

        friction = 0.7
        basis = friction_basis(np.array([0.0, 0.0, 1.0]), friction)
        for index in range(basis.shape[1]):
            ray = basis[:, index] / np.linalg.norm(basis[:, index])
            assert math.acos(ray[2]) == pytest.approx(math.atan(friction), abs=1e-9)

    def test_a_vertical_wrench_splits_evenly_between_symmetric_contacts(self) -> None:
        from physical_agent.hardware.wbc import ContactSample, distribute_contact_forces

        contacts = [
            ContactSample(body="l", position_m=(-0.1, 0.0, 0.0)),
            ContactSample(body="r", position_m=(0.1, 0.0, 0.0)),
        ]
        forces, achieved, residual = distribute_contact_forces(
            contacts, np.array([0, 0, 600.0, 0, 0, 0]), np.array([0.0, 0.0, 0.9])
        )
        assert residual == pytest.approx(0.0, abs=1e-6)
        assert forces[0][2] == pytest.approx(300.0, rel=1e-6)
        assert forces[1][2] == pytest.approx(300.0, rel=1e-6)
        assert achieved[2] == pytest.approx(600.0, rel=1e-6)

    def test_a_wrench_outside_friction_leaves_a_residual(self) -> None:
        """The honest answer to "can it hold this" is sometimes no."""

        from physical_agent.hardware.wbc import ContactSample, distribute_contact_forces

        contacts = [ContactSample(body="l", position_m=(0.0, 0.0, 0.0), friction=0.7)]
        _forces, achieved, residual = distribute_contact_forces(
            contacts, np.array([2000.0, 0, 600.0, 0, 0, 0]), np.zeros(3)
        )
        assert residual > 1.0
        # It supplies what friction allows and no more.
        assert achieved[0] < 2000.0

    def test_the_divergent_component_leads_the_centre_of_mass(self) -> None:
        from physical_agent.hardware.wbc import GRAVITY, divergent_component

        height = 0.9
        dcm, omega = divergent_component(
            np.array([0.0, 0.0, height]), np.array([0.5, 0.0, 0.0]), height
        )
        assert omega == pytest.approx(math.sqrt(GRAVITY / height))
        assert dcm[0] == pytest.approx(0.5 / omega)

        at_rest, _ = divergent_component(
            np.array([0.0, 0.0, height]), np.zeros(3), height
        )
        assert at_rest[0] == pytest.approx(0.0)

    def test_the_controller_is_registered_but_not_imposed(self) -> None:
        """A controller that appears without being asked for is the fiction
        the adapter seam exists to prevent."""

        from physical_agent.hardware.locomotion_research import list_balance_adapters

        adapters = {item["adapter_id"]: item["active"] for item in list_balance_adapters()}
        assert "franklin.balance.centroidal_torque.v1" in adapters
        assert adapters["franklin.balance.centroidal_torque.v1"] is False
        assert adapters["franklin.balance.null.v1"] is True


@pytest.mark.slow
class TestClosedLoop:
    """The loop the zero-moment-point judge was missing an end of."""

    @pytest.fixture(scope="class")
    def stander(self):
        pytest.importorskip("mujoco")
        from physical_agent.hardware.articulated_structure import (
            compile_articulated_structure,
        )

        def box(ident, name, size, position, mass, sites):
            return {
                "id": ident, "name": name, "material": ALUMINIUM,
                "mass_kg": mass, "mass_status": "declared",
                "solids": [
                    {
                        "shape": "box", "size_m": list(size),
                        "position_m": list(position),
                        "rotation_euler_xyz_rad": [0, 0, 0],
                    }
                ],
                "sites": sites,
            }

        def site(ident, position, z_axis):
            return {
                "id": ident, "position_m": list(position),
                "x_axis": [1, 0, 0], "z_axis": list(z_axis),
            }

        assembly, _ = compile_articulated_structure(
            {
                "id": "stander", "name": "Stander", "root_link": "torso",
                "free_standing": True,
                "root_transform": {
                    "position_m": [0, 0, 0.62], "rotation_euler_xyz_rad": [0, 0, 0],
                },
                "links": [
                    box("torso", "Torso", (0.18, 0.12, 0.30), (0, 0, 0), 8.0,
                        [site("hip_l", (0, 0.07, -0.15), (0, 0, -1)),
                         site("hip_r", (0, -0.07, -0.15), (0, 0, -1))]),
                    box("leg_l", "Left leg", (0.06, 0.06, 0.44), (0, 0, -0.22), 2.0,
                        [site("top", (0, 0, 0), (0, 0, 1)),
                         site("ankle", (0, 0, -0.44), (0, 0, -1))]),
                    box("leg_r", "Right leg", (0.06, 0.06, 0.44), (0, 0, -0.22), 2.0,
                        [site("top", (0, 0, 0), (0, 0, 1)),
                         site("ankle", (0, 0, -0.44), (0, 0, -1))]),
                    box("foot_l", "Left foot", (0.20, 0.10, 0.03), (0.03, 0, -0.015),
                        0.6, [site("top", (0, 0, 0), (0, 0, 1))]),
                    box("foot_r", "Right foot", (0.20, 0.10, 0.03), (0.03, 0, -0.015),
                        0.6, [site("top", (0, 0, 0), (0, 0, 1))]),
                ],
                "joints": [
                    {"id": "j1", "parent": "torso", "parent_site": "hip_l",
                     "child": "leg_l", "child_site": "top", "kind": "fixed",
                     "limits": [0, 0], "pose": 0},
                    {"id": "j2", "parent": "torso", "parent_site": "hip_r",
                     "child": "leg_r", "child_site": "top", "kind": "fixed",
                     "limits": [0, 0], "pose": 0},
                    {"id": "j3", "parent": "leg_l", "parent_site": "ankle",
                     "child": "foot_l", "child_site": "top", "kind": "revolute",
                     "limits": [-0.5, 0.5], "pose": 0},
                    {"id": "j4", "parent": "leg_r", "parent_site": "ankle",
                     "child": "foot_r", "child_site": "top", "kind": "revolute",
                     "limits": [-0.5, 0.5], "pose": 0},
                ],
            }
        )
        return assembly

    def test_undisturbed_it_holds_and_the_judge_agrees(self, stander) -> None:
        from physical_agent.hardware.wbc import run_balance_controller

        report = run_balance_controller(stander, duration_s=0.8, torque_limit_nm=300.0)
        assert report["ok"] is True
        assert report["maximum_tilt_deg"] < 1.0
        assert report["saturated_tick_count"] == 0
        # The verdict comes from the existing judge, on a trajectory the
        # controller produced — that is the loop closing.
        assert report["dynamic_balance"]["ok"] is True
        assert report["dynamic_balance"]["minimum_margin_m"] > 0.0

    def test_a_hard_enough_push_puts_it_over(self, stander) -> None:
        from physical_agent.hardware.wbc import run_balance_controller

        report = run_balance_controller(
            stander, duration_s=1.0, push_n=(400.0, 0.0, 0.0), torque_limit_nm=300.0
        )
        assert report["ok"] is False
        assert report["fell_over"] is True
        assert "fell" in report["detail"]

    def test_the_recovery_envelope_is_graded_not_a_cliff(self, stander) -> None:
        """A controller that only ever passes or explodes is not controlling."""

        from physical_agent.hardware.wbc import run_balance_controller

        margins = []
        for push in (0.0, 10.0, 20.0):
            report = run_balance_controller(
                stander, duration_s=0.8, push_n=(push, 0.0, 0.0),
                torque_limit_nm=300.0,
            )
            assert report["ok"] is True, f"{push} N should still be recoverable"
            margins.append(report["dynamic_balance"]["minimum_margin_m"])
        assert margins[0] > margins[1] > margins[2], margins

    def test_a_bolted_assembly_is_refused(self, stander) -> None:
        from physical_agent.hardware.wbc import run_balance_controller

        bolted = stander.model_copy(deep=True)
        bolted.free_standing = False
        with pytest.raises(ValueError, match="does not fall over"):
            run_balance_controller(bolted, duration_s=0.2)


# -- fatigue and impact ----------------------------------------------------- #


class TestLoadSpectrum:
    def test_rainflow_matches_the_astm_worked_example(self) -> None:
        """ASTM E1049 figure 6: four cycles from nine reversals."""

        from physical_agent.hardware.loads import rainflow_cycles

        cycles = rainflow_cycles([-2, 1, -3, 5, -1, 3, -4, 4, -2])
        assert sum(item.count for item in cycles) == pytest.approx(4.0)
        ranges = sorted(round(2 * item.amplitude, 6) for item in cycles)
        assert ranges == [3.0, 4.0, 4.0, 6.0, 8.0, 8.0, 9.0]

    def test_small_oscillations_on_a_large_one_are_counted(self) -> None:
        """Max-minus-min would see one cycle and understate the damage."""

        from physical_agent.hardware.loads import rainflow_cycles

        history = [0, 10, 8, 9, 7, 8, 6, 0]
        cycles = rainflow_cycles(history)
        assert len(cycles) > 1
        assert max(item.amplitude for item in cycles) == pytest.approx(5.0)
        assert min(item.amplitude for item in cycles) < 1.5

    def test_aluminium_has_no_endurance_limit_and_steel_does(self) -> None:
        """The fact that gets forgotten when a part is checked against yield."""

        from physical_agent.hardware.loads import cycles_to_failure, endurance_limit_pa

        steel = endurance_limit_pa("4140 steel")
        aluminium = endurance_limit_pa(ALUMINIUM)
        assert steel["has_endurance_limit"] is True
        assert aluminium["has_endurance_limit"] is False

        low = 40e6
        assert low < steel["endurance_limit_pa"]
        assert math.isinf(cycles_to_failure(low, steel))
        assert math.isfinite(cycles_to_failure(low, aluminium))
        assert "NO endurance limit" in aluminium["note"]

    def test_the_knockdowns_are_applied_and_named(self) -> None:
        from physical_agent.hardware.loads import endurance_limit_pa

        polished = endurance_limit_pa(ALUMINIUM, surface="polished", reliability=0.50)
        printed = endurance_limit_pa(ALUMINIUM, surface="as_printed", reliability=0.99)
        assert printed["endurance_limit_pa"] < polished["endurance_limit_pa"]
        assert polished["endurance_limit_pa"] == pytest.approx(
            polished["uncorrected_pa"]
        )

    def test_impact_turns_a_static_load_into_the_real_one(self) -> None:
        from physical_agent.hardware.loads import impact_factor

        assert impact_factor("standing")["factor"] == 1.0
        assert impact_factor("running")["factor"] > 2.0
        assert impact_factor("stumble_recovery")["factor"] > impact_factor("walking")["factor"]
        assert impact_factor("nonsense")["status"] == "missing"

    def test_a_case_that_reaches_ultimate_is_an_overload_not_a_life(self) -> None:
        """Burying a static failure inside a fatigue sum would hide it."""

        from physical_agent.hardware.loads import DutyCase, endurance_limit_pa, miner_damage

        curve = endurance_limit_pa(ALUMINIUM)
        cases = [DutyCase(id="stumble", activity="stumble_recovery", cycles=10,
                          peak_load=180.0)]
        result = miner_damage(cases, curve, stress_per_load=2e6)
        assert result["passed"] is False
        assert result["static_overload_cases"] == ["stumble"]
        assert "breaks the first time" in result["overload_detail"]

    def test_damage_accumulates_and_names_the_dominant_case(self) -> None:
        from physical_agent.hardware.loads import DutyCase, endurance_limit_pa, miner_damage

        curve = endurance_limit_pa(ALUMINIUM)
        cases = [
            DutyCase(id="walk", activity="walking", cycles=2_000_000, peak_load=60.0),
            DutyCase(id="stand", activity="standing", cycles=100_000, peak_load=20.0),
        ]
        result = miner_damage(cases, curve, stress_per_load=2.0e6)
        assert result["damage"] > 0
        assert result["dominant_case"] == "walk"
        assert sum(row["damage_fraction"] for row in result["cases"]) == pytest.approx(
            1.0, abs=1e-3
        )

    def test_the_bearing_equivalent_load_weights_the_peaks(self) -> None:
        """A cube law means a rare heavy cycle counts far more than its share."""

        from physical_agent.hardware.loads import DutyCase, bearing_equivalent_load

        mild = bearing_equivalent_load(
            [DutyCase(id="a", activity="standing", cycles=1000, peak_load=100.0)]
        )
        spiky = bearing_equivalent_load(
            [
                DutyCase(id="a", activity="standing", cycles=990, peak_load=100.0),
                DutyCase(id="b", activity="standing", cycles=10, peak_load=500.0),
            ]
        )
        assert spiky["equivalent_load"] > mild["equivalent_load"]

    def test_an_underpreloaded_bolt_fails_by_separating(self) -> None:
        """It has the *lower* alternating stress and is far more dangerous."""

        from physical_agent.hardware.loads import fastener_fatigue

        tight = fastener_fatigue(8000.0, 2000.0, thread="M6")
        loose = fastener_fatigue(400.0, 2000.0, thread="M6")
        assert tight["passed"] is True
        assert loose["passed"] is False
        assert loose["goodman_utilisation"] < tight["goodman_utilisation"]
        assert loose["separation_safety_factor"] < 1.0
        assert "separates" in loose["detail"]


# -- solid finite elements -------------------------------------------------- #


class TestSolidFea:
    @pytest.fixture(scope="class")
    def cantilever(self):
        from physical_agent.hardware.solids import Solid, Transform

        return [
            Solid(
                shape="box", size_m=(0.20, 0.02, 0.02),
                transform=Transform(position_m=(0.10, 0, 0)), material=ALUMINIUM,
            )
        ]

    def _solve(self, block, voxel):
        from physical_agent.hardware.fea_solid import Region, SolidLoad, solve_solid

        return solve_solid(
            block, ALUMINIUM, voxel_m=voxel,
            fixed=[Region(id="root", minimum_m=(-voxel, -0.05, -0.05),
                          maximum_m=(voxel * 0.5, 0.05, 0.05))],
            loads=[SolidLoad(region="tip", force_n=(0, 0, -200.0))],
            regions=[Region(id="tip", minimum_m=(0.20 - voxel * 0.5, -0.05, -0.05),
                            maximum_m=(0.20 + voxel, 0.05, 0.05))],
        )

    def test_it_converges_upward_toward_the_beam_solution(self, cantilever) -> None:
        """Constant-strain tets are over-stiff, so a coarse mesh must be *under*
        the closed form and approach it from below as it refines. A solve that
        overshoots is a solve with a bug in it."""

        modulus = resolve_material(ALUMINIUM).youngs_modulus_pa
        second_moment = 0.02 * 0.02**3 / 12
        closed_form = 200.0 * 0.20**3 / (3 * modulus * second_moment)

        tips = [self._solve(cantilever, voxel)["max_displacement_m"]
                for voxel in (0.005, 0.004, 0.0025)]
        assert tips[0] < tips[1] < tips[2] < closed_form
        assert tips[-1] > 0.85 * closed_form, "should be within 15% by 2.5 mm"

    def test_the_mesher_honours_subtractive_geometry(self, cantilever) -> None:
        """A hole in the part has to be a hole in the mesh."""

        from physical_agent.hardware.fea_solid import voxel_mesh
        from physical_agent.hardware.solids import Solid, Transform

        bored = cantilever + [
            Solid(
                shape="cylinder", radius_m=0.006, height_m=0.05,
                transform=Transform(position_m=(0.10, 0, 0)),
                material=ALUMINIUM, operation="cut",
            )
        ]
        _n, _e, solid = voxel_mesh(cantilever, voxel_m=0.0025)
        _n2, _e2, holed = voxel_mesh(bored, voxel_m=0.0025)
        assert holed.element_count < solid.element_count
        assert holed.mesh_volume_m3 < solid.mesh_volume_m3

    def test_a_region_thinner_than_a_voxel_is_refused(self, cantilever) -> None:
        from physical_agent.hardware.fea_solid import Region, SolidLoad, solve_solid

        with pytest.raises(ValueError, match="no mesh node"):
            solve_solid(
                cantilever, ALUMINIUM, voxel_m=0.005,
                fixed=[Region(id="root", minimum_m=(-0.005, -0.05, -0.05),
                              maximum_m=(0.002, 0.05, 0.05))],
                loads=[SolidLoad(region="tip", force_n=(0, 0, -100.0))],
                # Falls strictly between the node planes at 0.195 and 0.200.
                regions=[Region(id="tip", minimum_m=(0.1965, -0.05, -0.05),
                                maximum_m=(0.1985, 0.05, 0.05))],
            )

    def test_an_unrestrained_solid_is_refused(self, cantilever) -> None:
        from physical_agent.hardware.fea_solid import Region, SolidLoad, solve_solid

        with pytest.raises(ValueError, match="contains no mesh node|unrestrained"):
            solve_solid(
                cantilever, ALUMINIUM, voxel_m=0.005,
                fixed=[Region(id="nowhere", minimum_m=(9.0, 9.0, 9.0),
                              maximum_m=(9.1, 9.1, 9.1))],
                loads=[SolidLoad(region="tip", force_n=(0, 0, -100.0))],
                regions=[Region(id="tip", minimum_m=(0.19, -0.05, -0.05),
                                maximum_m=(0.21, 0.05, 0.05))],
            )

    def test_too_fine_a_mesh_is_refused_before_it_runs(self, cantilever) -> None:
        from physical_agent.hardware.fea_solid import voxel_mesh

        with pytest.raises(ValueError, match="past the"):
            voxel_mesh(cantilever, voxel_m=0.0002)

    def test_the_report_says_the_boundary_is_stair_stepped(self, cantilever) -> None:
        result = self._solve(cantilever, 0.005)
        assert "stair-stepped" in " ".join(result["not_included"])
        assert result["p95_von_mises_pa"] <= result["max_von_mises_pa"]
        assert "95th percentile" in result["scope"]


# -- second tier ------------------------------------------------------------ #


class TestActuatorPhysics:
    def test_the_envelope_has_both_branches(self) -> None:
        from physical_agent.hardware.actuator_physics import torque_speed_envelope

        envelope = torque_speed_envelope(
            torque_constant_nm_per_a=0.091, resistance_ohm=0.15,
            bus_voltage_v=48.0, current_limit_a=40.0,
        )
        assert envelope["stall_torque_nm"] == pytest.approx(0.091 * 40.0)
        assert envelope["no_load_speed_rad_s"] == pytest.approx(48.0 / 0.091)
        assert envelope["corner_speed_rad_s"] == pytest.approx(
            (48.0 - 40.0 * 0.15) / 0.091
        )
        limits = {item["limited_by"] for item in envelope["envelope"]}
        assert limits == {"driver_current", "bus_voltage"}

    def test_a_point_past_the_corner_is_refused_with_the_voltage_it_needs(self) -> None:
        from physical_agent.hardware.actuator_physics import (
            check_operating_point,
            torque_speed_envelope,
        )

        envelope = torque_speed_envelope(
            torque_constant_nm_per_a=0.091, resistance_ohm=0.15,
            bus_voltage_v=48.0, current_limit_a=40.0,
        )
        assert check_operating_point(envelope, 3.0, 400.0)["feasible"] is True
        far = check_operating_point(envelope, 3.0, 500.0)
        assert far["feasible"] is False
        assert far["limited_by"] == "bus_voltage"
        assert far["required_bus_voltage_v"] > 48.0

    def test_reflected_inertia_grows_as_the_square_of_the_ratio(self) -> None:
        """Torque grows linearly; that asymmetry is the direct-drive argument."""

        from physical_agent.hardware.actuator_physics import transparency

        rotor = 1.5e-4
        direct = transparency(rotor_inertia_kg_m2=rotor, ratio=1, forward_efficiency=1.0)
        geared = transparency(
            rotor_inertia_kg_m2=rotor, ratio=100, forward_efficiency=0.75
        )
        assert geared["reflected_inertia_kg_m2"] == pytest.approx(rotor * 100**2)
        assert geared["reflected_inertia_kg_m2"] / direct["reflected_inertia_kg_m2"] == (
            pytest.approx(10000.0)
        )

    def test_a_worm_drive_is_not_backdrivable_at_any_torque(self) -> None:
        from physical_agent.hardware.actuator_physics import transparency

        worm = transparency(
            rotor_inertia_kg_m2=1e-4, ratio=40, forward_efficiency=0.45
        )
        assert worm["backdrivable"] is False
        assert worm["back_driving_efficiency"] == 0.0
        assert "self-locks" in worm["detail"]

        cycloidal = transparency(
            rotor_inertia_kg_m2=1e-4, ratio=29, forward_efficiency=0.82
        )
        assert cycloidal["backdrivable"] is True

    def test_regeneration_is_asymmetric_and_never_breaks_even(self) -> None:
        from physical_agent.hardware.actuator_physics import regeneration

        steps = 400
        times = np.linspace(0, 1, steps)
        torque = np.full(steps, 40.0)
        speed = 2.0 * np.sin(2 * np.pi * times)
        result = regeneration(
            joint_torque_nm=torque.tolist(), joint_speed_rad_s=speed.tolist(),
            timestep_s=1 / steps,
        )
        assert result["regenerated_energy_j"] > 0
        # Losses apply in both directions, so recovery is always below unity.
        assert result["regeneration_fraction"] < 1.0
        assert result["net_energy_j"] > 0

    def test_a_pack_that_cannot_absorb_needs_a_brake_resistor(self) -> None:
        from physical_agent.hardware.actuator_physics import regeneration

        steps = 200
        result = regeneration(
            joint_torque_nm=[300.0] * steps,
            joint_speed_rad_s=[-20.0] * steps,
            timestep_s=0.001,
            pack_capacity_ah=2.0,
            pack_max_charge_c=0.3,
        )
        assert result["brake_resistor_required"] is True
        assert result["brake_resistor_w"] > 0
        assert "brake resistor" in result["detail"]

    def test_a_series_spring_costs_bandwidth_and_can_bottom_out(self) -> None:
        from physical_agent.hardware.actuator_physics import series_elasticity

        soft = series_elasticity(
            {"id": "soft", "stiffness_nm_per_rad": 200.0, "travel_rad": 0.2},
            link_inertia_kg_m2=0.08, reflected_inertia_kg_m2=1.5,
            peak_torque_nm=120.0,
        )
        stiff = series_elasticity(
            {"id": "stiff", "stiffness_nm_per_rad": 3000.0, "travel_rad": 0.2},
            link_inertia_kg_m2=0.08, reflected_inertia_kg_m2=1.5,
            peak_torque_nm=120.0,
        )
        assert stiff["load_natural_frequency_hz"] > soft["load_natural_frequency_hz"]
        assert stiff["torque_resolution_nm"] > soft["torque_resolution_nm"]
        assert soft["bottoms_out"] is True and soft["ok"] is False
        assert "solid link" in soft["detail"]


class TestEstimation:
    def test_unaided_inertial_position_error_grows_faster_than_time_squared(self) -> None:
        """The double integral of a *constant* bias is t². The tilt error is not
        constant — it grows as the gyro drifts, and gravity leaks through it — so
        the real divergence is worse than t². That is the whole reason an IMU
        cannot hold a base pose for more than a step."""

        from physical_agent.hardware.estimation import imu_error_budget

        one = imu_error_budget("industrial_mems", 1.0)["position_error_m"]
        two = imu_error_budget("industrial_mems", 2.0)["position_error_m"]
        assert two / one > 4.0

        # And the tilt term is what makes it so: at longer horizons it takes over.
        long_run = imu_error_budget("industrial_mems", 30.0)
        assert long_run["dominant_term"] == "gravity leaking through tilt error"

    def test_grade_changes_the_answer_by_orders_of_magnitude(self) -> None:
        from physical_agent.hardware.estimation import imu_error_budget

        consumer = imu_error_budget("consumer_mems", 10.0)["attitude_error_deg"]
        tactical = imu_error_budget("tactical_mems", 10.0)["attitude_error_deg"]
        assert consumer > 10 * tactical

    def test_contact_detection_has_hysteresis(self) -> None:
        """A single threshold chatters at lift-off and poisons the estimate."""

        from physical_agent.hardware.estimation import detect_contacts

        # Unloading: stays latched below the on-threshold.
        held = detect_contacts(
            {"foot": 60.0}, body_weight_n=600.0, previous={"foot": True}
        )[0]
        assert held.in_contact is True

        # Re-loading from off at the same force: not yet latched.
        lifting = detect_contacts(
            {"foot": 60.0}, body_weight_n=600.0, previous={"foot": False}
        )[0]
        assert lifting.in_contact is False

    def test_a_thresholdless_detector_is_refused(self) -> None:
        from physical_agent.hardware.estimation import detect_contacts

        with pytest.raises(ValueError, match="hysteresis"):
            detect_contacts(
                {"foot": 100.0}, body_weight_n=600.0,
                on_threshold=0.1, off_threshold=0.1,
            )

    def test_slip_usually_dominates_leg_odometry(self) -> None:
        from physical_agent.hardware.estimation import leg_odometry_covariance

        result = leg_odometry_covariance(
            joint_count=3, encoder_resolution_rad=2 * math.pi / 16384,
            leg_length_m=0.8, foot_slip_m=0.004,
        )
        assert result["dominant_term"] == "foot_slip"


class TestFunctionalSafety:
    def test_a_software_torque_limit_is_not_safe_torque_off(self) -> None:
        """It runs on the same processor as the fault it protects against."""

        from physical_agent.hardware.functional_safety import SafetyFunction

        software = SafetyFunction(
            id="sto", hazard="unexpected motion", kind="sto", category="3",
            diagnostic_coverage="high", channels=2, cross_monitored=True,
            hardware_enforced=False,
        )
        assessment = software.assess()
        assert assessment["achieved_performance_level"] == "e"
        assert assessment["met"] is False
        assert any("hardware" in item for item in assessment["problems"])

        hardware = software.model_copy(update={"hardware_enforced": True})
        assert hardware.assess()["met"] is True

    def test_a_single_channel_cannot_claim_category_three(self) -> None:
        from physical_agent.hardware.functional_safety import SafetyFunction

        assessment = SafetyFunction(
            id="es", hazard="h", kind="emergency_stop", category="3",
            channels=1, cross_monitored=False, hardware_enforced=True,
        ).assess()
        assert assessment["met"] is False
        assert any("channel" in item for item in assessment["problems"])

    def test_speed_limits_use_declared_contact_limits(self) -> None:
        """The limits are arguments, not a shipped body model: this tree does
        not carry one, and an invented safety limit is the worst kind."""

        from physical_agent.hardware.functional_safety import (
            transferred_energy_speed_limit,
        )

        tolerant = transferred_energy_speed_limit(
            effective_mass_kg=8.0, permitted_force_n=140.0,
            region_stiffness_n_per_m=25_000.0, region_label="torso contact",
        )
        sensitive = transferred_energy_speed_limit(
            effective_mass_kg=8.0, permitted_force_n=65.0,
            region_stiffness_n_per_m=75_000.0, region_label="sensitive contact",
        )
        assert sensitive["speed_limit_m_s"] < tolerant["speed_limit_m_s"]
        assert tolerant["limits_status"] == "declared"
        assert "nothing here is a certification" in tolerant["scope"]

    def test_an_unsupplied_contact_limit_is_unevaluated_not_defaulted(self) -> None:
        from physical_agent.hardware.editor import EditSession
        from physical_agent.hardware.functional_safety import check_functional_safety
        from physical_agent.hardware.samples import build_sample

        session = EditSession()
        session.replace_assembly(build_sample("robot-arm"))
        report = check_functional_safety(session.assembly)
        assert report["speed_limit"] is None
        assert "unevaluated" in report["speed_limit_status"]

    def test_a_design_with_no_functions_is_not_reported_safe(self) -> None:
        from physical_agent.hardware.editor import EditSession
        from physical_agent.hardware.functional_safety import check_functional_safety
        from physical_agent.hardware.samples import build_sample

        session = EditSession()
        session.replace_assembly(build_sample("robot-arm"))
        report = check_functional_safety(session.assembly)
        assert report["ok"] is False
        assert report["status"] == "no_safety_architecture"
        assert any("safe-torque-off" in item for item in report["architecture_gaps"])


class TestToolAccuracy:
    def _sources(self):
        return [
            {
                "joint": f"j{index}",
                "encoder_resolution_rad": 2 * math.pi / 16384,
                "backlash_rad": math.radians(3 / 60),
                "axis_misalignment_rad": math.radians(0.1),
                "zero_offset_rad": math.radians(0.05),
                "link_length_error_m": 1e-4,
                "lever_arm_m": lever,
            }
            for index, lever in enumerate((0.8, 0.6, 0.35, 0.1))
        ]

    def test_accuracy_is_far_worse_than_repeatability(self) -> None:
        """Conflating them is the classic error; they are an order apart."""

        from physical_agent.hardware.accuracy import tool_accuracy

        result = tool_accuracy(self._sources())
        assert result["accuracy_m"] > result["repeatability_m"]
        assert result["accuracy_to_repeatability_ratio"] > 2.0
        assert result["worst_case_m"] > result["accuracy_m"]

    def test_the_longest_lever_dominates(self) -> None:
        from physical_agent.hardware.accuracy import tool_accuracy

        assert tool_accuracy(self._sources())["dominant_joint"] == "j0"

    def test_calibration_removes_most_of_the_systematic_error(self) -> None:
        from physical_agent.hardware.accuracy import tool_accuracy

        raw = tool_accuracy(self._sources())
        calibrated = tool_accuracy(self._sources(), calibrated=True)
        assert calibrated["accuracy_m"] < raw["accuracy_m"]
        assert calibrated["repeatability_m"] == pytest.approx(raw["repeatability_m"])

    def test_the_calibration_plan_scales_with_the_joint_count(self) -> None:
        from physical_agent.hardware.accuracy import calibration_plan
        from physical_agent.hardware.editor import EditSession
        from physical_agent.hardware.samples import build_sample

        session = EditSession()
        session.replace_assembly(build_sample("robot-arm"))
        plan = calibration_plan(session.assembly)
        assert plan["unknown_count"] == plan["joint_count"] * 4
        assert plan["recommended_poses"] > plan["minimum_poses"]
        assert "cannot measure its own error" in plan["measurement"]


class TestHands:
    def test_the_capstan_equation_is_the_capstan_equation(self) -> None:
        from physical_agent.hardware.hands import capstan_efficiency

        result = capstan_efficiency(
            {"id": "t", "wrap_angles_rad": [math.pi / 2] * 3, "friction": 0.2}
        )
        # Rounded for reporting; the equation is what is under test.
        assert result["efficiency"] == pytest.approx(
            math.exp(-0.2 * 3 * math.pi / 2), rel=1e-4
        )
        assert result["loss_fraction"] > 0.6

    def test_two_opposed_fingertips_are_not_force_closure(self) -> None:
        """They cannot resist a moment about the line joining them."""

        from physical_agent.hardware.hands import grasp_quality

        two = grasp_quality(
            [
                {"id": "a", "position_m": (0.03, 0, 0), "normal": (-1, 0, 0)},
                {"id": "b", "position_m": (-0.03, 0, 0), "normal": (1, 0, 0)},
            ]
        )
        assert two["rank"] == 5
        assert two["force_closure"] is False

        three = grasp_quality(
            [
                {"id": "a", "position_m": (0.03, 0, 0), "normal": (-1, 0, 0)},
                {"id": "b", "position_m": (-0.03, 0, 0), "normal": (1, 0, 0)},
                {"id": "c", "position_m": (0, 0.03, 0), "normal": (0, -1, 0)},
            ]
        )
        assert three["rank"] == 6
        assert three["force_closure"] is True
        assert three["quality"] > 0

    def test_a_single_contact_is_refused(self) -> None:
        from physical_agent.hardware.hands import grasp_quality

        result = grasp_quality([{"id": "a", "position_m": (0, 0, 0), "normal": (0, 0, 1)}])
        assert result["force_closure"] is False

    def test_acceleration_is_the_term_that_gets_left_out(self) -> None:
        from physical_agent.hardware.hands import pinch_force_required

        still = pinch_force_required(object_mass_kg=1.0, friction=1.1)
        moving = pinch_force_required(
            object_mass_kg=1.0, friction=1.1, acceleration_m_s2=10.0
        )
        assert moving["required_normal_force_n"] > still["required_normal_force_n"]
        assert moving["acceleration_penalty"] > 1.5

    def test_an_underactuated_finger_that_cannot_beat_its_spring_says_so(self) -> None:
        from physical_agent.hardware.hands import underactuated_distribution

        result = underactuated_distribution(
            [
                {"id": "proximal", "length_m": 0.05, "pulley_radius_m": 0.008},
                {"id": "distal", "length_m": 0.03, "pulley_radius_m": 0.002,
                 "return_spring_nm": 0.5},
            ],
            tendon_tension_n=50.0,
        )
        assert result["ok"] is False
        assert "distal" in result["detail"]

    def test_a_hand_reports_both_reasons_it_can_fail(self) -> None:
        from physical_agent.hardware.hands import analyse_hand

        result = analyse_hand(
            routes=[{"id": "t", "wrap_angles_rad": [math.pi / 2] * 3, "friction": 0.2}],
            finger=[{"id": "p", "length_m": 0.05, "pulley_radius_m": 0.008}],
            contacts=[
                {"id": "a", "position_m": (0.03, 0, 0), "normal": (-1, 0, 0)},
                {"id": "b", "position_m": (-0.03, 0, 0), "normal": (1, 0, 0)},
            ],
            object_mass_kg=2.0,
        )
        # Two opposed fingertips are not force closed, whatever the squeeze.
        assert result["ok"] is False
        assert result["grasp"]["force_closure"] is False
        assert "force closed" in result["detail"]
