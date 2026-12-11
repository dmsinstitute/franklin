"""The MCP transport, driven by a real in-memory MCP client.

The transport is deliberately thin, so these tests check binding and shape:
that the tools exist, are discoverable, carry schemas, and round-trip JSON.
The rules they enforce are tested in ``test_agent_session.py`` without MCP.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session

from physical_agent.mcp_server import SERVER_INSTRUCTIONS, build_server
from physical_agent.sim import BlockMoveScene, block_move_contract
from physical_agent.sim.engine import MuJoCoEngine
from physical_agent.task.planner import plan_block_move

pytestmark = pytest.mark.slow


async def _call(client, name: str, arguments: dict | None = None) -> dict:
    result = await client.call_tool(name, arguments or {})
    return json.loads(result.content[0].text)


def _agent_structure() -> dict:
    def link(link_id: str, site_id: str, site_z: float) -> dict:
        return {
            "id": link_id,
            "name": link_id.title(),
            "material": "6061-T6 aluminium",
            "solids": [
                {
                    "shape": "box",
                    "size_m": [0.08, 0.08, 0.30],
                    "position_m": [0.0, 0.0, 0.0],
                    "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                }
            ],
            "sites": [
                {
                    "id": site_id,
                    "position_m": [0.0, 0.0, 0.15 * site_z],
                    "x_axis": [1.0, 0.0, 0.0],
                    "z_axis": [0.0, 0.0, site_z],
                }
            ],
        }

    return {
        "id": "mcp_agent_structure",
        "name": "MCP agent structure",
        "root_link": "root",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.15],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "links": [link("root", "distal", 1.0), link("child", "proximal", -1.0)],
        "joints": [
            {
                "id": "root_child",
                "parent": "root",
                "parent_site": "distal",
                "child": "child",
                "child_site": "proximal",
                "kind": "revolute",
                "limits": [-1.0, 1.0],
                "pose": 0.0,
            }
        ],
    }


def _agent_actuation() -> dict:
    return {
        "id": "mcp_agent_actuation",
        "name": "MCP agent actuation",
        "coverage_required": True,
        "actuators": [
            {
                "id": "effort_source",
                "name": "Declared rotary effort source",
                "rated_torque_nm": 0.6,
                "peak_torque_nm": 0.9,
                "max_speed_rad_s": 70.0,
                "rotor_inertia_kg_m2": 0.00002,
                "capability_status": "declared",
            }
        ],
        "stages": [
            {
                "id": "reduction",
                "kind": "rotary_ratio",
                "technology": "agent_selected_reducer",
                "ratio": 80.0,
                "efficiency": 0.82,
                "capability_status": "estimated",
            },
            {
                "id": "elastic_element",
                "kind": "elastic",
                "technology": "agent_selected_spring",
                "domain": "rotary",
                "efficiency": 0.99,
                "joint_side_stiffness": 100.0,
                "joint_side_damping": 2.0,
                "capability_status": "estimated",
            },
        ],
        "bindings": [
            {
                "id": "root_child_drive",
                "joint": "root_child",
                "actuator": "effort_source",
                "stages": ["reduction", "elastic_element"],
                "position_gain": 150.0,
            }
        ],
    }


@pytest.mark.anyio
async def test_tool_surface_is_discoverable_with_schemas() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        listed = await client.list_tools()

    names = {tool.name for tool in listed.tools}
    assert {
        "list_fixtures",
        "list_capabilities",
        "start_session",
        "describe_session",
        "observe",
        "execute",
        "judge",
        "reset_session",
        "save_transcript",
        "design_aerial_vehicle",
        "get_articulated_structure_schema",
        "get_simulation_system_schema",
        "run_simulation_episode",
        "replay_simulation_episode",
        "debug_simulation_episode",
        "compile_simulation_contract",
        "run_design_simulation_episode",
        "record_project_revision",
        "record_project_job",
        "record_project_artifact",
        "compile_articulated_structure",
        "inspect_articulated_structure",
        "get_actuation_program_schema",
        "compile_actuation_program",
        "inspect_actuation_program",
        "get_system_specification_schema",
        "synthesize_system_specifications",
        "compile_system_specification",
        "run_system_specification_campaign",
        "get_physical_validation_schema",
        "run_contact_dynamics",
        "run_gait_mpc",
        "generate_manufacturing_cad",
        "run_hil_session",
        "get_creative_connection_schema",
        "creative_corpus_summary",
        "ingest_creative_corpus",
        "get_creative_retrieval_schema",
        "get_creative_role_schema",
        "run_creative_role_pipeline",
        "run_creative_baselines",
        "creative_search",
        "generate_cross_domain_connections",
        "explain_connection_path",
        "formalize_hypothesis",
        "critique_hypothesis",
        "design_falsification_test",
        "run_hypothesis_test",
        "compare_creative_candidates",
        "archive_candidate",
        "promote_verified_graph_edge",
        "reject_graph_edge",
        "ingest_creative_fel_design",
        "evaluate_creative_benchmarks",
    } <= names

    for tool in listed.tools:
        assert tool.description, f"{tool.name} must document itself for a model"
        assert tool.inputSchema["type"] == "object"


@pytest.mark.anyio
async def test_simulation_episode_tools_run_and_replay_a_typed_task() -> None:
    scene = BlockMoveScene()
    seed = 7
    observed = MuJoCoEngine(scene).reset(seed=seed)
    plan = plan_block_move(scene, observed)
    contract = block_move_contract(scene, seed=seed).model_dump(mode="json")
    actions = [
        {
            "kind": "task_plan",
            "action_id": "mcp_plan",
            "operations": [item.model_dump(mode="json") for item in plan],
        }
    ]

    async with create_connected_server_and_client_session(
        build_server()._mcp_server
    ) as client:
        run = await _call(
            client,
            "run_simulation_episode",
            {"contract": contract, "actions": actions, "seed": seed},
        )
        replay = await _call(
            client,
            "replay_simulation_episode",
            {"episode": run["episode"], "contract": contract},
        )

    assert run["ok"] is True
    assert run["episode"]["schema_id"] == "franklin.simulation_episode.v1"
    assert replay["ok"] is True
    assert replay["replay"]["identical"] is True


@pytest.mark.anyio
async def test_instructions_state_the_boundary() -> None:
    # A model must be told it cannot self-report success. Compare on
    # normalised whitespace so rewrapping the prose does not break the test.
    text = " ".join(SERVER_INSTRUCTIONS.split())
    assert "Saying the task is done does not make it done" in text
    assert "execute does not reset the world" in text
    assert "Plans are validated before actuation" in text


@pytest.mark.anyio
async def test_creative_connection_loop_over_transport(tmp_path) -> None:
    problem = {
        "id": "mcp_tactile",
        "goal": "Increase robotic fingertip tactile resolution",
        "requirements": [{"id": "resolution", "statement": "resolution <= 1 mm"}],
        "constraints": ["limited wiring"],
        "known_failures": ["dense individual sensor wiring"],
        "target_domains": ["robotics", "sensing"],
    }
    async with create_connected_server_and_client_session(
        build_server(workspace=str(tmp_path))._mcp_server
    ) as client:
        schema = await _call(client, "get_creative_connection_schema")
        assert "hypothesis" in schema
        corpus = await _call(client, "creative_corpus_summary")
        assert corpus["entries"] >= 250
        retrieval_schema = await _call(client, "get_creative_retrieval_schema")
        assert "openai_compatible" in retrieval_schema["providers"]

        searched = await _call(
            client,
            "creative_search",
            {"problem": problem, "search": {"candidate_count": 2}},
        )
        assert searched["candidate_count"] == 2
        candidate = searched["candidates"][0]

        formalized = await _call(
            client,
            "formalize_hypothesis",
            {"hypothesis": candidate, "problem": problem},
        )
        assert formalized["ok"] is True
        assert formalized["fel_releasable"] is False

        roles = await _call(
            client,
            "run_creative_role_pipeline",
            {"problem": problem, "hypothesis": candidate},
        )
        assert len(roles["roles"]) == 6

        baselines = await _call(
            client,
            "run_creative_baselines",
            {
                "problem": problem,
                "expected_concepts": [candidate["remote_concept"]],
                "candidate_count": 3,
            },
        )
        assert len(baselines["baselines"]) == 5

        ingested = await _call(
            client,
            "ingest_creative_fel_design",
            {"design": {"name": "transport_fel_fixture"}},
        )
        assert ingested["ok"] is True
        assert ingested["physical_validation"] is False

        planned = await _call(
            client,
            "design_falsification_test",
            {"hypothesis": candidate, "method": "simulation"},
        )
        assert planned["test"]["status"] == "planned"

        archived = await _call(client, "archive_candidate", {"hypothesis": candidate})
        assert archived["ok"] is True

        graph = await _call(client, "creative_graph_snapshot")
        assert graph["graph"]["nodes"]
        assert graph["physical_validation"] is False

        rejected = await _call(
            client,
            "reject_graph_edge",
            {
                "edge_id": graph["graph"]["edges"][0]["id"],
                "reason": (
                    "The transferred mechanism is not compatible with the available wiring budget."
                ),
                "evidence": ["test:mcp-skeptic-001"],
            },
        )
        assert rejected["ok"] is True
        assert rejected["edge"]["status"] == "rejected"

        benchmark = await _call(client, "evaluate_creative_benchmarks", {"candidate_count": 20})
        assert benchmark["schema"] == "franklin.creative_benchmark_report.v1"
        assert benchmark["aggregate"]["reproducibility_rate"] == 1.0


@pytest.mark.anyio
async def test_complete_system_specification_over_transport(tmp_path) -> None:
    from tests.unit.test_codesign_pipeline import _chain_spec

    specification = {
        "id": "mcp_complete_spec",
        "name": "MCP complete system specification",
        "co_design": {
            "id": "mcp_complete_codesign",
            "name": "MCP complete co-design",
            "functional_morphology": _chain_spec(),
            "drive_policy": {"require_grounded_components": True},
            "maximum_iterations": 1,
            "require_packaging_pass": False,
        },
        "requirements": [],
    }
    async with create_connected_server_and_client_session(
        build_server(workspace=str(tmp_path))._mcp_server
    ) as client:
        schema = await _call(client, "get_system_specification_schema")
        assert "specification" in schema
        synthesis = await _call(
            client,
            "synthesize_system_specifications",
            {
                "brief": {
                    "id": "brief",
                    "name": "Brief",
                    "goal": "design a general machine",
                }
            },
        )
        assert synthesis["status"] == "not_configured"
        compiled = await _call(
            client,
            "compile_system_specification",
            {"specification": specification},
        )
        assert compiled["ok"] is True
        assert compiled["report"]["compiled"] is True
        campaign = await _call(
            client,
            "run_system_specification_campaign",
            {
                "campaign": {
                    "id": "mcp_campaign",
                    "name": "MCP system campaign",
                    "candidates": [{"id": "candidate", "specification": specification}],
                }
            },
        )

    assert campaign["selected_candidate"] == "candidate"
    assert campaign["complete"] is False
    assert campaign["physical_validation"] is False


@pytest.mark.anyio
async def test_physical_validation_adapters_over_transport(tmp_path) -> None:
    server = build_server(workspace=str(tmp_path))
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        schema = await _call(client, "get_physical_validation_schema")
        assert "contact_dynamics" in schema
        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        added = await _call(
            client,
            "add_part",
            {"session_id": session_id, "builder": "stepper_motor", "instance_id": "motor"},
        )
        assert added["ok"] is True
        contact = await _call(
            client,
            "run_contact_dynamics",
            {"session_id": session_id, "config": {"duration_s": 0.01}},
        )
        assert contact["status"] == "simulated"
        mpc = await _call(
            client,
            "run_gait_mpc",
            {
                "session_id": session_id,
                "phases": [
                    {
                        "id": "support",
                        "duration_s": 0.1,
                        "support_polygon_m": [[-1, -1], [1, -1], [1, 1], [-1, 1]],
                    }
                ],
                "validate_rollout": False,
            },
        )
        assert mpc["status"] == "planned"
        hil = await _call(
            client,
            "run_hil_session",
            {
                "session_id": session_id,
                "commands": [{"t_s": 0.0, "values": {"motor": 0.0}}],
            },
        )
        assert hil["schema"] == "franklin.hil.v1"
        assert hil["physical_validation"] is False


@pytest.mark.anyio
async def test_full_task_over_the_transport() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        started = await _call(client, "start_session", {"fixture": "nominal"})
        assert started["ok"] is True
        session_id = started["session_id"]

        described = await _call(client, "describe_session", {"session_id": session_id})
        assert described["backend"]["backend"] == "mujoco"

        state = await _call(client, "observe", {"session_id": session_id})
        position = state["bodies"]["block"]["position_m"]

        grasped = await _call(
            client,
            "execute",
            {
                "session_id": session_id,
                "plan": [
                    {
                        "kind": "grasp_block",
                        "operation_id": "g1",
                        "expected_position_m": position,
                    }
                ],
            },
        )
        assert grasped["ok"] is True
        assert grasped["objective_complete"] is False

        placed = await _call(
            client,
            "execute",
            {
                "session_id": session_id,
                "plan": [
                    {
                        "kind": "place_block",
                        "operation_id": "p1",
                        "target_xy_m": [0.34, -0.10],
                    }
                ],
            },
        )
        assert placed["ok"] is True
        assert placed["objective_complete"] is True

        verdict = await _call(client, "judge", {"session_id": session_id})
        assert verdict["passed"] is True


@pytest.mark.anyio
async def test_blocked_grasp_returns_actionable_evidence_over_the_wire() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        started = await _call(client, "start_session", {"fixture": "blocked-grasp"})
        session_id = started["session_id"]
        position = started["state"]["bodies"]["block"]["position_m"]

        blocked = await _call(
            client,
            "execute",
            {
                "session_id": session_id,
                "plan": [
                    {
                        "kind": "grasp_block",
                        "operation_id": "g1",
                        "expected_position_m": position,
                    }
                ],
            },
        )
        assert blocked["failure_code"] == "grasp_blocked_by_collision"
        assert "obstacle_geom" in blocked["failure_evidence"]["obstructing_geoms"]
        assert blocked["recovery_options"]


@pytest.mark.anyio
async def test_unknown_session_and_fixture_are_structured_errors() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        missing = await _call(client, "observe", {"session_id": "nope"})
        assert missing["ok"] is False
        assert "unknown session" in missing["error"]

        bad = await _call(client, "start_session", {"fixture": "not-a-fixture"})
        assert bad["ok"] is False
        assert "unknown fixture" in bad["error"]


@pytest.mark.anyio
async def test_saved_transcript_replays_without_the_agent(tmp_path) -> None:
    from physical_agent.sim import BlockMoveScene
    from physical_agent.task.agent_session import replay_transcript

    target = tmp_path / "episode.json"
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        started = await _call(client, "start_session", {"fixture": "nominal"})
        session_id = started["session_id"]
        position = started["state"]["bodies"]["block"]["position_m"]

        for plan in (
            [
                {
                    "kind": "grasp_block",
                    "operation_id": "g1",
                    "expected_position_m": position,
                }
            ],
            [
                {
                    "kind": "place_block",
                    "operation_id": "p1",
                    "target_xy_m": [0.34, -0.10],
                }
            ],
        ):
            await _call(client, "execute", {"session_id": session_id, "plan": plan})

        saved = await _call(
            client,
            "save_transcript",
            {"session_id": session_id, "path": str(target)},
        )

    assert saved["final_status"] == "success"
    assert target.is_file()

    transcript = json.loads(target.read_text())
    result = replay_transcript(transcript, BlockMoveScene())
    assert result["identical"] is True
    assert result["status_matches"] is True


@pytest.mark.anyio
async def test_resources_and_prompt_are_exposed() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        resources = await client.list_resources()
        templates = await client.list_resource_templates()
        prompts = await client.list_prompts()

        uris = {str(item.uri) for item in resources.resources}
        assert {
            "franklin://capabilities",
            "franklin://fixtures",
            "franklin://schemas/articulated-structure",
            "franklin://schemas/actuation-program",
        } <= uris
        assert "franklin://scene/{fixture}" in {
            item.uriTemplate for item in templates.resourceTemplates
        }
        assert "block_move_task" in {item.name for item in prompts.prompts}
        assert "design_machine" in {item.name for item in prompts.prompts}
        assert "design_edit" in {item.name for item in prompts.prompts}

        catalogue = await client.read_resource("franklin://capabilities")
        names = {item["name"] for item in json.loads(catalogue.contents[0].text)}
        assert {"move_tcp", "set_gripper", "grasp_block", "place_block"} == names

        scene = await client.read_resource("franklin://scene/tall-obstacle")
        payload = json.loads(scene.contents[0].text)
        assert payload["fixture"] == "tall-obstacle"
        assert payload["manifest"]["length_unit"] == "m"


@pytest.mark.anyio
async def test_prompt_does_not_leak_the_recovery_strategy() -> None:
    """Naming the fix would invalidate the episode as evidence."""

    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        rendered = await client.get_prompt("block_move_task", {"fixture": "blocked-grasp"})
    text = " ".join(message.content.text for message in rendered.messages).lower()

    assert "blocked-grasp" in text
    for leaked in (
        "approach_opening",
        "narrow",
        "aperture",
        "transit_z",
        "raise the transit",
    ):
        assert leaked not in text, f"prompt leaks the fix: {leaked}"


@pytest.mark.anyio
async def test_episode_tools_round_trip(tmp_path) -> None:
    target = tmp_path / "episodes" / "run.json"
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        started = await _call(client, "start_session", {"fixture": "nominal"})
        session_id = started["session_id"]
        position = started["state"]["bodies"]["block"]["position_m"]
        for plan in (
            [{"kind": "grasp_block", "operation_id": "g1", "expected_position_m": position}],
            [{"kind": "place_block", "operation_id": "p1", "target_xy_m": [0.34, -0.10]}],
        ):
            await _call(client, "execute", {"session_id": session_id, "plan": plan})

        saved = await _call(
            client,
            "save_transcript",
            {"session_id": session_id, "path": str(target), "recorded_by": "scripted"},
        )
        assert saved["recorded_by"] == "scripted"

        replayed = await _call(client, "replay_episode", {"path": str(target)})
        assert replayed["identical"] is True
        assert replayed["status_matches"] is True

        listed = await _call(client, "list_episodes", {"workspace": "."})
        assert {item["fixture"] for item in listed} >= {"nominal", "tall-obstacle"}


@pytest.mark.anyio
async def test_replaying_a_missing_episode_is_a_structured_error() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        result = await _call(client, "replay_episode", {"path": "/no/such.json"})
    assert result["ok"] is False
    assert result["error"]


@pytest.mark.anyio
async def test_aerial_vertical_slice_round_trips_over_transport() -> None:
    async with create_connected_server_and_client_session(build_server()._mcp_server) as client:
        payload = await _call(
            client,
            "design_aerial_vehicle",
            {
                "flight_duration_s": 6.0,
                "seed": 42,
                "include_trace": False,
            },
        )

    assert payload["ok"] is True
    assert payload["qualification"] == "provisional"
    assert payload["airworthiness_status"] == "not_assessed"
    assert payload["wind_tunnel"]["passed"] is True
    assert payload["flight_simulation"]["passed"] is True
    assert payload["flight_simulation"]["metrics"]["simulated_steps"] == 600
    assert payload["flight_simulation"]["trace_frame_count"] == 121
    # Four avionics instances (flight controller, radio, GNSS, power module)
    # joined the airframe once curated records for them existed.
    assert payload["assembly"]["instance_count"] == 20
    assert payload["assembly"]["mate_count"] == 17
    assert payload["assembly"]["interference"]["passed"] is True
    # These three were `missing` before those records and the dyno rows landed.
    # Assert what now answers them: an empty missing list means nothing only if
    # each finding names the evidence it stands on.
    evidence = {
        item["code"]: item["evidence"]
        for item in payload["design"]["report"]["findings"]
    }
    assert evidence["motor_propeller_pairing"] == "estimated"
    assert evidence["motor_continuous_current"] == "estimated"
    assert evidence["flight_controller_and_sensors"] == "published"
    assert payload["missing_evidence"] == []


@pytest.mark.anyio
async def test_agent_defined_structure_compiles_atomically_over_mcp(tmp_path) -> None:
    server = build_server(workspace=str(tmp_path))
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        schema = await _call(client, "get_articulated_structure_schema")
        assert schema["morphology"] == "agent_supplied"
        assert schema["units"] == {"length": "m", "angle": "rad", "mass": "kg"}

        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        compiled = await _call(
            client,
            "compile_articulated_structure",
            {"session_id": session_id, "specification": _agent_structure()},
        )
        assert compiled["ok"] is True
        assert compiled["atomic"] is True
        assert compiled["link_count"] == 2
        assert compiled["degree_of_freedom_count"] == 1

        actuation_schema = await _call(client, "get_actuation_program_schema")
        assert actuation_schema["morphology"] == "agent_supplied"
        assert actuation_schema["technology"] == "free_label"
        actuation = await _call(
            client,
            "compile_actuation_program",
            {"session_id": session_id, "specification": _agent_actuation()},
        )
        assert actuation["ok"] is True
        assert actuation["atomic"] is True
        assert actuation["bound_joint_count"] == 1
        assert actuation["bindings"][0]["series_stiffness"] == 100.0

        actuation_before = await _call(
            client,
            "inspect_actuation_program",
            {"session_id": session_id},
        )
        invalid_actuation = _agent_actuation()
        invalid_actuation["bindings"][0]["joint"] = "missing_joint"
        rejected_actuation = await _call(
            client,
            "compile_actuation_program",
            {"session_id": session_id, "specification": invalid_actuation},
        )
        actuation_after = await _call(
            client,
            "inspect_actuation_program",
            {"session_id": session_id},
        )
        assert rejected_actuation["ok"] is False
        assert actuation_after["compiled_sha256"] == actuation_before["compiled_sha256"]

        before = await _call(
            client,
            "inspect_articulated_structure",
            {"session_id": session_id},
        )
        invalid = _agent_structure()
        invalid["joints"][0]["pose"] = 2.0
        rejected = await _call(
            client,
            "compile_articulated_structure",
            {"session_id": session_id, "specification": invalid},
        )
        after = await _call(
            client,
            "inspect_articulated_structure",
            {"session_id": session_id},
        )

    assert rejected["ok"] is False
    assert "outside" in rejected["error"]
    assert after["geometry_sha256"] == before["geometry_sha256"]
    assert after["topology_sha256"] == before["topology_sha256"]


@pytest.mark.anyio
async def test_fel_compiles_codesign_into_the_same_live_design_session(tmp_path) -> None:
    from tests.unit.test_codesign_pipeline import _chain_spec

    server = build_server(workspace=str(tmp_path))
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        opened = await _call(client, "open_design_session")
        fel = await _call(client, "fel_open_design", {"name": "mcp_fel_chain"})
        program = {
            "identifier": "mcp_chain",
            "compiler": "franklin.codesign.v1",
            "specification": {
                "id": "mcp_fel_codesign",
                "name": "MCP FEL co-design",
                "functional_morphology": _chain_spec(),
                "drive_policy": {"default_acceleration_rad_s2": 2.0},
                "maximum_iterations": 2,
                "require_packaging_pass": True,
                "random_seed": 101,
            },
        }
        stored = await _call(
            client,
            "fel_set_compiler_program",
            {"design_id": fel["design_id"], "program": json.dumps(program)},
        )
        assert stored["ok"] is True
        compiled = await _call(
            client,
            "fel_compile_codesign",
            {
                "design_id": fel["design_id"],
                "program_id": "mcp_chain",
                "session_id": opened["session_id"],
            },
        )

    assert compiled["ok"] is True
    assert compiled["compiler_passed"] is True
    assert compiled["session_commit"]["atomic"] is True
    assert compiled["session_commit"]["scene_changed"] is True
    assert len(compiled["compiler_evidence"]) == 3
    assert compiled["physical_validation"] is False
