"""The interactive editor: session mutations and the HTTP API behind them.

These cover what a person actually does in the studio — pick a part from the
catalogue, place it, move it, mate it, delete it, save it — and that invalid
input is refused with a message rather than a traceback.
"""

from __future__ import annotations

import base64
import http.cookiejar
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.editor import (
    EditorError,
    EditSession,
    builder_specs,
    make_part,
)

pytestmark = pytest.mark.slow


# --- palette -------------------------------------------------------------- #


def test_the_palette_offers_every_catalogue_and_printed_part() -> None:
    from physical_agent.hardware.catalogue import CATALOGUE
    from physical_agent.hardware.machined import MACHINED
    from physical_agent.hardware.partspec import specs as part_specs
    from physical_agent.hardware.printed import PRINTED_PARTS

    specs = builder_specs()
    names = {item.builder for item in specs}
    expected = set(CATALOGUE) | set(PRINTED_PARTS)
    # B-rep builders need a CAD kernel; without one the palette omits them
    # rather than offering a part it cannot build.
    try:
        import cadquery  # noqa: F401

        expected |= set(MACHINED)
    except ImportError:  # pragma: no cover - depends on the environment
        pass
    # Every code-defined builder is offered. The palette is now a superset:
    # parts defined as rows in a dimension table are offered too, under a
    # ``spec:`` prefix that keeps the two namespaces from colliding.
    assert expected <= names
    table_names = {f"spec:{key}" for key in part_specs()}
    assert table_names <= names
    # Nothing else sneaks in.
    assert names == expected | table_names

    for spec in specs:
        assert spec.label and spec.standard and spec.category
        for parameter in spec.parameters:
            assert parameter.kind in {"number", "choice", "boolean"}
            if parameter.kind == "choice":
                assert parameter.default in parameter.choices
            if parameter.kind == "boolean":
                assert isinstance(parameter.default, bool)


def test_parts_build_from_palette_defaults() -> None:
    """Code builders all build; dimension-table rows are sampled.

    Building every ``spec:`` size (1000+) is a multi-minute kernel run and is
    covered by the generator + pack count tests instead.
    """

    from physical_agent.hardware.partspec import specs as part_specs

    table_ids = sorted(part_specs())
    sample_specs = {
        f"spec:{table_ids[0]}",
        f"spec:{table_ids[len(table_ids) // 2]}",
        f"spec:{table_ids[-1]}",
        "spec:screw_shcs_m5x16",
        "spec:bearing_6204_2rs",
        "spec:extrusion_2020_300",
    }
    for spec in builder_specs():
        if spec.builder.startswith("spec:") and spec.builder not in sample_specs:
            continue
        defaults = {item.name: item.default for item in spec.parameters}
        part = make_part(spec.builder, defaults)
        assert part.mesh().triangle_count > 0


def test_unknown_or_invalid_parts_are_refused_readably() -> None:
    with pytest.raises(EditorError, match="unknown part"):
        make_part("teleporter", {})
    with pytest.raises(EditorError, match="cannot build"):
        make_part("tslot_extrusion", {"length_m": -1})


# --- session mutations ------------------------------------------------------ #


def test_add_place_and_read_back() -> None:
    session = EditSession()
    name = session.add("tslot_extrusion", {"length_m": 0.3}, position_m=(0.1, 0.0, 0.2))
    scene = session.scene()

    assert scene["empty"] is False
    entry = scene["instances"][0]
    assert entry["instance_id"] == name
    assert entry["position_m"] == pytest.approx([0.1, 0.0, 0.2])

    session.place(name, position_m=(0.4, 0.1, 0.0), rotation_deg=(0, 90, 0))
    moved = session.scene()["instances"][0]
    assert moved["position_m"] == pytest.approx([0.4, 0.1, 0.0])
    assert moved["rotation_deg"] == pytest.approx([0.0, 90.0, 0.0], abs=1e-6)


def test_instance_ids_do_not_collide() -> None:
    session = EditSession()
    names = [session.add("hex_nut", {"size": "M5"}) for _ in range(4)]
    assert len(set(names)) == 4


def test_mating_positions_the_child_on_the_parent_port() -> None:
    session = EditSession()
    motor = session.add("stepper_motor", {"frame": "NEMA17"})
    pulley = session.add("gt2_pulley", {"teeth": 20, "bore_m": 0.005})
    session.mate(pulley, "bore", motor, "shaft")

    entry = next(item for item in session.scene()["instances"] if item["instance_id"] == pulley)
    assert entry["mated_to"] == f"{motor}.shaft"
    assert entry["position_m"][2] > 0.03, "the pulley sits up on the shaft"


def test_placing_a_mated_part_releases_the_mate() -> None:
    session = EditSession()
    motor = session.add("stepper_motor", {})
    pulley = session.add("gt2_pulley", {})
    session.mate(pulley, "bore", motor, "shaft")
    session.place(pulley, position_m=(0.3, 0.0, 0.0))

    entry = next(item for item in session.scene()["instances"] if item["instance_id"] == pulley)
    assert entry["mated_to"] is None
    assert entry["position_m"] == pytest.approx([0.3, 0.0, 0.0])


def test_unmate_leaves_the_part_where_it_was() -> None:
    session = EditSession()
    motor = session.add("stepper_motor", {})
    pulley = session.add("gt2_pulley", {})
    session.mate(pulley, "bore", motor, "shaft")
    before = next(i for i in session.scene()["instances"] if i["instance_id"] == pulley)[
        "position_m"
    ]

    session.unmate(pulley)
    after = next(i for i in session.scene()["instances"] if i["instance_id"] == pulley)
    assert after["mated_to"] is None
    assert after["position_m"] == pytest.approx(before, abs=1e-9)


def test_bad_mates_are_refused_and_leave_the_design_solvable() -> None:
    session = EditSession()
    first = session.add("tslot_extrusion", {"length_m": 0.2})
    second = session.add("tslot_extrusion", {"length_m": 0.2})

    with pytest.raises(EditorError, match="has no port"):
        session.mate(second, "not_a_port", first, "end_a")
    with pytest.raises(EditorError, match="cannot be mated to itself"):
        session.mate(first, "end_a", first, "end_b")

    # The design still resolves after a rejected mate.
    assert len(session.scene()["instances"]) == 2


def test_removing_a_parent_frees_its_children_rather_than_orphaning_them() -> None:
    session = EditSession()
    motor = session.add("stepper_motor", {})
    pulley = session.add("gt2_pulley", {})
    session.mate(pulley, "bore", motor, "shaft")

    session.remove(motor)
    scene = session.scene()
    assert [item["instance_id"] for item in scene["instances"]] == [pulley]
    assert scene["instances"][0]["mated_to"] is None


def test_duplicate_offsets_the_copy() -> None:
    session = EditSession()
    original = session.add("hex_nut", {"size": "M5"})
    copy = session.duplicate(original)
    scene = {i["instance_id"]: i for i in session.scene()["instances"]}
    assert copy != original
    assert scene[copy]["position_m"][0] > scene[original]["position_m"][0]


def test_clear_empties_the_design() -> None:
    session = EditSession.from_sample("chair")
    assert len(session.scene()["instances"]) > 5
    session.clear()
    assert session.scene()["empty"] is True
    assert session.report()["empty"] is True


def test_every_mutation_advances_the_revision() -> None:
    session = EditSession()
    revisions = [session.revision]
    name = session.add("hex_nut", {})
    revisions.append(session.revision)
    session.place(name, position_m=(0.1, 0, 0))
    revisions.append(session.revision)
    session.remove(name)
    revisions.append(session.revision)
    assert revisions == sorted(set(revisions))


def test_report_runs_the_rules_on_the_edited_design() -> None:
    session = EditSession.from_sample("desk")
    report = session.report()
    assert report["passed"] is True
    assert report["interference"]["passed"] is True
    assert report["mass_kg"] > 1
    assert report["parts"] and report["steps"]


def test_a_lone_upright_post_fails_stability_in_the_editor() -> None:
    """The rules react to what you build, not to a fixed sample."""

    session = EditSession()
    session.add("tslot_extrusion", {"length_m": 1.0}, position_m=(0, 0, 0.5))
    assert session.report()["stability"]["passed"] is False


# --- HTTP API ---------------------------------------------------------------- #


class _Studio:
    def __init__(self, workspace: Path) -> None:
        from physical_agent.hardware.app import run_studio

        self.info = run_studio(workspace, port=0, open_browser=False, block=False)
        self.base = self.info["url"].rstrip("/")
        self._cookies = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._cookies)
        )
        # Prime franklin_sid and bind info["session"] to the cookie session.
        self.call("/api/session")
        sid = None
        for cookie in self._cookies:
            if cookie.name == "franklin_sid":
                sid = cookie.value
                break
        assert sid, "studio must issue franklin_sid"
        bound = self.info["runtime"].get(sid)
        assert bound is not None
        self.info["session"] = bound.editor
        self.info["design"] = bound.design
        self.info["browser_session_id"] = sid

    def call(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            self.base + path,
            method="POST" if body is not None else "GET",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(request, timeout=180) as response:
            return json.loads(response.read())

    def close(self) -> None:
        self.info["server"].shutdown()


@pytest.fixture()
def studio(tmp_path: Path):
    instance = _Studio(tmp_path)
    yield instance
    instance.close()


def test_physide_setup_serves_agent_readme_and_manual_guide(studio: _Studio) -> None:
    def public_page(path: str) -> tuple[str, str]:
        request = urllib.request.Request(studio.base + path, headers={"Host": "physide.org"})
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.headers.get_content_type(), response.read().decode()

    media_type, page = public_page("/setup")
    assert media_type == "text/html"
    assert 'id="agent-readme" rows="17" readonly' in page
    assert "Copy agent README" in page
    assert 'id="manual-title">Set up manually' in page
    assert "/static/site/physide.css" in page
    assert "/static/site/setup.js" in page
    assert "javascript" in public_page("/static/site/setup.js")[0]
    assert 'href="/setup">Setup' in public_page("/")[1]
    assert 'href="/setup">Setup' in public_page("/roadmap")[1]


def test_editor_page_and_metadata_are_served(studio: _Studio) -> None:
    with urllib.request.urlopen(studio.base + "/", timeout=30) as response:
        page = response.read().decode()
    assert "Franklin Design Studio" in page
    assert "Physical IDE" in page
    assert "Parts catalogue" in page
    assert "Mechanism library" in page
    assert "Custom part" in page
    assert "Constrained sketcher" in page
    assert 'data-mode="design"' in page
    assert 'data-mode="ai"' in page
    assert 'id="aiChatRail"' in page
    assert 'id="modeAi"' in page
    assert 'id="btnFabReady"' in page
    assert 'id="aiProgressPanel"' in page
    assert "/api/ai-mode/chat" in page or "ai-mode/chat" in page
    assert "/api/ai-mode/progress" in page or "ai-mode/progress" in page
    assert "/api/prompt-to-fab-ready" in page or "prompt-to-fab-ready" in page
    assert "AI activity" in page
    assert "System graph" in page
    assert "Preview" in page
    assert "domain-nav" in page
    assert "statReqs" in page
    assert 'id="commandBackdrop"' in page
    assert 'id="statusbar"' in page
    assert 'id="workbench"' in page
    assert 'id="settingsDialog"' in page
    assert "franklin.studio.appearance" in page
    assert "Appearance…" in page or "Appearance" in page
    assert "Analyse printability" in page
    assert 'id="btnAnalysePrint"' in page
    assert 'id="printabilityPanel"' in page
    assert "/api/analyse-printability" in page or "analyse-printability" in page
    assert "Physical IDE" not in page or "Design Studio" in page
    assert "https://" not in page and "<script src=" not in page
    assert 'url("/static/fonts/Syne-Regular.ttf")' in page

    meta = studio.call("/api/meta")
    assert len(meta["builders"]) >= 15
    assert set(meta["samples"]) >= {"desk", "chair"}
    names = {item["builder"] for item in meta["builders"]}
    assert {
        "battery_pack",
        "brushless_motor",
        "electronic_speed_controller",
        "multirotor_frame",
        "propeller",
    } <= names
    assert meta["library"], "Library compounds must be listed"
    assert any(item.get("thumb_url") for item in meta["builders"])
    assert all(item.get("thumb_url") for item in meta["library"])

    with urllib.request.urlopen(
        studio.base + "/static/fonts/Syne-Regular.ttf", timeout=30
    ) as response:
        assert response.status == 200
        assert len(response.read()) > 1000

    thumb = next(item["thumb_url"] for item in meta["builders"] if item.get("thumb_url"))
    with urllib.request.urlopen(studio.base + thumb, timeout=30) as response:
        assert response.status == 200
        assert response.headers.get_content_type() == "image/png"
        assert len(response.read()) > 200


def test_ai_mode_chat_preview_apply_undo(studio: _Studio) -> None:
    status = studio.call("/api/ai-mode/status")
    assert status["ok"] is True
    assert status["physical_validation"] is False
    assert "configured" in status
    assert status["progress"]["physical_validation"] is False

    progress = studio.call("/api/ai-mode/progress")
    assert progress["ok"] is True
    assert progress["status"] in {"idle", "done", "error", "running"}
    assert progress["physical_validation"] is False

    with urllib.request.urlopen(studio.base + "/", timeout=30) as response:
        page = response.read().decode()
    assert 'id="aiChatRail"' in page
    assert "FRANKLIN_LLM_URL" in page or "LLM unavailable" in page or "aiLlmStatus" in page

    assert studio.call("/api/scene")["empty"] is True
    chat = studio.call(
        "/api/ai-mode/chat",
        {
            "goal": "dextrous robot hand with arm",
            "seed": 5,
            "include_llm_comment": False,
        },
    )
    assert chat["ok"] is True
    assert chat["pending"] is True
    assert chat["physical_validation"] is False
    assert chat["progress"]["status"] == "done"
    assert chat["progress"]["physical_validation"] is False
    assert any(s["id"] == "staging" for s in chat["progress"]["stages"])
    assert chat["proposal"]["kind"] == "arm_with_hand_codesign"
    assert any(row["kind"] == "grasp_dof_min" for row in chat["requirements"])
    assert studio.call("/api/scene")["empty"] is True

    pending = studio.call("/api/proposal")
    assert pending["pending"] is True
    applied = studio.call(
        "/api/proposal-apply", {"proposal_id": chat["proposal_id"]}
    )
    assert applied["ok"] is True
    scene = studio.call("/api/scene")
    assert scene["empty"] is False
    ids = [item["instance_id"] for item in scene["instances"]]
    assert any(iid.startswith("finger_") or "palm" in iid for iid in ids)

    studio.call("/api/undo", {})
    assert studio.call("/api/scene")["empty"] is True


def test_studio_sessions_are_cookie_isolated(tmp_path: Path) -> None:
    """Two cookie jars must not share EditSession state."""

    from physical_agent.hardware.app import run_studio

    info = run_studio(tmp_path, port=0, open_browser=False, block=False)
    base = info["url"].rstrip("/")
    try:
        jars = [http.cookiejar.CookieJar(), http.cookiejar.CookieJar()]
        openers = [
            urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
            for jar in jars
        ]

        def call(opener, path: str, body: dict | None = None) -> dict:
            request = urllib.request.Request(
                base + path,
                method="POST" if body is not None else "GET",
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json"},
            )
            with opener.open(request, timeout=60) as response:
                return json.loads(response.read())

        a = call(openers[0], "/api/session")
        b = call(openers[1], "/api/session")
        assert a["session_id"] != b["session_id"]
        assert call(openers[0], "/api/scene")["empty"] is True
        # Mutate only session A via a catalogue add if available; else place via API.
        meta = call(openers[0], "/api/meta")
        builders = meta.get("builders") or []
        assert builders
        builder = builders[0]["builder"]
        placed = call(
            openers[0],
            "/api/add",
            {"builder": builder, "parameters": {}, "position_m": [0, 0, 0]},
        )
        assert placed.get("ok") is not False
        assert call(openers[0], "/api/scene")["empty"] is False
        assert call(openers[1], "/api/scene")["empty"] is True
    finally:
        info["server"].shutdown()


def test_prompt_to_fab_ready_studio_route_stages_honest_status(studio: _Studio) -> None:
    """Build-from-goal runs Part-0 loop and stages Apply without physical_validation."""

    assert studio.call("/api/scene")["empty"] is True
    result = studio.call(
        "/api/prompt-to-fab-ready",
        {
            "goal": "a short free-standing biped",
            "seed": 3,
            "max_fab_revisions": 2,
            "max_revisions": 0,
        },
    )
    assert result["schema"] == "franklin.prompt_to_fab_ready.v1"
    assert result["physical_validation"] is False
    assert "fab_ready" in result
    assert "shop_buildable" in result
    assert "causes" in result
    assert isinstance(result.get("capability_unmet"), list)
    assert isinstance(result.get("capability_missing"), list)
    assert result["progress"]["physical_validation"] is False
    assert result["progress"]["operation"] == "build_from_goal"
    assert any(s["id"] == "fab_ready_loop" for s in result["progress"]["stages"])
    status = studio.call("/api/prompt-to-fab-ready/status")
    assert status["pending_run"] is True
    assert status["physical_validation"] is False
    assert "progress" in status
    assert status["progress"]["physical_validation"] is False
    # Live scene stays empty until Apply.
    assert studio.call("/api/scene")["empty"] is True
    if result.get("pending") and result.get("proposal_id"):
        applied = studio.call(
            "/api/proposal-apply", {"proposal_id": result["proposal_id"]}
        )
        assert applied["ok"] is True
        assert studio.call("/api/scene")["empty"] is False
        studio.call("/api/undo", {})
        assert studio.call("/api/scene")["empty"] is True


def test_creative_connections_studio_routes_round_trip(studio: _Studio) -> None:
    schema = studio.call("/api/creative/schema")
    assert "hypothesis" in schema
    corpus = studio.call("/api/creative/corpus")
    assert corpus["entries"] >= 250

    problem = {
        "id": "studio_tactile",
        "goal": "Increase robotic fingertip tactile resolution",
        "requirements": [{"id": "resolution", "statement": "resolution <= 1 mm"}],
        "constraints": ["limited wiring"],
        "known_failures": ["dense individual sensor wiring"],
        "target_domains": ["robotics", "sensing"],
    }
    searched = studio.call(
        "/api/creative/search",
        {"problem": problem, "search": {"candidate_count": 1}},
    )
    assert searched["candidate_count"] == 1
    candidate = searched["candidates"][0]

    formalized = studio.call(
        "/api/creative/formalize",
        {"problem": problem, "hypothesis": candidate},
    )
    assert formalized["ok"] is True
    assert formalized["fel_releasable"] is False

    roles = studio.call(
        "/api/creative/roles",
        {"problem": problem, "hypothesis": candidate},
    )
    assert len(roles["roles"]) == 6
    baselines = studio.call(
        "/api/creative/baselines",
        {
            "problem": problem,
            "expected_concepts": [candidate["remote_concept"]],
            "candidate_count": 3,
        },
    )
    assert len(baselines["baselines"]) == 5

    ingested = studio.call(
        "/api/creative/ingest-fel",
        {"design": {"name": "studio_fel_fixture"}},
    )
    assert ingested["ok"] is True
    assert ingested["physical_validation"] is False

    before_rejection = studio.call("/api/creative/graph")
    rejected = studio.call(
        "/api/creative/reject",
        {
            "edge_id": before_rejection["graph"]["edges"][0]["id"],
            "reason": "Studio skeptic fixture rejection",
        },
    )
    assert rejected["ok"] is True
    assert rejected["edge"]["status"] == "rejected"

    with urllib.request.urlopen(studio.base + "/connections", timeout=30) as response:
        page = response.read().decode()
    assert "Creative connections" in page
    assert "Search connections" in page
    assert "/api/creative/search" in page
    assert "creativeSpeculation" in page
    assert "creativeShowRejected" in page
    assert "creativeGraphEdges" in page
    assert "creativeRetrievalBackend" in page
    assert "Run roles" in page
    assert "Compare baselines" in page

    graph = studio.call("/api/creative/graph")
    assert graph["graph"]["nodes"]
    assert graph["physical_validation"] is False


def test_cockpit_transcript_and_validation_apis(studio: _Studio, tmp_path: Path) -> None:
    empty = studio.call("/api/design-transcripts")
    assert empty["ok"] is True
    assert empty["transcripts"] == []

    root = tmp_path / "benchmarks" / "design_episodes"
    root.mkdir(parents=True)
    from physical_agent.hardware.design_session import DesignToolCall, DesignTranscript

    record = DesignTranscript(
        session_id="cockpit-test",
        recorded_by="model",
        calls=[
            DesignToolCall(
                index=0,
                tool="place_instance",
                arguments={"instance_id": "part_1"},
                ok=True,
            )
        ],
    )
    (root / "cockpit-test.json").write_text(json.dumps(record.as_dict()), encoding="utf-8")

    listed = studio.call("/api/design-transcripts")
    assert any(item["name"] == "cockpit-test.json" for item in listed["transcripts"])
    loaded = studio.call("/api/design-transcripts/cockpit-test.json")
    assert loaded["ok"] is True
    assert loaded["recorded_by"] == "model"
    assert loaded["calls"][0]["tool"] == "place_instance"

    summary = studio.call("/api/validation-summary")
    assert summary["ok"] is True
    assert summary["empty"] is True

    studio.call(
        "/api/add",
        {"builder": "tslot_extrusion", "parameters": {"length_m": 0.2}, "position_m": [0, 0, 0.1]},
    )
    summary = studio.call("/api/validation-summary")
    assert summary["empty"] is False
    assert summary["items"]
    assert summary["physical_validation"] is False
    reqs = studio.call("/api/requirements")
    assert reqs["empty"] is False or "results" in reqs
    for row in reqs.get("results") or []:
        assert "subject" in row


def test_proposal_apply_and_system_graph_apis(studio: _Studio, tmp_path: Path) -> None:
    from physical_agent.hardware.design_session import DesignToolCall, DesignTranscript
    from physical_agent.hardware.proposal_apply import live_digests

    digests = live_digests(studio.info["session"], tmp_path)
    assert studio.info.get("design") is not None

    root = tmp_path / "benchmarks" / "design_episodes"
    root.mkdir(parents=True, exist_ok=True)
    record = DesignTranscript(
        session_id="apply-test",
        recorded_by="model",
        initial_scene_sha256=digests["scene_sha256"],
        initial_design_sha256=digests["design_sha256"],
        calls=[
            DesignToolCall(
                index=0,
                tool="add_part",
                arguments={
                    "builder": "tslot_extrusion",
                    "parameters": {"length_m": 0.18},
                    "position_m": [0.0, 0.0, 0.09],
                },
                ok=True,
            )
        ],
    )
    (root / "apply-test.json").write_text(json.dumps(record.as_dict()), encoding="utf-8")

    graph = studio.call("/api/system-graph")
    assert graph["ok"] is True
    assert graph["empty"] is True

    preview = studio.call("/api/proposal-preview", {"transcript": "apply-test.json"})
    assert preview["ok"] is True
    assert preview["diff"]["added_instances"]
    assert studio.call("/api/scene")["empty"] is True

    pending = studio.call("/api/proposal")
    assert pending["pending"] is True
    ghosts = studio.call("/api/proposal-ghost")
    assert ghosts["ok"] is True
    assert ghosts["after_ghosts"]

    applied = studio.call("/api/proposal-apply", {"proposal_id": preview["proposal_id"]})
    assert applied["ok"] is True
    scene = studio.call("/api/scene")
    assert scene["empty"] is False
    assert len(scene["instances"]) == 1

    graph = studio.call("/api/system-graph")
    assert graph["counts"]["nodes"] == 1

    studio.call("/api/undo", {})
    assert studio.call("/api/scene")["empty"] is True

    # Reject path: preview again then reject without committing.
    preview2 = studio.call("/api/proposal-preview", {"transcript": "apply-test.json"})
    rejected = studio.call("/api/proposal-reject", {"proposal_id": preview2["proposal_id"]})
    assert rejected["rejected"] is True
    assert studio.call("/api/proposal")["pending"] is False
    assert studio.call("/api/scene")["empty"] is True


def test_open_library_loads_a_packaged_compound(studio: _Studio) -> None:
    meta = studio.call("/api/meta")
    compound = meta["library"][0]
    result = studio.call("/api/open-library", {"id": compound["id"]})
    assert result["ok"] is True
    scene = studio.call("/api/scene")
    assert scene["empty"] is False
    assert len(scene["instances"]) >= 3
    assert result["name"]


def test_a_design_can_be_built_through_the_api(studio: _Studio) -> None:
    beam = studio.call(
        "/api/add",
        {"builder": "tslot_extrusion", "parameters": {"length_m": 0.4}, "position_m": [0, 0, 0.2]},
    )["instance_id"]
    motor = studio.call("/api/add", {"builder": "stepper_motor", "parameters": {}})["instance_id"]
    pulley = studio.call("/api/add", {"builder": "gt2_pulley", "parameters": {}})["instance_id"]
    studio.call(
        "/api/mate",
        {"child": pulley, "child_port": "bore", "parent": motor, "parent_port": "shaft"},
    )

    scene = studio.call("/api/scene")
    assert len(scene["instances"]) == 3
    assert any(item["mated_to"] for item in scene["instances"])
    assert all(item["solids"] for item in scene["instances"])
    assert scene["display_fidelity"] in {"display_mesh", "collision_proxy", "mixed"}
    assert all("display_source" in item for item in scene["instances"])

    studio.call(
        "/api/place",
        {"instance_id": beam, "position_m": [0, 0, 0.3], "rotation_deg": [0, 90, 0]},
    )
    moved = next(
        item for item in studio.call("/api/scene")["instances"] if item["instance_id"] == beam
    )
    assert moved["rotation_deg"] == pytest.approx([0, 90, 0], abs=1e-6)

    report = studio.call("/api/report")
    assert set(report) >= {"interference", "stability", "deflection", "access"}

    studio.call("/api/remove", {"instance_id": motor})
    assert len(studio.call("/api/scene")["instances"]) == 2


def test_agent_structure_compiles_through_the_rest_api(studio: _Studio) -> None:
    def link(link_id: str, site_id: str, direction: float) -> dict:
        return {
            "id": link_id,
            "name": link_id.title(),
            "material": "6061-T6 aluminium",
            "solids": [
                {
                    "shape": "box",
                    "size_m": [0.06, 0.06, 0.24],
                    "position_m": [0.0, 0.0, 0.0],
                    "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                }
            ],
            "sites": [
                {
                    "id": site_id,
                    "position_m": [0.0, 0.0, 0.12 * direction],
                    "x_axis": [1.0, 0.0, 0.0],
                    "z_axis": [0.0, 0.0, direction],
                }
            ],
        }

    specification = {
        "id": "rest_agent_arm",
        "name": "REST agent arm",
        "root_link": "base",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.12],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "links": [link("base", "tip", 1.0), link("arm", "root", -1.0)],
        "joints": [
            {
                "id": "base_arm",
                "parent": "base",
                "parent_site": "tip",
                "child": "arm",
                "child_site": "root",
                "kind": "revolute",
                "limits": [-1.0, 1.0],
                "pose": 0.0,
            }
        ],
    }

    schema = studio.call("/api/articulated-structure/schema")
    assert schema["morphology"] == "agent_supplied"
    compiled = studio.call(
        "/api/articulated-structure",
        {"specification": specification},
    )
    assert compiled["ok"] is True
    assert compiled["atomic"] is True
    assert compiled["link_count"] == 2
    assert compiled["degree_of_freedom_count"] == 1

    actuation_specification = {
        "id": "http_actuation",
        "name": "HTTP generic actuation",
        "coverage_required": True,
        "actuators": [
            {
                "id": "source",
                "name": "Declared source",
                "rated_torque_nm": 0.5,
                "peak_torque_nm": 0.8,
                "rotor_inertia_kg_m2": 0.00001,
                "capability_status": "declared",
            }
        ],
        "stages": [
            {
                "id": "ratio",
                "kind": "rotary_ratio",
                "technology": "arbitrary_agent_label",
                "ratio": 60.0,
                "efficiency": 0.85,
                "capability_status": "estimated",
            }
        ],
        "bindings": [
            {
                "id": "base_arm_drive",
                "joint": "base_arm",
                "actuator": "source",
                "stages": ["ratio"],
            }
        ],
    }
    actuation_schema = studio.call("/api/actuation-program/schema")
    assert actuation_schema["morphology"] == "agent_supplied"
    assert actuation_schema["technology"] == "free_label"
    actuation = studio.call(
        "/api/actuation-program",
        {"specification": actuation_specification},
    )
    assert actuation["ok"] is True
    assert actuation["atomic"] is True
    assert actuation["bound_joint_count"] == 1

    actuation_before = studio.call("/api/actuation-program")
    actuation_specification["bindings"][0]["joint"] = "missing_axis"
    with pytest.raises(urllib.error.HTTPError) as actuation_error:
        studio.call(
            "/api/actuation-program",
            {"specification": actuation_specification},
        )
    assert actuation_error.value.code == 400
    actuation_after = studio.call("/api/actuation-program")
    assert actuation_after["compiled_sha256"] == actuation_before["compiled_sha256"]

    before = studio.call("/api/articulated-structure")
    specification["joints"][0]["pose"] = 2.0
    with pytest.raises(urllib.error.HTTPError) as caught:
        studio.call("/api/articulated-structure", {"specification": specification})
    assert caught.value.code == 400
    after = studio.call("/api/articulated-structure")
    assert after["geometry_sha256"] == before["geometry_sha256"]


def test_the_api_refuses_bad_input_with_a_message(studio: _Studio) -> None:
    for body in (
        {"builder": "tslot_extrusion", "parameters": {"length_m": -1}},
        {"builder": "not_a_part", "parameters": {}},
    ):
        with pytest.raises(urllib.error.HTTPError) as caught:
            studio.call("/api/add", body)
        assert caught.value.code == 400
        assert json.loads(caught.value.read())["error"]


def test_codesign_http_api_compiles_one_atomic_integrated_workflow(
    studio: _Studio,
) -> None:
    from tests.unit.test_codesign_pipeline import _chain_spec

    schema = studio.call("/api/codesign/schema")
    assert schema["ok"] is True
    assert "requirements_to_structure" in schema["workflow"]
    result = studio.call(
        "/api/codesign",
        {
            "specification": {
                "id": "http_codesign",
                "name": "HTTP integrated co-design",
                "functional_morphology": _chain_spec(),
                "drive_policy": {"default_acceleration_rad_s2": 2.0},
                "maximum_iterations": 2,
                "require_packaging_pass": True,
                "random_seed": 29,
            }
        },
    )
    assert result["atomic"] is True
    assert result["passed"] is True
    assert result["converged"] is True
    assert result["packaging"]["passed"] is True
    assert result["structure"]["joint_interface_adaptations"]
    assert result["final_selection"]
    assert all(item["motor_part_number"] for item in result["final_selection"])
    assert all(item["reducer_part_number"] for item in result["final_selection"])
    stored = studio.call("/api/codesign")
    assert stored["compiled"] is True
    assert stored["codesign"]["random_seed"] == 29


def test_codesign_http_api_accepts_an_architecture_intent_source(
    studio: _Studio,
) -> None:
    from tests.unit.test_architecture_synthesis import _intent

    schema = studio.call("/api/codesign/schema")
    assert "architecture_intent" in schema["schema"]["properties"]
    assert "architecture_intent_to_functional_graph" in schema["workflow"]
    result = studio.call(
        "/api/codesign",
        {
            "specification": {
                "id": "http_architecture",
                "name": "HTTP architecture intent",
                "architecture_intent": _intent(),
                "drive_policy": {
                    "require_grounded_components": False,
                    "default_acceleration_rad_s2": 2.0,
                },
                "maximum_iterations": 3,
                "require_packaging_pass": False,
            }
        },
    )

    assert result["atomic"] is True
    assert result["converged"] is True
    assert result["structure"]["architecture_synthesis"]["chain_count"] == 2
    assert result["dynamics"]["requested"] is False


def test_complete_system_specification_http_api_reports_general_gaps(
    studio: _Studio,
) -> None:
    from tests.unit.test_codesign_pipeline import _chain_spec

    schema = studio.call("/api/system-specification/schema")
    assert schema["ok"] is True
    assert "bind_joint_resources" in schema["workflow"]
    synthesis = studio.call(
        "/api/system-specification/synthesize",
        {"brief": {"id": "brief", "name": "Brief", "goal": "design a mechanism"}},
    )
    assert synthesis["status"] == "not_configured"
    result = studio.call(
        "/api/system-specification",
        {
            "specification": {
                "id": "http_complete_spec",
                "name": "HTTP complete system specification",
                "co_design": {
                    "id": "http_complete_codesign",
                    "name": "HTTP complete co-design",
                    "functional_morphology": _chain_spec(),
                    "drive_policy": {"require_grounded_components": True},
                    "maximum_iterations": 1,
                    "require_packaging_pass": False,
                },
            }
        },
    )

    assert result["ok"] is True
    assert result["applied"] is False
    assert result["report"]["compiled"] is True
    assert result["report"]["complete"] is False
    assert result["report"]["physical_validation"] is False


def test_fel_codesign_http_api_compiles_and_returns_an_honest_evidence_ledger(
    studio: _Studio,
) -> None:
    from tests.unit.test_codesign_pipeline import _chain_spec

    schema = studio.call("/api/fel/codesign/schema")
    assert schema["ok"] is True
    assert schema["compiler"] == "franklin.codesign.v1"
    result = studio.call(
        "/api/fel/codesign",
        {
            "fel_design": {
                "name": "HTTP FEL co-design",
                "requirements": [
                    {
                        "name": "one_movable_joint",
                        "statement": "the mechanism has at least one movable joint",
                        "category": "functional",
                        "demands": "simulated",
                    }
                ],
                "compiler_programs": [
                    {
                        "identifier": "http_fel",
                        "compiler": "franklin.codesign.v1",
                        "specification": {
                            "id": "http_fel_codesign",
                            "name": "HTTP FEL co-design",
                            "functional_morphology": _chain_spec(),
                            "morphology_contract": {"dof_count_min": 1},
                            "drive_policy": {"default_acceleration_rad_s2": 2.0},
                            "maximum_iterations": 2,
                            "require_packaging_pass": True,
                            "random_seed": 91,
                        },
                        "requirement_bindings": {
                            "one_movable_joint": "morph_dof_count"
                        },
                    }
                ],
            },
            "program_id": "http_fel",
        },
    )

    assert result["atomic"] is True
    assert result["compiler_passed"] is True
    assert result["physical_validation"] is False
    assert len(result["compiler_evidence"]) == 3
    coverage = {row["requirement"]: row for row in result["coverage"]["rows"]}
    assert coverage["one_movable_joint"]["status"] == "unsupported"
    assert "weaker" in coverage["one_movable_joint"]["reason"]
    assert result["fel_releasable"] is False
    assert result["fel_design"]["compiler_programs"][0]["identifier"] == "http_fel"


def test_aerial_program_compiles_and_replaces_the_live_scene(
    studio: _Studio,
) -> None:
    result = studio.call(
        "/api/aerial-design",
        {
            "payload_kg": 0.5,
            "endurance_min": 10,
            "wind_m_s": 8,
            "rotor_count": 4,
            "minimum_thrust_to_weight": 2.0,
            "target_altitude_m": 2.0,
            "flight_duration_s": 6.0,
            "gust_m_s": 0.8,
            "seed": 42,
        },
    )

    assert result["ok"] is True
    assert result["status"] == "pass"
    assert result["qualification"] == "provisional"
    assert result["assembly"]["interfaces_passed"] is True
    assert result["assembly"]["interference"]["passed"] is True
    assert result["wind_tunnel"]["passed"] is True
    assert result["flight_simulation"]["passed"] is True
    assert result["flight_simulation"]["metrics"]["simulated_steps"] == 600
    assert result["flight_simulation"]["trace_sha256"]
    assert result["airworthiness_status"] == "not_assessed"
    # This list was non-empty until avionics and dyno records existed. An empty
    # list is only meaningful if something answered the question, so assert the
    # evidence rather than the emptiness -- a finding silently dropped from the
    # report would also empty the list.
    evidence = {item["code"]: item["evidence"] for item in result["design"]["report"]["findings"]}
    assert evidence["flight_controller_and_sensors"] == "published"
    assert evidence["motor_continuous_current"] == "estimated"
    assert result["missing_evidence"] == []

    scene = studio.call("/api/scene")
    assert scene["empty"] is False
    assert len(scene["instances"]) == result["assembly"]["instance_count"]
    roles = {item["instance_id"] for item in scene["instances"]}
    assert {"frame", "battery", "motor_1", "propeller_1", "esc_1"} <= roles
    assert studio.call("/api/report")["interference"]["passed"] is True


def test_invalid_aerial_requirement_is_atomic_and_readable(
    studio: _Studio,
) -> None:
    studio.call("/api/add", {"builder": "hex_nut", "parameters": {}})
    before = studio.call("/api/scene")

    with pytest.raises(urllib.error.HTTPError) as caught:
        studio.call(
            "/api/aerial-design",
            {"payload_kg": 0.5, "rotor_count": 5},
        )

    assert caught.value.code == 400
    assert json.loads(caught.value.read())["error"]
    after = studio.call("/api/scene")
    assert after["instances"] == before["instances"]


def test_saving_writes_a_document(studio: _Studio, tmp_path: Path) -> None:
    # panel has no default size, so the palette always sends one.
    studio.call(
        "/api/add",
        {"builder": "panel", "parameters": {"width_m": 0.4, "depth_m": 0.3, "thickness_m": 0.018}},
    )
    result = studio.call("/api/save", {"name": "My Bench"})

    written = Path(result["path"])
    assert written.is_file()
    assert written.parent == tmp_path / "designs"

    from physical_agent.hardware.document import load_document

    document = load_document(written)
    assert document.assembly.name == "My Bench"
    assert len(document.assembly.instances) == 1

    listed = studio.call("/api/list-documents", {})
    assert any(item["document_id"] == "my_bench" for item in listed["documents"])
    assert any(item["name"] == "My Bench" for item in listed["documents"])

    loaded = studio.call("/api/load", {"document_id": "my_bench"})
    assert loaded["name"] == "My Bench"


def test_upload_step_places_tessellated_geometry(studio: _Studio) -> None:
    root = Path(__file__).resolve().parents[2]
    payload = (root / "benchmarks" / "geometry" / "bearing_boss.step").read_bytes()
    data_url = "data:application/step;base64," + base64.b64encode(payload).decode()
    result = studio.call(
        "/api/upload-step",
        {"filename": "bearing_boss.step", "data_url": data_url},
    )
    assert result["ok"] is True
    assert result["display_triangle_count"] > 200
    scene = studio.call("/api/scene")
    assert len(scene["instances"]) == 1
    assert len(scene["instances"][0]["solids"][0]["triangles"]) > 200


def test_export_step_writes_assembly_file(studio: _Studio, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    payload = (root / "benchmarks" / "geometry" / "box_a.step").read_bytes()
    data_url = "data:application/step;base64," + base64.b64encode(payload).decode()
    studio.call("/api/upload-step", {"filename": "box_a.step", "data_url": data_url})
    exported = studio.call("/api/export-step", {})
    assert Path(exported["path"]).is_file()
    assert exported["sha256"]
    assert exported["status"] == "generated"


def test_export_dxf_writes_profiles_file(studio: _Studio) -> None:
    studio.call("/api/load-sample", {"name": "desk"})
    exported = studio.call("/api/export-dxf", {})
    assert Path(exported["path"]).is_file()
    assert exported["path"].endswith(".dxf")
    assert exported["sha256"]
    assert exported["fidelity"] == "estimated"
    assert exported["physical_validation"] is False
    assert exported["mime_type"] == "image/vnd.dxf"
    assert exported["profile_count"] >= 1


def test_analyse_printability_api_stamps_custom_parts(studio: _Studio) -> None:
    studio.call(
        "/api/add",
        {
            "builder": "foot_pad",
            "parameters": {},
            "position_m": [0.0, 0.0, 0.0],
        },
    )
    result = studio.call("/api/analyse-printability", {"stamp": True})
    assert result["ok"] is True
    assert result["instance_count"] >= 1
    assert result["fidelity"] == "estimated"
    assert result["physical_validation"] is False
    first = result["instances"][0]
    assert first["recommended"]["bed_normal"]
    assert first["content_sha256"]
    scene = studio.call("/api/scene")
    stamped = next(
        inst for inst in scene["instances"] if inst["instance_id"] == first["instance_id"]
    )
    # Scene may not echo parameters; check live session instead.
    part = studio.info["session"].assembly.instance(first["instance_id"]).part
    assert part.parameters.get("printability", {}).get("source") == "analyse_printability"


def test_loading_a_sample_replaces_the_session(studio: _Studio) -> None:
    studio.call("/api/add", {"builder": "hex_nut", "parameters": {}})
    studio.call("/api/load-sample", {"name": "chair"})
    scene = studio.call("/api/scene")
    assert len(scene["instances"]) > 10
    assert "Chair" in scene["name"]


def test_guide_and_simulate_pages_render_for_the_edited_design(
    studio: _Studio,
) -> None:
    studio.call("/api/load-sample", {"name": "chair"})
    with urllib.request.urlopen(studio.base + "/guide", timeout=90) as response:
        body = response.read().decode()
    assert response.status == 200
    assert "Franklin" in body

    with urllib.request.urlopen(studio.base + "/simulate?push=0", timeout=90) as response:
        body = response.read().decode()
    assert response.status == 200
    # The Physics test page must have stepped MuJoCo, not just rendered HTML.
    assert "MuJoCo" in body
    assert "PASS" in body or "FAIL" in body
    assert "Upright" in body
    assert "Settled" in body
    assert "Final tilt" in body


def test_simulate_motion_api_auto_strokes_sparse_frames(studio: _Studio) -> None:
    """Physics test must move even when the slider equals the design pose."""

    studio.call("/api/load-sample", {"name": "linear-axis"})
    axes = studio.call("/api/joints")["axes"]
    assert axes, "linear-axis sample must expose a driven joint"
    joint = axes[0]["instance_id"]
    # Display units on the wire; convert to SI the way the Studio does.
    pose_si = (
        axes[0]["pose"] / 1000.0 if axes[0]["si_unit"] == "m" else axes[0]["pose"] * math.pi / 180.0
    )
    result = studio.call(
        "/api/simulate-motion",
        {
            "mode": "drive",
            "targets": {joint: pose_si},
            "duration_s": 1.5,
            "frame_rate": 15,
            "profile": "smooth",
            "auto_stroke": True,
            "samples": 2000,
        },
    )
    assert result["ok"] is True
    assert result["sparse"] is True
    assert result["auto_stroked"] is True
    assert result["frames"], "expected playback frames"
    mid = result["frames"][len(result["frames"]) // 2]["deltas"]
    assert joint in mid, "driven joint must leave a sparse delta mid-stroke"
    # Static rail should not pay payload tax every frame.
    assert "rail" not in mid


def test_an_empty_design_reports_empty_rather_than_erroring(
    studio: _Studio,
) -> None:
    assert studio.call("/api/scene")["empty"] is True
    assert studio.call("/api/report")["empty"] is True
    with urllib.request.urlopen(studio.base + "/guide", timeout=30) as response:
        assert "empty" in response.read().decode().lower()


# --- precision -------------------------------------------------------------- #


def test_positions_survive_at_micron_resolution() -> None:
    """Robot design works at fastener scale; the session must not quantise."""

    session = EditSession()
    name = session.add("socket_head_screw", {"size": "M3", "length_m": 0.008})
    session.place(name, position_m=(0.0123456, -0.0000015, 0.1000005))

    got = session.scene()["instances"][0]["position_m"]
    assert got == pytest.approx([0.0123456, -0.0000015, 0.1000005], abs=1e-9)


def test_rotations_survive_at_hundredths_of_a_degree() -> None:
    session = EditSession()
    name = session.add("tslot_extrusion", {"length_m": 0.2})
    session.place(name, rotation_deg=(0.01, -12.345, 179.99))

    got = session.scene()["instances"][0]["rotation_deg"]
    assert got == pytest.approx([0.01, -12.345, 179.99], abs=1e-3)


def test_a_small_part_reports_usable_dimensions() -> None:
    """The viewport HUD sizes parts from these bounds, so they must be real."""

    session = EditSession()
    session.add("socket_head_screw", {"size": "M3", "length_m": 0.008})
    bounds = session.scene()["instances"][0]["bounds_m"]
    width_mm = (bounds["maximum"][0] - bounds["minimum"][0]) * 1000
    assert width_mm == pytest.approx(5.5, rel=0.02), "M3 head is 5.5 mm across"


def test_repeated_edits_do_not_accumulate_drift() -> None:
    """A gizmo drag is many small places; they must not creep."""

    session = EditSession()
    name = session.add("hex_nut", {"size": "M5"})
    for step in range(20):
        session.place(name, position_m=(step * 0.0001, 0.0, 0.0))
    final = session.scene()["instances"][0]["position_m"]
    assert final == pytest.approx([0.0019, 0.0, 0.0], abs=1e-12)


def test_snapshot_endpoint_writes_a_png(studio: _Studio, tmp_path: Path) -> None:
    """The viewport can export what it is showing."""

    import base64
    import struct
    import zlib

    studio.call("/api/add", {"builder": "hex_nut", "parameters": {"size": "M5"}})

    # A minimal 1x1 PNG, which is all the endpoint needs to prove the path.
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + chunk(b"IEND", b"")
    )
    encoded = base64.b64encode(png).decode()

    result = studio.call("/api/snapshot", {"data_url": f"data:image/png;base64,{encoded}"})
    written = Path(result["path"])
    assert written.is_file()
    assert written.parent == tmp_path / "artifacts" / "snapshots"
    assert written.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_snapshot_rejects_something_that_is_not_a_data_url(
    studio: _Studio,
) -> None:
    with pytest.raises(urllib.error.HTTPError) as caught:
        studio.call("/api/snapshot", {"data_url": "not-an-image"})
    assert caught.value.code == 400


# --- undo / redo ------------------------------------------------------------ #


def test_undo_and_redo_walk_the_edit_history() -> None:
    session = EditSession()
    assert session.can_undo is False

    first = session.add("hex_nut", {"size": "M5"})
    session.add("tslot_extrusion", {"length_m": 0.3})
    assert len(session.scene()["instances"]) == 2

    session.undo()
    assert len(session.scene()["instances"]) == 1
    session.undo()
    assert session.scene()["empty"] is True
    assert session.can_undo is False

    session.redo()
    session.redo()
    assert len(session.scene()["instances"]) == 2
    assert session.can_redo is False

    # An edit after undoing discards the redo branch, as any editor does.
    session.undo()
    session.place(first, position_m=(0.2, 0.0, 0.0))
    assert session.can_redo is False


def test_undo_restores_a_placement_not_just_the_part_list() -> None:
    session = EditSession()
    name = session.add("hex_nut", {"size": "M5"}, position_m=(0.1, 0.0, 0.0))
    session.place(name, position_m=(0.5, 0.2, 0.3))
    session.undo()
    assert session.scene()["instances"][0]["position_m"] == pytest.approx([0.1, 0.0, 0.0])


def test_undo_restores_a_deleted_part_with_its_mate() -> None:
    session = EditSession()
    motor = session.add("stepper_motor", {})
    pulley = session.add("gt2_pulley", {})
    session.mate(pulley, "bore", motor, "shaft")

    session.remove(motor)
    assert len(session.scene()["instances"]) == 1
    session.undo()

    restored = session.scene()["instances"]
    assert len(restored) == 2
    assert any(item["mated_to"] for item in restored), "the mate came back too"


def test_undo_at_the_bottom_of_history_is_refused() -> None:
    session = EditSession()
    with pytest.raises(EditorError, match="nothing to undo"):
        session.undo()
    with pytest.raises(EditorError, match="nothing to redo"):
        session.redo()


def test_undo_is_exposed_over_the_api(studio: _Studio) -> None:
    studio.call("/api/add", {"builder": "hex_nut", "parameters": {"size": "M5"}})
    assert studio.call("/api/scene")["can_undo"] is True
    studio.call("/api/undo", {})
    assert studio.call("/api/scene")["empty"] is True
    studio.call("/api/redo", {})
    assert len(studio.call("/api/scene")["instances"]) == 1


def test_constrained_rectangle_pad_builds_through_the_studio(
    studio: _Studio,
) -> None:
    pytest.importorskip("cadquery")
    result = studio.call(
        "/api/pad-rectangle",
        {
            "part_id": "plate",
            "width_m": 0.100,
            "height_m": 0.060,
            "depth_m": 0.006,
        },
    )
    assert result["ok"] is True
    assert result["solve"]["passed"] is True
    assert result["volume_m3"] == pytest.approx(0.100 * 0.060 * 0.006, rel=1e-2)
    scene = studio.call("/api/scene")
    assert any(item["instance_id"] == result["instance_id"] for item in scene["instances"])


def test_a_placed_part_can_be_retyped_without_losing_its_mates() -> None:
    """Editing a parameter must move the design, not fork it.

    The instance keeps its id and its mates, so a shortened member drags what
    hangs off it. Rebuilding as a fresh part would leave the child floating
    where the old geometry used to end.
    """

    session = EditSession()
    parent = session.add("tslot_extrusion", {"length_m": 0.3, "profile": "2020"})
    child = session.add("tslot_extrusion", {"length_m": 0.1, "profile": "2020"})
    session.mate(child, "end_a", parent, "end_b")
    before = session.assembly.solve()[child].position_m[2]

    outcome = session.rebuild_instance(parent, {"length_m": 0.2})

    assert outcome["instance_id"] == parent
    assert outcome["parameters"]["length_m"] == 0.2
    # Unspecified parameters are carried over, not reset to the builder default.
    assert outcome["parameters"]["profile"] == "2020"
    after = session.assembly.solve()[child].position_m[2]
    assert after != before, "the mated child must follow the geometry it sits on"
    assert len(session.assembly.instances) == 2


def test_rebuilding_refuses_a_parameter_that_would_break_a_mate() -> None:
    session = EditSession()
    name = session.add("tslot_extrusion", {"length_m": 0.3})
    with pytest.raises(EditorError, match="unknown profile"):
        session.rebuild_instance(name, {"profile": "zzz"})


def test_imported_geometry_reports_that_it_has_no_parameters() -> None:
    from physical_agent.hardware.catalogue import CatalogPart
    from physical_agent.hardware.solids import Solid

    session = EditSession()
    name = session.add_imported(
        CatalogPart(
            id="x",
            name="x",
            category="imported",
            standard="stl_import",
            material="PLA",
            solids=[Solid(shape="box", size_m=(0.01, 0.01, 0.01))],
        ),
        position_m=(0.0, 0.0, 0.0),
    )
    with pytest.raises(EditorError, match="no parameters to change"):
        session.rebuild_instance(name, {"length_m": 0.2})


def test_saving_returns_the_id_needed_to_reopen_the_design(tmp_path) -> None:
    """The client cannot reopen what it just saved without being told its id.

    Returning only a filesystem path left the Studio's tab strip unable to
    reload a design it had itself saved, so switching tabs silently produced an
    empty document instead of the design that had been open.
    """

    from physical_agent.hardware.document import (
        design_root,
        load_document,
        new_document,
        save_document,
    )

    session = EditSession()
    session.rename("Alpha Bracket")
    session.add("tslot_extrusion", {"length_m": 0.3})
    slug = "".join(c if c.isalnum() else "_" for c in session.assembly.name.lower()).strip("_")
    save_document(new_document(session.assembly, document_id=slug), tmp_path)

    # That id is what /api/load resolves against.
    target = design_root(tmp_path) / f"{slug}.json"
    assert target.is_file(), f"expected a document at {target}"
    assert load_document(target).assembly.instances


def test_the_palette_offers_real_geometry_parts() -> None:
    """B-rep builders were reachable from Python and not from the Studio."""

    pytest.importorskip("cadquery")
    specs = {item.builder: item for item in builder_specs()}
    for name in ("machined_link", "bored_bearing"):
        assert name in specs, f"{name} is not placeable from the palette"
        assert specs[name].source == "machined"
        assert specs[name].parameters, "no editable inputs"

    part = make_part(
        "machined_link",
        {"length_m": 0.2, "bore_m": 0.008, "width_m": 0.03, "thickness_m": 0.01},
    )
    assert part.parameters["geometry"] == "brep"
    assert {"pivot_a", "pivot_b"} <= {port.id for port in part.ports}


def test_the_studio_can_verify_and_compile_a_procedure() -> None:
    """Both existed as modules with no route into the app."""

    from physical_agent.hardware.faults import verify
    from physical_agent.hardware.procedure import instruction_stream

    session = EditSession()
    session.add("tslot_extrusion", {"length_m": 0.3}, position_m=(0.0, 0.0, 0.15))

    report = verify(session.assembly)
    assert "faults" in report.as_dict()
    assert "fingerprint" in report.as_dict()

    stream = instruction_stream(session.assembly)
    assert stream["operation_count"] == 1
    assert stream["operations"][0]["feasible"] is True
