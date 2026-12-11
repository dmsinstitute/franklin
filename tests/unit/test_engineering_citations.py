"""Engineering citation gate and guidelines campaign."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.design_campaign import (
    engineering_guidelines_playbook,
    list_design_goals,
    list_design_playbooks,
    run_design_campaign,
)
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.engineering_citations import (
    EngineeringCitation,
    attach_part_citation,
    check_part_citations,
    seed_citations_from_catalogue,
)
from physical_agent.hardware.solids import Solid, Transform


def test_guidelines_goal_and_playbook_listed() -> None:
    goals = {item["id"]: item for item in list_design_goals()}
    assert "engineering_cited_design" in goals
    assert goals["engineering_cited_design"]["builder"] == "engineering_guidelines"
    books = {item["id"]: item for item in list_design_playbooks()}
    assert "engineering_guidelines_v1" in books
    assert engineering_guidelines_playbook().id == "engineering_guidelines_v1"


def test_linear_axis_campaign_seeds_standard_cites(tmp_path: Path) -> None:
    report = run_design_campaign(
        goal_id="engineering_cited_design",
        workspace=tmp_path,
        save_transcript=True,
        write_checkpoint=True,
        seed=1,
    )
    assert report["status"] == "passed"
    assert report["ok"] is True
    assert report["physical_validation"] is False
    citations = report["citations"]
    assert citations["ok"] is True
    assert citations["covered_count"] >= 1
    assert citations["missing_count"] == 0
    events = [item["kind"] for item in report["events"]]
    assert "seed_citations" in events
    assert "citation_gate" in events


def test_uncited_custom_part_blocks_campaign(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    session.editor.assembly.add(
        "mystery",
        CatalogPart(
            id="mystery_bracket",
            name="Mystery bracket",
            category="hardware",
            standard="",
            material="aluminium 6061-T6",
            mass_kg=0.2,
            solids=[Solid(shape="box", size_m=(0.05, 0.04, 0.01))],
            parameters={"procurement": "buy", "builder": "custom"},
        ),
        world_transform=Transform(),
    )
    report = run_design_campaign(
        goal_id="engineering_cited_design",
        workspace=tmp_path,
        registry=registry,
        session=session,
        save_transcript=False,
    )
    # Goal sample is linear-axis by default — pass empty sample via contract.
    # Using the live session with mystery part: seed won't cite it → blocked.
    assert report["status"] == "blocked"
    assert report["ok"] is False
    assert any("mystery" in a for a in report["next_actions"])


def test_journal_cite_requires_content_hash() -> None:
    with pytest.raises(ValueError, match="content_sha256"):
        EngineeringCitation(
            kind="journal_article",
            locator="10.1000/fake.doi.invented",
            status="declared",
            asserted_by="test",
        )


def test_attach_real_standard_cite_passes_gate() -> None:
    assembly = Assembly(id="a", name="a")
    assembly.add(
        "rail",
        CatalogPart(
            id="rail",
            name="rail",
            category="linear_motion",
            standard="",
            material="steel",
            mass_kg=0.5,
            solids=[Solid(shape="box", size_m=(0.2, 0.015, 0.01))],
            parameters={"procurement": "buy"},
        ),
    )
    assert check_part_citations(assembly)["ok"] is False
    attach_part_citation(
        assembly,
        "rail",
        EngineeringCitation(
            kind="standard",
            locator="HIWIN MGN15 profiled rail (manufacturer catalogue designation)",
            status="declared",
            asserted_by="test",
        ),
    )
    assert check_part_citations(assembly)["ok"] is True


def test_seed_does_not_invent_urls() -> None:
    registry = DesignSessionRegistry(".")
    session = registry.create_from_sample("linear-axis")
    before = dict(session.assembly.parameter_records.get("part_citations") or {})
    assert before == {}
    seed = seed_citations_from_catalogue(session.assembly)
    assert seed["ok"] is True
    # Standards parts get standard cites, not invented https DOIs.
    ledger = session.assembly.parameter_records["part_citations"]
    for cites in ledger.values():
        for cite in cites:
            if cite["kind"] == "journal_article":
                raise AssertionError("seed must not invent journal cites")
            if cite["kind"] == "standard":
                assert cite["locator"]
                assert not cite["locator"].startswith("10.")
