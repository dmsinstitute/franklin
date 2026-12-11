#!/usr/bin/env python3
"""Private stdio MCP server for creating and checking Franklin drafts."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.mcp_server import _guard_design, build_server

DRAFT_TOOLS = frozenset({
    "get_harness_instructions",
    "acknowledge_harness_instructions",
    "list_parts",
    "inspect_design",
    "get_part",
    "add_part",
    "mate_parts",
    "remove_instance",
    "undo_design",
    "redo_design",
    "check_design_collisions",
    "check_requirements",
})


async def make_server(workspace: Path):
    drafts = DesignSessionRegistry(workspace)
    server = build_server(design_registry=drafts, workspace=str(workspace))

    for tool in await server.list_tools():
        if tool.name not in DRAFT_TOOLS:
            server.remove_tool(tool.name)

    @server.tool(structured_output=False)
    def start_draft() -> str:
        """Create an empty Franklin CAD draft and return its session ID."""
        return json.dumps(drafts.create().inspect(), default=str)

    @server.tool(structured_output=False)
    def save_draft(session_id: str) -> str:
        """Save this draft as an editable Franklin design in the connector workspace."""
        return _guard_design(drafts, session_id, lambda draft: draft.save(document_id=session_id))

    @server.tool(structured_output=False)
    def export_draft_step(session_id: str) -> str:
        """Write a STEP file for this draft in the connector workspace."""
        def write_step(draft):
            target = workspace / "artifacts" / "exports" / f"{session_id}.step"
            target.parent.mkdir(parents=True, exist_ok=True)
            return draft.export_step(path=target)

        return _guard_design(drafts, session_id, write_step)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help="Dedicated draft directory")
    workspace = parser.parse_args().workspace.resolve()
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    server = asyncio.run(make_server(workspace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
