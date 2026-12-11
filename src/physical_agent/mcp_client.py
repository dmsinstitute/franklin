"""Drive the MCP server from a shell, one tool call at a time.

Existing tests exercise the tools from inside pytest. That proves the tools
work; it does not let a person — or a model with a terminal — actually use
them. This module makes the same MCP surface reachable from outside the test
suite, so a loop can be driven interactively and its transcript kept.

Calls run through a real MCP client session against the real server, so
argument validation, schema checking and JSON transport all apply. Design
sessions live in server memory for the duration of one invocation; persistence
across invocations is what ``save_design`` and ``load_design`` are for, and
using them is the point rather than a workaround.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.mcp_server import build_server


async def _run(calls: list[dict[str, Any]], workspace: str) -> list[dict[str, Any]]:
    from mcp.shared.memory import create_connected_server_and_client_session

    server = build_server(
        design_registry=DesignSessionRegistry(workspace), workspace=workspace
    )
    results: list[dict[str, Any]] = []
    async with create_connected_server_and_client_session(
        server._mcp_server
    ) as client:
        for call in calls:
            name = call["tool"]
            arguments = call.get("arguments") or {}
            # Let a later call reuse an id returned by an earlier one, so a
            # multi-step loop does not need the caller to paste ids by hand.
            arguments = _resolve(arguments, results)
            outcome = await client.call_tool(name, arguments)
            text = outcome.content[0].text if outcome.content else ""
            try:
                payload: Any = json.loads(text)
            except json.JSONDecodeError:
                payload = {"raw": text}
            results.append(
                {"tool": name, "arguments": arguments, "result": payload}
            )
    return results


def _resolve(arguments: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Substitute ``{{step.N.field}}`` references from earlier results."""

    def lookup(token: str) -> Any:
        # `step.N.a.b.c` — any depth, not just one field.
        #
        # The single-level form could not express the protocol's own mandatory
        # first step: orientation returns {"harness": {"version": ...,
        # "content_sha256": ...}}, so acknowledging it from a script was
        # impossible and every scripted run had to start with a tool call the
        # server now refuses.
        parts = token.split(".")
        if len(parts) < 3 or parts[0] != "step":
            raise ValueError(
                f"cannot resolve reference {token!r}; expected "
                "'step.<index>.<field>[.<field>...]'")
        payload = results[int(parts[1])]["result"]
        walked: list[str] = []
        for field in parts[2:]:
            if not isinstance(payload, dict) or field not in payload:
                where = ".".join(walked) or "the result"
                raise ValueError(
                    f"step {parts[1]} returned no {field!r} under {where}: "
                    f"{sorted(payload) if isinstance(payload, dict) else type(payload)}"
                )
            payload = payload[field]
            walked.append(field)
        return payload

    resolved: dict[str, Any] = {}
    for key, value in arguments.items():
        if (
            isinstance(value, str)
            and value.startswith("{{")
            and value.endswith("}}")
        ):
            resolved[key] = lookup(value[2:-2].strip())
        else:
            resolved[key] = value
    return resolved


def _flatten(error: BaseException) -> list[BaseException]:
    """Every leaf exception inside a (possibly nested) ExceptionGroup."""

    if isinstance(error, BaseExceptionGroup):
        return [leaf for item in error.exceptions for leaf in _flatten(item)]
    return [error]


def call_tools(
    calls: list[dict[str, Any]], *, workspace: str | Path = "."
) -> list[dict[str, Any]]:
    """Run an ordered list of ``{"tool": ..., "arguments": {...}}`` calls."""

    try:
        return asyncio.run(_run(calls, str(workspace)))
    except BaseExceptionGroup as group:
        # The client session runs inside an anyio task group, which repackages
        # everything as an ExceptionGroup. A caller who wrote a bad script
        # should see "step 0 returned no 'foo'", not a nested traceback.
        flat = _flatten(group)
        if len(flat) == 1:
            raise flat[0] from None
        raise


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - entrypoint
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="pa mcp-call",
        description="Call Franklin MCP tools from the shell.",
    )
    parser.add_argument(
        "script",
        help='JSON list of {"tool":..., "arguments":{...}}, or "-" for stdin',
    )
    parser.add_argument("--workspace", default=".")
    parser.add_argument(
        "--quiet", action="store_true", help="print only the final result"
    )
    args = parser.parse_args(argv)

    text = sys.stdin.read() if args.script == "-" else args.script
    # A path or inline JSON, decided by looking rather than by guessing: a long
    # inline document makes Path.is_file() raise ENAMETOOLONG, not return False.
    candidate = text.strip()
    if not candidate.startswith(("[", "{")):
        try:
            if Path(candidate).is_file():
                text = Path(candidate).read_text(encoding="utf-8")
        except OSError:
            pass
    calls = json.loads(text)
    if isinstance(calls, dict):
        calls = [calls]

    results = call_tools(calls, workspace=args.workspace)
    payload = results[-1] if args.quiet else results
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["call_tools", "main"]
