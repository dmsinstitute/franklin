"""The library-boundary harness gate.

The MCP server has always refused un-oriented tool calls. Nothing refused a
direct ``from physical_agent.hardware import wbc``, and an agent with a shell
reaches for exactly that because it is faster — so a whole design session could
run without the operating rules ever being shown. These tests pin the gate that
closes it.

The gate is orientation, not security: the environment escape below is
deliberate and anyone can set it. What is being tested is that the rules cannot
be *silently* skipped — that an un-oriented call fails loudly, carrying the
contract in the failure.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from physical_agent import harness_gate


def _in_clean_process(body: str) -> subprocess.CompletedProcess[str]:
    """Run a snippet with pytest absent from sys.modules.

    The gate treats a test run as oriented, so testing the un-oriented path
    from inside pytest requires a child interpreter. Without this the gate
    would appear to work while never actually being exercised.
    """

    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output=True, text=True, timeout=300,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "src"},
    )


def test_a_test_run_counts_as_oriented() -> None:
    # Otherwise the suite would have to acknowledge in every module.
    state = harness_gate.orientation_state()
    assert state["oriented"] is True
    assert state["via"] in {"pytest", "environment", "acknowledged"}


def test_an_unoriented_process_is_refused() -> None:
    result = _in_clean_process("""
        from physical_agent.harness_gate import HarnessNotAcknowledged
        from physical_agent.hardware.world import generate_world, evaluate
        try:
            evaluate(None, generate_world("flat", seed=0))
            print("NOT_GATED")
        except HarnessNotAcknowledged as exc:
            print("GATED")
            print(str(exc))
    """)
    assert "GATED" in result.stdout, result.stderr[-2000:]
    assert "NOT_GATED" not in result.stdout


def test_the_refusal_carries_the_rules_not_a_pointer() -> None:
    # Being told where the documentation lives is not being told what it says.
    result = _in_clean_process("""
        from physical_agent.harness_gate import HarnessNotAcknowledged
        from physical_agent.hardware.electrical import analyse_electrical
        try:
            analyse_electrical(None)
        except HarnessNotAcknowledged as exc:
            print(str(exc))
    """)
    message = result.stdout
    assert "Operating invariants" in message
    assert "generate_world" in message, "the terrain rules must reach the reader"
    assert "physical validation" in message.lower()
    assert len(message) > 2000, "a one-line pointer is not orientation"


def test_acknowledging_opens_the_gate() -> None:
    result = _in_clean_process("""
        from physical_agent.harness_gate import get_and_acknowledge, orientation_state
        get_and_acknowledge(echo=False)
        print("VIA", orientation_state()["via"])
        from physical_agent.hardware.world import generate_world, evaluate
        try:
            evaluate(None, generate_world("flat", seed=0))
        except AttributeError:
            print("PASSED_GATE")
    """)
    assert "VIA acknowledged" in result.stdout, result.stderr[-1500:]
    assert "PASSED_GATE" in result.stdout


def test_mcp_style_acknowledge_opens_library_gate() -> None:
    """MCP calls acknowledge_harness, not get_and_acknowledge.

    Transport unlock without mark_oriented left nested @gated verifiers
    refused — design_aerial_vehicle died on check_interference after ack.
    """

    result = _in_clean_process("""
        from physical_agent.harness_gate import (
            acknowledge_harness,
            harness_instructions_payload,
            orientation_state,
            require_orientation,
        )
        payload = harness_instructions_payload()
        acknowledge_harness(
            version=payload["version"],
            content_sha256=payload["content_sha256"],
        )
        print("VIA", orientation_state()["via"])
        require_orientation("analysis.check_interference")
        print("LIBRARY_OPEN")
    """)
    assert "VIA acknowledged" in result.stdout, result.stderr[-1500:]
    assert "LIBRARY_OPEN" in result.stdout, result.stderr[-1500:]


def test_the_environment_escape_works_for_humans_and_ci() -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            from physical_agent.harness_gate import orientation_state
            print("VIA", orientation_state()["via"])
        """)],
        capture_output=True, text=True, timeout=120,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "src",
             harness_gate._ENV_ACK: harness_gate
                 .harness_instructions_payload()["content_sha256"]},
    )
    assert "VIA environment" in result.stdout, result.stderr[-800:]


def test_a_stale_acknowledgement_is_refused() -> None:
    # The version/hash pair exists so a change to the rules forces a fresh
    # read rather than a cached nod.
    payload = harness_gate.harness_instructions_payload()
    with pytest.raises(ValueError, match="content hash mismatch"):
        harness_gate.acknowledge_harness(
            version=payload["version"], content_sha256="0" * 64)
    with pytest.raises(ValueError, match="version mismatch"):
        harness_gate.acknowledge_harness(
            version="0", content_sha256=payload["content_sha256"])


def test_every_gated_entry_point_declares_itself() -> None:
    # A decoration that lost its marker is a gate nobody can audit.
    import importlib
    import pathlib

    # Collect by identity: a gated function imported into a second module is
    # the same function, and counting it twice says nothing about the gate.
    seen: dict[int, str] = {}
    for path in sorted(pathlib.Path("src/physical_agent/hardware").glob("*.py")):
        if path.stem == "__init__":
            continue
        module = importlib.import_module(f"physical_agent.hardware.{path.stem}")
        for name in dir(module):
            function = getattr(module, name, None)
            label = getattr(function, "__franklin_gated__", None)
            if label is not None:
                seen[id(function)] = label
    labels = list(seen.values())
    assert len(labels) >= 60, f"expected the verifier surface to be gated, got {len(labels)}"
    assert len(set(labels)) == len(labels), "each gated function needs its own label"
