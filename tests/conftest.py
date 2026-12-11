"""Test harness acknowledgment for direct library calls.

Franklin's verifier gate requires that any process calling verifier functions
has acknowledged the harness instructions (AGENTS.md invariants). For MCP
clients this is done via get_harness_instructions → acknowledge_harness_instructions.
For direct library/test usage, setting FRANKLIN_HARNESS_ACK=1 is the documented
human/test escape hatch (harness_gate.py _ENV_ACK).

This conftest ensures the test suite runs with the gate acknowledged, so that
tests exercising verify(), replay_design_transcript(), etc. do not fail with
'harness_orientation_required' when run via `pytest` without an explicit env.
"""

import os

from physical_agent.harness_gate import harness_instructions_payload

# The contract's own hash, read from the contract. A literal "1" no longer
# counts anywhere, deliberately.
os.environ.setdefault(
    "FRANKLIN_HARNESS_ACK",
    harness_instructions_payload()["content_sha256"][:16],
)
