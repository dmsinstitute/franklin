"""A capability must be an artifact with an envelope, not a function somebody wrote.

The loop under test is the one docs/pide-architecture.md names as the strongest
part of the idea and then says does not exist: a request that no capability
covers produces a typed gap, development produces a versioned artifact scored
on trials it has never seen, and the original request is then re-checked
against it.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.capability import (
    Capability,
    CapabilityError,
    detect_gap,
    develop_capability,
    latest_capability,
    list_capabilities,
    recompile_with_capabilities,
    register_capability,
)
from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.solids import Solid, Transform


def _assembly() -> Assembly:
    part = CatalogPart(id="tool", name="tool", category="hardware", standard="x",
                       material="carbon steel",
                       solids=[Solid(shape="box", size_m=(0.05, 0.05, 0.05),
                                     material="carbon steel")])
    assembly = Assembly(id="a", name="a", free_standing=False)
    assembly.add("tool", part, world_transform=Transform())
    return assembly


def _grasp_trial(condition: dict, margin: float) -> bool:
    """A skill with a real optimum: heavier blocks sag, shifting the window."""

    sag = 0.14 * (condition["block_width_m"] - 0.040)
    return 0.003 <= margin - sag <= 0.015


def _develop(assembly: Assembly, *, upper: float, width_max: float, seed: int):
    return develop_capability(
        assembly, capability_id="grasp_block",
        parameter_name="aperture_margin_m", parameter_range=(0.002, upper),
        conditions={"block_width_m": (0.040, width_max)},
        trial=_grasp_trial, trials=60, candidates=13, seed=seed)


def test_an_unregistered_capability_is_a_typed_gap() -> None:
    gap = detect_gap(_assembly(), capability_id="grasp_block",
                     request={"block_width_m": 0.078})
    assert gap is not None and gap.kind == "absent"
    assert gap.recovery_options


def test_development_produces_a_versioned_artifact() -> None:
    assembly = _assembly()
    outcome = _develop(assembly, upper=0.020, width_max=0.070, seed=7)
    assert outcome["accepted"] is True
    capability = latest_capability(assembly, "grasp_block")
    assert capability is not None and capability.version == 1
    assert capability.parameters["aperture_margin_m"] > 0.0
    assert capability.evidence == "estimated"


def test_the_envelope_is_what_was_exercised_not_what_was_asked_for() -> None:
    """A capability may only claim conditions it was actually tried under."""

    assembly = _assembly()
    _develop(assembly, upper=0.020, width_max=0.070, seed=7)
    bounds = latest_capability(assembly, "grasp_block").envelope.bounds
    low, high = bounds["block_width_m"]
    assert 0.040 <= low and high <= 0.070


def test_success_is_scored_on_trials_the_search_never_saw() -> None:
    """Reporting the training score is how you ship a skill that works once."""

    outcome = _develop(_assembly(), upper=0.020, width_max=0.070, seed=7)
    assert outcome["held_out_success_rate"] == outcome["capability"]["success_rate"]
    assert outcome["capability"]["held_out_trials"] > 0
    # The gap between search and held-out is reported rather than buried.
    assert "optimism" in outcome


def test_an_unqualified_capability_is_not_registered() -> None:
    """A fixed parameter cannot cover a window that shifts faster than it.

    The trial's usable margin moves with block width, so over a wide enough
    range no single value clears the bar — and the correct outcome is to refuse
    the artifact rather than register a skill that mostly fails.
    """

    assembly = _assembly()
    outcome = develop_capability(
        assembly, capability_id="wide_grasp",
        parameter_name="aperture_margin_m", parameter_range=(0.002, 0.030),
        conditions={"block_width_m": (0.040, 0.200)},
        trial=_grasp_trial, trials=60, candidates=13, seed=3)
    assert outcome["accepted"] is False
    assert latest_capability(assembly, "wide_grasp") is None


def test_a_request_outside_the_envelope_stays_a_gap() -> None:
    assembly = _assembly()
    _develop(assembly, upper=0.020, width_max=0.070, seed=7)
    gap = detect_gap(assembly, capability_id="grasp_block",
                     request={"block_width_m": 0.085})
    assert gap is not None and gap.kind == "outside_envelope"
    assert gap.outside and "block_width_m" in gap.outside[0]


def test_developing_a_wider_capability_unblocks_the_request() -> None:
    """The last arrow: recompile the original transformation."""

    assembly = _assembly()
    _develop(assembly, upper=0.020, width_max=0.070, seed=7)
    blocked = recompile_with_capabilities(
        assembly, [{"capability_id": "grasp_block",
                    "request": {"block_width_m": 0.085}}])
    assert blocked["ok"] is False

    _develop(assembly, upper=0.026, width_max=0.090, seed=11)
    unblocked = recompile_with_capabilities(
        assembly, [{"capability_id": "grasp_block",
                    "request": {"block_width_m": 0.085}}])
    assert unblocked["ok"] is True
    assert unblocked["resolved"][0]["capability"] == "grasp_block@v2"


def test_a_version_cannot_be_overwritten() -> None:
    """Something may have run against v1, and a registry that replaces it
    silently can never say what a recorded result belonged to."""

    assembly = _assembly()
    _develop(assembly, upper=0.020, width_max=0.070, seed=7)
    existing = latest_capability(assembly, "grasp_block")
    with pytest.raises(CapabilityError, match="already registered"):
        register_capability(assembly, Capability.model_validate(
            existing.model_dump(mode="json")))
    assert len(list_capabilities(assembly)) == 1


def test_development_is_deterministic_for_a_seed() -> None:
    """A capability artifact has to be able to sit in a design episode."""

    first = _develop(_assembly(), upper=0.020, width_max=0.070, seed=5)
    second = _develop(_assembly(), upper=0.020, width_max=0.070, seed=5)
    assert first["content_sha256"] == second["content_sha256"]
