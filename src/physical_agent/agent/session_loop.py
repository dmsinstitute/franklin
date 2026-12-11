"""Run a multi-iteration generative design session to completion or budget."""

from __future__ import annotations

from typing import Any, Mapping

from physical_agent.agent.design import (
    DesignFinding,
    DesignGoal,
    DesignRevision,
    DesignSession,
    propose_planar_arm,
    repair_unreachable_by_lengthening,
)

# Imported lazily. ``adapters.planar_arm`` imports ``agent.design``, which
# initialises the ``agent`` package, which imports this module — so importing
# the adapter at module scope makes ``physical_agent.adapters.planar_arm`` the
# only valid entry point into the cycle. Anything that reached the adapter
# first, such as running tests/unit/test_design_session.py on its own, failed
# with a partially initialised module.
def _adapter() -> Any:
    from physical_agent.adapters import planar_arm

    return planar_arm


def _session_id(goal: DesignGoal) -> str:
    import hashlib
    import json

    payload = goal.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return f"session-{digest[:16]}"


def run_planar_arm_design_session(
    goal: DesignGoal | Mapping[str, Any],
) -> tuple[DesignSession, list[dict[str, Any]]]:
    """Propose → verify → repair until pass or revision budget.

    Returns the session and a list of scene manifests (one per revision).
    """

    typed = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    session = DesignSession(session_id=_session_id(typed), goal=typed)
    scenes: list[dict[str, Any]] = []
    proposal = propose_planar_arm(typed, revision=0)
    strategy: str | None = None

    for _ in range(typed.max_revisions + 1):
        report = _adapter().verify_planar_arm_proposal(typed, proposal)
        findings = [
            item if isinstance(item, DesignFinding) else DesignFinding.model_validate(item)
            for item in report["findings"]
        ]
        passed = bool(report["passed"])
        revision = DesignRevision(
            revision=proposal.revision,
            proposal=proposal.model_copy(
                update={"verification_status": "pass" if passed else "fail"}
            ),
            findings=findings,
            passed=passed,
            strategy=strategy,
        )
        session.revisions.append(revision)
        scene = _adapter().build_planar_arm_scene(
            typed,
            proposal,
            verification={**report, "findings": [item.model_dump(mode="json") for item in findings]},
        )
        scenes.append(scene)
        if passed:
            session.status = "verified"
            break
        if proposal.revision >= typed.max_revisions:
            session.status = "budget_exhausted"
            break
        try:
            proposal = repair_unreachable_by_lengthening(typed, proposal, findings)
            strategy = "lengthen_links"
        except ValueError:
            session.status = "blocked"
            break
    else:
        session.status = "budget_exhausted"

    return session, scenes


__all__ = ["run_planar_arm_design_session"]
