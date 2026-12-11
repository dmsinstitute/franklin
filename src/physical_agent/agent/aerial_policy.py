"""An aerial design policy for :func:`physical_agent.agent.loop.run_design_session`.

The repair here changes the *aircraft*, never the requirement. Relaxing the
payload or the endurance until the design passes would produce a session that
always terminates ``verified`` and means nothing; the requirement is the thing
being tested against.

One bounded lever: **more rotors**. A thrust shortfall is answered by 4 → 6 → 8,
which adds disc area and installed thrust at the cost of mass and arms, and is
bounded by the rotor counts the sizing model supports.

There is deliberately no arm-length lever. ``AerialRequirement`` carries no arm
or radius field — the sizing model derives the motor radius itself — so a
proposal that asked for a longer arm would verify as the identical aircraft and
burn the revision budget re-deriving a failure the loop already had.

Anything the rotor ladder does not answer — an endurance shortfall with rotors
exhausted, a voltage incompatibility, a missing dyno row — makes the policy
decline, and the session ends ``blocked`` with the findings attached. Declining
is the useful answer: it says the inventory cannot meet the requirement, which
is a fact about the catalogue rather than a failure of effort.

A note on ``passed``. The sizing model treats missing *evidence* as
non-blocking, so a design can pass while its motor has no published continuous
current rating. The policy therefore reports ``evidence_gaps`` alongside the
verdict: a session that terminates ``verified`` with gaps open is a different
claim from one that terminates with none, and the transcript should not blur
them.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from physical_agent.agent.loop import RepairNotApplicable, VerificationResult

#: Rotor counts the sizing model supports, in the order the repair tries them.
ROTOR_LADDER: tuple[int, ...] = (4, 6, 8)

#: Findings the rotor ladder is a legitimate answer to.
THRUST_CODES = frozenset(
    {
        "thrust_to_weight_margin",
        "wind_thrust_capacity",
        "maximum_thrust_model_available",
    }
)


class AerialProposal(BaseModel):
    """One candidate aircraft configuration."""

    model_config = ConfigDict(extra="forbid")

    revision: int = 0
    rotor_count: int = 4
    #: What produced this proposal, surfaced by the loop as the strategy.
    strategy: str | None = None


class AerialPolicy:
    """Propose an aircraft, size it, and repair it within bounds."""

    name = "aerial"

    def __init__(self, *, workspace: Any = None) -> None:
        self.workspace = workspace

    def propose(self, goal: Any, *, revision: int) -> AerialProposal:
        return AerialProposal(revision=revision, rotor_count=goal.rotor_count)

    def verify(self, goal: Any, proposal: AerialProposal) -> VerificationResult:
        from physical_agent.hardware.aerial import design_multirotor

        requirement = goal.model_copy(update={"rotor_count": proposal.rotor_count})
        outcome = design_multirotor(requirement, workspace=self.workspace)
        report = outcome.report
        findings = [
            {
                "code": item.code,
                "status": item.status,
                "passed": item.passed,
                "blocking": item.blocking,
                "detail": item.detail,
            }
            for item in report.findings
        ]
        gaps = [
            item["code"] for item in findings
            if not item["passed"] and not item["blocking"]
        ]
        return VerificationResult(
            passed=bool(report.passed),
            findings=findings,
            detail={
                "status": outcome.status,
                # Non-blocking findings that still failed. ``passed`` steps over
                # these by design, so a transcript that only recorded the
                # verdict would read as though nothing was outstanding.
                "evidence_gaps": gaps,
                "evaluated_candidates": outcome.evaluated_candidates,
                "qualification": report.qualification,
                "rotor_count": proposal.rotor_count,
                "takeoff_mass_kg": round(report.mass.takeoff_mass_kg, 4),
                "thrust_to_weight": round(report.thrust_to_weight, 3),
                "available_thrust_n": round(report.available_thrust_n, 2),
                "estimated_endurance_s": round(report.estimated_endurance_s, 1),
                "artifact_sha256": report.artifact_sha256,
                "motor": report.selection.motor.part_number,
                "battery": report.selection.battery.part_number,
                "propeller": report.selection.propeller.part_number,
            },
        )

    def repair(
        self,
        goal: Any,
        proposal: AerialProposal,
        findings: list[dict[str, Any]],
    ) -> AerialProposal:
        failed = {
            str(item.get("code"))
            for item in findings
            if not item.get("passed")
        }
        if not failed:
            raise RepairNotApplicable(
                "the design did not pass, but no finding failed; there is "
                "nothing for a bounded repair to act on"
            )

        index = ROTOR_LADDER.index(proposal.rotor_count) if (
            proposal.rotor_count in ROTOR_LADDER
        ) else len(ROTOR_LADDER) - 1

        if failed & THRUST_CODES and index + 1 < len(ROTOR_LADDER):
            nxt = ROTOR_LADDER[index + 1]
            return proposal.model_copy(
                update={
                    "revision": proposal.revision + 1,
                    "rotor_count": nxt,
                    "strategy": f"rotor_count {proposal.rotor_count} -> {nxt}",
                }
            )

        raise RepairNotApplicable(
            "the rotor ladder does not address "
            + ", ".join(sorted(failed))
            + (
                "; the rotor ladder is exhausted"
                if index + 1 >= len(ROTOR_LADDER)
                else ""
            )
        )


__all__ = [
    "ROTOR_LADDER",
    "THRUST_CODES",
    "AerialPolicy",
    "AerialProposal",
]
