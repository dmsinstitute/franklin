"""The load case: one statement of demand that sizers and gates both read.

The gap this closes
-------------------
A component selector asks "what does the machine need at its operating point?"
A verifier asks "what could this component be asked for?" When those are
answered from different numbers, the design loop cannot converge — revising is
pointless, because the proposer is optimising against one quantity and the gate
is refusing against another.

Measured on the quadcopter campaign. The sizer reported 4.0 A per motor and
16.7 A at the pack against a 150 A limit, and passed. The electrical verifier
reported 260.95 A against 153 A, and failed. Both were computed correctly. The
sizer used current *at hover*; the verifier summed each motor's *published peak*
because ``catalogue.py`` writes a part's peak rating into its electrical role,
so a role that should describe demand was carrying a rating.

Neither number is the design's demand. The requirement asks for a
thrust-to-weight ratio of 2.0 — the machine must be able to pull twice hover
thrust — and nothing propagated that manoeuvre into the current budget. The
missing object was never a better estimate. It was a *shared definition of what
the machine is asked to do*.

What a load case is
-------------------
A list of duty points, each naming a condition the machine must survive and the
demand it places on each quantity, plus the share of mission time it occupies.
Selection must satisfy every point; gates check against the governing point;
thermal work uses the time-weighted RMS. All three read the same record.

Deliberately morphology-neutral. ``demands`` is a free mapping of quantity name
to SI value, so a rotor's amps, a leg joint's newton-metres and a frame's
newtons all live in the same structure. The aerial derivation below is one
producer; a gait or a lift cycle is another.

Absence is reported, never assumed
----------------------------------
A machine without a load case does not silently fall back to a nominal point or
to rated peak. Both are wrong, in opposite directions, and picking either
quietly is how the two-number disagreement arose. Checks that need a load case
say so when it is missing.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..harness_gate import gated
from .assembly import Assembly

#: Where the record lives on an assembly.
PARAMETER_KEY = "load_case"

#: Aerodynamic power scales with thrust to the three-halves for a rotor in
#: hover (induced velocity goes as the square root of disc loading), so current
#: at constant pack voltage scales the same way. Pulling twice hover thrust
#: costs 2**1.5 = 2.83 times hover current, not twice it.
ROTOR_POWER_EXPONENT = 1.5


class DutyPoint(BaseModel):
    """One condition the machine must survive, and what it demands."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str = ""
    #: Share of mission time at this condition. Used for RMS/thermal duty; the
    #: fractions across a load case should sum to about one, and
    #: :meth:`LoadCase.validate_fractions` says when they do not.
    duty_fraction: float = 0.0
    #: Quantity name to SI value: ``current_a``, ``torque_nm``, ``force_n``.
    demands: dict[str, float] = Field(default_factory=dict)
    #: Evidence vocabulary — nothing here upgrades itself.
    evidence: Literal[
        "missing", "estimated", "declared", "computed", "measured"
    ] = "estimated"
    source: str = ""

    def demand(self, quantity: str) -> float | None:
        return self.demands.get(quantity)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class LoadCase(BaseModel):
    """Every condition the design must satisfy, in one record."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.load_case.v1"
    id: str
    #: The requirement this was derived from, so a reader can see whether the
    #: load case still matches what was asked for.
    source: str = ""
    requirement: dict[str, Any] = Field(default_factory=dict)
    points: list[DutyPoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def point(self, point_id: str) -> DutyPoint:
        for item in self.points:
            if item.id == point_id:
                return item
        raise KeyError(f"no duty point {point_id!r} in load case {self.id!r}")

    def quantities(self) -> list[str]:
        seen: set[str] = set()
        for item in self.points:
            seen |= set(item.demands)
        return sorted(seen)

    def governing(self, quantity: str) -> DutyPoint | None:
        """The duty point that demands the most of ``quantity``.

        This is what a gate should check against — not the nominal point, which
        understates, and not the component's rating, which is not a demand at
        all.
        """

        candidates = [p for p in self.points if p.demand(quantity) is not None]
        if not candidates:
            return None
        return max(candidates, key=lambda p: float(p.demand(quantity) or 0.0))

    def peak(self, quantity: str) -> float | None:
        point = self.governing(quantity)
        return None if point is None else float(point.demand(quantity) or 0.0)

    def rms(self, quantity: str) -> float | None:
        """Time-weighted RMS demand, for thermal and continuous-rating work.

        Continuous ratings are about heat, and heat follows the square of
        current or torque over the mission — so a brief manoeuvre at three
        times hover contributes far less than its peak suggests. Sizing a
        continuous rating against the peak oversizes; against the nominal point
        undersizes.
        """

        total = 0.0
        weight = 0.0
        for item in self.points:
            value = item.demand(quantity)
            if value is None or item.duty_fraction <= 0.0:
                continue
            total += item.duty_fraction * float(value) ** 2
            weight += item.duty_fraction
        if weight <= 0.0:
            return None
        return math.sqrt(total / weight)

    def validate_fractions(self, *, tolerance: float = 0.05) -> list[str]:
        total = sum(max(p.duty_fraction, 0.0) for p in self.points)
        if not self.points:
            return ["load case has no duty points"]
        if abs(total - 1.0) > tolerance:
            return [
                f"duty fractions sum to {total:.3f}, not 1.0; RMS demand is "
                "weighted by these and will be wrong"
            ]
        return []

    def weakest_evidence(self) -> str:
        order = ["measured", "computed", "declared", "estimated", "missing"]
        present = [p.evidence for p in self.points] or ["missing"]
        return max(present, key=order.index)

    def summary(self) -> str:
        parts = []
        for quantity in self.quantities():
            point = self.governing(quantity)
            if point is None:
                continue
            parts.append(
                f"{quantity} peak {float(point.demand(quantity) or 0.0):.3g} "
                f"at {point.id}"
            )
        return "; ".join(parts) or "no demands declared"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# -- storage ---------------------------------------------------------------- #


def get_load_case(assembly: Assembly) -> LoadCase | None:
    record = assembly.parameter_records.get(PARAMETER_KEY)
    if not isinstance(record, dict):
        return None
    return LoadCase.model_validate(record)


@gated("physical_agent.hardware.load_case.set_load_case")
def set_load_case(assembly: Assembly, case: LoadCase) -> LoadCase:
    issues = case.validate_fractions()
    if issues:
        case = case.model_copy(update={"notes": [*case.notes, *issues]})
    assembly.parameter_records[PARAMETER_KEY] = case.as_dict()
    return case


def load_case_status(assembly: Assembly) -> dict[str, Any]:
    """Whether demand is defined, for checks that need to say so."""

    case = get_load_case(assembly)
    if case is None:
        return {
            "declared": False,
            "detail": (
                "no load case: demand is undefined, so a current or torque "
                "budget can only be checked against component ratings, which "
                "are not demands"
            ),
        }
    return {
        "declared": True,
        "id": case.id,
        "points": [p.id for p in case.points],
        "evidence": case.weakest_evidence(),
        "detail": case.summary(),
    }


# -- aerial derivation ------------------------------------------------------ #


def derive_aerial_load_case(
    *,
    rotor_count: int,
    hover_current_per_motor_a: float,
    thrust_to_weight: float,
    hover_current_at_wind_a: float | None = None,
    avionics_current_a: float = 0.0,
    requirement: dict[str, Any] | None = None,
) -> LoadCase:
    """Duty points for a multirotor, from what the requirement actually asks.

    Three conditions, because three different components are governed by
    different ones:

    * **hover** — the endurance case; sets pack capacity and continuous ratings.
    * **manoeuvre** — the thrust-to-weight the requirement demands. This is the
      case that was missing: a machine required to pull ``T/W`` must be able to
      draw the current that produces it, and nothing propagated that.
    * **wind hold** — station-keeping in the specified wind, from the sizing
      report's own wind estimate when it has one.

    Currents scale as thrust to the three-halves, so the manoeuvre point is
    materially above hover without being anywhere near a motor's rated peak.
    Using the rating instead is what produced a 260 A budget on a machine that
    demands about 45 A.
    """

    if rotor_count <= 0:
        raise ValueError("rotor_count must be positive")
    if hover_current_per_motor_a < 0:
        raise ValueError("hover current cannot be negative")
    if thrust_to_weight < 1.0:
        raise ValueError(
            f"thrust_to_weight {thrust_to_weight} is below 1.0; a rotorcraft "
            "that cannot support its own weight has no hover point"
        )

    hover_pack = rotor_count * hover_current_per_motor_a + avionics_current_a
    manoeuvre_per_motor = hover_current_per_motor_a * (
        thrust_to_weight ** ROTOR_POWER_EXPONENT
    )
    manoeuvre_pack = rotor_count * manoeuvre_per_motor + avionics_current_a

    points = [
        DutyPoint(
            id="hover",
            description="steady hover at the design mass",
            duty_fraction=0.80,
            demands={
                "motor_current_a": hover_current_per_motor_a,
                "pack_current_a": hover_pack,
                "thrust_to_weight": 1.0,
            },
            evidence="estimated",
            source="aerial sizing hover point",
        ),
        DutyPoint(
            id="manoeuvre",
            description=(
                f"transient at the required thrust-to-weight of "
                f"{thrust_to_weight:.2f}"
            ),
            duty_fraction=0.05,
            demands={
                "motor_current_a": manoeuvre_per_motor,
                "pack_current_a": manoeuvre_pack,
                "thrust_to_weight": thrust_to_weight,
            },
            evidence="estimated",
            source="hover current scaled by thrust**1.5",
        ),
    ]

    if hover_current_at_wind_a is not None and math.isfinite(hover_current_at_wind_a):
        wind_pack = rotor_count * hover_current_at_wind_a + avionics_current_a
        points.append(
            DutyPoint(
                id="wind_hold",
                description="station keeping at the specified wind speed",
                duty_fraction=0.15,
                demands={
                    "motor_current_a": hover_current_at_wind_a,
                    "pack_current_a": wind_pack,
                },
                evidence="estimated",
                source="aerial sizing wind point",
            )
        )
    else:
        # Redistribute rather than leaving the fractions short, and say so.
        points[0].duty_fraction = 0.95

    return LoadCase(
        id="aerial_multirotor",
        source="derived from AerialRequirement",
        requirement=dict(requirement or {}),
        points=points,
        notes=[
            "currents are estimated from hover power scaled by thrust**1.5; "
            "they are not dyno measurements",
        ],
    )
