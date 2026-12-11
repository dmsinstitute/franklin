"""Bind a real design's joints to the control HDL.

The SystemVerilog tree modelled a control surface that existed only in its own
testbench. ``joint_drive_ctrl`` takes ``limit_lo_um`` / ``limit_hi_um`` ports,
and nothing ever drove them from a machine anybody had designed — the vectors
came from four hand-written episodes with invented coordinates. So the HDL
verified a protocol against itself: real work, and disconnected from the thing
it was supposed to be the controller for.

This module is the missing wire. It reads a design session's joints and emits:

* ``franklin_design_pkg.sv`` — the joint count, and a limit table in the same
  signed micrometre encoding the RTL already uses;
* a vector set that exercises *those* limits, including commands deliberately
  placed outside them so the clamp has something to do.

It also refuses, loudly, in the cases where the binding would be a lie:

``joint count exceeds the parameterised width``
    ``joint_id`` is 3 bits. A design with more than eight driven joints cannot
    be addressed, and silently truncating the table would verify the first
    eight and quietly ignore the rest.

``a limit does not fit the encoding``
    Limits are signed 32-bit micrometres, so about ±2.1 km. A revolute joint's
    travel is converted to millidegrees rather than micrometres, and a design
    outside either range is refused rather than wrapped.

``a joint has no travel``
    A zero-width limit band means the clamp can only ever return one value, so
    every tracking assertion downstream passes trivially.

What this does not do is generate the controller. The RTL is a hand-written
reference model of a protocol; this makes it verify *your machine's* protocol
instead of a fixed one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: ``joint_id`` is 3 bits wide in the RTL.
MAX_JOINTS = 8

#: Signed 32-bit, the encoding the RTL clamps in.
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1

#: Revolute joints are carried as millidegrees, prismatic as micrometres. Both
#: land in the same signed 32-bit field; the unit differs per joint and is
#: emitted alongside so nothing has to guess.
REVOLUTE_SCALE = 1000.0  # deg -> millideg
PRISMATIC_SCALE = 1000.0  # mm -> um


class JointBinding(BaseModel):
    """One design joint, in the encoding the RTL speaks."""

    model_config = ConfigDict(extra="forbid")

    index: int
    instance_id: str
    kind: str
    unit: str
    limit_lo: int
    limit_hi: int

    @property
    def travel(self) -> int:
        return self.limit_hi - self.limit_lo


class BindReport(BaseModel):
    """The binding, or why the design cannot be bound."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = False
    design_id: str = ""
    joints: list[JointBinding] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    package_sv: str = ""
    vectors: list[dict[str, Any]] = Field(default_factory=list)
    fidelity: str = "estimated_protocol_binding"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        return payload


def bind_joints(assembly: Any) -> BindReport:
    """Convert a design's driven joints into the RTL's limit table."""

    from physical_agent.hardware.motion import describe_axes

    report = BindReport(design_id=getattr(assembly, "id", ""))
    axes = describe_axes(assembly)
    if not axes:
        report.problems.append(
            "the design has no movable joints, so there is no control contract "
            "to verify: mate a prismatic or revolute joint first"
        )
        return report
    if len(axes) > MAX_JOINTS:
        report.problems.append(
            f"{len(axes)} driven joints but joint_id is 3 bits ({MAX_JOINTS} "
            "addressable). Widen joint_id in franklin_pkg.sv and the RTL, or "
            "bind a subset deliberately — truncating here would verify the "
            "first eight and silently ignore the rest"
        )
        return report

    for index, axis in enumerate(axes):
        kind = str(axis.get("kind") or "")
        scale = REVOLUTE_SCALE if kind == "revolute" else PRISMATIC_SCALE
        unit = "millideg" if kind == "revolute" else "um"
        low = float(axis.get("lower", 0.0)) * scale
        high = float(axis.get("upper", 0.0)) * scale
        name = str(axis.get("instance_id") or f"joint_{index}")

        if not INT32_MIN <= low <= INT32_MAX or not INT32_MIN <= high <= INT32_MAX:
            report.problems.append(
                f"{name}: limits {low:.0f}..{high:.0f} {unit} do not fit signed "
                "32-bit; the RTL would wrap them into a different machine"
            )
            continue
        if high - low <= 0:
            report.problems.append(
                f"{name}: zero or inverted travel ({low:.0f}..{high:.0f} "
                f"{unit}). A clamp with no band returns one value, and every "
                "tracking assertion over it passes without meaning anything"
            )
            continue
        report.joints.append(
            JointBinding(
                index=index,
                instance_id=name,
                kind=kind,
                unit=unit,
                limit_lo=int(round(low)),
                limit_hi=int(round(high)),
            )
        )

    report.ok = bool(report.joints) and not report.problems
    if report.ok:
        report.package_sv = render_package(report)
        report.vectors = limit_vectors(report)
    return report


def render_package(report: BindReport) -> str:
    """The design's limit table as a SystemVerilog package.

    Emitted rather than hand-maintained because the alternative is a constant
    in the RTL that agrees with the design only until someone edits one of
    them.
    """

    def literal(value: int) -> str:
        """A signed sized literal. The sign goes outside.

        ``32'sd-148969`` is not SystemVerilog: a sized literal's value is
        unsigned text and the minus has to be a unary operator on the outside,
        so the negative limits — which is most of them on a symmetric joint —
        would not have compiled.
        """

        return f"-32'sd{abs(value)}" if value < 0 else f"32'sd{value}"

    rows = []
    for joint in report.joints:
        rows.append(
            f"    // {joint.index}: {joint.instance_id} ({joint.kind}, {joint.unit})\n"
            f"    '{{lo: {literal(joint.limit_lo)}, hi: {literal(joint.limit_hi)}}}"
        )
    table = ",\n".join(rows)
    names = "\n".join(
        f"  // joint {item.index} = {item.instance_id}" for item in report.joints
    )
    return f"""// GENERATED by physical_agent.hdl.design_bind — do not edit.
//
// Joint limits for design {report.design_id or "<unnamed>"}.
// Revolute joints are millidegrees, prismatic are micrometres; the unit is
// per joint and is stated in the comment on each row.
//
// Fidelity: estimated. This binds the *declared* limits of a design to the
// controller's clamp. It says nothing about whether the machine can reach
// them.

package franklin_design_pkg;

  localparam int unsigned DESIGN_JOINT_COUNT = {len(report.joints)};

{names}

  typedef struct packed {{
    logic signed [31:0] lo;
    logic signed [31:0] hi;
  }} joint_limit_t;

  localparam joint_limit_t DESIGN_JOINT_LIMITS [DESIGN_JOINT_COUNT] = '{{
{table}
  }};

endpackage : franklin_design_pkg
"""


def limit_vectors(report: BindReport) -> list[dict[str, Any]]:
    """Commands that exercise each joint's real limits.

    Five per joint, and the two that matter are the ones outside the band: a
    clamp is only tested by asking for something it must refuse. The in-band
    cases are there so a controller that clamps everything to a constant fails
    too.
    """

    vectors: list[dict[str, Any]] = []
    for joint in report.joints:
        span = joint.travel
        midpoint = joint.limit_lo + span // 2
        cases = (
            ("below_limit", joint.limit_lo - max(1, span // 4), joint.limit_lo),
            ("at_low_limit", joint.limit_lo, joint.limit_lo),
            ("midpoint", midpoint, midpoint),
            ("at_high_limit", joint.limit_hi, joint.limit_hi),
            ("above_limit", joint.limit_hi + max(1, span // 4), joint.limit_hi),
        )
        for label, target, expected in cases:
            vectors.append(
                {
                    "joint_id": joint.index,
                    "instance_id": joint.instance_id,
                    "case": label,
                    "unit": joint.unit,
                    "limit_lo_um": joint.limit_lo,
                    "limit_hi_um": joint.limit_hi,
                    "target_um": int(target),
                    "expect_clamped_um": int(expected),
                }
            )
    return vectors


def write_design_binding(assembly: Any, out_dir: Path) -> dict[str, Any]:
    """Bind a design and write the package and vectors under ``out_dir``."""

    report = bind_joints(assembly)
    payload = report.as_dict()
    if not report.ok:
        return payload

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    package_path = out_dir / "franklin_design_pkg.sv"
    vectors_path = out_dir / "design_limit_vectors.json"
    package_path.write_text(report.package_sv, encoding="utf-8", newline="\n")
    vectors_path.write_text(
        json.dumps(
            {
                "schema": "franklin.hdl.design_limit_vectors.v1",
                "design_id": report.design_id,
                "joints": [item.model_dump(mode="json") for item in report.joints],
                "vectors": report.vectors,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    payload["package_path"] = str(package_path)
    payload["vectors_path"] = str(vectors_path)
    return payload


__all__ = [
    "INT32_MAX",
    "INT32_MIN",
    "MAX_JOINTS",
    "BindReport",
    "JointBinding",
    "bind_joints",
    "limit_vectors",
    "render_package",
    "write_design_binding",
]
