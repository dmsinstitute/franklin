"""What "fully specced" means, stated as a rule a machine can check.

A design can pass every mechanical checker Franklin has and still be
unbuildable, because the mechanical half is not the whole machine. The gap is
always the same shape: a joint that moves has an actuator, and that actuator
needs five things that live in four different domains, and no single existing
checker owns the question of whether it has them.

This module owns it. For every movable joint it resolves:

``encoder``
    Something that measures where the joint is. Without it there is no
    position loop, only an open-loop command and hope.

``driver``
    Something that turns a command into motor current, rated for what that
    motor draws, on a voltage rail the motor can use.

``conductor``
    A power path with a declared ampacity at least the actuator's continuous
    current. A rated conductor is not the same as a wire drawn on a diagram.

``bus address``
    A unique address on the bus that reaches the driver. Two devices sharing
    an address is not a design that half-works; it is a bus that does not
    enumerate.

``homing``
    A procedure that establishes absolute position at power-on — or an
    absolute encoder, which makes the procedure unnecessary. An incremental
    encoder with no homing move means the joint's zero is wherever it happened
    to be switched on.

Each of the five is reported as ``resolved`` with the evidence that resolved it,
or ``missing`` with what would resolve it. The verdict is the conjunction: a
joint is fully specced when all five resolve, and the design is when all its
joints are. That is a stronger claim than any single checker makes, and it is
the one worth making.

The rule is morphology-neutral. It knows nothing about legs or arms — only that
something moves under power, and that a thing which moves under power has these
five requirements wherever it lives.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

Domain = Literal["sensing", "power_electronics", "wiring", "communications", "control"]

#: The five requirements, in the order a bring-up engineer would hit them.
REQUIREMENT_DOMAINS: dict[str, Domain] = {
    "encoder": "sensing",
    "driver": "power_electronics",
    "conductor": "wiring",
    "bus_address": "communications",
    "homing": "control",
}


class Resolution(BaseModel):
    """Whether one requirement of one joint is met, and by what."""

    model_config = ConfigDict(extra="forbid")

    requirement: str
    domain: Domain
    resolved: bool
    #: The instance or record that resolves it, when one does.
    evidence: str = ""
    evidence_status: str = "missing"
    measured: float | None = None
    required: float | None = None
    unit: str = ""
    detail: str = ""
    #: What the author would do to resolve it. Never empty when unresolved.
    remedy: str = ""


class JointCompleteness(BaseModel):
    """The five-way verdict for one movable joint."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    kind: str
    resolutions: list[Resolution] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        return all(item.resolved for item in self.resolutions)

    @property
    def unresolved(self) -> list[str]:
        return [item.requirement for item in self.resolutions if not item.resolved]

    def as_dict(self) -> dict[str, Any]:
        return {
            "joint": self.joint,
            "kind": self.kind,
            "complete": self.complete,
            "unresolved": self.unresolved,
            "resolutions": [item.model_dump(mode="json") for item in self.resolutions],
        }


def _role(part: Any) -> str:
    spec = part.parameters.get("electrical")
    if isinstance(spec, dict) and spec.get("role"):
        return str(spec["role"])
    return str(part.parameters.get("role") or "")


def _instances_by_role(assembly: Assembly, role: str) -> list[Any]:
    return [item for item in assembly.instances if _role(item.part) == role]


def _movable_joints(assembly: Assembly) -> list[dict[str, Any]]:
    return [
        {"child": mate.child, "parent": mate.parent, "kind": mate.joint}
        for mate in assembly.tree_mates()
        if mate.joint != "fixed"
    ]


def _drive_stacks(assembly: Assembly) -> dict[str, dict[str, Any]]:
    from .joint_packaging import list_drive_stacks

    return {
        str(item.get("joint")): item
        for item in list_drive_stacks(assembly)
        if item.get("joint")
    }


def _subtree_of(assembly: Assembly, root: str) -> set[str]:
    """Every instance mated onto ``root``, so a joint's own hardware is found.

    An encoder bolted to a joint's output is a child of that joint in the mate
    graph. Searching the subtree is what lets "this joint has an encoder" be a
    fact about the design rather than a naming convention.
    """

    children: dict[str, list[str]] = {}
    for mate in assembly.mates:
        children.setdefault(mate.parent, []).append(mate.child)
    seen = {root}
    stack = [root]
    while stack:
        node = stack.pop()
        for child in children.get(node, []):
            if child not in seen:
                seen.add(child)
                stack.append(child)
    return seen


def _actuator_current_a(assembly: Assembly, members: set[str]) -> tuple[float, str]:
    """The current the joint's power feed has to carry.

    For a driver this is its *continuous output* rating, not the milliamps its
    own logic draws. Sizing the supply conductor against a 40 A driver's 150 mA
    quiescent current is how a joint ends up fed through 24 AWG — the wire is
    adequate for the electronics and nowhere near adequate for the motor.
    """

    best = 0.0
    source = ""
    for instance in assembly.instances:
        if instance.instance_id not in members:
            continue
        parameters = instance.part.parameters
        spec = parameters.get("electrical")
        if not isinstance(spec, dict):
            continue
        if spec.get("role") == "driver":
            candidate = parameters.get("continuous_current_a")
        else:
            candidate = spec.get("current_a") or parameters.get("peak_current_a")
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            continue
        if value > best:
            best, source = value, instance.instance_id
    return best, source


def _resolve_encoder(
    assembly: Assembly, joint: str, members: set[str]
) -> tuple[Resolution, bool]:
    """Find position feedback on the joint. Returns the resolution and absoluteness."""

    for instance in assembly.instances:
        if instance.instance_id not in members:
            continue
        parameters = instance.part.parameters
        if parameters.get("role") != "encoder" and "counts_per_rev" not in parameters:
            continue
        counts = parameters.get("counts_per_rev")
        absolute = bool(parameters.get("absolute"))
        return (
            Resolution(
                requirement="encoder",
                domain="sensing",
                resolved=True,
                evidence=instance.instance_id,
                evidence_status=str(parameters.get("evidence_status") or "declared"),
                measured=float(counts) if counts else None,
                unit="counts/rev",
                detail=(
                    f"{instance.part.name} on {joint}: "
                    f"{'absolute' if absolute else 'incremental'}, "
                    f"{counts} counts/rev over {parameters.get('interface')}"
                ),
            ),
            absolute,
        )
    return (
        Resolution(
            requirement="encoder",
            domain="sensing",
            resolved=False,
            detail=f"{joint} has no position feedback anywhere in its subtree",
            remedy=(
                "place an 'encoder' part and mate it into this joint's stack; "
                "magnetic_abs_14bit is absolute and needs no homing move"
            ),
        ),
        False,
    )


def _resolve_driver(
    assembly: Assembly, joint: str, members: set[str], demand_a: float
) -> Resolution:
    for instance in assembly.instances:
        if instance.instance_id not in members:
            continue
        if _role(instance.part) != "driver":
            continue
        parameters = instance.part.parameters
        continuous = float(parameters.get("continuous_current_a") or 0.0)
        if demand_a > 0 and continuous > 0 and continuous < demand_a:
            return Resolution(
                requirement="driver",
                domain="power_electronics",
                resolved=False,
                evidence=instance.instance_id,
                evidence_status=str(parameters.get("evidence_status") or "declared"),
                measured=continuous,
                required=demand_a,
                unit="A",
                detail=(
                    f"{instance.part.name} is rated {continuous:g} A continuous "
                    f"and the actuator on {joint} draws {demand_a:g} A"
                ),
                remedy="fit a driver rated at or above the actuator's continuous current",
            )
        return Resolution(
            requirement="driver",
            domain="power_electronics",
            resolved=True,
            evidence=instance.instance_id,
            evidence_status=str(parameters.get("evidence_status") or "declared"),
            measured=continuous or None,
            required=demand_a or None,
            unit="A",
            detail=(
                f"{instance.part.name} drives {joint} at "
                f"{continuous:g} A continuous"
            ),
        )
    return Resolution(
        requirement="driver",
        domain="power_electronics",
        resolved=False,
        required=demand_a or None,
        unit="A",
        detail=f"{joint} has an actuator and nothing to command its current",
        remedy=(
            "place a 'motor_driver' part matching the actuator kind and mate it "
            "into this joint's stack"
        ),
    )


def _resolve_conductor(
    assembly: Assembly, joint: str, members: set[str], demand_a: float
) -> Resolution:
    """A power path whose ampacity is declared and adequate."""

    from .electrical import AWG_TABLE, get_nets

    best: tuple[float, str, str] | None = None
    for net in get_nets(assembly):
        if net.kind != "power":
            continue
        if not any(
            endpoint.split(".")[0] in members for endpoint in net.endpoints
        ):
            continue
        if net.awg is None:
            if best is None:
                best = (0.0, net.id, "no gauge declared")
            continue
        ampacity = float(
            net.max_branch_current_a
            or AWG_TABLE.get(net.awg, {}).get("ampacity_a", 0.0)
        )
        if best is None or ampacity > best[0]:
            best = (ampacity, net.id, f"{net.awg} AWG")

    if best is None:
        return Resolution(
            requirement="conductor",
            domain="wiring",
            resolved=False,
            required=demand_a or None,
            unit="A",
            detail=f"no power net reaches anything in {joint}'s stack",
            remedy=(
                "call connect_net with this joint's driver terminal and a "
                "supply terminal, declaring the awg"
            ),
        )
    ampacity, net_id, description = best
    if ampacity <= 0.0:
        return Resolution(
            requirement="conductor",
            domain="wiring",
            resolved=False,
            evidence=net_id,
            required=demand_a or None,
            unit="A",
            detail=f"net {net_id} reaches {joint} but {description}",
            remedy=f"declare awg on net {net_id} so its ampacity can be checked",
        )
    if demand_a > 0 and ampacity < demand_a:
        return Resolution(
            requirement="conductor",
            domain="wiring",
            resolved=False,
            evidence=net_id,
            evidence_status="estimated",
            measured=ampacity,
            required=demand_a,
            unit="A",
            detail=(
                f"net {net_id} is {description}, estimated at {ampacity:g} A, "
                f"and {joint} draws {demand_a:g} A"
            ),
            remedy="use a heavier gauge on this net, or split the branch",
        )
    return Resolution(
        requirement="conductor",
        domain="wiring",
        resolved=True,
        evidence=net_id,
        evidence_status="estimated",
        measured=ampacity,
        required=demand_a or None,
        unit="A",
        detail=f"net {net_id} is {description}, estimated at {ampacity:g} A",
    )


def _resolve_bus_address(
    assembly: Assembly, joint: str, members: set[str], addresses: dict[str, list[str]]
) -> Resolution:
    from .electrical import get_nets

    for instance in assembly.instances:
        if instance.instance_id not in members:
            continue
        address = instance.part.parameters.get("bus_address")
        if address is None:
            continue
        key = f"{instance.part.parameters.get('bus', 'bus')}:{address}"
        sharers = addresses.get(key, [])
        if len(sharers) > 1:
            return Resolution(
                requirement="bus_address",
                domain="communications",
                resolved=False,
                evidence=instance.instance_id,
                measured=float(len(sharers)),
                required=1.0,
                unit="devices",
                detail=(
                    f"address {address} on {key.split(':')[0]} is claimed by "
                    f"{len(sharers)} devices: {', '.join(sorted(sharers))}"
                ),
                remedy="give each device on the bus a distinct bus_address",
            )
        return Resolution(
            requirement="bus_address",
            domain="communications",
            resolved=True,
            evidence=instance.instance_id,
            evidence_status="declared",
            measured=float(address) if isinstance(address, (int, float)) else None,
            detail=f"{instance.instance_id} answers at {key}",
        )

    # A driver on a point-to-point bus (step/dir, PWM) has no address to claim,
    # and requiring one would be a checker inventing a problem. The wire itself
    # is the address.
    for instance in assembly.instances:
        if instance.instance_id not in members:
            continue
        if _role(instance.part) != "driver":
            continue
        if int(instance.part.parameters.get("max_devices_on_bus") or 0) == 1:
            return Resolution(
                requirement="bus_address",
                domain="communications",
                resolved=True,
                evidence=instance.instance_id,
                evidence_status="derived",
                detail=(
                    f"{instance.part.parameters.get('bus')} is point to point, so "
                    "the connection is the address and none is needed"
                ),
            )
        signal_nets = [
            net.id
            for net in get_nets(assembly)
            if net.kind == "signal"
            and any(end.split(".")[0] in members for end in net.endpoints)
        ]
        return Resolution(
            requirement="bus_address",
            domain="communications",
            resolved=False,
            evidence=instance.instance_id,
            detail=(
                f"{instance.instance_id} is on a multi-drop "
                f"{instance.part.parameters.get('bus')} bus"
                + (f" (nets {', '.join(signal_nets)})" if signal_nets else "")
                + " and declares no bus_address"
            ),
            remedy=(
                "call set_bus_address on the driver with a value unique "
                "on its bus"
            ),
        )
    return Resolution(
        requirement="bus_address",
        domain="communications",
        resolved=False,
        detail=f"{joint} has no addressable device because it has no driver",
        remedy="resolve the driver requirement first",
    )


def _resolve_homing(
    assembly: Assembly, joint: str, members: set[str], absolute_encoder: bool
) -> Resolution:
    if absolute_encoder:
        return Resolution(
            requirement="homing",
            domain="control",
            resolved=True,
            evidence_status="derived",
            detail=(
                f"{joint} reads absolute position at power-on, so no homing "
                "move is required"
            ),
        )
    records = assembly.parameter_records.get("homing") or {}
    if isinstance(records, dict) and joint in records:
        entry = records[joint]
        return Resolution(
            requirement="homing",
            domain="control",
            resolved=True,
            evidence=str(entry.get("method", "declared")),
            evidence_status="declared",
            detail=f"{joint} homes by {entry.get('method', 'a declared procedure')}",
        )
    # A limit switch in the joint's stack is a homing reference, but only once
    # a procedure says how it is used.
    switches = [
        item.instance_id
        for item in assembly.instances
        if item.instance_id in members
        and "limit_switch" in str(item.part.parameters.get("builder", ""))
    ]
    return Resolution(
        requirement="homing",
        domain="control",
        resolved=False,
        detail=(
            f"{joint} has incremental feedback and no homing procedure, so its "
            "absolute position is undefined at power-on"
            + (f"; limit switches present: {', '.join(switches)}" if switches else "")
        ),
        remedy=(
            "call set_homing with a method for this joint, or fit an absolute "
            "encoder so the question does not arise"
        ),
    )


@gated("completeness.set_homing")
def set_homing(
    assembly: Assembly,
    joint: str,
    *,
    method: str,
    reference: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Declare how a joint establishes absolute position at power-on."""

    if not method.strip():
        raise ValueError("a homing method must be named, never left blank")
    records = dict(assembly.parameter_records.get("homing") or {})
    records[joint] = {
        "joint": joint,
        "method": method.strip(),
        "reference": reference.strip(),
        "note": note.strip(),
        "status": "declared",
    }
    assembly.parameter_records["homing"] = records
    return records[joint]


def _bus_address_index(assembly: Assembly) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for instance in assembly.instances:
        address = instance.part.parameters.get("bus_address")
        if address is None:
            continue
        key = f"{instance.part.parameters.get('bus', 'bus')}:{address}"
        index.setdefault(key, []).append(instance.instance_id)
    return index


@gated("completeness.check_completeness")
def check_completeness(assembly: Assembly) -> dict[str, Any]:
    """Whether every movable joint resolves all five cross-domain requirements.

    This is the definition of "fully specced, electronics and all". It is a
    conjunction across four domains, so it fails loudly and specifically: not
    "the design is incomplete" but "joint ``knee_pitch`` has no conductor, and
    here is the net that would have carried it".
    """

    joints = _movable_joints(assembly)
    stacks = _drive_stacks(assembly)
    addresses = _bus_address_index(assembly)

    results: list[JointCompleteness] = []
    for item in joints:
        joint = item["child"]
        members = _subtree_of(assembly, joint)
        stack = stacks.get(joint)
        if stack:
            members |= {str(name) for name in stack.get("instances", [])}
        demand, _source = _actuator_current_a(assembly, members)

        encoder_resolution, absolute = _resolve_encoder(assembly, joint, members)
        results.append(
            JointCompleteness(
                joint=joint,
                kind=item["kind"],
                resolutions=[
                    encoder_resolution,
                    _resolve_driver(assembly, joint, members, demand),
                    _resolve_conductor(assembly, joint, members, demand),
                    _resolve_bus_address(assembly, joint, members, addresses),
                    _resolve_homing(assembly, joint, members, absolute),
                ],
            )
        )

    by_requirement: dict[str, dict[str, int]] = {
        name: {"resolved": 0, "missing": 0} for name in REQUIREMENT_DOMAINS
    }
    for entry in results:
        for resolution in entry.resolutions:
            key = "resolved" if resolution.resolved else "missing"
            by_requirement[resolution.requirement][key] += 1

    complete = [item for item in results if item.complete]
    payload: dict[str, Any] = {
        "schema": "franklin.cross_domain_completeness.v1",
        "assembly_id": assembly.id,
        "ok": bool(results) and len(complete) == len(results),
        "movable_joint_count": len(results),
        "complete_joint_count": len(complete),
        "by_requirement": by_requirement,
        "requirements": REQUIREMENT_DOMAINS,
        "joints": [item.as_dict() for item in results],
        "summary": (
            f"{len(complete)} of {len(results)} movable joints resolve all five "
            "cross-domain requirements"
            if results
            else "no movable joints: nothing to specify"
        ),
        "scope": (
            "resolves declared evidence only. A driver that exists in the "
            "design is not a driver that has been wired, powered up, or tuned; "
            "this says the specification is complete, not that the machine works."
        ),
        "fidelity": "declared",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "REQUIREMENT_DOMAINS",
    "JointCompleteness",
    "Resolution",
    "check_completeness",
    "set_homing",
]
