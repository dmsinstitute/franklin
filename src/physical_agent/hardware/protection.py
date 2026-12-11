"""Connectors, fusing and the disarm path: the parts between the wire and the fire.

A net with a gauge is not a wiring design. Current has to get from one part to
another through a *connector*, it has to be interrupted when something shorts,
and on anything with propellers a human has to be able to make the machine
safe while standing next to it. None of those are wires, so a check that only
sizes conductors passes a design that has no plugs, no fuse and no way to
disarm.

The connector table is the part that most often surprises. A 5.6 kg multirotor
draws around 260 A from its pack, and the connector everyone reaches for —
XT60 — is rated 60 A. XT90 is 90 A. AS150, the largest common one, is 150 A.
There is no plug in ordinary use that carries 260 A: real aircraft at that
current use paralleled connectors, direct-soldered leads, or a busbar, and a
design that says "XT90" at 260 A is not aggressive, it is on fire.

Ratings are manufacturer continuous figures at room temperature in free air.
They are not a UL listing, they do not model contact resistance ageing, and a
plug run at its rating in a sealed hot fuselage is being run over it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"

#: Continuous current rating (A) for common DC connectors, plus whether the
#: pair is polarised and keyed. Anti-spark matters above roughly 6S: plugging a
#: charged pack into an ESC bank draws an inrush that welds unprotected
#: contacts.
CONNECTORS: dict[str, dict[str, Any]] = {
    "JST-GH":   {"current_a": 1.0,   "signal": True,  "anti_spark": False},
    "JST-XH":   {"current_a": 3.0,   "signal": True,  "anti_spark": False},
    "MR30":     {"current_a": 30.0,  "signal": False, "anti_spark": False},
    "XT30":     {"current_a": 30.0,  "signal": False, "anti_spark": False},
    "XT60":     {"current_a": 60.0,  "signal": False, "anti_spark": False},
    "EC5":      {"current_a": 120.0, "signal": False, "anti_spark": False},
    "XT90":     {"current_a": 90.0,  "signal": False, "anti_spark": False},
    "XT90-S":   {"current_a": 90.0,  "signal": False, "anti_spark": True},
    "AS150":    {"current_a": 150.0, "signal": False, "anti_spark": False},
    "AS150-AS": {"current_a": 150.0, "signal": False, "anti_spark": True},
    #: Not a connector: a bolted lug or soldered joint. Listed so a design can
    #: say "there is no plug here" explicitly rather than by omission.
    "BUSBAR":   {"current_a": 1000.0, "signal": False, "anti_spark": True},
}

#: Fuse and current-limiter sizes actually stocked, in amps.
FUSES_A: tuple[float, ...] = (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125,
                              150, 175, 200, 250, 300, 400)


class ProtectionFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    net: str
    code: str
    passed: bool
    detail: str


class ProtectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.protection.v1"
    passed: bool
    connectors: dict[str, Any] = Field(default_factory=dict)
    fusing: dict[str, Any] = Field(default_factory=dict)
    disarm: dict[str, Any] = Field(default_factory=dict)
    findings: list[ProtectionFinding] = Field(default_factory=list)
    scope: list[str] = Field(default_factory=list)

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       default=str).encode()).hexdigest()


@gated("protection.select_connector")
def select_connector(current_a: float, *, signal: bool = False,
                     anti_spark_above_a: float = 60.0) -> dict[str, Any]:
    """The smallest stocked connector that carries this current.

    Returns ``status="none"`` when nothing does — which is the answer for a
    260 A pack lead, and is information rather than a failure of the search.
    """

    current = max(float(current_a), 0.0)
    wants_spark = current >= anti_spark_above_a
    candidates = [
        (name, spec) for name, spec in CONNECTORS.items()
        if bool(spec["signal"]) == signal and spec["current_a"] >= current
        and (spec["anti_spark"] or not wants_spark or name == "BUSBAR")
    ]
    if not candidates:
        biggest = max(
            (spec["current_a"] for name, spec in CONNECTORS.items()
             if bool(spec["signal"]) == signal and name != "BUSBAR"),
            default=0.0)
        parallel = int(current // biggest) + 1 if biggest else 0
        return {
            "connector": None, "status": "none", "current_a": current,
            "largest_available_a": biggest,
            "parallel_needed": parallel,
            "detail": (
                f"no stocked {'signal' if signal else 'power'} connector carries "
                f"{current:.0f} A; the largest is {biggest:.0f} A. Use a busbar "
                f"or bolted lug, or {parallel} connectors in parallel — and say "
                "which, because 'XT90' on a lead this size is not a tight "
                "margin, it is a fire."),
        }
    name, spec = min(candidates, key=lambda item: item[1]["current_a"])
    return {
        "connector": name, "status": "estimated",
        "current_a": current, "rating_a": spec["current_a"],
        "utilisation": round(current / spec["current_a"], 3),
        "anti_spark": spec["anti_spark"],
        "detail": (f"{name} at {current / spec['current_a']:.0%} of its "
                   f"{spec['current_a']:.0f} A continuous rating"),
    }


@gated("protection.select_fuse")
def select_fuse(operating_a: float, conductor_ampacity_a: float) -> dict[str, Any]:
    """A fuse above the working current and below what the wire can take.

    Both bounds matter and they are different failures. Below the working
    current the fuse blows in normal flight; above the conductor's ampacity the
    wire becomes the fuse, which is how an aircraft catches fire with its
    protection intact.
    """

    floor = operating_a * 1.25
    ceiling = conductor_ampacity_a
    fits = [a for a in FUSES_A if floor <= a <= ceiling]
    if not fits:
        return {
            "fuse_a": None, "status": "none",
            "window_a": [round(floor, 1), round(ceiling, 1)],
            "detail": (
                f"no stocked fuse sits between {floor:.0f} A (125% of working "
                f"current) and {ceiling:.0f} A (the conductor's rating). The "
                "conductor is too small for any fuse that would survive normal "
                "operation — grow the wire, do not grow the fuse."),
        }
    chosen = min(fits)
    return {
        "fuse_a": chosen, "status": "estimated",
        "window_a": [round(floor, 1), round(ceiling, 1)],
        "detail": (f"{chosen:.0f} A, between {floor:.0f} A working margin and "
                   f"{ceiling:.0f} A conductor rating"),
    }


@gated("protection.check_protection")
def check_protection(assembly: Any, *, arming_required: bool = True
                     ) -> ProtectionReport:
    """Connectors, fusing and a disarm path for every power net."""

    from .electrical import AWG_TABLE, analyse_electrical, get_nets

    electrical = analyse_electrical(assembly)
    nets = {net.id: net for net in get_nets(assembly)}
    findings: list[ProtectionFinding] = []
    connectors: dict[str, Any] = {}
    fusing: dict[str, Any] = {}

    worst: dict[str, float] = {}
    for run in electrical.harness:
        current = float(run.branch_current_a or 0.0)
        worst[run.net] = max(worst.get(run.net, 0.0), current)

    for net_id, current in sorted(worst.items()):
        net = nets.get(net_id)
        if net is None:
            continue
        signal = net.kind == "signal"
        pick = select_connector(current if not signal else 0.5, signal=signal)
        connectors[net_id] = pick
        findings.append(ProtectionFinding(
            net=net_id, code="connector_rated",
            passed=pick["connector"] is not None,
            detail=pick["detail"]))

        if signal or current <= 0.0:
            continue
        strands = max(1, int(getattr(net, "parallel_conductors", 1) or 1))
        gauge = AWG_TABLE.get(net.awg)
        ampacity = (gauge["ampacity_a"] * strands) if gauge else 0.0
        fuse = select_fuse(current, ampacity)
        fusing[net_id] = fuse
        findings.append(ProtectionFinding(
            net=net_id, code="overcurrent_protection",
            passed=fuse["fuse_a"] is not None, detail=fuse["detail"]))

    # A disarm path: something in the power train a human can open on the
    # ground. Propellers that cannot be made safe while somebody stands beside
    # them is not a wiring detail, it is the reason the wiring exists.
    names = " ".join(
        f"{item.instance_id} {item.part.name}".lower()
        for item in getattr(assembly, "instances", []))
    has_disarm = any(word in names for word in
                     ("arming", "disarm", "kill", "isolator", "master switch",
                      "anti-spark", "e-stop", "estop"))
    disarm = {
        "present": has_disarm,
        "detail": ("a disarm/isolation device is present in the assembly"
                   if has_disarm else
                   "no arming plug, isolator or kill switch: the only way to "
                   "make this aircraft safe is to unplug a 260 A connector by "
                   "hand, which is exactly the moment an inrush arc happens"),
    }
    if arming_required:
        findings.append(ProtectionFinding(
            net="assembly", code="disarm_path", passed=has_disarm,
            detail=disarm["detail"]))

    return ProtectionReport(
        passed=all(item.passed for item in findings),
        connectors=connectors, fusing=fusing, disarm=disarm,
        findings=findings,
        scope=[
            "Connector ratings are manufacturer continuous figures at room "
            "temperature in free air, not a listing; a plug run at its rating "
            "inside a hot sealed fuselage is being run over it.",
            "Fuse selection is by steady current and conductor ampacity only: "
            "no I2t let-through, no arc-fault behaviour, no inrush profile.",
            "A disarm path is checked by PRESENCE, not by function. That a "
            "device exists is not evidence that it interrupts the bus.",
        ])


def size_run(operating_a: float, *, signal: bool = False) -> dict[str, Any]:
    """Fuse and conductor chosen TOGETHER, in the order the physics requires.

    Sizing a wire to the current it carries and then looking for a fuse is
    backwards, and it fails: a 65 A load on a 73 A conductor leaves no window
    between "125% of working current" (81 A) and "the wire's rating" (73 A), so
    no fuse exists that survives normal flight without letting the wire become
    the fuse.

    The chain runs the other way. The load sets a minimum fuse; the fuse sets a
    minimum conductor; the conductor may then need paralleling. Every run on
    this aircraft was one gauge too small until this was done in that order.
    """

    from .electrical import AWG_TABLE, select_awg_for_current

    current = max(float(operating_a), 0.0)
    if signal or current <= 0.0:
        pick = select_awg_for_current(max(current, 0.2))
        return {"operating_a": current, "fuse_a": None, "awg": pick["awg"],
                "parallel_conductors": 1, "protected": False,
                "detail": "signal run: gauge by ampacity, no overcurrent device"}

    floor = current * 1.25
    fuse = next((a for a in FUSES_A if a >= floor), None)
    if fuse is None:
        fuse = max(FUSES_A)

    # The conductor must carry the FUSE, not merely the load: until the fuse
    # opens, the wire is what is holding the fault.
    strands = 1
    pick = select_awg_for_current(fuse)
    while (pick["awg"] is None or fuse > pick["ampacity_a"]) and strands < 4:
        strands += 1
        pick = select_awg_for_current(fuse / strands)
    ampacity = (AWG_TABLE[pick["awg"]]["ampacity_a"] * strands
                if pick["awg"] is not None else 0.0)
    return {
        "operating_a": current, "fuse_a": fuse, "awg": pick["awg"],
        "parallel_conductors": strands,
        "conductor_ampacity_a": round(ampacity, 1),
        "protected": ampacity >= fuse,
        "detail": (f"{current:.0f} A working -> {fuse:.0f} A fuse -> "
                   f"{strands}x AWG {pick['awg']} ({ampacity:.0f} A)"),
    }
