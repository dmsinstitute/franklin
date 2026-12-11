"""What kind of thing is this, and therefore which checks mean anything.

Franklin was built by designing robots, and it shows in places that have
nothing to do with robots. A single printed part cannot be checked at all
without an anchored instance, because `solve()` assumes a kinematic tree with a
root — and a cup has no root, because it has no joints. Three gates then pass
vacuously (no joints, no wiring, no rails), which for a cup is simply *true*,
but since vacuous no longer counts toward `fab_ready`, a perfectly good cup can
never be finished without hand-declaring three exemptions.

Both behaviours are right for an articulated machine and wrong for a bracket.
The fix is not to weaken the gates; it is to say what is being built.

A profile declares three things:

* whether a lone part should be anchored automatically;
* which gates are **legitimately inapplicable** to this kind of thing, each with
  a stated reason — this is `accepted_vacuous_gates`, filled in honestly rather
  than left for the user to discover;
* which gates still have to pass.

The reasons matter as much as the list. "A cup has no electrical loads" is a
claim someone can disagree with. Silence is not.
"""

from __future__ import annotations

from ..harness_gate import gated

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Profile:
    """A kind of thing, and what checking it honestly means."""

    name: str
    summary: str
    auto_anchor: bool = False
    #: gate id -> why it is genuinely inapplicable to this kind of thing
    inapplicable: dict[str, str] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name, "summary": self.summary,
                "auto_anchor": self.auto_anchor,
                "inapplicable": dict(self.inapplicable)}


#: Reasons are written out because a profile is a claim about what does not
#: need checking, and an unexplained exemption is indistinguishable from an
#: oversight.
PROFILES: dict[str, Profile] = {
    "printed_part": Profile(
        name="printed_part",
        summary="One part, printed or machined. No joints, no wiring.",
        auto_anchor=True,
        inapplicable={
            "packaging_closed": "a single part has no movable joints to package",
            "harness_closed": "a passive part carries no conductors",
            "power_closed": "a passive part sits on no electrical rail",
            "evidence_status": "nothing is driven, so there is no continuous "
                               "torque to evidence",
        }),
    "printed_assembly": Profile(
        name="printed_assembly",
        summary="Several parts that bolt or press together. Still no wiring.",
        auto_anchor=True,
        inapplicable={
            "harness_closed": "no electrical roles are declared",
            "power_closed": "no electrical rails are declared",
        }),
    "mechanism": Profile(
        name="mechanism",
        summary="Moving parts, no electronics — a hinge, a linkage, a clamp.",
        auto_anchor=True,
        inapplicable={
            "harness_closed": "no electrical roles are declared",
            "power_closed": "no electrical rails are declared",
        }),
    "electronics": Profile(
        name="electronics",
        summary="Powered, but nothing moves.",
        auto_anchor=True,
        inapplicable={
            "packaging_closed": "nothing moves, so there is no drive stack",
            "evidence_status": "nothing is driven",
        }),
    "machine": Profile(
        name="machine",
        summary="Articulated and powered. Every gate applies; nothing is waived.",
        auto_anchor=False,
        inapplicable={}),
}


@gated("physical_agent.hardware.kinds.infer_profile")
def infer_profile(assembly: Any) -> tuple[str, str]:
    """Guess what this is from what it contains, and say why.

    A guess, offered rather than imposed: the caller can override. The point is
    that a newcomer printing a bracket should not have to know that Franklin
    thinks in kinematic trees.
    """

    instances = list(getattr(assembly, "instances", []))
    records = getattr(assembly, "parameter_records", {}) or {}
    movable = [m for m in getattr(assembly, "mates", [])
               if getattr(m, "joint", "") in ("revolute", "prismatic")]
    powered = bool(records.get("nets")) or bool(records.get("power_architecture"))

    if movable and powered:
        return "machine", f"{len(movable)} movable joint(s) and declared power"
    if movable:
        return "mechanism", f"{len(movable)} movable joint(s), no declared power"
    if powered:
        return "electronics", "declared electrical nets, nothing movable"
    if len(instances) > 1:
        return "printed_assembly", f"{len(instances)} parts, no joints, no power"
    return "printed_part", "one part, no joints, no power"


@gated("physical_agent.hardware.kinds.apply_profile")
def apply_profile(session: Any, profile: str | None = None) -> dict[str, Any]:
    """Set up an assembly to be judged as the kind of thing it is.

    Anchors a lone part when the profile says to, and records the accepted
    vacuous gates *with their reasons* on the fab-ready contract, so the
    exemptions travel with the design and can be argued with later.
    """

    from .fabrication_readiness import get_fab_ready_contract, set_fab_ready_contract
    from .solids import Transform

    assembly = session.assembly
    inferred, because = infer_profile(assembly)
    chosen = profile or inferred
    spec = PROFILES.get(chosen)
    if spec is None:
        raise ValueError(f"unknown profile {chosen!r}; expected {sorted(PROFILES)}")

    anchored = None
    if spec.auto_anchor:
        instances = list(assembly.instances)
        if instances and not any(i.world_transform is not None for i in instances):
            # Franklin needs one instance pinned to the world before it will
            # solve placements. For a machine that is the torso; for a lone
            # printed part there is nothing to choose, so the first is fine and
            # the user should never have to know.
            instances[0].world_transform = Transform()
            anchored = instances[0].instance_id

    contract = get_fab_ready_contract(assembly)
    accepted = list(dict.fromkeys(
        list(getattr(contract, "accepted_vacuous_gates", []) or [])
        + list(spec.inapplicable)))
    set_fab_ready_contract(assembly, contract.model_copy(
        update={"accepted_vacuous_gates": accepted}))
    records = assembly.parameter_records
    records["profile"] = {
        "name": spec.name, "summary": spec.summary,
        "inferred": inferred, "because": because,
        "chosen_by": "caller" if profile else "inference",
        "accepted_vacuous_gates": spec.inapplicable,
    }
    return {"profile": spec.name, "inferred": inferred, "because": because,
            "anchored": anchored, "accepted_vacuous_gates": spec.inapplicable,
            "note": ("gates listed as inapplicable are exempt for a stated "
                     "reason recorded on the design, not silently skipped")}





def _close_passive(session: Any, part_id: str) -> None:
    """The close sequence a part with no electronics actually needs.

    Exports so `exports_present` has hashes, a process record so
    `process_complete` has steps, and DFM screens so `dfm_closed` is a real
    check rather than "0 of 0 never screened".
    """

    from pathlib import Path

    from .fab_close import stamp_dfm_screens, stamp_supply_reviews
    from .fab_records import apply_fabrication_package_records
    from .fabrication import write_fabrication_package

    assembly = session.assembly
    root = Path(session.workspace) / "artifacts" / "fabrication"
    package = write_fabrication_package(assembly, root)
    apply_fabrication_package_records(assembly, package, seed_process=True)
    stamp_dfm_screens(assembly)
    stamp_supply_reviews(assembly)


@gated("physical_agent.hardware.kinds.make")
def make(design: Any, *, machine: str = "bambu_x1c", profile: str | None = None,
         output: str | None = None) -> dict[str, Any]:
    """A part design in, printable G-code out, checked on the way.

    The happy path. Before this existed, printing one part meant: build the
    feature tree, create a session, add the instance *with a world transform you
    had to know to supply*, run the close sequence, then slice — five steps and
    one piece of undocumented knowledge, for a cup.

    Still refuses. Being easy is not the same as being permissive: a part that
    fails its process screen does not get a toolpath here either.
    """

    import tempfile
    from pathlib import Path

    from .design_session import DesignSessionRegistry
    from .features import build_part_design
    from .gcode import slice_part

    part, build = build_part_design(design)
    if part is None or not build.built:
        return {"ok": False, "stage": "geometry",
                "error": build.failure or "the feature tree did not build"}

    session = DesignSessionRegistry(
        Path(tempfile.mkdtemp())).create(document_id=str(design.id))
    session.editor.assembly.add(str(design.id), part)
    applied = apply_profile(session, profile)

    # Which close steps run is part of what a profile means. The full
    # `close_fab_readiness` scaffolds a wiring harness — correct for a machine,
    # actively wrong for a cup: it gave the cup electrical roles it does not
    # have, which made `harness_closed` stop being vacuous and start being
    # *failing*. A passive part gets exports, a process record and a DFM
    # screen, and nothing else.
    passive = not PROFILES[applied["profile"]].inapplicable.get("harness_closed") is None
    try:
        if passive:
            _close_passive(session, str(design.id))
        else:
            from .fab_close import close_fab_readiness
            close_fab_readiness(session, supply_voltage_v=None, evaluate=False)
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "stage": "close", "profile": applied["profile"],
                "error": f"{type(exc).__name__}: {exc}"[:200]}

    report = session.check_fabrication_readiness()
    failing = [g["id"] for g in (report.get("gates") or []) if not g.get("passed")]
    gcode, sliced = slice_part(session.assembly, str(design.id), machine=machine)

    if output and gcode:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(gcode)

    return {
        "ok": bool(gcode), "stage": "done" if gcode else "refused",
        "profile": applied["profile"],
        "why_that_profile": applied["because"],
        "fab_ready": bool(report.get("fab_ready")),
        "failing_gates": failing,
        "vacuous_gates": report.get("vacuous_gates") or [],
        "mass_kg": round(build.mass_kg, 4),
        "slice": sliced.as_json(),
        "output": output,
    }


__all__ = ["PROFILES", "Profile", "apply_profile", "infer_profile", "make"]
