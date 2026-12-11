"""Safe, requirement-preserving design mutators for closed-loop revise.

Mutators change geometry / mate limits — never weaken requirements.
Unambiguous edits only: if the fix is unclear, refuse and return recovery
options for the agent.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from .assembly import Assembly, Mate

#: Requirement kinds with an unambiguous, requirement-preserving mutator.
SAFE_REVISE_KINDS: tuple[str, ...] = (
    "joint_travel_min",
    "reach_span_min_m",
    "link_length_min_m",
)

#: Catalogue / builder keys that mean "this solid's length" without guessing.
_LENGTH_KEYS: tuple[str, ...] = ("length_m",)


@gated("revise_mutators.find_mate")
def find_mate(assembly: Assembly, child: str) -> Mate:
    """Return the mate whose child instance is ``child``."""

    for mate in assembly.mates:
        if mate.child == child:
            return mate
    raise KeyError(f"no mate with child={child!r}")


def _prismatic_chain(assembly: Assembly, subject: str) -> list[Mate]:
    """Prismatic tree mates from ``subject`` toward the root (subject first)."""

    by_child = {mate.child: mate for mate in assembly.tree_mates()}
    found: list[Mate] = []
    current = subject
    seen: set[str] = set()
    while current in by_child and current not in seen:
        seen.add(current)
        mate = by_child[current]
        if mate.joint == "prismatic":
            found.append(mate)
        current = mate.parent
    return found


def _cite_geometry(
    assembly: Assembly,
    *,
    subject: str,
    quantity: str,
    value: float,
    unit: str,
    locator: str,
    assumptions: list[str],
) -> dict[str, Any] | None:
    """Stamp a computed-from-assembly citation. Never invents a handbook clause."""

    try:
        from .references import cite_computation

        citation = cite_computation(
            assembly,
            subject=subject,
            quantity=quantity,
            value=float(value),
            unit=unit,
            reference_id="franklin_geometry",
            locator=locator,
            assumptions=list(assumptions),
            method="computed",
            asserted_by="apply_revise",
            note="Franklin computed this from the live assembly; not a handbook table.",
        )
        return citation.as_dict()
    except Exception:  # noqa: BLE001 — citation is provenance, not the mutator
        return None


def _sync_travel_parameter(assembly: Assembly, new_travel: float) -> dict[str, Any] | None:
    """If a free ``travel`` parameter exists, raise it to match prismatic stroke.

    Linear-axis samples bind rail/beam/screw length to ``travel``. Widening
    mate limits without rebuilding those solids leaves the carriage running
    off the rail. This keeps the already-solved parametric graph.
    """

    from .parameters import get_parameters, rebuild

    parameters = get_parameters(assembly)
    travel = next(
        (item for item in parameters if item.name == "travel" and not item.expression),
        None,
    )
    if travel is None:
        return None
    current = float(travel.value or 0.0)
    if float(new_travel) <= current + 1e-12:
        return {
            "ok": True,
            "skipped": True,
            "detail": "travel parameter already >= mate travel",
            "value": current,
        }
    capped = float(new_travel)
    if travel.maximum is not None:
        capped = min(capped, float(travel.maximum))
    if travel.minimum is not None:
        capped = max(capped, float(travel.minimum))
    report = rebuild(assembly, {"travel": capped})
    payload = report.as_dict()
    payload["ok"] = bool(report.passed)
    payload["action"] = "rebuild_travel_parameter"
    return payload


@gated("revise_mutators.set_mate_limits")
def set_mate_limits(
    assembly: Assembly,
    child: str,
    limits: tuple[float, float] | list[float],
) -> dict[str, Any]:
    """Widen or set travel limits on a movable mate (requirement-preserving)."""

    mate = find_mate(assembly, child)
    if mate.joint == "fixed":
        raise ValueError(
            f"mate {child!r} is fixed; set a prismatic/revolute joint before "
            "changing limits"
        )
    low, high = float(limits[0]), float(limits[1])
    if high <= low:
        raise ValueError(f"limits must satisfy high > low; got {(low, high)}")
    before = (float(mate.limits[0]), float(mate.limits[1]))
    mate.limits = (low, high)
    mate.pose = mate.clamped(mate.pose)
    return {
        "ok": True,
        "action": "set_mate_limits",
        "child": child,
        "joint": mate.joint,
        "before": list(before),
        "after": [low, high],
        "travel": float(mate.travel),
        "rule": "revised design limits; requirement unchanged",
    }


@gated("physical_agent.hardware.revise_mutators.widen_mate_for_travel")
def widen_mate_for_travel(
    assembly: Assembly,
    *,
    subject: str,
    target_travel: float,
) -> dict[str, Any]:
    """Widen mate limits symmetrically until travel >= target.

    Does not change the requirement value — only the design.
    """

    if target_travel <= 0:
        raise ValueError("target_travel must be positive")
    mate = find_mate(assembly, subject)
    if mate.joint == "fixed":
        raise ValueError(f"{subject!r} is fixed; cannot widen travel")
    lo, hi = float(mate.limits[0]), float(mate.limits[1])
    current = hi - lo
    if current + 1e-12 >= float(target_travel):
        return {
            "ok": True,
            "action": "widen_mate_for_travel",
            "child": subject,
            "skipped": True,
            "detail": "travel already meets target",
            "before": [lo, hi],
            "after": [lo, hi],
            "travel": current,
            "target_travel": float(target_travel),
        }
    deficit = float(target_travel) - current
    half = deficit / 2.0
    result = set_mate_limits(assembly, subject, (lo - half, hi + half)) | {
        "action": "widen_mate_for_travel",
        "target_travel": float(target_travel),
        "deficit": deficit,
    }
    if mate.joint == "prismatic":
        synced = _sync_travel_parameter(assembly, float(result["travel"]))
        if synced is not None:
            result["parameter_rebuild"] = synced
            if synced.get("ok") is False:
                result["ok"] = False
                result["detail"] = (
                    "widened mate limits but travel-parameter rebuild failed: "
                    + "; ".join(synced.get("errors") or [])
                )
    unit = "m" if mate.joint == "prismatic" else "rad"
    result["citation"] = _cite_geometry(
        assembly,
        subject=subject,
        quantity="joint_travel",
        value=float(result["travel"]),
        unit=unit,
        locator=f"widen_mate_for_travel:{subject}",
        assumptions=[
            "travel is high-low on the spanning-tree mate",
            "requirement value was not changed",
            "prismatic travel is metres; revolute travel is radians",
        ],
    )
    return result


@gated("revise_mutators.apply_joint_travel_step")
def apply_joint_travel_step(
    assembly: Assembly, step: dict[str, Any]
) -> dict[str, Any] | None:
    """Apply one ``joint_travel_min`` revise step, or None if not applicable."""

    if step.get("requirement_kind") != "joint_travel_min":
        return None
    subject = str(step.get("subject") or "").strip()
    if not subject:
        return {
            "ok": False,
            "action": "widen_mate_for_travel",
            "skipped": True,
            "detail": "joint_travel_min step has no subject",
            "recovery_options": list(step.get("actions") or []),
        }
    target = step.get("target")
    if target is None:
        return {
            "ok": False,
            "action": "widen_mate_for_travel",
            "skipped": True,
            "detail": "joint_travel_min step has no target travel",
            "recovery_options": list(step.get("actions") or []),
        }
    try:
        return widen_mate_for_travel(
            assembly, subject=subject, target_travel=float(target)
        )
    except (KeyError, ValueError) as exc:
        return {
            "ok": False,
            "action": "widen_mate_for_travel",
            "skipped": True,
            "detail": str(exc),
            "recovery_options": list(step.get("actions") or []),
        }


@gated("physical_agent.hardware.revise_mutators.apply_reach_span_step")
def apply_reach_span_step(
    assembly: Assembly, step: dict[str, Any]
) -> dict[str, Any] | None:
    """Widen the nearest prismatic ancestor so reach span can grow.

    Revolute-only chains stay plan-only: converting radians to metres needs
    a link-length choice that is not unique.
    """

    if step.get("requirement_kind") != "reach_span_min_m":
        return None
    subject = str(step.get("subject") or "").strip()
    if not subject:
        return {
            "ok": False,
            "action": "widen_prismatic_for_reach",
            "skipped": True,
            "detail": "reach_span_min_m step has no subject",
            "recovery_options": list(step.get("actions") or []),
        }
    target = step.get("target")
    measured = step.get("measured")
    if target is None:
        return {
            "ok": False,
            "action": "widen_prismatic_for_reach",
            "skipped": True,
            "detail": "reach_span_min_m step has no target span",
            "recovery_options": list(step.get("actions") or []),
        }
    chain = _prismatic_chain(assembly, subject)
    if not chain:
        return {
            "ok": False,
            "action": "widen_prismatic_for_reach",
            "skipped": True,
            "detail": (
                f"no prismatic ancestor of {subject!r}; revolute-only reach "
                "stays plan-only"
            ),
            "recovery_options": list(step.get("actions") or [])
            + ["lengthen links or add prismatic travel, then re-check"],
        }
    mate = chain[0]
    current = float(mate.travel)
    if measured is None:
        deficit = max(0.0, float(target) - current)
    else:
        deficit = max(0.0, float(target) - float(measured))
    if deficit <= 1e-12:
        return {
            "ok": True,
            "action": "widen_prismatic_for_reach",
            "child": mate.child,
            "skipped": True,
            "detail": "prismatic travel already covers the span deficit",
            "travel": current,
            "target_span": float(target),
        }
    try:
        result = widen_mate_for_travel(
            assembly,
            subject=mate.child,
            target_travel=current + deficit,
        )
    except (KeyError, ValueError) as exc:
        return {
            "ok": False,
            "action": "widen_prismatic_for_reach",
            "skipped": True,
            "detail": str(exc),
            "recovery_options": list(step.get("actions") or []),
        }
    result["action"] = "widen_prismatic_for_reach"
    result["reach_subject"] = subject
    result["target_span"] = float(target)
    result["measured_span"] = None if measured is None else float(measured)
    return result


def _length_m(instance: Any) -> float | None:
    params = getattr(getattr(instance, "part", None), "parameters", None) or {}
    for key in _LENGTH_KEYS:
        raw = params.get(key)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


@gated("physical_agent.hardware.revise_mutators.apply_link_length_step")
def apply_link_length_step(
    assembly: Assembly,
    step: dict[str, Any],
    *,
    editor: Any | None = None,
) -> dict[str, Any] | None:
    """Lengthen a subject that already has a ``length_m`` build argument.

    Expression-driven lengths stay plan-only (change the driving parameter
    instead). Free ``length_m`` on the part, or a free named parameter bound
    to that instance, may be raised to the target.
    """

    if step.get("requirement_kind") != "link_length_min_m":
        return None
    subject = str(step.get("subject") or "").strip()
    target = step.get("target")
    if not subject or target is None:
        return {
            "ok": False,
            "action": "lengthen_link",
            "skipped": True,
            "detail": "link_length_min_m step needs subject and target",
            "recovery_options": list(step.get("actions") or []),
        }
    try:
        instance = assembly.instance(subject)
    except KeyError as exc:
        return {
            "ok": False,
            "action": "lengthen_link",
            "skipped": True,
            "detail": str(exc),
            "recovery_options": list(step.get("actions") or []),
        }
    target_m = float(target)
    from .parameters import get_bindings, get_parameters, rebuild

    bindings = [
        item
        for item in get_bindings(assembly)
        if item.instance_id == subject and item.target == "parameter:length_m"
    ]
    if bindings:
        parameters = {item.name: item for item in get_parameters(assembly)}
        expr = bindings[0].expression.strip()
        driving = parameters.get(expr)
        if driving is None or driving.expression or len(bindings) != 1:
            return {
                "ok": False,
                "action": "lengthen_link",
                "skipped": True,
                "detail": (
                    f"{subject!r} length_m is expression-driven "
                    f"({bindings[0].expression!r}); not an unambiguous bump"
                ),
                "recovery_options": list(step.get("actions") or []),
            }
        parameter = driving
        current = float(parameter.value or 0.0)
        if current + 1e-12 >= target_m:
            return {
                "ok": True,
                "action": "lengthen_link",
                "child": subject,
                "skipped": True,
                "detail": "driving parameter already meets target",
                "parameter": parameter.name,
                "value": current,
            }
        capped = target_m
        if parameter.maximum is not None:
            capped = min(capped, float(parameter.maximum))
        report = rebuild(assembly, {parameter.name: capped})
        payload = {
            "ok": bool(report.passed),
            "action": "lengthen_link",
            "child": subject,
            "parameter": parameter.name,
            "before": current,
            "after": capped,
            "rebuild": report.as_dict(),
            "rule": "revised design length; requirement unchanged",
        }
        if report.passed:
            payload["citation"] = _cite_geometry(
                assembly,
                subject=subject,
                quantity="link_length_m",
                value=capped,
                unit="m",
                locator=f"rebuild_parameter:{parameter.name}:{subject}",
                assumptions=[
                    "length comes from the named free parameter bound to length_m",
                    "expression-driven parameters were not overwritten",
                ],
            )
        else:
            payload["skipped"] = True
            payload["detail"] = "; ".join(report.errors)
        return payload

    current = _length_m(instance)
    if current is None:
        return {
            "ok": False,
            "action": "lengthen_link",
            "skipped": True,
            "detail": f"{subject!r} has no length_m build argument",
            "recovery_options": list(step.get("actions") or []),
        }
    if current + 1e-12 >= target_m:
        return {
            "ok": True,
            "action": "lengthen_link",
            "child": subject,
            "skipped": True,
            "detail": "length_m already meets target",
            "before": current,
            "after": current,
        }
    if editor is None:
        return {
            "ok": False,
            "action": "lengthen_link",
            "skipped": True,
            "detail": (
                "lengthen_link needs the live EditSession to rebuild "
                f"{subject!r}; call DesignSession.apply_revise"
            ),
            "recovery_options": list(step.get("actions") or []),
        }
    try:
        rebuilt = editor.rebuild_instance(subject, {"length_m": target_m})
    except Exception as exc:  # noqa: BLE001 — EditorError / KeyError
        return {
            "ok": False,
            "action": "lengthen_link",
            "skipped": True,
            "detail": str(exc),
            "recovery_options": list(step.get("actions") or []),
        }
    payload = {
        "ok": True,
        "action": "lengthen_link",
        "child": subject,
        "before": current,
        "after": target_m,
        "rebuild": rebuilt,
        "rule": "revised design length; requirement unchanged",
    }
    payload["citation"] = _cite_geometry(
        assembly,
        subject=subject,
        quantity="link_length_m",
        value=target_m,
        unit="m",
        locator=f"rebuild_instance.length_m:{subject}",
        assumptions=[
            "the catalogue builder accepts length_m",
            "mated ports still exist on the rebuilt solid",
        ],
    )
    return payload


def apply_safe_step(
    assembly: Assembly,
    step: dict[str, Any],
    *,
    editor: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch one plan step to a safe mutator, or None if the kind is unknown."""

    kind = str(step.get("requirement_kind") or "")
    if kind == "joint_travel_min":
        return apply_joint_travel_step(assembly, step)
    if kind == "reach_span_min_m":
        return apply_reach_span_step(assembly, step)
    if kind == "link_length_min_m":
        return apply_link_length_step(assembly, step, editor=editor)
    return None


__all__ = [
    "SAFE_REVISE_KINDS",
    "apply_joint_travel_step",
    "apply_link_length_step",
    "apply_reach_span_step",
    "apply_safe_step",
    "find_mate",
    "set_mate_limits",
    "widen_mate_for_travel",
]
