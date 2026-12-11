"""Optional locomotion research track (Part 10) — not required for fab-ready.

Separate product risk from fabrication readiness. This module collects
evidence and exposes morphology-neutral adapter seams:

* **10a** contact friction / plant-ID campaign (declare evidence; never invent)
* **10b** open-loop step schedules with stricter balance/contact judges
* **10c** WBC/MPC behind a balance-controller adapter (default: unevaluated)
* **10d** HIL / calibrated sensors (``missing`` until hashed attach)

Does **not** add a ``fab_ready`` gate, claim walking, or promote estimated
plant to physical validation. Morphology-neutral API only — no body template.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .contact_schedule import ContactPhase, run_contact_schedule

EvidenceStatus = Literal["missing", "estimated", "declared", "measured"]
AdapterStatus = Literal["not_registered", "unevaluated", "estimated", "failed", "passed"]


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------- 10a ----- #


class FrictionIdCampaign(BaseModel):
    """Contact friction / plant-ID evidence bag — never invent µ or regen."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus = "missing"
    coulomb_mu: float | None = None
    viscous: float | None = None
    source: str = ""
    note: str = ""
    content_sha256: str | None = None
    fidelity: str = "estimated"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@gated("locomotion_research.set_friction_id_evidence")
def set_friction_id_evidence(
    assembly: Assembly,
    *,
    status: EvidenceStatus = "declared",
    coulomb_mu: float | None = None,
    viscous: float | None = None,
    source: str = "",
    note: str = "",
    content_sha256: str | None = None,
) -> FrictionIdCampaign:
    """Record friction/ID campaign evidence. ``measured`` requires a content hash."""

    if status == "measured" and not content_sha256:
        raise ValueError(
            "measured friction/ID evidence requires content_sha256 "
            "(do not invent a calibration hash)"
        )
    if status == "missing":
        coulomb_mu = None
        viscous = None
    campaign = FrictionIdCampaign(
        status=status,
        coulomb_mu=coulomb_mu,
        viscous=viscous,
        source=source,
        note=note,
        content_sha256=content_sha256,
        physical_validation=False,
    )
    assembly.parameter_records["friction_id_campaign"] = campaign.as_dict()
    return campaign


def get_friction_id_evidence(assembly: Assembly) -> FrictionIdCampaign:
    raw = assembly.parameter_records.get("friction_id_campaign")
    if isinstance(raw, dict):
        return FrictionIdCampaign.model_validate(raw)
    return FrictionIdCampaign(status="missing", note="no friction/ID campaign recorded")


# ---------------------------------------------------------------- 10b ----- #


class StepScheduleSpec(BaseModel):
    """Open-loop step-like phases with stricter judge thresholds."""

    model_config = ConfigDict(extra="forbid")

    phases: list[ContactPhase] = Field(default_factory=list)
    #: Stricter than the default contact-schedule tip threshold.
    tip_tilt_deg: float = 20.0
    min_support_margin_m: float = 0.01
    settle_fraction: float = 0.6
    note: str = "open-loop step schedule; not a gait generator"


@gated("locomotion_research.run_step_schedule")
def run_step_schedule(
    assembly: Assembly,
    phases: list[ContactPhase] | list[dict[str, Any]] | None = None,
    *,
    tip_tilt_deg: float = 20.0,
    min_support_margin_m: float = 0.01,
    settle_fraction: float = 0.6,
    samples: int = 2500,
) -> dict[str, Any]:
    """Run an open-loop schedule under stricter balance/contact margins.

    Reuses ``run_contact_schedule`` then fails phases whose support margin is
    below ``min_support_margin_m`` even if the soft schedule would pass.
    """

    raw_phases = phases
    if raw_phases is None:
        stored = assembly.parameter_records.get("step_schedule")
        if isinstance(stored, dict) and stored.get("phases"):
            raw_phases = list(stored["phases"])
        else:
            return {
                "ok": False,
                "passed": False,
                "evaluated": False,
                "adapter": "franklin.locomotion.step_schedule.v1",
                "fidelity": "estimated",
                "physical_validation": False,
                "locomotion_qualified": False,
                "detail": "no step schedule phases provided",
                "recovery_options": ["pass phases=... or store parameter_records['step_schedule']"],
            }

    base = run_contact_schedule(
        assembly,
        raw_phases,
        tip_tilt_deg=tip_tilt_deg,
        samples=samples,
        settle_fraction=settle_fraction,
    )
    if not base.get("evaluated"):
        base["adapter"] = "franklin.locomotion.step_schedule.v1"
        base["locomotion_qualified"] = False
        return base

    strict_phases: list[dict[str, Any]] = []
    for phase in base.get("phases") or []:
        balance = phase.get("motion_balance") or {}
        margin = balance.get("support_margin_m")
        causes = list((phase.get("failure_evidence") or {}).get("causes") or [])
        recovery = list((phase.get("failure_evidence") or {}).get("recovery_options") or [])
        passed = bool(phase.get("passed"))
        if margin is None:
            passed = False
            causes.append("support_margin_unevaluated")
            recovery.append("ensure free-base balance oracle returns support_margin_m")
        elif float(margin) < float(min_support_margin_m):
            passed = False
            causes.append("support_margin_below_strict_threshold")
            recovery.append(
                f"increase margin above {min_support_margin_m} m or relax "
                "min_support_margin_m explicitly for research"
            )
        strict_phases.append(
            {
                **phase,
                "passed": passed,
                "ok": passed,
                "strict": {
                    "min_support_margin_m": min_support_margin_m,
                    "tip_tilt_deg": tip_tilt_deg,
                    "support_margin_m": margin,
                },
                "failure_evidence": {
                    "passed": passed,
                    "causes": causes,
                    "recovery_options": list(dict.fromkeys(recovery)),
                },
            }
        )

    passed = all(item["passed"] for item in strict_phases)
    report = {
        "ok": passed,
        "passed": passed,
        "evaluated": True,
        "adapter": "franklin.locomotion.step_schedule.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "locomotion_qualified": False,
        "phase_count": len(strict_phases),
        "phases": strict_phases,
        "strict": {
            "tip_tilt_deg": tip_tilt_deg,
            "min_support_margin_m": min_support_margin_m,
            "settle_fraction": settle_fraction,
        },
        "soft_schedule_passed": bool(base.get("passed")),
        "not_included": [
            "walking / push recovery qualification",
            "QP whole-body control",
            "capture-point stepping",
            "learned locomotion policies",
        ],
        "note": (
            "Stricter open-loop step schedule judge on top of contact_schedule. "
            "Not a gait controller and not fab_ready."
        ),
    }
    assembly.parameter_records["step_schedule"] = {
        "phases": [
            item if isinstance(item, dict) else item.model_dump(mode="json")
            for item in (raw_phases if raw_phases is not None else [])
        ],
        "last_result": {
            "passed": passed,
            "artifact_proxy": _sha256({k: v for k, v in report.items() if k != "phases"}),
        },
    }
    assembly.parameter_records["contact_schedule"] = {
        **base,
        "artifact_sha256": _sha256({k: v for k, v in base.items() if k != "phases"}),
    }
    return report


# ---------------------------------------------------------------- 10c ----- #


class BalanceControllerRequest(BaseModel):
    """Morphology-neutral balance-controller request (WBC/MPC seam)."""

    model_config = ConfigDict(extra="forbid")

    objective: str = "hold"
    joint_targets: dict[str, float] = Field(default_factory=dict)
    target_com_xy_m: tuple[float, float] | None = None
    horizon_s: float = 0.5
    minimum_support_margin_m: float = 0.005
    maximum_iterations: int = 8
    maximum_joint_step: float = 0.20
    finite_difference_step: float = 1e-4
    regularization: float = 1e-3
    com_tolerance_m: float = 0.002
    joint_target_tolerance: float = 0.02
    mass_property_samples: int = 4_000
    note: str = ""

    @model_validator(mode="after")
    def _valid_request(self) -> BalanceControllerRequest:
        if self.target_com_xy_m is not None and not all(
            math.isfinite(float(value)) for value in self.target_com_xy_m
        ):
            raise ValueError("target_com_xy_m must contain finite SI values")
        for value, field in (
            (self.horizon_s, "horizon_s"),
            (self.minimum_support_margin_m, "minimum_support_margin_m"),
            (self.maximum_joint_step, "maximum_joint_step"),
            (self.finite_difference_step, "finite_difference_step"),
            (self.regularization, "regularization"),
            (self.com_tolerance_m, "com_tolerance_m"),
            (self.joint_target_tolerance, "joint_target_tolerance"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if not 1 <= self.maximum_iterations <= 50:
            raise ValueError("maximum_iterations must be between 1 and 50")
        if not 500 <= self.mass_property_samples <= 100_000:
            raise ValueError("mass_property_samples must be between 500 and 100000")
        if not all(math.isfinite(value) for value in self.joint_targets.values()):
            raise ValueError("joint_targets must be finite")
        return self


class BalanceControllerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter_id: str
    status: AdapterStatus = "unevaluated"
    passed: bool = False
    evaluated: bool = False
    commands: dict[str, float] = Field(default_factory=dict)
    solver: str = ""
    iterations: int = 0
    target_com_xy_m: list[float] = Field(default_factory=list)
    support_margin_before_m: float | None = None
    support_margin_after_m: float | None = None
    com_error_m: float | None = None
    joint_target_error: float | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    detail: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False
    locomotion_qualified: bool = False
    recovery_options: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@runtime_checkable
class BalanceControllerAdapter(Protocol):
    """WBC/MPC/other balance controller — must live behind this seam."""

    adapter_id: str

    @gated("physical_agent.hardware.locomotion_research.BalanceControllerAdapter.solve")
    def solve(
        self, assembly: Assembly, request: BalanceControllerRequest
    ) -> BalanceControllerResult: ...


class NullBalanceAdapter:
    """Default adapter: honest unevaluated (no silent WBC fiction)."""

    adapter_id = "franklin.balance.null.v1"

    @gated("physical_agent.hardware.locomotion_research.NullBalanceAdapter.solve")
    def solve(
        self, assembly: Assembly, request: BalanceControllerRequest
    ) -> BalanceControllerResult:
        return BalanceControllerResult(
            adapter_id=self.adapter_id,
            status="unevaluated",
            passed=False,
            evaluated=False,
            detail=(
                "no balance controller registered; WBC/MPC remain behind an "
                "adapter and are not invented"
            ),
            recovery_options=[
                "register a research BalanceControllerAdapter, or keep using "
                "open-loop hold/step schedules"
            ],
            locomotion_qualified=False,
            physical_validation=False,
        )


class CentroidalStaticBalanceAdapter:
    """Box-constrained CoM/posture optimizer over Franklin's kinematic tree.

    This is a real deterministic controller for static pose synthesis, but it
    is intentionally not called WBC or MPC: it has no momentum state, contact
    force QP, torque tracking, or receding-horizon plant.  It is useful as a
    general pre-controller and produces honest evidence for what remains.
    """

    adapter_id = "franklin.balance.centroidal_static.v1"

    @staticmethod
    def _centre_xy(chain: Any, q: dict[str, float]) -> np.ndarray:
        centres = chain.centres(q)
        total = sum(float(item.mass_kg) for item in chain.bodies)
        if total <= 0.0:
            raise ValueError("balance optimization needs positive mass")
        weighted = sum(
            (
                float(item.mass_kg) * np.asarray(centres[item.instance_id], dtype=float)
                for item in chain.bodies
            ),
            np.zeros(3),
        )
        return weighted[:2] / total

    @gated("physical_agent.hardware.locomotion_research.CentroidalStaticBalanceAdapter.solve")
    def solve(
        self, assembly: Assembly, request: BalanceControllerRequest
    ) -> BalanceControllerResult:
        from scipy.optimize import lsq_linear

        from .mechanics import balance, build_chain

        if not assembly.free_standing:
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="unevaluated",
                evaluated=False,
                detail="static balance control is not applicable to a fixed-base assembly",
                solver="scipy.optimize.lsq_linear",
            )
        try:
            chain = build_chain(assembly, samples=request.mass_property_samples)
            q = {axis.instance_id: float(axis.pose) for axis in chain.axes}
            initial = balance(chain, q)
        except Exception as exc:
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="failed",
                evaluated=True,
                detail=f"balance model failed: {exc}",
                solver="scipy.optimize.lsq_linear",
                recovery_options=["repair mass properties, joint tree, or support geometry"],
            )

        polygon = np.asarray(initial.get("support_polygon_m") or [], dtype=float)
        if polygon.ndim != 2 or polygon.shape[0] < 3:
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="failed",
                evaluated=True,
                detail="support polygon has fewer than three points",
                solver="scipy.optimize.lsq_linear",
                support_margin_before_m=initial.get("support_margin_m"),
                recovery_options=["add or lower explicit support geometry"],
            )
        initial_centre = self._centre_xy(chain, q)
        initial_margin = float(initial.get("support_margin_m", -math.inf))
        if request.target_com_xy_m is not None:
            target = np.asarray(request.target_com_xy_m, dtype=float)
        elif initial_margin >= request.minimum_support_margin_m:
            # "hold" means keep an already-safe CoM, not gratuitously pull it
            # toward a polygon-vertex average.
            target = initial_centre
        else:
            target = np.mean(polygon, axis=0)
        identity = assembly.parameter_records.get("joint_identity_map")
        identity = identity if isinstance(identity, dict) else {}
        requested_targets = {
            str(identity.get(name, name)): float(value)
            for name, value in request.joint_targets.items()
        }
        unknown = sorted(set(requested_targets) - set(chain.joint_names))
        if unknown:
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="failed",
                evaluated=True,
                detail=f"joint targets reference unknown movable joints {unknown}",
                solver="scipy.optimize.lsq_linear",
                target_com_xy_m=target.tolist(),
                recovery_options=["use logical or compiled movable joint identifiers"],
            )
        posture = np.array(
            [requested_targets.get(name, q[name]) for name in chain.joint_names],
            dtype=float,
        )
        iterations = 0
        for iterations in range(1, request.maximum_iterations + 1):
            centre = self._centre_xy(chain, q)
            error = target - centre
            target_error = max(
                (abs(q[name] - value) for name, value in requested_targets.items()),
                default=0.0,
            )
            current_balance = balance(chain, q)
            margin = float(current_balance.get("support_margin_m", -math.inf))
            if (
                float(np.linalg.norm(error)) <= request.com_tolerance_m
                and target_error <= request.joint_target_tolerance
                and margin >= request.minimum_support_margin_m
            ):
                break

            jacobian = np.zeros((2, chain.dof), dtype=float)
            for index, axis in enumerate(chain.axes):
                step = min(request.finite_difference_step, axis.upper - q[axis.instance_id])
                if step <= 1e-12:
                    step = -min(
                        request.finite_difference_step,
                        q[axis.instance_id] - axis.lower,
                    )
                if abs(step) <= 1e-12:
                    continue
                perturbed = dict(q)
                perturbed[axis.instance_id] += step
                jacobian[:, index] = (self._centre_xy(chain, perturbed) - centre) / step

            regularizer = math.sqrt(request.regularization)
            matrix = np.vstack([jacobian, regularizer * np.eye(chain.dof)])
            vector = np.concatenate([error, regularizer * (posture - np.array(list(q.values())))])
            lower = np.array(
                [
                    max(axis.lower - q[axis.instance_id], -request.maximum_joint_step)
                    for axis in chain.axes
                ]
            )
            upper = np.array(
                [
                    min(axis.upper - q[axis.instance_id], request.maximum_joint_step)
                    for axis in chain.axes
                ]
            )
            if np.any(upper - lower <= 1e-12):
                return BalanceControllerResult(
                    adapter_id=self.adapter_id,
                    status="failed",
                    evaluated=True,
                    commands=q,
                    detail="one or more joint bounds leave no feasible controller step",
                    solver="scipy.optimize.lsq_linear",
                    iterations=iterations,
                    target_com_xy_m=target.tolist(),
                    support_margin_before_m=initial.get("support_margin_m"),
                )
            solution = lsq_linear(matrix, vector, bounds=(lower, upper), method="trf")
            for index, name in enumerate(chain.joint_names):
                q[name] += float(solution.x[index])

        final = balance(chain, q)
        centre = self._centre_xy(chain, q)
        com_error = float(np.linalg.norm(target - centre))
        target_error = max(
            (abs(q[name] - value) for name, value in requested_targets.items()),
            default=0.0,
        )
        final_margin = float(final.get("support_margin_m", -math.inf))
        passed = bool(
            final_margin >= request.minimum_support_margin_m
            and com_error <= request.com_tolerance_m
            and target_error <= request.joint_target_tolerance
        )
        return BalanceControllerResult(
            adapter_id=self.adapter_id,
            status="passed" if passed else "failed",
            passed=passed,
            evaluated=True,
            commands={name: float(value) for name, value in q.items()},
            detail=(
                "static CoM/posture solve met declared margins"
                if passed
                else "static CoM/posture solve did not meet declared margins"
            ),
            solver="scipy.optimize.lsq_linear",
            iterations=iterations,
            target_com_xy_m=target.tolist(),
            support_margin_before_m=initial.get("support_margin_m"),
            support_margin_after_m=final.get("support_margin_m"),
            com_error_m=com_error,
            joint_target_error=target_error,
            fidelity="estimated_static_centroidal_kinematic_qp",
            evidence={
                "initial": initial,
                "final": final,
                "mass_property_samples": request.mass_property_samples,
                "not_included": [
                    "contact-force optimization",
                    "centroidal momentum dynamics",
                    "torque-level whole-body control",
                    "receding-horizon MPC",
                    "calibrated contact/friction plant",
                ],
            },
            recovery_options=(
                []
                if passed
                else ["revise support geometry, CoM target, posture targets, or joint limits"]
            ),
        )


_BALANCE_ADAPTERS: dict[str, BalanceControllerAdapter] = {
    NullBalanceAdapter.adapter_id: NullBalanceAdapter(),
    CentroidalStaticBalanceAdapter.adapter_id: CentroidalStaticBalanceAdapter(),
}
_ACTIVE_BALANCE_ADAPTER = NullBalanceAdapter.adapter_id


@gated("physical_agent.hardware.locomotion_research.register_balance_adapter")
def register_balance_adapter(adapter: BalanceControllerAdapter) -> str:
    """Register a research balance controller (tests / experiments only)."""

    adapter_id = str(getattr(adapter, "adapter_id", "") or "")
    if not adapter_id:
        raise ValueError("balance adapter needs adapter_id")
    _BALANCE_ADAPTERS[adapter_id] = adapter
    return adapter_id


@gated("locomotion_research.set_active_balance_adapter")
def set_active_balance_adapter(adapter_id: str) -> None:
    if adapter_id not in _BALANCE_ADAPTERS:
        raise KeyError(f"unknown balance adapter {adapter_id!r}")
    global _ACTIVE_BALANCE_ADAPTER
    _ACTIVE_BALANCE_ADAPTER = adapter_id


def list_balance_adapters() -> list[dict[str, str]]:
    return [
        {
            "adapter_id": key,
            "active": key == _ACTIVE_BALANCE_ADAPTER,
        }
        for key in sorted(_BALANCE_ADAPTERS)
    ]


@gated("locomotion_research.solve_balance_controller")
def solve_balance_controller(
    assembly: Assembly,
    request: BalanceControllerRequest | dict[str, Any] | None = None,
) -> BalanceControllerResult:
    """Invoke the active balance-controller adapter (default: null/unevaluated)."""

    req = (
        BalanceControllerRequest()
        if request is None
        else (
            request
            if isinstance(request, BalanceControllerRequest)
            else BalanceControllerRequest.model_validate(request)
        )
    )
    adapter = _BALANCE_ADAPTERS.get(_ACTIVE_BALANCE_ADAPTER) or NullBalanceAdapter()
    result = adapter.solve(assembly, req)
    # Never allow adapters to silently claim locomotion qualification / HIL.
    if result.locomotion_qualified or result.physical_validation:
        result = result.model_copy(
            update={
                "locomotion_qualified": False,
                "physical_validation": False,
                "detail": (
                    result.detail + " [stripped: locomotion_qualified/physical_validation "
                    "cannot be asserted by research adapters]"
                ),
            }
        )
    assembly.parameter_records["balance_controller"] = result.as_dict()
    return result


# ---------------------------------------------------------------- 10d ----- #


class HilSensorBundle(BaseModel):
    """HIL / calibrated sensor attach — missing until hashed evidence exists."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus = "missing"
    content_sha256: str | None = None
    note: str = ""
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@gated("locomotion_research.set_hil_sensor_evidence")
def set_hil_sensor_evidence(
    assembly: Assembly,
    *,
    status: EvidenceStatus = "declared",
    content_sha256: str | None = None,
    note: str = "",
) -> HilSensorBundle:
    if status == "measured" and not content_sha256:
        raise ValueError("measured HIL evidence requires content_sha256")
    # Even with a hash, physical_validation stays false — HIL attach ≠ plant ID.
    bundle = HilSensorBundle(
        status=status,
        content_sha256=content_sha256,
        note=note,
        physical_validation=False,
    )
    assembly.parameter_records["hil_sensors"] = bundle.as_dict()
    return bundle


def get_hil_sensor_evidence(assembly: Assembly) -> HilSensorBundle:
    raw = assembly.parameter_records.get("hil_sensors")
    if isinstance(raw, dict):
        return HilSensorBundle.model_validate(raw)
    return HilSensorBundle(status="missing", note="no HIL sensor evidence")


# ----------------------------------------------------------- rollup ----- #


class LocomotionResearchReport(BaseModel):
    """Hashed research-track rollup — never a fab_ready or walk certificate."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.locomotion_research.v1"
    assembly_id: str = ""
    required_for_fab_ready: bool = False
    passed: bool = False
    friction_id: FrictionIdCampaign = Field(default_factory=FrictionIdCampaign)
    step_schedule: dict[str, Any] = Field(default_factory=dict)
    balance_controller: BalanceControllerResult = Field(
        default_factory=lambda: BalanceControllerResult(
            adapter_id=NullBalanceAdapter.adapter_id,
            status="unevaluated",
            detail="not evaluated",
        )
    )
    hil_sensors: HilSensorBundle = Field(default_factory=HilSensorBundle)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    locomotion_qualified: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "walking / push recovery",
            "fab_ready gate promotion",
            "body-segment tables / humanoid product template",
            "invented contact friction or plant ID",
            "silent WBC/MPC without a registered adapter",
        ]
    )
    note: str = (
        "Optional locomotion research track. Not required for fab_ready. "
        "Does not claim walking or physical validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


@gated("locomotion_research.evaluate_locomotion_research")
def evaluate_locomotion_research(assembly: Assembly) -> LocomotionResearchReport:
    """Roll up 10a–10d evidence without affecting fab_ready."""

    friction = get_friction_id_evidence(assembly)
    hil = get_hil_sensor_evidence(assembly)
    balance_raw = assembly.parameter_records.get("balance_controller")
    if isinstance(balance_raw, dict):
        balance = BalanceControllerResult.model_validate(balance_raw)
    else:
        balance = solve_balance_controller(assembly)

    step_raw = assembly.parameter_records.get("step_schedule") or {}
    step_result = {}
    if isinstance(step_raw, dict):
        step_result = dict(step_raw.get("last_result") or {})

    findings: list[dict[str, Any]] = []
    causes: list[str] = []
    recovery: list[str] = []

    if friction.status == "missing":
        findings.append(
            {
                "id": "friction_id_missing",
                "severity": "info",
                "message": "friction/ID campaign not recorded (research optional)",
            }
        )
    elif friction.status == "measured" and not friction.content_sha256:
        causes.append("friction_id:measured_without_hash")
        recovery.append("attach content_sha256 for measured friction/ID evidence")
        findings.append(
            {
                "id": "friction_id_hash_missing",
                "severity": "error",
                "message": "measured friction claimed without content hash",
            }
        )

    if balance.status in {"unevaluated", "not_registered"}:
        findings.append(
            {
                "id": "balance_adapter_unevaluated",
                "severity": "info",
                "message": balance.detail or "balance controller adapter unevaluated",
            }
        )
    elif balance.status == "failed" or (balance.evaluated and not balance.passed):
        causes.append(f"balance_controller:{balance.status}")
        recovery.extend(balance.recovery_options)

    if step_result.get("passed") is False:
        causes.append("step_schedule:fail")
        recovery.append("relax strict margins or revise open-loop targets")
    elif not step_result:
        findings.append(
            {
                "id": "step_schedule_missing",
                "severity": "info",
                "message": "no step schedule result recorded",
            }
        )

    if hil.status == "missing":
        findings.append(
            {
                "id": "hil_missing",
                "severity": "info",
                "message": "HIL / calibrated sensors missing (expected until HIL exists)",
            }
        )

    # Research track "passed" means no hard evidence lies — not locomotion OK.
    passed = not causes
    report = LocomotionResearchReport(
        assembly_id=getattr(assembly, "id", "") or "",
        required_for_fab_ready=False,
        passed=passed,
        friction_id=friction,
        step_schedule=step_result if isinstance(step_result, dict) else {},
        balance_controller=balance,
        hil_sensors=hil,
        findings=findings,
        causes=causes,
        recovery_options=list(dict.fromkeys(recovery)),
        physical_validation=False,
        locomotion_qualified=False,
    )
    hashed = report.as_dict()
    report.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["locomotion_research"] = {
        "artifact_sha256": report.artifact_sha256,
        "passed": report.passed,
        "required_for_fab_ready": False,
        "locomotion_qualified": False,
        "physical_validation": False,
        "causes": report.causes,
    }
    return report


__all__ = [
    "BalanceControllerAdapter",
    "BalanceControllerRequest",
    "BalanceControllerResult",
    "CentroidalStaticBalanceAdapter",
    "FrictionIdCampaign",
    "HilSensorBundle",
    "LocomotionResearchReport",
    "NullBalanceAdapter",
    "StepScheduleSpec",
    "evaluate_locomotion_research",
    "get_friction_id_evidence",
    "get_hil_sensor_evidence",
    "list_balance_adapters",
    "register_balance_adapter",
    "run_step_schedule",
    "set_active_balance_adapter",
    "set_friction_id_evidence",
    "set_hil_sensor_evidence",
    "solve_balance_controller",
]


def _register_torque_adapter() -> None:
    """Install the torque-level controller behind this seam, once, at import.

    Registered but *not* made active. The default stays the null adapter,
    because a controller that appears without being asked for would be exactly
    the silent WBC fiction this seam exists to prevent. Selecting it is a
    decision the author makes with ``set_active_balance_adapter``.
    """

    from .wbc import CentroidalTorqueBalanceAdapter

    adapter = CentroidalTorqueBalanceAdapter()
    _BALANCE_ADAPTERS.setdefault(adapter.adapter_id, adapter)


_register_torque_adapter()
