"""One deterministic morphology-to-qualified-design compilation workflow.

Previously Franklin exposed structure, morphology requirements, drive stacks,
packaging, and readiness as independent calls.  That made an agent manually
shuttle identifiers and stale load estimates between subsystems.  This module
is the integrated compiler: rebuild the source geometry, select drives from
computed loads, interpose their physical load paths, recompute loads with the
new mass, and repeat until the selected modules stop changing.

It is deliberately not a product template and does not claim physical
validation.  A functional morphology graph or explicit articulated IR is the
input; every random seed, specification, iteration, refusal, and output hash is
stored with the assembly.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .architecture_synthesis import ArchitectureIntentSpec, synthesize_functional_morphology
from .articulated_structure import ArticulatedStructureSpec, compile_articulated_structure
from .catalogue import STRAIN_WAVE_SIZES
from .drive_module import (
    DriveModuleSelection,
    DriveSelectionPolicy,
    compile_selected_drive_modules,
    select_drive_modules,
)
from .editor import EditSession
from .end_effector import EndEffectorProgramSpec, compile_end_effector_program
from .joint_packaging import evaluate_joint_packaging
from .morphology import (
    MorphologyContract,
    apply_morphology_contract,
    morphology_requirements,
)
from .morphology_synthesis import FunctionalMorphologySpec, compile_functional_morphology
from .requirements import check_requirements, get_requirements, set_requirements
from .structural import evaluate_structural_honesty


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
    ).hexdigest()


class CoDesignSpec(BaseModel):
    """Complete, morphology-neutral co-design source program."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    #: Either exact functional geometry, exact articulated geometry, or an
    #: intent-level rooted-chain program.  All three reduce to the same
    #: functional/assembly IR before drive selection, so none is a special
    #: product template.
    functional_morphology: FunctionalMorphologySpec | None = None
    articulated_structure: ArticulatedStructureSpec | None = None
    architecture_intent: ArchitectureIntentSpec | None = None
    morphology_contract: MorphologyContract = Field(default_factory=MorphologyContract)
    drive_policy: DriveSelectionPolicy
    end_effector_program: EndEffectorProgramSpec | None = None
    dynamics_validation: DynamicsValidationSpec | None = None
    maximum_iterations: int = 4
    require_packaging_pass: bool = True
    auto_resize_joint_interfaces: bool = True
    joint_module_clearance_m: float = 0.001
    minimum_joint_interface_wall_m: float = 0.0025
    minimum_joint_interface_length_m: float = 0.020
    random_seed: int = 0
    note: str = ""

    @model_validator(mode="after")
    def _one_source(self) -> CoDesignSpec:
        supplied = sum(
            item is not None
            for item in (
                self.functional_morphology,
                self.articulated_structure,
                self.architecture_intent,
            )
        )
        if supplied != 1:
            raise ValueError(
                "co-design needs exactly one of functional_morphology, "
                "articulated_structure, or architecture_intent"
            )
        if not 1 <= self.maximum_iterations <= 12:
            raise ValueError("maximum_iterations must be between 1 and 12")
        for value, field in (
            (self.joint_module_clearance_m, "joint_module_clearance_m"),
            (self.minimum_joint_interface_wall_m, "minimum_joint_interface_wall_m"),
            (self.minimum_joint_interface_length_m, "minimum_joint_interface_length_m"),
        ):
            if value <= 0.0:
                raise ValueError(f"{field} must be positive")
        return self

    @property
    def content_sha256(self) -> str:
        return _hash(self.model_dump(mode="json"))


class DynamicsValidationSpec(BaseModel):
    """An explicitly requested closed-loop dynamics experiment.

    The only current option calls Franklin's registered centroidal
    torque/contact controller against the generated MuJoCo plant.  It is not a
    gait generator or plant-identification claim; those absent capabilities
    stay named in the returned report.
    """

    model_config = ConfigDict(extra="forbid")

    adapter: Literal["centroidal_torque_balance"] = "centroidal_torque_balance"
    require_pass: bool = False
    duration_s: float = 1.0
    control_rate_hz: float = 250.0
    torque_limit_nm: float | None = None
    friction: float = 0.7
    friction_status: Literal["declared", "measured"] = "declared"
    friction_content_sha256: str = ""
    target_com_xy_m: tuple[float, float] | None = None
    minimum_support_margin_m: float = 0.005
    push_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    push_at_s: float = 0.4
    push_duration_s: float = 0.1

    @model_validator(mode="after")
    def _valid_dynamics(self) -> DynamicsValidationSpec:
        for value, field in (
            (self.duration_s, "duration_s"),
            (self.control_rate_hz, "control_rate_hz"),
            (self.friction, "friction"),
            (self.minimum_support_margin_m, "minimum_support_margin_m"),
            (self.push_at_s, "push_at_s"),
            (self.push_duration_s, "push_duration_s"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if self.torque_limit_nm is not None and (
            not math.isfinite(self.torque_limit_nm) or self.torque_limit_nm <= 0.0
        ):
            raise ValueError("torque_limit_nm must be positive and finite")
        if self.friction_status == "measured" and not self.friction_content_sha256:
            raise ValueError("measured friction needs friction_content_sha256")
        if self.target_com_xy_m is not None and (
            len(self.target_com_xy_m) != 2
            or not all(math.isfinite(item) for item in self.target_com_xy_m)
        ):
            raise ValueError("target_com_xy_m must contain two finite SI values")
        if len(self.push_n) != 3 or not all(math.isfinite(item) for item in self.push_n):
            raise ValueError("push_n must contain three finite SI values")
        return self


class CoDesignIteration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    input_design_sha256: str
    selection_sha256: str
    selected_joint_count: int
    refused_joint_count: int
    module_compile_sha256: str | None = None
    installed_mass_kg: float | None = None
    packaging_passed: bool | None = None
    packaging_causes: list[str] = Field(default_factory=list)
    next_selection_sha256: str | None = None
    stable_selection: bool = False
    passed: bool = False
    detail: str = ""


class CoDesignReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.codesign.v1"
    specification_sha256: str
    assembly_id: str = ""
    passed: bool = False
    converged: bool = False
    iterations: list[CoDesignIteration] = Field(default_factory=list)
    final_selection: list[DriveModuleSelection] = Field(default_factory=list)
    structure: dict[str, Any] = Field(default_factory=dict)
    requirements: dict[str, Any] = Field(default_factory=dict)
    packaging: dict[str, Any] = Field(default_factory=dict)
    structural: dict[str, Any] = Field(default_factory=dict)
    end_effector: dict[str, Any] = Field(default_factory=dict)
    dynamics: dict[str, Any] = Field(default_factory=dict)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    output_design_sha256: str | None = None
    random_seed: int = 0
    fidelity: str = "estimated_coupled_rigid_body_codesign"
    physical_validation: bool = False
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _hash(body)
        return payload


def _adapt_functional_interfaces(
    source: FunctionalMorphologySpec,
    specification: CoDesignSpec,
    selections: list[DriveModuleSelection],
) -> tuple[FunctionalMorphologySpec, list[dict[str, Any]]]:
    if not specification.auto_resize_joint_interfaces or not selections:
        return source, []
    selected = {item.logical_joint: item for item in selections}
    segments = []
    adaptations: list[dict[str, Any]] = []
    for segment in source.segments:
        choice = selected.get(segment.id)
        if choice is None:
            segments.append(segment)
            continue
        reducer = STRAIN_WAVE_SIZES[choice.reducer_size]
        required_outer = float(reducer["outer"]) / 2.0 + specification.joint_module_clearance_m
        required_length = max(
            float(reducer["width"]) + 2.0 * specification.joint_module_clearance_m,
            specification.minimum_joint_interface_length_m,
        )
        prior_outer = segment.interface_outer_radius_m
        prior_length = segment.interface_length_m
        outer = max(float(prior_outer or 0.0), required_outer)
        length = max(float(prior_length or 0.0), required_length)
        wall = max(
            float(segment.interface_wall_m or 0.0),
            specification.minimum_joint_interface_wall_m,
        )
        wall = min(wall, outer * 0.45)
        updated = segment.model_copy(
            update={
                "interface_outer_radius_m": outer,
                "interface_wall_m": wall,
                "interface_length_m": length,
                "metadata": {
                    **segment.metadata,
                    "joint_interface_sized_for": {
                        "reducer_component_id": choice.reducer_component_id,
                        "reducer_size": choice.reducer_size,
                        "clearance_m": specification.joint_module_clearance_m,
                        "status": "generated_design_geometry",
                    },
                },
            }
        )
        segments.append(updated)
        adaptations.append(
            {
                "joint": segment.id,
                "reducer_component_id": choice.reducer_component_id,
                "prior_outer_radius_m": prior_outer,
                "required_outer_radius_m": required_outer,
                "compiled_outer_radius_m": outer,
                "prior_length_m": prior_length,
                "compiled_length_m": length,
                "clearance_m": specification.joint_module_clearance_m,
                "evidence_status": "generated_design_geometry",
            }
        )
    return source.model_copy(update={"segments": segments}), adaptations


def _compile_base(
    specification: CoDesignSpec,
    selections: list[DriveModuleSelection] | None = None,
) -> tuple[Any, dict[str, Any]]:
    if (
        specification.functional_morphology is not None
        or specification.architecture_intent is not None
    ):
        architecture: dict[str, Any] | None = None
        if specification.functional_morphology is not None:
            source = specification.functional_morphology
        else:
            source, architecture = synthesize_functional_morphology(
                specification.architecture_intent  # type: ignore[arg-type]
            )
        functional, adaptations = _adapt_functional_interfaces(
            source, specification, selections or []
        )
        assembly, report = compile_functional_morphology(functional)
        report["joint_interface_adaptations"] = adaptations
        if architecture is not None:
            report["architecture_synthesis"] = architecture
        # A top-level contract can add acceptance criteria to the functional
        # source contract; ids are stable and later entries replace by id.
        extra = morphology_requirements(specification.morphology_contract)
        if extra:
            by_id = {item.id: item for item in get_requirements(assembly)}
            by_id.update({item.id: item for item in extra})
            set_requirements(assembly, list(by_id.values()))
            report["top_level_requirement_count"] = len(extra)
        return assembly, report
    assembly, report = compile_articulated_structure(
        specification.articulated_structure  # type: ignore[arg-type]
    )
    requirements = apply_morphology_contract(assembly, specification.morphology_contract)
    report["requirement_count"] = len(requirements)
    return assembly, report


def _selection_signature(items: list[DriveModuleSelection]) -> list[tuple[str, str, str, int]]:
    return sorted(
        (
            item.logical_joint,
            item.motor_component_id or item.motor_frame,
            item.reducer_component_id or item.reducer_size,
            item.ratio,
        )
        for item in items
    )


def _design_hash(assembly: Any) -> str:
    return _hash(assembly.model_dump(mode="json"))


def _run_dynamics_validation(
    assembly: Any,
    specification: DynamicsValidationSpec | None,
    selections: list[DriveModuleSelection],
) -> dict[str, Any]:
    """Run only an explicitly authored dynamic experiment.

    Co-design must not silently decide that an arbitrary assembled machine is a
    balance problem.  When asked, this calls the same MuJoCo controller exposed
    through the session API and pins its torque ceiling to the weakest selected
    reducer unless the author supplied a stricter limit.
    """

    if specification is None:
        return {
            "requested": False,
            "evaluated": False,
            "passed": None,
            "physical_validation": False,
            "detail": "no dynamic experiment was requested",
        }
    if not getattr(assembly, "free_standing", False):
        return {
            "requested": True,
            "evaluated": False,
            "passed": False,
            "physical_validation": False,
            "detail": "centroidal torque balance needs a free-standing assembly",
            "recovery_options": [
                "use a free-standing source only when the intended machine has a floating base",
                "omit dynamics_validation for a fixed-base mechanism",
            ],
        }
    derived_limit = min(
        (item.reducer_rated_torque_nm for item in selections), default=None
    )
    torque_limit = specification.torque_limit_nm or derived_limit
    if torque_limit is None:
        return {
            "requested": True,
            "evaluated": False,
            "passed": False,
            "physical_validation": False,
            "detail": "no selected actuator output limit and no torque_limit_nm supplied",
            "recovery_options": [
                "select grounded drive modules or supply a conservative torque_limit_nm",
            ],
        }
    try:
        from .wbc import run_balance_controller

        controller = run_balance_controller(
            assembly,
            duration_s=specification.duration_s,
            control_rate_hz=specification.control_rate_hz,
            torque_limit_nm=torque_limit,
            friction=specification.friction,
            target_com_xy_m=specification.target_com_xy_m,
            minimum_support_margin_m=specification.minimum_support_margin_m,
            push_n=specification.push_n,
            push_at_s=specification.push_at_s,
            push_duration_s=specification.push_duration_s,
        )
    except ModuleNotFoundError as exc:
        return {
            "requested": True,
            "evaluated": False,
            "passed": False,
            "physical_validation": False,
            "detail": f"dynamic adapter unavailable: {exc}",
            "recovery_options": ["install the configured MuJoCo adapter and rerun"],
        }
    except Exception as exc:  # keep a dynamic refusal in the design result
        return {
            "requested": True,
            "evaluated": False,
            "passed": False,
            "physical_validation": False,
            "detail": f"dynamic experiment refused: {type(exc).__name__}: {exc}",
            "recovery_options": [
                "repair the compiled contact geometry, mass properties, or controller inputs",
            ],
        }
    return {
        "requested": True,
        "evaluated": True,
        "passed": bool(controller.get("ok")),
        "adapter": specification.adapter,
        "torque_limit_nm": torque_limit,
        "torque_limit_source": (
            "authored" if specification.torque_limit_nm is not None else "weakest_selected_reducer"
        ),
        "friction": specification.friction,
        "friction_status": specification.friction_status,
        "friction_content_sha256": specification.friction_content_sha256 or None,
        "controller": controller,
        "fidelity": "estimated_closed_loop_mujoco_contact",
        "physical_validation": False,
    }


@gated("codesign.compile_codesign")
def compile_codesign(
    specification: CoDesignSpec | dict[str, Any],
) -> tuple[Any, CoDesignReport]:
    """Compile and iterate one complete co-design source program.

    Returns the best complete assembly even when a verifier fails.  Schema,
    selection, or module-compilation failures happen on temporary assemblies
    and therefore never partially mutate a caller's design session.
    """

    spec = (
        specification
        if isinstance(specification, CoDesignSpec)
        else CoDesignSpec.model_validate(specification)
    )
    base, structure_report = _compile_base(spec)
    report = CoDesignReport(
        specification_sha256=spec.content_sha256,
        assembly_id=base.id,
        structure=structure_report,
        random_seed=spec.random_seed,
    )
    current_load_design = base
    final = base
    final_selections: list[DriveModuleSelection] = []
    tendon_joints = sorted(
        {
            joint.joint
            for group in (
                spec.end_effector_program.tendon_groups
                if spec.end_effector_program is not None
                else []
            )
            for joint in group.joints
        }
    )
    drive_policy = spec.drive_policy.model_copy(
        update={
            "excluded_joints": sorted(set(spec.drive_policy.excluded_joints) | set(tendon_joints))
        }
    )

    for iteration_index in range(spec.maximum_iterations):
        selection = select_drive_modules(current_load_design, drive_policy)
        selection_payload = selection.as_dict()
        iteration = CoDesignIteration(
            index=iteration_index,
            input_design_sha256=_design_hash(current_load_design),
            selection_sha256=selection_payload["artifact_sha256"],
            selected_joint_count=len(selection.selections),
            refused_joint_count=len(selection.refused),
        )
        if not selection.passed:
            iteration.detail = "drive selection refused one or more joints"
            report.iterations.append(iteration)
            report.causes.extend(
                f"drive_selection:{item.get('joint', 'unknown')}:{item.get('reason', 'refused')}"
                for item in selection.refused
            )
            report.recovery_options.extend(
                option for item in selection.refused for option in item.get("recovery_options", [])
            )
            break

        # Rebuild from the source on every iteration.  This is the important
        # distinction from appending a second set of motors to stale geometry.
        iteration_base, iteration_structure = _compile_base(spec, selection.selections)
        report.structure = iteration_structure
        editor = EditSession(iteration_base)
        if selection.selections:
            _builds, module_report = compile_selected_drive_modules(
                editor,
                selection.selections,
                coverage_required=not bool(tendon_joints),
            )
            if not module_report.get("ok"):
                iteration.detail = "; ".join(module_report.get("problems") or [])
                report.iterations.append(iteration)
                report.causes.append(f"module_compile:{iteration.detail}")
                report.recovery_options.append(
                    "repair the named parent/stator/output/child interface and recompile"
                )
                break
            iteration.module_compile_sha256 = module_report.get("artifact_sha256")
        candidate = editor.assembly
        if spec.end_effector_program is not None:
            try:
                candidate, end_effector_report = compile_end_effector_program(
                    candidate, spec.end_effector_program
                )
            except Exception as exc:
                iteration.detail = f"end-effector compile failed: {exc}"
                report.iterations.append(iteration)
                report.causes.append(f"end_effector_compile:{exc}")
                report.recovery_options.append(
                    "repair tendon joint, route, motor mount, or tactile link references"
                )
                break
            report.end_effector = end_effector_report
        iteration.installed_mass_kg = candidate.mass_kg()
        packaging = evaluate_joint_packaging(candidate)
        iteration.packaging_passed = packaging.passed
        iteration.packaging_causes = list(packaging.causes)

        # Re-evaluate the candidate including motor, reducer, adapter, carrier,
        # and the reducer-created axial offsets.  If those masses choose a new
        # module, the next iteration rebuilds from source with that choice.
        next_selection = select_drive_modules(candidate, drive_policy)
        next_payload = next_selection.as_dict()
        iteration.next_selection_sha256 = next_payload["artifact_sha256"]
        iteration.stable_selection = next_selection.passed and _selection_signature(
            selection.selections
        ) == _selection_signature(next_selection.selections)
        iteration.passed = (
            next_selection.passed
            and iteration.stable_selection
            and (packaging.passed or not spec.require_packaging_pass)
        )
        iteration.detail = (
            "selection converged"
            if iteration.stable_selection
            else "installed mass/geometry changed the selected modules"
        )
        report.iterations.append(iteration)
        final = candidate
        final_selections = selection.selections

        if iteration.stable_selection:
            report.converged = True
            if not packaging.passed and spec.require_packaging_pass:
                report.causes.extend(f"packaging:{cause}" for cause in packaging.causes)
                report.recovery_options.extend(packaging.recovery_options)
            break
        if not next_selection.passed:
            report.causes.extend(
                f"reselection:{item.get('joint', 'unknown')}:{item.get('reason', 'refused')}"
                for item in next_selection.refused
            )
            break
        current_load_design = candidate

    requirements = check_requirements(final, fast=True)
    packaging = evaluate_joint_packaging(final)
    structural = evaluate_structural_honesty(final)
    report.requirements = requirements.as_dict()
    report.packaging = packaging.as_dict()
    report.structural = structural.as_dict()
    report.final_selection = final_selections
    report.dynamics = _run_dynamics_validation(
        final, spec.dynamics_validation, final_selections
    )
    if not requirements.passed:
        report.causes.append("requirements:not_all_passed")
        report.recovery_options.append(
            "inspect requirement results and revise the functional graph or design policy"
        )
    if spec.require_packaging_pass and not packaging.passed:
        report.causes.extend(f"packaging:{cause}" for cause in packaging.causes)
        report.recovery_options.extend(packaging.recovery_options)
    if not structural.passed:
        report.causes.extend(f"structural:{cause}" for cause in structural.causes)
        report.recovery_options.extend(structural.recovery_options)
    if (
        spec.dynamics_validation is not None
        and spec.dynamics_validation.require_pass
        and not report.dynamics.get("passed")
    ):
        report.causes.append("dynamics:required_experiment_did_not_pass")
        report.recovery_options.extend(
            report.dynamics.get("recovery_options")
            or ["inspect the dynamic controller trace and revise plant or actuation"]
        )
    grasp_required = bool(
        spec.end_effector_program is not None
        and spec.end_effector_program.require_grasp_screen_pass
    )
    grasp_passed = bool(report.end_effector.get("grasp_screen_passed"))
    if grasp_required and not grasp_passed:
        report.causes.append("end_effector:required_grasp_screen_did_not_pass")
        report.recovery_options.append(
            "supply contact friction and normal-force evidence, then revise the pad, "
            "force path, or authored payload case"
        )
    report.passed = (
        report.converged
        and requirements.passed
        and (packaging.passed or not spec.require_packaging_pass)
        and structural.passed
        and (
            spec.dynamics_validation is None
            or not spec.dynamics_validation.require_pass
            or bool(report.dynamics.get("passed"))
        )
        and (not grasp_required or grasp_passed)
    )
    report.causes = list(dict.fromkeys(report.causes))
    report.recovery_options = list(dict.fromkeys(report.recovery_options))
    report.output_design_sha256 = _design_hash(final)
    payload = report.as_dict()
    report.artifact_sha256 = payload["artifact_sha256"]
    final.parameter_records["codesign"] = {
        "specification": spec.model_dump(mode="json"),
        "specification_sha256": spec.content_sha256,
        "report": payload,
        "random_seed": spec.random_seed,
        "output_design_sha256": report.output_design_sha256,
    }
    return final, report


def codesign_schema() -> dict[str, Any]:
    return CoDesignSpec.model_json_schema()


__all__ = [
    "CoDesignIteration",
    "CoDesignReport",
    "CoDesignSpec",
    "codesign_schema",
    "compile_codesign",
]
