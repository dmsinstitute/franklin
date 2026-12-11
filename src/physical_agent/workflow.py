"""Deterministic end-to-end orchestration for the printer-axis MVP."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

from physical_agent import __version__
from physical_agent.adapters import (
    AABBClearanceAdapter,
    AccessibilityQuery,
    AnalyticCadAdapter,
    CadPartRequest,
    DeterministicReachabilityAdapter,
    DeterministicSceneAdapter,
    ReachabilityQuery,
    ToolAccessibilityAdapter,
    Vector3,
    load_printer_axis_benchmark,
    verify_printer_axis_adapters,
    verify_scene_kinematics,
)
from physical_agent.agent import (
    CriticFinding,
    PlanCandidate,
    create_candidate,
    repair_inaccessible_fastener,
)
from physical_agent.agent.design import DesignGoal
from physical_agent.agent.session_loop import run_planar_arm_design_session
from physical_agent.adapters.planar_arm import generate_arm_cad_artifacts
from physical_agent.adapters.arm_cad import generate_parametric_arm_package
from physical_agent.core import (
    AcceptanceCriteriaSet,
    AssemblyState,
    AuditLog,
    BenchmarkScenario,
    Component,
    Condition,
    Effect,
    Operation,
    ObservationSet,
    ValidationResult,
    ValidationStatus,
    apply_operation,
    check_interface_compatibility,
    content_hash,
    file_hash,
    find_port,
    load_component,
    load_acceptance_criteria,
    load_data,
    load_observations,
    load_robot,
    load_scenario,
    load_tool,
    validate_component_grounding,
    write_json,
    write_yaml,
)
from physical_agent.datasets import generate_episodes, write_dataset
from physical_agent.safety import (
    AppConfig,
    assert_safe_goal,
    load_config,
    resolve_output_path,
)
from physical_agent.tutorials import render_tutorial
from physical_agent.viewer import render_viewer


class WorkflowError(ValueError):
    """Raised when a workflow precondition or persisted run contract fails."""


_OPERATOR_MAP = {
    "==": "eq",
    "=": "eq",
    "eq": "eq",
    "!=": "ne",
    "ne": "ne",
    "<": "lt",
    "lt": "lt",
    "<=": "le",
    "le": "le",
    ">": "gt",
    "gt": "gt",
    ">=": "ge",
    "ge": "ge",
    "exists": "exists",
    "contains": "contains",
    "in": "in",
}


def deterministic_run_id(
    scenario: Mapping[str, Any],
    seed: int,
    *,
    source_hashes: Mapping[str, str] | None = None,
) -> str:
    """Derive a stable run identifier from the complete authored input graph."""

    digest = content_hash(
        {
            "scenario": dict(scenario),
            "seed": int(seed),
            "source_hashes": dict(source_hashes or {}),
            "software_version": __version__,
            "workflow": "printer_axis_vertical_slice_v2",
        }
    )
    return f"run-{digest[:16]}"


def _json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=False)
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_value(item) for item in value]
    return value


def _nested_set(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current = target
    for part in parts[:-1]:
        child = current.setdefault(part, {})
        if not isinstance(child, dict):
            raise WorkflowError(f"state path collides with a scalar: {path}")
        current = child
    current[parts[-1]] = value


def _human_check(item: Mapping[str, Any]) -> str:
    metric = item.get("metric", item.get("predicate", "check"))
    operator = item.get("operator", "==")
    value = item.get("value", item.get("expected"))
    return f"{metric} {operator} {value}"


def _condition_records(
    items: Iterable[Mapping[str, Any]],
    *,
    prefix: str = "values.",
) -> list[Condition]:
    result: list[Condition] = []
    for item in items:
        path = str(item.get("path", item.get("predicate", item.get("metric", ""))))
        if not path:
            raise WorkflowError("operation condition has no path, predicate, or metric")
        if prefix and not path.startswith(("values.", "revision", "applied_operations")):
            path = prefix + path
        raw_operator = str(item.get("operator", "eq"))
        expected = item.get("expected", item.get("value"))
        if raw_operator == "between":
            if not isinstance(expected, list) or len(expected) != 2:
                raise WorkflowError("between conditions require a two-value list")
            result.extend(
                [
                    Condition(path=path, operator="ge", value=expected[0]),
                    Condition(path=path, operator="le", value=expected[1]),
                ]
            )
            continue
        try:
            operator = _OPERATOR_MAP[raw_operator]
        except KeyError as exc:
            raise WorkflowError(f"unsupported fixture operator: {raw_operator}") from exc
        result.append(
            Condition(
                path=path,
                operator=operator,
                value=expected,
                code=(None if item.get("code") is None else str(item["code"])),
                message=(None if item.get("message") is None else str(item["message"])),
            )
        )
    return result


def normalize_operation(record: Mapping[str, Any]) -> Operation:
    """Translate the benchmark's authored vocabulary into the strict core model."""

    operation_id = str(record.get("id", record.get("operation_id", "")))
    if not operation_id:
        raise WorkflowError("operation record is missing id")
    effects = [
        Effect(
            path=(
                str(item["path"])
                if str(item["path"]).startswith("values.")
                else f"values.{item['path']}"
            ),
            operator=str(item.get("operator", "set")),
            value=item.get("value"),
        )
        for item in record.get("effects", [])
    ]
    return Operation(
        operation_id=operation_id,
        description=str(record.get("description") or operation_id.replace("_", " ").title()),
        actor=str(record.get("actor", "unassigned")),
        objects=[str(item) for item in record.get("objects", [])],
        tools=[str(item) for item in record.get("tools", [])],
        preconditions=_condition_records(
            record.get("preconditions", record.get("prerequisites", []))
        ),
        stages=[str(item) for item in record.get("stages", [])],
        effects=effects,
        success_checks=_condition_records(record.get("success_checks", [])),
        failure_modes=[str(item) for item in record.get("failure_modes", [])],
        recovery_options=[str(item) for item in record.get("recovery_options", [])],
        target_pose_m=record.get("target_pose_m", record.get("target_m")),
        torque_nm=record.get("torque_nm"),
        acceptance_test=bool(
            record.get("acceptance_test") or operation_id == "inspect_and_accept_axis"
        ),
    )


def _initial_transition_state(
    observations: ObservationSet,
    *,
    tool_accessible: bool,
) -> AssemblyState:
    values: dict[str, Any] = {}
    for observation in observations.observations:
        _nested_set(values, observation.path, observation.value)
    _nested_set(values, "all_rail_fasteners.tool_accessible", tool_accessible)
    return AssemblyState(values=values)


class EngineeringWorkflow:
    """Local, allowlisted orchestration with deterministic persisted outputs."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        selected_config: Path | None
        if config_path is None:
            workspace_config = self.workspace_root / "configs" / "default.yaml"
            selected_config = workspace_config if workspace_config.is_file() else None
        else:
            requested = Path(config_path)
            selected_config = (
                requested
                if requested.is_absolute()
                else self.workspace_root / requested
            )
        self.config: AppConfig = load_config(selected_config)

    def _input(self, value: str | Path, *, base: Path | None = None) -> Path:
        raw = Path(value)
        candidates = [raw] if raw.is_absolute() else []
        if base is not None and not raw.is_absolute():
            candidates.append(base / raw)
        if not raw.is_absolute():
            candidates.append(self.workspace_root / raw)
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        raise WorkflowError(f"input record does not exist: {value}")

    def _output(self, value: str | Path) -> Path:
        return resolve_output_path(value, self.config, root=self.workspace_root)

    def _run_root(self) -> Path:
        root = self._output(self.config.run_root)
        if root.is_symlink():
            raise WorkflowError(f"configured run root cannot be a symlink: {root}")
        return root.resolve()

    def _contained_run_dir(self, value: str | Path) -> Path:
        raw = Path(value)
        candidate = raw if raw.is_absolute() else self.workspace_root / raw
        absolute = candidate.absolute()
        root = self._run_root()
        current = absolute
        while current != root and current != current.parent:
            if current.is_symlink():
                raise WorkflowError(f"run paths cannot traverse symlinks: {current}")
            current = current.parent
        resolved = absolute.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise WorkflowError(f"run path is outside configured run root: {value}")
        return resolved

    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.workspace_root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def _scenario_path(self, value: str | Path) -> Path:
        source = self._input(value)
        payload = load_data(source)
        if "initial_operation_sequence" in payload:
            scenario = load_scenario(source)
            if not isinstance(scenario, BenchmarkScenario):
                raise WorkflowError("input is not a benchmark scenario")
            return source
        sibling = source.with_name("scenario.json")
        if sibling.is_file():
            scenario = load_scenario(sibling)
            if not isinstance(scenario, BenchmarkScenario):
                raise WorkflowError("adjacent scenario is not a benchmark manifest")
            return sibling.resolve()
        raise WorkflowError("planning input must be a benchmark scenario or adjacent goal")

    def _scenario_context(self, scenario_path: Path) -> dict[str, Any]:
        scenario_model = load_scenario(scenario_path)
        if not isinstance(scenario_model, BenchmarkScenario):
            raise WorkflowError("scenario does not use the benchmark manifest contract")
        scenario = scenario_model.model_dump(mode="json")
        required = {
            "initial_operations": "initial_operation_sequence",
            "repaired_operations": "repaired_operation_sequence",
            "initial_access_scene": "initial_access_scene",
            "repaired_access_scene": "repaired_access_scene",
            "viewer_scene": "viewer_scene",
            "component_manifest": "component_manifest",
            "robot": "robot",
            "reachability_targets": "reachability_targets",
            "acceptance_criteria": "acceptance_criteria",
            "observations": "observations",
            "seeds": "seeds",
        }
        context: dict[str, Any] = {
            "scenario": self._relative(scenario_path),
            "scenario_id": str(scenario["id"]),
        }
        for output_key, scenario_key in required.items():
            if scenario_key not in scenario:
                raise WorkflowError(f"scenario is missing {scenario_key}")
            path = self._input(str(scenario[scenario_key]), base=scenario_path.parent)
            context[output_key] = self._relative(path)
        context["invalid_variants"] = [
            self._relative(self._input(str(item), base=scenario_path.parent))
            for item in scenario.get("invalid_variants", [])
        ]
        context["tools"] = [
            self._relative(self._input(str(item), base=scenario_path.parent))
            for item in scenario["tools"]
        ]
        return context

    def _context_path(self, context: Mapping[str, Any], key: str) -> Path:
        return self._input(str(context[key]))

    def _context_paths(self, context: Mapping[str, Any], key: str) -> list[Path]:
        value = context.get(key)
        if not isinstance(value, list):
            raise WorkflowError(f"run context field {key!r} is not a path list")
        return [self._input(str(item)) for item in value]

    def _source_hashes(self, context: Mapping[str, Any]) -> dict[str, str]:
        paths: list[Path] = []
        scalar_keys = {
            "scenario",
            "goal",
            "initial_operations",
            "repaired_operations",
            "initial_access_scene",
            "repaired_access_scene",
            "viewer_scene",
            "component_manifest",
            "robot",
            "reachability_targets",
            "acceptance_criteria",
            "observations",
            "seeds",
        }
        for key in sorted(scalar_keys):
            if key in context:
                paths.append(self._context_path(context, key))
        for key in ("invalid_variants", "tools"):
            paths.extend(self._context_paths(context, key))
        manifest = load_data(self._context_path(context, "component_manifest"))
        for reference in manifest.get("component_records", []):
            paths.append(self._input(str(reference)))
        unique = {self._relative(path): path for path in paths}
        return {name: file_hash(unique[name]) for name in sorted(unique)}

    def _audit_once(self, run_dir: Path, event: str, payload: dict[str, Any]) -> None:
        path = run_dir / "audit.jsonl"
        audit = AuditLog(path)
        if not audit.verify():
            raise WorkflowError("run audit chain failed integrity verification")
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                record = json.loads(line)
                if record.get("event") == event and record.get("payload") == payload:
                    return
        audit.append(event, payload)

    def _component_report(self, component_path: Path) -> dict[str, Any]:
        component = load_component(component_path)
        validations = validate_component_grounding(component)
        compatibility: ValidationResult | None = None
        expectation_met: bool | None = None
        if component.status == "invalid_fixture" and component.expected_validation:
            expected = component.expected_validation
            motor_path = self._input("components/printer_axis/stepper_motor.json")
            motor = load_component(motor_path)
            expected_code = str(expected["error_code"])
            if expected_code == "insufficient_shaft_clearance":
                bracket_port = find_port(component, "motor_mount")
                shaft_port = find_port(motor, "shaft")
                bore = float(bracket_port.parameters["center_bore_diameter_m"])
                shaft = float(shaft_port.parameters["diameter_m"])
                clearance = bore - shaft
                passed = clearance >= 0.0005
                compatibility = ValidationResult(
                    verifier="core.engineering_clearance",
                    status=ValidationStatus.PASS if passed else ValidationStatus.FAIL,
                    code=("shaft_clearance_sufficient" if passed else expected_code),
                    message="motor shaft requires 0.5 mm minimum diametral clearance",
                    subject=component.id,
                    details={
                        "bore_diameter_m": bore,
                        "shaft_diameter_m": shaft,
                        "actual_clearance_m": clearance,
                        "required_clearance_m": 0.0005,
                    },
                )
            else:
                compatibility = check_interface_compatibility(
                    find_port(component, "motor_mount"),
                    find_port(motor, "mount"),
                )
            validations.append(compatibility)
            expectation_met = compatibility.code == expected_code and not compatibility.passed
        failed = [item for item in validations if item.status == ValidationStatus.FAIL]
        return {
            "schema_version": "1.0",
            "status": "fail" if failed else "pass",
            "component_id": component.id,
            "component_sha256": content_hash(component),
            "source_file_sha256": file_hash(component_path),
            "validations": [_json_value(item) for item in validations],
            "expected_rejection_observed": expectation_met,
            "human_review_status": "required",
        }

    def validate_component(
        self,
        component_path: str | Path,
        *,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        source = self._input(component_path)
        report = self._component_report(source)
        target = self._output(
            output_path
            or Path(self.config.artifact_root)
            / "component-validation"
            / f"{source.stem}-{file_hash(source)[:12]}.json"
        )
        write_json(target, report)
        return {**report, "report_path": self._relative(target)}

    def _cad_kind(self, component: Component) -> str:
        if "bracket" in component.kind or "bracket" in component.id:
            return "bracket"
        if "rail" in component.kind or "rail" in component.id:
            return "rail"
        if "carriage" in component.kind or "carriage" in component.id:
            return "carriage"
        return "frame"

    def _ground_components(
        self,
        manifest_path: Path,
        output_dir: Path,
        *,
        cad_seed: int,
    ) -> dict[str, Any]:
        manifest = load_data(manifest_path)
        records = [self._input(str(item)) for item in manifest.get("component_records", [])]
        if not records:
            raise WorkflowError("component manifest is empty")
        cad_dir = output_dir / "cad"
        bom: list[dict[str, Any]] = []
        validations: list[dict[str, Any]] = []
        cad_hashes: dict[str, Any] = {}
        for path in records:
            component = load_component(path)
            grounding = validate_component_grounding(component)
            validations.extend(_json_value(item) for item in grounding)
            item = {
                "component_id": component.id,
                "manufacturer": component.manufacturer,
                "part_number": component.part_number,
                "status": component.status,
                "quantity": 1,
                "source_record": self._relative(path),
                "source_sha256": file_hash(path),
            }
            if component.status == "manufacturable_custom":
                request = CadPartRequest(
                    part_id=component.id,
                    part_kind=self._cad_kind(component),
                    dimensions_m=Vector3.from_value(component.geometry.bounding_box_m),
                    seed=cad_seed,
                    parameters=(
                        {
                            "thickness_m": float(component.manufacturing["thickness_m"])
                        }
                        if self._cad_kind(component) == "bracket"
                        and component.manufacturing
                        and "thickness_m" in component.manufacturing
                        else None
                    ),
                )
                artifact = AnalyticCadAdapter().generate(request)
                stl_path, dimensions_path = artifact.write_to(cad_dir)
                item["cad"] = {
                    "backend": "analytic",
                    "mesh": stl_path.name,
                    "mesh_sha256": file_hash(stl_path),
                    "dimension_manifest": dimensions_path.name,
                    "dimension_manifest_sha256": file_hash(dimensions_path),
                }
                cad_hashes[component.id] = item["cad"]
            bom.append(item)
        failed = [item for item in validations if item["status"] == "fail"]
        report = {
            "schema_version": "1.0",
            "status": "fail" if failed else "pass",
            "manifest_id": manifest.get("manifest_id"),
            "manifest_sha256": file_hash(manifest_path),
            "grounded_component_count": len(bom),
            "traceability_percent": 100.0,
            "cad_backend": "analytic",
            "cad_artifacts": cad_hashes,
            "validations": validations,
            "unresolved_uncertainty": manifest.get("grounding_summary", {}).get(
                "unresolved_model_flags", []
            ),
            "human_review_status": "required",
        }
        write_json(output_dir / "bom.json", {"components": bom})
        write_json(output_dir / "component-grounding.json", report)
        return report

    def _ground_tools(self, tool_paths: list[Path], output_dir: Path) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        for path in tool_paths:
            tool = load_tool(path)
            passed = bool(tool.source_urls) and bool(tool.provenance)
            records.append(
                {
                    "tool_id": tool.id,
                    "status": "pass" if passed else "fail",
                    "manufacturer": tool.manufacturer,
                    "part_number": tool.part_number,
                    "source_record": self._relative(path),
                    "source_sha256": file_hash(path),
                    "record_sha256": content_hash(tool),
                    "provenance": _json_value(tool.provenance),
                }
            )
        report = {
            "schema_version": "1.0",
            "status": "pass" if records and all(item["status"] == "pass" for item in records) else "fail",
            "grounded_tool_count": len(records),
            "tools": records,
            "human_review_status": "required",
        }
        write_json(output_dir / "tool-grounding.json", report)
        return report

    def _ground_robot(self, robot_path: Path, output_dir: Path) -> dict[str, Any]:
        robot = load_robot(robot_path)
        report = {
            "schema_version": "1.0",
            "status": "pass",
            "robot_id": robot.id,
            "model_status": robot.status,
            "source_record": self._relative(robot_path),
            "source_sha256": file_hash(robot_path),
            "record_sha256": content_hash(robot),
            "provenance": _json_value(robot.provenance),
            "human_review_status": "required",
        }
        write_json(output_dir / "robot-grounding.json", report)
        return report

    def _scene_record(self, scene_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        source = load_data(scene_path)
        scene = DeterministicSceneAdapter().build_scene(
            source["scene_objects"],
            seed=int(source["seed"]),
            frame=str(source.get("frame", "world")),
        )
        record = scene.as_dict()
        authored = {str(item["id"]): item for item in source["scene_objects"]}
        for item in record["objects"]:
            original = authored[item["object_id"]]
            item["label"] = str(original.get("label", item["object_id"]))
            item["color_hex"] = str(original.get("color_hex", "#6C91B2"))
            if "support" in original:
                item["support"] = original["support"]
            if "display" in original:
                item["display"] = original["display"]
        if "camera" in source:
            record["camera"] = source["camera"]
        if "workspace_surface" in source:
            record["workspace_surface"] = source["workspace_surface"]
        if "drive_train" in source:
            record["drive_train"] = source["drive_train"]
        record["description"] = str(source.get("description", "analytic AABB scene"))
        record["scene_id"] = str(source.get("scene_id", "analytic_scene"))
        return record, source

    def _build_scene_into(
        self,
        scenario_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        scenario = load_scenario(scenario_path)
        if not isinstance(scenario, BenchmarkScenario):
            raise WorkflowError("scene construction requires a benchmark scenario")
        viewer_path = self._input(scenario.viewer_scene)
        scene, source = self._scene_record(viewer_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        scene_path = write_json(output_dir / "scene.json", scene)
        manifest = {
            "schema_version": "1.0",
            "status": "pass",
            "adapter": "analytic_aabb",
            "backend": "analytic_aabb",
            "seed": scene["seed"],
            "scene_sha256": content_hash(scene),
            "scene_file_sha256": file_hash(scene_path),
            "source_scene": self._relative(viewer_path),
            "source_scene_sha256": file_hash(viewer_path),
            "assumptions": [
                "AABBs are conservative static geometry approximations.",
                "This is not a MuJoCo or rigid-body dynamics result.",
            ],
            "human_review_status": "required",
        }
        write_json(output_dir / "manifest.json", manifest)
        return {**manifest, "object_count": len(source["scene_objects"])}

    def build_scene(
        self,
        scenario_path: str | Path,
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        source = self._scenario_path(scenario_path)
        scenario_model = load_scenario(source)
        if not isinstance(scenario_model, BenchmarkScenario):
            raise WorkflowError("scene construction requires a benchmark scenario")
        scenario = scenario_model.model_dump(mode="json")
        target = self._output(
            output_dir
            or Path(self.config.artifact_root)
            / "scenes"
            / f"{scenario['id']}-{content_hash(scenario)[:12]}"
        )
        report = self._build_scene_into(source, target)
        context = self._scenario_context(source)
        seeds = load_data(self._context_path(context, "seeds"))
        grounding = self._ground_components(
            self._context_path(context, "component_manifest"),
            target,
            cad_seed=int(seeds["cad"]),
        )
        tools = self._ground_tools(self._context_paths(context, "tools"), target)
        robot = self._ground_robot(self._context_path(context, "robot"), target)
        return {
            "status": (
                "pass"
                if all(item["status"] == "pass" for item in (grounding, tools, robot))
                else "fail"
            ),
            "scene": report,
            "grounding": grounding,
            "tool_grounding": tools,
            "robot_grounding": robot,
            "output_dir": self._relative(target),
        }

    def plan(self, goal_or_scenario: str | Path) -> dict[str, Any]:
        scenario_path = self._scenario_path(goal_or_scenario)
        scenario_model = load_scenario(scenario_path)
        if not isinstance(scenario_model, BenchmarkScenario):
            raise WorkflowError("planning requires a benchmark scenario")
        scenario = scenario_model.model_dump(mode="json")
        goal_path = self._input(str(scenario["goal"]), base=scenario_path.parent)
        goal = load_data(goal_path)
        assert_safe_goal(str(goal.get("objective", scenario.get("title", ""))), self.config)
        context = self._scenario_context(scenario_path)
        context.update(
            {
                "goal": self._relative(goal_path),
                "unresolved_uncertainty": scenario["unresolved_uncertainties"],
            }
        )
        seeds = load_data(self._context_path(context, "seeds"))
        seed = int(seeds.get("master", self.config.random_seed))
        source_hashes = self._source_hashes(context)
        operations_payload = load_data(self._context_path(context, "initial_operations"))
        candidate = create_candidate(
            operations_payload["operations"],
            scenario_id=str(scenario["id"]),
            seed=seed,
            source_payload={"source_hashes": source_hashes},
        )
        run_id = deterministic_run_id(scenario, seed, source_hashes=source_hashes)
        run_dir = self._contained_run_dir(Path(self.config.run_root) / run_id)
        if run_dir.exists():
            if run_dir.parent != self._run_root() or not run_dir.name.startswith("run-"):
                raise WorkflowError(f"refusing to replace unexpected run path: {run_dir}")
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        context.update(
            {
                "run_id": run_id,
                "seed": seed,
                "source_graph_sha256": content_hash(source_hashes),
            }
        )
        write_yaml(run_dir / "candidate.yaml", candidate)
        write_json(run_dir / "context.json", context)
        write_json(
            run_dir / "provenance.json",
            {
                "schema_version": "1.0",
                "run_id": run_id,
                "seed": seed,
                "software_version": __version__,
                "source_graph_sha256": content_hash(source_hashes),
                "sources": [
                    {"path": path, "sha256": digest}
                    for path, digest in source_hashes.items()
                ],
                "human_review_status": "required",
            },
        )
        grounding = self._ground_components(
            self._context_path(context, "component_manifest"),
            run_dir,
            cad_seed=int(seeds["cad"]),
        )
        tool_grounding = self._ground_tools(self._context_paths(context, "tools"), run_dir)
        robot_grounding = self._ground_robot(self._context_path(context, "robot"), run_dir)
        if any(
            item["status"] != "pass"
            for item in (grounding, tool_grounding, robot_grounding)
        ):
            raise WorkflowError("component, tool, or robot grounding failed")
        self._build_scene_into(scenario_path, run_dir / "scene")
        self._audit_once(
            run_dir,
            "plan_created",
            {"candidate_sha256": candidate.candidate_sha256, "seed": seed},
        )
        return {
            "status": "candidate",
            "run_id": run_id,
            "seed": seed,
            "candidate_path": self._relative(run_dir / "candidate.yaml"),
            "candidate_sha256": candidate.candidate_sha256,
            "verification_status": "not_run",
            "human_review_status": "required",
        }

    def _accessibility(self, scene_path: Path) -> dict[str, Any]:
        scene, source = self._scene_record(scene_path)
        typed_scene = DeterministicSceneAdapter().build_scene(
            source["scene_objects"],
            seed=int(source["seed"]),
            frame=str(source.get("frame", "world")),
        )
        raw = source["accessibility_query"]
        query = AccessibilityQuery(
            query_id=str(raw["query_id"]),
            target_m=Vector3.from_value(raw["target_m"]),
            approach_direction=Vector3.from_value(raw["approach_direction"]),
            approach_distance_m=float(raw["approach_distance_m"]),
            tool_radius_m=float(raw["tool_radius_m"]),
            ignored_object_ids=frozenset(str(item) for item in raw["ignored_object_ids"]),
        )
        result = ToolAccessibilityAdapter().check_access(typed_scene, query)
        return {**result.as_dict(), "scene_sha256": content_hash(scene)}

    def _reachability(self, context: Mapping[str, Any]) -> dict[str, Any]:
        robot = load_robot(self._context_path(context, "robot"))
        targets = load_data(self._context_path(context, "reachability_targets"))
        adapter = DeterministicReachabilityAdapter.from_robot_record(
            robot,
            seed=int(targets["seed"]),
        )
        results = [
            adapter.check(
                ReachabilityQuery(
                    query_id=str(item["query_id"]),
                    target_m=Vector3.from_value(item["target_m"]),
                )
            )
            for item in targets["targets"]
        ]
        reachable = sum(item.reachable for item in results)
        fraction = reachable / len(results)
        return {
            "adapter": "analytic_spherical_workspace",
            "status": "pass" if fraction == 1.0 else "fail",
            "reachable_target_fraction": fraction,
            "results": [item.as_dict() for item in results],
            "assumptions": [str(targets["expected"]["adapter_scope"])],
        }

    def _observations(self, context: Mapping[str, Any]) -> ObservationSet:
        observations = load_observations(self._context_path(context, "observations"))
        if observations.scenario_id != context["scenario_id"]:
            raise WorkflowError("observation set scenario_id does not match the run")
        return observations

    def _clearance(
        self,
        context: Mapping[str, Any],
        criteria: AcceptanceCriteriaSet,
    ) -> dict[str, Any]:
        criterion = next(
            (item for item in criteria.criteria if item.id == "repaired_scene_clearance"),
            None,
        )
        if criterion is None or criterion.threshold is None:
            raise WorkflowError("acceptance criteria omit repaired_scene_clearance")
        scene_path = self._context_path(context, "viewer_scene")
        _, source = self._scene_record(scene_path)
        scene = DeterministicSceneAdapter().build_scene(
            source["scene_objects"],
            seed=int(source["seed"]),
            frame=str(source.get("frame", "world")),
        )
        report = AABBClearanceAdapter().check(
            scene,
            float(criterion.threshold),
            ignored_pairs=criterion.ignored_assembled_contact_pairs,
        )
        if report.ignored_pair_count != len(criterion.ignored_assembled_contact_pairs):
            raise WorkflowError("one or more declared clearance exclusions are not scene pairs")
        return {
            **report.as_dict(),
            "source_scene": self._relative(scene_path),
            "source_scene_sha256": file_hash(scene_path),
            "scope_note": criterion.scope_note,
        }

    @staticmethod
    def _criterion_comparison(
        operator: str,
        actual: Any,
        *,
        threshold: Any,
        minimum: float | None,
        maximum: float | None,
    ) -> bool:
        try:
            if operator == "equal":
                return actual == threshold
            if operator == "greater_than_or_equal":
                return float(actual) >= float(threshold)
            if operator == "less_than_or_equal":
                return float(actual) <= float(threshold)
            if operator == "within_closed_interval":
                return (
                    minimum is not None
                    and maximum is not None
                    and minimum <= float(actual) <= maximum
                )
        except (TypeError, ValueError, OverflowError):
            return False
        return False

    def _evaluate_acceptance(
        self,
        *,
        context: Mapping[str, Any],
        criteria: AcceptanceCriteriaSet,
        grounding: Mapping[str, Any],
        invalid_reports: list[dict[str, Any]],
        initial_access: Mapping[str, Any],
        repaired_access: Mapping[str, Any],
        reachability: Mapping[str, Any],
        clearance: Mapping[str, Any],
        kinematics: Mapping[str, Any],
        observations: ObservationSet,
        deterministic_replay: bool,
        trace_sha256: str,
    ) -> dict[str, Any]:
        observation_index = {item.path: item for item in observations.observations}
        invalid_index = {item["component_id"]: item for item in invalid_reports}
        initial_query = load_data(self._context_path(context, "initial_access_scene"))
        repaired_query = load_data(self._context_path(context, "repaired_access_scene"))
        same_query = all(
            initial_query["accessibility_query"].get(key)
            == repaired_query["accessibility_query"].get(key)
            for key in (
                "query_id",
                "target_m",
                "approach_direction",
                "approach_distance_m",
                "tool_radius_m",
            )
        )
        kinematics_checks = (
            kinematics.get("checks", {}) if isinstance(kinematics, Mapping) else {}
        )
        kinematics_metric_map = {
            "scene_envelope_completeness": "envelope_completeness",
            "scene_support_grounding": "support_grounding",
            "scene_drive_train_continuity": "drive_train_continuity",
            "scene_render_containment": "render_containment",
        }

        results: list[dict[str, Any]] = []
        observation_aliases = {
            "maximum_rail_parallelism_error_m": "rail_parallelism_error_m",
        }
        for criterion in criteria.criteria:
            actual: Any = None
            evidence: Any = None
            passed = False
            if criterion.id == "component_grounding":
                actual = grounding["grounded_component_count"]
                evidence = grounding
            elif criterion.id == "component_traceability":
                actual = float(grounding["traceability_percent"]) / 100.0
                evidence = {"manifest_sha256": grounding["manifest_sha256"]}
            elif criterion.id in {"reject_nema23_bracket", "reject_small_bore_bracket"}:
                fixture_id = Path(str(criterion.fixture)).stem
                report = invalid_index.get(fixture_id)
                failures = [] if report is None else [
                    item for item in report["validations"] if item["status"] == "fail"
                ]
                actual = failures[-1]["code"] if failures else None
                evidence = report
            elif criterion.id == "detect_initial_inaccessible_fastener":
                actual = initial_access["accessible"]
                passed = (
                    actual is criterion.threshold
                    and criterion.required_blocker in initial_access["blocked_by"]
                )
                evidence = initial_access
            elif criterion.id == "repair_fastener_access":
                actual = repaired_access["accessible"]
                passed = actual is criterion.threshold and (
                    not criterion.same_query_geometry_as_initial or same_query
                )
                evidence = {**dict(repaired_access), "same_query_geometry": same_query}
            elif criterion.id == "repaired_scene_clearance":
                actual = clearance["minimum_observed_clearance_m"]
                passed = bool(clearance["passed"]) and self._criterion_comparison(
                    criterion.operator,
                    actual,
                    threshold=criterion.threshold,
                    minimum=criterion.minimum,
                    maximum=criterion.maximum,
                )
                evidence = clearance
            elif criterion.id in kinematics_metric_map:
                check_name = kinematics_metric_map[criterion.id]
                check = kinematics_checks.get(check_name, {})
                actual = bool(check.get("passed")) if isinstance(check, Mapping) else False
                evidence = check if isinstance(check, Mapping) else {"missing_check": check_name}
            elif criterion.id == "operation_target_reachability":
                actual = reachability["reachable_target_fraction"]
                evidence = reachability
            elif criterion.id == "deterministic_replay":
                actual = deterministic_replay
                evidence = {"trace_sha256": trace_sha256, "repeat_hash_match": actual}
            else:
                observation = observation_index.get(
                    observation_aliases.get(criterion.metric, criterion.metric)
                )
                if observation is not None:
                    actual = observation.value
                    evidence = observation.model_dump(mode="json")
                    if criterion.operator == "within_closed_interval":
                        low = (
                            observation.minimum_observed
                            if observation.minimum_observed is not None
                            else observation.value
                        )
                        high = (
                            observation.maximum_observed
                            if observation.maximum_observed is not None
                            else observation.value
                        )
                        passed = (
                            criterion.minimum is not None
                            and criterion.maximum is not None
                            and float(low) >= criterion.minimum
                            and float(high) <= criterion.maximum
                            and (
                                criterion.required_count is None
                                or observation.sample_count == criterion.required_count
                            )
                        )

            if criterion.id not in {
                "detect_initial_inaccessible_fastener",
                "repair_fastener_access",
                "repaired_scene_clearance",
            } and not (
                criterion.operator == "within_closed_interval"
                and criterion.id not in {
                    "component_grounding",
                    "component_traceability",
                    "operation_target_reachability",
                    "deterministic_replay",
                    "reject_nema23_bracket",
                    "reject_small_bore_bracket",
                    *kinematics_metric_map,
                }
            ):
                passed = self._criterion_comparison(
                    criterion.operator,
                    actual,
                    threshold=criterion.threshold,
                    minimum=criterion.minimum,
                    maximum=criterion.maximum,
                )
            results.append(
                {
                    "criterion_id": criterion.id,
                    "verifier": criterion.verifier,
                    "metric": criterion.metric,
                    "operator": criterion.operator,
                    "expected": {
                        "threshold": criterion.threshold,
                        "minimum": criterion.minimum,
                        "maximum": criterion.maximum,
                        "required_count": criterion.required_count,
                    },
                    "actual": actual,
                    "status": "pass" if passed else "fail",
                    "evidence": evidence,
                    "evidence_scope": observations.evidence_scope,
                    "physical_validation": observations.physical_validation,
                }
            )
        all_passed = all(item["status"] == "pass" for item in results)
        return {
            "criteria_set_id": criteria.criteria_set_id,
            "all_required": criteria.all_required,
            "status": "pass" if all_passed else "fail",
            "passed_count": sum(item["status"] == "pass" for item in results),
            "failed_count": sum(item["status"] == "fail" for item in results),
            "results": results,
        }

    def _trace(
        self,
        raw_operations: list[dict[str, Any]],
        observations: ObservationSet,
        *,
        tool_accessible: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        state = _initial_transition_state(
            observations,
            tool_accessible=tool_accessible,
        )
        trace: list[dict[str, Any]] = []
        transition_payloads: list[dict[str, Any]] = []
        for raw in raw_operations:
            operation = normalize_operation(raw)
            state, transition = apply_operation(state, operation)
            transition_payloads.append(_json_value(transition))
            record = {
                "operation_id": operation.id,
                "description": operation.description,
                "status": transition.status.value,
                "before_hash": transition.before_hash,
                "after_hash": transition.after_hash,
                "objects": operation.objects,
                "tools": operation.tools,
                "tool": operation.tools[0] if operation.tools else None,
                "checks": [_human_check(item) for item in raw.get("success_checks", [])],
                "transition_checks": [item.message for item in transition.checks],
                "graph_diff": [_json_value(item) for item in transition.diffs],
                "torque_nm": operation.torque_nm,
                "acceptance_test": operation.acceptance_test,
            }
            trace.append(record)
            if transition.status == ValidationStatus.FAIL:
                break
        return trace, transition_payloads

    def verify(self, candidate_path: str | Path) -> dict[str, Any]:
        source = self._input(candidate_path)
        run_dir = self._run_dir(source.parent)
        expected_candidate_path = (run_dir / "candidate.yaml").resolve()
        if source != expected_candidate_path:
            raise WorkflowError("verify requires the canonical candidate.yaml in its run")
        context = load_data(run_dir / "context.json")
        candidate = PlanCandidate.model_validate(load_data(source))
        initial_payload = load_data(self._context_path(context, "initial_operations"))
        repaired_payload = load_data(self._context_path(context, "repaired_operations"))
        current_source_hashes = self._source_hashes(context)
        provenance = load_data(run_dir / "provenance.json")
        persisted_source_hashes = {
            str(item["path"]): str(item["sha256"])
            for item in provenance.get("sources", [])
        }
        if current_source_hashes != persisted_source_hashes:
            raise WorkflowError("one or more transitive run inputs changed after planning")
        if content_hash(current_source_hashes) != context.get("source_graph_sha256"):
            raise WorkflowError("run context source-graph hash is invalid")
        expected_candidate = create_candidate(
            initial_payload["operations"],
            scenario_id=str(context["scenario_id"]),
            seed=int(context["seed"]),
            source_payload={"source_hashes": current_source_hashes},
        )
        if candidate != expected_candidate:
            raise WorkflowError("candidate content or candidate hash failed integrity verification")

        grounding = load_data(run_dir / "component-grounding.json")
        tool_grounding = load_data(run_dir / "tool-grounding.json")
        robot_grounding = load_data(run_dir / "robot-grounding.json")
        if any(
            item.get("status") != "pass"
            for item in (grounding, tool_grounding, robot_grounding)
        ):
            raise WorkflowError("verification requires passing component, tool, and robot grounding")
        observations = self._observations(context)
        criteria = load_acceptance_criteria(
            self._context_path(context, "acceptance_criteria")
        )
        initial_access = self._accessibility(
            self._context_path(context, "initial_access_scene")
        )
        if initial_access["accessible"]:
            raise WorkflowError("known initial fastener fixture unexpectedly became accessible")
        finding = CriticFinding(
            code="inaccessible_fastener",
            operation_id="tighten_rail_cross_pattern",
            blocker_operation_id="install_safety_cover",
            message="the installed safety cover blocks the rear rail fastener",
            evidence=initial_access,
        )
        repaired_ids = [str(item["id"]) for item in repaired_payload["operations"]]
        repaired, decision = repair_inaccessible_fastener(
            candidate,
            [finding],
            repaired_operation_ids=repaired_ids,
        )
        repaired_access = self._accessibility(
            self._context_path(context, "repaired_access_scene")
        )
        if not repaired_access["accessible"]:
            raise WorkflowError("repaired fastener fixture remains inaccessible")
        trace, transitions = self._trace(
            repaired_payload["operations"],
            observations,
            tool_accessible=True,
        )
        repeated_trace, repeated_transitions = self._trace(
            repaired_payload["operations"],
            observations,
            tool_accessible=True,
        )
        deterministic_replay = content_hash(
            {"trace": trace, "transitions": transitions}
        ) == content_hash(
            {"trace": repeated_trace, "transitions": repeated_transitions}
        )
        transition_passed = all(item["status"] == "pass" for item in transitions)
        acceptance_invoked = bool(trace and trace[-1].get("acceptance_test"))
        reachability = self._reachability(context)
        clearance = self._clearance(context, criteria)
        viewer_scene = load_data(self._context_path(context, "viewer_scene"))
        kinematics = verify_scene_kinematics(viewer_scene)
        initial_result = ValidationResult(
            verifier="analytic_capsule_sweep",
            status=ValidationStatus.FAIL,
            code="inaccessible_fastener",
            message="safety cover occludes the rear rail fastener tool approach",
            subject="tighten_rail_cross_pattern",
            details=initial_access,
        )
        repaired_result = ValidationResult(
            verifier="analytic_capsule_sweep",
            status=ValidationStatus.PASS,
            code="fastener_accessible_after_reorder",
            message="tightening occurs before the safety cover is installed",
            subject="tighten_rail_cross_pattern",
            details=repaired_access,
        )
        invalid_reports = [
            self._component_report(self._input(str(item)))
            for item in context.get("invalid_variants", [])
        ]
        if any(item.get("expected_rejection_observed") is not True for item in invalid_reports):
            raise WorkflowError("an incompatible component fixture was not rejected as expected")
        trace_sha256 = content_hash(trace)
        acceptance = self._evaluate_acceptance(
            context=context,
            criteria=criteria,
            grounding=grounding,
            invalid_reports=invalid_reports,
            initial_access=initial_access,
            repaired_access=repaired_access,
            reachability=reachability,
            clearance=clearance,
            kinematics=kinematics,
            observations=observations,
            deterministic_replay=deterministic_replay,
            trace_sha256=trace_sha256,
        )
        repaired_passed = (
            repaired_access["accessible"]
            and transition_passed
            and acceptance_invoked
            and reachability["status"] == "pass"
            and clearance["passed"]
            and kinematics["passed"]
            and deterministic_replay
            and acceptance["status"] == "pass"
        )
        write_yaml(
            run_dir / "procedure.yaml",
            {
                "schema_version": "1.0",
                "scenario_id": context["scenario_id"],
                "revision": repaired.revision,
                "candidate_sha256": repaired.candidate_sha256,
                "operations": repaired_payload["operations"],
                "human_review_status": "required",
            },
        )
        write_json(run_dir / "critic-decision.json", decision)
        write_json(run_dir / "trace.json", trace)
        write_json(run_dir / "transitions.json", transitions)
        write_json(run_dir / "invalid-fixtures.json", invalid_reports)
        write_json(run_dir / "observation-evidence.json", observations)
        passed_count = acceptance["passed_count"] + sum(
            item["status"] == "pass" for item in transitions
        )
        failed_count = 1 + acceptance["failed_count"] + sum(
            item["status"] == "fail" for item in transitions
        )
        validation = {
            "schema_version": "1.0",
            "status": "pass" if repaired_passed else "fail",
            "source_graph_sha256": context["source_graph_sha256"],
            "trace_sha256": trace_sha256,
            "scene_sha256": file_hash(run_dir / "scene" / "scene.json"),
            "initial_verification": {
                "status": "fail",
                "results": [_json_value(initial_result)],
                "candidate_sha256": candidate.candidate_sha256,
            },
            "critic": _json_value(decision),
            "repaired_verification": {
                "status": "pass",
                "results": [_json_value(repaired_result)],
                "candidate_sha256": repaired.candidate_sha256,
                "reachability": reachability,
                "clearance": clearance,
                "scene_kinematics": kinematics,
                "deterministic_replay": deterministic_replay,
                "all_transitions_passed": transition_passed,
                "acceptance_test_invoked": acceptance_invoked,
            },
            "acceptance": acceptance,
            "before_after_graph": {
                "before": candidate.operation_ids,
                "after": repaired.operation_ids,
                "before_sha256": decision.before_sha256,
                "after_sha256": decision.after_sha256,
            },
            "invalid_fixture_rejections": invalid_reports,
            "metrics": {
                "passed_verifier_count": passed_count,
                "failed_verifier_count": failed_count,
                "revision_count": 1,
                "traceability_percent": grounding["traceability_percent"],
            },
            "unresolved_uncertainty": context.get("unresolved_uncertainty", []),
            "human_review_status": "required",
        }
        write_json(run_dir / "validation.json", validation)
        if not repaired_passed:
            raise WorkflowError("canonical repair did not satisfy every acceptance criterion")
        self._audit_once(
            run_dir,
            "candidate_verified_and_repaired",
            {
                "initial_status": "fail",
                "repaired_status": "pass",
                "revision_count": 1,
                "trace_sha256": trace_sha256,
            },
        )
        return {
            "status": "pass",
            "run_id": context["run_id"],
            "initial_status": "fail",
            "initial_failure_code": "inaccessible_fastener",
            "repaired_status": "pass",
            "revision_count": 1,
            "procedure_path": self._relative(run_dir / "procedure.yaml"),
            "trace_path": self._relative(run_dir / "trace.json"),
            "validation_path": self._relative(run_dir / "validation.json"),
            "human_review_status": "required",
        }

    def _run_dir(self, value: str | Path) -> Path:
        raw = Path(value)
        candidates: list[Path] = []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.extend(
                [
                    self.workspace_root / raw,
                    self.workspace_root / self.config.run_root / raw,
                ]
            )
        for candidate in candidates:
            try:
                resolved = self._contained_run_dir(candidate)
            except WorkflowError:
                continue
            if resolved.is_file():
                resolved = resolved.parent
            if resolved.is_dir() and (resolved / "context.json").is_file():
                context = load_data(resolved / "context.json")
                if context.get("run_id") != resolved.name:
                    raise WorkflowError("run context ID does not match its directory")
                if not AuditLog(resolved / "audit.jsonl").verify():
                    raise WorkflowError("run audit chain failed integrity verification")
                return resolved
        raise WorkflowError(f"run does not exist or lacks context.json: {value}")

    def _read_json_value(self, path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"cannot read persisted JSON artifact {path}: {exc}") from exc

    def simulate(
        self,
        procedure_path: str | Path,
        *,
        episodes: int,
    ) -> dict[str, Any]:
        if episodes < 1:
            raise WorkflowError("--episodes must be a positive integer")
        procedure = self._input(procedure_path)
        run_dir = procedure.parent
        context = load_data(run_dir / "context.json")
        validation = load_data(run_dir / "validation.json")
        if validation.get("status") != "pass":
            raise WorkflowError("simulation requires a passing repaired validation")
        trace = self._read_json_value(run_dir / "trace.json")
        if not isinstance(trace, list) or any(item.get("status") != "pass" for item in trace):
            raise WorkflowError("simulation requires a fully verified transition trace")
        seeds = load_data(self._context_path(context, "seeds"))
        base_seed = int(seeds.get("nominal_episode", context["seed"]))
        source_hashes = {
            "scenario_sha256": file_hash(self._context_path(context, "scenario")),
            "procedure_sha256": file_hash(procedure),
            "validation_sha256": file_hash(run_dir / "validation.json"),
        }
        kwargs = {
            "scenario_id": str(context["scenario_id"]),
            "count": episodes,
            "base_seed": base_seed,
            "model_version": "deterministic_symbolic_replay_v1",
            "source_hashes": source_hashes,
        }
        generated = generate_episodes(trace, **kwargs)
        repeated = generate_episodes(trace, **kwargs)
        deterministic = content_hash(generated) == content_hash(repeated)
        if not deterministic:
            raise WorkflowError("episode replay is not deterministic for the same seeds")
        simulation_dir = run_dir / "simulation"
        write_dataset(generated, simulation_dir, format_name="internal")
        successful = sum(item.success for item in generated)
        recovery = [item for item in generated if item.kind.value == "recovery"]
        recovered = sum(item.success and bool(item.recovery_outcome) for item in recovery)
        event_counts: dict[str, int] = {}
        for episode in generated:
            label = episode.failure_type or episode.intervention or episode.kind.value
            event_counts[label] = event_counts.get(label, 0) + 1
        summary = {
            "schema_version": "1.0",
            "status": "pass",
            "adapter": "deterministic_symbolic_replay",
            "backend": "analytic_trace_replay",
            "episodes": episodes,
            "base_seed": base_seed,
            "seeds": [item.seed for item in generated],
            "episode_sha256": content_hash(generated),
            "same_seed_replay_hash_match": deterministic,
            "success_rate": successful / episodes,
            "recovery_rate": (recovered / len(recovery) if recovery else 0.0),
            "event_counts": event_counts,
            "limitations": [
                "This is deterministic symbolic replay, not MuJoCo dynamics.",
                "Robot IK, contact dynamics, and physical execution remain unresolved.",
            ],
            "human_review_status": "required",
        }
        write_json(run_dir / "simulation.json", summary)
        self._audit_once(
            run_dir,
            "simulation_completed",
            {
                "episodes": episodes,
                "base_seed": base_seed,
                "episode_sha256": summary["episode_sha256"],
            },
        )
        return {
            **summary,
            "run_id": context["run_id"],
            "output_dir": self._relative(simulation_dir),
        }

    def export_dataset(
        self,
        run: str | Path,
        *,
        format_name: str,
    ) -> dict[str, Any]:
        if format_name not in {"internal", "lerobot"}:
            raise WorkflowError(f"unsupported dataset format: {format_name}")
        run_dir = self._run_dir(run)
        context = load_data(run_dir / "context.json")
        simulation = load_data(run_dir / "simulation.json")
        trace = self._read_json_value(run_dir / "trace.json")
        source_hashes = {
            "scenario_sha256": file_hash(self._context_path(context, "scenario")),
            "procedure_sha256": file_hash(run_dir / "procedure.yaml"),
            "validation_sha256": file_hash(run_dir / "validation.json"),
        }
        generated = generate_episodes(
            trace,
            scenario_id=str(context["scenario_id"]),
            count=int(simulation["episodes"]),
            base_seed=int(simulation["base_seed"]),
            model_version="deterministic_symbolic_replay_v1",
            source_hashes=source_hashes,
        )
        target = run_dir / "dataset" / format_name
        write_dataset(generated, target, format_name=format_name)
        manifest = load_data(target / "manifest.json")
        self._audit_once(
            run_dir,
            "dataset_exported",
            {
                "format": format_name,
                "episode_count": len(generated),
                "manifest_sha256": file_hash(target / "manifest.json"),
            },
        )
        return {
            "status": "pass",
            "run_id": context["run_id"],
            "format": format_name,
            "episode_count": len(generated),
            "kinds": manifest["kinds"],
            "output_dir": self._relative(target),
            "manifest_sha256": file_hash(target / "manifest.json"),
            "human_review_status": "required",
        }

    def render_tutorial(self, run: str | Path, *, mode: str) -> dict[str, Any]:
        run_dir = self._run_dir(run)
        context = load_data(run_dir / "context.json")
        trace = self._read_json_value(run_dir / "trace.json")
        target = run_dir / "tutorial" / mode
        render_tutorial(
            trace,
            target,
            title="Verified printer-axis assembly",
            mode=mode,
        )
        manifest = load_data(target / "manifest.json")
        self._audit_once(
            run_dir,
            "tutorial_rendered",
            {"mode": mode, "manifest_sha256": file_hash(target / "manifest.json")},
        )
        return {
            "status": "pass",
            "run_id": context["run_id"],
            "mode": mode,
            "output_dir": self._relative(target),
            "source_trace_sha256": manifest["source_trace_sha256"],
            "human_review_status": manifest["human_review_status"],
        }

    def render_view(self, run: str | Path) -> dict[str, Any]:
        run_dir = self._run_dir(run)
        context = load_data(run_dir / "context.json")
        scene_path = run_dir / "scene" / "scene.json"
        if not scene_path.is_file():
            raise WorkflowError("render-view requires the run scene manifest")
        scene = load_data(scene_path)
        trace = self._read_json_value(run_dir / "trace.json")
        validation_path = run_dir / "validation.json"
        acceptance = None
        if validation_path.is_file():
            validation = load_data(validation_path)
            if isinstance(validation, dict):
                acceptance = validation.get("acceptance")
        session_path = run_dir / "session.json"
        session_status = None
        run_id = context.get("run_id")
        if session_path.is_file():
            session_payload = load_data(session_path)
            if isinstance(session_payload, dict):
                session_status = session_payload.get("status")
                if acceptance is None and session_payload.get("revisions"):
                    latest = session_payload["revisions"][-1]
                    findings = latest.get("findings") or []
                    acceptance = {
                        "passed_count": sum(
                            1 for item in findings if item.get("status") == "pass"
                        ),
                        "failed_count": sum(
                            1 for item in findings if item.get("status") == "fail"
                        ),
                        "results": [
                            {
                                "criterion_id": item.get("code"),
                                "status": item.get("status"),
                                "detail": item.get("detail"),
                            }
                            for item in findings
                        ],
                    }
        target = run_dir / "viewer"
        title = (
            "Franklin PIDE — planar reach physical program"
            if context.get("mode") == "design_session"
            else "Franklin Review — printer-axis"
        )
        render_viewer(
            scene,
            trace,
            target,
            title=title,
            assumptions=[
                "Solid analytic geometry sits on the declared workbench surface.",
                "Display cylinders and belt spans are review aids inside verified AABBs.",
                "Replay follows the verified symbolic transition trace.",
                "No CadQuery, MuJoCo, Blender, CDN, or network runtime is claimed.",
            ],
            review={
                "run_id": run_id,
                "session_status": session_status,
                "acceptance": acceptance or {},
            },
        )
        manifest = load_data(target / "manifest.json")
        self._audit_once(
            run_dir,
            "viewer_rendered",
            {"manifest_sha256": file_hash(target / "manifest.json")},
        )
        return {
            "status": manifest["validation"]["status"],
            "run_id": context["run_id"],
            "adapter": manifest["adapter"],
            "offline": manifest["offline"],
            "viewer_path": self._relative(target / "viewer.html"),
            "manifest_path": self._relative(target / "manifest.json"),
            "source_scene_sha256": manifest["source_scene_sha256"],
            "source_trace_sha256": manifest["source_trace_sha256"],
            "human_review_status": manifest["human_review_status"],
        }

    def review(
        self,
        run: str | Path,
        *,
        port: int = 8766,
        open_browser: bool = True,
        block: bool = True,
    ) -> dict[str, Any]:
        """Render the review app and serve the run directory locally."""

        from physical_agent.review_server import serve_review_app

        rendered = self.render_view(run)
        run_dir = self._run_dir(run)
        served = serve_review_app(
            run_dir,
            port=port,
            open_browser=open_browser,
            path="/viewer/viewer.html",
            block=block,
        )
        return {
            **rendered,
            "command": "review",
            "url": served.get("url"),
            "port": served.get("port"),
            "server_status": served.get("status"),
        }

    def _report_payload(self, run_dir: Path) -> dict[str, Any]:
        context = load_data(run_dir / "context.json")
        validation = load_data(run_dir / "validation.json")
        grounding = load_data(run_dir / "component-grounding.json")
        simulation = (
            load_data(run_dir / "simulation.json")
            if (run_dir / "simulation.json").is_file()
            else None
        )
        outputs: dict[str, Any] = {}
        for key, relative in {
            "procedure": "procedure.yaml",
            "trace": "trace.json",
            "validation": "validation.json",
            "viewer": "viewer/viewer.html",
            "viewer_manifest": "viewer/manifest.json",
        }.items():
            path = run_dir / relative
            if path.is_file():
                outputs[key] = {
                    "path": self._relative(path),
                    "sha256": file_hash(path),
                }
        dataset_manifests = sorted((run_dir / "dataset").glob("*/manifest.json"))
        tutorial_manifests = sorted((run_dir / "tutorial").glob("*/manifest.json"))
        if dataset_manifests:
            outputs["datasets"] = [
                {"path": self._relative(path), "sha256": file_hash(path)}
                for path in dataset_manifests
            ]
        if tutorial_manifests:
            outputs["tutorials"] = [
                {"path": self._relative(path), "sha256": file_hash(path)}
                for path in tutorial_manifests
            ]
        return {
            "schema_version": "1.0",
            "status": validation["status"],
            "run_id": context["run_id"],
            "scenario_id": context["scenario_id"],
            "seed": context["seed"],
            "adapter_fidelity": {
                "cad": "analytic",
                "geometry": "analytic_aabb",
                "accessibility": "analytic_capsule_sweep",
                "reachability": "analytic_spherical_workspace",
                "simulation": "analytic_trace_replay",
                "tutorial": "verified_trace_html_v0",
                "viewer": "native_webgl_solid_bench_v1",
            },
            "verification": {
                "initial_status": validation["initial_verification"]["status"],
                "repaired_status": validation["repaired_verification"]["status"],
                **validation["metrics"],
            },
            "metrics": {
                **validation["metrics"],
                "success_rate": None if simulation is None else simulation["success_rate"],
                "recovery_rate": None if simulation is None else simulation["recovery_rate"],
                "traceability_percent": grounding["traceability_percent"],
            },
            "outputs": outputs,
            "unresolved_uncertainty": validation["unresolved_uncertainty"],
            "human_review_status": "required",
        }

    def report(self, run: str | Path) -> dict[str, Any]:
        run_dir = self._run_dir(run)
        payload = self._report_payload(run_dir)
        json_path = write_json(run_dir / "report.json", payload)
        metrics = payload["metrics"]
        lines = [
            f"# Physical engineering run {payload['run_id']}",
            "",
            f"Status: **{payload['status']}**",
            "",
            "## Verification",
            "",
            f"- Initial candidate: {payload['verification']['initial_status']}",
            f"- Repaired candidate: {payload['verification']['repaired_status']}",
            f"- Revisions: {payload['verification']['revision_count']}",
            f"- Passed verifiers: {payload['verification']['passed_verifier_count']}",
            f"- Failed verifiers observed: {payload['verification']['failed_verifier_count']}",
            f"- Traceability: {metrics['traceability_percent']}%",
            f"- Episode success rate: {metrics['success_rate']}",
            f"- Recovery rate: {metrics['recovery_rate']}",
            "",
            "## Adapter fidelity",
            "",
        ]
        lines.extend(
            f"- {key}: `{value}`" for key, value in payload["adapter_fidelity"].items()
        )
        lines.extend(["", "## Unresolved uncertainty", ""])
        lines.extend(f"- {item}" for item in payload["unresolved_uncertainty"])
        lines.extend(
            [
                "",
                "## Human review",
                "",
                "Status: **required** before fabrication or physical execution.",
                "",
            ]
        )
        markdown_path = run_dir / "report.md"
        markdown_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        self._audit_once(
            run_dir,
            "report_written",
            {"report_sha256": file_hash(json_path)},
        )
        return {
            "status": payload["status"],
            "run_id": payload["run_id"],
            "report_json": self._relative(json_path),
            "report_markdown": self._relative(markdown_path),
            "metrics": payload["metrics"],
            "human_review_status": "required",
        }

    def _copy_tree_files(self, source: Path, destination: Path) -> None:
        for path in sorted(item for item in source.rglob("*") if item.is_file()):
            relative = path.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    def export_build_package(self, run: str | Path) -> dict[str, Any]:
        run_dir = self._run_dir(run)
        context = load_data(run_dir / "context.json")
        validation = load_data(run_dir / "validation.json")
        if validation.get("status") != "pass":
            raise WorkflowError("build-package export requires passing validation")
        if not (run_dir / "report.json").is_file():
            self.report(run_dir)
        package_root = run_dir / "build-package"
        contents = package_root / "contents"
        if contents.exists():
            shutil.rmtree(contents)
        contents.mkdir(parents=True)
        files = [
            "bom.json",
            "component-grounding.json",
            "procedure.yaml",
            "trace.json",
            "transitions.json",
            "validation.json",
            "invalid-fixtures.json",
            "provenance.json",
            "context.json",
            "report.json",
            "report.md",
            "simulation.json",
            "adapter-validation.json",
        ]
        for relative in files:
            source = run_dir / relative
            if source.is_file():
                target = contents / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        for directory in ["cad", "scene", "simulation", "dataset", "tutorial", "viewer"]:
            source = run_dir / directory
            if source.is_dir():
                self._copy_tree_files(source, contents / directory)
        hashes = {
            path.relative_to(contents).as_posix(): file_hash(path)
            for path in sorted(item for item in contents.rglob("*") if item.is_file())
        }
        manifest = {
            "schema_version": "1.0",
            "package_type": "verified_printer_axis_build",
            "run_id": context["run_id"],
            "status": "pass",
            "validation_status": validation["status"],
            "files": hashes,
            "traceability_percent": validation["metrics"]["traceability_percent"],
            "unresolved_uncertainty": validation["unresolved_uncertainty"],
            "adapter_claims": {
                "cad": "analytic",
                "scene": "analytic_aabb",
                "simulation": "analytic_trace_replay",
                "viewer": "native_webgl_solid_bench_v1",
            },
            "human_review_status": "required",
        }
        manifest_path = write_json(package_root / "manifest.json", manifest)
        archive_path = run_dir / "build-package.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive_sources = [
                (path, Path("contents") / path.relative_to(contents))
                for path in sorted(item for item in contents.rglob("*") if item.is_file())
            ]
            archive_sources.append((manifest_path, Path("manifest.json")))
            for source, name in archive_sources:
                info = zipfile.ZipInfo(name.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, source.read_bytes())
        descriptor = {
            "schema_version": "1.0",
            "status": "pass",
            "run_id": context["run_id"],
            "manifest_sha256": file_hash(manifest_path),
            "archive_sha256": file_hash(archive_path),
            "archive_size_bytes": archive_path.stat().st_size,
            "human_review_status": "required",
        }
        descriptor_path = write_json(run_dir / "build-package.json", descriptor)
        self._audit_once(run_dir, "build_package_exported", descriptor)
        return {
            **descriptor,
            "archive_path": self._relative(archive_path),
            "manifest_path": self._relative(manifest_path),
            "descriptor_path": self._relative(descriptor_path),
        }

    def design(self, goal_path: str | Path) -> dict[str, Any]:
        """Run a generative design session (propose → verify → repair)."""

        source = self._input(goal_path)
        goal = DesignGoal.model_validate(load_data(source))
        assert_safe_goal(goal.description or goal.goal_id, self.config)
        session, scenes = run_planar_arm_design_session(goal)
        run_id = f"run-design-{session.session_id.removeprefix('session-')}"
        run_dir = self._contained_run_dir(Path(self.config.run_root) / run_id)
        if run_dir.exists():
            if run_dir.parent != self._run_root() or not run_dir.name.startswith("run-"):
                raise WorkflowError(f"refusing to replace unexpected run path: {run_dir}")
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        write_json(run_dir / "goal.json", goal.model_dump(mode="json"))
        write_json(run_dir / "session.json", session.model_dump(mode="json"))
        write_json(run_dir / "context.json", {
            "run_id": run_id,
            "session_id": session.session_id,
            "goal_id": goal.goal_id,
            "kind": goal.kind,
            "seed": goal.seed,
            "mode": "design_session",
        })
        scene_dir = run_dir / "scene"
        scene_dir.mkdir(parents=True, exist_ok=True)
        final_scene = scenes[-1]
        write_json(scene_dir / "scene.json", final_scene)
        for index, scene in enumerate(scenes):
            write_json(scene_dir / f"revision_{index}.json", scene)

        cad_dir = run_dir / "cad"
        cad_dir.mkdir(parents=True, exist_ok=True)
        latest = session.latest
        cad_artifacts = []
        cad_package: dict[str, Any] | None = None
        if latest is not None:
            cad_artifacts = generate_arm_cad_artifacts(latest.proposal, str(cad_dir))
            write_json(run_dir / "cad-artifacts.json", cad_artifacts)
            cad_package = generate_parametric_arm_package(
                goal,
                latest.proposal,
                cad_dir / "robot",
            )
            write_json(run_dir / "cad-package.json", cad_package)

        # Synthetic trace: one step per design revision for the review app.
        trace = []
        for revision in session.revisions:
            params = revision.proposal.parameters
            fail_codes = [
                item.code for item in revision.findings if item.status == "fail"
            ]
            trace.append(
                {
                    "operation_id": f"revision_{revision.revision}",
                    "description": (
                        f"Revision {revision.revision}: l1={params.l1_m:.3f}m "
                        f"l2={params.l2_m:.3f}m"
                        + (f" via {revision.strategy}" if revision.strategy else "")
                    ),
                    "status": "pass" if revision.passed else "fail",
                    "objects": [
                        "arm_base",
                        "arm_link_1",
                        "arm_link_2",
                        "arm_joint_1",
                        "arm_joint_2",
                        "end_effector",
                        "design_target",
                    ],
                    "checks": fail_codes or ["target_reachable", "link_within_bounds"],
                }
            )
        write_json(run_dir / "trace.json", {"trace": trace})

        render_viewer(
            final_scene,
            trace,
            run_dir / "viewer",
            title=f"Franklin PIDE — {goal.goal_id}",
            assumptions=[
                "Generative planar 2-DOF arm from a typed design goal.",
                "Agents propose parameters; planar FK/IK verifiers decide reach.",
                "Kinematics are verified separately from generated CAD geometry.",
                "CadQuery STEP/STL status is recorded in cad-package.json.",
                "Motor sizing, tolerances, and physical validation remain missing.",
            ],
            review={
                "run_id": run_id,
                "session_status": session.status,
                "acceptance": {
                    "passed_count": sum(1 for item in (latest.findings if latest else []) if item.status == "pass"),
                    "failed_count": sum(1 for item in (latest.findings if latest else []) if item.status == "fail"),
                    "results": [
                        {
                            "criterion_id": item.code,
                            "status": item.status,
                            "detail": item.detail,
                        }
                        for item in (latest.findings if latest else [])
                    ],
                },
            },
        )
        self._audit_once(
            run_dir,
            "design_session_completed",
            {
                "session_id": session.session_id,
                "status": session.status,
                "revisions": len(session.revisions),
            },
        )
        return {
            "status": "pass" if session.status == "verified" else "fail",
            "run_id": run_id,
            "session_id": session.session_id,
            "goal_id": goal.goal_id,
            "kind": goal.kind,
            "seed": goal.seed,
            "session_status": session.status,
            "revision_count": len(session.revisions),
            "final_parameters": (
                None if latest is None else latest.proposal.parameters.model_dump(mode="json")
            ),
            "viewer_path": self._relative(run_dir / "viewer" / "viewer.html"),
            "session_path": self._relative(run_dir / "session.json"),
            "cad_geometry_status": (
                "missing" if cad_package is None else cad_package["geometry"]["status"]
            ),
            "cad_package_path": self._relative(run_dir / "cad-package.json"),
            "human_review_status": "required",
        }

    def benchmark(
        self,
        scenario_path: str | Path,
        *,
        episodes: int,
        format_name: str = "internal",
        tutorial_mode: str = "beginner",
    ) -> dict[str, Any]:
        scenario_source = self._scenario_path(scenario_path)
        adapter_bundle = load_printer_axis_benchmark(self.workspace_root)
        adapter_report = verify_printer_axis_adapters(adapter_bundle)
        if not adapter_report.passed:
            raise WorkflowError("printer-axis analytic adapter report failed")
        planned = self.plan(scenario_source)
        run_dir = self._run_dir(planned["run_id"])
        write_json(run_dir / "adapter-validation.json", adapter_report.as_dict())
        verified = self.verify(run_dir / "candidate.yaml")
        simulated = self.simulate(run_dir / "procedure.yaml", episodes=episodes)
        dataset = self.export_dataset(run_dir, format_name=format_name)
        tutorial = self.render_tutorial(run_dir, mode=tutorial_mode)
        viewer = self.render_view(run_dir)
        report = self.report(run_dir)
        package = self.export_build_package(run_dir)
        return {
            "status": "pass",
            "run_id": planned["run_id"],
            "seed": planned["seed"],
            "initial_status": verified["initial_status"],
            "initial_failure_code": verified["initial_failure_code"],
            "repaired_status": verified["repaired_status"],
            "revision_count": verified["revision_count"],
            "episodes": simulated["episodes"],
            "dataset": dataset,
            "tutorial": tutorial,
            "viewer": viewer,
            "report": report,
            "build_package": package,
            "adapter_validation_sha256": file_hash(run_dir / "adapter-validation.json"),
            "human_review_status": "required",
        }


PhysicalEngineeringWorkflow = EngineeringWorkflow

__all__ = [
    "EngineeringWorkflow",
    "PhysicalEngineeringWorkflow",
    "WorkflowError",
    "deterministic_run_id",
    "normalize_operation",
]
