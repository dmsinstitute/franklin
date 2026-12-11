"""Backend-neutral CAD, geometry, physics, and motion adapters."""

from .cad import (
    AnalyticCadAdapter,
    CadAdapter,
    CadArtifact,
    CadBackendUnavailable,
    CadPartRequest,
    CadQueryAdapter,
    ImportedCadGeometry,
    select_cad_adapter,
    standard_part_request,
)
from .fixtures import (
    PrinterAxisAdapterReport,
    PrinterAxisBenchmark,
    load_printer_axis_benchmark,
    verify_printer_axis_adapters,
)
from .geometry import (
    AABBClearanceAdapter,
    DeterministicSceneAdapter,
    ToolAccessibilityAdapter,
)
from .kinematics import (
    check_drive_train_continuity,
    check_envelope_completeness,
    check_render_containment,
    check_support_grounding,
    verify_scene_kinematics,
)
from .motion import DeterministicReachabilityAdapter
from .physics import DeterministicPhysicsAdapter, StaticSceneResult
from .registry import (
    AdapterCapability,
    adapter_registry_report,
    get_adapter_capability,
    list_adapter_capabilities,
    register_adapter_capability,
)
from .types import (
    AccessibilityQuery,
    AccessibilityResult,
    AxisAlignedBoundingBox,
    ClearanceFinding,
    ClearanceReport,
    ReachabilityQuery,
    ReachabilityResult,
    RobotWorkspace,
    SceneManifest,
    SceneObject,
    Vector3,
)

__all__ = [
    "AABBClearanceAdapter",
    "AccessibilityQuery",
    "AccessibilityResult",
    "AnalyticCadAdapter",
    "AxisAlignedBoundingBox",
    "CadAdapter",
    "CadArtifact",
    "CadBackendUnavailable",
    "CadPartRequest",
    "CadQueryAdapter",
    "ClearanceFinding",
    "ClearanceReport",
    "DeterministicPhysicsAdapter",
    "DeterministicReachabilityAdapter",
    "DeterministicSceneAdapter",
    "ImportedCadGeometry",
    "PrinterAxisAdapterReport",
    "PrinterAxisBenchmark",
    "ReachabilityQuery",
    "ReachabilityResult",
    "RobotWorkspace",
    "SceneManifest",
    "SceneObject",
    "StaticSceneResult",
    "ToolAccessibilityAdapter",
    "Vector3",
    "AdapterCapability",
    "adapter_registry_report",
    "check_drive_train_continuity",
    "check_envelope_completeness",
    "check_render_containment",
    "check_support_grounding",
    "get_adapter_capability",
    "list_adapter_capabilities",
    "load_printer_axis_benchmark",
    "register_adapter_capability",
    "select_cad_adapter",
    "standard_part_request",
    "verify_printer_axis_adapters",
    "verify_scene_kinematics",
]
