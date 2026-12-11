"""Structural solver adapter → hashed evidence → honesty/fab gates."""

from __future__ import annotations

from physical_agent.adapters.registry import get_adapter_capability
from physical_agent.adapters.structural_fea import (
    list_structural_backends,
    run_structural_fea,
)
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.structural import evaluate_structural_honesty


def _block_assembly() -> Assembly:
    """A chunky aluminium block for voxel FEA (not a slender beam)."""

    assembly = Assembly(id="block", name="fea block", free_standing=True)
    # Catalogue panel is a centered box: ±width/2 along x.
    assembly.add(
        "block",
        build(
            "panel",
            width_m=0.08,
            depth_m=0.04,
            thickness_m=0.04,
            material="6061-T6 aluminium",
            part_id="fea_block",
        ),
    )
    return assembly


def test_backends_list_and_calculix_honesty() -> None:
    backends = {item["id"]: item for item in list_structural_backends()}
    assert backends["analytic"]["status"] == "wired"
    assert backends["fea_solid"]["status"] == "wired"
    assert backends["fea_solid"]["bag_status"] == "estimated"
    # CalculiX stays missing when ccx is absent — never invented.
    assert backends["calculix"]["status"] in {"missing", "wired"}
    if backends["calculix"]["status"] == "missing":
        assert backends["calculix"]["available"] is False

    cap = get_adapter_capability("franklin_solid_fea")
    assert cap is not None
    assert cap.status == "wired"
    assert cap.physical_validation is False


def test_estimated_fea_without_hash_is_known_failure() -> None:
    assembly = build_sample("chair")
    assembly.parameter_records["structural_fea"] = {
        "status": "estimated",
        "passed": True,
        "backend": "fea_solid",
        "detail": "unhashed claim",
    }
    report = evaluate_structural_honesty(assembly)
    assert report.passed is False
    assert any(cause.startswith("fea_hash_missing:") for cause in report.causes)


def test_fea_solid_stamps_estimated_bag_and_closes_gate() -> None:
    assembly = _block_assembly()
    voxel = 0.01
    # Centered 80×40×40 mm box: fix −x face, load +x face.
    result = run_structural_fea(
        assembly,
        backend="fea_solid",
        instance_id="block",
        voxel_m=voxel,
        fixed=[
            {
                "id": "root",
                "minimum_m": [-0.05, -0.05, -0.05],
                "maximum_m": [-0.04 + voxel * 0.5, 0.05, 0.05],
            }
        ],
        loads=[{"region": "tip", "force_n": [0.0, 0.0, -50.0]}],
        regions=[
            {
                "id": "tip",
                "minimum_m": [0.04 - voxel * 0.5, -0.05, -0.05],
                "maximum_m": [0.05, 0.05, 0.05],
            }
        ],
        safety_factor=1.5,
        attach=True,
        applied_load_kg=5.0,
    )
    assert result["backend"] == "fea_solid"
    assert result["attached"] is True
    assert result["fidelity"] == "estimated"
    assert result["physical_validation"] is False
    bag = assembly.parameter_records["structural_fea"]
    assert bag["status"] == "estimated"
    assert bag["content_sha256"]
    assert bag["backend"] == "fea_solid"
    # Light load on a chunky block should pass utilisation.
    assert result["ok"] is True

    honesty = evaluate_structural_honesty(assembly)
    assert honesty.passed is True
    assert honesty.capability_status == "estimated"
    assert honesty.physical_validation is False

    fab = evaluate_fabrication_readiness(
        assembly, contract=FabReadyContract(gates=["structural_closed"])
    )
    assert fab.fab_ready is True
    assert fab.gates[0].evidence["capability_status"] == "estimated"


def test_calculix_skips_without_inventing() -> None:
    assembly = _block_assembly()
    result = run_structural_fea(assembly, backend="calculix", attach=True)
    assert result["ok"] is False
    assert result.get("skipped") is True
    assert "structural_fea" not in assembly.parameter_records or not result.get(
        "attached"
    )
    assert result["physical_validation"] is False
    causes = result.get("causes") or []
    assert causes
    assert any(
        c
        in {
            "calculix_ccx_not_on_path",
            "calculix_adapter_not_bound",
            # The deck is bound now, so a third refusal exists and it is the
            # one this call hits: no instance was named, and the deck meshes
            # rectangular members only. Approximating an arbitrary solid by its
            # bounding box would return a stiffness for a part the design does
            # not contain, which is the inventing this test exists to forbid.
            "calculix_deck_supports_prismatic_members_only",
        }
        for c in causes
    )
    # Whatever the reason, a skip must carry no solver numbers.
    assert "solver" not in result


def test_analytic_backend_does_not_stamp_fea_bag() -> None:
    assembly = build_sample("chair")
    result = run_structural_fea(assembly, backend="analytic")
    assert result["backend"] == "analytic"
    assert result["attached"] is False
    assert "honesty" in result
