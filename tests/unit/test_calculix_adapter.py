"""CalculiX must agree with a case whose answer is known before it may gate.

A structural solver is the easiest thing in this repository to be confidently
wrong about. A shader that fails to compile is loud; a transposed index, a
wrong element ordering or a unit slip in an FE deck is silent, plausible, and
feeds ``fab_ready``. So the adapter is pinned to a cantilever whose deflection
has a closed form, and the test fails if the solve drifts from theory — not if
it merely runs.

Skipped rather than failed where ``ccx`` is absent: the binding is real, the
binary is an install, and a missing solver is not a regression.
"""

from __future__ import annotations

import pytest

from physical_agent.adapters.calculix_deck import (
    CalculiXError,
    calculix_available,
    hex20_box,
    solve_member,
)

pytestmark = pytest.mark.skipif(
    not calculix_available(), reason="ccx is not on PATH"
)

#: Euler-Bernoulli cantilever: a slender member, so shear is a small correction.
LENGTH_M, WIDTH_M, DEPTH_M = 0.300, 0.020, 0.020
MODULUS_PA = 210e9
TIP_LOAD_N = 200.0


def closed_form_tip_deflection_m() -> float:
    second_moment = WIDTH_M * DEPTH_M ** 3 / 12.0
    return TIP_LOAD_N * LENGTH_M ** 3 / (3.0 * MODULUS_PA * second_moment)


def test_the_mesh_is_a_closed_structured_lattice() -> None:
    nodes, elements = hex20_box((0.3, 0.02, 0.02), (3, 1, 1))
    assert len(elements) == 3
    # A 20-node brick, and neighbouring elements must share their faces rather
    # than each carrying a private copy of the nodes between them.
    assert all(len(connectivity) == 20 for connectivity in elements.values())
    shared = set(elements[1]) & set(elements[2])
    assert len(shared) == 8, "adjacent bricks must share a whole quadratic face"


def test_deflection_matches_beam_theory() -> None:
    """The number, not merely the run."""

    result = solve_member(
        (LENGTH_M, WIDTH_M, DEPTH_M),
        divisions=(12, 2, 2),
        youngs_modulus_pa=MODULUS_PA,
        tip_load_n=(0.0, 0.0, -TIP_LOAD_N),
    )
    expected = closed_form_tip_deflection_m()
    assert result["tip_deflection_m"] == pytest.approx(expected, rel=0.03)
    assert result["element_type"] == "C3D20R"
    assert result["evidence"] == "computed"
    assert result["physical_validation"] is False


def test_refining_the_mesh_moves_toward_the_closed_form() -> None:
    """Convergence is what separates a solver from a coincidence.

    One mesh agreeing could be luck or a cancelling pair of errors. A coarse
    mesh that is clearly stiff or soft and a fine mesh that is closer is the
    signature of an FE solution actually converging.
    """

    expected = closed_form_tip_deflection_m()
    coarse = solve_member(
        (LENGTH_M, WIDTH_M, DEPTH_M), divisions=(3, 1, 1),
        youngs_modulus_pa=MODULUS_PA, tip_load_n=(0.0, 0.0, -TIP_LOAD_N),
    )["tip_deflection_m"]
    fine = solve_member(
        (LENGTH_M, WIDTH_M, DEPTH_M), divisions=(16, 2, 2),
        youngs_modulus_pa=MODULUS_PA, tip_load_n=(0.0, 0.0, -TIP_LOAD_N),
    )["tip_deflection_m"]
    assert abs(fine - expected) < abs(coarse - expected)


def test_a_restrained_face_larger_than_one_line_still_solves() -> None:
    """CalculiX caps entries at sixteen per physical line.

    Writing a restrained node set on a single line works on the coarsest mesh
    and fails on every useful one — and the solver reports the *joined* line,
    which reads like an element-connectivity fault and sends you looking in the
    wrong place entirely.
    """

    result = solve_member(
        (LENGTH_M, WIDTH_M, DEPTH_M), divisions=(6, 3, 3),
        youngs_modulus_pa=MODULUS_PA, tip_load_n=(0.0, 0.0, -TIP_LOAD_N),
    )
    assert result["tip_deflection_m"] > 0.0


def test_a_degenerate_member_is_refused() -> None:
    with pytest.raises(CalculiXError):
        solve_member((0.3, 0.0, 0.02))


def test_the_registry_reports_the_binding() -> None:
    from physical_agent.adapters.registry import list_adapter_capabilities

    entry = next(
        item for item in list_adapter_capabilities()
        if item["id"] == "calculix_structural"
    )
    assert entry["status"] == "partial"
    assert entry["fidelity"] == "computed"
    # Never, whatever the solver says.
    assert entry["physical_validation"] is False


# --- arbitrary geometry: gmsh OpenCASCADE tets ------------------------- #

import math  # noqa: E402

from physical_agent.adapters.calculix_deck import (  # noqa: E402
    gmsh_available,
    solve_part,
)
from physical_agent.hardware.solids import Solid  # noqa: E402

DENSITY_KG_M3 = 7850.0

needs_gmsh = pytest.mark.skipif(
    not gmsh_available(), reason="gmsh is not on PATH"
)


def _beam_solid() -> Solid:
    beam = Solid(shape="box", size_m=(LENGTH_M, WIDTH_M, DEPTH_M),
                 material="carbon steel")
    beam.transform.position_m = (LENGTH_M / 2.0, 0.0, 0.0)
    return beam


@needs_gmsh
def test_tet_mesh_matches_beam_theory() -> None:
    """The tet path is the one that can mesh a real part, so it must agree too.

    This also pins the node ordering. gmsh and CalculiX disagree about the last
    two mid-side nodes of a quadratic tet, and getting it wrong produced
    "nonpositive jacobian determinant" on every element — a loud failure, but
    only because there was something to check against.
    """

    result = solve_part(
        [_beam_solid()], characteristic_length_m=0.006,
        youngs_modulus_pa=MODULUS_PA, poisson_ratio=0.30,
        load_n=(0.0, 0.0, -TIP_LOAD_N),
    )
    assert result["element_type"] == "C3D10"
    assert result["boundary"] == "exact_occ_boolean"
    assert result["tip_deflection_m"] == pytest.approx(
        closed_form_tip_deflection_m(), rel=0.03
    )


@needs_gmsh
def test_first_bending_mode_matches_theory() -> None:
    """Modal is the humanoid-specific check: a limb mode near the control
    bandwidth is a failure no static deflection test can see."""

    second_moment = WIDTH_M * DEPTH_M ** 3 / 12.0
    area = WIDTH_M * DEPTH_M
    expected = (1.87510 ** 2 / (2 * math.pi)) * math.sqrt(
        MODULUS_PA * second_moment / (DENSITY_KG_M3 * area * LENGTH_M ** 4)
    )
    result = solve_part(
        [_beam_solid()], characteristic_length_m=0.006,
        youngs_modulus_pa=MODULUS_PA, poisson_ratio=0.30,
        density_kg_m3=DENSITY_KG_M3, modes=4,
    )
    frequencies = result["natural_frequencies_hz"]
    assert frequencies, "a frequency step must return eigenfrequencies"
    assert frequencies[0] == pytest.approx(expected, rel=0.05)
    # A square section bends identically in both planes, so the first two
    # modes are a degenerate pair. If they are not, the mesh or the restraint
    # has broken the symmetry.
    assert frequencies[1] == pytest.approx(frequencies[0], rel=0.02)


@needs_gmsh
def test_a_bore_is_a_real_hole_not_a_staircase() -> None:
    """The reason for meshing through OpenCASCADE rather than voxels.

    A bored beam must be measurably less stiff than a solid one. A voxelised
    boundary can only approximate the bore, which is why the existing solid-FEA
    path is documented as estimated and this one is not.
    """

    bore = Solid(shape="cylinder", radius_m=0.006, height_m=0.06,
                 material="carbon steel", operation="cut")
    bore.transform.position_m = (LENGTH_M / 2.0, 0.0, 0.0)
    bore.transform.rotation_euler_xyz_rad = (math.pi / 2.0, 0.0, 0.0)

    solid = solve_part([_beam_solid()], characteristic_length_m=0.005,
                       youngs_modulus_pa=MODULUS_PA,
                       load_n=(0.0, 0.0, -TIP_LOAD_N))
    bored = solve_part([_beam_solid(), bore], characteristic_length_m=0.005,
                       youngs_modulus_pa=MODULUS_PA,
                       load_n=(0.0, 0.0, -TIP_LOAD_N))
    assert bored["tip_deflection_m"] > solid["tip_deflection_m"]
