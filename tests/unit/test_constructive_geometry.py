"""Holes that are holes: subtractive primitives, in mass and in the kernel.

The claim under test is that a ``cut`` primitive removes material *everywhere
it matters* — from the mass integral, from the B-rep body, and from the
volume accounting — and that it does not quietly change anything it should not,
namely the collision proxy and the digest of designs that have no cuts in them.
"""

from __future__ import annotations

import math

import pytest

from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.massprops import (
    compute_mass_properties,
    part_mass_properties,
    union_volume_m3,
)
from physical_agent.hardware.solids import Solid, Transform


def _plate_with_bore(bore_radius_m: float = 0.02) -> list[Solid]:
    return [
        Solid(shape="box", size_m=(0.1, 0.1, 0.02), material="6061-T6 aluminium"),
        Solid(
            shape="cylinder",
            radius_m=bore_radius_m,
            height_m=0.1,
            material="6061-T6 aluminium",
            operation="cut",
        ),
    ]


def test_a_cut_removes_the_volume_it_should() -> None:
    solids = _plate_with_bore()
    expected = 0.1 * 0.1 * 0.02 - math.pi * 0.02**2 * 0.02
    measured = union_volume_m3(solids, samples=200_000)
    assert measured == pytest.approx(expected, rel=0.01)


def test_mass_properties_weigh_the_part_that_is_left() -> None:
    """The bored plate is lighter than the stock it came from, by the bore."""

    stock = compute_mass_properties(
        _plate_with_bore()[:1], fallback_material="6061-T6 aluminium", samples=100_000
    )
    bored = compute_mass_properties(
        _plate_with_bore(), fallback_material="6061-T6 aluminium", samples=100_000
    )
    assert bored.mass_kg < stock.mass_kg
    removed = math.pi * 0.02**2 * 0.02 * 2700.0
    assert stock.mass_kg - bored.mass_kg == pytest.approx(removed, rel=0.03)


def test_a_later_add_refills_an_earlier_cut() -> None:
    """Primitives apply in order, so a plug put back is material again."""

    solids = [
        *_plate_with_bore(),
        Solid(
            shape="cylinder",
            radius_m=0.02,
            height_m=0.02,
            material="carbon steel",
        ),
    ]
    filled = union_volume_m3(solids, samples=200_000)
    assert filled == pytest.approx(0.1 * 0.1 * 0.02, rel=0.01)


def test_the_collision_proxy_stays_conservative() -> None:
    """A void is left filled in the proxy: it over-reports, never under."""

    part = CatalogPart(
        id="p", name="p", category="custom", standard="t",
        material="6061-T6 aluminium", solids=_plate_with_bore(),
    )
    assert part.has_subtractive_geometry
    proxy_volume = part.collision_mesh().volume_m3()
    assert proxy_volume == pytest.approx(0.1 * 0.1 * 0.02, rel=0.02)
    assert part.estimated_mass_kg() < proxy_volume * 2700.0


def test_a_part_made_only_of_cuts_is_refused() -> None:
    with pytest.raises(ValueError, match="only of cuts"):
        union_volume_m3([_plate_with_bore()[1]])


def test_an_additive_default_does_not_appear_in_the_serialisation() -> None:
    """Digest stability: a new field with a default must not move old hashes."""

    plain = Solid(shape="box", size_m=(1.0, 1.0, 1.0))
    assert "operation" not in plain.model_dump(mode="json")
    cut = Solid(shape="box", size_m=(1.0, 1.0, 1.0), operation="cut")
    assert cut.model_dump(mode="json")["operation"] == "cut"
    assert Solid.model_validate(cut.model_dump(mode="json")).subtractive


class TestKernelBooleans:
    """Real OpenCascade booleans, where a kernel is available."""

    @pytest.fixture(autouse=True)
    def _require_kernel(self) -> None:
        pytest.importorskip("cadquery")

    def test_the_kernel_volume_matches_the_sampler(self) -> None:
        from physical_agent.hardware.constructive import build_constructive_body

        mesh, report = build_constructive_body(_plate_with_bore())
        assert report.built and mesh is not None
        assert report.volume_m3 == pytest.approx(
            union_volume_m3(_plate_with_bore(), samples=400_000), rel=0.01
        )

    def test_every_primitive_places_where_the_proxy_says_it_does(self) -> None:
        """The kernel body and the proxy mesh must agree on where a shape is.

        A mismatch here is the failure that produces a part which weighs right
        and machines wrong — the wedge was extruded down the -Y normal of its
        own workplane and landed a full width off.
        """

        from physical_agent.hardware.constructive import _primitive
        from physical_agent.hardware.features import _load_cadquery

        cq = _load_cadquery()
        shapes = [
            Solid(shape="box", size_m=(0.05, 0.04, 0.03)),
            Solid(shape="wedge", size_m=(0.05, 0.04, 0.03)),
            Solid(shape="cylinder", radius_m=0.02, height_m=0.04),
            Solid(shape="tube", radius_m=0.02, inner_radius_m=0.01, height_m=0.03),
            Solid(shape="cone", radius_m=0.02, height_m=0.04),
            Solid(shape="sphere", radius_m=0.02),
        ]
        for solid in shapes:
            box = _primitive(cq, solid).val().BoundingBox()
            kernel = (
                (box.xmin / 1000, box.ymin / 1000, box.zmin / 1000),
                (box.xmax / 1000, box.ymax / 1000, box.zmax / 1000),
            )
            proxy = solid.mesh().bounds()
            for axis in range(3):
                assert kernel[0][axis] == pytest.approx(
                    proxy[0][axis], abs=5e-4
                ), f"{solid.shape} low bound on axis {axis}"
                assert kernel[1][axis] == pytest.approx(
                    proxy[1][axis], abs=5e-4
                ), f"{solid.shape} high bound on axis {axis}"

    def test_a_cut_that_misses_is_reported_as_having_changed_nothing(self) -> None:
        """Known failure: a hole in the wrong frame must be visible, not silent."""

        from physical_agent.hardware.constructive import build_constructive_body

        solids = [
            Solid(shape="box", size_m=(0.1, 0.1, 0.02), material="6061-T6 aluminium"),
            Solid(
                shape="cylinder", radius_m=0.005, height_m=0.05,
                transform=Transform(position_m=(0.5, 0.0, 0.0)),
                material="6061-T6 aluminium", operation="cut",
            ),
        ]
        _mesh, report = build_constructive_body(solids)
        assert report.built
        ineffective = report.as_dict()["ineffective_steps"]
        assert ineffective == [1], report.steps

    def test_a_leading_cut_is_refused(self) -> None:
        from physical_agent.hardware.constructive import build_constructive_body

        _mesh, report = build_constructive_body(
            [
                Solid(shape="cylinder", radius_m=0.01, height_m=0.05, operation="cut"),
                Solid(shape="box", size_m=(0.1, 0.1, 0.02)),
            ]
        )
        assert not report.built
        assert "nothing to remove material from" in report.failure


def test_declared_mass_wins_and_says_so() -> None:
    """The worst failure mode: reporting geometry mass over the author's own."""

    part = CatalogPart(
        id="p", name="p", category="custom", standard="t",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.2, 0.2, 0.2), material="6061-T6 aluminium")],
        mass_kg=13.8,
    )
    properties = part_mass_properties(part, samples=20_000)
    assert properties.mass_kg == 13.8
    assert properties.mass_status == "declared"
    # The estimate it displaced is kept, so the disagreement stays visible.
    assert properties.geometry_mass_kg == pytest.approx(0.2**3 * 2700.0, rel=0.02)
    assert properties.mass_disagreement > 0.1
    assert any("differs from" in note for note in properties.notes)


def test_a_declared_mass_rescales_the_inertia_with_it() -> None:
    """A tensor consistent with a mass nobody is using is worse than useless."""

    solids = [Solid(shape="box", size_m=(0.2, 0.2, 0.2), material="6061-T6 aluminium")]
    estimated = part_mass_properties(
        CatalogPart(
            id="p", name="p", category="custom", standard="t",
            material="6061-T6 aluminium", solids=solids,
        ),
        samples=20_000,
    )
    declared = part_mass_properties(
        CatalogPart(
            id="p", name="p", category="custom", standard="t",
            material="6061-T6 aluminium", solids=solids, mass_kg=10.0,
        ),
        samples=20_000,
    )
    ratio = 10.0 / estimated.mass_kg
    assert declared.inertia_kg_m2[0][0] == pytest.approx(
        estimated.inertia_kg_m2[0][0] * ratio, rel=1e-6
    )
    assert declared.inertia_status == "scaled_from_declared_mass"


def test_an_authored_inertia_tensor_is_used_verbatim() -> None:
    tensor = [[0.011, 0.0, 0.0], [0.0, 0.022, 0.0], [0.0, 0.0, 0.031]]
    part = CatalogPart(
        id="p", name="p", category="custom", standard="t",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.2, 0.2, 0.2), material="6061-T6 aluminium")],
        mass_kg=5.0,
        parameters={"inertia_kg_m2": tensor, "inertia_status": "measured"},
    )
    properties = part_mass_properties(part, samples=20_000)
    assert properties.inertia_kg_m2 == tensor
    assert properties.inertia_status == "measured"


def test_a_material_with_no_density_is_missing_not_guessed() -> None:
    part = CatalogPart(
        id="p", name="p", category="custom", standard="t",
        material="unobtainium",
        solids=[Solid(shape="box", size_m=(0.1, 0.1, 0.1), material="unobtainium")],
    )
    assert part.estimated_mass_kg() is None
    properties = part_mass_properties(part, samples=20_000)
    assert properties.mass_status == "missing"
    assert any("placeholder" in note for note in properties.notes)
