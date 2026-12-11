"""Parts with real shape, and what that fixes downstream.

The claim is not that B-rep geometry looks better. It is that every number
computed from a part was previously computed from an approximation of it, and
the tests here are the arithmetic showing the difference.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("cadquery")

from physical_agent.hardware.catalogue import BEARINGS, build
from physical_agent.hardware.machined import bored_bearing, machined_link
from physical_agent.hardware.massprops import part_mass_properties

pytestmark = pytest.mark.slow


def _annulus(spec: dict[str, float]) -> float:
    return math.pi * (
        (spec["outer"] / 2.0) ** 2 - (spec["bore"] / 2.0) ** 2
    ) * spec["width"]


@pytest.mark.parametrize("designation", sorted(BEARINGS))
def test_a_bored_bearing_weighs_the_ring_not_the_puck(designation: str) -> None:
    """The primitive version is three tubes that tessellate to a disc."""

    spec = BEARINGS[designation]
    measured = part_mass_properties(bored_bearing(designation))

    # Exact to the polygonal approximation of the circle, not to a sample count.
    assert measured.volume_m3 == pytest.approx(_annulus(spec), rel=2e-3)
    assert measured.sample_count == 0, "a closed B-rep must use the closed form"
    assert measured.relative_standard_error == 0.0


def test_the_bored_bearing_is_much_closer_than_the_primitive() -> None:
    designation = "6001-2RS"
    truth = _annulus(BEARINGS[designation])
    brep = part_mass_properties(bored_bearing(designation)).volume_m3
    primitive = part_mass_properties(
        build("ball_bearing", designation=designation)
    ).volume_m3

    brep_error = abs(brep / truth - 1.0)
    primitive_error = abs(primitive / truth - 1.0)
    assert primitive_error > 0.05, "the primitive really is that far out"
    assert brep_error < primitive_error / 20.0, (
        f"B-rep {brep_error:.4%} vs primitive {primitive_error:.4%}"
    )


def test_a_link_puts_its_pivots_where_the_bores_are() -> None:
    """A box has no bore, so a joint lands at a face centre and the link
    pivots about its own middle. That is the defect this removes."""

    length = 0.200
    link = machined_link(length, bore_m=0.008, width_m=0.030, thickness_m=0.010)
    ports = {port.id: port for port in link.ports}

    # The pivots are what this test is about. Faces were added later so a
    # bearing housing can be bolted flat to a link; they do not change where
    # the bores are, which is the claim being checked.
    assert {"pivot_a", "pivot_b"} <= set(ports)
    assert ports["pivot_a"].transform.position_m[0] == pytest.approx(-length / 2)
    assert ports["pivot_b"].transform.position_m[0] == pytest.approx(length / 2)
    assert ports["pivot_a"].kind == "bore"
    assert ports["pivot_a"].parameters["diameter_m"] == pytest.approx(0.008)


def test_a_link_is_lighter_than_its_blank() -> None:
    """The waist pocket and the bores remove material, and it is measured."""

    length, width, thickness = 0.200, 0.030, 0.010
    link = machined_link(length, bore_m=0.008, width_m=width,
                         thickness_m=thickness)
    measured = part_mass_properties(link)

    blank = (length + width) * width * thickness
    assert measured.volume_m3 < blank, "machining removes material"
    assert measured.volume_m3 > blank * 0.4, "but not most of it"
    assert measured.sample_count == 0


def test_a_link_that_cannot_be_made_is_refused() -> None:
    with pytest.raises(ValueError, match="does not fit across"):
        machined_link(0.2, bore_m=0.040, width_m=0.030)
    with pytest.raises(ValueError, match="must be positive"):
        machined_link(-0.1)


def test_real_geometry_is_declared_as_such() -> None:
    """Downstream code has to be able to tell which kind of part it has."""

    link = machined_link(0.15)
    assert link.parameters["geometry"] == "brep"
    assert link.parameters["mesh_closed"] is True
    assert link.display_mesh is not None and link.display_mesh.triangles
    # Collision is convex boxes that keep the bores open, and says so. It was
    # a single envelope box until the decomposition landed; the point of the
    # field is that whichever it is can be read rather than assumed.
    assert link.parameters["collision_kind"] == "convex_boxes"
    assert link.parameters["collision_status"] == "decomposed"


def test_inertia_comes_from_the_real_shape() -> None:
    """A bored ring's inertia differs from a disc's by a large margin."""

    import numpy as np

    designation = "6001-2RS"
    spec = BEARINGS[designation]
    measured = part_mass_properties(bored_bearing(designation))
    inertia = np.array(measured.inertia_kg_m2)

    outer, bore = spec["outer"] / 2.0, spec["bore"] / 2.0
    # Closed form for an annulus about its own axis: m (ro^2 + ri^2) / 2.
    expected = measured.mass_kg * (outer**2 + bore**2) / 2.0
    assert inertia[2, 2] == pytest.approx(expected, rel=5e-3)
    # A solid disc of the same mass would be m ro^2 / 2 — meaningfully less.
    disc = measured.mass_kg * outer**2 / 2.0
    assert inertia[2, 2] > disc * 1.05
