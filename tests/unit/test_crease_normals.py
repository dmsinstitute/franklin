"""CAD crease normals must keep pad corners hard."""

from __future__ import annotations

from physical_agent.hardware.cad_import import crease_split_mesh


def test_box_corner_normals_are_not_averaged() -> None:
    # Unit cube as 12 triangles / 8 welded verts — averaged normals at a
    # corner point ~45° off every face; crease-split keeps faces hard.
    vertices = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    triangles = [
        (0, 1, 2), (0, 2, 3),  # bottom -Z
        (4, 6, 5), (4, 7, 6),  # top +Z
        (0, 4, 5), (0, 5, 1),  # -Y
        (1, 5, 6), (1, 6, 2),  # +X
        (2, 6, 7), (2, 7, 3),  # +Y
        (3, 7, 4), (3, 4, 0),  # -X
    ]
    mesh = crease_split_mesh(vertices, triangles)
    assert mesh.triangle_count == 12
    assert len(mesh.vertices) == 36  # one vertex per corner
    # Every normal should align with a cardinal axis (hard face).
    for nx, ny, nz in mesh.normals:
        axis = sorted((abs(nx), abs(ny), abs(nz)), reverse=True)
        assert axis[0] > 0.99
        assert axis[1] < 0.05
