"""Rendered views with ground truth.

Ground truth is only worth having if it is checked against something that can
disagree with it. Depth is verified against a cube at a known distance, the
segmentation against the instances actually in the design, and occlusion by
putting a wall in front of something. The last of those is the one that keeps a
dataset honest: an annotation kept for an object with zero visible pixels
teaches a model to invent objects it cannot see.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.vision import (
    Camera,
    dataset_manifest,
    render_dataset,
    render_frame,
)

pytestmark = pytest.mark.slow


def _cube_scene() -> Assembly:
    assembly = Assembly(id="cube", name="cube", free_standing=False)
    assembly.add(
        "cube", build("panel", width_m=0.1, depth_m=0.1, thickness_m=0.1,
                      material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    return assembly


# --- the labels are correct, not merely present ------------------------------ #


def test_depth_is_metric() -> None:
    """A 100 mm cube 2 m away: the near face is at 1.95 m, exactly."""

    camera = Camera(width=200, height=200, position_m=(2.0, 0.0, 0.0),
                    look_at_m=(0.0, 0.0, 0.0), fovy_deg=45.0)
    frame = render_frame(_cube_scene(), camera)
    assert float(frame.depth[100, 100]) == pytest.approx(1.95, abs=1e-3)
    assert frame.objects[0].depth_m == pytest.approx(2.0, abs=1e-6)


def test_the_bounding_box_matches_the_projection() -> None:
    """Angular size is arithmetic, so the box can be predicted."""

    camera = Camera(width=200, height=200, position_m=(2.0, 0.0, 0.0),
                    look_at_m=(0.0, 0.0, 0.0), fovy_deg=45.0)
    frame = render_frame(_cube_scene(), camera)
    box = frame.objects[0].bbox_px
    assert box is not None
    # Inclusive indices, so the span is max - min + 1.
    width_px = box[2] - box[0] + 1
    expected = 0.1 * frame.camera.focal_px / 1.95
    assert width_px == pytest.approx(expected, abs=1.5)


def test_segmentation_maps_to_the_instances_in_the_design() -> None:
    assembly = build_sample("robot-arm")
    camera = Camera(width=320, height=240, position_m=(0.9, -0.9, 0.7),
                    look_at_m=(0.0, 0.0, 0.35))
    frame = render_frame(assembly, camera)

    names = {item.instance_id for item in frame.objects}
    assert names == {item.instance_id for item in assembly.instances}
    visible = [item for item in frame.objects if not item.occluded]
    assert len(visible) == len(frame.objects), "the whole arm is in shot"
    for item in visible:
        assert item.visible_px > 0 and item.bbox_px is not None


def test_an_occluded_object_gets_no_bounding_box() -> None:
    """The property that keeps a dataset from teaching hallucination."""

    assembly = _cube_scene()
    # A wall between the camera and the cube, thin in X by construction so no
    # rotation convention is involved in the fixture.
    assembly.add(
        "wall", build("panel", width_m=0.02, depth_m=1.2, thickness_m=1.2,
                      material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(1.0, 0.0, 0.0)),
    )
    camera = Camera(width=200, height=200, position_m=(2.0, 0.0, 0.0),
                    look_at_m=(0.0, 0.0, 0.0), fovy_deg=45.0)
    frame = render_frame(assembly, camera)

    hidden = next(item for item in frame.objects if item.instance_id == "cube")
    assert hidden.occluded
    assert hidden.visible_px == 0
    assert hidden.bbox_px is None, (
        "an object with no visible pixels must not carry a box"
    )
    # Its pose is still known: hidden is not the same as absent.
    assert hidden.depth_m == pytest.approx(2.0, abs=1e-6)
    # And the occluder really is the thing in front of the lens.
    wall = next(item for item in frame.objects if item.instance_id == "wall")
    assert wall.visible_px == 200 * 200
    assert float(frame.depth[100, 100]) == pytest.approx(0.99, abs=1e-3)


def test_the_camera_is_where_it_was_asked_to_be() -> None:
    """Azimuth is the look direction, not the bearing to the eye.

    Getting that backwards puts the camera diametrically opposite, which a
    scene symmetric about the target cannot reveal — the depth to a centred
    cube is the same from either side.
    """

    assembly = _cube_scene()
    assembly.add(
        "marker", build("panel", width_m=0.05, depth_m=0.05, thickness_m=0.05,
                        material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.6, 0.0, 0.0)),
    )
    # From +X the marker is nearer than the cube; from -X it is further.
    frame = render_frame(
        assembly,
        Camera(width=120, height=120, position_m=(2.0, 0.0, 0.0),
               look_at_m=(0.0, 0.0, 0.0), fovy_deg=45.0),
    )
    marker = next(o for o in frame.objects if o.instance_id == "marker")
    cube = next(o for o in frame.objects if o.instance_id == "cube")
    assert marker.depth_m < cube.depth_m
    assert float(frame.depth[60, 60]) == pytest.approx(2.0 - 0.625, abs=1e-3)


# --- reproducible, and randomised ------------------------------------------- #


def test_the_same_seed_gives_the_same_frame() -> None:
    assembly = build_sample("robot-arm")
    camera = Camera(width=160, height=120)
    first = render_frame(assembly, camera, seed=7, randomise=True)
    second = render_frame(assembly, camera, seed=7, randomise=True)
    assert first.digest == second.digest
    assert first.randomisation == second.randomisation


def test_a_different_seed_gives_a_different_frame() -> None:
    """A randomiser that does not vary the image is not randomising."""

    assembly = build_sample("robot-arm")
    camera = Camera(width=160, height=120)
    digests = {
        render_frame(assembly, camera, seed=seed, randomise=True).digest
        for seed in range(4)
    }
    assert len(digests) == 4


def test_randomisation_is_recorded_not_just_applied() -> None:
    frame = render_frame(
        build_sample("robot-arm"), Camera(width=160, height=120),
        seed=3, randomise=True,
    )
    assert set(frame.randomisation) >= {
        "camera_azimuth_rad", "light_intensity", "material_value"
    }
    assert render_frame(
        build_sample("robot-arm"), Camera(width=160, height=120), seed=3
    ).randomisation == {}, "no randomisation requested, none recorded"


def test_a_dataset_reports_how_much_of_it_is_empty() -> None:
    """A wide randomiser sometimes points the camera at nothing; say so."""

    frames = render_dataset(
        build_sample("robot-arm"), count=6,
        camera=Camera(width=128, height=96), seed=100,
    )
    manifest = dataset_manifest(frames)
    assert manifest["frames"] == 6
    assert len(set(manifest["digests"])) == 6
    assert manifest["objects_per_frame"] == 11
    assert 0.0 <= manifest["mean_visible_objects"] <= 11.0
    assert manifest["empty_frames"] <= 6
    assert "No claim is made about sim-to-real" in manifest["note"]


def test_an_empty_dataset_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        render_dataset(build_sample("robot-arm"), count=0)


# --- appearance -------------------------------------------------------------- #


def test_appearance_changes_the_image_without_touching_the_labels() -> None:
    """Materials and lighting are a rendering concern, not a physics one.

    If turning appearance on moved a depth value or a mask, the beauty pass
    would be editing the ground truth, and every label in the dataset would
    depend on how pretty the frame was asked to be.
    """

    import numpy as np

    assembly = build_sample("robot-arm")
    camera = Camera(width=320, height=240, position_m=(0.9, -0.9, 0.7),
                    look_at_m=(0.0, 0.0, 0.35))
    flat = render_frame(assembly, camera, appearance=False)
    rich = render_frame(assembly, camera, appearance=True)

    # The picture changed, and substantially.
    assert rich.digest != flat.digest
    assert rich.rgb.mean() > flat.rgb.mean() * 2.0, "a lit scene is not near-black"
    def distinct(frame) -> int:
        return len(np.unique(frame.rgb.reshape(-1, 3), axis=0))

    assert distinct(rich) > distinct(flat) * 1.5, "shading must add gradation"

    # The labels did not.
    assert [item.instance_id for item in rich.objects] == [
        item.instance_id for item in flat.objects
    ]
    for lit, plain in zip(rich.objects, flat.objects, strict=True):
        assert lit.depth_m == pytest.approx(plain.depth_m, abs=1e-9)
        assert lit.position_m == pytest.approx(plain.position_m, abs=1e-9)


def test_every_catalogue_material_has_a_look() -> None:
    """A material with no entry renders with the fallback and looks wrong."""

    from physical_agent.hardware.catalogue import DENSITY_KG_M3
    from physical_agent.hardware.vision import MATERIAL_LOOK

    missing = sorted(set(DENSITY_KG_M3) - set(MATERIAL_LOOK))
    assert not missing, f"no appearance defined for: {missing}"


def test_every_geom_gets_a_material_that_keeps_its_colour() -> None:
    """The bug that made two earlier attempts wrong, pinned.

    A MuJoCo material replaces ``geom_rgba``, so keying materials by catalogue
    material flattened every part to one shade. Keying by *colour* keeps each
    part looking like itself and still lets it take a highlight.
    """

    import mujoco
    import numpy as np

    from physical_agent.hardware.articulated import compile_articulated
    from physical_agent.hardware.vision import (
        _MINIMAL,
        apply_appearance,
        build_appearance,
    )

    assembly = build_sample("robot-arm")
    xml, _, _ = compile_articulated(assembly, samples=2000)
    probe = mujoco.MjModel.from_xml_string(
        xml.replace("<worldbody>", _MINIMAL.format(offwidth=640, offheight=480), 1)
    )
    before = {tuple(np.round(probe.geom_rgba[i][:3], 4)) for i in range(probe.ngeom)}

    model = mujoco.MjModel.from_xml_string(
        xml.replace(
            "<worldbody>",
            build_appearance(assembly, probe, width=640, height=480), 1,
        )
    )
    assert apply_appearance(model, assembly) == model.ngeom

    # Every geom has a material, and the palette survived it.
    assert all(int(model.geom_matid[i]) >= 0 for i in range(model.ngeom))
    after = {
        tuple(np.round(model.mat_rgba[int(model.geom_matid[i])][:3], 4))
        for i in range(model.ngeom)
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) != "floor"
    }
    assert len(after) >= len(before) - 1, (
        f"colours collapsed from {len(before)} to {len(after)}"
    )
    # Distinct surface finishes, not one specular for everything.
    speculars = {float(model.mat_specular[i]) for i in range(model.nmat)}
    assert len(speculars) >= 3


def test_textures_are_small_enough_to_ship() -> None:
    """Every texture is uploaded to the GPU, so the set has to stay modest."""

    from physical_agent.hardware.vision import _FAMILY_LOOK, _make_texture

    total = sum(_make_texture(family).stat().st_size for family in _FAMILY_LOOK)
    assert total < 4_000_000, f"{total} bytes of texture is too much"


def test_a_render_larger_than_the_default_buffer_works() -> None:
    """MuJoCo refuses an oversized offscreen render rather than scaling it."""

    frame = render_frame(
        _cube_scene(),
        Camera(width=900, height=675, position_m=(2.0, 0.0, 0.5),
               look_at_m=(0.0, 0.0, 0.0)),
    )
    assert frame.rgb.shape == (675, 900, 3)
