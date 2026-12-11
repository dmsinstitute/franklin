"""Rendered views with ground truth, for training a policy that has to see.

A viewport is for a person deciding whether a design looks right. This is for
generating supervision, and the two want almost opposite things.

The instinct is to chase photorealism. That is the wrong end to start from:

* A beautiful frame with no labels teaches nothing. Segmentation, depth and
  object pose are what make a frame usable, and they are exact here because
  they come from the engine's own scene rather than from an estimator.
* **Domain randomisation exists because photorealism is unreachable.** A policy
  that has seen the same object under a thousand lightings, materials and
  camera poses transfers better than one that has seen a thousand near-perfect
  renders of one configuration. Variation is cheaper than fidelity and works
  better.
* Fully occluded objects must be *reported as occluded*. A dataset that keeps
  a bounding box for something with zero visible pixels teaches a model to
  hallucinate objects it cannot see, and that is worse than a smaller dataset.

Determinism is part of the contract: the same seed gives the same frame, so a
dataset is a function of its manifest and a training run can be reproduced.

What this is not: it is not a claim that a policy trained here transfers. The
geometry underneath is composed primitives with flat colours (see
``catalogue``), so texture and material cues are largely absent. It is the
apparatus, honestly labelled, not evidence about sim-to-real.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

# MuJoCo needs a GL backend chosen before it is imported for rendering. EGL is
# the headless one; without this a machine with no display raises at import.
os.environ.setdefault("MUJOCO_GL", "egl")

#: Ranges the randomiser draws from. Deliberately wide: the point is coverage,
#: not plausibility, and a policy that only ever sees plausible lighting is the
#: one that fails in a room with a window.
DEFAULT_RANDOMISATION: dict[str, tuple[float, float]] = {
    "light_azimuth_rad": (0.0, 2.0 * math.pi),
    "light_elevation_rad": (0.15, 1.35),
    "light_intensity": (0.4, 1.6),
    "camera_distance_scale": (0.75, 1.9),
    "camera_azimuth_rad": (0.0, 2.0 * math.pi),
    "camera_elevation_rad": (-0.25, 1.15),
    "material_value": (0.25, 0.95),
}


class Camera(BaseModel):
    """A pinhole camera, in the terms a dataset consumer needs."""

    model_config = ConfigDict(extra="forbid")

    id: str = "cam0"
    width: int = 640
    height: int = 480
    #: Vertical field of view. Focal length in pixels follows from it and the
    #: height, and both are emitted so a consumer need not re-derive either.
    fovy_deg: float = 45.0
    position_m: tuple[float, float, float] = (0.8, -0.8, 0.6)
    look_at_m: tuple[float, float, float] = (0.0, 0.0, 0.2)

    @property
    def focal_px(self) -> float:
        return self.height / (2.0 * math.tan(math.radians(self.fovy_deg) / 2.0))

    def intrinsics(self) -> dict[str, float]:
        focal = self.focal_px
        return {
            "fx": focal, "fy": focal,
            "cx": self.width / 2.0, "cy": self.height / 2.0,
            "width": float(self.width), "height": float(self.height),
        }


class ObjectAnnotation(BaseModel):
    """Ground truth for one instance in one frame."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    #: Pixels of this instance actually visible. Zero means occluded or out of
    #: frame, and the box below is None rather than a guess.
    visible_px: int = 0
    #: ``(x_min, y_min, x_max, y_max)`` as *inclusive* pixel indices, so the
    #: box spans ``x_max - x_min + 1`` columns. Stated because the off-by-one
    #: is silent: a consumer assuming an exclusive max shrinks every box by a
    #: pixel and the error is invisible until it matters at small scales.
    #: None when nothing is visible.
    bbox_px: tuple[int, int, int, int] | None = None
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Distance from the camera to the instance origin.
    depth_m: float = 0.0
    occluded: bool = True


class Frame(BaseModel):
    """One rendered view and everything true about it."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    camera: Camera
    seed: int
    objects: list[ObjectAnnotation] = Field(default_factory=list)
    #: Randomisation actually applied, so a frame can be reproduced or a
    #: distribution audited after the fact.
    randomisation: dict[str, float] = Field(default_factory=dict)
    rgb: Any = None
    depth: Any = None
    segmentation: Any = None

    @property
    def digest(self) -> str:
        """Hash of the pixels, for checking a replay reproduced the frame."""

        if self.rgb is None:
            return ""
        return hashlib.sha256(np.ascontiguousarray(self.rgb)).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera.model_dump(mode="json"),
            "intrinsics": self.camera.intrinsics(),
            "seed": self.seed,
            "randomisation": self.randomisation,
            "objects": [item.model_dump(mode="json") for item in self.objects],
            "visible_objects": sum(
                1 for item in self.objects if not item.occluded
            ),
            "digest": self.digest,
        }


def _look_at_angles(camera: Camera) -> tuple[float, float, float]:
    """MuJoCo's free camera takes azimuth/elevation/distance, not eye/target."""

    eye = np.asarray(camera.position_m, dtype=float)
    target = np.asarray(camera.look_at_m, dtype=float)
    offset = eye - target
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        return 0.0, 0.0, 1.0
    # MuJoCo's azimuth is the direction the camera *looks*, not the direction
    # to the eye, so it is the bearing of (target - eye). Using the offset puts
    # the camera diametrically opposite where it was asked for. On a scene
    # symmetric about the target that is invisible — a centred cube is the same
    # distance from either side — which is exactly how it survives a depth
    # check and shows up later as an occluder that does not occlude.
    azimuth = math.degrees(math.atan2(-offset[1], -offset[0]))
    # MuJoCo's free camera takes elevation *negative* when looking down, so a
    # camera above its target has a negative angle. Using the geometric sign
    # here puts the eye under the floor looking up at nothing, and every frame
    # comes back black with every object reported occluded.
    elevation = -math.degrees(
        math.asin(float(np.clip(offset[2] / distance, -1.0, 1.0)))
    )
    return azimuth, elevation, distance


def _randomise(seed: int, ranges: dict[str, tuple[float, float]]) -> dict[str, float]:
    generator = np.random.default_rng(seed)
    return {
        name: float(generator.uniform(low, high))
        for name, (low, high) in sorted(ranges.items())
    }


def render_frame(
    assembly: Assembly,
    camera: Camera | None = None,
    *,
    seed: int = 0,
    randomise: bool = False,
    ranges: dict[str, tuple[float, float]] | None = None,
    poses: dict[str, float] | None = None,
    appearance: bool = True,
) -> Frame:
    """Render one view with exact ground truth.

    Segmentation comes from the engine's own body ids, so an instance's mask is
    what the renderer actually drew rather than a reprojection that can drift
    from it.
    """

    import mujoco

    from .articulated import compile_articulated

    camera = camera or Camera()
    settings = _randomise(seed, ranges or DEFAULT_RANDOMISATION) if randomise else {}

    original = {mate.child: mate.pose for mate in assembly.mates}
    try:
        if poses:
            for mate in assembly.mates:
                if mate.child in poses:
                    mate.pose = mate.clamped(poses[mate.child])
        model_xml, _, _ = compile_articulated(assembly, samples=2000)
        minimal = _MINIMAL.format(
            offwidth=max(camera.width, 640),
            offheight=max(camera.height, 480),
        )
        model = mujoco.MjModel.from_xml_string(
            model_xml.replace("<worldbody>", minimal, 1)
        )
        if appearance:
            # Two passes on purpose. The colours a geom ends up with are only
            # known after the compiler has run, and a material has to exist in
            # the XML before the model is built — so compile once to read them,
            # then rebuild with one material per colour. Reloading a model is
            # milliseconds; guessing the mapping was wrong twice.
            model = mujoco.MjModel.from_xml_string(
                model_xml.replace(
                    "<worldbody>",
                    build_appearance(
                        assembly, model,
                        width=camera.width, height=camera.height,
                    ),
                    1,
                )
            )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        if appearance:
            apply_appearance(model, assembly)

        renderer = mujoco.Renderer(model, camera.height, camera.width)
        view = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, view)
        azimuth, elevation, distance = _look_at_angles(camera)
        view.lookat[:] = np.asarray(camera.look_at_m, dtype=float)
        view.azimuth = azimuth
        view.elevation = elevation
        view.distance = distance
        if randomise:
            view.azimuth = math.degrees(settings["camera_azimuth_rad"])
            view.elevation = -math.degrees(settings["camera_elevation_rad"])
            view.distance = distance * settings["camera_distance_scale"]
            # Lighting and material variation are applied to the model rather
            # than the scene so they survive into every buffer consistently.
            model.light_dir[:] = _light_direction(settings)
            model.geom_rgba[:, :3] = np.clip(
                model.geom_rgba[:, :3] * settings["material_value"] * 1.4,
                0.02, 1.0,
            )
            model.light_diffuse[:] = np.clip(
                model.light_diffuse[:] * settings["light_intensity"], 0.0, 1.0
            )

        renderer.update_scene(data, view)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(data, view)
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()

        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, view)
        segmentation = renderer.render().copy()
        renderer.disable_segmentation_rendering()

        objects = _annotate(assembly, model, data, camera, segmentation)
    finally:
        for mate in assembly.mates:
            if mate.child in original:
                mate.pose = original[mate.child]

    return Frame(
        camera=camera, seed=seed, objects=objects, randomisation=settings,
        rgb=rgb, depth=depth, segmentation=segmentation,
    )


def _light_direction(settings: dict[str, float]) -> np.ndarray:
    azimuth = settings["light_azimuth_rad"]
    elevation = settings["light_elevation_rad"]
    return np.array(
        [
            [
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                -math.sin(elevation),
            ]
        ]
    )


def _annotate(
    assembly: Assembly,
    model: Any,
    data: Any,
    camera: Camera,
    segmentation: np.ndarray,
) -> list[ObjectAnnotation]:
    """Per-instance masks, boxes and poses, from what was actually drawn."""

    import mujoco

    # Segmentation is (H, W, 2) int32: object **id** in channel 0 and object
    # **type** in channel 1 — the opposite order to the one the naming
    # suggests. Reading them the other way round makes the type plane look
    # like a spread of ids, nothing matches mjOBJ_GEOM, and every object in
    # every frame comes back occluded while the render itself looks fine.
    ids = segmentation[:, :, 0]
    types = segmentation[:, :, 1]
    geom_mask = types == int(mujoco.mjtObj.mjOBJ_GEOM)

    # Which body each geom belongs to, so pixels roll up to an instance.
    body_of_geom = np.asarray(model.geom_bodyid, dtype=int)
    eye = np.asarray(camera.position_m, dtype=float)

    annotations: list[ObjectAnnotation] = []
    for instance in assembly.instances:
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, instance.instance_id
        )
        if body < 0:
            continue
        geoms = np.flatnonzero(body_of_geom == body)
        mask = geom_mask & np.isin(ids, geoms)
        visible = int(mask.sum())
        rows, cols = np.nonzero(mask)
        position = np.asarray(data.xpos[body], dtype=float)
        annotations.append(
            ObjectAnnotation(
                instance_id=instance.instance_id,
                visible_px=visible,
                # No pixels, no box. A dataset that keeps a box for something
                # it cannot see trains a model to invent objects.
                bbox_px=(
                    (int(cols.min()), int(rows.min()),
                     int(cols.max()), int(rows.max()))
                    if visible else None
                ),
                position_m=tuple(float(v) for v in position),
                depth_m=float(np.linalg.norm(position - eye)),
                occluded=visible == 0,
            )
        )
    return annotations


def render_dataset(
    assembly: Assembly,
    *,
    count: int = 8,
    camera: Camera | None = None,
    seed: int = 0,
    randomise: bool = True,
    poses: dict[str, float] | None = None,
) -> list[Frame]:
    """A batch of randomised views of one design, reproducible from ``seed``."""

    if count < 1:
        raise ValueError("a dataset needs at least one frame")
    return [
        render_frame(
            assembly, camera, seed=seed + index, randomise=randomise, poses=poses
        )
        for index in range(count)
    ]


def dataset_manifest(frames: list[Frame]) -> dict[str, Any]:
    """What is in the batch, including how much of it is actually visible.

    ``mean_visible_objects`` is the number worth watching: a randomiser wide
    enough to be useful will sometimes put the camera where it sees nothing,
    and a dataset that is mostly empty frames is a slow way to learn nothing.
    """

    if not frames:
        return {"frames": 0}
    visible = [
        sum(1 for item in frame.objects if not item.occluded) for frame in frames
    ]
    return {
        "frames": len(frames),
        "seeds": [frame.seed for frame in frames],
        "digests": [frame.digest for frame in frames],
        "resolution": [frames[0].camera.width, frames[0].camera.height],
        "intrinsics": frames[0].camera.intrinsics(),
        "objects_per_frame": len(frames[0].objects),
        "mean_visible_objects": round(float(np.mean(visible)), 2),
        "empty_frames": int(sum(1 for value in visible if value == 0)),
        "note": (
            "ground truth is exact; appearance is composed primitives with "
            "flat colours, so texture and material cues are largely absent. "
            "No claim is made about sim-to-real transfer."
        ),
    }


__all__ = [
    "DEFAULT_RANDOMISATION",
    "MATERIAL_LOOK",
    "apply_appearance",
    "Camera",
    "Frame",
    "ObjectAnnotation",
    "dataset_manifest",
    "render_dataset",
    "render_frame",
]


# -- appearance --------------------------------------------------------------- #
#
# The compiled MJCF carries geometry and nothing about how it should look: no
# assets, no materials, no environment, and a single light. Every part renders
# as flat shaded colour, which is why the frames looked like a diagram.
#
# None of that is a limitation of the engine. MuJoCo takes a skybox, per
# material specular/shininess/reflectance, procedural textures and multi-sample
# shadows; the exporter simply never emitted them, because until now the model
# existed to be stepped rather than seen. Rendering configuration is injected
# here rather than added to ``compile_articulated`` so the physics model stays
# byte-identical — a change in appearance must not move a contact.

#: Catalogue material -> (specular, shininess). Derived from the metallic /
#: roughness table the viewport already uses: metals take a tight bright
#: highlight, polymers a broad dim one, rubber almost none.
#:
#: Reflectance is deliberately absent. MuJoCo applies it to planes only, so on
#: a part it contributes nothing but a darker surface — setting it dropped mean
#: frame brightness from 92 to 38 while adding no mirror at all. It stays on
#: the ground plane, where it does work.
MATERIAL_LOOK: dict[str, tuple[float, float]] = {
    "6061-T6 aluminium": (0.55, 0.55),
    "6063-T5 aluminium": (0.50, 0.50),
    "7075-T6 aluminium": (0.58, 0.58),
    "5052-H32 aluminium": (0.52, 0.52),
    "2024-T3 aluminium": (0.56, 0.56),
    "cast A356-T6 aluminium": (0.40, 0.38),
    "bearing steel": (0.85, 0.88),
    "carbon steel": (0.70, 0.70),
    "1018 steel": (0.70, 0.70),
    "4140 steel": (0.72, 0.72),
    "cast iron": (0.35, 0.30),
    "stainless A2": (0.80, 0.82),
    "304 stainless": (0.80, 0.82),
    "316 stainless": (0.80, 0.82),
    "17-4 PH stainless": (0.82, 0.84),
    "chrome-plated steel": (0.95, 0.95),
    "Ti-6Al-4V": (0.62, 0.64),
    "AZ31B magnesium": (0.45, 0.42),
    "brass": (0.75, 0.72),
    "bronze": (0.62, 0.58),
    "copper": (0.78, 0.74),
    "copper winding": (0.60, 0.55),
    "copper wire": (0.72, 0.68),
    "cast zinc": (0.45, 0.40),
    "electrical steel": (0.60, 0.60),
    "POM acetal": (0.30, 0.28),
    "nylon": (0.22, 0.20),
    "ABS": (0.25, 0.22),
    "ASA": (0.25, 0.22),
    "PLA": (0.28, 0.25),
    "PETG": (0.35, 0.34),
    "PC polycarbonate": (0.38, 0.40),
    "PEEK": (0.32, 0.32),
    "PTFE": (0.16, 0.14),
    "UHMW polyethylene": (0.20, 0.18),
    "cast acrylic": (0.42, 0.50),
    "TPU": (0.18, 0.16),
    "NBR rubber": (0.08, 0.06),
    "silicone rubber": (0.12, 0.10),
    "carbon fibre laminate": (0.30, 0.45),
    "polyimide": (0.35, 0.40),
    "potted electronics": (0.20, 0.18),
    "propeller swept-volume proxy": (0.10, 0.10),
    "carbon fibre tube": (0.30, 0.45),
    "glass fibre laminate": (0.24, 0.30),
    "FR-4": (0.20, 0.30),
    "birch plywood": (0.12, 0.12),
    "MDF": (0.08, 0.08),
    "lithium-ion cell": (0.40, 0.45),
    "lithium-polymer cell": (0.30, 0.32),
    "neodymium magnet": (0.50, 0.48),
    "ferrite magnet": (0.20, 0.18),
    "unspecified": (0.30, 0.30),
}

_ASSETS = """
  <visual>
    <!-- Offscreen buffer size. MuJoCo defaults to 640x480 and refuses a larger
         render outright rather than scaling, so this has to cover the biggest
         frame anyone asks for. -->
    <global offwidth="{offwidth}" offheight="{offheight}"/>
    <headlight ambient="0.42 0.43 0.46" diffuse="0.52 0.52 0.54"
               specular="0.32 0.32 0.34"/>
    <!-- offsamples is the anti-aliasing: at 0 every edge in the frame is a
         staircase, which a network happily learns as a feature of the object
         rather than of the renderer. -->
    <quality shadowsize="4096" offsamples="8" numslices="56" numstacks="28"/>
    <map znear="0.01" zfar="60" shadowclip="2" shadowscale="1.2"/>
  </visual>
  <asset>
    <texture name="skybox" type="skybox" builtin="gradient"
             rgb1="0.52 0.62 0.78" rgb2="0.16 0.19 0.25" width="512" height="512"/>
    <texture name="groundtex" type="2d" builtin="checker"
             rgb1="0.52 0.53 0.55" rgb2="0.43 0.44 0.47" width="512" height="512"/>
    <material name="groundmat" texture="groundtex" texrepeat="14 14"
              texuniform="true" specular="0.30" shininess="0.25"
              reflectance="0.28"/>
{textures}
{materials}
  </asset>
  <worldbody>
    <!-- A three-light rig, prefixed to avoid colliding with the light the
         physics compile already emits. One light gives a flat frame with a
         single hard shadow; a fill and a rim make a cylinder read as round. -->
    <light name="render_key" pos="1.6 -1.8 2.6" dir="-0.42 0.48 -0.77" directional="true"
           diffuse="0.72 0.71 0.68" specular="0.35 0.35 0.35" castshadow="true"/>
    <light name="render_fill" pos="-2.0 -1.0 1.4" dir="0.62 0.31 -0.44" directional="true"
           diffuse="0.24 0.27 0.32" specular="0.06 0.06 0.08" castshadow="false"/>
    <light name="render_rim" pos="-0.6 2.4 1.8" dir="0.18 -0.74 -0.55" directional="true"
           diffuse="0.20 0.21 0.26" specular="0.14 0.14 0.16" castshadow="false"/>
"""
# Deliberately left open: this block *replaces* the compiled model's
# ``<worldbody>`` tag, so the bodies that followed it continue inside the one
# opened here and the original closing tag still matches.


def _material_name(material: str) -> str:
    return "mat_" + "".join(
        character if character.isalnum() else "_" for character in material.lower()
    )


#: Injected even when appearance is off, because the buffer limit applies to
#: any offscreen render.
_MINIMAL = """
  <visual>
    <global offwidth="{offwidth}" offheight="{offheight}"/>
  </visual>
  <worldbody>
"""


def _appearance_xml(
    materials: list[str], *, width: int, height: int
) -> str:
    lines = []
    for material in sorted(set(materials)):
        specular, shininess = MATERIAL_LOOK.get(
            material, MATERIAL_LOOK["unspecified"]
        )
        lines.append(
            f'    <material name="{_material_name(material)}" '
            f'specular="{specular}" shininess="{shininess}"/>'
        )
    return _ASSETS.format(
        materials="\n".join(lines),
        offwidth=max(width, 640), offheight=max(height, 480),
    )


def _solid_materials(assembly: Assembly) -> list[str]:
    """Every material appearing in the design, for the asset table."""

    materials: list[str] = []
    for instance in assembly.instances:
        materials.append(instance.part.material or "unspecified")
        for solid in instance.part.solids:
            materials.append(solid.material or instance.part.material)
    return materials


def _texture_dir() -> Path:
    folder = Path(tempfile.gettempdir()) / "franklin-textures"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


#: Material family -> procedural texture generator key. Surfaces differ mostly
#: in how light scatters off their micro-structure: rolled aluminium keeps
#: directional marks, cast zinc is isotropic and pitted, moulded polymer has a
#: fine even grain, a PCB is a woven laminate.
_TEXTURE_FAMILY: dict[str, str] = {
    "6061-T6 aluminium": "brushed", "6063-T5 aluminium": "brushed",
    "bearing steel": "polished", "chrome-plated steel": "polished",
    "stainless A2": "brushed", "carbon steel": "brushed",
    "brass": "brushed", "electrical steel": "brushed",
    "cast zinc": "cast", "POM acetal": "grain", "nylon": "grain",
    "ABS": "grain", "PLA": "layered", "PETG": "layered", "TPU": "grain",
    "NBR rubber": "matte", "silicone rubber": "matte",
    "FR-4": "weave", "birch plywood": "wood", "MDF": "grain",
    "lithium-ion cell": "brushed", "unspecified": "grain",
}

#: family -> (specular, shininess, reflectance, texture repeat)
_FAMILY_LOOK: dict[str, tuple[float, float, float, int]] = {
    "polished": (0.95, 0.92, 0.30, 2),
    "brushed": (0.70, 0.55, 0.12, 6),
    "cast": (0.35, 0.28, 0.02, 8),
    "grain": (0.28, 0.30, 0.01, 10),
    "layered": (0.34, 0.26, 0.02, 22),
    "matte": (0.06, 0.05, 0.0, 6),
    "weave": (0.25, 0.35, 0.03, 14),
    "wood": (0.16, 0.18, 0.0, 5),
}


def _make_texture(family: str, size: int = 256) -> Path:
    """Write a greyscale detail map for a surface family, cached on disk.

    Modulation only — the colour comes from the material's rgba — so one
    texture per family serves every part made of it. 256px keeps the whole set
    around 1 MB of VRAM, which matters because MuJoCo uploads them all.
    """

    target = _texture_dir() / f"{family}_{size}.png"
    if target.is_file():
        return target

    from PIL import Image

    rng = np.random.default_rng(abs(hash(family)) % (2**31))
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    if family == "brushed":
        # Long directional streaks: the signature of a rolled or linished face.
        base = rng.normal(0.5, 0.16, (size, size))
        field = np.cumsum(base - 0.5, axis=1) * 0.06 + 0.5
        field += rng.normal(0.0, 0.02, (size, size))
    elif family == "polished":
        field = 0.5 + rng.normal(0.0, 0.012, (size, size))
    elif family == "cast":
        coarse = rng.random((size // 8, size // 8))
        field = np.kron(coarse, np.ones((8, 8)))[:size, :size]
        field = 0.42 + field * 0.24 + rng.normal(0.0, 0.03, (size, size))
    elif family == "layered":
        # Extrusion lines, the giveaway of a printed part.
        field = 0.5 + 0.10 * np.sin(y * math.pi / 3.0)
        field += rng.normal(0.0, 0.025, (size, size))
    elif family == "weave":
        field = 0.5 + 0.09 * (
            np.sin(x * math.pi / 5.0) * np.sin(y * math.pi / 5.0)
        )
        field += rng.normal(0.0, 0.02, (size, size))
    elif family == "wood":
        field = 0.5 + 0.13 * np.sin(
            x * 0.08 + 2.2 * np.sin(y * 0.012) + rng.normal(0.0, 0.2)
        )
        field += rng.normal(0.0, 0.02, (size, size))
    elif family == "matte":
        field = 0.5 + rng.normal(0.0, 0.05, (size, size))
    else:  # grain
        field = 0.5 + rng.normal(0.0, 0.045, (size, size))

    pixels = np.clip(field, 0.18, 0.95)
    image = (pixels * 255).astype(np.uint8)
    Image.fromarray(np.dstack([image] * 3)).save(target)
    return target


def _colour_key(rgba: np.ndarray) -> tuple[int, int, int]:
    return tuple(int(round(float(value) * 255)) for value in rgba[:3])


def _colour_materials(assembly: Assembly) -> dict[tuple[int, int, int], str]:
    """Map every solid colour in the design to its catalogue material.

    Keyed by colour rather than by position, so it does not depend on the
    order the compiler emits geoms in — the assumption that made two earlier
    attempts at this silently wrong.
    """

    mapping: dict[tuple[int, int, int], str] = {}
    for instance in assembly.instances:
        for solid in instance.part.solids:
            colour = solid.color_hex.lstrip("#")
            if len(colour) != 6:
                continue
            key = tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))
            mapping.setdefault(key, solid.material or instance.part.material)
    return mapping


@gated("vision.build_appearance")
def build_appearance(
    assembly: Assembly, model: Any, *, width: int, height: int
) -> str:
    """Assets giving every distinct part colour its own textured material.

    One material per *colour*, not per catalogue material. That is the whole
    fix: a MuJoCo material replaces ``geom_rgba``, so a shared material flattens
    every part to one shade — which is exactly what happened when this was
    keyed by material name. Carrying the colour into the material keeps the
    part looking like itself and lets it take a specular highlight as well.
    """

    colours = {_colour_key(model.geom_rgba[i]) for i in range(model.ngeom)}
    by_colour = _colour_materials(assembly)

    families = {
        _TEXTURE_FAMILY.get(by_colour.get(colour, "unspecified"), "grain")
        for colour in colours
    }
    textures = [
        f'    <texture name="tex_{family}" type="2d" '
        f'file="{_make_texture(family)}"/>'
        for family in sorted(families)
    ]

    materials = []
    for colour in sorted(colours):
        family = _TEXTURE_FAMILY.get(
            by_colour.get(colour, "unspecified"), "grain"
        )
        specular, shininess, reflectance, repeat = _FAMILY_LOOK[family]
        red, green, blue = (value / 255.0 for value in colour)
        materials.append(
            f'    <material name="{_material_name_for(colour)}" '
            f'texture="tex_{family}" texrepeat="{repeat} {repeat}" '
            f'texuniform="true" rgba="{red:.4f} {green:.4f} {blue:.4f} 1" '
            f'specular="{specular}" shininess="{shininess}" '
            f'reflectance="{reflectance}"/>'
        )

    return _ASSETS.format(
        textures="\n".join(textures),
        materials="\n".join(materials),
        offwidth=max(width, 640),
        offheight=max(height, 480),
    )


def _material_name_for(colour: tuple[int, int, int]) -> str:
    return f"mat_{colour[0]:02x}{colour[1]:02x}{colour[2]:02x}"


@gated("vision.apply_appearance")
def apply_appearance(model: Any, assembly: Assembly) -> int:
    """Give every geom the material built for its own colour."""

    import mujoco

    lookup: dict[str, int] = {}
    for index in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, index)
        if name:
            lookup[name] = index

    assigned = 0
    for geom in range(model.ngeom):
        target = lookup.get(_material_name_for(_colour_key(model.geom_rgba[geom])))
        if target is None:
            continue
        model.geom_matid[geom] = target
        assigned += 1

    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor >= 0 and "groundmat" in lookup:
        model.geom_matid[floor] = lookup["groundmat"]
    return assigned
