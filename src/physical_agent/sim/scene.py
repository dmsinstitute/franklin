"""Typed MJCF scene definition for the block-move benchmark.

The scene is generated from SI-normalized parameters so that every dimension is
inspectable data rather than a hand-edited XML blob.  ``BlockMoveScene`` is the
single source of truth for geometry: the simulator, the precondition checks, and
the success predicate all read the same object.

Nothing in this module claims physical validation.  It claims that the emitted
MJCF is exactly what the pinned engine will load.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"
SCENE_MODEL_NAME = "franklin_blockmove_v1"


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Interval(BaseModel):
    """A closed SI interval used for joint and workspace limits."""

    model_config = ConfigDict(extra="forbid")

    low: float
    high: float

    @model_validator(mode="after")
    def ordered(self) -> Interval:
        if self.low >= self.high:
            raise ValueError("interval low must be < high")
        return self

    def contains(self, value: float, *, tolerance: float = 0.0) -> bool:
        return (self.low - tolerance) <= value <= (self.high + tolerance)

    def as_dict(self) -> dict[str, float]:
        return {"low": self.low, "high": self.high}


class BlockMoveScene(BaseModel):
    """Parametric table / gantry / block / container scene.

    Frame convention: the table top surface is ``z = 0``.  All lengths are
    metres, all masses kilograms, all angles radians.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    scene_id: str = SCENE_MODEL_NAME

    # --- integrator -------------------------------------------------------
    timestep_s: float = Field(default=0.002, gt=0)
    gravity_m_s2: float = Field(default=-9.81)

    # --- table ------------------------------------------------------------
    table_half_x_m: float = Field(default=0.23, gt=0)
    table_half_y_m: float = Field(default=0.25, gt=0)
    table_half_z_m: float = Field(default=0.02, gt=0)
    table_center_xy_m: tuple[float, float] = (0.25, 0.0)

    # --- manipulated block ------------------------------------------------
    block_half_extent_m: float = Field(default=0.015, gt=0)
    block_mass_kg: float = Field(default=0.05, gt=0)
    block_start_xy_m: tuple[float, float] = (0.14, 0.10)

    # --- container --------------------------------------------------------
    container_center_xy_m: tuple[float, float] = (0.34, -0.10)
    container_interior_half_x_m: float = Field(default=0.05, gt=0)
    container_interior_half_y_m: float = Field(default=0.05, gt=0)
    container_wall_thickness_m: float = Field(default=0.008, gt=0)
    container_wall_height_m: float = Field(default=0.05, gt=0)
    container_floor_thickness_m: float = Field(default=0.005, gt=0)

    # --- gantry robot -----------------------------------------------------
    slide_x_range_m: Interval = Interval(low=0.05, high=0.45)
    slide_y_range_m: Interval = Interval(low=-0.18, high=0.18)
    slide_z_range_m: Interval = Interval(low=0.020, high=0.320)
    finger_open_m: float = Field(default=0.050, gt=0)
    finger_half_x_m: float = Field(default=0.012, gt=0)
    finger_half_y_m: float = Field(default=0.004, gt=0)
    finger_half_z_m: float = Field(default=0.014, gt=0)
    finger_pad_clearance_m: float = Field(default=0.002, gt=0)

    # --- optional transit barrier (tall-obstacle fixture) -----------------
    barrier_enabled: bool = False
    barrier_center_xy_m: tuple[float, float] = (0.25, -0.05)
    barrier_half_extent_m: tuple[float, float, float] = (0.006, 0.09, 0.075)

    # --- optional obstacle (blocked-grasp fixture) ------------------------
    obstacle_enabled: bool = False
    obstacle_center_xy_m: tuple[float, float] = (0.14, 0.132)
    obstacle_half_extent_m: tuple[float, float, float] = (0.04, 0.006, 0.025)

    @model_validator(mode="after")
    def geometry_coherent(self) -> BlockMoveScene:
        if self.finger_open_m <= 2.0 * self.block_half_extent_m:
            raise ValueError(
                "finger_open_m must exceed the block width or no grasp is possible"
            )
        if self.container_interior_half_x_m <= self.block_half_extent_m:
            raise ValueError("container interior must be wider than the block")
        if self.container_interior_half_y_m <= self.block_half_extent_m:
            raise ValueError("container interior must be deeper than the block")
        return self

    # ------------------------------------------------------------------ #
    # Derived geometry
    # ------------------------------------------------------------------ #

    @property
    def block_rest_z_m(self) -> float:
        """Height of the block centre when it rests on the table."""

        return self.block_half_extent_m

    @property
    def container_floor_z_m(self) -> float:
        """Height of the container's interior floor surface."""

        return self.container_floor_thickness_m

    @property
    def pad_center_offset_m(self) -> float:
        """Distance from the tool-centre point down to the finger-pad centre.

        The gantry approaches from above, so the pads hang below the TCP.
        """

        return self.finger_half_z_m + self.finger_pad_clearance_m

    @property
    def max_carry_sag_m(self) -> float:
        """Deepest the pads can retain an object below the tool-centre point.

        A grasped object is held by friction and settles lower under motion
        than it sits at the instant of closing, so a clearance check that uses
        the offset measured at grasp time will under-predict. This bound — pad
        centre offset plus half the pad height — is where the object would sit
        just before slipping out, and is what path checking assumes.
        """

        return self.pad_center_offset_m + self.finger_half_z_m

    def grasp_tcp_z_m(self, object_center_z_m: float) -> float:
        """TCP height that centres the finger pads on an object centre."""

        return object_center_z_m + self.pad_center_offset_m

    def release_tcp_z_m(self, clearance_m: float = 0.004) -> float:
        """TCP height at which a carried object is released over the container.

        Uses the same worst-case carry sag as path checking, so the descent
        that placement commands and the descent that clearance validates are
        by construction the same number.
        """

        return (
            self.container_floor_z_m
            + self.block_half_extent_m
            + clearance_m
            + self.max_carry_sag_m
        )

    @property
    def transit_tcp_z_m(self) -> float:
        """A TCP height that carries the block clear of the container walls."""

        clearance = 0.04
        top_of_walls = self.container_floor_z_m + self.container_wall_height_m
        return top_of_walls + self.block_half_extent_m + self.pad_center_offset_m + clearance

    def container_interior_bounds(self) -> tuple[Interval, Interval, Interval]:
        """Axis-aligned interior volume the block must end up inside."""

        cx, cy = self.container_center_xy_m
        return (
            Interval(
                low=cx - self.container_interior_half_x_m,
                high=cx + self.container_interior_half_x_m,
            ),
            Interval(
                low=cy - self.container_interior_half_y_m,
                high=cy + self.container_interior_half_y_m,
            ),
            Interval(
                low=self.container_floor_z_m,
                high=self.container_floor_z_m + self.container_wall_height_m,
            ),
        )

    def workspace_contains(self, x: float, y: float, z: float) -> bool:
        """Whether a tool-centre point is inside the gantry's joint ranges."""

        return (
            self.slide_x_range_m.contains(x)
            and self.slide_y_range_m.contains(y)
            and self.slide_z_range_m.contains(z)
        )

    @property
    def content_sha256(self) -> str:
        return _canonical_hash(self.model_dump(mode="json"))

    # ------------------------------------------------------------------ #
    # MJCF emission
    # ------------------------------------------------------------------ #

    def to_mjcf(self) -> str:
        """Render the scene as MJCF XML for the pinned engine."""

        tx, ty = self.table_center_xy_m
        bx, by = self.block_start_xy_m
        cx, cy = self.container_center_xy_m
        block = self.block_half_extent_m

        wall = self.container_wall_thickness_m
        ix = self.container_interior_half_x_m
        iy = self.container_interior_half_y_m
        wall_h = self.container_wall_height_m
        floor_t = self.container_floor_thickness_m
        # Wall centres sit just outside the interior volume.
        wall_cz = floor_t + wall_h / 2.0
        outer_x = ix + wall
        outer_y = iy + wall

        pad_size = (
            f"{self.finger_half_x_m:.6f} {self.finger_half_y_m:.6f} "
            f"{self.finger_half_z_m:.6f}"
        )

        barrier = ""
        if self.barrier_enabled:
            rx, ry = self.barrier_center_xy_m
            rhx, rhy, rhz = self.barrier_half_extent_m
            barrier = f"""
    <body name="barrier" pos="{rx:.6f} {ry:.6f} {rhz:.6f}">
      <geom name="barrier_geom" type="box" size="{rhx:.6f} {rhy:.6f} {rhz:.6f}"
            rgba="0.55 0.40 0.30 1" class="static"/>
    </body>"""

        obstacle = ""
        if self.obstacle_enabled:
            ox, oy = self.obstacle_center_xy_m
            ohx, ohy, ohz = self.obstacle_half_extent_m
            obstacle = f"""
    <body name="obstacle" pos="{ox:.6f} {oy:.6f} {ohz:.6f}">
      <geom name="obstacle_geom" type="box" size="{ohx:.6f} {ohy:.6f} {ohz:.6f}"
            rgba="0.45 0.47 0.52 1" class="static"/>
    </body>"""

        return f"""<mujoco model="{self.scene_id}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{self.timestep_s}" gravity="0 0 {self.gravity_m_s2}"
          integrator="implicitfast" cone="elliptic" impratio="10"
          iterations="120" ls_iterations="40"/>

  <default>
    <geom solref="0.004 1" solimp="0.95 0.995 0.001"/>
    <default class="static">
      <geom type="box" condim="3" friction="0.9 0.02 0.001"/>
    </default>
    <default class="pad">
      <geom type="box" condim="6" friction="1.8 0.25 0.02"
            solref="0.006 1" rgba="0.13 0.14 0.16 1"/>
    </default>
    <!-- Gantry structure rides above the workspace and is excluded from
         collision.  The tool and pads keep full contact dynamics, so grasp
         and obstacle collisions remain real. -->
    <default class="link">
      <geom type="box" contype="0" conaffinity="0" rgba="0.55 0.58 0.63 1"/>
    </default>
    <default class="tool">
      <geom type="box" condim="3" friction="0.6 0.01 0.001"
            rgba="0.42 0.45 0.50 1"/>
    </default>
    <default class="servo">
      <position kp="900" kv="60" forcerange="-150 150"/>
    </default>
  </default>

  <worldbody>
    <light name="key" pos="0.25 -0.4 1.0" dir="0 0.4 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -{self.table_half_z_m * 2:.6f}"
          rgba="0.20 0.21 0.24 1" condim="3"/>

    <body name="table" pos="{tx:.6f} {ty:.6f} {-self.table_half_z_m:.6f}">
      <geom name="table_top" type="box"
            size="{self.table_half_x_m:.6f} {self.table_half_y_m:.6f} {self.table_half_z_m:.6f}"
            rgba="0.62 0.51 0.38 1" class="static"/>
    </body>

    <body name="container" pos="{cx:.6f} {cy:.6f} 0">
      <geom name="container_floor" type="box"
            size="{outer_x:.6f} {outer_y:.6f} {floor_t / 2.0:.6f}"
            pos="0 0 {floor_t / 2.0:.6f}" rgba="0.25 0.42 0.62 1" class="static"/>
      <geom name="container_wall_xp" type="box"
            size="{wall / 2.0:.6f} {outer_y:.6f} {wall_h / 2.0:.6f}"
            pos="{ix + wall / 2.0:.6f} 0 {wall_cz:.6f}"
            rgba="0.29 0.48 0.70 1" class="static"/>
      <geom name="container_wall_xn" type="box"
            size="{wall / 2.0:.6f} {outer_y:.6f} {wall_h / 2.0:.6f}"
            pos="{-(ix + wall / 2.0):.6f} 0 {wall_cz:.6f}"
            rgba="0.29 0.48 0.70 1" class="static"/>
      <geom name="container_wall_yp" type="box"
            size="{ix:.6f} {wall / 2.0:.6f} {wall_h / 2.0:.6f}"
            pos="0 {iy + wall / 2.0:.6f} {wall_cz:.6f}"
            rgba="0.29 0.48 0.70 1" class="static"/>
      <geom name="container_wall_yn" type="box"
            size="{ix:.6f} {wall / 2.0:.6f} {wall_h / 2.0:.6f}"
            pos="0 {-(iy + wall / 2.0):.6f} {wall_cz:.6f}"
            rgba="0.29 0.48 0.70 1" class="static"/>
    </body>
{obstacle}{barrier}

    <body name="block" pos="{bx:.6f} {by:.6f} {block:.6f}">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box"
            size="{block:.6f} {block:.6f} {block:.6f}"
            mass="{self.block_mass_kg}" rgba="0.82 0.18 0.16 1"
            condim="6" friction="1.2 0.15 0.01"/>
    </body>

    <!-- gravcomp models the gantry's non-backdrivable drive train: the
         structure does not sag under its own weight.  Payload weight is NOT
         compensated, so carrying the block still loads the z servo. -->
    <body name="bridge" pos="0 0 0" gravcomp="1">
      <joint name="slide_x" type="slide" axis="1 0 0"
             range="{self.slide_x_range_m.low:.6f} {self.slide_x_range_m.high:.6f}"
             damping="35"/>
      <geom name="bridge_geom" size="0.02 0.26 0.012" pos="0 0 0.40" class="link"/>

      <body name="carriage" pos="0 0 0" gravcomp="1">
        <joint name="slide_y" type="slide" axis="0 1 0"
               range="{self.slide_y_range_m.low:.6f} {self.slide_y_range_m.high:.6f}"
               damping="25"/>
        <geom name="carriage_geom" size="0.024 0.024 0.014" pos="0 0 0.375" class="link"/>

        <body name="column" pos="0 0 0" gravcomp="1">
          <joint name="slide_z" type="slide" axis="0 0 1"
                 range="{self.slide_z_range_m.low:.6f} {self.slide_z_range_m.high:.6f}"
                 damping="30"/>
          <geom name="column_geom" size="0.016 0.016 0.10" pos="0 0 0.20" class="link"/>
          <geom name="wrist_geom" size="0.030 0.016 0.010" pos="0 0 0.030" class="tool"/>
          <site name="tcp" pos="0 0 0" size="0.004" rgba="0.9 0.7 0.1 1"/>

          <body name="finger_left" pos="0 0 0" gravcomp="1">
            <joint name="finger_left_slide" type="slide" axis="0 1 0"
                   range="0 {self.finger_open_m / 2.0:.6f}" damping="12"/>
            <geom name="finger_left_pad"
                  size="{pad_size}"
                  pos="0 {self.finger_half_y_m:.6f} {-self.pad_center_offset_m:.6f}"
                  mass="0.03" class="pad"/>
          </body>

          <body name="finger_right" pos="0 0 0" gravcomp="1">
            <joint name="finger_right_slide" type="slide" axis="0 -1 0"
                   range="0 {self.finger_open_m / 2.0:.6f}" damping="12"/>
            <geom name="finger_right_pad"
                  size="{pad_size}"
                  pos="0 {-self.finger_half_y_m:.6f} {-self.pad_center_offset_m:.6f}"
                  mass="0.03" class="pad"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="slide_x" class="servo"
              ctrlrange="{self.slide_x_range_m.low:.6f} {self.slide_x_range_m.high:.6f}"/>
    <position name="act_y" joint="slide_y" class="servo"
              ctrlrange="{self.slide_y_range_m.low:.6f} {self.slide_y_range_m.high:.6f}"/>
    <position name="act_z" joint="slide_z" kp="2500" kv="150" forcerange="-300 300"
              ctrlrange="{self.slide_z_range_m.low:.6f} {self.slide_z_range_m.high:.6f}"/>
    <position name="act_finger_left" joint="finger_left_slide" kp="500" kv="25"
              forcerange="-60 60" ctrlrange="0 {self.finger_open_m / 2.0:.6f}"/>
    <position name="act_finger_right" joint="finger_right_slide" kp="500" kv="25"
              forcerange="-60 60" ctrlrange="0 {self.finger_open_m / 2.0:.6f}"/>
  </actuator>
</mujoco>
"""

    def as_manifest(self) -> dict[str, Any]:
        """Reproducibility record for traces and reports."""

        ix, iy, iz = self.container_interior_bounds()
        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "length_unit": "m",
            "mass_unit": "kg",
            "frame": "table_top_z0",
            "parameters_sha256": self.content_sha256,
            "mjcf_sha256": _canonical_hash(self.to_mjcf()),
            "container_interior_bounds_m": {
                "x": ix.as_dict(),
                "y": iy.as_dict(),
                "z": iz.as_dict(),
            },
            "workspace_m": {
                "x": self.slide_x_range_m.as_dict(),
                "y": self.slide_y_range_m.as_dict(),
                "z": self.slide_z_range_m.as_dict(),
            },
        }


__all__ = ["BlockMoveScene", "Interval", "SCENE_MODEL_NAME", "SCHEMA_VERSION"]
