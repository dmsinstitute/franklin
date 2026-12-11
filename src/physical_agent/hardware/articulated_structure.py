"""Compile an agent-supplied articulated structure into Franklin geometry.

This module deliberately contains no robot morphology.  A humanoid, quadruped,
gantry, folding mechanism, or branched test article is data supplied through
the same schema: links contain parametric solids and named local frames; joints
connect those frames into a spanning tree, with optional loop closures.

The result is an ordinary :class:`Assembly`.  Existing collision, mass,
kinematics, MJCF, export, and persistence adapters therefore consume the
compiled design without a second robot-specific representation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import re
from collections import Counter, deque
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly, Mate
from .catalogue import CatalogPart, Port, density_provenance
from .solids import Solid, SolidOperation, Transform

Vector3 = tuple[float, float, float]
#: ``implicit`` is geometry defined by an equation rather than a primitive —
#: see :mod:`physical_agent.hardware.implicit`. It carries a recipe and a sample
#: spacing instead of dimensions, and meshes at compile time.
ShapeKind = Literal["box", "cylinder", "tube", "cone", "wedge", "sphere",
                    "loft",
                    "implicit"]
JointKind = Literal["fixed", "prismatic", "revolute"]
MateRole = Literal["tree", "closure"]
MassStatus = Literal["measured", "manufacturer", "declared", "estimated", "missing"]
EvidenceStatus = Literal["measured", "manufacturer", "estimated", "declared", "missing"]
GeometryStatus = Literal[
    "parametric_envelope",
    "constructive_shell",
    "imported_brep",
    "missing",
]

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _finite_vector(value: Vector3, field: str) -> Vector3:
    result = tuple(float(item) for item in value)
    if len(result) != 3 or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} must contain three finite SI values")
    return result  # type: ignore[return-value]


def _check_inertia(tensor: list[list[float]], link_id: str) -> list[list[float]]:
    """Reject a tensor that could not belong to a rigid body.

    Symmetry, a non-negative diagonal, and the triangle inequality on the
    principal moments are the cheap checks that catch a transposed export or a
    tensor given about the wrong point. They are not sufficient for physicality,
    but each one that fails is definitely wrong.
    """

    if len(tensor) != 3 or any(len(row) != 3 for row in tensor):
        raise ValueError(f"link {link_id!r} inertia_kg_m2 must be a 3x3 matrix")
    values = [[float(value) for value in row] for row in tensor]
    if not all(math.isfinite(value) for row in values for value in row):
        raise ValueError(f"link {link_id!r} inertia_kg_m2 contains a non-finite value")
    for i in range(3):
        if values[i][i] <= 0.0:
            raise ValueError(
                f"link {link_id!r} inertia_kg_m2 diagonal must be positive; "
                f"I[{i}][{i}] is {values[i][i]}"
            )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        scale = max(1.0, abs(values[i][j]), abs(values[j][i]))
        if abs(values[i][j] - values[j][i]) > 1e-9 * scale:
            raise ValueError(
                f"link {link_id!r} inertia_kg_m2 is not symmetric at "
                f"[{i}][{j}]; a transposed export is the usual cause"
            )
    ixx, iyy, izz = values[0][0], values[1][1], values[2][2]
    for a, b, c, names in (
        (ixx, iyy, izz, "Ixx + Iyy >= Izz"),
        (ixx, izz, iyy, "Ixx + Izz >= Iyy"),
        (iyy, izz, ixx, "Iyy + Izz >= Ixx"),
    ):
        if a + b < c * (1.0 - 1e-9):
            raise ValueError(
                f"link {link_id!r} inertia_kg_m2 violates the triangle "
                f"inequality ({names}); no rigid body has these moments"
            )
    return values


def _check_id(value: str, field: str = "id") -> str:
    if not _ID.fullmatch(value):
        raise ValueError(
            f"{field} {value!r} must start with a letter and contain only "
            "letters, digits, '_', '-', '.', or ':'"
        )
    return value


class StructureTransformSpec(BaseModel):
    """Rigid transform expressed at the SI boundary."""

    model_config = ConfigDict(extra="forbid")

    position_m: Vector3
    rotation_euler_xyz_rad: Vector3

    @model_validator(mode="after")
    def _finite(self) -> StructureTransformSpec:
        self.position_m = _finite_vector(self.position_m, "position_m")
        self.rotation_euler_xyz_rad = _finite_vector(
            self.rotation_euler_xyz_rad, "rotation_euler_xyz_rad"
        )
        return self

    def transform(self) -> Transform:
        return Transform(
            position_m=self.position_m,
            rotation_euler_xyz_rad=self.rotation_euler_xyz_rad,
        )


class StructureSolidSpec(BaseModel):
    """One constructive primitive in a link-local coordinate system.

    ``operation`` is what makes link geometry buildable rather than merely
    representable. ``add`` contributes material; ``cut`` removes it from
    everything declared before it, so a bolt hole, a bearing bore, a
    counterbore, or a lightening pocket is expressed in the same list as the
    stock it is cut from — no second modelling language, no decorative inset.

    A cut is honoured exactly where the geometry is real: in the mass integral,
    and in the B-rep body the kernel builds for display and export. The
    collision proxy leaves voids filled on purpose, which over-reports
    interference rather than under-reporting it.
    """

    model_config = ConfigDict(extra="forbid")

    shape: ShapeKind
    size_m: Vector3 | None = None
    radius_m: float | None = None
    inner_radius_m: float | None = None
    height_m: float | None = None
    top_radius_m: float | None = None
    position_m: Vector3
    rotation_euler_xyz_rad: Vector3
    color_hex: str = "#9AA5AF"
    #: When set, this primitive keeps its own material in the viewport even
    #: though the link has one stock material. Empty means "use the link".
    material: str = ""
    operation: SolidOperation = "add"
    #: What the cut is for, when it is a fastener hole: ``"M4"``, ``"M6"``.
    #: A cut cylinder that names a thread becomes a hole port, which is what
    #: the fastener schedule derives bolt patterns from — so declaring it here
    #: is what turns a hole in the geometry into a screw in the build guide.
    designation: str = ""
    #: Whether a cut cylinder is a clearance hole (a screw passes through) or a
    #: tapped one (a screw threads into it). Only meaningful with a designation.
    hole_kind: Literal["clearance_hole", "tapped_hole"] = "clearance_hole"
    #: ISO 286 fit for a bore, e.g. ``"H7"`` on a bearing seat. Reaches
    #: ``check_fits``, and without it a press fit is just a diameter.
    fit: str = ""
    #: For ``shape="implicit"``: the serialised field definition and the sample
    #: spacing to mesh it at. The recipe is stored rather than the mesh — a
    #: fairing is a few hundred bytes here and a million triangles once built,
    #: and keeping the definition means a dimension change regenerates the part
    #: instead of invalidating it.
    recipe: dict[str, Any] | None = None
    resolution_m: float | None = None
    #: For ``shape="loft"``: ordered cross-sections swept into a smooth body by
    #: the CAD kernel, plus the wall to shell it to. This is the representation
    #: a hull, a boom or a tapered limb segment actually wants — a shape defined
    #: by the curve through its stations rather than by a stack of primitives
    #: that meet at visible seams.
    sections: list[dict[str, Any]] | None = None
    shell_m: float = 0.0
    fillet_m: float = 0.0
    ruled: bool = False
    loft_axis: Literal["x", "y", "z"] = "z"
    #: False for a cosmetic skin: rendered and exported, invisible to physics.
    collides: bool = True
    #: Free text for the build documentation — "lightening pocket", "6001 bore".
    note: str = ""

    @model_validator(mode="after")
    def _dimensions_match_shape(self) -> StructureSolidSpec:
        self.position_m = _finite_vector(self.position_m, "position_m")
        self.rotation_euler_xyz_rad = _finite_vector(
            self.rotation_euler_xyz_rad, "rotation_euler_xyz_rad"
        )
        if not _HEX.fullmatch(self.color_hex):
            raise ValueError("color_hex must be '#RRGGBB'")

        if self.shape == "loft":
            if not self.sections or len(self.sections) < 2:
                raise ValueError(
                    "a loft needs at least two cross-sections; one section is "
                    "a face, not a body")
            return self
        if self.sections is not None:
            raise ValueError(f"{self.shape} does not use sections")

        if self.shape in {"box", "wedge"}:
            if self.size_m is None:
                raise ValueError(f"{self.shape} requires size_m")
            self.size_m = _finite_vector(self.size_m, "size_m")
            if any(value <= 0.0 for value in self.size_m):
                raise ValueError("size_m values must be positive")
        elif self.size_m is not None:
            raise ValueError(f"{self.shape} does not use size_m")

        scalar_fields = {
            "radius_m": self.radius_m,
            "inner_radius_m": self.inner_radius_m,
            "height_m": self.height_m,
            "top_radius_m": self.top_radius_m,
        }
        for name, value in scalar_fields.items():
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be a positive finite SI value")

        if self.shape in {"cylinder", "tube", "cone"}:
            if self.radius_m is None or self.height_m is None:
                raise ValueError(f"{self.shape} requires radius_m and height_m")
        elif self.radius_m is not None and self.shape != "sphere":
            raise ValueError(f"{self.shape} does not use radius_m")

        if self.shape == "sphere" and self.radius_m is None:
            raise ValueError("sphere requires radius_m")
        if self.shape == "tube":
            if self.inner_radius_m is None:
                raise ValueError("tube requires inner_radius_m")
            if self.radius_m is not None and self.inner_radius_m >= self.radius_m:
                raise ValueError("tube inner_radius_m must be smaller than radius_m")
        elif self.inner_radius_m is not None:
            raise ValueError(f"{self.shape} does not use inner_radius_m")
        if self.shape != "cone" and self.top_radius_m is not None:
            raise ValueError(f"{self.shape} does not use top_radius_m")
        if self.fit and self.operation != "cut":
            raise ValueError("a fit describes a bore; an additive primitive has none")
        if self.designation:
            if self.operation != "cut":
                raise ValueError(
                    "designation names the fastener a *cut* is for; an additive "
                    "primitive is not a hole"
                )
            if self.shape != "cylinder":
                raise ValueError(
                    f"a {self.shape} cut cannot be a fastener hole; use a "
                    "cylinder so the thread and the bore agree"
                )
        return self

    def hole_port(self, index: int) -> Port | None:
        """This cut as a machined-feature port.

        Every cylindrical cut becomes a port, not only the ones naming a
        thread. A cut with a ``designation`` is a fastener hole and drives the
        bolt-pattern derivation; one without is a plain bore — a bearing seat, a
        dowel hole, a clearance for a shaft — and it still has to reach the
        drill schedule and the drawing.

        That distinction was previously the difference between visible and
        invisible: emitting a port only for threaded cuts meant a 28 mm H7
        bearing seat, the most expensive and tightest-toleranced feature on a
        bracket, appeared in the mass integral and the B-rep and in *no*
        manufacturing document at all. A shop would have quoted the plate
        without it.
        """

        if self.operation != "cut" or self.shape != "cylinder":
            return None
        parameters: dict[str, Any] = {
            "diameter_m": (self.radius_m or 0.0) * 2.0,
            "depth_m": self.height_m or 0.0,
            "hole_status": "modelled",
            "note": self.note,
        }
        if self.fit:
            parameters["fit"] = self.fit
        return Port(
            id=f"hole_{index + 1}" if self.designation else f"bore_{index + 1}",
            # A bore is not a fastener hole. Keeping the kinds apart is what
            # stops `derive_bolt_patterns` trying to put a screw through a
            # bearing seat.
            kind=self.hole_kind if self.designation else "bore",
            transform=Transform(
                position_m=self.position_m,
                rotation_euler_xyz_rad=self.rotation_euler_xyz_rad,
            ),
            designation=self.designation,
            parameters=parameters,
        )

    def solid(self, material: str) -> Solid:
        if self.shape == "loft":
            from .kernel_features import Section, loft_body
            from .solids import Mesh

            sections = [Section(**item) for item in (self.sections or [])]
            mesh, _report = loft_body(
                sections=sections, ruled=self.ruled, fillet_m=self.fillet_m,
                shell_m=self.shell_m, axis=self.loft_axis)
            if mesh is None:
                raise ValueError(
                    f"the kernel could not loft {self.note or 'this body'!r} "
                    "through its sections; check that the stations increase "
                    "and the widths are positive")
            built = Solid(
                shape="mesh", faceted=mesh, material=self.material.strip() or material,
                color_hex=self.color_hex,
                transform=Transform(
                    position_m=self.position_m,
                    rotation_euler_xyz_rad=self.rotation_euler_xyz_rad),
                operation=self.operation, collides=self.collides,
                recipe={"op": "kernel_loft",
                        "sections": [item.as_dict() for item in sections],
                        "shell_m": self.shell_m, "fillet_m": self.fillet_m,
                        "ruled": self.ruled, "axis": self.loft_axis})
            return built

        if self.shape == "implicit":
            # Equation-defined geometry is stored as its RECIPE, not its mesh.
            # A fairing is a few hundred bytes of parameters here and a million
            # triangles once meshed; keeping the definition means a document
            # stays readable and a dimension change regenerates the part rather
            # than invalidating it — the same reason the sculpt tree is stored
            # as operations rather than as vertices.
            from .implicit import from_recipe, solid as implicit_solid

            if not self.recipe:
                raise ValueError(
                    f"solid {self.note or 'implicit'!r} is declared implicit "
                    "and carries no recipe; there is nothing to build")
            built = implicit_solid(
                from_recipe(self.recipe),
                resolution_m=self.resolution_m or 0.002,
                colour=self.color_hex, material=self.material.strip() or material)
            built.transform = Transform(
                position_m=self.position_m,
                rotation_euler_xyz_rad=self.rotation_euler_xyz_rad)
            built.operation = self.operation
            built.collides = self.collides
            return built

        return Solid(
            shape=self.shape,
            size_m=self.size_m,
            radius_m=self.radius_m,
            inner_radius_m=self.inner_radius_m,
            height_m=self.height_m,
            top_radius_m=self.top_radius_m,
            transform=Transform(
                position_m=self.position_m,
                rotation_euler_xyz_rad=self.rotation_euler_xyz_rad,
            ),
            color_hex=self.color_hex,
            material=self.material.strip() or material,
            operation=self.operation,
            collides=self.collides,
        )


class StructureSiteSpec(BaseModel):
    """A named frame on a link; local +Z is the mating/joint axis."""

    model_config = ConfigDict(extra="forbid")

    id: str
    position_m: Vector3
    x_axis: Vector3
    z_axis: Vector3
    interface_class: str = "generic_face"
    mount_envelope_radius_m: float | None = None
    mount_envelope_depth_m: float | None = None
    tolerance_m: float | None = None
    load_limit_force_n: float | None = None
    load_limit_moment_nm: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_frame(self) -> StructureSiteSpec:
        _check_id(self.id, "site id")
        self.position_m = _finite_vector(self.position_m, "position_m")
        self.x_axis = _finite_vector(self.x_axis, "x_axis")
        self.z_axis = _finite_vector(self.z_axis, "z_axis")
        # from_basis normalises and orthogonalises, but rejects a degenerate
        # frame.  Do this at schema validation, before any design is mutated.
        Transform.from_basis(self.x_axis, self.z_axis, self.position_m)
        for value, field in (
            (self.mount_envelope_radius_m, "mount_envelope_radius_m"),
            (self.mount_envelope_depth_m, "mount_envelope_depth_m"),
            (self.tolerance_m, "tolerance_m"),
            (self.load_limit_force_n, "load_limit_force_n"),
            (self.load_limit_moment_nm, "load_limit_moment_nm"),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"site {self.id!r} {field} must be positive and finite")
        return self

    def port(self) -> Port:
        kind = "cable_exit" if self.interface_class == "cable_exit" else "face"
        return Port(
            id=self.id,
            kind=kind,
            transform=Transform.from_basis(
                self.x_axis,
                self.z_axis,
                self.position_m,
            ),
            parameters={
                "frame_status": "agent_specified",
                "position_unit": "m",
                "axis_unit": "dimensionless",
                "interface_class": self.interface_class,
                "mount_envelope_radius_m": self.mount_envelope_radius_m,
                "mount_envelope_depth_m": self.mount_envelope_depth_m,
                "tolerance_m": self.tolerance_m,
                "load_limit_force_n": self.load_limit_force_n,
                "load_limit_moment_nm": self.load_limit_moment_nm,
                "metadata": self.metadata,
            },
        )


class StructureLinkSpec(BaseModel):
    """One rigid body in the agent-supplied structure graph.

    Geometry comes from one of two places, and they are the same object seen
    from two directions:

    * ``solids`` — a constructive primitive list, additive and subtractive.
      Fast to author, exact to weigh, and buildable once it has holes in it.
    * ``part_design`` — a full sketch-and-feature tree, the same
      :class:`~physical_agent.hardware.features.PartDesign` that
      ``model_custom_part`` authors. Use it when the part needs profiles,
      revolves, fillets, or constrained sketches.

    Before this, a featured part and a link in the joint graph were separate
    subsystems: you could model a real part *or* put a body in the kinematic
    tree, never both, and the featured one could not be a link. A link that
    supplies ``part_design`` now gets true B-rep geometry, the exact mass
    integral over it, and its hole ports — while keeping its sites, its joints,
    and its place in the tree.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    material: str
    #: Constructive primitives. May be empty when ``part_design`` supplies the
    #: geometry instead; exactly one of the two must be present.
    solids: list[StructureSolidSpec] = Field(default_factory=list)
    #: A feature tree that builds this link. Mutually exclusive with ``solids``.
    part_design: dict[str, Any] | None = None
    sites: list[StructureSiteSpec] = Field(default_factory=list)
    mass_kg: float | None = None
    mass_status: MassStatus = "missing"
    #: Inertia about the link centre of mass, kg·m², row-major 3x3. Supplied
    #: when the author has it from CAD or from a swing test; an envelope's
    #: sampled tensor is not the mass distribution of the real part.
    inertia_kg_m2: list[list[float]] | None = None
    inertia_status: EvidenceStatus = "missing"
    centre_of_mass_m: Vector3 | None = None
    geometry_status: GeometryStatus = "parametric_envelope"
    #: What kind of thing this link is. Hardcoding "custom" here meant a
    #: machine built through this compiler could never contain a catalogue
    #: component: every link came out bespoke, so `check_bearings` found no
    #: bearings, the actuator checks found no motors, and the part list was a
    #: page of one-off parts. A joint that names 7204B has to be able to say so.
    category: str = "custom"
    #: Catalogue designation when this link IS a standard part — "7204B".
    designation: str = ""
    manufacturing_process: str = ""
    tolerance_m: float | None = None
    tolerance_status: EvidenceStatus = "missing"
    load_rating_force_n: float | None = None
    load_rating_moment_nm: float | None = None
    load_rating_status: EvidenceStatus = "missing"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_link(self) -> StructureLinkSpec:
        _check_id(self.id, "link id")
        if not self.name.strip():
            raise ValueError(f"link {self.id!r} needs a name")
        if not self.material.strip():
            raise ValueError(f"link {self.id!r} needs an explicit material")
        if bool(self.solids) == bool(self.part_design):
            raise ValueError(
                f"link {self.id!r} needs exactly one geometry source: either "
                "'solids' (constructive primitives) or 'part_design' (a "
                "feature tree), not both and not neither"
            )
        if self.solids:
            if all(item.operation == "cut" for item in self.solids):
                raise ValueError(
                    f"link {self.id!r} is made only of cuts; there is nothing "
                    "to remove material from"
                )
            if self.solids[0].operation == "cut":
                raise ValueError(
                    f"link {self.id!r} starts with a cut; declare the stock "
                    "before the features taken out of it"
                )
        if self.inertia_kg_m2 is not None:
            _check_inertia(self.inertia_kg_m2, self.id)
            if self.inertia_status == "missing":
                raise ValueError(
                    f"link {self.id!r} supplies inertia_kg_m2 but marks it missing"
                )
            if self.mass_kg is None:
                raise ValueError(
                    f"link {self.id!r} supplies an inertia tensor without a "
                    "mass_kg; the two must be declared together or the tensor "
                    "cannot be checked for consistency"
                )
        elif self.inertia_status != "missing":
            raise ValueError(
                f"link {self.id!r} declares inertia_status="
                f"{self.inertia_status!r} without an inertia tensor"
            )
        if self.centre_of_mass_m is not None:
            self.centre_of_mass_m = _finite_vector(
                self.centre_of_mass_m, "centre_of_mass_m"
            )
        duplicates = [
            item for item, count in Counter(site.id for site in self.sites).items() if count > 1
        ]
        if duplicates:
            raise ValueError(f"link {self.id!r} has duplicate sites {duplicates}")
        if self.mass_kg is not None:
            if not math.isfinite(self.mass_kg) or self.mass_kg <= 0.0:
                raise ValueError(f"link {self.id!r} mass_kg must be positive and finite")
            if self.mass_status == "missing":
                raise ValueError(f"link {self.id!r} supplies mass_kg but mass_status is missing")
        elif self.mass_status != "missing":
            raise ValueError(
                f"link {self.id!r} declares mass_status={self.mass_status!r} without mass_kg"
            )
        if self.tolerance_m is not None:
            if not math.isfinite(self.tolerance_m) or self.tolerance_m <= 0.0:
                raise ValueError(f"link {self.id!r} tolerance_m must be positive and finite")
            if self.tolerance_status == "missing":
                raise ValueError(
                    f"link {self.id!r} supplies tolerance_m but tolerance_status is missing"
                )
        elif self.tolerance_status != "missing":
            raise ValueError(
                f"link {self.id!r} declares tolerance_status="
                f"{self.tolerance_status!r} without tolerance_m"
            )
        ratings = (self.load_rating_force_n, self.load_rating_moment_nm)
        for value, field in zip(
            ratings,
            ("load_rating_force_n", "load_rating_moment_nm"),
            strict=True,
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"link {self.id!r} {field} must be positive and finite")
        if any(value is not None for value in ratings):
            if self.load_rating_status == "missing":
                raise ValueError(f"link {self.id!r} supplies a load rating but marks it missing")
        elif self.load_rating_status != "missing":
            raise ValueError(
                f"link {self.id!r} declares load_rating_status="
                f"{self.load_rating_status!r} without a load rating"
            )
        return self

    def part(self, structure_id: str) -> CatalogPart:
        provenance = density_provenance(self.material)
        density = provenance["density_kg_m3"]
        computed_mass_status = (
            self.mass_status
            if self.mass_kg is not None
            else "estimated_from_geometry_and_material_density"
            if density is not None
            else "missing"
        )
        geometry = self._geometry(structure_id)
        parameters: dict[str, Any] = {
            "builder": "articulated_structure_link",
            "link_id": self.id,
            "geometry_status": geometry["geometry_status"],
            "geometry_source": geometry["geometry_source"],
            "length_unit": "m",
            "angle_unit": "rad",
            "mass_unit": "kg",
            "mass_status": computed_mass_status,
            "material_density_kg_m3": density,
            "material_density_status": provenance["density_status"],
            "resolved_material": provenance.get("resolved_material"),
            "procurement": "fabricate",
            "manufacturing_process": self.manufacturing_process or "missing",
            "tolerance_m": self.tolerance_m,
            "tolerance_status": self.tolerance_status,
            "load_rating_force_n": self.load_rating_force_n,
            "load_rating_moment_nm": self.load_rating_moment_nm,
            "load_rating_status": self.load_rating_status,
            "metadata": self.metadata,
        }
        parameters.update(geometry["parameters"])
        if self.inertia_kg_m2 is not None:
            parameters["inertia_kg_m2"] = [
                [float(value) for value in row] for row in self.inertia_kg_m2
            ]
            parameters["inertia_status"] = self.inertia_status
        if self.centre_of_mass_m is not None:
            parameters["centre_of_mass_m"] = list(self.centre_of_mass_m)

        return CatalogPart(
            id=f"{structure_id}.{self.id}",
            name=self.name,
            category=self.category,
            standard=self.designation or geometry["standard"],
            material=self.material,
            solids=geometry["solids"],
            display_mesh=geometry["display_mesh"],
            ports=[*geometry["ports"], *(item.port() for item in self.sites)],
            parameters=parameters,
            mass_kg=self.mass_kg,
        )

    def _geometry(self, structure_id: str) -> dict[str, Any]:
        """Build this link's geometry from whichever source it declared.

        A feature tree is built by the same compiler ``model_custom_part`` uses,
        so a link and an authored part are one object rather than two
        subsystems. A constructive primitive list with cuts in it is replayed
        against the kernel for a true display body; without a kernel the link
        still compiles from its primitives, with ``kernel_status`` saying so —
        the mass integral honours the cuts either way, and the collision proxy
        is documented as conservative.
        """

        if self.part_design is not None:
            from .features import PartDesign, build_part_design

            design = PartDesign.model_validate(
                {**self.part_design, "id": f"{structure_id}.{self.id}",
                 "material": self.material}
            )
            built, report = build_part_design(design)
            if built is None:
                raise ValueError(
                    f"link {self.id!r} feature tree failed to build: {report.failure}"
                )
            return {
                "solids": list(built.solids),
                "display_mesh": built.display_mesh,
                "ports": list(built.ports),
                "standard": "agent-supplied feature tree",
                "geometry_status": "imported_brep",
                "geometry_source": "part_design_feature_tree",
                "parameters": {
                    "part_design_sha256": design.content_sha256,
                    "feature_count": len(design.features),
                    "modelled_volume_m3": report.volume_m3,
                    "mesh_closed": built.parameters.get("mesh_closed", False),
                    "mesh_volume_m3": report.volume_m3,
                    "collision_status": "estimated",
                    "collision_kind": "aabb",
                    "kernel_status": "built",
                    "kernel_version": report.kernel_version,
                    "feature_steps": report.steps,
                },
            }

        solids = [item.solid(self.material) for item in self.solids]
        cuts = [item for item in self.solids if item.operation == "cut"]
        hole_ports = [
            port
            for port in (
                item.hole_port(index) for index, item in enumerate(self.solids)
            )
            if port is not None
        ]
        parameters: dict[str, Any] = {
            "subtractive_primitive_count": len(cuts),
            "hole_port_count": len(hole_ports),
            "cut_notes": [item.note for item in cuts if item.note],
        }
        display_mesh = None
        # Mesh solids (equation-defined skins) never reach the constructive
        # kernel; they are already tessellated and must be merged into the
        # display mesh directly or they will not render.
        skins = [item.faceted for item in solids
                 if getattr(item, "shape", "") == "mesh" and item.faceted]
        geometry_status = self.geometry_status
        standard = (
            "agent-supplied constructive structural shell"
            if self.geometry_status == "constructive_shell"
            else "agent-supplied parametric structural envelope"
        )
        if not cuts:
            parameters["kernel_status"] = "not_required"
            parameters["skin_mesh_count"] = len(skins)
            return {
                "solids": solids,
                "display_mesh": _merge_display(None, skins),
                "ports": hole_ports,
                "standard": standard,
                "geometry_status": geometry_status,
                "geometry_source": "agent_specification",
                "parameters": parameters,
            }

        standard = "agent-supplied constructive structural body"
        from .constructive import build_constructive_body, mesh_is_closed
        from .features import CadUnavailable

        try:
            display_mesh, report = build_constructive_body(solids)
        except CadUnavailable as exc:
            # The design is still valid and still weighs the right amount; only
            # the true surface is unavailable. Say which, rather than pretend.
            parameters["kernel_status"] = "unavailable"
            parameters["kernel_detail"] = str(exc)
            parameters["display_status"] = "primitive_union_without_voids"
            parameters["skin_mesh_count"] = len(skins)
            return {
                "solids": solids,
                "display_mesh": _merge_display(None, skins),
                "ports": hole_ports,
                "standard": standard,
                "geometry_status": "constructive_shell",
                "geometry_source": "agent_specification",
                "parameters": parameters,
            }

        if not report.built or display_mesh is None:
            raise ValueError(
                f"link {self.id!r} constructive geometry failed to build: "
                f"{report.failure}"
            )
        parameters.update(
            {
                "kernel_status": "built",
                "kernel_version": report.kernel_version,
                "modelled_volume_m3": report.volume_m3,
                "removed_volume_m3": report.removed_volume_m3,
                "mesh_volume_m3": report.volume_m3,
                "mesh_closed": mesh_is_closed(display_mesh),
                "display_status": "brep_tessellated",
                "skin_mesh_count": len(skins),
                "display_triangle_count": display_mesh.triangle_count,
                "collision_status": "estimated",
                "collision_kind": "primitive_union_without_voids",
                "constructive_steps": report.steps,
                "ineffective_cuts": [
                    item["index"]
                    for item in report.steps
                    if item["operation"] == "cut" and not item["changed"]
                ],
            }
        )
        return {
            "solids": solids,
            "display_mesh": _merge_display(display_mesh, skins),
            "ports": hole_ports,
            "standard": standard,
            "geometry_status": "constructive_shell",
            "geometry_source": "agent_specification",
            "parameters": parameters,
        }


class StructureJointSpec(BaseModel):
    """A tree edge or loop-closure edge between two named link frames."""

    model_config = ConfigDict(extra="forbid")

    id: str
    parent: str
    parent_site: str
    child: str
    child_site: str
    kind: JointKind
    role: MateRole = "tree"
    limits: tuple[float, float]
    pose: float
    roll_rad: float = 0.0
    offset_m: float = 0.0
    slide_m: tuple[float, float] = (0.0, 0.0)

    @model_validator(mode="after")
    def _valid_joint(self) -> StructureJointSpec:
        _check_id(self.id, "joint id")
        for value, field in (
            (self.parent, "parent"),
            (self.parent_site, "parent_site"),
            (self.child, "child"),
            (self.child_site, "child_site"),
        ):
            _check_id(value, field)
        if self.parent == self.child:
            raise ValueError(f"joint {self.id!r} cannot join a link to itself")
        low, high = (float(item) for item in self.limits)
        values = [low, high, self.pose, self.roll_rad, self.offset_m, *self.slide_m]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"joint {self.id!r} contains a non-finite value")
        self.limits = (low, high)
        self.slide_m = (float(self.slide_m[0]), float(self.slide_m[1]))
        if self.kind == "fixed":
            if self.limits != (0.0, 0.0) or self.pose != 0.0:
                raise ValueError(f"fixed joint {self.id!r} must have zero limits and pose")
        else:
            if high <= low:
                raise ValueError(f"joint {self.id!r} limits must have positive range")
            if not low <= self.pose <= high:
                raise ValueError(f"joint {self.id!r} pose {self.pose} is outside {self.limits}")
        return self


class ArticulatedStructureSpec(BaseModel):
    """Transport-neutral physical IR for a branched rigid-link structure."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    description: str = ""
    root_link: str
    root_transform: StructureTransformSpec
    free_standing: bool
    links: list[StructureLinkSpec] = Field(min_length=1)
    joints: list[StructureJointSpec] = Field(default_factory=list)
    source_units: dict[str, Literal["m", "rad", "kg"]] = Field(
        default_factory=lambda: {"length": "m", "angle": "rad", "mass": "kg"}
    )

    @model_validator(mode="after")
    def _valid_topology(self) -> ArticulatedStructureSpec:
        _check_id(self.id, "structure id")
        _check_id(self.root_link, "root_link")
        if not self.name.strip():
            raise ValueError("structure name cannot be empty")
        if self.source_units != {"length": "m", "angle": "rad", "mass": "kg"}:
            raise ValueError("articulated structure input is normalised to m, rad, and kg")

        link_ids = [link.id for link in self.links]
        duplicate_links = [item for item, count in Counter(link_ids).items() if count > 1]
        if duplicate_links:
            raise ValueError(f"duplicate link ids {duplicate_links}")
        if self.root_link not in link_ids:
            raise ValueError(f"root_link {self.root_link!r} is not in links")

        joint_ids = [joint.id for joint in self.joints]
        duplicate_joints = [item for item, count in Counter(joint_ids).items() if count > 1]
        if duplicate_joints:
            raise ValueError(f"duplicate joint ids {duplicate_joints}")

        links = {link.id: link for link in self.links}
        tree_parent: dict[str, str] = {}
        for joint in self.joints:
            if joint.parent not in links or joint.child not in links:
                raise ValueError(
                    f"joint {joint.id!r} references missing link {joint.parent!r}->{joint.child!r}"
                )
            parent_sites = {site.id for site in links[joint.parent].sites}
            child_sites = {site.id for site in links[joint.child].sites}
            if joint.parent_site not in parent_sites:
                raise ValueError(
                    f"joint {joint.id!r} references missing site {joint.parent}.{joint.parent_site}"
                )
            if joint.child_site not in child_sites:
                raise ValueError(
                    f"joint {joint.id!r} references missing site {joint.child}.{joint.child_site}"
                )
            if joint.role == "tree":
                if joint.child == self.root_link:
                    raise ValueError("root_link cannot be the child of a tree joint")
                if joint.child in tree_parent:
                    raise ValueError(f"link {joint.child!r} has more than one tree parent")
                tree_parent[joint.child] = joint.parent

        expected_children = set(link_ids) - {self.root_link}
        missing = sorted(expected_children - set(tree_parent))
        if missing:
            raise ValueError(f"non-root links without a tree parent: {missing}")

        for link_id in expected_children:
            seen: set[str] = set()
            cursor = link_id
            while cursor != self.root_link:
                if cursor in seen:
                    raise ValueError(f"tree joints contain a cycle through {cursor!r}")
                seen.add(cursor)
                parent = tree_parent.get(cursor)
                if parent is None:
                    raise ValueError(
                        f"link {link_id!r} is disconnected from root {self.root_link!r}"
                    )
                cursor = parent
        return self

    @property
    def content_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def _site(link: StructureLinkSpec, site_id: str) -> StructureSiteSpec:
    return next(item for item in link.sites if item.id == site_id)


def _convention_findings(specification: Any, assembly: Any) -> list[dict[str, Any]]:
    """Catch the two ways a spec compiles cleanly and describes a different machine.

    Both are consequences of documented conventions, and both are silent: the
    structure passes topology, mass and interface checks, exports valid MJCF,
    and simulates. The machine is simply not the one that was written down.

    *Frame mismatch.* A joint's axis is its site's local z. Mating two sites
    whose frames differ rotates the child by the difference — so a limb built
    with a pitch-framed socket on a yaw-framed parent comes out ninety degrees
    away, and its whole subtree with it.

    *Mate parity.* Ports mate face to face, which is correct for mating
    surfaces and means a child's local -Z points back up the chain its parent's
    pointed down. Offsets therefore alternate sign with depth, and a serial
    limb authored with a constant sign folds back on itself.

    Neither is reported as an error, because both are legal: a deliberately
    reoriented joint is exactly a frame change. They are reported as "you may
    not have built what you meant", with the consequence measured.
    """

    findings: list[dict[str, Any]] = []
    links = {link.id: link for link in getattr(specification, "links", [])}
    sites = {
        (link.id, site.id): site
        for link in links.values() for site in getattr(link, "sites", [])
    }

    for joint in getattr(specification, "joints", []):
        parent = sites.get((joint.parent, joint.parent_site))
        child = sites.get((joint.child, joint.child_site))
        if parent is None or child is None:
            continue
        parent_axis = tuple(round(float(v), 6) for v in parent.z_axis)
        child_axis = tuple(round(float(v), 6) for v in child.z_axis)
        if parent_axis == child_axis:
            continue
        dot = sum(a * b for a, b in zip(parent_axis, child_axis))
        magnitude = (sum(a * a for a in parent_axis) ** 0.5
                     * sum(b * b for b in child_axis) ** 0.5)
        angle = math.degrees(math.acos(
            max(-1.0, min(1.0, dot / magnitude)))) if magnitude else 0.0
        findings.append({
            "code": "joint_site_frames_differ",
            "joint": joint.id, "parent": joint.parent, "child": joint.child,
            "rotation_deg": round(angle, 2),
            "detail": (
                f"joint {joint.id!r} mates a site whose z is {parent_axis} to "
                f"one whose z is {child_axis}. The axis comes from the site's "
                f"z, so {joint.child!r} and everything below it is rotated "
                f"{angle:.0f} degrees relative to {joint.parent!r}. That is "
                "correct if you meant to change axis here, and is otherwise "
                "why a limb points the wrong way."),
        })

    try:
        placements = assembly.solve(None)
    except Exception:
        return findings

    # A limb straight at its nominal pose has no workspace. This is separate
    # from every other check and passes all of them: the structure is sound,
    # the mass is right, the interfaces fit, the machine stands on the floor —
    # and it cannot move, because a fully extended chain is at a kinematic
    # singularity where any displacement demands more length than it has.
    # It bit a quadruped whose legs summed to exactly its stance height, and
    # the symptom was every foothold reporting unreachable by a millimetre.
    parents = {joint.child: joint.parent
               for joint in getattr(specification, "joints", [])}
    children: dict[str, list[str]] = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)

    for link_id in links:
        if children.get(link_id):
            continue  # only tips: a link with children is mid-chain
        chain: list[str] = [link_id]
        walker = link_id
        # Walk up to the nearest branch point, which is where this limb hangs.
        while walker in parents:
            parent = parents[walker]
            chain.append(parent)
            if len(children.get(parent, ())) > 1 or parent not in parents:
                break
            walker = parent
        if len(chain) < 3:
            continue  # not a limb, just an attachment

        # Measure the limb, not the limb plus its mounting offset. The last
        # entry is the branch point the limb hangs off, and including it folds
        # a lateral hip offset into the ratio — enough to make a fully
        # extended leg read as 79% extended and pass.
        limb = chain[:-1] if len(chain) > 2 else chain
        base, tip = limb[-1], limb[0]
        if base not in placements or tip not in placements:
            continue
        # Straight-line span, and the length the chain could reach if unfolded.
        span = math.dist(
            [float(v) for v in placements[base].position_m],
            [float(v) for v in placements[tip].position_m])
        unfolded = 0.0
        for near, far in zip(limb, limb[1:]):
            if near in placements and far in placements:
                unfolded += math.dist(
                    [float(v) for v in placements[near].position_m],
                    [float(v) for v in placements[far].position_m])
        if unfolded <= 1e-9:
            continue
        extension = span / unfolded
        if extension >= 0.97:
            findings.append({
                "code": "limb_straight_at_nominal_pose",
                "tip": tip, "base": base, "links_in_chain": len(limb),
                "extension_fraction": round(extension, 4),
                "span_m": round(span, 4), "unfolded_m": round(unfolded, 4),
                "detail": (
                    f"the chain from {base!r} to {tip!r} is {extension:.1%} "
                    f"extended at the nominal pose ({span:.3f} m of a possible "
                    f"{unfolded:.3f} m). A straight limb is at a singularity "
                    "and has no workspace: any commanded displacement needs "
                    "more length than the chain has, so inverse kinematics "
                    "will miss every target by a small amount and the machine "
                    "cannot take a step. Give the joints a non-zero nominal "
                    "pose — bending it is what creates the workspace — and "
                    "lower the root to match."),
            })

    # A nominal pose whose own links intersect is not a pose. Every other check
    # passes on it: the topology is a tree, the mates are compatible, the mass
    # is right, the machine is on the floor and no limb is straight. Then the
    # physics engine resolves 20 mm of thigh inside the chassis as a constraint
    # violation and ejects the machine upward at several metres per second, and
    # what gets reported three layers away is a balance controller demanding
    # thousands of newton-metres. The design does not need a better controller;
    # it needs a pose in which the parts do not occupy the same space.
    try:
        from .path_planning import collisions_at

        touching = collisions_at(assembly, {})
    except Exception:
        touching = []
    for pair in touching[:12]:
        findings.append({
            "code": "self_intersecting_nominal_pose",
            "pair": pair,
            "detail": (
                f"{pair} overlap at the nominal pose. A physics engine resolves "
                "an initial interpenetration by pushing the parts apart, which "
                "launches the machine rather than settling it — so this "
                "presents downstream as a balance or torque failure and not as "
                "a geometry one. Change the nominal joint values until the "
                "parts clear, or move the interfering geometry."),
        })

    if getattr(specification, "free_standing", False):
        lowest = None
        for link_id, transform in placements.items():
            link = links.get(link_id)
            if link is None:
                continue
            base = float(transform.position_m[2])
            for solid in getattr(link, "solids", []):
                half = 0.0
                size = getattr(solid, "size_m", None)
                radius = getattr(solid, "radius_m", None)
                height = getattr(solid, "height_m", None)
                if size is not None:
                    half = abs(float(size[2])) / 2.0
                elif radius is not None:
                    half = max(abs(float(radius)),
                               abs(float(height)) / 2.0 if height else 0.0)
                bottom = base + float(solid.position_m[2]) - half
                if lowest is None or bottom < lowest[0]:
                    lowest = (bottom, link_id)
        if lowest is not None and abs(lowest[0]) > 0.02:
            findings.append({
                "code": "free_standing_not_on_the_floor",
                "link": lowest[1],
                "clearance_m": round(lowest[0], 4),
                "detail": (
                    f"this assembly is free-standing, but its lowest geometry "
                    f"({lowest[1]!r}) sits {lowest[0]:+.3f} m from the floor. "
                    + ("It will be dropped, and a balance controller will "
                       "saturate on an empty contact set until it lands."
                       if lowest[0] > 0 else
                       "It starts intersecting the floor, and contact forces "
                       "will be resolved from an initial penetration.")
                    + " A limb that folds the wrong way shows up here first: "
                    "ports mate face to face, so offsets alternate sign with "
                    "depth along a serial chain."),
            })

    return findings



def _merge_display(base: Any, extras: list[Any]) -> Any:
    """Fold mesh solids into the display mesh the viewer actually reads.

    Geometry lives in ``solids``; the viewer reads ``part.display_mesh``, and
    the constructive kernel only ever put the *cut* primitives there. An
    equation-defined skin therefore existed in the model, meshed correctly,
    passed every check, and was invisible — the studio fell back to the
    collision proxy and drew the plain box underneath it. Crossing that
    boundary is what makes the surface visible.
    """

    from .solids import Mesh

    meshes = [m for m in ([base] if base is not None else []) + extras
              if m is not None and m.triangles]
    if not meshes:
        return None
    vertices: list[Any] = []
    triangles: list[Any] = []
    normals: list[Any] = []
    for m in meshes:
        shift = len(vertices)
        vertices.extend(m.vertices)
        triangles.extend((a + shift, b + shift, c + shift)
                         for a, b, c in m.triangles)
        if m.normals and len(m.normals) == len(m.vertices):
            normals.extend(m.normals)
        else:
            normals.extend([(0.0, 0.0, 1.0)] * len(m.vertices))
    return Mesh(vertices=vertices, triangles=triangles, normals=normals)


@gated("articulated_structure.compile_articulated_structure")
def compile_articulated_structure(
    specification: ArticulatedStructureSpec | dict[str, Any],
) -> tuple[Assembly, dict[str, Any]]:
    """Validate and atomically compile one generic articulated structure."""

    spec = (
        specification
        if isinstance(specification, ArticulatedStructureSpec)
        else ArticulatedStructureSpec.model_validate(specification)
    )
    assembly = Assembly(
        id=spec.id,
        name=spec.name,
        description=spec.description,
        free_standing=spec.free_standing,
    )
    for link in spec.links:
        assembly.add(
            link.id,
            link.part(spec.id),
            world_transform=(
                spec.root_transform.transform() if link.id == spec.root_link else None
            ),
        )
    for joint in spec.joints:
        assembly.mate(
            joint.child,
            joint.child_site,
            joint.parent,
            joint.parent_site,
            roll_rad=joint.roll_rad,
            offset_m=joint.offset_m,
            slide_m=joint.slide_m,
            joint=joint.kind,
            joint_axis="z",
            limits=joint.limits,
            pose=joint.pose,
            role=joint.role,
        )

    # Solve the fully built temporary assembly before exposing it to a session.
    assembly.solve()
    findings = assembly.check_interfaces()
    if not all(item.passed for item in findings):
        failures = [item.detail for item in findings if not item.passed]
        raise ValueError(f"compiled structure has incompatible interfaces: {failures}")

    assembly.parameter_records["articulated_structure"] = {
        "schema_version": spec.schema_version,
        "specification_sha256": spec.content_sha256,
        "root_link": spec.root_link,
        "joint_records": [
            {
                "id": item.id,
                "parent": item.parent,
                "parent_site": item.parent_site,
                "child": item.child,
                "child_site": item.child_site,
                "role": item.role,
            }
            for item in spec.joints
        ],
        "source_units": spec.source_units,
        "compiler": "physical_agent.hardware.articulated_structure",
        "compiler_status": "deterministic",
        "geometry_status": "parametric_envelope",
        "structural_analysis_status": "not_run",
        "closure_analysis_status": (
            "not_run" if any(item.role == "closure" for item in spec.joints) else "not_applicable"
        ),
    }
    report = inspect_articulated_structure(assembly, spec)
    report["specification_sha256"] = spec.content_sha256
    return assembly, report


def _mate_payload(assembly: Assembly, mate: Mate) -> dict[str, Any]:
    records = assembly.parameter_records.get("articulated_structure", {}).get("joint_records", [])
    source = next(
        (
            item
            for item in records
            if item.get("parent") == mate.parent
            and item.get("parent_site") == mate.parent_port
            and item.get("child") == mate.child
            and item.get("child_site") == mate.child_port
            and item.get("role") == mate.role
        ),
        None,
    )
    parent_port = assembly.instance(mate.parent).part.port(mate.parent_port)
    axis = parent_port.transform.matrix[:3, 2]
    return {
        "joint_id": None if source is None else source.get("id"),
        "parent": mate.parent,
        "parent_site": mate.parent_port,
        "child": mate.child,
        "child_site": mate.child_port,
        "kind": mate.joint,
        "role": mate.role,
        "joint_axis": mate.joint_axis,
        "limits": list(mate.limits),
        "pose": mate.pose,
        "axis_in_parent_link": [float(value) for value in axis],
        "axis_unit": "dimensionless",
        "limit_unit": (
            "none" if mate.joint == "fixed" else "rad" if mate.joint == "revolute" else "m"
        ),
    }


@gated("physical_agent.hardware.articulated_structure.inspect_articulated_structure")
def inspect_articulated_structure(assembly: Assembly,
                                  specification: Any = None) -> dict[str, Any]:
    """Return deterministic topology and evidence status for any Assembly."""

    ids = [item.instance_id for item in assembly.instances]
    anchors = [item.instance_id for item in assembly.instances if item.world_transform is not None]
    tree = assembly.tree_mates()
    closures = assembly.closure_mates()
    children: dict[str, list[str]] = {item: [] for item in ids}
    parent_by_child: dict[str, Mate] = {}
    topology_errors: list[str] = []

    if not ids:
        topology_errors.append("assembly has no links")
    if len(anchors) != 1 and ids:
        topology_errors.append(f"expected exactly one root anchor, found {len(anchors)}")
    for mate in tree:
        if mate.parent not in children or mate.child not in children:
            topology_errors.append(
                f"tree mate references missing link {mate.parent!r}->{mate.child!r}"
            )
            continue
        if mate.child in parent_by_child:
            topology_errors.append(f"link {mate.child!r} has multiple tree parents")
            continue
        parent_by_child[mate.child] = mate
        children[mate.parent].append(mate.child)

    root = anchors[0] if len(anchors) == 1 else None
    depths: dict[str, int] = {}
    if root is not None:
        queue: deque[tuple[str, int]] = deque([(root, 0)])
        while queue:
            node, depth = queue.popleft()
            if node in depths:
                topology_errors.append(f"tree cycle reaches {node!r}")
                continue
            depths[node] = depth
            queue.extend((child, depth + 1) for child in children.get(node, []))
        disconnected = sorted(set(ids) - set(depths))
        if disconnected:
            topology_errors.append(f"links disconnected from root: {disconnected}")
    if root in parent_by_child:
        topology_errors.append("root anchor is also a tree child")
    for item in ids:
        if item != root and item not in parent_by_child:
            topology_errors.append(f"non-root link {item!r} has no tree parent")

    interface_findings = assembly.check_interfaces()
    interfaces_passed = all(item.passed for item in interface_findings)
    if not interfaces_passed:
        topology_errors.extend(item.detail for item in interface_findings if not item.passed)

    nodes = []
    for item in sorted(assembly.instances, key=lambda entry: entry.instance_id):
        mate = parent_by_child.get(item.instance_id)
        nodes.append(
            {
                "link_id": item.instance_id,
                "parent": None if mate is None else mate.parent,
                "children": sorted(children.get(item.instance_id, [])),
                "depth": depths.get(item.instance_id),
                "material": item.part.material,
                "geometry_status": item.part.parameters.get("geometry_status", "missing"),
                "mass_status": item.part.parameters.get(
                    "mass_status",
                    "specified" if item.part.mass_kg is not None else "missing",
                ),
                "site_count": len(item.part.ports),
            }
        )

    topology_payload = {
        "root": root,
        "nodes": nodes,
        "joints": [_mate_payload(assembly, item) for item in assembly.mates],
    }
    topology_sha256 = hashlib.sha256(
        json.dumps(topology_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    geometry_sha256 = (
        assembly.collision_mesh().content_sha256
        if assembly.instances and not topology_errors
        else None
    )

    missing_evidence: list[dict[str, Any]] = []
    for item in assembly.instances:
        parameters = item.part.parameters
        if parameters.get("tolerance_status") == "missing":
            missing_evidence.append(
                {
                    "code": "link_tolerances_missing",
                    "link_id": item.instance_id,
                    "required_for": "fabrication release",
                }
            )
        if parameters.get("load_rating_status") == "missing":
            missing_evidence.append(
                {
                    "code": "link_load_rating_missing",
                    "link_id": item.instance_id,
                    "required_for": "structural qualification",
                }
            )
        if item.part.estimated_mass_kg() is None:
            missing_evidence.append(
                {
                    "code": "link_mass_missing",
                    "link_id": item.instance_id,
                    "required_for": "dynamic simulation",
                }
            )
    moving = [item for item in tree if item.joint != "fixed"]
    for item in moving:
        missing_evidence.append(
            {
                "code": "joint_actuation_missing",
                "joint_child": item.child,
                "required_for": "controlled motion",
            }
        )
    if closures:
        missing_evidence.append(
            {
                "code": "closure_kinematics_unverified",
                "closure_count": len(closures),
                "required_for": "closed-chain motion qualification",
            }
        )

    branch_points = sorted(
        item for item, item_children in children.items() if len(item_children) > 1
    )
    leaves = sorted(item for item, item_children in children.items() if not item_children)
    convention_findings = (_convention_findings(specification, assembly)
                           if specification is not None else [])
    status = "pass" if not topology_errors else "fail"
    return {
        "ok": status == "pass",
        "status": status,
        "qualification": "kinematic_topology_and_parametric_envelopes",
        "assembly_id": assembly.id,
        "root_link": root,
        "link_count": len(ids),
        "tree_joint_count": len(tree),
        "closure_joint_count": len(closures),
        "degree_of_freedom_count": len(moving),
        "branch_points": branch_points,
        "leaf_links": leaves,
        "maximum_depth": max(depths.values(), default=0),
        "topology": topology_payload,
        "topology_sha256": topology_sha256,
        "geometry_sha256": geometry_sha256,
        "convention_findings": convention_findings,
        "built_what_was_meant": not convention_findings,
        "interfaces": {
            "passed": interfaces_passed,
            "findings": [item.model_dump(mode="json") for item in interface_findings],
        },
        "topology_errors": topology_errors,
        "missing_evidence": missing_evidence,
        "simulation_readiness": (
            "blocked_by_unverified_closure"
            if closures
            else "estimated_rigid_body"
            if status == "pass"
            and all(item.part.estimated_mass_kg() is not None for item in assembly.instances)
            else "blocked_by_missing_mass_or_topology"
        ),
        "operation": {
            "id": "compile_articulated_structure",
            "preconditions": [
                "all physical quantities are finite SI values",
                "one declared root and one tree parent for every non-root link",
                "joint frames and limits validate before session mutation",
            ],
            "effects": [
                "creates parametric structural link geometry",
                "creates the complete tree and optional closure mate graph",
                "produces geometry and topology content hashes",
            ],
            "checks": [
                "schema and unit validation",
                "connected acyclic spanning-tree validation",
                "joint frame and range validation",
                "Franklin mate-interface validation",
            ],
            "failure_modes": [
                "missing or duplicate link/site identifiers",
                "cycle, disconnected link, or multiple tree parents",
                "invalid geometry, frame, limits, or current pose",
            ],
            "recovery_options": [
                "repair the reported specification field and compile again",
                "add a closure edge instead of a second tree parent",
                "supply mass, tolerance, load, and actuator evidence before qualification",
            ],
        },
    }


def articulated_structure_schema() -> dict[str, Any]:
    """JSON Schema for API and MCP clients; contains no built-in morphology."""

    return ArticulatedStructureSpec.model_json_schema()


__all__ = [
    "ArticulatedStructureSpec",
    "StructureJointSpec",
    "StructureLinkSpec",
    "StructureSiteSpec",
    "StructureSolidSpec",
    "StructureTransformSpec",
    "articulated_structure_schema",
    "compile_articulated_structure",
    "inspect_articulated_structure",
]
