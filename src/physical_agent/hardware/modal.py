"""Natural frequencies of a frame, and whether a drive sits on one.

:mod:`fea` solves statics. ``fea_solid`` lists "dynamics, modal response, and
fatigue" among the things it does not do, and that gap is the one that breaks
machines which pass every other check: a frame whose first bending mode lands
on a drive harmonic shakes itself apart while its deflection, stress and margin
all read fine. Static stiffness says nothing about it, because resonance is a
question about mass *and* stiffness together.

This assembles the same 12-DOF frame elements that :mod:`fea` already builds,
adds the consistent mass matrix that goes with them, and solves the generalised
symmetric eigenproblem ``K φ = ω² M φ`` on the free degrees of freedom.

The consistent mass matrix is used rather than a lumped one on purpose. Lumping
puts all the mass at the nodes, which gets the first mode roughly right and the
higher ones badly wrong, and understates frequencies — the unconservative
direction for a resonance check, because it makes a design look further from a
harmonic than it is.

What comes back is a list of modes and, if you name the excitation frequencies
the machine actually produces, which modes those excitations are close to.
Naming them matters: a mode at 47 Hz is a fact, and only becomes a problem when
something in the machine runs at 47 Hz.

Scope, plainly: undamped, small-displacement, free-free or restrained frame
elements. No damping, no gyroscopic terms, no preload stiffening, no plate or
shell behaviour, and no contact. A real modal test will not match this closely,
which is what :mod:`ledger` is for.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .fea import DOF_PER_NODE, Member, Node, Section, Support

#: Modes below this frequency are numerical noise from a nearly-singular
#: stiffness matrix — rigid-body motion of an under-restrained frame — rather
#: than structural modes.
RIGID_BODY_HZ = 1e-3

#: How close an excitation must be to a mode, as a fraction, before it is worth
#: reporting. 20% is the usual engineering margin for staying off a resonance.
DEFAULT_SEPARATION = 0.20


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _consistent_mass(
    length: float, density: float, area: float, polar_m4: float
) -> np.ndarray:
    """The 12x12 consistent mass matrix for a frame element, local axes.

    Standard Archer form. Rotary inertia of the cross-section is omitted from
    the bending blocks, which is the usual Euler-Bernoulli companion assumption
    and is good while the member is slender.

    ``polar_m4`` is the polar second moment of area, Iy + Iz. It has to be a
    second moment: the torsional inertia term is ``rho * Ip * L``, in kg m^2.
    Substituting an area there is dimensionally wrong by two powers of length,
    and it does not merely mis-scale torsion — it puts a spurious mode below
    the real first bending mode, which is exactly the wrong direction for a
    check whose whole job is finding the lowest frequency.
    """

    m = np.zeros((12, 12))
    coefficient = density * area * length

    # Axial: two translational DOF along the element.
    for i, j in ((0, 0), (6, 6)):
        m[i, j] = coefficient / 3.0
    m[0, 6] = m[6, 0] = coefficient / 6.0

    # Torsion, about the element axis: the same 1/3, 1/6 form as axial, with
    # the polar second moment in place of the area.
    torsional = density * polar_m4 * length
    m[3, 3] = m[9, 9] = torsional / 3.0
    m[3, 9] = m[9, 3] = torsional / 6.0

    # Bending in each plane. Signs follow the local axis convention used by
    # fea._element_stiffness: v-w bending couples with rotations 5 and 4.
    for translate, rotate, sign in ((1, 5, 1.0), (2, 4, -1.0)):
        a, b = translate, rotate
        c, d = translate + 6, rotate + 6
        m[a, a] = m[c, c] = coefficient * 13.0 / 35.0
        m[b, b] = m[d, d] = coefficient * length * length / 105.0
        m[a, b] = m[b, a] = sign * coefficient * 11.0 * length / 210.0
        m[c, d] = m[d, c] = -sign * coefficient * 11.0 * length / 210.0
        m[a, c] = m[c, a] = coefficient * 9.0 / 70.0
        m[a, d] = m[d, a] = -sign * coefficient * 13.0 * length / 420.0
        m[b, c] = m[c, b] = sign * coefficient * 13.0 * length / 420.0
        m[b, d] = m[d, b] = -coefficient * length * length / 140.0
    return m


class Mode(BaseModel):
    """One natural frequency and where the motion is."""

    model_config = ConfigDict(extra="forbid")

    index: int
    frequency_hz: float
    #: Which node moves most in this mode, and how much relative to the rest.
    dominant_node: str = ""
    #: Fraction of the mode shape's energy in translation rather than rotation.
    translational_fraction: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Coincidence(BaseModel):
    """An excitation sitting close to a mode."""

    model_config = ConfigDict(extra="forbid")

    excitation_hz: float
    excitation_name: str
    mode_index: int
    mode_hz: float
    separation: float

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ModalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modes: list[Mode] = Field(default_factory=list)
    coincidences: list[Coincidence] = Field(default_factory=list)
    passed: bool = True
    rigid_body_modes: int = 0
    required_separation: float = DEFAULT_SEPARATION
    physical_validation: bool = False
    fidelity: str = "undamped_consistent_mass_euler_bernoulli_frame"

    @property
    def first_hz(self) -> float | None:
        return self.modes[0].frequency_hz if self.modes else None

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["modes"] = [item.as_dict() for item in self.modes]
        payload["coincidences"] = [item.as_dict() for item in self.coincidences]
        payload["first_hz"] = self.first_hz
        payload["not_included"] = [
            "damping: every mode here is undamped, so amplitude at resonance "
            "is not predicted, only its location",
            "preload stiffening, gyroscopic terms, and contact",
            "plate and shell behaviour; these are beam elements",
            "rotary inertia of the cross-section in the bending blocks",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("modal.solve_modes")
def solve_modes(
    nodes: list[Node] | list[dict[str, Any]],
    members: list[Member] | list[dict[str, Any]],
    sections: list[Section] | list[dict[str, Any]],
    supports: list[Support] | list[dict[str, Any]],
    *,
    count: int = 6,
    excitations: dict[str, float] | None = None,
    separation: float = DEFAULT_SEPARATION,
) -> ModalReport:
    """Natural frequencies of a frame, and any excitation close to one."""

    from scipy.linalg import eigh

    from .catalogue import resolve_material
    from .fea import _element_stiffness, _transformation

    node_list = [
        item if isinstance(item, Node) else Node.model_validate(item) for item in nodes
    ]
    member_list = [
        item if isinstance(item, Member) else Member.model_validate(item)
        for item in members
    ]
    section_map = {
        (item if isinstance(item, Section) else Section.model_validate(item)).id: (
            item if isinstance(item, Section) else Section.model_validate(item)
        )
        for item in sections
    }
    support_list = [
        item if isinstance(item, Support) else Support.model_validate(item)
        for item in supports
    ]
    if not node_list or not member_list:
        raise ValueError("a frame needs at least one member between two nodes")

    index = {item.id: position for position, item in enumerate(node_list)}
    coordinates = {
        item.id: np.asarray(item.position_m, dtype=float) for item in node_list
    }
    size = len(node_list) * DOF_PER_NODE
    stiffness = np.zeros((size, size))
    mass = np.zeros((size, size))

    for member in member_list:
        section = section_map.get(member.section)
        if section is None:
            raise ValueError(f"member {member.id!r} references unknown section")
        entry = resolve_material(member.material)
        if entry is None or entry.youngs_modulus_pa is None:
            raise ValueError(
                f"member {member.id!r} is {member.material!r}, which has no "
                "Young's modulus; a modal solve needs stiffness"
            )
        density = getattr(entry, "density_kg_m3", None)
        if not density:
            raise ValueError(
                f"member {member.id!r} is {member.material!r}, which has no "
                "density. A natural frequency is a statement about mass and "
                "stiffness together, so this cannot be estimated from one"
            )
        poisson = entry.poisson_ratio if entry.poisson_ratio is not None else 0.3
        shear = entry.youngs_modulus_pa / (2.0 * (1.0 + poisson))

        transform, length = _transformation(
            coordinates[member.node_a], coordinates[member.node_b], member.roll_rad
        )
        local_k = _element_stiffness(
            length, entry.youngs_modulus_pa, shear, section
        )
        local_m = _consistent_mass(
            length,
            float(density),
            section.area_m2,
            section.inertia_y_m4 + section.inertia_z_m4,
        )
        dofs = [
            index[member.node_a] * DOF_PER_NODE + n for n in range(DOF_PER_NODE)
        ] + [index[member.node_b] * DOF_PER_NODE + n for n in range(DOF_PER_NODE)]
        stiffness[np.ix_(dofs, dofs)] += transform.T @ local_k @ transform
        mass[np.ix_(dofs, dofs)] += transform.T @ local_m @ transform

    restrained: set[int] = set()
    for support in support_list:
        if support.node not in index:
            raise ValueError(f"support references unknown node {support.node!r}")
        base = index[support.node] * DOF_PER_NODE
        for offset, fixed in enumerate(support.fixed):
            if fixed:
                restrained.add(base + offset)
    free = [dof for dof in range(size) if dof not in restrained]
    if not free:
        raise ValueError("every degree of freedom is restrained; nothing can vibrate")

    reduced_k = stiffness[np.ix_(free, free)]
    reduced_m = mass[np.ix_(free, free)]
    # Symmetrise: the assembly is symmetric analytically, and rounding makes it
    # marginally not, which a symmetric eigensolver is entitled to object to.
    reduced_k = (reduced_k + reduced_k.T) / 2.0
    reduced_m = (reduced_m + reduced_m.T) / 2.0

    values, vectors = eigh(reduced_k, reduced_m)

    report = ModalReport(required_separation=separation)
    rigid = 0
    for position, value in enumerate(values):
        if value <= 0:
            rigid += 1
            continue
        frequency = math.sqrt(float(value)) / (2.0 * math.pi)
        if frequency < RIGID_BODY_HZ:
            rigid += 1
            continue
        if len(report.modes) >= count:
            break
        shape = np.zeros(size)
        shape[free] = vectors[:, position]
        per_node = shape.reshape(len(node_list), DOF_PER_NODE)
        magnitudes = np.linalg.norm(per_node[:, :3], axis=1)
        dominant = node_list[int(np.argmax(magnitudes))].id
        translation = float(np.sum(per_node[:, :3] ** 2))
        rotation = float(np.sum(per_node[:, 3:] ** 2))
        total = translation + rotation
        report.modes.append(
            Mode(
                index=len(report.modes),
                frequency_hz=frequency,
                dominant_node=dominant,
                translational_fraction=translation / total if total else 0.0,
            )
        )
    report.rigid_body_modes = rigid

    for name, hz in sorted((excitations or {}).items()):
        for mode in report.modes:
            if mode.frequency_hz <= 0:
                continue
            gap = abs(mode.frequency_hz - hz) / mode.frequency_hz
            if gap <= separation:
                report.coincidences.append(
                    Coincidence(
                        excitation_hz=hz,
                        excitation_name=name,
                        mode_index=mode.index,
                        mode_hz=mode.frequency_hz,
                        separation=gap,
                    )
                )
    report.passed = not report.coincidences
    return report


def drive_excitations(assembly: Any) -> dict[str, float]:
    """Rotational frequencies a design's drives produce, in Hz.

    First order only: shaft rate and twice shaft rate. Real drives excite at
    tooth-mesh and pole-passing frequencies too, which are much higher and
    need the tooth and pole counts this does not read.
    """

    out: dict[str, float] = {}
    for record in assembly.parameter_records.get("drives", []) or []:
        if not isinstance(record, dict):
            continue
        joint = str(record.get("joint") or "joint")
        rpm = record.get("rated_speed_rpm") or record.get("max_speed_rpm")
        if not rpm:
            continue
        shaft = float(rpm) / 60.0
        out[f"{joint}_shaft"] = shaft
        out[f"{joint}_2x"] = 2.0 * shaft
    return out


__all__ = [
    "DEFAULT_SEPARATION",
    "RIGID_BODY_HZ",
    "Coincidence",
    "Mode",
    "ModalReport",
    "drive_excitations",
    "solve_modes",
]
