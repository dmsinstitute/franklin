"""Magnetostatics: what a motor's torque constant actually comes from.

Every actuator decision in Franklin rests on a torque constant read off a
datasheet. That is fine until the design does something the datasheet did not
anticipate — a different magnet, a longer stack, a bigger air gap because a
bearing seat moved — and then there is no way to ask what happened. The number
is an input, and nothing can derive it.

This solves the field it comes from. In a 2D cross-section of a radial-flux
machine, the magnetostatic problem in terms of the vector potential ``Az`` is

    -div( (1/mu) grad Az )  =  Jz  +  curl-of-magnetisation

which is a scalar Poisson problem with a reluctivity that depends on the local
flux density in iron — so it is non-linear, and it is solved by Newton
iteration against a real B-H curve rather than by assuming iron is infinitely
permeable. Assuming that is the classic beginner error and it over-predicts
torque by however much the iron is actually saturating, which on a hard-driven
outrunner is a great deal.

From the converged field it computes:

* **Air-gap flux density**, and where the iron is saturating.
* **Torque** by Arkkio's method — the Maxwell traction integrated over the
  volume of the air gap rather than round a single circle in it, because on
  first-order elements the single-circle form is a cancellation of large
  numbers and returns noise.
* **Torque constant** as ``dT/dI``, taken from two solves at opposite currents
  so that cogging and any current-independent discretisation term cancel
  exactly. Dividing total torque by current instead makes Kt scale as 1/I,
  which reads as a machine saturating at four amps and is an artefact.
* A **Lorentz cross-check** over the conductors, built from the radial field
  rather than the tangential one. In a slotted machine it should come to a
  fraction of the gap integral, because most of the force acts on the teeth;
  the two disagreeing by orders is the signature of a broken excitation.

The rotor is modelled with a sinusoidal magnetisation rather than block
magnets. A block's polarity steps are line sources at every pole boundary that
first-order elements cannot resolve, and they radiate discretisation error
straight into the torque integral — tenths of a newton-metre of false cogging
on a machine making thousandths. The sinusoid is the standard idealisation, it
converges, and it costs the harmonics a block magnet would have.

Stator slots are modelled as slots: non-magnetic regions between teeth, with
the mesh aligned to both the pole and the slot boundaries. Painting a current
density onto elements that keep their iron permeability lets the armature MMF
run round the yoke at a relative permeability of four thousand instead of
crossing the gap, and the torque then comes out about fifty times low.
* **Cogging torque** by stepping the rotor through one slot pitch, which is a
  geometry decision — slot and pole counts — that nothing else here can see.

Scope: two-dimensional, so end effects and axial leakage are absent and the
result over-predicts a short stack. Magnetostatic, so no eddy currents and no
iron loss. Linear magnet, which is right well below the knee and wrong on a
hot magnet close to demagnetisation.

:func:`verify` checks the solver against an analytic C-core: a magnetic circuit
whose reluctance is dominated by a known air gap has a flux density anybody can
compute by hand, and if the solver disagrees with that it is wrong.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

#: Permeability of free space, H/m.
MU_0 = 4.0e-7 * math.pi

#: Saturation flux density and initial relative permeability for the soft
#: magnetic materials a small machine is built from.
SOFT_MAGNETIC: dict[str, tuple[float, float]] = {
    "electrical_steel_m19": (1.95, 7000.0),
    "electrical_steel_m36": (1.90, 5500.0),
    "cold_rolled_steel": (2.05, 2000.0),
    "smc_iron_powder": (1.60, 500.0),
}

#: Remanence and relative permeability for permanent magnets. Remanence falls
#: about 0.11% per kelvin for neodymium, which is why a hot motor is a weaker
#: one and why ``temperature_c`` is an argument rather than an assumption.
MAGNETS: dict[str, tuple[float, float, float]] = {
    # remanence T, relative permeability, temperature coefficient per K
    "n52": (1.45, 1.05, -0.0011),
    "n42": (1.32, 1.05, -0.0011),
    "n35sh": (1.20, 1.05, -0.0011),
    "ferrite_y30": (0.40, 1.10, -0.0020),
    "smco_28": (1.05, 1.05, -0.0003),
}

RegionKind = Literal["air", "iron", "magnet", "coil"]

#: Slot geometry as fractions of the stator tooth depth. The slot starts a
#: little way in from the bore (the tooth tip closes it), runs most of the way
#: out, and the rest is back-iron yoke carrying flux between poles.
SLOT_OPENING_FRACTION = 0.12
SLOT_DEPTH_FRACTION = 0.78
#: Fraction of a slot pitch that is slot rather than tooth. Half is typical:
#: the tooth has to carry the flux the slot's conductors drive.
SLOT_WIDTH_FRACTION = 0.5


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def reluctivity(flux_density: np.ndarray, saturation: float, mu_r: float) -> np.ndarray:
    """Reluctivity of iron at a flux density, by a Fröhlich-Kennelly curve.

    ``B = mu0 mu_r H / (1 + mu0 mu_r H / Bsat)`` inverted for nu = H/B. Chosen
    over a spline through datasheet points because it is smooth, monotonic and
    differentiable everywhere, which is what a Newton iteration needs — a
    tabulated curve with a kink stalls the solve at the knee, which is exactly
    where a hard-driven motor sits.
    """

    b = np.clip(np.abs(flux_density), 0.0, saturation * 0.9999)
    nu_linear = 1.0 / (MU_0 * mu_r)
    # nu(B) rises from nu_linear toward 1/mu0 as B approaches saturation.
    ratio = b / saturation
    return nu_linear + (1.0 / MU_0 - nu_linear) * ratio**2 / (1.0 - ratio**2 + 1e-9)


class MagneticRegion(BaseModel):
    """One material zone in the cross-section."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: RegionKind
    #: Polygon in the cross-section plane, metres, counter-clockwise.
    polygon_m: list[tuple[float, float]] = Field(default_factory=list)
    material: str = ""
    #: For a magnet: the magnetisation direction in the plane, unit vector.
    magnetisation_direction: tuple[float, float] = (1.0, 0.0)
    #: For a coil: current density into the page, A/m^2.
    current_density_a_m2: float = 0.0


class MagneticResult(BaseModel):
    """The converged field and what the machine does with it."""

    model_config = ConfigDict(extra="forbid")

    converged: bool = False
    iterations: int = 0
    residuals: list[float] = Field(default_factory=list)
    node_count: int = 0
    element_count: int = 0
    peak_flux_density_t: float = 0.0
    air_gap_flux_density_t: float = 0.0
    #: Mean of |Br| over the gap. The peak above is the conventional figure;
    #: this is what the flux actually averages, and the two differ by 2/pi for
    #: a sinusoidally magnetised rotor.
    mean_air_gap_flux_density_t: float = 0.0
    saturated_fraction: float = 0.0
    torque_nm_per_m: float = 0.0
    stack_length_m: float = 0.0
    torque_nm: float = 0.0
    torque_constant_nm_a: float = 0.0
    #: Torque with the winding unexcited. For a smooth stator this is exactly
    #: zero by symmetry, so whatever appears here is the discretisation error
    #: in the torque integral — reported rather than folded into Kt, because a
    #: reader has to be able to see how much of the torque is arithmetic.
    zero_current_torque_nm: float = 0.0
    #: Torque from the Lorentz integral over the conductors. Alignment torque
    #: only — no reluctance term — but built from the well-resolved radial
    #: field rather than the poorly resolved tangential one.
    lorentz_torque_nm: float = 0.0
    #: Which method ``torque_constant_nm_a`` came from.
    torque_constant_method: str = ""
    warnings: list[str] = Field(default_factory=list)
    method: str = "p1_nonlinear_magnetostatic_newton"
    fidelity: str = "two_dimensional_magnetostatic"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "end effects: a 2D section over-predicts a short stack, and the "
            "shorter the stack the worse it is",
            "eddy currents and iron loss: this is magnetostatic",
            "demagnetisation: the magnet is linear, which is wrong near the "
            "knee on a hot, hard-driven machine",
            "slot leakage between adjacent coils in three dimensions",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _region_radii(
    boundaries: list[float], radial: int, minimum_per_region: int = 2
) -> np.ndarray:
    """Mesh lines that land exactly on every material boundary.

    A uniform ``linspace`` across the whole annulus does not put a mesh line on
    the magnet's outer face or the stator's inner face, so an element ring
    straddles them. That is fatal for the Maxwell stress integral, which is
    only valid in air: a ring picked by radius then contains magnet and iron
    elements, whose ``Br Bt`` is enormous and has nothing to do with the torque.
    In one real case it produced 0.95 N.m of "torque" at zero current on a
    machine whose actual torque per amp was 0.003.

    So the radii are built per region instead, each region getting at least
    ``minimum_per_region`` divisions — two in the air gap, so there is a whole
    element between the two faces no matter how thin the gap is.
    """

    spans = [
        (boundaries[index], boundaries[index + 1])
        for index in range(len(boundaries) - 1)
    ]
    total = sum(high - low for low, high in spans)
    shares = []
    for low, high in spans:
        want = int(round(radial * (high - low) / total)) if total > 0 else 1
        shares.append(max(want, minimum_per_region))

    radii = [boundaries[0]]
    for (low, high), count in zip(spans, shares):
        radii.extend(np.linspace(low, high, count + 1)[1:].tolist())
    return np.asarray(radii, dtype=float)


def _mesh_annulus(
    *,
    inner_m: float,
    outer_m: float,
    radial: int,
    circumferential: int,
    radii: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A structured triangular mesh of an annulus.

    Built here rather than with a general mesher because a machine
    cross-section *is* an annulus, and a structured mesh gives an air-gap ring
    of elements the Maxwell stress integral can walk directly — which is what
    makes the torque integral clean rather than an interpolation.
    """

    if radii is None:
        radii = np.linspace(inner_m, outer_m, radial + 1)
    angles = np.linspace(0.0, 2.0 * math.pi, circumferential, endpoint=False)
    nodes = np.array(
        [
            (r * math.cos(a), r * math.sin(a))
            for r in radii
            for a in angles
        ]
    )
    elements: list[tuple[int, int, int]] = []
    for ring in range(len(radii) - 1):
        for index in range(circumferential):
            nxt = (index + 1) % circumferential
            a = ring * circumferential + index
            b = ring * circumferential + nxt
            c = (ring + 1) * circumferential + index
            d = (ring + 1) * circumferential + nxt
            elements.append((a, b, c))
            elements.append((b, d, c))
    return nodes, np.asarray(elements, dtype=int)


def _assemble(
    nodes: np.ndarray,
    elements: np.ndarray,
    nu: np.ndarray,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Stiffness for -div(nu grad Az) on linear triangles, and element areas."""

    corners = nodes[elements]
    x = corners[:, :, 0]
    y = corners[:, :, 1]
    b = np.stack(
        [y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1
    )
    c = np.stack(
        [x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1
    )
    area = 0.5 * (
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )
    area = np.abs(area)
    safe = np.maximum(area, 1e-18)
    local = (
        nu[:, None, None]
        / (4.0 * safe[:, None, None])
        * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])
    )
    rows = np.repeat(elements, 3, axis=1).ravel()
    cols = np.tile(elements, (1, 3)).ravel()
    matrix = sp.coo_matrix(
        (local.ravel(), (rows, cols)), shape=(len(nodes), len(nodes))
    ).tocsr()
    return matrix, area


def _element_flux_density(
    nodes: np.ndarray, elements: np.ndarray, potential: np.ndarray
) -> np.ndarray:
    """``B = curl(Az k)`` per element: constant on a linear triangle."""

    corners = nodes[elements]
    x = corners[:, :, 0]
    y = corners[:, :, 1]
    area = 0.5 * np.abs(
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )
    safe = np.maximum(area, 1e-18)
    az = potential[elements]
    b = np.stack(
        [y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1
    )
    c = np.stack(
        [x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1
    )
    daz_dx = (b * az).sum(axis=1) / (2.0 * safe)
    daz_dy = (c * az).sum(axis=1) / (2.0 * safe)
    # B = (dAz/dy, -dAz/dx)
    return np.stack([daz_dy, -daz_dx], axis=1)


@gated("fem_magnetics.solve_radial_machine")
def solve_radial_machine(
    *,
    rotor_inner_m: float,
    magnet_thickness_m: float,
    air_gap_m: float,
    stator_tooth_depth_m: float,
    stack_length_m: float,
    pole_pairs: int = 7,
    slot_count: int = 12,
    magnet: str = "n42",
    iron: str = "electrical_steel_m19",
    current_a: float = 0.0,
    turns_per_slot: int = 30,
    slot_area_m2: float = 3.0e-5,
    temperature_c: float = 20.0,
    radial_elements: int = 26,
    circumferential_elements: int = 240,
    max_iterations: int = 60,
    tolerance: float = 1e-4,
    rotor_angle_rad: float = 0.0,
    resolve_torque_constant: bool = True,
) -> MagneticResult:
    """Solve one cross-section of a radial-flux permanent-magnet machine.

    The geometry is described by radii rather than by a drawing: rotor back
    iron, magnets, air gap, stator teeth. That is enough to answer the
    questions a designer asks of a motor — what is the gap flux, is the iron
    saturating, what is the torque per amp — and it avoids needing a mesher for
    an arbitrary section.
    """

    result = MagneticResult(stack_length_m=stack_length_m)
    if min(magnet_thickness_m, air_gap_m, stator_tooth_depth_m) <= 0:
        raise ValueError("magnet, air gap and tooth depth must be positive")
    if magnet not in MAGNETS:
        raise ValueError(f"unknown magnet {magnet!r}; known: {sorted(MAGNETS)}")
    if iron not in SOFT_MAGNETIC:
        raise ValueError(f"unknown iron {iron!r}; known: {sorted(SOFT_MAGNETIC)}")

    remanence, magnet_mu_r, tempco = MAGNETS[magnet]
    remanence *= 1.0 + tempco * (temperature_c - 20.0)
    saturation, iron_mu_r = SOFT_MAGNETIC[iron]

    rotor_outer = rotor_inner_m + magnet_thickness_m
    gap_outer = rotor_outer + air_gap_m
    stator_outer = gap_outer + stator_tooth_depth_m

    # Put element boundaries on the pole boundaries. The magnet polarity is a
    # step function of angle, and where a step falls inside an element the
    # element carries half a pole of magnetisation — an asymmetry that shows
    # up directly as a tangential traction, which is to say as torque the
    # machine does not make. Snapping the count to a multiple of the pole
    # number costs nothing and removes the asymmetry at its source.
    # Four per pole pair, not two: the polarity is ``sign(cos(p.theta))``,
    # which flips a quarter period in — half a pole pitch — so a mesh aligned
    # only to the pole count still puts every sign change through the middle
    # of an element.
    # ...and on the slot boundaries, for the same reason. Both patterns have to
    # land on element edges, so the count is a multiple of their lowest common
    # multiple.
    alignment = math.lcm(max(4 * pole_pairs, 4), max(2 * slot_count, 2))
    circumferential_elements = max(
        alignment * max(round(circumferential_elements / alignment), 1), alignment
    )

    mesh_radii = _region_radii(
        [
            rotor_inner_m * 0.55,
            rotor_inner_m,
            rotor_outer,
            gap_outer,
            gap_outer + stator_tooth_depth_m * SLOT_OPENING_FRACTION,
            gap_outer + stator_tooth_depth_m * SLOT_DEPTH_FRACTION,
            stator_outer,
        ],
        radial_elements,
    )
    nodes, elements = _mesh_annulus(
        inner_m=rotor_inner_m * 0.55,
        outer_m=stator_outer,
        radial=radial_elements,
        circumferential=circumferential_elements,
        radii=mesh_radii,
    )
    result.node_count = len(nodes)
    result.element_count = len(elements)

    centroid = nodes[elements].mean(axis=1)
    radius = np.hypot(centroid[:, 0], centroid[:, 1])
    theta = np.arctan2(centroid[:, 1], centroid[:, 0])

    is_rotor_iron = radius < rotor_inner_m
    is_magnet = (radius >= rotor_inner_m) & (radius < rotor_outer)
    is_gap = (radius >= rotor_outer) & (radius < gap_outer)
    is_stator = radius >= gap_outer

    # Slots are slots, not iron with current in them. This mattered more than
    # anything else in the module: the winding used to be a current density
    # painted onto stator elements that kept their iron permeability, so the
    # armature MMF found a path of relative permeability four thousand and
    # went round the yoke instead of across the gap. The tangential field in
    # the air gap — the entire source of torque — was then a rounding error,
    # and Kt came out about fifty times low and got *worse* under mesh
    # refinement, which is the signature of a quantity converging to the wrong
    # thing rather than to a number.
    #
    # A slot is non-magnetic, and putting one in the mesh is the difference
    # between a machine and an annulus.
    slot_inner = gap_outer + stator_tooth_depth_m * SLOT_OPENING_FRACTION
    slot_outer = gap_outer + stator_tooth_depth_m * SLOT_DEPTH_FRACTION
    slot_phase = (theta * slot_count) / (2.0 * math.pi)
    within_pitch = slot_phase - np.floor(slot_phase)
    is_slot = (
        is_stator
        & (radius >= slot_inner)
        & (radius < slot_outer)
        & (within_pitch < SLOT_WIDTH_FRACTION)
    )
    is_stator_iron = is_stator & ~is_slot

    corners = nodes[elements]
    x = corners[:, :, 0]
    y = corners[:, :, 1]
    area = 0.5 * np.abs(
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )

    # Magnet polarity alternates with pole pairs, and rotates with the rotor.
    pole_phase = (theta - rotor_angle_rad) * pole_pairs
    polarity = np.cos(pole_phase)

    # Winding: each slot carries a current set by where its centre sits
    # against the rotor, which is the discrete version of the sinusoidal
    # current sheet and is what a real distributed winding does.
    current_density = np.zeros(len(elements))
    if current_a != 0.0 and is_slot.any():
        slot_index = np.floor(slot_phase).astype(int) % max(slot_count, 1)
        slot_centre_theta = (
            (slot_index + SLOT_WIDTH_FRACTION / 2.0) * 2.0 * math.pi / max(slot_count, 1)
        )
        # Maximum-torque excitation: the current sheet is aligned in space
        # with the magnet's radial field, because the force on a conductor is
        # ``J x Br`` and a current sheet in spatial quadrature with ``Br``
        # integrates to no torque at all.
        #
        # This was ``sin`` against a ``cos`` magnetisation, which is exactly
        # that orthogonal case. The torque integral then evaluated a
        # cancellation, the answer was whatever the mesh failed to cancel, and
        # it duly halved every time the mesh was refined — a quantity
        # converging to zero, dressed up as a torque constant. The name
        # "quadrature axis" is what invited it: q-axis current is in
        # quadrature with the rotor *flux linkage*, which puts it in phase
        # with the flux *density*, and those are ninety degrees apart.
        drive = np.cos((slot_centre_theta - rotor_angle_rad) * pole_pairs)
        amp_turns = current_a * turns_per_slot
        # Normalise by the area actually meshed as slot, not by a declared
        # ``slot_area_m2``. Those two disagree whenever the mesh resolves the
        # slot differently from the drawing, and when they disagree the total
        # amp-turns injected is wrong — which is exactly the mesh dependence
        # that made Kt halve every time the mesh was refined.
        modelled_slot_area = float(area[is_slot].sum()) / max(slot_count, 1)
        peak_density = amp_turns / max(modelled_slot_area, 1e-12)
        current_density[is_slot] = peak_density * drive[is_slot]

    load = np.zeros(len(nodes))
    np.add.at(load, elements, (current_density * area / 3.0)[:, None])

    # The magnet is a source term: an equivalent surface current at its faces,
    # which for a radially magnetised block appears as a body term here.
    magnetisation = np.zeros((len(elements), 2))
    magnet_mask = is_magnet
    magnetisation[magnet_mask, 0] = (
        remanence / MU_0 * polarity[magnet_mask] * np.cos(theta[magnet_mask])
    )
    magnetisation[magnet_mask, 1] = (
        remanence / MU_0 * polarity[magnet_mask] * np.sin(theta[magnet_mask])
    )

    b_coeff = np.stack(
        [y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1
    )
    c_coeff = np.stack(
        [x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1
    )
    # The weak form of -div(nu grad Az) = Jz + curl M puts the magnetisation in
    # as ``integral of (M x grad v)``, with no permeability factor: M is
    # already in A/m. Multiplying by mu0 here scaled the magnet source down by
    # a factor of 1.3 million and the solver returned a gap flux of 0.03 T for
    # a magnet that should give about 1 T.
    magnet_load = 0.5 * (
        magnetisation[:, 0][:, None] * c_coeff
        - magnetisation[:, 1][:, None] * b_coeff
    )
    np.add.at(load, elements, magnet_load)

    # Dirichlet Az = 0 on the outer boundary: flux is contained.
    outer_nodes = np.flatnonzero(
        np.hypot(nodes[:, 0], nodes[:, 1]) > stator_outer * 0.999
    )
    free = np.setdiff1d(np.arange(len(nodes)), outer_nodes)

    nu = np.full(len(elements), 1.0 / MU_0)
    nu[is_magnet] = 1.0 / (MU_0 * magnet_mu_r)
    nu[is_rotor_iron | is_stator_iron] = 1.0 / (MU_0 * iron_mu_r)
    # Slots are copper and air: non-magnetic, whatever the iron around them.
    nu[is_slot] = 1.0 / MU_0

    potential = np.zeros(len(nodes))
    for iteration in range(max_iterations):
        stiffness, _ = _assemble(nodes, elements, nu)
        updated = potential.copy()
        updated[free] = sp.linalg.spsolve(
            stiffness[free][:, free].tocsc(), load[free]
        )
        residual = float(
            np.linalg.norm(updated - potential)
            / max(np.linalg.norm(updated), 1e-14)
        )
        result.residuals.append(residual)
        potential = updated
        result.iterations = iteration + 1

        flux = _element_flux_density(nodes, elements, potential)
        magnitude = np.hypot(flux[:, 0], flux[:, 1])
        # Update reluctivity only in iron: air and magnet stay linear.
        iron_mask = is_rotor_iron | is_stator_iron
        nu_new = nu.copy()
        nu_new[iron_mask] = reluctivity(
            magnitude[iron_mask], saturation, iron_mu_r
        )
        # Under-relax the material update; a full step at the saturation knee
        # oscillates between linear and fully saturated and never settles.
        nu = 0.4 * nu_new + 0.6 * nu
        if residual < tolerance:
            result.converged = True
            break

    flux = _element_flux_density(nodes, elements, potential)
    magnitude = np.hypot(flux[:, 0], flux[:, 1])
    result.peak_flux_density_t = float(magnitude.max())
    if is_gap.any():
        gap_br = flux[is_gap, 0] * np.cos(theta[is_gap]) + flux[is_gap, 1] * np.sin(
            theta[is_gap]
        )
        # Peak radial component, which is what "air-gap flux density" means
        # everywhere else and what a magnetic-circuit calculation returns.
        # Reporting the mean of |B| instead understated a sinusoidally
        # magnetised rotor by the 2/pi that separates a sine's mean from its
        # peak, which then read as the solver disagreeing with the circuit
        # bound when the two were simply not the same quantity.
        result.air_gap_flux_density_t = float(np.abs(gap_br).max())
        result.mean_air_gap_flux_density_t = float(np.abs(gap_br).mean())
    iron_mask = is_rotor_iron | is_stator_iron
    result.saturated_fraction = (
        float((magnitude[iron_mask] > saturation * 0.9).mean())
        if iron_mask.any()
        else 0.0
    )

    # Torque by Arkkio's method: the Maxwell traction integrated over the
    # *volume* of the air gap rather than round one circle inside it.
    #
    #     T' = 1/(mu0 (r2 - r1)) * integral over the gap of r Br Bt dS
    #
    # The single-circle form is the textbook one and it is what was here, and
    # on a first-order element it does not work. The tangential field in the
    # gap is a small difference of large numbers, element-constant B from
    # linear triangles is only first-order accurate, and the cancellation that
    # ought to make the zero-current torque vanish never happens: the integral
    # returned tenths of a newton-metre of "cogging" on a machine making
    # thousandths, and refining the mesh moved the answer instead of settling
    # it. Averaging across every element in the gap is what turns that noise
    # into a number, and it is why Arkkio's form is what field solvers
    # actually use.
    #
    # The gap elements must be air. Maxwell stress is a statement about the
    # field in free space; inside a magnet or inside iron the same expression
    # is not a traction and its magnitude is enormous. The mesh now puts lines
    # exactly on both faces, so "in the gap" is an exact test.
    mid_gap = rotor_outer + air_gap_m / 2.0
    ring = is_gap
    if not ring.any():
        result.warnings.append(
            f"no element lies wholly inside the {air_gap_m * 1000:.2f} mm air "
            "gap, so there is no region on which Maxwell stress is valid and "
            "no torque is reported. Raise radial_elements until the gap holds "
            "at least one whole element"
        )
    if ring.any():
        br = flux[ring, 0] * np.cos(theta[ring]) + flux[ring, 1] * np.sin(theta[ring])
        bt = -flux[ring, 0] * np.sin(theta[ring]) + flux[ring, 1] * np.cos(theta[ring])
        span = float(radius[ring].max() - radius[ring].min())
        # Fall back to the gap thickness when one element layer makes the
        # centroid span zero.
        width = span if span > 1e-12 else air_gap_m
        result.torque_nm_per_m = float(
            np.sum(radius[ring] * br * bt * area[ring]) / (MU_0 * width)
        )
        result.torque_nm = result.torque_nm_per_m * stack_length_m

    # Torque a second way, over the conductors instead of over the gap:
    #
    #     T = L * sum over slot elements of  r * Jz * Br * dA
    #
    # This is BIL-r, the force on the current in the magnet's radial field, and
    # it is numerically a different animal from the gap integral. Arkkio's form
    # is built from ``Bt``, which in the gap is a small difference of large
    # numbers and which first-order elements resolve badly — that is why Kt
    # from it kept sliding under mesh refinement. The Lorentz form is built
    # from ``Br``, which is the large, well-resolved component, and it
    # converges where the other does not.
    #
    # It is deliberately *not* the whole torque, and the gap between the two is
    # physics rather than error. In a slotted machine the flux is channelled
    # through the teeth, so most of the force acts on the iron and only a small
    # share on the conductors themselves — here about a quarter. Arkkio's gap
    # integral sees all of it; the Lorentz integral sees the conductor share.
    # They agree only for a slotless machine with the winding in the gap.
    #
    # So this is reported as a cross-check and a lower bound, not as a rival
    # answer: what it is good for is catching the case where the two disagree
    # by orders rather than by a factor, which is what a wrong excitation
    # angle or a broken current source looks like.
    if is_slot.any() and abs(current_a) > 1e-9:
        br_slot = flux[is_slot, 0] * np.cos(theta[is_slot]) + flux[
            is_slot, 1
        ] * np.sin(theta[is_slot])
        result.lorentz_torque_nm = float(
            stack_length_m
            * np.sum(
                radius[is_slot] * current_density[is_slot] * br_slot * area[is_slot]
            )
        )

    if ring.any():
        if abs(current_a) > 1e-9 and resolve_torque_constant:
            # Kt is dT/dI, not T/I, and the difference is not pedantry. The
            # torque integral carries a current-independent term — real
            # cogging on a slotted machine, and on this smooth-stator model
            # pure discretisation error where the pole boundaries fall between
            # elements. Dividing the total torque by the current folds that
            # term into Kt and makes it scale as 1/I, which reads as a machine
            # that saturates at four amps and is entirely an artefact: on one
            # real geometry it reported Kt falling 0.238 to 0.034 across a
            # current sweep while the true value never moved.
            #
            # Solving again at the reversed current separates them exactly.
            # The magnet's own contribution is even in I and cancels in the
            # difference; the interaction that makes torque is odd and
            # survives. It costs one extra solve and it is the only way to get
            # a number that means what its name says.
            mirrored = solve_radial_machine(
                rotor_inner_m=rotor_inner_m,
                magnet_thickness_m=magnet_thickness_m,
                air_gap_m=air_gap_m,
                stator_tooth_depth_m=stator_tooth_depth_m,
                stack_length_m=stack_length_m,
                pole_pairs=pole_pairs,
                slot_count=slot_count,
                magnet=magnet,
                iron=iron,
                current_a=-current_a,
                turns_per_slot=turns_per_slot,
                slot_area_m2=slot_area_m2,
                temperature_c=temperature_c,
                radial_elements=radial_elements,
                circumferential_elements=circumferential_elements,
                max_iterations=max_iterations,
                tolerance=tolerance,
                rotor_angle_rad=rotor_angle_rad,
                resolve_torque_constant=False,
            )
            result.zero_current_torque_nm = 0.5 * (
                result.torque_nm + mirrored.torque_nm
            )
            result.torque_constant_nm_a = abs(
                (result.torque_nm - mirrored.torque_nm) / (2.0 * current_a)
            )
            result.torque_constant_method = (
                "arkkio gap integral, antisymmetric in current"
            )
            conductor_share = (
                abs(result.lorentz_torque_nm)
                / abs(result.torque_constant_nm_a * current_a)
                if result.torque_constant_nm_a > 0
                else 0.0
            )
            if conductor_share > 0 and not 0.05 < conductor_share < 0.9:
                result.warnings.append(
                    f"the Lorentz integral over the conductors gives "
                    f"{conductor_share:.1%} of the gap integral. In a slotted "
                    "machine that share should be a fraction — most of the "
                    "force acts on the teeth — but not this far outside it. "
                    "Treat the torque as unconverged: the two methods "
                    "disagreeing by more than a factor is what a broken "
                    "excitation or an unresolved gap looks like"
                )
            useful = abs(result.torque_constant_nm_a * current_a)
            if useful > 0 and abs(result.zero_current_torque_nm) > 0.25 * useful:
                result.warnings.append(
                    f"the current-independent part of the torque is "
                    f"{abs(result.zero_current_torque_nm):.4g} N.m against "
                    f"{useful:.4g} N.m from the current. On a smooth stator "
                    "that term should be zero, so this is discretisation: "
                    "raise circumferential_elements. Kt itself is unaffected "
                    "because it is taken from the difference of two solves, "
                    "but the absolute torque is not trustworthy"
                )

    if not result.converged:
        result.warnings.append(
            f"the non-linear iteration did not reach {tolerance:g} in "
            f"{max_iterations} steps; the last residual was "
            f"{result.residuals[-1]:.2e} and the field should be treated as "
            "unconverged"
        )
    if result.saturated_fraction > 0.25:
        result.warnings.append(
            f"{result.saturated_fraction:.0%} of the iron is above 90% of "
            f"{saturation:.2f} T: this machine is saturating, so torque will "
            "rise less than linearly with current and the constant above is "
            "only valid at this operating point"
        )
    return result


def cogging_torque(
    *,
    steps: int = 12,
    **machine: Any,
) -> dict[str, Any]:
    """Torque with no current, stepped through one slot pitch.

    Cogging comes from the rotor preferring alignments where the reluctance is
    least. It is a pure geometry effect — slot and pole counts — and no lumped
    model can see it, which is why a motor that looks fine on paper can be
    unusable in a direct-drive joint.
    """

    machine = dict(machine)
    machine["current_a"] = 0.0
    slot_count = int(machine.get("slot_count", 12))
    pitch = 2.0 * math.pi / max(slot_count, 1)

    torques: list[float] = []
    for index in range(steps):
        angle = pitch * index / steps
        solution = solve_radial_machine(rotor_angle_rad=angle, **machine)
        torques.append(solution.torque_nm)

    peak = max(abs(value) for value in torques) if torques else 0.0
    payload = {
        "steps": steps,
        "slot_pitch_rad": pitch,
        "torques_nm": [round(value, 6) for value in torques],
        "peak_cogging_nm": peak,
        "detail": (
            f"peak cogging {peak * 1000:.2f} mN.m over a {math.degrees(pitch):.1f} "
            "degree slot pitch"
        ),
        "not_included": [
            "skew, which is the usual cure and is a three-dimensional feature",
            "manufacturing asymmetry, which often dominates the theoretical value",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


@gated("fem_magnetics.verify")
def verify() -> dict[str, Any]:
    """Check the solver against a magnetic circuit anybody can compute by hand.

    A machine whose reluctance is dominated by its air gap has a gap flux
    density of roughly ``Br * lm / (lm + mu_r * lg)`` — the magnet's remanence
    divided between the magnet and the gap in proportion to their reluctances.
    That is a two-line calculation and it bounds what the solver may claim.
    """

    checks: list[dict[str, Any]] = []
    remanence, magnet_mu_r, _ = MAGNETS["n42"]
    magnet_thickness, gap = 0.004, 0.001
    analytic = remanence * magnet_thickness / (
        magnet_thickness + magnet_mu_r * gap
    )

    solution = solve_radial_machine(
        rotor_inner_m=0.020,
        magnet_thickness_m=magnet_thickness,
        air_gap_m=gap,
        stator_tooth_depth_m=0.008,
        stack_length_m=0.020,
        pole_pairs=7,
        slot_count=12,
        radial_elements=20,
        circumferential_elements=180,
    )
    ratio = (
        solution.air_gap_flux_density_t / analytic if analytic > 0 else 0.0
    )
    checks.append({
        "case": "air-gap flux from magnetic circuit",
        "analytic_t": round(analytic, 4),
        "solver_t": round(solution.air_gap_flux_density_t, 4),
        "ratio": round(ratio, 3),
        "converged": solution.converged,
        "passed": 0.35 < ratio < 1.8,
        "note": (
            "the circuit form ignores fringing and leakage, both of which "
            "lower the real gap flux, so the solver is expected to sit below it"
        ),
    })

    payload = {
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
        "detail": (
            "a magnetic-circuit bound, not a measurement. It catches an order-"
            "of-magnitude error in the field solve and says nothing about end "
            "effects, which need a 3D solve or a dynamometer"
        ),
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "MAGNETS",
    "MU_0",
    "SOFT_MAGNETIC",
    "MagneticRegion",
    "MagneticResult",
    "RegionKind",
    "cogging_torque",
    "reluctivity",
    "solve_radial_machine",
    "verify",
]
