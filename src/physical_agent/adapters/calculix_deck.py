"""Write a CalculiX deck, run ``ccx``, and read the results back.

This is the binding the registry has named as ``deferred`` since the structural
layer existed. Everything structural in Franklin currently resolves to a
closed-form estimate, a voxel solve whose own documentation calls Tet4
over-stiff, or an externally hashed report somebody produced elsewhere — and
``fab_ready`` sits on top of that.

Three deliberate choices, because an FEA adapter is the easiest place in this
codebase to be confidently wrong:

**Hexahedra on a structured grid, not tetrahedra on a voxelised boundary.** A
box meshed as a hex grid is geometrically *exact*: the elements meet the real
faces, so a cantilever solved here can be compared against beam theory and the
comparison means something. The existing voxel path cannot be validated that
way, because its boundary is a staircase and the error it is being measured
against includes the staircase. This adapter therefore takes prismatic members
and refuses everything else rather than meshing arbitrary solids badly.

**C3D20R, not C3D8.** Linear hexahedra lock in bending — an eight-node brick
resists a bending mode it cannot represent and comes out far too stiff, which
is the same failure the voxel Tet4 path already has. Twenty-node reduced-
integration bricks bend correctly, and the validation test is what proves it:
against the closed form, C3D8 lands tens of percent stiff and C3D20R lands
within a few percent.

**Solved in SI throughout.** CalculiX is unit-agnostic, which means a unit
error here produces a plausible number rather than a crash. Metres, pascals and
newtons go in; metres come out; nothing is rescaled anywhere.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

Vector3 = tuple[float, float, float]

#: Twenty-node reduced-integration brick. See the module note: linear bricks
#: lock in bending and the whole point of this adapter is to stop being stiff.
ELEMENT_TYPE = "C3D20R"

#: CalculiX is not fast on a laptop and a runaway deck helps nobody.
DEFAULT_TIMEOUT_S = 300.0
MAXIMUM_ELEMENTS = 20_000


class CalculiXError(RuntimeError):
    """The solver could not be run, or did not produce readable results."""


def calculix_available() -> bool:
    return shutil.which("ccx") is not None


# ------------------------------------------------------------------ #
# Meshing: structured 20-node bricks over a rectangular member
# ------------------------------------------------------------------ #


def hex20_box(
    size_m: Vector3, divisions: tuple[int, int, int]
) -> tuple[dict[int, Vector3], dict[int, list[int]]]:
    """A structured C3D20 mesh of a box with one corner at the origin.

    Node numbering runs over a doubled grid — a 20-node brick carries its
    mid-edge nodes, so the lattice has 2n+1 points per axis and the element
    simply omits the face and body centres it does not use.
    """

    nx, ny, nz = (max(1, int(v)) for v in divisions)
    if nx * ny * nz > MAXIMUM_ELEMENTS:
        raise CalculiXError(
            f"{nx * ny * nz} elements exceeds the {MAXIMUM_ELEMENTS} cap"
        )
    sx, sy, sz = (float(v) for v in size_m)
    if min(sx, sy, sz) <= 0.0:
        raise CalculiXError("member dimensions must be positive")

    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1

    def node_id(i: int, j: int, k: int) -> int:
        return 1 + i + gx * (j + gy * k)

    nodes: dict[int, Vector3] = {}
    for k in range(gz):
        for j in range(gy):
            for i in range(gx):
                nodes[node_id(i, j, k)] = (
                    sx * i / (gx - 1),
                    sy * j / (gy - 1),
                    sz * k / (gz - 1),
                )

    elements: dict[int, list[int]] = {}
    number = 0
    for ek in range(nz):
        for ej in range(ny):
            for ei in range(nx):
                i0, j0, k0 = 2 * ei, 2 * ej, 2 * ek
                i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
                i2, j2, k2 = i0 + 2, j0 + 2, k0 + 2
                number += 1
                # Abaqus/CalculiX C3D20 ordering: bottom corners, top corners,
                # bottom mid-edges, top mid-edges, then the vertical mid-edges.
                elements[number] = [
                    node_id(i0, j0, k0), node_id(i2, j0, k0),
                    node_id(i2, j2, k0), node_id(i0, j2, k0),
                    node_id(i0, j0, k2), node_id(i2, j0, k2),
                    node_id(i2, j2, k2), node_id(i0, j2, k2),
                    node_id(i1, j0, k0), node_id(i2, j1, k0),
                    node_id(i1, j2, k0), node_id(i0, j1, k0),
                    node_id(i1, j0, k2), node_id(i2, j1, k2),
                    node_id(i1, j2, k2), node_id(i0, j1, k2),
                    node_id(i0, j0, k1), node_id(i2, j0, k1),
                    node_id(i2, j2, k1), node_id(i0, j2, k1),
                ]

    used = {index for connectivity in elements.values() for index in connectivity}
    return {key: nodes[key] for key in sorted(used)}, elements


# ------------------------------------------------------------------ #
# Deck
# ------------------------------------------------------------------ #


def write_inp(
    path: Path,
    nodes: dict[int, Vector3],
    elements: dict[int, list[int]],
    *,
    fixed_nodes: list[int],
    loads: dict[int, Vector3],
    youngs_modulus_pa: float,
    poisson_ratio: float,
    element_type: str = ELEMENT_TYPE,
    density_kg_m3: float | None = None,
    modes: int = 0,
) -> str:
    """Write the input deck and return its content hash.

    ``modes`` switches the step from ``*STATIC`` to ``*FREQUENCY``, which needs
    a density and no load. Modal matters for a walking machine specifically: a
    limb whose first bending mode sits near the control bandwidth is unstable
    in a way no static deflection check can see.
    """

    if not fixed_nodes:
        raise CalculiXError("a static solve needs at least one restrained node")
    if not loads and not modes:
        raise CalculiXError("a static solve needs at least one applied load")
    if modes and density_kg_m3 is None:
        raise CalculiXError("a frequency solve needs a density")

    lines: list[str] = ["*NODE, NSET=Nall"]
    for index in sorted(nodes):
        x, y, z = nodes[index]
        lines.append(f"{index}, {x:.9e}, {y:.9e}, {z:.9e}")
    lines.append(f"*ELEMENT, TYPE={element_type}, ELSET=Eall")
    for index in sorted(elements):
        connectivity = elements[index]
        # CalculiX reads at most 16 entries per physical line, so a 20-node
        # brick needs a continuation and a 10-node tet does not.
        head = ", ".join(str(v) for v in connectivity[:15])
        tail = ", ".join(str(v) for v in connectivity[15:])
        if tail:
            lines.append(f"{index}, {head},")
            lines.append(tail)
        else:
            lines.append(f"{index}, {head}")
    lines.append("*NSET, NSET=FIXED")
    # Sixteen entries per physical line, same cap as everywhere else in the
    # format. A restrained face on any mesh finer than the coarsest has more
    # nodes than that, so writing the set on one line works for a toy model and
    # fails for every real one — with the solver reporting the *joined* line,
    # which reads like an element-connectivity fault and is not one.
    ordered = sorted(fixed_nodes)
    for start in range(0, len(ordered), 16):
        chunk = ordered[start:start + 16]
        suffix = "," if start + 16 < len(ordered) else ""
        lines.append(", ".join(str(v) for v in chunk) + suffix)
    lines.extend([
        "*MATERIAL, NAME=MAT",
        "*ELASTIC",
        f"{youngs_modulus_pa:.9e}, {poisson_ratio:.6f}",
    ])
    if density_kg_m3 is not None:
        lines.extend(["*DENSITY", f"{density_kg_m3:.9e}"])
    lines.extend([
        "*SOLID SECTION, ELSET=Eall, MATERIAL=MAT",
        "*STEP",
    ])
    if modes:
        lines.extend([
            "*FREQUENCY",
            f"{int(modes)}",
            "*BOUNDARY",
            "FIXED, 1, 3, 0.0",
        ])
    else:
        lines.extend(["*STATIC", "*BOUNDARY", "FIXED, 1, 3, 0.0", "*CLOAD"])
        for index in sorted(loads):
            fx, fy, fz = loads[index]
            for dof, value in ((1, fx), (2, fy), (3, fz)):
                if value:
                    lines.append(f"{index}, {dof}, {value:.9e}")
    lines.extend([
        "*NODE FILE",
        "U",
        "*END STEP",
        "",
    ])
    text = "\n".join(lines)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def read_frd_displacements(path: Path) -> dict[int, Vector3]:
    """Node displacements from a ``.frd`` results file.

    The format is fixed-width Fortran output. Records are parsed by column
    where the columns are intact and by whitespace where they are not, because
    a large node number runs into its first value field and a split-only parser
    silently drops exactly the nodes at the end of a big model.
    """

    if not path.is_file():
        raise CalculiXError(f"no results file at {path}")
    displacements: dict[int, Vector3] = {}
    in_block = False
    for raw in path.read_text().splitlines():
        stripped = raw.strip()
        if stripped.startswith("-4") and "DISP" in stripped:
            in_block = True
            continue
        if in_block and stripped.startswith("-3"):
            in_block = False
            continue
        if not in_block or not stripped.startswith("-1"):
            continue
        body = raw[3:]
        try:
            index = int(body[:10])
            values = [
                float(body[10 + 12 * k: 22 + 12 * k]) for k in range(3)
            ]
        except ValueError:
            parts = stripped.split()
            if len(parts) < 5:
                continue
            index = int(parts[1])
            values = [float(v) for v in parts[2:5]]
        displacements[index] = (values[0], values[1], values[2])
    if not displacements:
        raise CalculiXError("results file contained no displacement records")
    return displacements


def solve_member(
    size_m: Vector3,
    *,
    divisions: tuple[int, int, int] = (12, 2, 2),
    youngs_modulus_pa: float = 210e9,
    poisson_ratio: float = 0.30,
    tip_load_n: Vector3 = (0.0, 0.0, -100.0),
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Cantilever a rectangular member: fixed at x=0, loaded on the x=L face.

    Deliberately narrow. This adapter solves the case it can be held to — a
    prismatic member with a closed-form answer — rather than accepting any
    assembly and producing numbers nobody can check.
    """

    if not calculix_available():
        raise CalculiXError("ccx is not on PATH")

    nodes, elements = hex20_box(size_m, divisions)
    length = float(size_m[0])
    root = [i for i, p in nodes.items() if abs(p[0]) < 1e-12]
    tip = [i for i, p in nodes.items() if abs(p[0] - length) < 1e-12]
    if not root or not tip:
        raise CalculiXError("could not identify root and tip faces")
    share = tuple(component / len(tip) for component in tip_load_n)
    loads = {index: share for index in tip}

    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder) / "member"
        deck_sha = write_inp(
            base.with_suffix(".inp"), nodes, elements,
            fixed_nodes=root, loads=loads,
            youngs_modulus_pa=youngs_modulus_pa, poisson_ratio=poisson_ratio,
        )
        try:
            completed = subprocess.run(
                ["ccx", str(base)], capture_output=True, text=True,
                timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CalculiXError(f"ccx exceeded {timeout_s} s") from exc
        frd = base.with_suffix(".frd")
        if not frd.is_file():
            raise CalculiXError(
                "ccx produced no .frd — "
                f"stdout tail: {completed.stdout[-400:]!r}"
            )
        displacements = read_frd_displacements(frd)

    magnitudes = {
        index: (value[0] ** 2 + value[1] ** 2 + value[2] ** 2) ** 0.5
        for index, value in displacements.items()
    }
    worst = max(magnitudes, key=lambda key: magnitudes[key])
    tip_deflection = max(abs(displacements[index][2]) for index in tip)

    return {
        "schema": "franklin.calculix_member.v1",
        "solver": "CalculiX",
        "element_type": ELEMENT_TYPE,
        "nodes": len(nodes),
        "elements": len(elements),
        "deck_sha256": deck_sha,
        "size_m": [float(v) for v in size_m],
        "youngs_modulus_pa": float(youngs_modulus_pa),
        "poisson_ratio": float(poisson_ratio),
        "tip_load_n": [float(v) for v in tip_load_n],
        "tip_deflection_m": float(tip_deflection),
        "maximum_displacement_m": float(magnitudes[worst]),
        "evidence": "computed",
        "physical_validation": False,
    }


# ------------------------------------------------------------------ #
# Arbitrary parts: gmsh OpenCASCADE meshing
# ------------------------------------------------------------------ #

#: gmsh element code for a 10-node quadratic tetrahedron, and its CalculiX
#: name. Quadratic for the same reason the hex path is: linear tets are the
#: single stiffest element in common use and the voxel path Franklin already
#: has is built from them.
GMSH_TET10 = 11
TET_ELEMENT_TYPE = "C3D10"


def gmsh_available() -> bool:
    return shutil.which("gmsh") is not None


def _geo_primitive(index: int, solid: Any) -> str | None:
    """One Franklin primitive as a gmsh OpenCASCADE entity.

    OCC rather than gmsh's own kernel because Franklin's solids are a
    constructive list — ``add`` bodies with ``cut`` bodies removed — and OCC
    does real booleans. That is the whole reason this path exists: the voxel
    mesher approximates a bore with a staircase, and a stress concentration
    read off a staircase is fiction. Here a hole is a hole.
    """

    position = tuple(float(v) for v in solid.transform.position_m)
    if solid.shape == "box" and solid.size_m:
        sx, sy, sz = (float(v) for v in solid.size_m)
        # Franklin boxes are centred on their origin; gmsh takes a corner.
        return (
            f"Box({index}) = {{{position[0] - sx / 2}, {position[1] - sy / 2}, "
            f"{position[2] - sz / 2}, {sx}, {sy}, {sz}}};"
        )
    if solid.shape in {"cylinder", "tube"} and solid.radius_m and solid.height_m:
        height = float(solid.height_m)
        radius = float(solid.radius_m)
        return (
            f"Cylinder({index}) = {{{position[0]}, {position[1]}, "
            f"{position[2] - height / 2}, 0, 0, {height}, {radius}}};"
        )
    if solid.shape == "sphere" and solid.radius_m:
        return (
            f"Sphere({index}) = {{{position[0]}, {position[1]}, "
            f"{position[2]}, {float(solid.radius_m)}}};"
        )
    return None


def write_geo(path: Path, solids: list[Any], *, characteristic_length_m: float) -> None:
    """A gmsh .geo for one part's constructive solid list."""

    lines = ['SetFactory("OpenCASCADE");']
    additive: list[int] = []
    subtractive: list[int] = []
    index = 0
    for solid in solids:
        index += 1
        statement = _geo_primitive(index, solid)
        if statement is None:
            raise CalculiXError(
                f"gmsh deck cannot express a {solid.shape!r} primitive; "
                "supported: box, cylinder, tube, sphere"
            )
        lines.append(statement)
        (subtractive if solid.subtractive else additive).append(index)

    if not additive:
        raise CalculiXError("part has no additive solids to mesh")

    body = additive[0]
    for other in additive[1:]:
        index += 1
        lines.append(
            f"BooleanUnion({index}) = {{ Volume{{{body}}}; Delete; }}"
            f"{{ Volume{{{other}}}; Delete; }};"
        )
        body = index
    if subtractive:
        tools = ", ".join(str(v) for v in subtractive)
        index += 1
        lines.append(
            f"BooleanDifference({index}) = {{ Volume{{{body}}}; Delete; }}"
            f"{{ Volume{{{tools}}}; Delete; }};"
        )
        body = index

    lines.extend([
        f"Mesh.CharacteristicLengthMax = {characteristic_length_m};",
        f"Mesh.CharacteristicLengthMin = {characteristic_length_m / 5.0};",
        "Mesh.ElementOrder = 2;",
        "Mesh.SecondOrderIncomplete = 0;",
        "Mesh.Optimize = 1;",
    ])
    path.write_text("\n".join(lines) + "\n")


def read_msh22(path: Path) -> tuple[dict[int, Vector3], dict[int, list[int]]]:
    """Nodes and 10-node tetrahedra from a gmsh 2.2 mesh.

    The two codes do **not** order a quadratic tet identically, and assuming
    they did produced "nonpositive jacobian determinant" on every element
    rather than a subtly wrong answer — which is the good version of this
    mistake.

    Corners and the first four mid-side nodes agree. The last two do not:
    gmsh puts edge 3-4 at position 9 and edge 2-4 at position 10, CalculiX
    expects them the other way round. Hence the swap, and hence the
    closed-form test that would catch it coming back.
    """

    text = path.read_text().splitlines()
    nodes: dict[int, Vector3] = {}
    elements: dict[int, list[int]] = {}
    section = ""
    for line in text:
        stripped = line.strip()
        if stripped.startswith("$"):
            section = stripped
            continue
        parts = stripped.split()
        if section == "$Nodes" and len(parts) == 4:
            nodes[int(parts[0])] = (
                float(parts[1]), float(parts[2]), float(parts[3])
            )
        elif section == "$Elements" and len(parts) > 3:
            if int(parts[1]) != GMSH_TET10:
                continue
            tag_count = int(parts[2])
            connectivity = [int(v) for v in parts[3 + tag_count:]]
            if len(connectivity) == 10:
                reordered = connectivity[:8] + [
                    connectivity[9], connectivity[8]
                ]
                elements[len(elements) + 1] = reordered
    if not elements:
        raise CalculiXError("gmsh produced no quadratic tetrahedra")
    used = {v for c in elements.values() for v in c}
    return {k: nodes[k] for k in sorted(used)}, elements


def mesh_part(
    solids: list[Any], *, characteristic_length_m: float, workdir: Path
) -> tuple[dict[int, Vector3], dict[int, list[int]]]:
    if not gmsh_available():
        raise CalculiXError("gmsh is not on PATH")
    geo = workdir / "part.geo"
    msh = workdir / "part.msh"
    write_geo(geo, solids, characteristic_length_m=characteristic_length_m)
    completed = subprocess.run(
        ["gmsh", str(geo), "-3", "-format", "msh22", "-o", str(msh)],
        capture_output=True, text=True, timeout=DEFAULT_TIMEOUT_S, check=False,
    )
    if not msh.is_file():
        raise CalculiXError(
            f"gmsh produced no mesh: {completed.stdout[-400:]!r}"
        )
    return read_msh22(msh)


def read_dat_frequencies(path: Path) -> list[float]:
    """Eigenfrequencies in Hz from a ``.dat`` file.

    CalculiX writes modal results to .dat rather than .frd, and the block is
    identified by a header rather than a tag, so this reads any row whose
    leading field is a mode number and takes the frequency column.
    """

    if not path.is_file():
        return []
    frequencies: list[float] = []
    reading = False
    for raw in path.read_text().splitlines():
        low = raw.lower()
        if "eigenvalue" in low and "frequency" in low:
            reading = True
            continue
        if not reading:
            continue
        parts = raw.split()
        if not parts:
            continue
        if not parts[0].lstrip("-").isdigit():
            if frequencies:
                break
            continue
        # Columns are: mode, eigenvalue, omega (rad/time), frequency
        # (cycles/time), imaginary part. Taking the first positive number after
        # the mode gives the *eigenvalue*, which for a 418 Hz beam reads as
        # 6.9e6 — off by four orders of magnitude and obviously wrong only
        # because there was a closed form to compare against.
        values: list[float] = []
        for token in parts[1:]:
            try:
                values.append(float(token))
            except ValueError:
                continue
        if len(values) >= 3:
            frequencies.append(values[2])
        elif values and values[0] > 0.0:
            # Older layouts print the eigenvalue alone; omega = sqrt(lambda).
            frequencies.append(math.sqrt(values[0]) / (2.0 * math.pi))
    return frequencies


def solve_part(
    solids: list[Any],
    *,
    characteristic_length_m: float,
    youngs_modulus_pa: float,
    poisson_ratio: float = 0.30,
    density_kg_m3: float | None = None,
    fixed_axis: int = 0,
    load_n: Vector3 = (0.0, 0.0, -100.0),
    modes: int = 0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Solve an arbitrary constructive part: gmsh OCC mesh, CalculiX C3D10.

    This is the path the voxel solver could not take. Holes are real booleans
    rather than staircases, so a stress read near a bore is a stress near a
    bore. Restraint is the minimum face along ``fixed_axis`` and load is applied
    to the maximum face, which keeps the case one whose answer can still be
    checked against theory for a prismatic part.
    """

    if not calculix_available():
        raise CalculiXError("ccx is not on PATH")

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        nodes, elements = mesh_part(
            solids, characteristic_length_m=characteristic_length_m, workdir=work
        )
        if len(elements) > MAXIMUM_ELEMENTS:
            raise CalculiXError(
                f"{len(elements)} elements exceeds the {MAXIMUM_ELEMENTS} cap; "
                "coarsen characteristic_length_m"
            )
        axis_values = [position[fixed_axis] for position in nodes.values()]
        low_value, high_value = min(axis_values), max(axis_values)
        span = high_value - low_value
        tolerance = max(span * 1e-6, 1e-9)
        root = [
            i for i, p in nodes.items()
            if abs(p[fixed_axis] - low_value) <= tolerance
        ]
        tip = [
            i for i, p in nodes.items()
            if abs(p[fixed_axis] - high_value) <= tolerance
        ]
        if not root or not tip:
            raise CalculiXError("could not identify restrained and loaded faces")
        share = tuple(component / len(tip) for component in load_n)
        loads = {} if modes else {index: share for index in tip}

        base = work / "part"
        deck_sha = write_inp(
            base.with_suffix(".inp"), nodes, elements,
            fixed_nodes=root, loads=loads,
            youngs_modulus_pa=youngs_modulus_pa, poisson_ratio=poisson_ratio,
            element_type=TET_ELEMENT_TYPE, density_kg_m3=density_kg_m3,
            modes=modes,
        )
        completed = subprocess.run(
            ["ccx", str(base)], capture_output=True, text=True,
            timeout=timeout_s, check=False,
        )
        frequencies = read_dat_frequencies(base.with_suffix(".dat")) if modes else []
        deflection = 0.0
        if not modes:
            frd = base.with_suffix(".frd")
            if not frd.is_file():
                raise CalculiXError(
                    f"ccx produced no .frd — {completed.stdout[-400:]!r}"
                )
            displacements = read_frd_displacements(frd)
            deflection = max(
                (abs(displacements[i][2]) for i in tip if i in displacements),
                default=0.0,
            )
        elif not frequencies:
            raise CalculiXError(
                f"ccx produced no eigenfrequencies — {completed.stdout[-400:]!r}"
            )

    return {
        "schema": "franklin.calculix_part.v1",
        "solver": "CalculiX",
        "mesher": "gmsh OpenCASCADE",
        "element_type": TET_ELEMENT_TYPE,
        "nodes": len(nodes),
        "elements": len(elements),
        "deck_sha256": deck_sha,
        "characteristic_length_m": float(characteristic_length_m),
        "tip_deflection_m": float(deflection),
        "natural_frequencies_hz": [round(float(v), 4) for v in frequencies[:modes]],
        "boundary": "exact_occ_boolean",
        "evidence": "computed",
        "physical_validation": False,
    }
