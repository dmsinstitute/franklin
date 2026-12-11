"""Named spatial ports on an interval, square, or cube.

An agentic PDE has an input section and an output section. Observations
drive the input face; a fixed readout samples the output face. The volume
in between is the plant. This is a Cartesian grid, not CAD and not
Navier–Stokes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ...types import FieldEnvError, sha256_payload
from .discretization import CartesianLattice, lattice_help, parse_lattice

Face = Literal["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]
DomainKind = Literal["interval", "square", "cube"]
SectionRole = Literal["input", "output", "both"]

_DEFAULT_N = {"interval": 32, "square": 16, "cube": 8}

_FACE_NAMES: dict[str, Face] = {
    "xmin": "xmin", "west": "xmin", "left": "xmin", "x0": "xmin",
    "x=0": "xmin", "-x": "xmin", "face-x0": "xmin",
    "xmax": "xmax", "east": "xmax", "right": "xmax", "x1": "xmax",
    "x=1": "xmax", "+x": "xmax", "face-x1": "xmax",
    "ymin": "ymin", "south": "ymin", "y0": "ymin", "y=0": "ymin",
    "-y": "ymin", "face-y0": "ymin",
    "ymax": "ymax", "north": "ymax", "y1": "ymax", "y=1": "ymax",
    "+y": "ymax", "face-y1": "ymax",
    "zmin": "zmin", "down": "zmin", "bottom": "zmin", "z0": "zmin",
    "z=0": "zmin", "-z": "zmin", "face-z0": "zmin",
    "zmax": "zmax", "up": "zmax", "top": "zmax", "z1": "zmax",
    "z=1": "zmax", "+z": "zmax", "face-z1": "zmax",
}

_KIND_ALIASES = {
    "cube": "cube", "box": "cube", "3d": "cube",
    "square": "square", "rectangle": "square", "rect": "square", "2d": "square",
    "interval": "interval", "line": "interval", "1d": "interval", "segment": "interval",
}


def _normalize_face(raw: str) -> Face:
    key = str(raw or "").strip().lower().replace(" ", "")
    if key not in _FACE_NAMES:
        raise FieldEnvError(
            "pde_face",
            f"unknown face {raw!r}",
            recovery=["xmin/xmax/ymin/ymax/zmin/zmax", "west/east, south/north, down/up"],
        )
    return _FACE_NAMES[key]


def _axis_lo(face: Face, ndim: int) -> tuple[int, bool]:
    """Axis index in (z,y,x) / (y,x) / (x,) layout, and whether this is the lo side."""

    need = {"xmin": 1, "xmax": 1, "ymin": 2, "ymax": 2, "zmin": 3, "zmax": 3}[face]
    if ndim < need:
        raise FieldEnvError(
            "pde_face_dim",
            f"face {face} needs a {need}-D domain",
            recovery=["cube for z faces", "square for y faces", "interval for x ends"],
        )
    table = {
        1: {"xmin": (0, True), "xmax": (0, False)},
        2: {"xmin": (1, True), "xmax": (1, False), "ymin": (0, True), "ymax": (0, False)},
        3: {
            "xmin": (2, True), "xmax": (2, False),
            "ymin": (1, True), "ymax": (1, False),
            "zmin": (0, True), "zmax": (0, False),
        },
    }
    return table[ndim][face]


@dataclass
class FieldSection:
    """A named slab of the grid used as an I/O port."""

    name: str
    role: SectionRole
    face: Face
    thickness: int = 2

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "face": self.face,
            "thickness": int(self.thickness),
        }


@dataclass
class SpatialDomain:
    """Cartesian plant. Input face ≠ output face is what makes the PDE a ported agent."""

    kind: DomainKind
    shape: tuple[int, ...]
    dx: float = 1.0
    bc: str = "dirichlet"
    sections: list[FieldSection] = field(default_factory=list)
    lattice: CartesianLattice | None = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def n(self) -> int:
        return int(self.shape[-1])

    @property
    def spacing(self) -> tuple[float, ...]:
        if self.lattice is not None:
            return self.lattice.axis_spacing
        return (float(self.dx),) * self.ndim

    @property
    def separated(self) -> bool:
        a = self.section("input")
        b = self.section("output")
        return a is not None and b is not None and a.face != b.face

    def section(self, role: str) -> FieldSection | None:
        for row in self.sections:
            if row.role == role or row.role == "both":
                return row
        return None

    def mask(self, section: FieldSection) -> np.ndarray:
        out = np.zeros(self.shape, dtype=np.float64)
        axis, lo = _axis_lo(section.face, self.ndim)
        depth = max(1, min(int(section.thickness), self.shape[axis]))
        sl: list[Any] = [slice(None)] * self.ndim
        sl[axis] = slice(0, depth) if lo else slice(self.shape[axis] - depth, self.shape[axis])
        out[tuple(sl)] = 1.0
        return out

    def in_mask(self) -> np.ndarray:
        sec = self.section("input")
        if sec is None:
            return np.ones(self.shape, dtype=np.float64)
        return self.mask(sec)

    def out_mask(self) -> np.ndarray:
        sec = self.section("output")
        if sec is None:
            return np.ones(self.shape, dtype=np.float64)
        return self.mask(sec)

    def channel_fields(
        self,
        names: list[str],
        *,
        role: str,
        amp: float = 1.0,
        sigma: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Gaussian patches on one face, one per environmental variable."""

        sec = self.section(role)
        if sec is None:
            raise FieldEnvError("pde_section", f"no {role} section on this domain")
        mask = self.mask(sec)
        pts = np.argwhere(mask > 0.5)
        if pts.size == 0:
            raise FieldEnvError("pde_section", f"{role} face {sec.face} is empty")
        axis, _lo = _axis_lo(sec.face, self.ndim)
        tangents = [i for i in range(self.ndim) if i != axis]
        n = max(1, len(names))
        if len(tangents) >= 2:
            n1 = int(np.ceil(np.sqrt(n)))
            n0 = int(np.ceil(n / n1))
        else:
            n0, n1 = n, 1
        lo = pts.min(axis=0).astype(np.float64)
        hi = pts.max(axis=0).astype(np.float64)
        extent = np.maximum(hi - lo, 1.0)
        sig = float(sigma) if sigma is not None else max(1.15, float(np.min(extent[tangents] if tangents else extent)) / (2.0 * max(n0, n1)))
        out: dict[str, np.ndarray] = {}
        for i, name in enumerate(names):
            r, c = divmod(i, n1) if len(tangents) >= 2 else (i, 0)
            center = lo.copy()
            if tangents:
                t0 = tangents[0]
                center[t0] = lo[t0] + (r + 0.5) * extent[t0] / n0
            if len(tangents) >= 2:
                t1 = tangents[1]
                center[t1] = lo[t1] + (c + 0.5) * extent[t1] / n1
            field = np.zeros(self.shape, dtype=np.float64)
            delta = pts.astype(np.float64) - center
            if tangents:
                d2 = np.sum(delta[:, tangents] ** 2, axis=1)
            else:
                d2 = np.sum(delta ** 2, axis=1)
            weights = amp * np.exp(-0.5 * d2 / (sig * sig))
            for p, w in zip(pts, weights, strict=False):
                field[tuple(p)] = float(w)
            out[name] = field
        return out

    def as_dict(self) -> dict[str, Any]:
        overlap = float(np.sum(self.in_mask() * self.out_mask())) if self.separated else None
        lat = None if self.lattice is None else self.lattice.as_dict()
        return {
            "kind": self.kind,
            "shape": list(self.shape),
            "ndim": self.ndim,
            "dx": self.dx,
            "bc": self.bc,
            "separated": self.separated,
            "sections": [s.as_dict() for s in self.sections],
            "overlap_voxels": overlap,
            "lattice": lat,
            "digest": sha256_payload(
                {
                    "kind": self.kind,
                    "shape": list(self.shape),
                    "sections": [s.as_dict() for s in self.sections],
                    "bc": self.bc,
                    "lattice": None if lat is None else lat.get("digest"),
                }
            ),
            "note": (
                "observations inject on the input face; readout samples the output face; "
                "the interior is the plant. Cartesian grid only. "
                "L and Δr discretize a continuous PDE; they are not part of the equations."
            ),
        }


def parse_domain(spec: dict[str, Any] | None) -> SpatialDomain | None:
    """Read domain/sections from a PDE spec. None means legacy colocated 1-D bumps."""

    if not spec or not isinstance(spec, dict):
        return None
    raw_kind = str(spec.get("domain") or spec.get("kind") or "").strip().lower()
    kind = _KIND_ALIASES.get(raw_kind)
    if kind is None:
        if spec.get("input_face") or spec.get("output_face") or spec.get("sections"):
            ndim = int(spec.get("ndim") or 3)
            kind = {1: "interval", 2: "square", 3: "cube"}.get(ndim, "cube")
        else:
            return None
    ndim = {"interval": 1, "square": 2, "cube": 3}[kind]
    lattice_spec = dict(spec)
    if not _lattice_specified(lattice_spec):
        lattice_spec["n"] = int(spec.get("n") or _DEFAULT_N[kind])
    lattice = parse_lattice(lattice_spec, ndim=ndim)
    shape = lattice.shape
    n = int(lattice.counts[0])
    bc = str(spec.get("bc") or "dirichlet")
    if bc not in {"periodic", "dirichlet", "neumann"}:
        raise FieldEnvError("pde_bc", "bc must be periodic, dirichlet, or neumann")
    if bc == "periodic":
        raise FieldEnvError(
            "pde_ports_periodic",
            "periodic boundaries identify opposite faces, so input and output are the same port",
            recovery=["bc=dirichlet", "bc=neumann"],
        )
    thickness = int(spec.get("thickness") or (2 if kind != "interval" else max(2, n // 8)))
    sections_raw = spec.get("sections")
    sections: list[FieldSection] = []
    if isinstance(sections_raw, list) and sections_raw:
        for row in sections_raw:
            if not isinstance(row, dict):
                raise FieldEnvError("pde_section", "each section must be an object")
            role = str(row.get("role") or "input")
            if role not in {"input", "output", "both"}:
                raise FieldEnvError("pde_section", "role must be input, output, or both")
            sections.append(
                FieldSection(
                    name=str(row.get("name") or role),
                    role=role,  # type: ignore[arg-type]
                    face=_normalize_face(str(row.get("face") or "xmin")),
                    thickness=int(row.get("thickness") or thickness),
                )
            )
    else:
        sections = [
            FieldSection(
                name="input",
                role="input",
                face=_normalize_face(str(spec.get("input_face") or "xmin")),
                thickness=thickness,
            ),
            FieldSection(
                name="output",
                role="output",
                face=_normalize_face(str(spec.get("output_face") or "xmax")),
                thickness=thickness,
            ),
        ]
    roles = {s.role for s in sections}
    if "input" not in roles and "both" not in roles:
        raise FieldEnvError("pde_section", "an input face is required")
    if "output" not in roles and "both" not in roles:
        raise FieldEnvError("pde_section", "an output face is required")
    domain = SpatialDomain(
        kind=kind,  # type: ignore[arg-type]
        shape=shape,
        dx=float(lattice.dx),
        bc=bc,
        sections=sections,
        lattice=lattice,
    )
    if domain.separated and float(np.sum(domain.in_mask() * domain.out_mask())) > 0:
        raise FieldEnvError(
            "pde_ports_overlap",
            "input and output faces overlap; reduce thickness or pick opposite faces",
            recovery=["xmin vs xmax", "thickness=1"],
        )
    if not domain.separated:
        raise FieldEnvError(
            "pde_ports_colocated",
            "input and output must be different faces for an agentic plant",
            recovery=["input_face=xmin, output_face=xmax"],
        )
    return domain


def _lattice_specified(spec: dict[str, Any]) -> bool:
    keys = (
        "n", "N", "Nx", "nx", "Ny", "ny", "Nz", "nz",
        "L", "Lx", "Ly", "Lz", "L_m", "extent",
        "delta_r", "dr", "resolution", "dx", "dy", "dz",
        "lattice", "discretization",
    )
    return any(spec.get(k) not in (None, "") for k in keys)


def domain_help() -> dict[str, Any]:
    return {
        "kinds": ["interval", "square", "cube"],
        "faces": ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"],
        "default_cube": {
            "domain": "cube",
            "n": 8,
            "input_face": "xmin",
            "output_face": "xmax",
            "bc": "dirichlet",
            "thickness": 2,
        },
        "lattice": lattice_help(),
        "loop": "observations -> input face -> PDE volume -> output face readout -> interventions",
        "note": (
            "A cube with an input face and an output face is enough to make the "
            "PDE a ported agent. L and Δr sample the continuous field; they are "
            "not part of the PDE string. Unstructured 3-D and Navier–Stokes stay missing."
        ),
    }
