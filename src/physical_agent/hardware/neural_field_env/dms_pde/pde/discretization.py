"""Cartesian lattice for a continuous PDE.

The equations stay continuum (∂t u = F(u, ∇u, ∇²u, …)). This module only
samples Ω onto x_ijk. It is not a lattice dynamical system and not a
physical measurement of resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...types import FieldEnvError, sha256_payload

_MAX_SITES = 64 ** 3
_MAX_SITES_LARGE = 128 ** 3
_MAX_AXIS = 128
_MIN_AXIS = 4

_UNIT_M = {
    "m": 1.0,
    "metre": 1.0,
    "meter": 1.0,
    "metres": 1.0,
    "meters": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "um": 1.0e-6,
    "µm": 1.0e-6,
}


def _unit_m(raw: Any, *, default: str = "m") -> tuple[float, str]:
    name = str(raw or default).strip().lower()
    if name not in _UNIT_M:
        raise FieldEnvError(
            "pde_lattice_unit",
            f"unknown length unit {raw!r}",
            recovery=["m", "cm", "mm"],
        )
    return _UNIT_M[name], name


def _num(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text:
        return None
    return float(text)


def _first(spec: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in spec and spec[key] not in (None, ""):
            return spec[key]
    return None


def _int_count(raw: float, *, what: str) -> int:
    n = int(round(raw))
    if abs(raw - n) > 1.0e-6:
        raise FieldEnvError(
            "pde_lattice_not_integer",
            f"{what} = {raw} is not an integer lattice count (need 1 + L/Δr)",
            recovery=["choose Δr that divides L", "or set Nx,Ny,Nz directly"],
        )
    return n


@dataclass
class CartesianLattice:
    """Finite-difference sample of Ω. Counts are (Nx, Ny, Nz) in x,y,z."""

    counts: tuple[int, ...]
    spacing_m: tuple[float, ...]
    extent_m: tuple[float, ...]
    isotropic: bool
    extent_status: str
    spacing_status: str
    source: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def ndim(self) -> int:
        return len(self.counts)

    @property
    def nx(self) -> int:
        return int(self.counts[0])

    @property
    def ny(self) -> int:
        return int(self.counts[1]) if self.ndim >= 2 else 1

    @property
    def nz(self) -> int:
        return int(self.counts[2]) if self.ndim >= 3 else 1

    @property
    def sites(self) -> int:
        n = 1
        for c in self.counts:
            n *= int(c)
        return n

    @property
    def shape(self) -> tuple[int, ...]:
        """Array layout: (Nz, Ny, Nx) / (Ny, Nx) / (Nx,)."""

        if self.ndim == 1:
            return (self.nx,)
        if self.ndim == 2:
            return (self.ny, self.nx)
        return (self.nz, self.ny, self.nx)

    @property
    def axis_spacing(self) -> tuple[float, ...]:
        """Spacings matching ``shape`` axes (z,y,x) or (y,x) or (x)."""

        if self.ndim == 1:
            return (self.spacing_m[0],)
        if self.ndim == 2:
            return (self.spacing_m[1], self.spacing_m[0])
        return (self.spacing_m[2], self.spacing_m[1], self.spacing_m[0])

    @property
    def dx(self) -> float:
        return float(self.spacing_m[0])

    def euler_dt(self, *, safety: float = 0.2) -> float:
        s = min(self.spacing_m)
        return float(safety * s * s / max(self.ndim, 1))

    def as_dict(self) -> dict[str, Any]:
        return {
            "counts": {"Nx": self.nx, "Ny": self.ny, "Nz": self.nz},
            "shape": list(self.shape),
            "sites": self.sites,
            "extent_m": list(self.extent_m),
            "spacing_m": {
                "dx": self.spacing_m[0],
                "dy": self.spacing_m[1] if self.ndim >= 2 else self.spacing_m[0],
                "dz": self.spacing_m[2] if self.ndim >= 3 else self.spacing_m[0],
            },
            "isotropic": self.isotropic,
            "extent_status": self.extent_status,
            "spacing_status": self.spacing_status,
            "source": dict(self.source),
            "notes": list(self.notes),
            "formula": "Δx=Lx/(Nx-1); x_ijk=(i Δx, j Δy, k Δz); u_ijk≈u(x_ijk,t)",
            "not_the_pde": True,
            "physical_validation": False,
            "digest": sha256_payload(
                {
                    "counts": list(self.counts),
                    "spacing_m": [round(x, 16) for x in self.spacing_m],
                    "extent_m": [round(x, 16) for x in self.extent_m],
                    "extent_status": self.extent_status,
                    "spacing_status": self.spacing_status,
                }
            ),
        }


def _merged_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    nested = spec.get("lattice")
    if nested is None:
        nested = spec.get("discretization")
    if isinstance(nested, dict):
        out = {**nested, **out}
    return out


def parse_lattice(spec: dict[str, Any], *, ndim: int) -> CartesianLattice:
    """Build (L, N, Δ) from any complete pair. SI metres at the boundary."""

    spec = _merged_spec(spec)
    L_scale, L_unit = _unit_m(_first(spec, "L_unit", "extent_unit"), default="m")
    d_scale, d_unit = _unit_m(_first(spec, "delta_unit", "resolution_unit", "L_unit"), default=L_unit)
    L_iso = _num(_first(spec, "L", "extent", "L_m"))
    Lx = _num(_first(spec, "Lx", "Lx_m", "L_x"))
    Ly = _num(_first(spec, "Ly", "Ly_m", "L_y"))
    Lz = _num(_first(spec, "Lz", "Lz_m", "L_z"))
    if L_iso is not None:
        Lx = L_iso if Lx is None else Lx
        Ly = L_iso if Ly is None else Ly
        Lz = L_iso if Lz is None else Lz
    if Lx is not None:
        Lx *= L_scale
    if Ly is not None:
        Ly *= L_scale
    if Lz is not None:
        Lz *= L_scale

    delta_r = _num(_first(spec, "delta_r", "dr", "resolution", "delta_r_m", "field_resolution"))
    dx = _num(_first(spec, "dx", "delta_x", "Dx"))
    dy = _num(_first(spec, "dy", "delta_y", "Dy"))
    dz = _num(_first(spec, "dz", "delta_z", "Dz"))
    if delta_r is not None:
        delta_r *= d_scale
        dx = delta_r if dx is None else dx * d_scale
        dy = delta_r if dy is None else dy * d_scale
        dz = delta_r if dz is None else dz * d_scale
    else:
        if dx is not None:
            dx *= d_scale
        if dy is not None:
            dy *= d_scale
        if dz is not None:
            dz *= d_scale

    n_iso = _first(spec, "n", "N")
    Nx = _first(spec, "Nx", "nx", "n_x")
    Ny = _first(spec, "Ny", "ny", "n_y")
    Nz = _first(spec, "Nz", "nz", "n_z")
    if n_iso is not None:
        Nx = n_iso if Nx is None else Nx
        Ny = n_iso if Ny is None else Ny
        Nz = n_iso if Nz is None else Nz
    Nx_i = None if Nx is None else int(Nx)
    Ny_i = None if Ny is None else int(Ny)
    Nz_i = None if Nz is None else int(Nz)

    source = {
        "L": L_iso,
        "Lx": _first(spec, "Lx", "Lx_m", "L_x"),
        "Ly": _first(spec, "Ly", "Ly_m", "L_y"),
        "Lz": _first(spec, "Lz", "Lz_m", "L_z"),
        "L_unit": L_unit,
        "delta_r": _first(spec, "delta_r", "dr", "resolution", "delta_r_m", "field_resolution"),
        "dx": _first(spec, "dx", "delta_x", "Dx"),
        "dy": _first(spec, "dy", "delta_y", "Dy"),
        "dz": _first(spec, "dz", "delta_z", "Dz"),
        "delta_unit": d_unit,
        "Nx": Nx_i,
        "Ny": Ny_i,
        "Nz": Nz_i,
    }
    notes = [
        "discretization of a continuous PDE, not a lattice map",
        "u_ijk(t) ≈ u(x_ijk, t)",
    ]

    extents: list[float | None]
    counts: list[int | None]
    spaces: list[float | None]
    if ndim == 1:
        extents, counts, spaces = [Lx], [Nx_i], [dx]
    elif ndim == 2:
        extents, counts, spaces = [Lx, Ly], [Nx_i, Ny_i], [dx, dy]
    else:
        extents, counts, spaces = [Lx, Ly, Lz], [Nx_i, Ny_i, Nz_i], [dx, dy, dz]

    out_L: list[float] = []
    out_N: list[int] = []
    out_d: list[float] = []
    used_grid_units = False
    used_declared_spacing = False

    for i, (L, N, d) in enumerate(zip(extents, counts, spaces, strict=True)):
        axis = "xyz"[i]
        if L is not None and L <= 0:
            raise FieldEnvError("pde_lattice_extent", f"L{axis} must be > 0")
        if d is not None and d <= 0:
            raise FieldEnvError("pde_lattice_spacing", f"Δ{axis} must be > 0")
        have = (L is not None, N is not None, d is not None)
        if have == (True, True, True):
            expect = float(L) / float(N - 1)
            if abs(expect - float(d)) > 1.0e-9 * max(1.0, abs(expect)):
                raise FieldEnvError(
                    "pde_lattice_inconsistent",
                    f"{axis}: L/(N-1)={expect} ≠ Δ={d}",
                    recovery=["omit N and keep L and Δr", "or omit Δr and keep L and N"],
                )
            out_L.append(float(L))
            out_N.append(int(N))
            out_d.append(float(d))
            used_declared_spacing = True
        elif have == (True, True, False):
            if int(N) < 2:
                raise FieldEnvError("pde_lattice_n", "N must be ≥ 2")
            out_L.append(float(L))
            out_N.append(int(N))
            out_d.append(float(L) / float(N - 1))
        elif have == (True, False, True):
            raw = 1.0 + float(L) / float(d)
            n = _int_count(raw, what=f"N{axis}=1+L/Δ")
            out_L.append(float(L))
            out_N.append(n)
            out_d.append(float(d))
            used_declared_spacing = True
        elif have == (False, True, True):
            out_N.append(int(N))
            out_d.append(float(d))
            out_L.append(float(d) * float(N - 1))
            used_declared_spacing = True
        elif have == (False, True, False):
            if int(N) < _MIN_AXIS:
                raise FieldEnvError("pde_lattice_n", f"N{axis} must be ≥ {_MIN_AXIS}")
            out_N.append(int(N))
            out_d.append(1.0)
            out_L.append(float(N - 1))
            used_grid_units = True
        elif have == (False, False, True):
            raise FieldEnvError(
                "pde_lattice_incomplete",
                f"{axis}: Δr alone does not determine L or N",
                recovery=["set L and Δr", "or set N and Δr"],
            )
        else:
            raise FieldEnvError(
                "pde_lattice_incomplete",
                f"{axis}: need (L,N), (L,Δr), or (N,Δr)",
                recovery=["L=0.1, delta_r=0.00625", "or n=16"],
            )

    if used_grid_units:
        extent_status = "missing"
        spacing_status = "grid_units"
        notes.append("physical extent L is missing; spacing is one grid unit, not metres")
    else:
        extent_status = "declared"
        spacing_status = "declared" if used_declared_spacing else "computed"

    for n in out_N:
        if n < _MIN_AXIS or n > _MAX_AXIS:
            raise FieldEnvError(
                "pde_lattice_n",
                f"each axis must be {_MIN_AXIS}..{_MAX_AXIS}, got {n}",
                recovery=["16^3, 32^3, 64^3", "128^3 needs allow_large and N≤128"],
            )
    sites = 1
    for n in out_N:
        sites *= n
    allow_large = bool(spec.get("allow_large"))
    cap = _MAX_SITES_LARGE if allow_large else _MAX_SITES
    if sites > cap:
        raise FieldEnvError(
            "pde_lattice_too_large",
            f"{sites} sites exceeds cap {cap} (a (0.1 m)^3 field at 1 mm is ~101³≈1e6)",
            recovery=["N=16,32,64", "allow_large=true for up to 128³", "do not silently downsample"],
        )
    if allow_large and sites > _MAX_SITES:
        notes.append(f"allow_large: running {sites} sites; Euler cost scales with N³")

    iso = all(abs(out_d[0] - d) <= 1.0e-12 * max(1.0, abs(out_d[0])) for d in out_d)
    return CartesianLattice(
        counts=tuple(out_N),
        spacing_m=tuple(out_d),
        extent_m=tuple(out_L),
        isotropic=iso,
        extent_status=extent_status,
        spacing_status=spacing_status,
        source=source,
        notes=notes,
    )


def lattice_help() -> dict[str, Any]:
    return {
        "pde": "continuous; this layer only samples Ω",
        "specify": [
            "(Lx,Ly,Lz, Nx,Ny,Nz)",
            "(Lx,Ly,Lz, Δr) isotropic",
            "(Δx,Δy,Δz) with L or N",
        ],
        "formula": "Δx=Lx/(Nx-1); Nx=1+Lx/Δr",
        "example": {
            "L_m": 0.1,
            "delta_r_m": 0.001,
            "Nx": 101,
            "sites": 101 ** 3,
            "note": "≈10^6; needs allow_large; not the default run",
        },
        "caps": {"sites": _MAX_SITES, "sites_allow_large": _MAX_SITES_LARGE, "N_axis": _MAX_AXIS},
        "units": "SI metres at the boundary; source unit retained",
        "resolution_is_an_experiment": "16^3 → 32^3 → 64^3 → 128^3 at fixed L",
    }
