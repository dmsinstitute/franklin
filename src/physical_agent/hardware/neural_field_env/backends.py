"""Interchangeable neural-field backends.

Cognition is a field u(x,t) on a discrete chart of the semantic manifold.
The API does not commit to one PDE. Each backend exposes the same step,
parameter, energy, and geometry hooks.

A physical reservoir is a backend kind, not a second architecture. The
3-D water PRC is specified as the first proposed substrate and stays
``missing`` until a hashed instrument record exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .types import BackendKind, BackendName, EnergyBreakdown, FieldEnvError, sha256_payload

#: Declared ~20 pJ/FLOP class figure for a CPU matvec, not a bench.
_J_PER_FLOP_CPU = 2.0e-11
_J_PER_FLOP_GPU = 1.0e-12
_J_SENSE = 5.0e-8
_J_ACTUATE = 8.0e-8
_J_DECODE = 3.0e-8
_J_CONTROL = 4.0e-8


def _sigmoid(z: np.ndarray, beta: float = 8.0, thresh: float = 0.0) -> np.ndarray:
    z = np.clip(beta * (z - thresh), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def mexican_hat_kernel(n: int, *, ae: float = 1.0, ai: float = 0.8,
                       se: float = 2.2, si: float = 6.0) -> np.ndarray:
    """Periodic difference-of-Gaussians kernel, rows sum near 0."""

    idx = np.arange(n)
    d = np.minimum(np.abs(idx[:, None] - idx[None, :]), n - np.abs(idx[:, None] - idx[None, :]))
    w = ae * np.exp(-(d ** 2) / (2.0 * se ** 2)) - ai * np.exp(-(d ** 2) / (2.0 * si ** 2))
    w -= w.mean(axis=1, keepdims=True)
    return w.astype(np.float64)


def _energy(flops: float, *, substrate: str, extra: EnergyBreakdown | None = None) -> EnergyBreakdown:
    rate = _J_PER_FLOP_GPU if substrate == "gpu" else _J_PER_FLOP_CPU
    evo = max(0.0, float(flops) * rate)
    base = extra or EnergyBreakdown(substrate=substrate)
    return EnergyBreakdown(
        evolution_j=base.evolution_j + evo,
        sensing_j=base.sensing_j,
        actuation_j=base.actuation_j,
        decoding_j=base.decoding_j,
        control_j=base.control_j,
        fidelity="estimated",
        substrate=substrate,
        provenance=base.provenance,
        notes=list(base.notes),
    )


@dataclass
class StepResult:
    u: np.ndarray
    energy: EnergyBreakdown
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "u": [float(x) for x in np.asarray(self.u).ravel()[:256]],
            "u_len": int(np.asarray(self.u).size),
            "energy": self.energy.as_dict(),
            "notes": list(self.notes),
            "physical_validation": False,
        }


class FieldBackend(Protocol):
    name: BackendName
    kind: BackendKind

    def reset(self, seed: int) -> np.ndarray: ...
    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult: ...
    def parameters(self) -> dict[str, Any]: ...
    def set_parameters(self, patch: dict[str, Any]) -> None: ...
    def jacobian(self, u: np.ndarray) -> np.ndarray: ...
    def digest(self) -> str: ...


@dataclass
class AmariBackend:
    """τ u̇(x) = -u(x) + ∫ w(x,y) f(u(y)) dy + I(x)."""

    name: BackendName = "amari"
    kind: BackendKind = "simulator"
    n: int = 64
    tau: float = 1.0
    beta: float = 8.0
    thresh: float = 0.15
    substrate: str = "cpu"
    seed: int = 0
    w: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    dw: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    frozen: bool = False

    def __post_init__(self) -> None:
        if self.w.size == 0:
            self.w = mexican_hat_kernel(self.n)
        if self.dw.size == 0:
            self.dw = np.zeros_like(self.w)

    def kernel(self) -> np.ndarray:
        return self.w + self.dw

    def reset(self, seed: int) -> np.ndarray:
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        return 0.02 * rng.standard_normal(self.n)

    def step(
        self,
        u: np.ndarray,
        *,
        dt: float,
        drive: np.ndarray,
        action: np.ndarray | None = None,
    ) -> StepResult:
        u = np.asarray(u, dtype=np.float64).ravel()
        drive = np.asarray(drive, dtype=np.float64).ravel()
        if u.size != self.n or drive.size != self.n:
            raise FieldEnvError("shape_mismatch", "Amari state and drive must match grid size")
        inj = drive if action is None else drive + np.asarray(action, dtype=np.float64).ravel()
        firing = _sigmoid(u, self.beta, self.thresh)
        rec = self.kernel() @ firing
        deriv = (-u + rec + inj) / max(self.tau, 1e-6)
        nxt = np.clip(u + dt * deriv, -4.0, 4.0)
        flops = 2.0 * self.n * self.n + 8.0 * self.n
        energy = _energy(flops, substrate=self.substrate)
        energy.actuation_j += _J_ACTUATE if action is not None else 0.0
        energy.sensing_j += _J_SENSE if float(np.linalg.norm(drive)) > 0 else 0.0
        return StepResult(u=nxt, energy=energy)

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        s = _sigmoid(u, self.beta, self.thresh)
        ds = self.beta * s * (1.0 - s)
        w = self.kernel()
        return (-np.eye(self.n) + w * ds[None, :]) / max(self.tau, 1e-6)

    def parameters(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "n": self.n,
            "tau": self.tau,
            "beta": self.beta,
            "thresh": self.thresh,
            "frozen": self.frozen,
            "dw_frobenius": float(np.linalg.norm(self.dw)),
            "digest": self.digest(),
        }

    def set_parameters(self, patch: dict[str, Any]) -> None:
        if self.frozen and any(k in patch for k in ("dw", "w", "tau", "beta")):
            raise FieldEnvError(
                "plasticity_frozen",
                "parameters are frozen; unfreeze to reshape dynamics",
                recovery=["call set_parameters({frozen: false})"],
            )
        if "tau" in patch:
            self.tau = float(patch["tau"])
        if "beta" in patch:
            self.beta = float(patch["beta"])
        if "thresh" in patch:
            self.thresh = float(patch["thresh"])
        if "frozen" in patch:
            self.frozen = bool(patch["frozen"])
        if "dw" in patch:
            dw = np.asarray(patch["dw"], dtype=np.float64)
            if dw.shape != self.dw.shape:
                raise FieldEnvError("shape_mismatch", "dw must match the kernel")
            self.dw = dw

    def digest(self) -> str:
        return sha256_payload({
            "name": self.name,
            "n": self.n,
            "tau": self.tau,
            "w": self.w.round(6).tolist(),
            "dw": self.dw.round(6).tolist(),
            "frozen": self.frozen,
        })


@dataclass
class ReactionDiffusionBackend:
    """∂t u = D ∇²u + F(u) on a periodic 1-D chart (FitzHugh–Nagumo-like)."""

    name: BackendName = "reaction_diffusion"
    kind: BackendKind = "simulator"
    n: int = 64
    d_u: float = 0.35
    a: float = 0.15
    b: float = 0.02
    substrate: str = "cpu"
    v: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        self.v = 0.01 * rng.standard_normal(self.n)
        return 0.02 * rng.standard_normal(self.n)

    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult:
        u = np.asarray(u, dtype=np.float64).ravel()
        inj = np.asarray(drive, dtype=np.float64).ravel()
        if action is not None:
            inj = inj + np.asarray(action, dtype=np.float64).ravel()
        lap = np.roll(u, 1) - 2.0 * u + np.roll(u, -1)
        if self.v.size != u.size:
            self.v = np.zeros_like(u)
        du = self.d_u * lap + u - (u ** 3) / 3.0 - self.v + inj
        dv = self.b * (u + self.a - 0.5 * self.v)
        nxt = np.clip(u + dt * du, -3.0, 3.0)
        self.v = self.v + dt * dv
        energy = _energy(18.0 * self.n, substrate=self.substrate)
        return StepResult(u=nxt, energy=energy)

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        n = u.size
        j = np.zeros((n, n))
        diag = 1.0 - u ** 2 - 2.0 * self.d_u
        np.fill_diagonal(j, diag)
        for i in range(n):
            j[i, (i - 1) % n] += self.d_u
            j[i, (i + 1) % n] += self.d_u
        return j

    def parameters(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "n": self.n,
                "d_u": self.d_u, "digest": self.digest()}

    def set_parameters(self, patch: dict[str, Any]) -> None:
        if "d_u" in patch:
            self.d_u = float(patch["d_u"])

    def digest(self) -> str:
        return sha256_payload({"name": self.name, "n": self.n, "d_u": self.d_u})


@dataclass
class OscillatorBackend:
    """Kuramoto-style coupled phase oscillators with amplitude."""

    name: BackendName = "oscillator"
    kind: BackendKind = "simulator"
    n: int = 32
    k: float = 0.35
    omega: np.ndarray = field(default_factory=lambda: np.zeros(0))
    substrate: str = "cpu"

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        self.omega = 0.4 + 0.2 * rng.standard_normal(self.n)
        phase = rng.uniform(-np.pi, np.pi, size=self.n)
        amp = 0.4 + 0.1 * rng.random(self.n)
        return np.concatenate([amp, phase])

    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult:
        u = np.asarray(u, dtype=np.float64).ravel()
        n = self.n
        if u.size != 2 * n:
            raise FieldEnvError("shape_mismatch", "oscillator state is [amp|phase]")
        amp, phase = u[:n], u[n:]
        inj = np.zeros(n)
        d = np.asarray(drive, dtype=np.float64).ravel()
        inj[: min(n, d.size)] += d[: min(n, d.size)]
        if action is not None:
            a = np.asarray(action, dtype=np.float64).ravel()
            inj[: min(n, a.size)] += a[: min(n, a.size)]
        if self.omega.size != n:
            self.omega = np.full(n, 0.5)
        mean = np.mean(amp * np.exp(1j * phase))
        dphase = self.omega + self.k * np.abs(mean) * np.sin(np.angle(mean) - phase) + inj
        damp = 0.15 * (1.0 - amp) + 0.05 * inj
        amp_n = np.clip(amp + dt * damp, 0.0, 2.0)
        phase_n = (phase + dt * dphase + np.pi) % (2 * np.pi) - np.pi
        nxt = np.concatenate([amp_n, phase_n])
        return StepResult(u=nxt, energy=_energy(12.0 * n * n, substrate=self.substrate))

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        n = self.n
        return -0.15 * np.eye(2 * n)

    def parameters(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "n": self.n, "k": self.k,
                "digest": self.digest()}

    def set_parameters(self, patch: dict[str, Any]) -> None:
        if "k" in patch:
            self.k = float(patch["k"])

    def digest(self) -> str:
        return sha256_payload({"name": self.name, "n": self.n, "k": self.k})


@dataclass
class HeteroclinicBackend:
    """Winner-take-all chain: saddles with directed channels (Lotka–Volterra)."""

    name: BackendName = "heteroclinic"
    kind: BackendKind = "simulator"
    n: int = 16
    rho: float = 1.6
    substrate: str = "cpu"
    channels: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def __post_init__(self) -> None:
        if self.channels.size == 0:
            c = np.eye(self.n)
            for i in range(self.n):
                c[i, (i + 1) % self.n] = 0.35
            self.channels = c

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        u = np.abs(rng.standard_normal(self.n))
        return u / (u.sum() + 1e-9)

    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult:
        u = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, None)
        inj = np.asarray(drive, dtype=np.float64).ravel()
        if action is not None:
            inj = inj + np.asarray(action, dtype=np.float64).ravel()
        growth = 1.0 - self.rho * (self.channels @ u) + inj
        nxt = np.clip(u + dt * u * growth, 0.0, 8.0)
        s = float(nxt.sum())
        if s > 1e-9:
            nxt = nxt / s
        return StepResult(u=nxt, energy=_energy(4.0 * self.n * self.n, substrate=self.substrate))

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        n = u.size
        j = np.zeros((n, n))
        cu = self.channels @ u
        for i in range(n):
            j[i, i] += (1.0 - self.rho * cu[i])
            j[i] -= self.rho * u[i] * self.channels[i]
        return j

    def parameters(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "n": self.n,
                "channel_frobenius": float(np.linalg.norm(self.channels)),
                "digest": self.digest()}

    def set_parameters(self, patch: dict[str, Any]) -> None:
        if "channels" in patch:
            c = np.asarray(patch["channels"], dtype=np.float64)
            if c.shape != self.channels.shape:
                raise FieldEnvError("shape_mismatch", "channels must match node count")
            self.channels = c
        if "rho" in patch:
            self.rho = float(patch["rho"])

    def digest(self) -> str:
        return sha256_payload({"name": self.name, "channels": self.channels.round(6).tolist()})


@dataclass
class LearnedVectorFieldBackend:
    """ż = F_θ(z) = A z + b + low-rank φ(z). θ is persistent."""

    name: BackendName = "learned_vector_field"
    kind: BackendKind = "simulator"
    dim: int = 8
    substrate: str = "cpu"
    a: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    b: np.ndarray = field(default_factory=lambda: np.zeros(0))
    p: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def __post_init__(self) -> None:
        d = self.dim
        if self.a.size == 0:
            self.a = -0.4 * np.eye(d)
        if self.b.size == 0:
            self.b = np.zeros(d)
        if self.p.size == 0:
            self.p = 0.05 * np.eye(d, 3)
        if self.q.size == 0:
            self.q = 0.05 * np.eye(3, d)

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        return 0.05 * rng.standard_normal(self.dim)

    def _f(self, z: np.ndarray) -> np.ndarray:
        hidden = np.tanh(self.q @ z)
        return self.a @ z + self.b + self.p @ hidden

    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult:
        z = np.asarray(u, dtype=np.float64).ravel()
        inj = np.zeros(self.dim)
        d = np.asarray(drive, dtype=np.float64).ravel()
        inj[: min(self.dim, d.size)] = d[: min(self.dim, d.size)]
        if action is not None:
            a = np.asarray(action, dtype=np.float64).ravel()
            inj[: min(self.dim, a.size)] += a[: min(self.dim, a.size)]
        nxt = z + dt * (self._f(z) + inj)
        nxt = np.clip(nxt, -6.0, 6.0)
        flops = 4.0 * self.dim * self.dim
        return StepResult(u=nxt, energy=_energy(flops, substrate=self.substrate))

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        z = np.asarray(u, dtype=np.float64).ravel()
        h = np.tanh(self.q @ z)
        dh = 1.0 - h ** 2
        return self.a + (self.p * dh[None, :]) @ self.q

    def parameters(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "dim": self.dim,
                "digest": self.digest()}

    def set_parameters(self, patch: dict[str, Any]) -> None:
        for key in ("a", "b", "p", "q"):
            if key in patch:
                setattr(self, key, np.asarray(patch[key], dtype=np.float64))

    def digest(self) -> str:
        return sha256_payload({
            "name": self.name,
            "a": self.a.round(6).tolist(),
            "b": self.b.round(6).tolist(),
        })


@dataclass
class PhysicalReservoirBackend:
    """First proposed substrate: 3-D water PRC. Not connected."""

    name: BackendName = "physical_reservoir"
    kind: BackendKind = "physical"
    n: int = 64

    def reset(self, seed: int) -> np.ndarray:
        raise FieldEnvError(
            "physical_backend_missing",
            "no hashed instrument record for a 3-D water PRC; "
            "use a simulator backend",
            recovery=[
                "select backend=amari",
                "attach a measured PIV/actuator trace before claiming a physical backend",
            ],
        )

    def step(self, u: np.ndarray, *, dt: float, drive: np.ndarray,
             action: np.ndarray | None = None) -> StepResult:
        raise FieldEnvError(
            "physical_backend_missing",
            "physical reservoir evolution is missing; the software interface "
            "exists so a later hashed tank experiment can replace the simulator "
            "without changing the cognitive architecture",
            recovery=["use SimulatorBackend", "do not label estimated traces as measured"],
        )

    def jacobian(self, u: np.ndarray) -> np.ndarray:
        raise FieldEnvError("physical_backend_missing", "no physical Jacobian")

    def parameters(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "available": False,
            "fidelity": "missing",
            "proposed_substrate": {
                "tank_volume_l": 200,
                "forcing": "distributed_boundary_interference",
                "sensing": "approximate_tomographic_PIV",
                "cameras": "multiple_inexpensive",
                "control": "closed_loop_boundary",
            },
            "physical_validation": False,
        }

    def set_parameters(self, patch: dict[str, Any]) -> None:
        raise FieldEnvError("physical_backend_missing", "no physical parameters to set")

    def digest(self) -> str:
        return sha256_payload({"name": self.name, "available": False})


def make_backend(name: str, *, n: int = 64, dim: int = 8,
                 substrate: str = "cpu", seed: int = 0) -> Any:
    key = (name or "amari").strip().lower()
    if key in {"amari", "basic", "neural_field"}:
        return AmariBackend(n=n, substrate=substrate, seed=seed)
    if key in {"reaction_diffusion", "rd"}:
        return ReactionDiffusionBackend(n=n, substrate=substrate)
    if key in {"oscillator", "oscillatory"}:
        return OscillatorBackend(n=min(n, 32), substrate=substrate)
    if key in {"heteroclinic", "metastable"}:
        return HeteroclinicBackend(n=min(n, 24), substrate=substrate)
    if key in {"learned_vector_field", "learned", "vf"}:
        return LearnedVectorFieldBackend(dim=dim, substrate=substrate)
    if key in {"physical", "physical_reservoir", "water_prc"}:
        return PhysicalReservoirBackend(n=n)
    raise FieldEnvError(
        "unknown_backend",
        f"unknown field backend {name!r}",
        recovery=["amari", "reaction_diffusion", "oscillator", "heteroclinic",
                  "learned_vector_field", "physical_reservoir"],
    )


def charge_decode(energy: EnergyBreakdown) -> EnergyBreakdown:
    return EnergyBreakdown(
        evolution_j=energy.evolution_j,
        sensing_j=energy.sensing_j,
        actuation_j=energy.actuation_j,
        decoding_j=energy.decoding_j + _J_DECODE,
        control_j=energy.control_j + _J_CONTROL,
        fidelity="estimated",
        substrate=energy.substrate,
        provenance=energy.provenance,
        notes=list(energy.notes),
    )


__all__ = [
    "AmariBackend",
    "FieldBackend",
    "HeteroclinicBackend",
    "LearnedVectorFieldBackend",
    "OscillatorBackend",
    "PhysicalReservoirBackend",
    "ReactionDiffusionBackend",
    "StepResult",
    "charge_decode",
    "make_backend",
    "mexican_hat_kernel",
]
