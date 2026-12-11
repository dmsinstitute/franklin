"""FEL ↔ manifold codec.

E: FEL → M places compiled concepts as localized modes.
D: M → FEL reads out modes whose field amplitude exceeds a threshold.

Relations such as heating metal → expansion are *dynamical* (kernel /
channel updates), not merely stored graph edges. The FEL graph remains
the symbolic ledger so the two memory kinds can be compared.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from .geometry import bump, concept_coordinates, site_for_vector
from .lexicon import fel_overlay_source, lexicon_rows
from .types import FieldEnvError, sha256_payload


@lru_cache(maxsize=1)
def compiled_fel_overlay() -> dict[str, Any]:
    """Compile the thermo FEL fragment against the Institute seed. Not adopted live."""

    from fel.world import compile_source, live_world

    from .lexicon import fel_thermo_source

    try:
        base = live_world()
    except Exception as exc:  # pragma: no cover
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "concepts": [],
            "physical_validation": False,
        }
    world = compile_source(fel_thermo_source(), name="neural_field_thermo", base=base)
    return {
        "ok": bool(world.ok),
        "diagnostics": [d.as_json() for d in world.diagnostics],
        "concept_ids": [c.id for c in world.concepts],
        "content_sha256": world.content_sha256,
        "lean_status": world.lean_status,
        "physical_validation": False,
        "adopted_into_institute_seed": False,
        "note": "full lexicon is declared Python; this overlay is the typed FEL slice",
    }


def concept_ids() -> list[str]:
    ids = [row["id"] for row in lexicon_rows()]
    seen: set[str] = set()
    out: list[str] = []
    for ident in ids:
        if ident in seen:
            continue
        seen.add(ident)
        out.append(ident)
    return out


class FelCodec:
    """Encode/decode between FEL concept ids and field / manifold charts."""

    def __init__(self, *, dim: int = 8, grid_n: int = 64, seed: int = 0):
        self.dim = dim
        self.grid_n = grid_n
        self.seed = seed
        self.ids = concept_ids()
        self.coords = concept_coordinates(self.ids, dim=dim, seed=seed)
        self.sites = {
            ident: site_for_vector(self.coords[ident], n=grid_n) for ident in self.ids
        }

    def encode(self, active: dict[str, float] | None = None) -> np.ndarray:
        """E: FEL activations → field drive I(x)."""

        drive = np.zeros(self.grid_n)
        for ident, amp in (active or {}).items():
            if ident not in self.sites:
                continue
            drive += bump(self.grid_n, self.sites[ident], amp=float(amp))
        return drive

    def encode_manifold(self, active: dict[str, float] | None = None) -> np.ndarray:
        z = np.zeros(self.dim)
        weight = 0.0
        for ident, amp in (active or {}).items():
            if ident not in self.coords:
                continue
            z += float(amp) * self.coords[ident]
            weight += abs(float(amp))
        if weight > 1e-9:
            z = z / weight
        return z

    def decode(self, u: np.ndarray, *, threshold: float = 0.35, top: int = 8) -> list[dict[str, Any]]:
        """D: field state → FEL concepts (modes above threshold)."""

        u = np.asarray(u, dtype=np.float64).ravel()
        scored = []
        for ident, site in self.sites.items():
            if site >= u.size:
                continue
            amp = float(u[site])
            if amp >= threshold:
                scored.append({"id": ident, "u": amp, "site": site})
        scored.sort(key=lambda row: row["u"], reverse=True)
        return scored[:top]

    def inject_working_memory(self, u: np.ndarray, concept_id: str, *, amp: float = 1.1) -> np.ndarray:
        if concept_id not in self.sites:
            raise FieldEnvError(
                "unknown_concept",
                f"{concept_id!r} is not on the chart",
                recovery=["use a lexicon or compiled FEL id"],
            )
        out = np.asarray(u, dtype=np.float64).copy()
        n = out.size
        site = self.sites[concept_id] % n
        out += bump(n, site, amp=amp)
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_concepts": len(self.ids),
            "dim": self.dim,
            "grid_n": self.grid_n,
            "seed": self.seed,
            "digest": sha256_payload({"ids": self.ids, "seed": self.seed}),
            "physical_validation": False,
        }


__all__ = ["FelCodec", "compiled_fel_overlay", "concept_ids"]
