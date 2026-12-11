"""High-D tube agent cartoon. Not the semantic space of the brain."""

from __future__ import annotations

from typing import Any

import numpy as np

from franklin_neuro.models.program import example_programs, simulate_program

CONSTITUTIVE_EQUATIONS = [
    {"id": "1", "name": "voltage", "equation": "dV/dt = -V/tau + g D V + I", "role": "state"},
    {"id": "2", "name": "conductance", "equation": "dD/dt = eta V^2 - D/tau_d", "role": "Hebbian D"},
    {"id": "3", "name": "decay", "equation": "tau, tau_d > 0", "role": "leak"},
    {"id": "4", "name": "sigmoid", "equation": "S(z) = 1/(1+exp(-z))", "role": "rate"},
    {"id": "5", "name": "input", "equation": "I(x,t) declared stimulus", "role": "drive"},
    {"id": "6", "name": "contact", "equation": "contact(A,B) iff motifs share an edge", "role": "topology"},
    {"id": "7", "name": "merge", "equation": "merge only if contact", "role": "rewrite"},
    {"id": "8", "name": "diverge", "equation": "split when D falls below motif threshold", "role": "rewrite"},
    {"id": "9", "name": "confinement", "equation": "High-D tubes vs isotropic smear", "role": "geometry"},
    {"id": "10", "name": "threshold", "equation": "motif = connected D > theta", "role": "readout"},
]

MISSING = [
    "semantic_space_of_the_brain",
    "folded_cortex",
    "whole_cell_model",
    "physical_validation",
]


def _motifs(d: np.ndarray, theta: float = 0.35) -> dict[str, Any]:
    mask = np.asarray(d, dtype=float) > theta
    seen = np.zeros(mask.shape, dtype=bool)
    labels = np.full(mask.shape, -1, dtype=int)
    n = 0
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            labels[y, x] = n
            while stack:
                cy, cx = stack.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        labels[ny, nx] = n
                        stack.append((ny, nx))
            n += 1
    return {"n_motifs": n, "labels": labels.tolist()}


def _refuse_merge(labels: np.ndarray) -> dict[str, Any]:
    ids = [int(v) for v in np.unique(labels) if v >= 0]
    if len(ids) < 2:
        return {"ok": False, "reason": "need two motifs", "code": "merge_without_contact"}
    a, b = ids[0], ids[1]
    contact = False
    h, w = labels.shape
    for y in range(h):
        for x in range(w):
            if labels[y, x] != a:
                continue
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] == b:
                    contact = True
    if not contact:
        return {
            "ok": False,
            "reason": "merge without contact is refused",
            "code": "merge_without_contact",
            "from": [a, b],
        }
    return {"ok": True, "from": [a, b], "to": [a]}


def simulate_agent(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    base = example_programs()["agent"]
    merged = dict(base)
    if spec:
        merged.update({k: v for k, v in spec.items() if v is not None})
    result = simulate_program(merged)
    d = np.asarray(result.last_frames.get("D") or result.last_frames.get("u") or [[0.0]])
    v = np.asarray(result.last_frames.get("V") or result.last_frames.get("u") or d)
    before = _motifs(np.asarray((merged.get("initial") and _zero_like(d)) or d * 0 + 0.1), 0.2)
    # Use a faint initial tube mask as "before"
    init = np.zeros_like(d, dtype=float)
    init[:, d.shape[1] // 2] = 1.0
    before = _motifs(init, 0.35)
    after = _motifs(d, 0.35)
    labels = np.asarray(after["labels"])
    illegal = _refuse_merge(labels if after["n_motifs"] >= 2 else np.array([[0, -1], [-1, 1]]))
    if after["n_motifs"] < 2:
        # Force the known-failure fixture: two disjoint islands.
        islands = np.full(d.shape, -1)
        islands[1, 1] = 0
        islands[-2, -2] = 1
        illegal = _refuse_merge(islands)
    tube_var = float(np.var(d[:, d.shape[1] // 2])) + 1e-9
    iso_var = float(np.var(d)) + 1e-9
    confinement = tube_var / iso_var
    rewrite = []
    if illegal["ok"] is False:
        rewrite.append({"kind": "merge_refused", "from": illegal.get("from"), "to": None, "note": illegal["reason"]})
    if after["n_motifs"] > before["n_motifs"]:
        rewrite.append({"kind": "diverge", "from": [before["n_motifs"]], "to": [after["n_motifs"]], "note": "motif split"})
    payload = result.as_dict()
    payload.update(
        {
            "motifs_before": before,
            "motifs_after": {k: v for k, v in after.items() if k != "labels"},
            "motif_labels": after["labels"],
            "confinement_ratio": confinement,
            "illegal_merge_fixture": illegal,
            "rewrite_log": rewrite,
            "missing": list(MISSING),
            "constitutive_equations": CONSTITUTIVE_EQUATIONS,
            "not_semantic_space_of_the_brain": True,
            "physical_validation": False,
        }
    )
    payload["notes"] = list(payload.get("notes") or []) + [
        "Not the semantic space of the brain. Not a whole-cell model.",
        "Merge without contact is refused.",
    ]
    return payload


def _zero_like(d: np.ndarray) -> np.ndarray:
    return np.zeros_like(d)
