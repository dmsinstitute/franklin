"""Pure Relational Dynamical Motif Learner — spec v0.1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from physical_agent.relational_motifs.consistency import licensed
from physical_agent.relational_motifs.encode import encode_array, quantize
from physical_agent.relational_motifs.graph import PureGraph
from physical_agent.relational_motifs.program import run
from physical_agent.relational_motifs.rcd import delta_rcd, rcd
from physical_agent.relational_motifs.rewrite import diverge, merge
from physical_agent.relational_motifs.spec import SCHEMA_ID, program_schema


def _path(n: int) -> tuple[PureGraph, list[int]]:
    g = PureGraph()
    nodes = [g.add_node() for _ in range(n)]
    for i in range(n - 1):
        g.add_edge(nodes[i], nodes[i + 1])
    return g, nodes


def test_rcd_path_equals_n_minus_one():
    g, nodes = _path(4)
    assert g.n_edges == 3
    assert rcd(g, set(nodes)) == pytest.approx(3.0)


def test_triangle_rcd_is_one():
    g = PureGraph()
    a, b, c = g.add_node(), g.add_node(), g.add_node()
    g.add_edge(a, b)
    g.add_edge(b, c)
    g.add_edge(c, a)
    assert rcd(g) == pytest.approx(1.0)


def test_unconstrained_chain_beats_split_parts():
    g2 = PureGraph()
    n = [g2.add_node() for _ in range(4)]
    g2.add_edge(n[0], n[1])
    g2.add_edge(n[2], n[3])
    g3, p = _path(4)
    assert rcd(g3) > rcd(g2, {n[0], n[1]}) + rcd(g2, {n[2], n[3]})
    assert delta_rcd(g3, [set(p[:2]), set(p[2:])]) > 0


def test_merge_identifies_nodes():
    g, nodes = _path(3)
    merge(g, nodes[0], nodes[1])
    assert g.n_nodes == 2
    assert g.n_edges == 1


def test_diverge_adds_a_relation():
    g = PureGraph()
    u = g.add_node()
    w = diverge(g, u)
    assert g.n_edges == 1
    assert w != u


def test_wl_certificate_ignores_ids():
    a, _ = _path(3)
    b, nodes = _path(3)
    assert a.certificate() == b.certificate()
    b.add_edge(nodes[0], nodes[2])
    assert a.certificate() != b.certificate()


def test_value_is_path_length():
    enc = encode_array(np.array([[0.0, 1.0, 0.5]]), n_bins=4)
    assert enc["q"].shape == (1, 3)
    assert int(enc["q"][0].max()) >= 1
    assert len(enc["obs_nodes"][0]) >= 2


def test_quantize_is_integer_bins():
    q = quantize(np.array([[0.0, 1.0, 0.5]]), n_bins=5)
    assert q.shape == (1, 3)
    assert int(q.max()) <= 4


def test_independent_noise_is_not_licensed():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(64)
    b = rng.standard_normal(64)
    qa = quantize(a[None, :], n_bins=7)[0]
    qb = quantize(b[None, :], n_bins=7)[0]
    assert licensed(qa, qb, rng, margin=0.12) is False


def test_coupled_pair_is_licensed():
    rng = np.random.default_rng(1)
    t = np.arange(96, dtype=float)
    a = np.sin(0.3 * t)
    b = np.sin(0.3 * t + 0.2) + 0.4 * a
    qa = quantize(a[None, :])[0]
    qb = quantize(b[None, :])[0]
    assert licensed(qa, qb, rng, margin=0.12) is True


def test_schema_is_honest():
    schema = program_schema()
    assert schema["schema_id"] == SCHEMA_ID
    assert schema["physical_validation"] is False
    assert schema["neural_network"] is False
    assert "rewrite" in schema["consistency_functional"]


def test_latent_recovers_hidden_systems():
    payload = run("latent", seed=0)
    assert payload["physical_validation"] is False
    assert payload["passed"] is True


def test_hierarchy_objects_of_objects():
    payload = run("hierarchy", seed=0)
    assert payload["first_level_ok"] is True
    assert payload["objects_of_objects"] is True
    assert payload["passed"] is True


def test_transfer_motif_size_matches_across_embeddings():
    payload = run("transfer", seed=0)
    assert payload["passed"] is True
    sizes = payload["motif_sizes"]
    assert sizes["series"] == sizes["field"] == sizes["irregular"]


def test_csv_roundtrip(tmp_path: Path):
    path = tmp_path / "mix.csv"
    t = np.arange(20)
    path.write_text(
        "t,a,b\n" + "\n".join(f"{ti},{np.sin(0.2 * ti)},{np.sin(0.2 * ti + 0.3)}" for ti in t),
        encoding="utf-8",
    )
    payload = run("latent", csv=path, seed=0)
    assert payload["ok"] is True
    assert payload["physical_validation"] is False
