"""A1 corpus catalog and ridge trainer (no OpenNeuro download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numpy")

from franklin_neuro.a1_corpus.catalog import PHASE1_DOWNLOAD_ORDER, catalog_payload
from franklin_neuro.a1_corpus.download import _sync_cmd
from franklin_neuro.a1_corpus.preprocess import _events_drive, _pick_indices
from franklin_neuro.a1_corpus.train import train_from_npz


def test_phase1_order_starts_small():
    assert PHASE1_DOWNLOAD_ORDER[0] == "ds004993"
    assert PHASE1_DOWNLOAD_ORDER[-1] == "ds006928"
    payload = catalog_payload()
    assert payload["phase1_gb"] > 200
    assert payload["physical_validation"] is False


def test_ridge_beats_persistence_on_linear_drive(tmp_path: Path):
    rng = np.random.default_rng(0)
    n = 400
    i = np.sin(np.linspace(0, 20, n))
    y = np.stack([np.roll(i, 3), np.roll(i, 5)], axis=0)
    y = y + 0.01 * rng.standard_normal(y.shape)
    path = tmp_path / "toy.npz"
    np.savez_compressed(path, y=y.astype(np.float32), I=i.astype(np.float32), fs=np.float32(100.0))
    fit = train_from_npz(path, delays=12, lam=0.1)
    assert fit["beats_persistence"] is True
    assert fit["n_channels"] == 2


def test_podcast_sync_skips_language_weights(tmp_path: Path):
    cmd = _sync_cmd("ds005574", tmp_path)
    joined = " ".join(cmd)
    assert "highgamma" in joined
    assert "gpt2-xl" not in joined
    assert cmd.count("--exclude") >= 1
    assert cmd.count("--include") >= 3


def test_events_drive_boxcar(tmp_path: Path):
    path = tmp_path / "events.tsv"
    path.write_text("onset\tduration\tfrequency\n0.0\t1.0\t250\n2.0\t1.0\t1000\n", encoding="utf-8")
    i = _events_drive(path, n_t=10, fs=1.0)
    assert i[0] == 250
    assert i[2] == 1000
    assert i[4] == 0


def test_anatomy_filter_ignores_stray_matches():
    names = ["RTEMP1", "A01", "A02", "A03"]
    assert _pick_indices(names, 4) == [0, 1, 2, 3]
    names = [f"STG{i}" for i in range(12)]
    assert _pick_indices(names, 12) == list(range(12))


def test_joint_encoding_beats_shuffle_on_linear_drive(tmp_path: Path):
    from franklin_neuro.a1_corpus.joint import fit_driven, train_joint

    rng = np.random.default_rng(1)
    n = 800
    i = np.sin(np.linspace(0, 40, n))
    y = np.stack([np.roll(i, 4), np.roll(i, 6)], axis=0)
    y = y + 0.02 * rng.standard_normal(y.shape)
    deriv = tmp_path / "derivatives" / "ds999999"
    deriv.mkdir(parents=True)
    np.savez_compressed(deriv / "toy.npz", y=y.astype(np.float32), I=i.astype(np.float32), fs=np.float32(100.0))
    row = fit_driven(deriv / "toy.npz", rng=rng)
    assert row is not None
    assert row["beats_shuffle"] is True
    payload = train_joint(root=tmp_path)
    assert payload["ok"] is True
    assert payload["n_beats_shuffle"] == 1
    assert payload["physical_validation"] is False
