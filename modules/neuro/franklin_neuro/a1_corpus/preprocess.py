"""Turn downloaded BIDS into standardized (y, I) tensors. Estimated features."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from franklin_neuro.a1_corpus.workspace import ensure_layout

_AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg"}
_NEURAL_EXT = {".edf", ".fif", ".bdf", ".vhdr"}
_ANATOMY = ("heschl", "heschls", "stg", "a1", "planum", "auditory", "temporal")
_MAX_CHANNELS = 96


def _neural_files(raw_root: Path) -> list[Path]:
    hits: list[Path] = []
    if not raw_root.is_dir():
        return hits
    for path in raw_root.rglob("*"):
        name = path.name.lower()
        if path.is_dir() and name.endswith(".ds"):
            hits.append(path)
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in _NEURAL_EXT:
            continue
        if "trans" in name and name.endswith(".fif"):
            continue
        hits.append(path)
    hg = [p for p in hits if "highgamma" in p.name.lower()]
    if hg:
        hits = hg
    return sorted(
        hits,
        key=lambda p: (
            0 if "highgamma" in p.name.lower() else 1,
            0 if "derivatives" in str(p) else 1,
            str(p),
        ),
    )


def _bold_files(raw_root: Path) -> list[Path]:
    if not raw_root.is_dir():
        return []
    hits = []
    for path in raw_root.rglob("*"):
        name = path.name.lower()
        if name.endswith("_bold.nii.gz") or name.endswith("_bold.nii"):
            if "sbref" in name:
                continue
            hits.append(path)
    return sorted(hits)


def _wav_files(raw_root: Path) -> list[Path]:
    if not raw_root.is_dir():
        return []
    return [p for p in raw_root.rglob("*") if p.suffix.lower() in _AUDIO_EXT]


def _spectrogram_files(raw_root: Path) -> list[Path]:
    if not raw_root.is_dir():
        return []
    return sorted(p for p in raw_root.rglob("spectrogram.hdf5") if p.is_file())


def _envelope_wav(path: Path, fs_out: float) -> np.ndarray:
    from scipy.io import wavfile

    fs, audio = wavfile.read(path)
    x = np.asarray(audio, dtype=float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x - x.mean()
    win = max(1, int(round(fs / float(fs_out))))
    pad = (-len(x)) % win
    if pad:
        x = np.pad(x, (0, pad))
    framed = x.reshape(-1, win)
    env = np.sqrt(np.mean(framed**2, axis=1))
    return env.astype(np.float32)


def _envelope_hdf5(path: Path) -> np.ndarray | None:
    try:
        import h5py
    except ImportError:
        return None
    with h5py.File(path, "r") as handle:
        arr = None
        for key in ("spectrogram", "spec", "data", "X", "features"):
            if key in handle:
                arr = np.asarray(handle[key])
                break
        if arr is None:

            def _first(group):
                for value in group.values():
                    if hasattr(value, "shape") and getattr(value, "ndim", 0) >= 1:
                        return np.asarray(value)
                    try:
                        return _first(value)
                    except Exception:
                        continue
                return None

            arr = _first(handle)
        if arr is None:
            return None
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2:
        env = arr.mean(axis=0 if arr.shape[0] <= arr.shape[1] else 1)
    else:
        env = arr.reshape(-1)
    return env.astype(np.float32)


def _resample_time(block: np.ndarray, n_out: int) -> np.ndarray:
    from scipy.signal import resample

    n_out = max(1, int(n_out))
    if block.shape[1] == n_out:
        return block.astype(np.float32)
    return resample(block, n_out, axis=1).astype(np.float32)


def _band_envelope(block: np.ndarray, sfreq: float, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, hilbert, sosfiltfilt

    nyq = 0.5 * float(sfreq)
    lo_n = min(lo / nyq, 0.95)
    hi_n = min(hi / nyq, 0.99)
    if hi_n <= lo_n or block.shape[1] < 32:
        return np.abs(block).astype(np.float32)
    sos = butter(3, (lo_n, hi_n), btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, block, axis=1)
    return np.abs(hilbert(filtered, axis=1)).astype(np.float32)


def _pick_indices(names: list[str], n_avail: int) -> list[int]:
    keep = [i for i, n in enumerate(names) if any(tag in n.lower() for tag in _ANATOMY)]
    # Only trust name tags when they recover a real subset, not 1–4 stray matches.
    if len(keep) >= 8:
        return keep[:_MAX_CHANNELS]
    return list(range(min(_MAX_CHANNELS, n_avail)))


def _load_neural(path: Path, *, fs_out: float = 100.0) -> tuple[np.ndarray, list[str], float]:
    import mne

    already_hg = "highgamma" in path.name.lower()
    is_ctf = path.is_dir() and path.name.endswith(".ds")
    is_meg = is_ctf or "meg" in path.name.lower()
    if is_ctf:
        raw = mne.io.read_raw_ctf(str(path), preload=False, verbose="error")
    elif path.suffix.lower() == ".fif":
        raw = mne.io.read_raw_fif(path, preload=False, verbose="error")
    else:
        raw = mne.io.read_raw(path, preload=False, verbose="error")

    names_all = list(raw.ch_names)
    try:
        picks = mne.pick_types(
            raw.info, meg=True, eeg=True, seeg=True, ecog=True, stim=False, exclude="bads"
        )
        if len(picks):
            candidate = [names_all[i] for i in picks]
        else:
            candidate = names_all
    except Exception:
        candidate = names_all
    keep_idx = _pick_indices(candidate, len(candidate))
    keep_names = [candidate[i] for i in keep_idx]
    sfreq = float(raw.info["sfreq"])
    n_times = int(raw.n_times)
    if len(candidate) > _MAX_CHANNELS and len(keep_idx) >= _MAX_CHANNELS:
        probe_stop = min(n_times, max(int(sfreq * 5.0), 256))
        probe = np.asarray(raw.get_data(picks=candidate, start=0, stop=probe_stop), dtype=np.float32)
        order = np.argsort(probe.var(axis=1))[::-1][:_MAX_CHANNELS]
        keep_names = [candidate[int(i)] for i in order]
    do_hilbert = (not already_hg) and (not is_meg) and sfreq > 160.0

    if already_hg and sfreq <= fs_out * 1.25:
        data = np.asarray(raw.get_data(picks=keep_names), dtype=np.float32)
        return data, keep_names, sfreq

    chunk = max(int(sfreq * 8.0), 256)
    parts: list[np.ndarray] = []
    for start in range(0, n_times, chunk):
        stop = min(n_times, start + chunk)
        block = raw.get_data(picks=keep_names, start=start, stop=stop).astype(np.float32)
        if do_hilbert:
            block = _band_envelope(block, sfreq, 70.0, 150.0)
        elif is_meg and sfreq > 80.0:
            block = _band_envelope(block, sfreq, 1.0, 40.0)
        if abs(sfreq - fs_out) > 1.0:
            n_out = max(1, int(round(block.shape[1] * fs_out / sfreq)))
            block = _resample_time(block, n_out)
        parts.append(block)
    y = np.concatenate(parts, axis=1) if parts else np.zeros((len(keep_names), 1), dtype=np.float32)
    return y, keep_names, float(fs_out)


def _load_bold(path: Path) -> tuple[np.ndarray, list[str], float]:
    import nibabel as nib

    img = nib.load(path)
    shape = img.shape
    if len(shape) < 4:
        raise ValueError("not 4D BOLD")
    zooms = img.header.get_zooms()
    tr = float(zooms[3]) if len(zooms) > 3 and zooms[3] else 1.5
    nt = int(shape[3])
    dataobj = img.dataobj
    y = np.empty((1, nt), dtype=np.float32)
    for t in range(nt):
        vol = np.asanyarray(dataobj[..., t], dtype=np.float32)
        y[0, t] = float(np.nanmean(vol))
    fs = 1.0 / tr if tr > 0 else 1.0
    return y, ["bold_mean"], fs


def _events_drive(events_path: Path, n_t: int, fs: float) -> np.ndarray:
    i = np.zeros(n_t, dtype=np.float32)
    with events_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        return i
    numeric_pref = ("frequency", "freq", "stim_frequency", "f0", "hz", "value")
    for row in rows:
        try:
            onset = float(row.get("onset") or 0.0)
        except (TypeError, ValueError):
            continue
        try:
            dur = float(row.get("duration") or (1.0 / fs))
        except (TypeError, ValueError):
            dur = 1.0 / fs if fs else 1.0
        val = 1.0
        for key in numeric_pref:
            if key in row and row[key] not in (None, ""):
                try:
                    val = float(row[key])
                    break
                except (TypeError, ValueError):
                    continue
        t0 = max(0, int(round(onset * fs)))
        t1 = min(n_t, max(t0 + 1, int(round((onset + max(dur, 0.0)) * fs))))
        i[t0:t1] = val
    return i


def _sidecar_events(bold_path: Path) -> Path | None:
    name = bold_path.name
    for suf in ("_bold.nii.gz", "_bold.nii"):
        if name.endswith(suf):
            ev = bold_path.with_name(name.replace(suf, "_events.tsv"))
            if ev.is_file():
                return ev
    return None


def _match_len(i: np.ndarray, n_t: int) -> np.ndarray:
    i = np.asarray(i, dtype=np.float32).reshape(-1)
    if len(i) == n_t:
        return i
    if n_t > 1 and abs(len(i) - n_t) / max(n_t, 1) > 0.02:
        return _resample_time(i[None, :], n_t)[0]
    if len(i) < n_t:
        i = np.pad(i, (0, n_t - len(i)))
    return i[:n_t]


def preprocess_dataset(dsid: str, *, root: Path | None = None, max_files: int | None = None) -> dict[str, Any]:
    root = ensure_layout(root)
    raw_root = root / "raw" / dsid
    out_dir = root / "derivatives" / dsid
    out_dir.mkdir(parents=True, exist_ok=True)
    neural = _neural_files(raw_root)
    bold = _bold_files(raw_root)
    wavs = _wav_files(raw_root)
    specs = _spectrogram_files(raw_root)
    if max_files is None:
        max_files = 12 if neural else 8
    if not neural and not bold:
        return {
            "ok": False,
            "dataset": dsid,
            "error": "no EDF/FIF/MEG/BOLD in raw tree",
            "raw": str(raw_root),
            "physical_validation": False,
        }
    written = []
    notes = []
    stim = None
    if specs:
        stim = _envelope_hdf5(specs[0])
        if stim is not None:
            notes.append(f"stimulus from {specs[0].name}")
    if stim is None and wavs:
        try:
            stim = _envelope_wav(wavs[0], 100.0)
            notes.append(f"stimulus envelope from {wavs[0].name}")
        except Exception as exc:
            notes.append(f"stimulus envelope failed: {exc}")

    sources = neural[: max(1, int(max_files))]
    kind = "neural"
    if not sources:
        sources = bold[: max(1, int(max_files))]
        kind = "bold"
        notes.append("BOLD whole-volume mean, not an A1 ROI")

    for path in sources:
        try:
            if kind == "bold":
                y, names, fs = _load_bold(path)
            else:
                y, names, fs = _load_neural(path, fs_out=100.0)
            n_t = y.shape[1]
            events = _sidecar_events(path)
            if stim is not None:
                i = _match_len(stim, n_t)
            elif events is not None:
                i = _events_drive(events, n_t, fs)
                notes.append(f"I from {events.name}")
            else:
                i = np.zeros(n_t, dtype=np.float32)
                notes.append("no stimulus wav/events; I is zeros")
            dest = out_dir / (path.stem.replace(".nii", "") + ".npz")
            np.savez_compressed(
                dest,
                y=y.astype(np.float32),
                I=np.asarray(i, dtype=np.float32),
                fs=np.float32(fs),
                channels=np.array(names, dtype=object),
                source=str(path),
            )
            written.append(str(dest))
        except Exception as exc:
            notes.append(f"{path.name}: {exc}")
    return {
        "ok": bool(written),
        "dataset": dsid,
        "n_files": len(written),
        "written": written,
        "notes": notes[:40],
        "physical_validation": False,
    }
