"""A1 corpus catalog: OpenNeuro IDs, phases, and honest size notes.

Sizes are latest OpenNeuro snapshot bytes (queried 2026-08-29).
``physical_validation`` stays false. These are public BIDS releases, not
a subject and not a recovered Heschl's gyrus law.
"""

from __future__ import annotations

from typing import Any

# Snapshot sizes from OpenNeuro GraphQL (2026-08-29).
DATASETS: dict[str, dict[str, Any]] = {
    "ds004993": {
        "name": "WIRED ICM sample iEEG (movie trailers)",
        "modality": "ieeg",
        "bytes": 319_927_247,
        "phase": 1,
        "role": "small iEEG smoke test",
    },
    "ds005574": {
        "name": "Podcast ECoG (natural story listening)",
        "modality": "ecog",
        "bytes": 3_483_284_760,
        "phase": 1,
        "role": "first encoding-model train set",
    },
    "ds008460": {
        "name": "Frequency cortical magnification, auditory cortex 7T",
        "modality": "fmri",
        "bytes": 8_173_186_947,
        "phase": 1,
        "role": "7T tonotopy",
    },
    "ds004703": {
        "name": "PassiveListen speech sEEG",
        "modality": "seeg",
        "bytes": 13_278_807_157,
        "phase": 1,
        "role": "Heschl/STG sEEG speech",
    },
    "ds003082": {
        "name": "Auditory cortex mapping MEG (pure tone)",
        "modality": "meg",
        "bytes": 14_215_257_908,
        "phase": 1,
        "role": "pure-tone MEG",
    },
    "ds006234": {
        "name": "Auditory naming iEEG",
        "modality": "ieeg",
        "bytes": 47_167_316_634,
        "phase": 1,
        "role": "naming iEEG (not ds006910)",
    },
    "ds006928": {
        "name": "Laminar 7T tone prediction / adaptation in auditory cortex",
        "modality": "fmri",
        "bytes": 188_793_031_166,
        "phase": 1,
        "role": "laminar 7T; largest Phase 1 download",
    },
    "ds001942": {
        "name": "7T auditory cortical + subcortical",
        "modality": "fmri",
        "bytes": None,
        "phase": 2,
        "role": "after Phase 1 electrophys raw is dropped",
    },
    "ds006642": {
        "name": "Tonotopy portion (phase 2)",
        "modality": "fmri",
        "bytes": None,
        "phase": 2,
        "role": "tonotopy only; do not pull unused tasks first",
    },
    "ds004356": {
        "name": "High-rate auditory EEG",
        "modality": "eeg",
        "bytes": 213_000_000_000,
        "phase": 3,
        "role": "OOD EEG; after the model works",
        "approx": True,
    },
    "ds006468": {
        "name": "MEG-SCANS",
        "modality": "meg",
        "bytes": 204_000_000_000,
        "phase": 3,
        "role": "OOD MEG",
        "approx": True,
    },
}

PHASE1 = tuple(k for k, v in DATASETS.items() if v["phase"] == 1)
# Smallest first so training can start before the 189 GB laminar set lands.
PHASE1_DOWNLOAD_ORDER = (
    "ds004993",
    "ds005574",
    "ds008460",
    "ds004703",
    "ds003082",
    "ds006234",
    "ds006928",
)

# aws s3 sync filters. Last matching rule wins. Prefer derivatives / skip NLP weights.
S3_FILTERS: dict[str, dict[str, list[str]]] = {
    "ds005574": {
        "exclude_first": ["*"],
        "include": [
            "derivatives/ecogprep/*/ieeg/*highgamma*",
            "stimuli/podcast.wav",
            "stimuli/spectral/*",
            "dataset_description.json",
            "participants.tsv",
            "README",
        ],
    },
    "ds003082": {
        "exclude": ["sub-emptyroom/*", ".datalad/*", ".git/*"],
    },
    "ds008460": {
        "exclude_first": ["*"],
        "include": [
            "sub-*/func/*",
            "dataset_description.json",
            "participants.tsv",
            "README",
            "task-*_bold.json",
            "events.json",
        ],
    },
    "ds006928": {
        "exclude_first": ["*"],
        "include": [
            "sub-*/ses-*/func/*",
            "dataset_description.json",
            "participants.tsv",
            "README",
        ],
    },
}


def phase_ids(phase: int) -> tuple[str, ...]:
    if int(phase) == 1:
        return PHASE1_DOWNLOAD_ORDER
    return tuple(k for k, v in DATASETS.items() if v["phase"] == int(phase))


def catalog_payload() -> dict[str, Any]:
    phase1_bytes = sum(int(DATASETS[k]["bytes"] or 0) for k in PHASE1)
    return {
        "ok": True,
        "phase1": list(PHASE1_DOWNLOAD_ORDER),
        "phase1_bytes": phase1_bytes,
        "phase1_gb": round(phase1_bytes / 1e9, 1),
        "datasets": DATASETS,
        "workflow": "download → preprocess/train → retain derivatives → delete raw",
        "skip": ["ds006910 (overlaps ds006234)"],
        "physical_validation": False,
        "notes": [
            "Not a subject. Not Heschl's gyrus identification by itself.",
            "Phase 3 EEG/MEG stays off disk until the encoding model works.",
        ],
    }
