"""Named recording kinds. Binary clinical formats stay missing."""

from __future__ import annotations

from typing import Any

KINDS: dict[str, dict[str, Any]] = {
    "eeg": {
        "shape": "time × channels",
        "native_formats_wired": ["json", "csv"],
        "native_formats_missing": ["edf", "fif", "bdf"],
    },
    "ecog": {
        "shape": "time × contacts",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["edf", "fif"],
        "notes": "observation-eval only; not implant authoring",
    },
    "meg": {
        "shape": "time × channels",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["fif"],
    },
    "fnirs": {
        "shape": "time × optodes",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["snirf"],
    },
    "bold": {
        "shape": "time × regions",
        "native_formats_wired": ["json", "csv"],
        "native_formats_missing": ["nifti", "cifti"],
    },
    "spikes": {
        "shape": "spike times",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["nwb"],
    },
    "connectome": {
        "shape": "region × region",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["tvb"],
    },
    "atlas": {
        "shape": "region table",
        "native_formats_wired": ["json"],
        "native_formats_missing": ["nifti", "freesurfer"],
    },
    "semantic_graph": {
        "shape": "nodes + declared map",
        "native_formats_wired": ["json"],
        "native_formats_missing": [],
    },
}


def kind_catalogue() -> dict[str, Any]:
    return {
        "kinds": KINDS,
        "physical_validation": False,
        "not_thought_decoding": True,
    }
