"""Ingest hashed JSON/CSV records. Refuse binary formats that are not wired."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.data.kinds import KINDS

_MISSING_NATIVE = {"edf", "fif", "bdf", "nifti", "nii", "nii.gz", "snirf", "nwb", "cifti"}


class IngestFault(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail

    def as_dict(self) -> dict[str, Any]:
        return {"ok": False, "code": self.code, "detail": self.detail, "physical_validation": False}


def ingest_record(spec: Any, kind: str | None = None) -> dict[str, Any]:
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        suffix = path.name.lower().split(".")[-1]
        if suffix in _MISSING_NATIVE or path.suffix.lower() in {".edf", ".fif", ".nii"}:
            raise IngestFault(
                "native_format_missing",
                f"{path.suffix or suffix} is not wired; JSON/CSV only. EDF/FIF/NIfTI stay missing.",
            )
        import json

        spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise IngestFault("bad_record", "ingest expects a JSON object, a fixture, or a path")
    native = str(spec.get("native_format") or "").lower()
    if native in _MISSING_NATIVE:
        raise IngestFault("native_format_missing", f"{native} is not wired")
    resolved_kind = str(kind or spec.get("kind") or "eeg")
    if resolved_kind not in KINDS:
        raise IngestFault("unknown_kind", f"unknown kind {resolved_kind!r}")
    payload = spec.get("payload") or {}
    samples = payload.get("samples") or spec.get("samples") or []
    channels = spec.get("channels") or spec.get("regions") or []
    n_samples = int(spec.get("n_samples") or (len(samples[0]) if samples and isinstance(samples[0], list) else len(samples)))
    body = {
        "kind": resolved_kind,
        "channels": channels,
        "n_samples": n_samples,
        "payload": payload if payload else {"samples": samples},
        "dt": spec.get("dt"),
        "notes": [
            "hashed ingest; not thought decoding",
            "channel recordings stay channel recordings",
        ],
        "not_thought_decoding": True,
        "physical_validation": False,
        "missing_native": KINDS[resolved_kind]["native_formats_missing"],
    }
    if resolved_kind == "eeg":
        body["notes"].append("eeg_is_not_region_timeseries")
    if resolved_kind == "ecog":
        body["notes"].append("observation-eval only; not implant authoring")
    body["digest"] = sha256_payload({k: body[k] for k in ("kind", "channels", "n_samples", "payload")})
    return body
