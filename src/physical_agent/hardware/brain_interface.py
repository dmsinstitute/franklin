"""Non-invasive brain-interface authoring.

A next-generation interface is a machine: coupling physics plus a wearable
layout. The catalogue in this module is the physics library (what can couple
through intact skin, with declared floors). ``brain_interface_build`` searches
channel count, montage, hoop geometry and hybrid sites, then compiles a
headset assembly.

Numbers on catalogue rows are order-of-magnitude systems ranges, not
datasheets, not Franklin measurements, and not a medical-device claim.
Hybrids expose both channels; they do not invent a fusion operator. Invasive
arrays and stimulation into tissue are out of scope. ``physical_validation``
stays false.

NASA Systems Engineering Handbook (public domain) is the process layer.
Handbook text is not copied here.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA = "franklin.brain_interface.v2"

EvidenceStatus = Literal["missing", "declared", "estimated", "computed", "measured"]
Invasiveness = Literal["non_invasive"]
Family = Literal[
    "eeg",
    "meg",
    "nirs",
    "mri",
    "ultrasound",
    "stimulation",
    "hypothesized",
]
Measurand = Literal[
    "scalp_electric_potential",
    "scalp_magnetic_field",
    "hemoglobin_absorption",
    "bold_hemodynamic",
    "cerebral_blood_flow",
    "induced_electric_field",
    "unknown",
]
SafetyClass = Literal[
    "recording_passive",
    "optical_class1",
    "magnetic_environment",
    "acoustic_diagnostic",
    "stimulation_regulated",
    "unknown",
]
Biocompatibility = Literal[
    "skin_contact_electrodes",
    "skin_contact_optical",
    "no_skin_contact",
    "unknown",
]
Role = Literal["recording", "stimulation"]

PROVENANCE = (
    "declared order-of-magnitude for a systems-engineering trade study; "
    "not a manufacturer quote; not measured in Franklin; typical public "
    "BCI and neuroimaging ranges (scalp EEG centimetre smearing, MEG "
    "millimetre-scale fields, fNIRS/fMRI haemodynamic seconds)"
)

MISSING: tuple[str, ...] = (
    "subject_specific_lead_field",
    "iso_10993_biocompatibility",
    "iec_60601_medical_electrical",
    "fda_510k_or_ide",
    "skull_conductivity_map",
    "fusion_inverse_operator",
    "thought_content_decoder",
    "manufacturer_quote",
    "physical_validation",
)

_SAFETY_SCORE: dict[str, float] = {
    "recording_passive": 1.0,
    "optical_class1": 0.90,
    "acoustic_diagnostic": 0.72,
    "magnetic_environment": 0.55,
    "stimulation_regulated": 0.28,
    "unknown": 0.0,
}

_BIO_OK: dict[str, float] = {
    "no_skin_contact": 1.0,
    "skin_contact_optical": 0.92,
    "skin_contact_electrodes": 0.80,
    "unknown": 0.0,
}


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _mid(low: float, high: float) -> float:
    return math.sqrt(float(low) * float(high))


class RangeSI(BaseModel):
    """A closed interval in SI, with the source unit retained."""

    model_config = ConfigDict(extra="forbid")

    low: float
    high: float
    unit: str
    source_unit: str
    status: EvidenceStatus = "declared"
    provenance: str = PROVENANCE

    @model_validator(mode="after")
    def _ordered(self) -> RangeSI:
        if not math.isfinite(self.low) or not math.isfinite(self.high):
            raise ValueError("range bounds must be finite")
        if self.high < self.low:
            raise ValueError("range high must be >= low")
        if self.low <= 0.0:
            raise ValueError("range low must be positive")
        return self

    @property
    def typical(self) -> float:
        return _mid(self.low, self.high)


class ModalityRecord(BaseModel):
    """One physical channel that can, in principle, couple through intact skin."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    family: Family
    physical_principle: str
    measurand: Measurand
    role: Role = "recording"
    invasiveness: Invasiveness = "non_invasive"
    wearable: bool
    spatial_resolution_m: RangeSI | None = None
    temporal_resolution_s: RangeSI | None = None
    cost_usd: RangeSI | None = None
    envelope_m3: RangeSI | None = None
    mass_kg: RangeSI | None = None
    safety_class: SafetyClass
    biocompatibility: Biocompatibility
    status: Literal["catalogue", "hypothesized"] = "catalogue"
    notes: str = ""
    missing: tuple[str, ...] = ()
    physical_validation: bool = False

    @model_validator(mode="after")
    def _honest(self) -> ModalityRecord:
        if self.physical_validation:
            raise ValueError(
                f"modality {self.id!r} cannot set physical_validation; "
                "no hardware evidence is attached"
            )
        if self.invasiveness != "non_invasive":
            raise ValueError(
                f"modality {self.id!r} is not non-invasive; this catalogue refuses it"
            )
        if self.status == "catalogue":
            needed = (
                self.spatial_resolution_m,
                self.temporal_resolution_s,
                self.cost_usd,
                self.envelope_m3,
            )
            if any(item is None for item in needed):
                raise ValueError(
                    f"catalogue modality {self.id!r} needs declared spatial, "
                    "temporal, cost, and envelope ranges"
                )
        if self.role == "stimulation" and self.safety_class == "recording_passive":
            raise ValueError(
                f"stimulation modality {self.id!r} cannot claim recording_passive safety"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        return payload


class BrainInterfaceBrief(BaseModel):
    """Hard constraints plus weights for the four ranking objectives."""

    model_config = ConfigDict(extra="forbid")

    wearable_required: bool = True
    max_cost_usd: float | None = None
    max_envelope_m3: float | None = None
    stimulation_allowed: bool = False
    allow_hemodynamic_proxy: bool = True
    allow_hybrids: bool = True
    skin_contact_allowed: bool = True
    weight_spatial: float = 0.30
    weight_safety: float = 0.30
    weight_temporal: float = 0.20
    weight_cost: float = 0.20
    seed: int = 0
    compile_assembly: bool = True
    note: str = ""

    @model_validator(mode="after")
    def _weights(self) -> BrainInterfaceBrief:
        weights = (
            self.weight_spatial,
            self.weight_safety,
            self.weight_temporal,
            self.weight_cost,
        )
        if any(not math.isfinite(item) or item < 0.0 for item in weights):
            raise ValueError("objective weights must be finite and non-negative")
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("at least one objective weight must be positive")
        self.weight_spatial /= total
        self.weight_safety /= total
        self.weight_temporal /= total
        self.weight_cost /= total
        if self.max_cost_usd is not None and self.max_cost_usd <= 0.0:
            raise ValueError("max_cost_usd must be positive")
        if self.max_envelope_m3 is not None and self.max_envelope_m3 <= 0.0:
            raise ValueError("max_envelope_m3 must be positive")
        if self.stimulation_allowed:
            raise ValueError(
                "stimulation_allowed is refused in this build: Franklin authors "
                "recording wearables only. Stimulation (TMS/tFUS/tDCS) is a "
                "regulated investigational act, not a design default."
            )
        return self


class ChannelScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spatial: float | None = None
    safety: float | None = None
    temporal: float | None = None
    cost: float | None = None
    weighted: float | None = None


class InterfaceCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    modality_ids: tuple[str, ...]
    complementary_not_fused: bool = False
    wearable: bool
    spatial_resolution_m: float | None = None
    temporal_resolution_s: float | None = None
    cost_usd: float | None = None
    envelope_m3: float | None = None
    safety_class: SafetyClass
    biocompatibility: Biocompatibility
    measurands: tuple[str, ...]
    scores: ChannelScore
    notes: str = ""
    missing: tuple[str, ...] = ()
    pareto: bool = False
    rank: int | None = None
    layout: str = "catalogue"
    channel_count: int = 0
    sensor_spacing_m: float | None = None
    physics_floor_m: float | None = None
    authored: bool = False
    architecture_sha256: str = ""
    strap_width_m: float | None = None
    sites: tuple[tuple[float, float, float], ...] = ()
    falsification_test: str = ""
    physical_validation: bool = False


class Refusal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    reason: str
    detail: str = ""


class BrainInterfaceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA
    brief: dict[str, Any]
    catalogue_sha256: str
    hypothesized: list[dict[str, Any]] = Field(default_factory=list)
    hypothesized_authored: list[dict[str, Any]] = Field(default_factory=list)
    refused: list[Refusal] = Field(default_factory=list)
    feasible: list[InterfaceCandidate] = Field(default_factory=list)
    ranked: list[str] = Field(default_factory=list)
    pareto_ids: list[str] = Field(default_factory=list)
    recommendation_id: str | None = None
    assembly: dict[str, Any] | None = None
    missing: tuple[str, ...] = MISSING
    fidelity: str = "authored_wearable_layout_declared_coupling"
    physical_validation: bool = False
    note: str = (
        "Franklin authored wearable layouts. Coupling floors are declared "
        "ranges. It is not a device, not a thought decoder, not ISO 10993, "
        "and not physical_validation."
    )
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["physical_validation"] = False
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


def _si_m(low: float, high: float) -> RangeSI:
    return RangeSI(low=low, high=high, unit="m", source_unit="m")


def _si_s(low: float, high: float) -> RangeSI:
    return RangeSI(low=low, high=high, unit="s", source_unit="s")


def _si_usd(low: float, high: float) -> RangeSI:
    return RangeSI(
        low=low,
        high=high,
        unit="USD",
        source_unit="USD",
        provenance=(
            "declared USD order of magnitude for ranking only; not a price, "
            "not a quote, not checkout"
        ),
    )


def _si_m3(low: float, high: float) -> RangeSI:
    return RangeSI(low=low, high=high, unit="m3", source_unit="m3")


def _si_kg(low: float, high: float) -> RangeSI:
    return RangeSI(low=low, high=high, unit="kg", source_unit="kg")


def _mod(**kwargs: Any) -> ModalityRecord:
    kwargs.setdefault("missing", ("iso_10993_biocompatibility", "fda_510k_or_ide"))
    return ModalityRecord(**kwargs)


def modality_catalogue() -> tuple[ModalityRecord, ...]:
    """Selectable non-invasive recording channels plus hypothesized rows."""

    return (
        _mod(
            id="scalp_eeg_wet",
            name="Wet-electrode scalp EEG",
            family="eeg",
            physical_principle="volume-conducted electric potential at the scalp",
            measurand="scalp_electric_potential",
            wearable=True,
            spatial_resolution_m=_si_m(0.020, 0.060),
            temporal_resolution_s=_si_s(0.001, 0.004),
            cost_usd=_si_usd(2.0e2, 8.0e3),
            envelope_m3=_si_m3(0.002, 0.008),
            mass_kg=_si_kg(0.15, 0.80),
            safety_class="recording_passive",
            biocompatibility="skin_contact_electrodes",
            notes="Gel/abrasion skin prep; centimetre-scale smearing through skull.",
        ),
        _mod(
            id="scalp_eeg_dry",
            name="Dry-electrode scalp EEG",
            family="eeg",
            physical_principle="volume-conducted electric potential at the scalp",
            measurand="scalp_electric_potential",
            wearable=True,
            spatial_resolution_m=_si_m(0.025, 0.070),
            temporal_resolution_s=_si_s(0.001, 0.004),
            cost_usd=_si_usd(4.0e2, 1.2e4),
            envelope_m3=_si_m3(0.002, 0.008),
            mass_kg=_si_kg(0.20, 0.90),
            safety_class="recording_passive",
            biocompatibility="skin_contact_electrodes",
            notes="Higher contact impedance than wet; still skull-smeared.",
        ),
        _mod(
            id="capacitive_eeg",
            name="Capacitive / insulated scalp EEG",
            family="eeg",
            physical_principle="displacement-current coupling through hair/insulation",
            measurand="scalp_electric_potential",
            wearable=True,
            spatial_resolution_m=_si_m(0.030, 0.080),
            temporal_resolution_s=_si_s(0.001, 0.005),
            cost_usd=_si_usd(8.0e2, 1.5e4),
            envelope_m3=_si_m3(0.002, 0.007),
            mass_kg=_si_kg(0.20, 0.70),
            safety_class="recording_passive",
            biocompatibility="skin_contact_electrodes",
            notes="Less skin prep; weaker SNR; still not millimetre source imaging.",
        ),
        _mod(
            id="squid_meg",
            name="SQUID MEG in a magnetically shielded room",
            family="meg",
            physical_principle="superconducting quantum interference of neuromagnetic fields",
            measurand="scalp_magnetic_field",
            wearable=False,
            spatial_resolution_m=_si_m(0.003, 0.012),
            temporal_resolution_s=_si_s(0.001, 0.003),
            cost_usd=_si_usd(1.5e6, 4.0e6),
            envelope_m3=_si_m3(20.0, 80.0),
            mass_kg=_si_kg(2.0e3, 8.0e3),
            safety_class="recording_passive",
            biocompatibility="no_skin_contact",
            notes="Not a wearable. Shielded room dominates space and cost.",
        ),
        _mod(
            id="opm_meg",
            name="Optically pumped magnetometer MEG",
            family="meg",
            physical_principle="atomic magnetometry of neuromagnetic fields at the scalp",
            measurand="scalp_magnetic_field",
            wearable=False,
            spatial_resolution_m=_si_m(0.004, 0.015),
            temporal_resolution_s=_si_s(0.001, 0.004),
            cost_usd=_si_usd(2.0e5, 1.2e6),
            envelope_m3=_si_m3(8.0, 40.0),
            mass_kg=_si_kg(50.0, 5.0e2),
            safety_class="recording_passive",
            biocompatibility="no_skin_contact",
            notes=(
                "Sensor helmet can sit on the head; residual-field coils and a "
                "quiet magnetic environment usually are not walk-around. "
                "Counted as an installation, not a wearable, until that "
                "envelope is measured."
            ),
            missing=(
                "iso_10993_biocompatibility",
                "fda_510k_or_ide",
                "residual_field_coil_envelope",
            ),
        ),
        _mod(
            id="fnirs_cw",
            name="Continuous-wave fNIRS",
            family="nirs",
            physical_principle="near-infrared absorption by haemoglobin",
            measurand="hemoglobin_absorption",
            wearable=True,
            spatial_resolution_m=_si_m(0.015, 0.035),
            temporal_resolution_s=_si_s(0.10, 1.0),
            cost_usd=_si_usd(5.0e3, 8.0e4),
            envelope_m3=_si_m3(0.002, 0.010),
            mass_kg=_si_kg(0.30, 2.0),
            safety_class="optical_class1",
            biocompatibility="skin_contact_optical",
            notes="Haemodynamic proxy of superficial cortex, not spike timing.",
        ),
        _mod(
            id="hd_dot",
            name="High-density diffuse optical tomography",
            family="nirs",
            physical_principle="dense NIR sampling inverted to haemoglobin maps",
            measurand="hemoglobin_absorption",
            wearable=True,
            spatial_resolution_m=_si_m(0.010, 0.025),
            temporal_resolution_s=_si_s(0.10, 1.0),
            cost_usd=_si_usd(4.0e4, 3.0e5),
            envelope_m3=_si_m3(0.004, 0.020),
            mass_kg=_si_kg(0.80, 4.0),
            safety_class="optical_class1",
            biocompatibility="skin_contact_optical",
            notes="Finer optical sampling than sparse fNIRS; still haemodynamic.",
        ),
        _mod(
            id="fmri_bold",
            name="BOLD fMRI",
            family="mri",
            physical_principle="blood-oxygen-level-dependent MRI contrast",
            measurand="bold_hemodynamic",
            wearable=False,
            spatial_resolution_m=_si_m(0.002, 0.004),
            temporal_resolution_s=_si_s(0.8, 2.5),
            cost_usd=_si_usd(1.0e6, 3.0e6),
            envelope_m3=_si_m3(40.0, 120.0),
            mass_kg=_si_kg(5.0e3, 2.0e4),
            safety_class="magnetic_environment",
            biocompatibility="no_skin_contact",
            notes="Millimetre haemodynamic maps in a scanner. Not wearable.",
        ),
        _mod(
            id="tcd_doppler",
            name="Transcranial Doppler ultrasound",
            family="ultrasound",
            physical_principle="Doppler shift from cerebral arterial flow",
            measurand="cerebral_blood_flow",
            wearable=True,
            spatial_resolution_m=_si_m(0.010, 0.040),
            temporal_resolution_s=_si_s(0.010, 0.050),
            cost_usd=_si_usd(4.0e3, 4.0e4),
            envelope_m3=_si_m3(0.001, 0.006),
            mass_kg=_si_kg(0.20, 1.5),
            safety_class="acoustic_diagnostic",
            biocompatibility="skin_contact_optical",
            notes="Vessel flow, not a neural source map. Kept as a vascular channel.",
        ),
        ModalityRecord(
            id="acousto_electric",
            name="Acousto-electric source imaging (hypothesized)",
            family="hypothesized",
            physical_principle="ultrasound tagging of tissue resistivity / current",
            measurand="unknown",
            wearable=False,
            safety_class="unknown",
            biocompatibility="unknown",
            status="hypothesized",
            notes=(
                "A candidate next-generation coupling. Spatial and temporal "
                "performance through intact skull stay missing until a "
                "falsifying measurement exists."
            ),
            missing=(
                "spatial_resolution_m",
                "temporal_resolution_s",
                "cost_usd",
                "skull_transmission",
                "fusion_inverse_operator",
                "iso_10993_biocompatibility",
            ),
        ),
        ModalityRecord(
            id="rf_scattering_encephalography",
            name="RF / microwave scattering encephalography (hypothesized)",
            family="hypothesized",
            physical_principle="scattered radiofrequency field modulated by tissue",
            measurand="unknown",
            wearable=True,
            safety_class="unknown",
            biocompatibility="unknown",
            status="hypothesized",
            notes="No declared through-skull neural resolution in this catalogue.",
            missing=(
                "spatial_resolution_m",
                "temporal_resolution_s",
                "sar_safety",
                "iso_10993_biocompatibility",
            ),
        ),
        ModalityRecord(
            id="walkaround_opm",
            name="Walk-around OPM-MEG without a shielded volume (hypothesized)",
            family="hypothesized",
            physical_principle="OPM sensors in uncontrolled ambient field",
            measurand="scalp_magnetic_field",
            wearable=True,
            safety_class="recording_passive",
            biocompatibility="no_skin_contact",
            status="hypothesized",
            notes=(
                "The wearable MEG people want. Ambient-field rejection at "
                "femtotesla neural amplitudes is the missing measurement."
            ),
            missing=(
                "spatial_resolution_m",
                "temporal_resolution_s",
                "ambient_field_rejection",
                "residual_field_coil_envelope",
            ),
        ),
    )


OUT_OF_SCOPE_INVASIVE: tuple[dict[str, str], ...] = (
    {
        "id": "utah_array",
        "reason": "invasive",
        "detail": "Penetrating microelectrode array. Out of scope for this study.",
    },
    {
        "id": "ecog",
        "reason": "invasive",
        "detail": "Subdural grid. Out of scope for this study.",
    },
    {
        "id": "stentrode",
        "reason": "endovascular",
        "detail": "Endovascular implant is not non-invasive intact-skin coupling.",
    },
)


def catalogue_sha256() -> str:
    rows = [item.as_dict() for item in modality_catalogue()]
    return _sha256({"modalities": rows, "out_of_scope": list(OUT_OF_SCOPE_INVASIVE)})


def _hemodynamic(measurand: str) -> bool:
    return measurand in {"hemoglobin_absorption", "bold_hemodynamic", "cerebral_blood_flow"}


def _passes_constraints(
    modality: ModalityRecord, brief: BrainInterfaceBrief
) -> Refusal | None:
    if modality.status != "catalogue":
        return Refusal(
            id=modality.id,
            reason="hypothesized",
            detail="missing declared performance; listed, not ranked",
        )
    if modality.role == "stimulation":
        return Refusal(
            id=modality.id,
            reason="stimulation",
            detail="recording-only trade study",
        )
    if brief.wearable_required and not modality.wearable:
        return Refusal(id=modality.id, reason="not_wearable", detail=modality.notes)
    if not brief.allow_hemodynamic_proxy and _hemodynamic(modality.measurand):
        return Refusal(
            id=modality.id,
            reason="hemodynamic_proxy_excluded",
            detail=f"measurand {modality.measurand}",
        )
    if (
        not brief.skin_contact_allowed
        and modality.biocompatibility.startswith("skin_contact")
    ):
        return Refusal(
            id=modality.id,
            reason="skin_contact_excluded",
            detail=modality.biocompatibility,
        )
    cost = modality.cost_usd.typical if modality.cost_usd else None
    if brief.max_cost_usd is not None and cost is not None and cost > brief.max_cost_usd:
        return Refusal(
            id=modality.id,
            reason="over_cost",
            detail=f"typical {cost:.0f} USD > max {brief.max_cost_usd:.0f} USD",
        )
    envelope = modality.envelope_m3.typical if modality.envelope_m3 else None
    if (
        brief.max_envelope_m3 is not None
        and envelope is not None
        and envelope > brief.max_envelope_m3
    ):
        return Refusal(
            id=modality.id,
            reason="over_envelope",
            detail=f"typical {envelope:.4f} m3 > max {brief.max_envelope_m3:.4f} m3",
        )
    return None


def _log_score(value: float, low: float, high: float) -> float:
    """1 is best for a quantity we want small (resolution, cost, time)."""

    if high <= low:
        return 1.0
    span = math.log(high) - math.log(low)
    if span <= 0.0:
        return 1.0
    clipped = min(max(value, low), high)
    return (math.log(high) - math.log(clipped)) / span


def _score_set(candidates: list[InterfaceCandidate], brief: BrainInterfaceBrief) -> None:
    spatial = [item.spatial_resolution_m for item in candidates if item.spatial_resolution_m]
    temporal = [
        item.temporal_resolution_s for item in candidates if item.temporal_resolution_s
    ]
    costs = [item.cost_usd for item in candidates if item.cost_usd]
    s_lo, s_hi = (min(spatial), max(spatial)) if spatial else (1.0, 1.0)
    t_lo, t_hi = (min(temporal), max(temporal)) if temporal else (1.0, 1.0)
    c_lo, c_hi = (min(costs), max(costs)) if costs else (1.0, 1.0)
    for item in candidates:
        spatial_s = (
            _log_score(item.spatial_resolution_m, s_lo, s_hi)
            if item.spatial_resolution_m
            else None
        )
        temporal_s = (
            _log_score(item.temporal_resolution_s, t_lo, t_hi)
            if item.temporal_resolution_s
            else None
        )
        cost_s = _log_score(item.cost_usd, c_lo, c_hi) if item.cost_usd else None
        safety_s = _SAFETY_SCORE.get(item.safety_class)
        if None in (spatial_s, temporal_s, cost_s, safety_s):
            item.scores = ChannelScore(
                spatial=spatial_s,
                safety=safety_s,
                temporal=temporal_s,
                cost=cost_s,
                weighted=None,
            )
            continue
        weighted = (
            brief.weight_spatial * spatial_s
            + brief.weight_safety * safety_s
            + brief.weight_temporal * temporal_s
            + brief.weight_cost * cost_s
        )
        item.scores = ChannelScore(
            spatial=spatial_s,
            safety=safety_s,
            temporal=temporal_s,
            cost=cost_s,
            weighted=weighted,
        )


def _dominates(left: InterfaceCandidate, right: InterfaceCandidate) -> bool:
    keys = ("spatial", "safety", "temporal", "cost")
    l_s = left.scores.model_dump()
    r_s = right.scores.model_dump()
    if any(l_s[key] is None or r_s[key] is None for key in keys):
        return False
    ge = all(float(l_s[key]) >= float(r_s[key]) for key in keys)
    gt = any(float(l_s[key]) > float(r_s[key]) for key in keys)
    return ge and gt


def _pareto(candidates: list[InterfaceCandidate]) -> set[str]:
    scored = [item for item in candidates if item.scores.weighted is not None]
    front: set[str] = set()
    for item in scored:
        if any(_dominates(other, item) for other in scored if other.id != item.id):
            continue
        front.add(item.id)
    return front


def _from_modality(modality: ModalityRecord) -> InterfaceCandidate:
    assert modality.spatial_resolution_m is not None
    assert modality.temporal_resolution_s is not None
    assert modality.cost_usd is not None
    assert modality.envelope_m3 is not None
    return InterfaceCandidate(
        id=modality.id,
        name=modality.name,
        modality_ids=(modality.id,),
        wearable=modality.wearable,
        spatial_resolution_m=modality.spatial_resolution_m.typical,
        temporal_resolution_s=modality.temporal_resolution_s.typical,
        cost_usd=modality.cost_usd.typical,
        envelope_m3=modality.envelope_m3.typical,
        safety_class=modality.safety_class,
        biocompatibility=modality.biocompatibility,
        measurands=(modality.measurand,),
        scores=ChannelScore(),
        notes=modality.notes,
        missing=tuple(modality.missing),
    )


def _hybrid(left: ModalityRecord, right: ModalityRecord) -> InterfaceCandidate | None:
    if left.family == right.family:
        return None
    if left.id > right.id:
        left, right = right, left
    rows = (left, right)
    if any(item.spatial_resolution_m is None for item in rows):
        return None
    spatial = min(item.spatial_resolution_m.typical for item in rows)
    temporal = min(item.temporal_resolution_s.typical for item in rows)  # type: ignore[union-attr]
    cost = sum(item.cost_usd.typical for item in rows)  # type: ignore[union-attr]
    envelope = sum(item.envelope_m3.typical for item in rows)  # type: ignore[union-attr]
    safety = min(rows, key=lambda item: _SAFETY_SCORE[item.safety_class]).safety_class
    bio = min(rows, key=lambda item: _BIO_OK[item.biocompatibility]).biocompatibility
    return InterfaceCandidate(
        id=f"{left.id}+{right.id}",
        name=f"{left.name} + {right.name}",
        modality_ids=(left.id, right.id),
        complementary_not_fused=True,
        wearable=all(item.wearable for item in rows),
        spatial_resolution_m=spatial,
        temporal_resolution_s=temporal,
        cost_usd=cost,
        envelope_m3=envelope,
        safety_class=safety,
        biocompatibility=bio,
        measurands=(left.measurand, right.measurand),
        scores=ChannelScore(),
        notes=(
            "Complementary instruments, not a fused inverse. Spatial score uses "
            "the finer channel; temporal score uses the faster channel. A joint "
            "source map stays missing."
        ),
        missing=("fusion_inverse_operator", "iso_10993_biocompatibility"),
    )


@gated("physical_agent.hardware.brain_interface.list_brain_interface_modalities")
def list_brain_interface_modalities() -> dict[str, Any]:
    """Return the declared catalogue. Hypothesized rows keep performance missing."""

    rows = [item.as_dict() for item in modality_catalogue()]
    return {
        "ok": True,
        "schema": SCHEMA,
        "catalogue_sha256": catalogue_sha256(),
        "modalities": rows,
        "out_of_scope": [dict(item) for item in OUT_OF_SCOPE_INVASIVE],
        "missing": list(MISSING),
        "physical_validation": False,
        "note": (
            "Declared order-of-magnitude ranges. Not quotes, not ISO 10993, "
            "not a thought decoder."
        ),
    }


@gated("physical_agent.hardware.brain_interface.design_brain_interface")
def design_brain_interface(
    brief: BrainInterfaceBrief | dict[str, Any] | None = None,
) -> BrainInterfaceReport:
    """Author wearable layouts, rank declared couplings, compile a headset."""

    from .brain_interface_build import author_brain_interfaces

    return author_brain_interfaces(brief)


def brain_interface_schema() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "brief": BrainInterfaceBrief.model_json_schema(),
        "modality": ModalityRecord.model_json_schema(),
        "candidate": InterfaceCandidate.model_json_schema(),
        "report": BrainInterfaceReport.model_json_schema(),
        "missing": list(MISSING),
        "physical_validation": False,
        "objectives": ["spatial_resolution", "safety", "temporal_resolution", "cost"],
        "constraints": [
            "wearable_required",
            "max_cost_usd",
            "max_envelope_m3",
            "biocompatibility",
            "recording_only",
        ],
        "note": (
            "Authors non-invasive wearable layouts from a declared coupling "
            "library. Stimulation, invasive arrays, and thought decoding are "
            "refused. Catalogue rows are physics floors, not the design."
        ),
    }


__all__ = [
    "MISSING",
    "OUT_OF_SCOPE_INVASIVE",
    "BrainInterfaceBrief",
    "BrainInterfaceReport",
    "InterfaceCandidate",
    "ModalityRecord",
    "brain_interface_schema",
    "catalogue_sha256",
    "design_brain_interface",
    "list_brain_interface_modalities",
    "modality_catalogue",
]
