"""The first artifact: candidate physical couplings, not a device."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload

SCHEMA = "franklin.interface.catalogue.v2"

COLUMNS: tuple[str, ...] = (
    "mechanism",
    "brain_variable",
    "carrier",
    "skull_tissue_penetration",
    "spatial_resolution",
    "temporal_resolution",
    "expected_signal_strength",
    "can_stimulate",
    "main_bottleneck",
)


@dataclass(frozen=True)
class CouplingRow:
    id: str
    mechanism: str
    brain_variable: str
    carrier: str
    skull_tissue_penetration: str
    spatial_resolution: str
    temporal_resolution: str
    expected_signal_strength: str
    can_stimulate: str
    main_bottleneck: str
    has_physics_model: bool
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["physical_validation"] = False
        return payload


ROWS: tuple[CouplingRow, ...] = (
    CouplingRow(
        id="electric",
        mechanism="Electric",
        brain_variable="extracellular potential/current",
        carrier="quasi-static EM",
        skull_tissue_penetration="good",
        spatial_resolution="limited by volume conduction",
        temporal_resolution="excellent",
        expected_signal_strength="moderate",
        can_stimulate="yes",
        main_bottleneck="inverse problem",
        has_physics_model=True,
        notes="Ordinary EEG dipole / lead-field estimate in models.eeg.",
    ),
    CouplingRow(
        id="magnetic",
        mechanism="Magnetic",
        brain_variable="neural currents",
        carrier="magnetic field",
        skull_tissue_penetration="excellent",
        spatial_resolution="limited by field strength / inverse problem",
        temporal_resolution="excellent",
        expected_signal_strength="extremely weak",
        can_stimulate="indirectly",
        main_bottleneck="sensor sensitivity",
        has_physics_model=False,
        notes="Catalogue only. MEG-scale B ~ fT. OPM is the first optical readout of this row.",
    ),
    CouplingRow(
        id="ultrasound",
        mechanism="Ultrasound",
        brain_variable="mechanical/acoustic properties",
        carrier="pressure wave",
        skull_tissue_penetration="good",
        spatial_resolution="potentially mm/sub-mm",
        temporal_resolution="good",
        expected_signal_strength="indirect",
        can_stimulate="yes",
        main_bottleneck="coupling mechanism",
        has_physics_model=True,
        notes="Focused linear beam + skull insertion loss in models.ultrasound.",
    ),
    CouplingRow(
        id="acoustoelectric",
        mechanism="Acousto-electric",
        brain_variable="conductivity modulated by ultrasound",
        carrier="ultrasound + electric",
        skull_tissue_penetration="potentially good",
        spatial_resolution="potentially ultrasound-localized",
        temporal_resolution="good",
        expected_signal_strength="uncertain",
        can_stimulate="potentially",
        main_bottleneck="tiny modulation",
        has_physics_model=True,
        notes="First physics candidate. Neural-passive vs injected current.",
    ),
    CouplingRow(
        id="optical",
        mechanism="Optical",
        brain_variable="absorption/scattering/fluorescence",
        carrier="photons",
        skull_tissue_penetration="poor through skull",
        spatial_resolution="excellent locally",
        temporal_resolution="excellent",
        expected_signal_strength="variable",
        can_stimulate="yes",
        main_bottleneck="penetration",
        has_physics_model=False,
        notes="Catalogue only for laser→skull→neuron. Optoelectronic transduction is the search.",
    ),
    CouplingRow(
        id="rf",
        mechanism="RF/microwave",
        brain_variable="dielectric response",
        carrier="EM wave",
        skull_tissue_penetration="moderate",
        spatial_resolution="wavelength / heating limited",
        temporal_resolution="excellent",
        expected_signal_strength="weak/specificity issues",
        can_stimulate="yes",
        main_bottleneck="resolution + safety",
        has_physics_model=False,
        notes="Catalogue only in v0. Wavelength vs heating not computed.",
    ),
    CouplingRow(
        id="magnetoelectric",
        mechanism="Magnetoelectric hybrid",
        brain_variable="magnetic ↔ electric conversion",
        carrier="hybrid",
        skull_tissue_penetration="potentially good",
        spatial_resolution="device dependent",
        temporal_resolution="excellent",
        expected_signal_strength="unknown",
        can_stimulate="yes",
        main_bottleneck="material/interface constraints",
        has_physics_model=False,
        notes="Catalogue only. No material stack in v0.",
    ),
    CouplingRow(
        id="optoelectronic",
        mechanism="Optoelectronic transduction",
        brain_variable="neural E or B (or US-tagged optical path)",
        carrier="optical readout of a scalp transducer",
        skull_tissue_penetration="field already at the scalp; light stays outside",
        spatial_resolution="sensor / inverse; multiplexing is the bet",
        temporal_resolution="excellent",
        expected_signal_strength="OPM works; other effects unknown",
        can_stimulate="optically, not this architecture",
        main_bottleneck="transduction coefficient × array manufacturability",
        has_physics_model=True,
        notes="brain EM → scalp transducer → optical amplification. Not laser through skull.",
    ),
    CouplingRow(
        id="opm",
        mechanism="OPM (optically pumped magnetometer)",
        brain_variable="neural magnetic field",
        carrier="atomic spin + probe beam",
        skull_tissue_penetration="excellent (B)",
        spatial_resolution="limited by inverse problem / array density",
        temporal_resolution="excellent",
        expected_signal_strength="fT, but OPM noise can match it",
        can_stimulate="no",
        main_bottleneck="vapor-cell array / Earth's field",
        has_physics_model=True,
        notes="Existence proof. Light never enters the brain.",
    ),
    CouplingRow(
        id="electrooptic",
        mechanism="Electro-optic (Pockels)",
        brain_variable="neural electric field at the scalp",
        carrier="refractive index / optical phase",
        skull_tissue_penetration="E already smeared at the scalp",
        spatial_resolution="sensor size; still volume-conducted E",
        temporal_resolution="excellent",
        expected_signal_strength="tiny Δn; interferometry / resonators",
        can_stimulate="no",
        main_bottleneck="Δn vs thermal / whether it beats electrodes",
        has_physics_model=True,
        notes="E → Δn → Δφ. RF-bias lock-in vs baseband thermal.",
    ),
    CouplingRow(
        id="magnetooptic",
        mechanism="Magneto-optic (Faraday)",
        brain_variable="neural magnetic field",
        carrier="polarization rotation",
        skull_tissue_penetration="excellent (B)",
        spatial_resolution="limited by inverse problem",
        temporal_resolution="excellent",
        expected_signal_strength="bulk Faraday at fT is extremely weak",
        can_stimulate="no",
        main_bottleneck="Verdet × B; OPM is the spin version that works",
        has_physics_model=True,
        notes="Bulk Faraday, not an OPM.",
    ),
    CouplingRow(
        id="photoacoustic",
        mechanism="Photoacoustic / optoacoustic",
        brain_variable="optical absorption (hemodynamic / chromophore)",
        carrier="light in, ultrasound out",
        skull_tissue_penetration="poor for light; US through skull is hard",
        spatial_resolution="potentially optical, limited by US + skull",
        temporal_resolution="good",
        expected_signal_strength="imaging contrast, not neural E/B",
        can_stimulate="heating / pressure",
        main_bottleneck="transcranial human operation",
        has_physics_model=True,
        notes="Through-skull architecture. Not the scalp-transducer bet.",
    ),
    CouplingRow(
        id="acoustooptic",
        mechanism="Acousto-optic tagging",
        brain_variable="optical path tagged by ultrasound",
        carrier="ultrasound + light",
        skull_tissue_penetration="depends: tissue light vs scalp array",
        spatial_resolution="potentially US-localized",
        temporal_resolution="good",
        expected_signal_strength="unknown",
        can_stimulate="US",
        main_bottleneck="light in tissue vs scalp multiplex model",
        has_physics_model=False,
        notes="v0.2: missing SNR. Scalp-array multiplex is the interesting fork.",
    ),
)


def rows() -> tuple[CouplingRow, ...]:
    return ROWS


def table() -> list[dict[str, Any]]:
    return [row.as_dict() for row in ROWS]


def table_payload() -> dict[str, Any]:
    payload = {
        "schema": SCHEMA,
        "columns": list(COLUMNS),
        "rows": table(),
        "loop": (
            "mechanism → physical model → predicted signal → "
            "SNR / depth / resolution / safety"
        ),
        "physical_validation": False,
        "notes": [
            "Start from couplings, not a device.",
            "Qualitative columns are declared, not measured.",
            "v0.2 physics: EEG, ultrasound, acousto-electric, OPM, Pockels, Faraday.",
            "Optoelectronics is transduction at the scalp, not light through skull.",
        ],
    }
    payload["digest"] = sha256_payload(
        {"schema": SCHEMA, "ids": [row.id for row in ROWS]}
    )
    return payload
