"""Optional science modules, surfaced in the Design Studio.

Franklin Bio and Franklin Nano live outside ``src/physical_agent`` and Core is
required to run without either installed. That requirement is enforced by a
test that reads Core's source with :mod:`ast` and rejects any static
``import franklin_nano`` — so this file reaches them through
:func:`importlib.import_module` instead.

That is not a way around the rule; it is the only construction that satisfies
it. A static import states "Core needs this"; a dynamic one states "Core will
use this if the operator installed it". The difference is observable: with
``modules/nano`` deleted, everything here still answers, and answers
``available: False`` with the reason. The studio panel then shows what is
missing rather than a traceback, which is the same discipline the rest of
Franklin applies to a missing adapter.

Nothing in here computes physics. Every entry point is a thin translation
between an HTTP query and the module's own public surface, so a number shown in
the browser is the number the module produced, with the module's own provenance
attached. Where a result carries an evidence audit, the audit travels with it —
a growth rate rendered without its tier would be exactly the kind of
laundered-confidence display both modules were built to prevent.
"""

from __future__ import annotations

import importlib
import math
import sys
import traceback
from pathlib import Path
from typing import Any

from ..extra_paths import (
    checkout_root,
    ensure_optional_extra_paths,
    optional_extra_dir,
)

#: Repo root: .../src/physical_agent/hardware/science_modules.py -> Franklin/
_ROOT = checkout_root(start=Path(__file__)) or Path(__file__).resolve().parents[3]

#: Optional module id -> (top-level package, directory under modules/).
MODULE_PACKAGES: dict[str, tuple[str, str]] = {
    "bio": ("franklin_bio", "bio"),
    "nano": ("franklin_nano", "nano"),
    "neuro": ("franklin_neuro", "neuro"),
    "interface": ("franklin_interface", "interface"),
}

#: One line each, for the panel header. Written to say what the module decides,
#: not what it contains — a list of features tells a reader nothing about when
#: to open it.
MODULE_BLURBS: dict[str, str] = {
    "bio": (
        "A constructible cell/tissue/brain design: named parts, explicit "
        "couplings, typed faults, an assumption BOM, and an experiment sheet. "
        "Whole-cell metabolism is not coupled to the tissue sheet or the brain "
        "organ. An EM pattern-suit stays missing."
    ),
    "nano": (
        "Decides which level of physics can answer a question to the "
        "tolerance asked, and refuses the ones that cannot. Levels that front "
        "an absent engine report missing rather than downgrading silently."
    ),
    "neuro": (
        "A staged 3D brain-field ladder plus a Multiscale Brain Foundation "
        "Model (cell through whole-brain field, G for coefficients). "
        "Not a complete brain, not thought decoding, not a stimulator, not TVB."
    ),
    "interface": (
        "Searches physical couplings for a brain transducer: mechanism → "
        "model → predicted signal → SNR, depth, resolution, safety. "
        "Optoelectronics is scalp transduction, not light through the skull. "
        "Not a BCI claim."
    ),
}

_CACHE: dict[str, Any] = {}

#: Submodules the studio actually imports. ``models.program`` shipped after an
#: earlier ``models`` package existed; a leftover copy raises
#: ``ModuleNotFoundError: No module named 'franklin_neuro.models.program'``.
_REQUIRED_SUBMODULES: dict[str, tuple[str, ...]] = {
    "neuro": ("models.program", "models.view3d", "ladder.program", "foundation_model.program"),
}


def _module_dir(name: str) -> Path:
    return _ROOT / "modules" / MODULE_PACKAGES[name][1]


def _discover_module_dir(name: str) -> Path | None:
    """Locate the optional package on disk, even if ``__file__`` is not three
    parents above the repo (editable vs site-packages vs a copied tree)."""

    package, folder = MODULE_PACKAGES[name]
    found = optional_extra_dir(folder, start=Path(__file__))
    if found is not None:
        return found
    configured = _module_dir(name)
    if (configured / package / "__init__.py").is_file():
        return configured
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "modules" / folder
        if (candidate / package / "__init__.py").is_file():
            return candidate
    return None


def _evict_package(package: str) -> None:
    prefix = package + "."
    for key in list(sys.modules):
        if key == package or key.startswith(prefix):
            del sys.modules[key]


def _package_origin_is(module: Any, package_dir: Path) -> bool:
    file = getattr(module, "__file__", None)
    if not file:
        return False
    try:
        return Path(file).resolve().is_relative_to(package_dir.resolve())
    except (ValueError, OSError):
        return False


def _ensure_optional_path(directory: Path) -> None:
    """Put the in-tree extra first. A stale site-packages copy must not win."""

    entry = str(directory)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)
    importlib.invalidate_caches()


def _has_foreign_modules(package: str, package_dir: Path) -> bool:
    """True if this extra, or any of its submodules, was imported from elsewhere.

    A checkout ``franklin_neuro`` plus a leftover ``franklin_neuro.models``
    (no ``program.py``) is the mix that produces the Neuro page error.
    """

    prefix = package + "."
    for key, module in list(sys.modules.items()):
        if key != package and not key.startswith(prefix):
            continue
        if module is None:
            continue
        if not _package_origin_is(module, package_dir):
            return True
    return False


def _import_required_submodules(name: str, package: str, package_dir: Path) -> None:
    directory = package_dir.parent
    for sub in _REQUIRED_SUBMODULES.get(name, ()):
        full = f"{package}.{sub}"
        on_disk = package_dir.joinpath(*sub.split(".")).with_suffix(".py")
        try:
            loaded = importlib.import_module(full)
        except ModuleNotFoundError:
            if not on_disk.is_file():
                raise
            _evict_package(package)
            _ensure_optional_path(directory)
            loaded = importlib.import_module(full)
        if not _package_origin_is(loaded, package_dir):
            _evict_package(package)
            _ensure_optional_path(directory)
            importlib.import_module(full)


def load_module(name: str) -> Any:
    """Import an optional module from the in-tree extra, not a leftover install.

    ``franklin_neuro.models.program`` was added after an earlier ``models``
    package existed. If a previous process imported that older copy, Python
    keeps it in ``sys.modules`` and the next ``import franklin_neuro.models.program``
    raises ``ModuleNotFoundError`` even though the file is in this checkout.
    Callers that want the reason rather than the exception should use
    :func:`module_status`.
    """

    if name not in MODULE_PACKAGES:
        raise ModuleNotFoundError(f"unknown science module {name!r}")
    package, folder = MODULE_PACKAGES[name]
    directory = _discover_module_dir(name)
    if directory is None:
        cached = _CACHE.get(name)
        if cached is not None:
            return cached
        try:
            module = importlib.import_module(package)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"{package} is not present: expected modules/{folder} "
                "in the Franklin checkout, or pip install -e '.[neuro]'"
            ) from exc
        _CACHE[name] = module
        return module

    package_dir = directory / package
    _ensure_optional_path(directory)

    if _has_foreign_modules(package, package_dir):
        _evict_package(package)
        _CACHE.pop(name, None)

    cached = _CACHE.get(name)
    if cached is not None and _package_origin_is(cached, package_dir):
        _import_required_submodules(name, package, package_dir)
        module = sys.modules.get(package, cached)
        _CACHE[name] = module
        return module

    module = importlib.import_module(package)
    if not _package_origin_is(module, package_dir):
        _evict_package(package)
        _ensure_optional_path(directory)
        module = importlib.import_module(package)
    _import_required_submodules(name, package, package_dir)
    module = sys.modules.get(package, module)
    _CACHE[name] = module
    return module


def import_science(name: str, submodule: str) -> Any:
    """Import a submodule of an optional extra after :func:`load_module`."""

    load_module(name)
    package = MODULE_PACKAGES[name][0]
    loaded = importlib.import_module(f"{package}.{submodule}")
    directory = _discover_module_dir(name)
    if directory is None:
        return loaded
    package_dir = directory / package
    if _package_origin_is(loaded, package_dir):
        return loaded
    _evict_package(package)
    _CACHE.pop(name, None)
    load_module(name)
    return importlib.import_module(f"{package}.{submodule}")


def module_status(name: str) -> dict[str, Any]:
    """Whether one module is usable here, and why not when it is not."""

    package, _ = MODULE_PACKAGES[name]
    discovered = _discover_module_dir(name)
    row: dict[str, Any] = {
        "id": name,
        "package": package,
        "title": f"Franklin {name.capitalize()}",
        "blurb": MODULE_BLURBS.get(name, ""),
        "path": str(discovered or _module_dir(name)),
        "present": discovered is not None,
        "available": False,
        "version": "",
        "reason": "",
    }
    try:
        module = load_module(name)
    except Exception as exc:  # noqa: BLE001 - the reason is the product here
        row["reason"] = f"{type(exc).__name__}: {exc}"
        return row
    row["available"] = True
    row["version"] = getattr(module, "__version__", "")
    return row


def module_statuses() -> list[dict[str, Any]]:
    return [module_status(name) for name in MODULE_PACKAGES]


def _json_safe(value: Any) -> Any:
    """Non-finite floats become null so ``JSON.parse`` in the browser survives.

    Both modules can legitimately produce ``inf`` — an unbounded flux, a
    relative sigma with a zero denominator — and the honest rendering of those
    is an empty cell, not a failed page load.
    """

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "as_dict"):
        return _json_safe(value.as_dict())
    if hasattr(value, "name") and hasattr(value, "value") and hasattr(value, "_name_"):
        return value.name          # IntEnum tiers render as their tier name
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _ok(payload: dict[str, Any]) -> dict[str, Any]:
    out = {"ok": True}
    out.update(_json_safe(payload))
    return out


def guarded(name: str, fn, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run one module call, turning any failure into a payload the panel shows.

    A modelling error is the interesting case — an infeasible LP, a plan with
    no satisfiable level — and it belongs on screen next to the controls that
    caused it, not in a server log nobody is reading.
    """

    status = module_status(name)
    if not status["available"]:
        return {"ok": False, "unavailable": True, "error": status["reason"],
                "module": status}
    try:
        return _ok(fn(*args, **kwargs))
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
            "module": status,
        }


# -- Franklin Bio ------------------------------------------------------- #

# Sibling-file loads of this module (hosted PhysIDE copying app.py) may skip
# physical_agent.__init__. Put the extras on the path either way.
ensure_optional_extra_paths(start=Path(__file__))


def _bio_pack():
    load_module("bio")
    return import_science("bio", "data.packs.ecoli_core").load()


def bio_overview(knockouts: list[str] | None = None) -> dict[str, Any]:
    """The bound model: growth, submodels, and the evidence-coloured network."""

    load_module("bio")
    cell = import_science("bio", "core.cell")
    metabolism = import_science("bio", "submodels.metabolism")
    viewer = import_science("bio", "viewer.server")

    pack = _bio_pack()
    knocked = {item for item in (knockouts or []) if item}
    engine = metabolism.MetabolismSubmodel()
    solution = engine.solve(pack, knockouts=knocked or None)
    reference = engine.solve(pack)
    return {
        "organism": pack.organism,
        "model_id": pack.model_id,
        "notes": pack.notes,
        "growth_per_h": solution.objective_value,
        "wild_type_growth_per_h": reference.objective_value,
        "feasible": solution.feasible,
        "knockouts": sorted(knocked),
        "genes": pack.gene_ids(),
        "reactions": len(pack.reactions),
        "metabolites": len(pack.metabolite_ids()),
        "template": cell.capabilities(cell.standard_template(genes=pack.gene_ids())),
        # Reusing the viewer's own graph builder rather than restating it here:
        # the evidence-colouring rule (which *binding* bound the answer rests
        # on) is the substance of the view, and two copies of it would drift.
        "network": viewer._network(pack, solution.fluxes),
        "audit": solution.audit.as_dict() if solution.audit else None,
        "scales": cell.standard_template().as_dict()["scales"],
        "pattern_suit": import_science(
            "bio", "adapters.pattern_suit"
        ).pattern_suit_status(),
    }


def bio_essentiality() -> dict[str, Any]:
    load_module("bio")
    screen = import_science("bio", "validation.essentiality")
    return screen.screen(_bio_pack()).as_dict()


def bio_coupled(proteome_genes: int = 4400) -> dict[str, Any]:
    """Metabolism and expression solved together, as a reported fixed point."""

    load_module("bio")
    integration = import_science("bio", "core.integration")
    expression = import_science("bio", "submodels.expression")

    pack = _bio_pack()
    submodel = expression.ExpressionSubmodel().configure(
        pack.gene_ids(), proteome_genes=int(proteome_genes)
    )
    return integration.solve_coupled(pack, expression=submodel).as_dict()


def bio_cutaway(
    growth_rate_per_h: float | None = None,
    *,
    respiratory_flux: float = 0.0,
    width: int = 1040,
    height: int = 560,
) -> dict[str, Any]:
    """The cell drawn in section, sized by the growth rate the model predicts.

    The picture is a check, not decoration. A cell sized from a growth rate is
    the one view in which an implausible number stops looking like a number and
    starts looking like a twenty-micron bacterium.
    """

    load_module("bio")
    geometry = import_science("bio", "geometry.cell")
    render = import_science("bio", "geometry.render")

    if growth_rate_per_h is None:
        growth_rate_per_h = bio_overview()["growth_per_h"]
    shape = geometry.size_cell(
        float(growth_rate_per_h), respiratory_flux_mmol_gdw_h=float(respiratory_flux)
    )
    return {
        "growth_per_h": float(growth_rate_per_h),
        "geometry": render.as_dict(shape),
        "svg": render.render_cutaway_svg(
            shape,
            width=int(width),
            height=int(height),
            title="Escherichia coli, sectioned",
            subtitle=f"sized at mu = {float(growth_rate_per_h):.3f} / h",
        ),
    }


def bio_tissue_examples() -> dict[str, Any]:
    """Named tissue-bioelectric programs. Not a whole-cell model."""

    load_module("bio")
    tissue = import_science("bio", "tissue.bioelectric")
    suit = import_science("bio", "adapters.pattern_suit")
    return {
        "language": (
            "Tissue voltage on frozen conductance D and setpoint Vstar. "
            "tau_v * dV/dt = kappa * divgrad(D, V) - (V - Vstar) + I. "
            "Not perfusion, not multicell, not an EM suit, not WCM."
        ),
        "examples": tissue.example_tissue_specs(),
        "pattern_suit": suit.pattern_suit_status(),
        "missing": [
            "perfusion",
            "multicell_coupling",
            "extracellular_matrix_mechanics",
            "tissue_em_coupling",
            "physical_validation",
        ],
    }


def bio_tissue(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Integrate the tissue bioelectric sheet."""

    load_module("bio")
    tissue = import_science("bio", "tissue.bioelectric")
    spec = dict(body or {})
    example = spec.pop("example", None)
    if example:
        base = tissue.example_tissue_specs().get(str(example))
        if base is None:
            raise ValueError(
                f"unknown tissue example {example!r}; "
                f"known: {sorted(tissue.example_tissue_specs())}"
            )
        merged = dict(base)
        merged.update({k: v for k, v in spec.items() if v is not None})
        spec = merged
    return tissue.simulate_bioelectric(spec or None).as_dict()


def bio_pattern_suit() -> dict[str, Any]:
    """EM pattern-maintenance garment — declared missing."""

    load_module("bio")
    suit = import_science("bio", "adapters.pattern_suit")
    return suit.pattern_suit_status()


def _bio_design_mod():
    load_module("bio")
    return import_science("bio", "design")


def bio_design_catalogue() -> dict[str, Any]:
    """What can be placed, and which mates are wired, missing, or rejected."""

    return _bio_design_mod().design_catalogue()


def bio_design(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compile a bio design and return typed faults. Never physical_validation."""

    return _bio_design_mod().check_design(body).as_dict()


def bio_assumption_bom(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every parameter the design carries, grouped by evidence tier."""

    return _bio_design_mod().assumption_bom(body)


def bio_experiment_sheet(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Prediction, measurement plan, and runnable falsifiers.

    Passing every in-silico control does not close physical_validation.
    """

    return _bio_design_mod().experiment_sheet(body)


def bio_intervention_delta(
    knockouts: list[str] | None = None, *, proteome_genes: int = 4400
) -> dict[str, Any]:
    """Wild-type coupled growth versus a knockout, as a design delta."""

    return _bio_design_mod().intervention_delta(
        knockouts=knockouts, proteome_genes=int(proteome_genes)
    )


def bio_brain_organ() -> dict[str, Any]:
    """Organ-scale brain spec: atlas slots and cell-type labels, not a decoder."""

    load_module("bio")
    organs = import_science("bio", "organs")
    brain = import_science("bio", "organs.brain")
    design = import_science("bio", "design.session")
    spec = design.standard_brain_spec()
    compiled = brain.compile_brain_organ(spec)
    return {
        "catalogue": organs.organ_catalogue(),
        "organ": compiled,
        "design": spec,
        "physical_validation": False,
    }


# -- Franklin Nano ------------------------------------------------------ #

def nano_ladder() -> dict[str, Any]:
    """Which rungs are wired, which front an absent engine, and what each makes."""

    load_module("nano")
    ladder = import_science("nano", "simulation.ladder")
    rungs = ladder.capabilities()
    observables = sorted({name for row in rungs for name in row.get("produces", [])})
    return {"rungs": rungs, "observables": observables}


def nano_plan(
    observable: str,
    *,
    tolerance: float = 0.1,
    budget_seconds: float = 60.0,
    volume_fraction: float = 0.02,
    radius_nm: float = 50.0,
) -> dict[str, Any]:
    """Ask the ladder what it would run, and what it charges for overkill."""

    load_module("nano")
    ladder = import_science("nano", "simulation.ladder")
    question_mod = import_science("nano", "core.question")
    library = import_science("nano", "materials.library")

    system = library.citrate_gold(
        volume_fraction=float(volume_fraction),
        radius_m=float(radius_nm) * 1e-9,
    )
    question = question_mod.Question(
        observable=observable,
        tolerance=float(tolerance),
        budget_seconds=float(budget_seconds),
    )
    plan = ladder.plan_for(system, question)
    return {
        "system": system.name,
        "plan": plan.as_dict(),
        "describe": plan.describe(),
    }


def nano_optical_swarm(
    *,
    channel_names: list[str] | None = None,
    nominal_separation_nm: float = 5.0,
    placement_sigma_nm: float = 2.0,
    required_depth_mm: float = 2.0,
    scaffold: str = "dna",
    readout_mode: str = "single_particle",
    ensemble_size: int = 1,
) -> dict[str, Any]:
    """The optical-swarm gate: individually addressable emitters, or not.

    This is the compatibility check the module exists for — spectral
    multiplexing, tissue penetration, photon budget, placement precision
    against the Forster distance, photodamage, and timescale separation, each
    reported as its own finding rather than rolled into one verdict.
    """

    load_module("nano")
    optical = import_science("nano", "compatibility.optical")
    carbon = import_science("nano", "materials.carbon")

    names = [item for item in (channel_names or []) if item] or list(carbon.CATALOGUE)
    channels = carbon.channels(*names)
    report = optical.check_optical_swarm(
        channels,
        nominal_separation_nm=float(nominal_separation_nm),
        placement_sigma_nm=float(placement_sigma_nm),
        required_depth_mm=float(required_depth_mm),
        scaffold=str(scaffold),
        readout_mode=str(readout_mode),
        ensemble_size=int(ensemble_size),
    )
    return {
        "catalogue": sorted(carbon.CATALOGUE),
        "channels": names,
        "report": report.as_dict() if hasattr(report, "as_dict") else report,
    }


def nano_turbidity(
    *,
    diameter_nm: float = 10.0,
    wavelength_nm: float = 640.0,
    path_length_mm: float = 10.0,
    max_loss: float = 0.1,
) -> dict[str, Any]:
    """How many particles the medium stays transparent to.

    Rayleigh turbidity goes as the cube of diameter and the inverse fourth
    power of wavelength, so the loading ceiling is the constraint that decides
    whether an optical swarm can be dense enough to be interesting.
    """

    load_module("nano")
    scattering = import_science("nano", "compatibility.scattering")

    ceiling = scattering.loading_ceiling(
        diameter_nm=float(diameter_nm),
        wavelength_nm=float(wavelength_nm),
        path_length_mm=float(path_length_mm),
        max_loss=float(max_loss),
    )
    return {
        "diameter_nm": float(diameter_nm),
        "wavelength_nm": float(wavelength_nm),
        "path_length_mm": float(path_length_mm),
        "max_loss": float(max_loss),
        "volume_fraction_ceiling": ceiling,
        "particles_per_ml": scattering.particles_per_ml(ceiling, float(diameter_nm)),
        "rayleigh_valid": scattering.rayleigh_valid(
            float(diameter_nm), float(wavelength_nm)
        ),
        "sweep": scattering.sweep(path_length_mm=float(path_length_mm)),
    }


# -- Franklin Neuro ----------------------------------------------------- #

def _neuro_calibrated_model():
    """A corticothalamic model driven to a physiological firing rate.

    The default parameters saturate: every population sits at ``q_max`` and the
    signal is constant, which the spectrum analyser correctly reports as "no
    spectrum". Calibration bisects the external drive until cortex sits at a
    measured mean firing rate.

    The tier this earns is the whole point. It is ``FITTED_TO_OTHER`` — fitted
    to a firing rate, which is independently measured, and *not* to a spectrum.
    So a spectral result from the calibrated model is still independent
    evidence about spectra, which it would not be had the drive been nudged
    until an alpha peak appeared.
    """

    load_module("neuro")
    cortico = import_science("neuro", "models.corticothalamic")
    return cortico.calibrate_drive(cortico.CorticothalamicModel())


def _downsample_series(values: Any, n: int = 240) -> list[float]:
    """Evenly subsample a 1-D series for a sparkline. Not a new calculation."""

    import numpy as np

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return []
    if array.size <= n:
        return [round(float(item), 6) for item in array]
    index = np.linspace(0, array.size - 1, n).round().astype(int)
    return [round(float(array[i]), 6) for i in index]


def neuro_spectrum(
    *, duration_s: float = 20.0, seed: int = 0, target_rate_hz: float = 10.0
) -> dict[str, Any]:
    """Simulate the loop, take its spectrum, and score it against real EEG."""

    load_module("neuro")
    cortico = import_science("neuro", "models.corticothalamic")
    analysis = import_science("neuro", "analysis.spectrum")
    features = import_science("neuro", "validation.eeg_features")
    import numpy as np

    model, record = cortico.calibrate_drive(
        cortico.CorticothalamicModel(), target_phi_e=float(target_rate_hz)
    )
    trace = cortico.simulate(model, duration_s=float(duration_s), seed=int(seed))
    spectrum = analysis.power_spectrum(trace.phi_e, trace.dt)
    comparison = features.compare_to_reference(spectrum, audit=trace.audit)
    return {
        "drive": record.as_dict(),
        "duration_s": float(duration_s),
        "stable": trace.stable,
        "discarded_s": trace.discarded_s,
        "spectrum": spectrum.as_dict(),
        "psd": spectrum.curve(),
        "mass": {
            "t0_s": float(model.t0),
            "phi_e_mean": float(np.mean(trace.phi_e)) if len(trace.phi_e) else 0.0,
            "phi_s_mean": float(np.mean(trace.phi_s)) if len(trace.phi_s) else 0.0,
            "phi_r_mean": float(np.mean(trace.phi_r)) if len(trace.phi_r) else 0.0,
        },
        "traces": {
            "times_s": _downsample_series(trace.times_s),
            "phi_e": _downsample_series(trace.phi_e),
            "phi_s": _downsample_series(trace.phi_s),
            "phi_r": _downsample_series(trace.phi_r),
        },
        "eeg": comparison.as_dict(),
        "audit": trace.audit.as_dict() if trace.audit else None,
        "notes": list(trace.notes),
    }


def neuro_structural(
    *, duration_s: float = 20.0, segment_s: float = 4.0
) -> dict[str, Any]:
    """Does the alpha peak actually track the corticothalamic loop delay?

    The mechanism claim, tested against its own null. An earlier version of
    this looked confirmed at slope -1.024 with CV 0.020 and was largely an
    artefact of counting 28.9 peaks per spectrum — with that many peaks
    something always lands near the predicted frequency. So the test carries a
    mandatory null control, and reports both rates.
    """

    load_module("neuro")
    structural = import_science("neuro", "validation.structural")
    model, record = _neuro_calibrated_model()
    result = structural.alpha_tracks_loop_delay(
        model, duration_s=float(duration_s), segment_s=float(segment_s)
    )
    return {"drive": record.as_dict(), "test": result.as_dict()}


def neuro_localization() -> dict[str, Any]:
    """LORETA against the field-informed inverse, on the pinned fixtures.

    The v1.0 acceptance claim and nothing wider: on this synthetic suite,
    field-informed error and dispersion beat LORETA under a matched
    lambda-selection protocol, and neither beats the oracle. It is not a
    clinical claim and not an individual-anatomy claim.
    """

    load_module("neuro")
    localization = import_science("neuro", "validation.localization")
    return localization.run_recovery_suite().as_dict()


def neuro_forward() -> dict[str, Any]:
    """What the forward model can and cannot say without a head model."""

    load_module("neuro")
    lead_field = import_science("neuro", "forward.lead_field")
    analytic = import_science("neuro", "forward.analytic_lead_field")
    view3d = import_science("neuro", "models.view3d")
    adapter = lead_field.SimnibsLeadFieldAdapter()
    available, reason = adapter.availability()
    return {
        "adapter": adapter.name,
        "available": available,
        "reason": reason,
        "provides": sorted(adapter.provides()),
        "parameters": [item.as_dict() for item in lead_field.forward_defaults()],
        "analytic_geometry": analytic.declared_head_geometry(),
        "display": view3d.head_display_geometry(),
    }


def neuro_field_geometry(
    *,
    mode: str = "torus",
    grid: int = 32,
    extent_m: float = 0.06,
) -> dict[str, Any]:
    """Rest-pose mesh for the field viewer. Sphere mode stays a cartoon."""

    load_module("neuro")
    view3d = import_science("neuro", "models.view3d")
    if str(mode) == "bundle":
        return view3d.field_display_bundle(grid=int(grid), extent_m=float(extent_m))
    return view3d.field_display_geometry(
        int(grid), float(extent_m) / int(grid), str(mode), extent_m=float(extent_m)
    )


def neuro_field_examples() -> dict[str, Any]:
    """Named neural-field programs a researcher can load and edit."""

    load_module("neuro")
    program = import_science("neuro", "models.program")
    examples = program.example_programs()
    return {
        "language": (
            "Restricted neural-field equations on a periodic square sheet. "
            "Write du/dt or d2u/dt2 on the left. Allowed operators: S/sigmoid, "
            "conv(kernel, field), laplace, divgrad(D, field), delay(field, tau_s), "
            "abs, exp, sqrt, tanh, + - * / **. I is the stimulus. Frozen fields "
            "stay at their initial data. No Python, no eval. The 3-D torus is "
            "the periodic topology; a sphere wrap is a cartoon, not a folded "
            "cortex."
        ),
        "examples": examples,
        "missing": [
            "folded_cortex",
            "individual_mri",
            "tvb_connectome",
            "simnibs",
            "physical_validation",
        ],
    }


def neuro_field(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compile and integrate a researcher-authored neural-field program."""

    load_module("neuro")
    program = import_science("neuro", "models.program")
    spec = dict(body or {})
    example = spec.pop("example", None)
    if example:
        base = program.example_programs().get(str(example))
        if base is None:
            raise ValueError(
                f"unknown example {example!r}; "
                f"known: {sorted(program.example_programs())}"
            )
        merged = dict(base)
        merged.update({k: v for k, v in spec.items() if v is not None})
        spec = merged
    return program.simulate_program(spec).as_dict()


def neuro_agent(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """High-D tube agent cartoon plus the merge/diverge log."""

    load_module("neuro")
    agent = import_science("neuro", "models.agent")
    program = import_science("neuro", "models.program")
    spec = dict(body or {})
    example = spec.pop("example", None)
    if example:
        base = program.example_programs().get(str(example))
        if base is None:
            raise ValueError(
                f"unknown example {example!r}; "
                f"known: {sorted(program.example_programs())}"
            )
        merged = dict(base)
        merged.update({k: v for k, v in spec.items() if v is not None})
        spec = merged
    return agent.simulate_agent(spec or None)


def neuro_agent_equations() -> dict[str, Any]:
    """The constitutive set, without integrating."""

    load_module("neuro")
    agent = import_science("neuro", "models.agent")
    return {
        "constitutive_equations": [dict(row) for row in agent.CONSTITUTIVE_EQUATIONS],
        "missing": list(agent.MISSING),
        "physical_validation": False,
        "notes": [
            "Not the semantic space of the brain. Not a whole-cell model. "
            "Merge without contact is refused. Semantic-space work lives on "
            "the brain-model endpoints, not on this cartoon."
        ],
    }


def neuro_data_kinds() -> dict[str, Any]:
    """What recordings and structure kinds Neuro can name."""

    load_module("neuro")
    kinds = import_science("neuro", "data.kinds")
    return kinds.kind_catalogue()


def neuro_ingest(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Ingest a JSON neural record, a toy fixture, or refuse a binary format."""

    load_module("neuro")
    ingest = import_science("neuro", "data.ingest")
    fixtures = import_science("neuro", "data.fixtures")
    spec = dict(body or {})
    fixture = spec.pop("fixture", None)
    path = spec.pop("path", None)
    kind = spec.pop("kind", None)
    if fixture:
        records = fixtures.example_records()
        if str(fixture) not in records:
            raise ValueError(
                f"unknown fixture {fixture!r}; known: {sorted(records)}"
            )
        return ingest.ingest_record(records[str(fixture)], kind=kind)
    if path:
        return ingest.ingest_record(path, kind=kind)
    if spec.get("native_format") or spec.get("kind") or spec.get("channels") or spec.get("regions"):
        return ingest.ingest_record(spec, kind=kind)
    raise ValueError("ingest needs fixture, path, or a record object")


def neuro_brain_schema() -> dict[str, Any]:
    load_module("neuro")
    brain = import_science("neuro", "models.brain")
    return brain.brain_model_schema()


def neuro_example_brain() -> dict[str, Any]:
    """Compile the toy four-region brain and project BOLD onto semantics."""

    load_module("neuro")
    brain = import_science("neuro", "models.brain")
    model = brain.compile_brain_model(brain.example_brain_spec())
    projection = brain.project_to_semantics(model)
    return {
        "model": model.as_dict(),
        "projection": projection,
        "physical_validation": False,
        "not_thought_decoding": True,
    }


def neuro_compile_brain(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compose atlas + plant + recordings + semantics. Does not decode thought."""

    load_module("neuro")
    brain = import_science("neuro", "models.brain")
    spec = dict(body or {})
    if spec.get("example") or not spec:
        spec = brain.example_brain_spec()
        extra = dict(body or {})
        extra.pop("example", None)
        if extra.get("plant"):
            spec["plant"] = extra["plant"]
        if extra.get("no_map"):
            spec["region_concept_map"] = []
    try:
        model = brain.compile_brain_model(spec)
    except Exception as exc:
        space = import_science("neuro", "semantics.space")
        if isinstance(exc, space.SemanticFault):
            return exc.as_dict()
        raise
    payload = model.as_dict()
    if (body or {}).get("project"):
        payload["projection"] = brain.project_to_semantics(model)
    return payload


def neuro_project_semantics(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Activate the declared world model from region timeseries."""

    load_module("neuro")
    brain = import_science("neuro", "models.brain")
    spec = dict(body or {})
    mapping = spec.pop("region_concept_map", spec.pop("mapping", None))
    recording = spec.pop("recording", None)
    no_map = bool(spec.pop("no_map", False))
    if spec.get("example") or not spec.get("atlas"):
        model_spec = brain.example_brain_spec()
    else:
        model_spec = spec
    if no_map:
        model_spec = dict(model_spec)
        model_spec["region_concept_map"] = []
        semantics = dict(model_spec.get("semantics") or {})
        semantics.pop("mapping", None)
        model_spec["semantics"] = semantics
        mapping = []
    model = brain.compile_brain_model(model_spec)
    return brain.project_to_semantics(
        model, recording=recording, mapping=mapping
    )


def neuro_observation_schema() -> dict[str, Any]:
    load_module("neuro")
    contract = import_science("neuro", "observe.contract")
    return contract.contract_schema()


def neuro_whole_brain(
    *,
    geometry: str = "network",
    duration_s: float = 4.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate the whole-brain plant. Cortical sheet is an option, not the default."""

    load_module("neuro")
    whole = import_science("neuro", "models.whole_brain")
    spec = whole.WholeBrainSpec(
        geometry=str(geometry),
        duration_s=float(duration_s),
        seed=int(seed),
    )
    trace = whole.simulate_whole_brain(spec)
    payload = trace.as_dict()
    payload["region_means"] = {
        rid: float(trace.phi_region[:, i].mean())
        for i, rid in enumerate(trace.region_ids())
    }
    payload["kinds"] = {r.id: r.kind for r in trace.atlas}
    return payload


def neuro_multimodal_episode(
    *,
    geometry: str = "network",
    duration_s: float = 6.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Hashed EEG + ECoG + BOLD episode from one whole-brain plant."""

    load_module("neuro")
    whole = import_science("neuro", "models.whole_brain")
    episode = import_science("neuro", "benchmark.episode")
    spec = whole.WholeBrainSpec(
        geometry=str(geometry),
        duration_s=float(duration_s),
        seed=int(seed),
    )
    return episode.run_multimodal_episode(spec, seed=int(seed)).as_dict()


def neuro_field_ladder_schema() -> dict[str, Any]:
    load_module("neuro")
    ladder = import_science("neuro", "ladder.program")
    return ladder.program_schema()


def neuro_field_ladder_run(
    *,
    stage: int | str | None = None,
    through: int | None = None,
    seed: int = 0,
    n: int = 10,
) -> dict[str, Any]:
    """Run one ladder stage, stages 1..through, or refuse a complete brain."""

    load_module("neuro")
    ladder = import_science("neuro", "ladder.program")
    if through is not None:
        return ladder.run_through(int(through), seed=int(seed), n=int(n))
    if stage is None or stage == "":
        return ladder.refuse_complete_brain()
    return ladder.run_stage(stage, seed=int(seed), n=int(n))


def neuro_fbfm_schema() -> dict[str, Any]:
    load_module("neuro")
    fbfm = import_science("neuro", "foundation_model.spec")
    return fbfm.program_schema()


def neuro_fbfm_experiment0(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Stage A synthetic equation discovery. Not encoder weights."""

    return neuro_fbfm_experiment(experiment=0, seed=int(seed), n=int(n))


def neuro_fbfm_experiment(
    *, experiment: int | str = 0, seed: int = 0, n: int = 8
) -> dict[str, Any]:
    """Run MBFM experiment 0–6 or all. Synthetic; not encoder weights."""

    load_module("neuro")
    program = import_science("neuro", "foundation_model.program")
    return program.run_experiment(experiment, seed=int(seed), n=int(n))


def neuro_a1(
    action: str = "catalog",
    *,
    dataset: str | None = None,
    phase: int = 1,
    root: str | None = None,
) -> dict[str, Any]:
    """OpenNeuro A1 corpus: download, standardize, train envelope ridge."""

    load_module("neuro")
    program = import_science("neuro", "a1_corpus.program")
    return program.run(action, dataset=dataset, phase=int(phase), root=root)


# -- Franklin Interface -------------------------------------------------- #


def interface_catalogue() -> dict[str, Any]:
    """Candidate physical couplings. Not a device, not a BCI."""

    load_module("interface")
    catalog = import_science("interface", "catalogue")
    return catalog.table_payload()


def interface_analyze(
    mechanism: str = "acoustoelectric",
    *,
    mode: str = "neural_passive",
    frequency_hz: float = 5e5,
    aperture_m: float = 0.05,
    focal_depth_m: float = 0.03,
    p_water_pa: float = 1e6,
    duty_cycle: float = 0.01,
    effect: str | None = None,
    material: str = "",
    length_m: float = 0.01,
    finesse: float = 1.0,
    optical_power_w: float = 1e-3,
) -> dict[str, Any]:
    """One coupling → estimated SNR / resolution / depth / safety."""

    load_module("interface")
    program = import_science("interface", "program")
    key = mechanism.replace("-", "_").lower()
    params: dict[str, Any] = {}
    if key in {
        "acoustoelectric",
        "ultrasound",
        "acoustic",
    }:
        params = {
            "frequency_hz": float(frequency_hz),
            "aperture_m": float(aperture_m),
            "focal_depth_m": float(focal_depth_m),
            "p_water_pa": float(p_water_pa),
            "duty_cycle": float(duty_cycle),
        }
    if key == "acoustoelectric":
        params["mode"] = str(mode)
    if key in {
        "optoelectronic",
        "opm",
        "electrooptic",
        "magnetooptic",
        "photoacoustic",
        "acoustooptic",
    }:
        params = {
            "length_m": float(length_m),
            "finesse": float(finesse),
            "optical_power_w": float(optical_power_w),
        }
        if effect:
            params["effect"] = str(effect)
        if material:
            params["material"] = str(material)
    return program.analyze(mechanism, **params)


def interface_search(*, mechanism: str = "acoustoelectric") -> dict[str, Any]:
    """Small grid over the first physics candidate."""

    load_module("interface")
    program = import_science("interface", "program")
    return program.search(mechanism=mechanism)

