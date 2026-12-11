"""Franklin Bio v0.5: expression, the coupled fixed point, and the analyses.

The v0.5 claim is that two *different formalisms* compose through shared state.
Several tests here check the coupling rather than either submodel alone,
because a pipeline that runs both in sequence would pass any test of the parts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "bio"))

from franklin_bio.analysis.sensitivity import (  # noqa: E402
    SensitivityEntry,
    SensitivityReport,
    flux_bound_sensitivity,
)
from franklin_bio.analysis.variability import flux_variability  # noqa: E402
from franklin_bio.core.cell import standard_template  # noqa: E402
from franklin_bio.core.integration import solve_coupled  # noqa: E402
from franklin_bio.core.provenance import Evidence  # noqa: E402
from franklin_bio.data.packs import ecoli_core  # noqa: E402
from franklin_bio.submodels.expression import (  # noqa: E402
    ExpressionSubmodel,
    GeneExpressionSpec,
)
from franklin_bio.submodels.metabolism import MetabolismSubmodel  # noqa: E402


# -- expression ------------------------------------------------------------ #


def test_faster_growth_dilutes_a_constitutive_protein():
    """Counter-intuitive and correct: dilution rises with growth, so a
    constitutively expressed protein sits at *fewer* copies in a faster cell."""

    spec = GeneExpressionSpec(gene="g")
    assert spec.steady_state_protein(1.0) > spec.steady_state_protein(2.0)


def test_mrna_steady_state_is_transcription_over_decay():
    spec = GeneExpressionSpec(gene="g", k_transcription_per_s=0.1,
                              k_mrna_decay_per_s=0.01)
    assert spec.steady_state_mrna() == pytest.approx(10.0)


def test_expression_is_unavailable_until_configured():
    submodel = ExpressionSubmodel()
    assert not submodel.availability()[0]
    submodel.configure(["a", "b"])
    assert submodel.availability()[0]


def test_burden_rises_with_the_proteome_it_is_asked_to_build():
    subset = ExpressionSubmodel().configure(["a", "b"])
    whole = ExpressionSubmodel().configure(["a", "b"], proteome_genes=4400)
    small = subset.steady_state(1.0).atp_demand_mmol_gdw_h
    large = whole.steady_state(1.0).atp_demand_mmol_gdw_h
    assert large > 100 * small


def test_extrapolating_to_a_whole_proteome_is_recorded_as_assumed():
    """The scaling is an extrapolation and must not hide inside the number."""

    submodel = ExpressionSubmodel().configure(["a"], proteome_genes=4400)
    audit = submodel.audit()
    names = [p.name for p in audit.parameters]
    assert "proteome_genes" in names
    entry = next(p for p in audit.parameters if p.name == "proteome_genes")
    assert entry.evidence is Evidence.ASSUMED
    assert submodel.steady_state(1.0).proteome_scale > 1.0


def test_stochastic_trace_shows_noise_the_steady_state_cannot():
    submodel = ExpressionSubmodel().configure([f"g{i}" for i in range(8)])
    trace = submodel.simulate(1.0, duration_s=600.0, seed=1)
    protein = trace["protein"][-1]
    assert protein.std() > 0.0
    assert trace["mrna"].shape[1] == 8


# -- the coupled fixed point ----------------------------------------------- #


def test_burden_lowers_growth_below_the_unburdened_ceiling():
    pack = ecoli_core.load()
    expression = ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=4400)
    state = solve_coupled(pack, expression=expression)
    assert state.converged
    assert 0.0 < state.growth_rate_per_h < state.unburdened_growth_per_h
    assert state.burden_cost() > 0.0


def test_a_bigger_proteome_costs_more_growth():
    """The coupling has to be monotone in the thing it charges for."""

    pack = ecoli_core.load()
    light = solve_coupled(
        pack,
        expression=ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=1000),
    )
    heavy = solve_coupled(
        pack,
        expression=ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=8000),
    )
    assert heavy.growth_rate_per_h < light.growth_rate_per_h
    assert heavy.burden_cost() > light.burden_cost()


def test_the_fixed_point_converges_and_says_so():
    pack = ecoli_core.load()
    state = solve_coupled(
        pack,
        expression=ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=4400),
    )
    assert state.converged
    assert state.residual < 1e-3
    assert len(state.history) == state.iterations + 1


def test_non_convergence_is_reported_not_averaged_away():
    pack = ecoli_core.load()
    state = solve_coupled(
        pack,
        expression=ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=4400),
        max_iterations=2,
        tolerance=1e-12,
    )
    assert not state.converged
    assert not state.expression.converged


def test_coupling_refuses_an_unconfigured_expression_submodel():
    with pytest.raises(RuntimeError, match="expression submodel unavailable"):
        solve_coupled(ecoli_core.load(), expression=ExpressionSubmodel())


def test_coupling_refuses_a_pack_that_cannot_grow():
    pack = ecoli_core.load()
    pack.reaction("EX_glc").upper_bound = 0.0
    with pytest.raises(RuntimeError, match="does not grow before any burden"):
        solve_coupled(
            pack,
            expression=ExpressionSubmodel().configure(pack.gene_ids()),
        )


def test_the_audit_spans_both_submodels():
    pack = ecoli_core.load()
    state = solve_coupled(
        pack,
        expression=ExpressionSubmodel().configure(pack.gene_ids(), proteome_genes=4400),
    )
    names = {p.name for p in state.audit.parameters}
    assert any(n.endswith(".upper_bound") for n in names)   # metabolism
    assert "k_translation_per_s" in names                    # expression


def test_template_reports_two_wired_formalisms():
    template = standard_template(genes=["a", "b"])
    formalisms = {s.formalism for s in template.available()}
    assert formalisms == {"linear_program", "tau_leaping"}


# -- sensitivity ----------------------------------------------------------- #


def test_exposure_ranks_by_influence_times_uncertainty_not_influence_alone():
    """A hugely influential parameter known to 1% matters less than a
    moderately influential one that was guessed."""

    report = SensitivityReport(
        prediction="growth",
        baseline=1.0,
        entries=[
            SensitivityEntry("precise", Evidence.MEASURED_IN_ORGANISM, "", 1.0,
                             influence=10.0, relative_sigma=0.01, exposure=0.1),
            SensitivityEntry("guessed", Evidence.ASSUMED, "", 1.0,
                             influence=1.0, relative_sigma=1.0, exposure=1.0),
        ],
    )
    assert report.ranked()[0].parameter == "guessed"


def test_measurement_plan_names_only_weakly_evidenced_dominant_parameters():
    report = SensitivityReport(
        prediction="growth",
        baseline=1.0,
        entries=[
            SensitivityEntry("solid", Evidence.MEASURED_IN_ORGANISM, "", 1.0,
                             influence=5.0, relative_sigma=0.1, exposure=5.0),
            SensitivityEntry("shaky", Evidence.ASSUMED, "", 1.0,
                             influence=5.0, relative_sigma=1.0, exposure=5.0),
        ],
    )
    assert report.measurement_plan() == ["shaky"]


def test_sensitivity_finds_the_binding_uptake_bound():
    pack = ecoli_core.load()
    engine = MetabolismSubmodel()
    report = flux_bound_sensitivity(
        pack, lambda p: engine.solve(p, audit=False).objective_value
    )
    top = report.ranked()[0]
    assert top.parameter == "EX_glc.upper_bound"
    assert top.influence > 0.5


# -- flux variability ------------------------------------------------------ #


def test_variability_brackets_the_reference_solution():
    pack = ecoli_core.load()
    engine = MetabolismSubmodel()
    reference = engine.solve(pack).fluxes
    report = flux_variability(pack)
    for item in report.ranges:
        flux = reference[item.reaction]
        assert item.minimum - 1e-5 <= flux <= item.maximum + 1e-5


def test_variability_separates_load_bearing_from_free_reactions():
    report = flux_variability(ecoli_core.load())
    classes = report.by_class()
    assert classes.get("essential_flexible")
    assert "ATPM" in classes["essential_flexible"]


def test_variability_refuses_a_pack_that_cannot_grow():
    pack = ecoli_core.load()
    pack.reaction("EX_glc").upper_bound = 0.0
    with pytest.raises(RuntimeError, match="no growth"):
        flux_variability(pack)


# -- viewer ---------------------------------------------------------------- #


def test_the_strongest_evidence_tier_is_not_treated_as_absent():
    """Regression: Evidence.MEASURED_IN_ORGANISM is 0, and `if tier` on an
    IntEnum of value zero is False.

    Written the obvious way, the single best-evidenced reaction in the model
    rendered as the worst — the exact inverse of what the evidence view exists
    to show, and entirely plausible-looking on screen.
    """

    from franklin_bio.viewer.server import _network

    pack = ecoli_core.load()
    net = _network(pack, MetabolismSubmodel().solve(pack).fluxes)
    reactions = [n for n in net["nodes"] if n["kind"] == "reaction"]

    glucose = next(n for n in reactions if n["id"] == "EX_glc")
    assert glucose["binding"]
    assert glucose["evidence"] == "MEASURED_IN_ORGANISM"
    assert glucose["best_evidence"] == "MEASURED_IN_ORGANISM"

    # And the view must not be uniform, or it carries no information.
    assert len({n["evidence"] for n in reactions}) > 1


def test_reaction_colour_follows_the_binding_bound():
    """An open bound that never binds is not what a result rests on."""

    from franklin_bio.viewer.server import _network

    pack = ecoli_core.load()
    net = _network(pack, MetabolismSubmodel().solve(pack).fluxes)
    maintenance = next(
        n for n in net["nodes"] if n.get("id") == "ATPM" and n["kind"] == "reaction"
    )
    assert maintenance["binding"]
    assert maintenance["evidence"] == "ESTIMATED"

    # ACt carries flux but neither bound binds, so it falls back to weakest.
    acetate = next(n for n in net["nodes"] if n.get("id") == "ACt")
    assert not acetate["binding"]
    assert acetate["best_evidence"] == "MEASURED_IN_RELATED"
    assert acetate["borrowed_from"] == "Salmonella enterica"


def test_viewer_network_is_bipartite_and_complete():
    from franklin_bio.viewer.server import _network

    pack = ecoli_core.load()
    net = _network(pack, MetabolismSubmodel().solve(pack).fluxes)
    kinds = {n["kind"] for n in net["nodes"]}
    assert kinds == {"metabolite", "reaction"}
    ids = {n["id"] for n in net["nodes"]}
    for edge in net["edges"]:
        assert edge["source"] in ids and edge["target"] in ids


# -- geometry -------------------------------------------------------------- #


def test_growth_law_makes_a_faster_cell_bigger_and_fuller():
    from franklin_bio.geometry.cell import size_cell

    slow, fast = size_cell(0.5), size_cell(1.5)
    assert fast.volume_um3 > slow.volume_um3
    assert fast.ribosomes > slow.ribosomes
    assert fast.length_um > slow.length_um


def test_geometry_flags_a_growth_rate_no_cell_can_reach():
    """The check the render forced into existence.

    A flux model has no maximum growth rate, so 4.63 /h reads as unremarkable
    until geometry turns it into a 20 um rod. Nothing upstream could catch it.
    """

    from franklin_bio.geometry.cell import size_cell

    ok, _ = size_cell(1.0).growth_plausible()
    assert ok
    bad, note = size_cell(4.63).growth_plausible()
    assert not bad
    assert "doubling time" in note and "biomass stoichiometry" in note


def test_membrane_budget_scales_with_respiratory_flux():
    from franklin_bio.geometry.cell import size_cell

    quiet = size_cell(1.0, respiratory_flux_mmol_gdw_h=0.0)
    busy = size_cell(1.0, respiratory_flux_mmol_gdw_h=50.0)
    assert quiet.membrane_occupancy == 0.0
    assert busy.membrane_occupancy > quiet.membrane_occupancy
    assert busy.respiratory_complexes > 0


def test_an_impossible_respiratory_demand_fails_the_membrane_budget():
    """A constraint the stoichiometry structurally cannot express."""

    from franklin_bio.geometry.cell import size_cell

    absurd = size_cell(1.0, respiratory_flux_mmol_gdw_h=5000.0)
    ok, note = absurd.membrane_ok()
    assert not ok
    assert "more" in note and "envelope" in note


def test_render_is_deterministic_and_reports_its_own_numbers():
    from franklin_bio.geometry.cell import size_cell
    from franklin_bio.geometry.render import render_svg

    geometry = size_cell(1.1, respiratory_flux_mmol_gdw_h=20.0)
    first = render_svg(geometry, seed=3)
    assert first == render_svg(geometry, seed=3)
    assert first.startswith("<svg") and first.endswith("</svg>")
    assert f"{geometry.ribosomes:,}" in first     # count stated, not implied
    assert "1 um" in first                         # scale bar


def test_a_failing_budget_reddens_the_envelope():
    from franklin_bio.geometry.cell import size_cell
    from franklin_bio.geometry.render import render_svg

    good = render_svg(size_cell(1.0, respiratory_flux_mmol_gdw_h=10.0))
    bad = render_svg(size_cell(4.63, respiratory_flux_mmol_gdw_h=10.0))
    assert 'stroke="#60a5fa"' in good
    assert 'stroke="#f87171"' in bad


def test_cutaway_draws_the_envelope_layers_and_states_its_counts():
    from franklin_bio.geometry.cell import size_cell
    from franklin_bio.geometry.render import ENVELOPE_LAYERS, render_cutaway_svg

    geometry = size_cell(1.1, respiratory_flux_mmol_gdw_h=20.0)
    svg = render_cutaway_svg(geometry, seed=5)
    for _name, _thickness, colour in ENVELOPE_LAYERS:
        assert colour in svg
    assert f"{geometry.ribosomes:,}" in svg
    assert svg == render_cutaway_svg(geometry, seed=5)


def test_a_cell_with_no_respiration_draws_no_complexes():
    """Anaerobic growth must empty the inner membrane, not merely dim it."""

    from franklin_bio.geometry.cell import size_cell
    from franklin_bio.geometry.render import render_cutaway_svg

    aerobic = render_cutaway_svg(
        size_cell(1.1, respiratory_flux_mmol_gdw_h=40.0), seed=5)
    anaerobic = render_cutaway_svg(
        size_cell(0.7, respiratory_flux_mmol_gdw_h=0.0), seed=5)
    assert aerobic.count('fill="#4ade80" opacity="0.95"') > 10
    assert anaerobic.count('fill="#4ade80" opacity="0.95"') == 0


# -- v1.0: reality loop, conditions, CLI, report --------------------------- #


def test_a_prediction_cannot_be_scored_against_a_missing_uncertainty():
    from franklin_bio.validation.reality import Observation, compare

    with pytest.raises(ValueError, match="cannot agree or disagree"):
        compare(1.0, Observation("growth", 1.0, "1/h", 0.0, "assay"))


def test_the_reality_loop_condemns_the_model_class_on_two_signals():
    """Stalled error plus structured residuals means refitting will not help."""

    import numpy as np
    from franklin_bio.validation.reality import Observation, RealityLoop

    loop = RealityLoop()
    obs = [Observation("growth", 0.9, "1/h", 0.05, "chemostat")]
    structured = np.linspace(-1.0, 1.0, 40)      # a ramp, not noise
    for _ in range(4):
        loop.cycle(predictions={"growth": 1.30}, observations=obs,
                   parameters={"kcat": 1.0}, residual=structured)
    verdict = loop.verdict()
    assert verdict["conclusion"] == "model_class_inadequate"
    assert verdict["signals"]["residuals_structured"]
    assert verdict["signals"]["error_stalled"]


def test_a_settling_fit_is_left_alone():
    import numpy as np
    from franklin_bio.validation.reality import Observation, RealityLoop

    rng = np.random.default_rng(0)
    loop = RealityLoop()
    obs = [Observation("growth", 0.9, "1/h", 0.05, "chemostat")]
    for prediction in (1.4, 1.15, 1.00, 0.93):
        loop.cycle(predictions={"growth": prediction}, observations=obs,
                   parameters={"kcat": 1.0}, residual=rng.standard_normal(40))
    assert loop.verdict()["conclusion"] == "parameters_sufficient"


def test_a_cycle_with_nothing_to_test_is_refused():
    from franklin_bio.validation.reality import Observation, RealityLoop

    with pytest.raises(ValueError, match="nothing was tested"):
        RealityLoop().cycle(
            predictions={"growth": 1.0},
            observations=[Observation("acetate", 1.0, "mmol", 0.1, "hplc")],
            parameters={},
        )


def test_the_condition_campaign_separates_positive_and_negative_controls():
    from franklin_bio.validation.conditions import run_campaign

    report = run_campaign(ecoli_core.load())
    matrix = report.confusion()
    assert matrix["tp"] >= 2 and matrix["tn"] >= 2
    assert matrix["fp"] == 0 and matrix["fn"] == 0
    assert report.qualitative_accuracy() == 1.0


def test_conditions_catch_a_rate_error_essentiality_would_miss():
    """Topology can be right while every quantity is wrong."""

    from franklin_bio.validation.conditions import CampaignReport, ConditionResult

    report = CampaignReport(results=[
        ConditionResult("a", 3.0, True, True, 1.0),
        ConditionResult("b", 3.0, True, True, 1.0),
    ])
    assert report.qualitative_accuracy() == 1.0     # topology looks fine
    assert report.median_rate_error() == 2.0
    assert any("quantities are not" in note for note in report.diagnosis())


def test_the_cli_runs_every_read_only_verb():
    from franklin_bio.cli import main

    for verb in ("info", "growth", "essentiality", "conditions", "sensitivity"):
        assert main([verb]) == 0


def test_the_report_carries_evidence_beside_its_numbers(tmp_path):
    from franklin_bio.cli import main

    out = tmp_path / "r.html"
    assert main(["report", "--out", str(out)]) == 0
    page = out.read_text()
    assert page.startswith("<!doctype html>")
    assert "coupled growth" in page
    assert "assumed" in page              # evidence tiers rendered
    assert "physical validation" in page  # the disclaimer travels with it


def test_the_cli_renders_figures(tmp_path):
    from franklin_bio.cli import main

    assert main(["render", "--out", str(tmp_path), "--cutaway"]) == 0
    assert (tmp_path / "cell.svg").exists()
    assert (tmp_path / "cell_cutaway.svg").exists()
