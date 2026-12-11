"""DNA thermodynamics, reaction kinetics, scattering and the origami budgets.

Assertions are physical relationships rather than transcribed constants where
possible. A test that hardcodes a melting temperature checks that I copied a
number correctly; a test that says GC-rich melts hotter than AT-rich checks
that the model is a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.compatibility.medium import (  # noqa: E402
    check_oh_quenching,
    check_water_path,
    water_penetration_depth_m,
)
from franklin_nano.compatibility.scattering import (  # noqa: E402
    check_turbidity,
    loading_ceiling,
    turbidity_per_m,
)
from franklin_nano.materials.dna import (  # noqa: E402
    flat_sheet,
    site_pitch_nm,
    survival_half_life_h,
)
from franklin_nano.simulation.molecular import crn, hybridization  # noqa: E402


# -- hybridisation --------------------------------------------------------- #


def test_gc_rich_melts_hotter_than_at_rich():
    gc = hybridization.duplex("GCGCGCGCGCGC")
    at = hybridization.duplex("ATATATATATAT")
    assert gc.melting_temperature_c > at.melting_temperature_c + 20.0


def test_longer_duplex_melts_hotter():
    short = hybridization.duplex("CGTACGATCGTA")
    long = hybridization.duplex("CGTACGATCGTACGTACGATCGTA")
    assert long.melting_temperature_c > short.melting_temperature_c


def test_more_salt_stabilises():
    low = hybridization.duplex("CGTACGATCGTA", sodium_m=0.01, magnesium_m=0.0)
    high = hybridization.duplex("CGTACGATCGTA", sodium_m=1.0, magnesium_m=0.0)
    assert high.melting_temperature_c > low.melting_temperature_c


def test_magnesium_counts_for_more_than_sodium_at_equal_molarity():
    """Origami buffers are magnesium-dominated; a sodium-only model would
    mis-predict every melting temperature in an origami design."""

    sodium = hybridization.sodium_equivalent(sodium_m=0.0125)
    magnesium = hybridization.sodium_equivalent(magnesium_m=0.0125)
    assert magnesium > 5 * sodium


def test_duplex_is_favourable_and_reverse_complement_round_trips():
    assert hybridization.duplex("CGTACGATCGTA").delta_g37_kcal_mol < 0
    seq = "CGTACGATCGTA"
    assert hybridization.reverse_complement(hybridization.reverse_complement(seq)) == seq


def test_non_acgt_is_refused():
    with pytest.raises(ValueError, match="non-ACGT"):
        hybridization.duplex("CGTAUGAT")


def test_orthogonal_set_passes_and_a_self_complementary_pair_fails():
    good = hybridization.orthogonality(
        ["CGTACGATCGTA", "GGCATTACGCAT", "TTGCAGCTAAGC", "ACCGTTAGCCTA"]
    )
    assert good.acceptable()[0]

    # Second address is the reverse complement of the first: maximal crosstalk.
    seq = "CGTACGATCGTA"
    bad = hybridization.orthogonality([seq, hybridization.reverse_complement(seq)])
    assert bad.worst_crosstalk_run == len(seq)
    assert not bad.acceptable()[0]


# -- reaction networks ----------------------------------------------------- #


def test_toehold_rate_rises_then_plateaus():
    rates = [crn.toehold_rate_constant(n) for n in range(0, 9)]
    assert rates == sorted(rates)
    assert rates[7] == rates[8]           # plateaued
    assert rates[6] / rates[2] > 1e3      # six orders over the usable range


def test_network_rejects_a_superluminal_bimolecular_rate():
    network = crn.strand_displacement_circuit()
    network.reactions[0].rate_constant = 1e12
    issues = network.validate()
    assert any("diffusion limit" in item for item in issues)
    with pytest.raises(ValueError, match="diffusion limit"):
        crn.simulate(network, duration_s=1.0)


def test_network_rejects_an_unknown_species():
    network = crn.strand_displacement_circuit()
    network.reactions[0].products["ghost"] = 1
    assert any("unknown species" in item for item in network.validate())


def test_circuit_fires_in_proportion_to_input():
    small = crn.simulate(
        crn.strand_displacement_circuit(toehold_nt=6, input_copies=20),
        duration_s=3600.0, samples=50, seed=2,
    )
    large = crn.simulate(
        crn.strand_displacement_circuit(toehold_nt=6, input_copies=100),
        duration_s=3600.0, samples=50, seed=2,
    )
    assert large.series("fluorescence")[-1] > small.series("fluorescence")[-1]


def test_a_short_toehold_does_not_complete_in_the_window():
    """Speed is a sequence choice, and a 2-nt toehold is the slow end."""

    slow = crn.simulate(
        crn.strand_displacement_circuit(toehold_nt=2, input_copies=50),
        duration_s=3600.0, samples=50, seed=1,
    )
    assert slow.series("fluorescence")[-1] < 5


def test_simulation_is_deterministic_for_a_seed():
    kwargs = dict(duration_s=600.0, samples=40, seed=7)
    a = crn.simulate(crn.strand_displacement_circuit(), **kwargs)
    b = crn.simulate(crn.strand_displacement_circuit(), **kwargs)
    assert (a.counts == b.counts).all()


# -- scattering ------------------------------------------------------------ #


def test_turbidity_is_cubic_in_diameter_at_fixed_volume_fraction():
    small = turbidity_per_m(volume_fraction=1e-3, diameter_nm=5.0, wavelength_nm=450.0)
    large = turbidity_per_m(volume_fraction=1e-3, diameter_nm=30.0, wavelength_nm=450.0)
    assert large / small == pytest.approx(6.0**3, rel=1e-6)


def test_turbidity_is_inverse_fourth_power_in_wavelength():
    blue = turbidity_per_m(volume_fraction=1e-3, diameter_nm=10.0, wavelength_nm=400.0)
    red = turbidity_per_m(volume_fraction=1e-3, diameter_nm=10.0, wavelength_nm=800.0)
    assert blue / red == pytest.approx(2.0**4, rel=1e-6)


def test_carbon_dots_are_optically_thin_and_big_particles_are_not():
    assert check_turbidity(
        volume_fraction=1e-2, diameter_nm=5.0, wavelength_nm=450.0,
        path_length_mm=10.0,
    ).passed
    assert not check_turbidity(
        volume_fraction=1e-2, diameter_nm=30.0, wavelength_nm=450.0,
        path_length_mm=10.0,
    ).passed


def test_loading_ceiling_is_higher_in_the_red():
    blue = loading_ceiling(diameter_nm=10.0, wavelength_nm=450.0, path_length_mm=10.0)
    red = loading_ceiling(diameter_nm=10.0, wavelength_nm=820.0, path_length_mm=10.0)
    assert red > blue


# -- medium ---------------------------------------------------------------- #


def test_water_is_clearest_in_the_blue_and_tissue_is_not():
    """The anti-correlation that decides which emitter to use where."""

    assert water_penetration_depth_m(450.0) > 50.0
    assert water_penetration_depth_m(1300.0) < 0.05
    assert check_water_path(wavelength_nm=450.0, path_length_mm=10.0).passed


def test_oh_quenching_only_bites_in_the_infrared_and_shells_suppress_it():
    assert check_oh_quenching(wavelength_nm=450.0).measured == 0.0
    plain = check_oh_quenching(wavelength_nm=1100.0).measured
    shelled = check_oh_quenching(wavelength_nm=1100.0, encapsulated=True).measured
    assert plain > shelled * 4


# -- origami budgets ------------------------------------------------------- #


def test_site_count_is_bounded_by_staples_and_pitch_falls_as_sites_rise():
    origami = flat_sheet(n_sites=8)
    assert len(origami.sites) < origami.staple_count()
    crowded = flat_sheet(n_sites=64)
    assert site_pitch_nm(crowded) < site_pitch_nm(origami)


def test_coating_and_environment_move_survival_the_expected_way():
    origami = flat_sheet(n_sites=4)
    origami.nuclease_environment = "in_vivo"
    origami.coating = "none"
    bare = survival_half_life_h(origami).value
    origami.coating = "silica"
    coated = survival_half_life_h(origami).value
    assert coated > 50 * bare

    origami.nuclease_environment = "buffer"
    assert survival_half_life_h(origami).value > coated


def test_unknown_environment_is_refused():
    origami = flat_sheet(n_sites=4)
    origami.nuclease_environment = "lava"
    with pytest.raises(KeyError, match="unknown environment"):
        survival_half_life_h(origami)
