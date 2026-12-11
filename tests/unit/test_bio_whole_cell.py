"""Franklin Bio v0.1: module boundary, evidence, template/pack split, FBA.

The template/pack split is the module's central claim, so several tests here
exercise it directly — the same template must produce different biology from a
different pack, without being touched.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "bio"))

from franklin_bio.core.cell import standard_template  # noqa: E402
from franklin_bio.core.provenance import (  # noqa: E402
    Evidence,
    EvidenceAudit,
    Parameter,
    borrowed,
    measured,
)
from franklin_bio.data.pack import DataPack  # noqa: E402
from franklin_bio.data.packs import ecoli_core  # noqa: E402
from franklin_bio.submodels.metabolism import (  # noqa: E402
    MetabolismSubmodel,
    gene_rule_satisfied,
)
from franklin_bio.validation import essentiality  # noqa: E402

CORE = ROOT / "src" / "physical_agent"


# -- module boundary ------------------------------------------------------- #


def test_core_never_imports_bio():
    offenders = []
    for path in CORE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                if name == "franklin_bio" or name.startswith("franklin_bio."):
                    offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, "Core must run without Bio:\n  " + "\n  ".join(offenders)


def test_bio_does_not_depend_on_nano():
    """Optional modules must be independent of each other, not just of Core."""

    offenders = []
    for path in (ROOT / "modules" / "bio").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "franklin_nano" in source:
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"Bio references Nano: {offenders}"


def test_core_imports_without_bio_on_the_path():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path = [p for p in sys.path if 'modules' not in p]; "
         "import physical_agent.harness_gate; "
         "assert 'franklin_bio' not in sys.modules; print('core-ok')"],
        cwd=ROOT, capture_output=True, text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "core-ok" in result.stdout


# -- evidence -------------------------------------------------------------- #


def test_borrowed_evidence_must_name_its_source_organism():
    with pytest.raises(ValueError, match="borrowed from"):
        Parameter("k", 1.0, "1/s", Evidence.MEASURED_IN_RELATED)
    assert borrowed("k", 1.0, "1/s", organism="B. subtilis").source_organism


def test_evidence_is_ordered_strongest_to_weakest():
    assert Evidence.MEASURED_IN_ORGANISM < Evidence.MEASURED_IN_RELATED
    assert Evidence.MEASURED_IN_RELATED < Evidence.ESTIMATED
    assert Evidence.ESTIMATED < Evidence.ASSUMED


def test_audit_reports_the_weakest_link_not_the_average():
    audit = EvidenceAudit(
        result="growth",
        parameters=[
            measured("a", 1.0, "u", source="x"),
            measured("b", 1.0, "u", source="x"),
            Parameter("c", 1.0, "u", Evidence.ASSUMED),
        ],
    )
    assert audit.weakest() is Evidence.ASSUMED
    assert "assumed" in audit.qualify()


def test_a_fitted_parameter_makes_a_result_non_independent():
    """A prediction built on fitted inputs cannot validate against the data
    those inputs were fitted to."""

    audit = EvidenceAudit(
        result="growth",
        parameters=[Parameter("k", 1.0, "u", Evidence.FITTED)],
    )
    assert not audit.independent()
    assert "NOT independent" in audit.qualify()


def test_audit_names_which_organisms_were_borrowed_from():
    audit = EvidenceAudit(
        result="growth",
        parameters=[borrowed("k", 1.0, "u", organism="Salmonella enterica")],
    )
    assert "Salmonella enterica" in audit.borrowed()


# -- pack ------------------------------------------------------------------ #


def test_pack_loads_and_validates():
    pack = ecoli_core.load()
    assert pack.validate() == []
    assert pack.objective == "BIOMASS"
    assert len(pack.reactions) > 20


def test_bounds_without_recorded_evidence_default_to_assumed():
    """A bare COBRA model says nothing about pedigree, and the pack must not
    imply otherwise."""

    pack = DataPack.from_cobra_dict({
        "id": "m", "metabolites": [{"id": "a"}], "genes": [],
        "reactions": [{"id": "R", "metabolites": {"a": 1.0},
                       "objective_coefficient": 1.0}],
    })
    assert pack.parameters["R.lower_bound"].evidence is Evidence.ASSUMED


def test_pack_round_trips_through_the_cobra_schema():
    pack = ecoli_core.load()
    again = DataPack.from_cobra_dict(pack.to_cobra_dict())
    assert {r.id for r in again.reactions} == {r.id for r in pack.reactions}
    assert again.objective == pack.objective


def test_pack_rejects_an_undeclared_metabolite():
    """A typo'd id would otherwise become a silent orphan that pins its
    reaction to zero flux while the model reports a clean optimum."""

    pack = ecoli_core.load()
    pack.reaction("PGI").metabolites["ghost_c"] = 1.0
    issues = pack.validate()
    assert any("undeclared metabolite" in item for item in issues)
    assert any("never balance" in item for item in issues)


# -- gene rules ------------------------------------------------------------ #


def test_isozymes_are_or_and_complexes_are_and():
    assert gene_rule_satisfied("a or b", {"a"})
    assert not gene_rule_satisfied("a or b", {"a", "b"})
    assert not gene_rule_satisfied("a and b", {"a"})
    assert gene_rule_satisfied("(a or b) and c", {"a"})
    assert not gene_rule_satisfied("(a or b) and c", {"c"})


def test_a_rule_containing_anything_but_genes_and_operators_is_refused():
    """Rules come from data files; evaluating arbitrary expressions from a data
    file is how a model becomes an execution vector."""

    with pytest.raises(ValueError, match="unexpected token"):
        gene_rule_satisfied("__import__('os').system('x')", set())


# -- flux balance ---------------------------------------------------------- #


def test_wild_type_grows_and_the_result_is_audited():
    solution = MetabolismSubmodel().solve(ecoli_core.load())
    assert solution.growing()
    assert solution.audit is not None
    assert solution.audit.weakest() is Evidence.ASSUMED


def test_closing_glucose_uptake_stops_growth():
    pack = ecoli_core.load()
    pack.reaction("EX_glc").upper_bound = 0.0
    assert not MetabolismSubmodel().solve(pack).growing()


def test_growth_scales_with_the_glucose_bound():
    engine = MetabolismSubmodel()
    low, high = ecoli_core.load(), ecoli_core.load()
    low.reaction("EX_glc").upper_bound = 5.0
    assert engine.solve(high).objective_value > engine.solve(low).objective_value


# -- template / pack split ------------------------------------------------- #


def test_template_declares_what_it_does_not_implement():
    template = standard_template()
    assert len(template.available()) == 1
    assert {"mrna_counts", "division_time"} <= set(template.unmet())


def test_the_same_template_gives_different_biology_from_a_different_pack():
    """The module's central claim, exercised."""

    from franklin_bio.examples.whole_cell_v0 import anaerobic_variant

    template = standard_template()
    aerobic = ecoli_core.load()
    anaerobic = anaerobic_variant(aerobic)

    aerobic_growth = template.bind(aerobic).growth_rate().objective_value
    anaerobic_growth = template.bind(anaerobic).growth_rate().objective_value

    assert aerobic_growth > anaerobic_growth > 0.0
    assert aerobic_growth / anaerobic_growth > 2.0


def test_fermentation_genes_become_essential_without_oxygen():
    """Well-known biology, produced by swapping the pack alone."""

    from franklin_bio.examples.whole_cell_v0 import anaerobic_variant

    pack = ecoli_core.load()
    aerobic = {c.gene for c in essentiality.screen(pack).calls if c.predicted_essential}
    anaerobic = {
        c.gene
        for c in essentiality.screen(anaerobic_variant(pack)).calls
        if c.predicted_essential
    }
    assert "adhE" not in aerobic and "adhE" in anaerobic
    assert "pflB" not in aerobic and "pflB" in anaerobic


# -- essentiality ---------------------------------------------------------- #


def test_screen_scores_against_known_calls_and_diagnoses_the_errors():
    report = essentiality.screen(ecoli_core.load())
    assert report.confusion()["tp"] > 0
    assert 0.0 <= report.accuracy() <= 1.0
    assert report.diagnosis()


def test_screen_refuses_a_pack_whose_wild_type_cannot_grow():
    pack = ecoli_core.load()
    pack.reaction("EX_glc").upper_bound = 0.0
    with pytest.raises(RuntimeError, match="wild type does not grow"):
        essentiality.screen(pack)
