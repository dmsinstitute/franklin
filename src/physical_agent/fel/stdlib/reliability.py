"""``FEL.Reliability`` — life models, failure rates, derating, test planning.

Reliability is the domain where the assurance ladder does the most work, because
almost everything in it is a population statement. An MTBF is not a lifetime; a
B10 is not a guarantee; a demonstrated reliability from a zero-failure test is a
confidence bound and not a fact. Every relation here that produces a population
figure declares that it cannot rise above ``calibrated``, so a reliability
number can never quietly become the support for a safety requirement.

The test-planning relations run the other way: given a reliability to
demonstrate and a confidence to demonstrate it at, they return the sample size
and duration. That is the honest form of the question, and it is the form that
makes the cost of a claim visible before it is made.
"""

from __future__ import annotations

import math

from ..model import Component, Parameter, Port
from . import Condition, Library, Relation, register

_MODULE = "FEL.Reliability"

#: Population statements can be calibrated against data, never bounded by it.
POPULATION_ONLY = Condition(
    name="population_statement", test=lambda v: False,
    message=("this is a statement about a population of units, not about any "
             "particular unit; it cannot support a worst-case claim"),
    severity="downgrade", to="calibrated",
)


def _relation(name, summary, inputs, output, formula, conditions=None,
              reference="", max_assurance="calibrated") -> Relation:
    return Relation(name=name, module=_MODULE, summary=summary, inputs=inputs,
                    output=output, formula=formula,
                    conditions=list(conditions or []), reference=reference,
                    max_assurance=max_assurance)  # type: ignore[arg-type]


def _exponential_reliability(v):
    return math.exp(-v["time_s"] / v["mtbf_s"])


def _weibull_reliability(v):
    return math.exp(-((v["time_s"] / v["scale_s"]) ** v["shape"]))


def _weibull_b_life(v):
    fraction = v["percent_failed"] / 100.0
    return v["scale_s"] * (-math.log(1.0 - fraction)) ** (1.0 / v["shape"])


def _series_reliability(v):
    return v["unit_reliability"] ** v["count"]


def _parallel_reliability(v):
    return 1.0 - (1.0 - v["unit_reliability"]) ** v["count"]


def _k_of_n_reliability(v):
    n, k, r = int(v["count"]), int(v["required"]), v["unit_reliability"]
    total = 0.0
    for successes in range(k, n + 1):
        total += (math.comb(n, successes) * r ** successes
                  * (1.0 - r) ** (n - successes))
    return total


def _arrhenius_acceleration(v):
    boltzmann = 8.617333262e-5
    return math.exp((v["activation_ev"] / boltzmann)
                    * (1.0 / v["use_k"] - 1.0 / v["stress_k"]))


def _coffin_manson_acceleration(v):
    return (v["stress_delta_t"] / v["use_delta_t"]) ** v["exponent"]


def _zero_failure_sample_size(v):
    # n = ln(1-C) / ln(R) — the classic success-run formula.
    return math.log(1.0 - v["confidence"]) / math.log(v["reliability"])


def _demonstrated_reliability(v):
    return (1.0 - v["confidence"]) ** (1.0 / v["sample_size"])


def _chi_square_mtbf_bound(v):
    # Lower confidence bound on MTBF from a time-terminated test.
    degrees = 2.0 * v["failures"] + 2.0
    # Wilson–Hilferty approximation to the chi-square quantile.
    z = _normal_quantile(v["confidence"])
    chi = degrees * (1.0 - 2.0 / (9.0 * degrees)
                     + z * math.sqrt(2.0 / (9.0 * degrees))) ** 3
    return 2.0 * v["total_unit_hours"] / chi


def _normal_quantile(probability: float) -> float:
    """Acklam's inverse normal CDF, good to about 1e-9 relative."""

    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    low, high = 0.02425, 1.0 - 0.02425
    if probability < low:
        q = math.sqrt(-2.0 * math.log(probability))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
                + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if probability > high:
        q = math.sqrt(-2.0 * math.log(1.0 - probability))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
                 + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = probability - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r
            + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r
                            + b[4]) * r + 1.0)


def _derated_stress_ratio(v):
    return v["applied"] / v["rated"]


def _basquin_cycles(v):
    return (v["fatigue_strength_pa"] / v["stress_amplitude_pa"]) ** (
        1.0 / v["exponent"])


def _miner_damage(v):
    return v["applied_cycles"] / v["allowable_cycles"]


def _availability(v):
    return v["mtbf_s"] / (v["mtbf_s"] + v["mttr_s"])


LIBRARY = register(Library(
    name=_MODULE,
    summary="Life distributions, redundancy, acceleration, and test planning.",
    relations={
        "exponential_reliability": _relation(
            "exponential_reliability", "Survival under a constant hazard.",
            {"time_s": "Time", "mtbf_s": "Time"},
            "Dimensionless", _exponential_reliability,
            [POPULATION_ONLY,
             Condition("constant_hazard", lambda v: False,
                       ("a constant hazard means no wear-out and no infant "
                        "mortality; almost nothing mechanical behaves this way, "
                        "and an MTBF quoted for one usually should be a Weibull"),
                       severity="downgrade", to="assumed")],
        ),
        "weibull_reliability": _relation(
            "weibull_reliability", "Survival under a Weibull life distribution.",
            {"time_s": "Time", "scale_s": "Time", "shape": "Dimensionless"},
            "Dimensionless", _weibull_reliability,
            [POPULATION_ONLY,
             Condition("shape_positive", lambda v: v["shape"] > 0,
                       "the Weibull shape parameter must be positive",
                       severity="error")],
        ),
        "weibull_b_life": _relation(
            "weibull_b_life", "Time by which a stated percentage have failed.",
            {"scale_s": "Time", "shape": "Dimensionless",
             "percent_failed": "Dimensionless"},
            "Time", _weibull_b_life,
            [POPULATION_ONLY,
             Condition("percent_range",
                       lambda v: 0.0 < v["percent_failed"] < 100.0,
                       "the failed percentage must lie strictly in (0, 100)",
                       severity="error")],
        ),
        "series_reliability": _relation(
            "series_reliability", "All of n identical units must survive.",
            {"unit_reliability": "Dimensionless", "count": "Dimensionless"},
            "Dimensionless", _series_reliability,
            [POPULATION_ONLY,
             Condition("independence", lambda v: False,
                       ("multiplying assumes independent failures; a shared "
                        "supply, thermal environment or batch defeats it and "
                        "makes the real reliability worse"),
                       severity="downgrade", to="assumed")],
        ),
        "parallel_reliability": _relation(
            "parallel_reliability", "Any one of n identical units suffices.",
            {"unit_reliability": "Dimensionless", "count": "Dimensionless"},
            "Dimensionless", _parallel_reliability,
            [POPULATION_ONLY,
             Condition("independence", lambda v: False,
                       ("redundancy only helps against independent failures; "
                        "against a common cause, n units fail together and the "
                        "gain is zero"),
                       severity="downgrade", to="assumed")],
        ),
        "k_of_n_reliability": _relation(
            "k_of_n_reliability", "At least k of n units survive.",
            {"unit_reliability": "Dimensionless", "count": "Dimensionless",
             "required": "Dimensionless"},
            "Dimensionless", _k_of_n_reliability,
            [POPULATION_ONLY,
             Condition("k_le_n", lambda v: v["required"] <= v["count"],
                       "cannot require more survivors than units",
                       severity="error")],
        ),
        "arrhenius_acceleration": _relation(
            "arrhenius_acceleration",
            "Life acceleration from raised temperature.",
            {"activation_ev": "Dimensionless", "use_k": "Temperature",
             "stress_k": "Temperature"},
            "Dimensionless", _arrhenius_acceleration,
            [Condition("same_mechanism", lambda v: False,
                       ("acceleration is only meaningful if the stress does not "
                        "change the failure mechanism; a test that melts "
                        "something measures melting, not life"),
                       severity="downgrade", to="assumed"),
             Condition("absolute_temperature",
                       lambda v: v["use_k"] > 0 and v["stress_k"] > 0,
                       "Arrhenius needs absolute temperatures",
                       severity="error")],
            reference="Arrhenius, Ea/k(1/Tu − 1/Ts)",
        ),
        "coffin_manson_acceleration": _relation(
            "coffin_manson_acceleration",
            "Life acceleration from a larger thermal cycle.",
            {"stress_delta_t": "Temperature", "use_delta_t": "Temperature",
             "exponent": "Dimensionless"},
            "Dimensionless", _coffin_manson_acceleration,
            [Condition("exponent_range",
                       lambda v: 1.5 <= v["exponent"] <= 3.0,
                       ("the Coffin–Manson exponent lies outside the 1.5–3 "
                        "range solder and metals occupy; check it against data"),
                       severity="downgrade", to="assumed")],
            reference="Coffin–Manson",
        ),
        "zero_failure_sample_size": _relation(
            "zero_failure_sample_size",
            "Units needed to demonstrate a reliability with no failures.",
            {"confidence": "Dimensionless", "reliability": "Dimensionless"},
            "Dimensionless", _zero_failure_sample_size,
            [Condition("probabilities",
                       lambda v: 0.0 < v["confidence"] < 1.0
                       and 0.0 < v["reliability"] < 1.0,
                       "confidence and reliability must lie strictly in (0, 1)",
                       severity="error")],
            max_assurance="proved",
            reference="success run, n = ln(1−C)/ln(R)",
        ),
        "demonstrated_reliability": _relation(
            "demonstrated_reliability",
            "Reliability a zero-failure test of this size actually proves.",
            {"confidence": "Dimensionless", "sample_size": "Dimensionless"},
            "Dimensionless", _demonstrated_reliability,
            [Condition("sample_positive", lambda v: v["sample_size"] >= 1,
                       "a test needs at least one unit", severity="error")],
            max_assurance="tested",
        ),
        "mtbf_lower_confidence_bound": _relation(
            "mtbf_lower_confidence_bound",
            "Lower confidence bound on MTBF from a time-terminated test.",
            {"total_unit_hours": "Time", "failures": "Dimensionless",
             "confidence": "Dimensionless"},
            "Time", _chi_square_mtbf_bound,
            [Condition("confidence_range",
                       lambda v: 0.5 <= v["confidence"] < 1.0,
                       "confidence must lie in [0.5, 1)", severity="error")],
            max_assurance="tested",
            reference="chi-square, 2T/χ²(2r+2)",
        ),
        "derating_ratio": _relation(
            "derating_ratio", "Applied stress as a fraction of rating.",
            {"applied": "Dimensionless", "rated": "Dimensionless"},
            "Dimensionless", _derated_stress_ratio,
            [Condition("within_rating", lambda v: v["applied"] <= v["rated"],
                       ("applied stress exceeds the rating; no life model "
                        "applies past the rated envelope"),
                       severity="error")],
            max_assurance="proved",
        ),
        "basquin_cycles_to_failure": _relation(
            "basquin_cycles_to_failure",
            "High-cycle fatigue life at a stress amplitude.",
            {"fatigue_strength_pa": "Pressure", "stress_amplitude_pa": "Pressure",
             "exponent": "Dimensionless"},
            "Dimensionless", _basquin_cycles,
            [POPULATION_ONLY,
             Condition("high_cycle", lambda v: False,
                       ("Basquin describes high-cycle elastic fatigue; below "
                        "about 10⁴ cycles plastic strain dominates and this "
                        "overestimates life substantially"),
                       severity="downgrade", to="assumed")],
        ),
        "miner_damage_fraction": _relation(
            "miner_damage_fraction", "Palmgren–Miner damage from one block.",
            {"applied_cycles": "Dimensionless",
             "allowable_cycles": "Dimensionless"},
            "Dimensionless", _miner_damage,
            [Condition("sequence_independence", lambda v: False,
                       ("Miner's rule ignores load sequence; real damage sums "
                        "to between 0.3 and 3 at failure, not to 1"),
                       severity="downgrade", to="assumed")],
        ),
        "availability": _relation(
            "availability", "Steady-state availability from MTBF and MTTR.",
            {"mtbf_s": "Time", "mttr_s": "Time"},
            "Dimensionless", _availability, [POPULATION_ONLY],
        ),
    },
    components=[
        Component(
            name="RedundantPair",
            parameters=[Parameter(name="unit_reliability",
                                  quantity="Dimensionless"),
                        Parameter(name="common_cause_fraction",
                                  quantity="Dimensionless")],
            ports=[Port(name="input", domain="digital"),
                   Port(name="output", domain="digital")],
            note="The common-cause fraction is a parameter because redundancy "
                 "without it is arithmetic that flatters itself.",
        ),
        Component(
            name="WearItem",
            parameters=[Parameter(name="weibull_scale", quantity="Time"),
                        Parameter(name="weibull_shape",
                                  quantity="Dimensionless"),
                        Parameter(name="service_interval", quantity="Time")],
            ports=[Port(name="load", domain="mechanical")],
        ),
    ],
))
