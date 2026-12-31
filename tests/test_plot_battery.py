import numpy as np
import pandas as pd
import pytest

from application.battery.plot import battery
from bayes.plot.inline import inline_svg


def labels_of(figure) -> set[str]:
    """Texts of the direct labels of a figure, read from the data of its layers."""
    found = set()
    for layer in figure.as_dict()["layers"]:
        data = layer.get("data")
        if data is not None and "label" in data:
            found |= set(pd.Series(data["label"]).tolist())
    return found


def test_densities_figure_labels_every_curve_and_rejects_an_unknown_subject():
    grid = np.linspace(-4, 4, 100)
    curves = {"Tight": np.exp(-(grid**2) * 4), "Chosen": np.exp(-(grid**2)), "Wide": np.exp(-(grid**2) / 4)}
    assert {"Tight", "Chosen", "Wide"} <= labels_of(battery.densities_figure(curves, grid, "Chosen", "x"))
    with pytest.raises(ValueError):
        battery.densities_figure(curves, grid, "Other", "x")


def test_beta_shapes_are_densities_on_the_unit_interval_and_reject_a_mean_outside_it():
    figure = battery.beta_shapes([0.3, 0.7, 0.95], precision=20.0)
    assert {"Mean 0.30", "Mean 0.70", "Mean 0.95"} <= labels_of(figure) and "<svg" in inline_svg(figure)
    with pytest.raises(ValueError):
        battery.beta_shapes([1.2], 20.0)
    with pytest.raises(ValueError):
        battery.beta_shapes([0.5], 0.0)


def test_curve_parts_marks_the_start_and_the_floor_of_the_curve():
    labels = labels_of(battery.curve_parts(alpha=1.9, amplitude=1.4, rate=1.8))
    assert any(text.startswith("Starts at 96") for text in labels) and any(
        text.startswith("Settles towards") for text in labels
    )


def test_prior_posterior_labels_both_curves():
    grid = np.linspace(0.01, 3, 200)
    draws = np.random.default_rng(0).gamma(20.0, 0.05, 2000)
    figure = battery.prior_posterior(grid, np.exp(-grid), draws, "x")
    assert {"Prior", "Posterior"} <= labels_of(figure) and "<svg" in inline_svg(figure)


def test_predictive_densities_labels_the_three_curves():
    rng = np.random.default_rng(0)
    figure = battery.predictive_densities(rng.normal(85, 10, 500), rng.normal(80, 20, 500), rng.normal(85, 9, 500))
    assert {"Observed", "Prior predictive", "Posterior predictive"} <= labels_of(figure)


def test_score_dumbbell_draws_a_segment_for_each_cell_and_accuracy_coverage_flags_a_low_coverage():
    cells = ["a", "b", "c"]
    scores = pd.DataFrame(
        {
            "cell": cells * 2,
            "strategy": ["complete"] * 3 + ["control"] * 3,
            "mae": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "coverage": [0.9, 0.95, 0.3, 0.8, 0.8, 0.8],
        }
    )
    figure = battery.score_dumbbell(scores, "mae", "Error", None)
    assert [layer["geom"] for layer in figure.as_dict()["layers"]].count("segment") == 1
    plot = battery.accuracy_coverage(scores[scores["strategy"] == "complete"])
    assert {"c", "a to b"} <= labels_of(plot)
    kinds = set(pd.Series(plot.as_dict()["data"]["kind"]).tolist())
    assert kinds == {"Near", "Under"}  # only cell c, with coverage 0.3, is flagged


def test_bands_per_cell_rejects_a_missing_cell():
    frame = pd.DataFrame(
        {
            "cell": ["a"] * 3,
            "cycle": [0, 1, 2],
            "observed": [99, 95, 90],
            "median": [99, 95, 90],
            "lower": [97, 93, 87],
            "upper": [100, 97, 93],
        }
    )
    assert "a" in labels_of(battery.bands_per_cell(frame, "a"))
    with pytest.raises(ValueError):
        battery.bands_per_cell(frame, "b")


def test_autocorrelation_figure_prints_the_lag_one_range():
    table = pd.DataFrame(
        {"cell": ["a"] * 3 + ["b"] * 3, "lag": [1, 2, 3] * 2, "acf": [0.9, 0.8, 0.7, 0.7, 0.5, 0.4], "n": 90}
    )
    figure = battery.autocorrelation_figure(table)
    assert "Lag 1: 0.70 to 0.90" in labels_of(figure) and "<svg" in inline_svg(figure)


def test_pair_panel_prints_the_correlation_and_rejects_unequal_lengths():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    figure = battery.pair_panel(x, -x + 0.1 * rng.normal(size=500), "x", "y")
    assert any(text.startswith("Correlation -1.00") for text in labels_of(figure))
    with pytest.raises(ValueError):
        battery.pair_panel(x, x[:10], "x", "y")


def test_elpd_comparison_and_candidate_ranking_and_crossing_probability_render():
    table = pd.DataFrame(
        {"elpd_loo": [100.0, 40.0], "elpd_diff": [0.0, 60.0], "dse": [8.0, 8.0]}, index=["With", "Without"]
    )
    assert any("Gap 60" in text for text in labels_of(battery.elpd_comparison(table, "With")))
    ranking = pd.DataFrame({"feature": list("abcde"), "rho": [0.9, 0.8, 0.7, 0.6, 0.5], "rank": range(1, 6)})
    assert {"A", "B"} <= labels_of(battery.candidate_ranking(ranking, ["a", "b"], {"a": "A", "b": "B"}))
    frame = pd.DataFrame(
        {
            "cell": ["a"] * 4 + ["b"] * 4,
            "cycle": [0, 1, 2, 3] * 2,
            "p_below": [0, 0.2, 0.6, 1.0, 0, 0.3, 0.6, 0.9],
            "crossing": [2.0] * 4 + [3.0] * 4,
        }
    )
    figure = battery.crossing_probability(frame, missed=["b"])
    assert {"a", "b"} <= labels_of(figure)
    assert "<svg" in inline_svg(figure)


def test_prior_panel_prints_the_name_and_rejects_a_mismatched_density():
    grid = np.linspace(0.0, 4.0, 200)
    figure = battery.prior_panel(grid, np.exp(-grid), "x", "HalfNormal(1)")
    assert "HalfNormal(1)" in labels_of(figure) and "<svg" in inline_svg(figure)
    with pytest.raises(ValueError):
        battery.prior_panel(grid, np.exp(-grid)[:10], "x", "p")
