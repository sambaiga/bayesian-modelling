import numpy as np
import pandas as pd
import pytest

from bayes.plot import battery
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
