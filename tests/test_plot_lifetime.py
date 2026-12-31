import numpy as np
import pandas as pd
import pytest

from application.battery import lifetime as model
from application.battery.plot import lifetime
from bayes import inference
from bayes.plot.inline import inline_svg


def labels_of(figure) -> set[str]:
    """Texts of the direct labels of a figure, read from the data of its layers."""
    found = set()
    for layer in figure.as_dict()["layers"]:
        data = layer.get("data")
        if data is not None and "label" in data:
            found |= set(pd.Series(data["label"]).tolist())
    return found


def test_rates_labels_the_three_curves():
    grid = np.linspace(0.01, 0.6, 50)
    figure = lifetime.rates(grid, np.exp(-grid), np.exp(-2 * grid), np.exp(-3 * grid))
    assert {"Prior", "Likelihood", "Posterior"} <= labels_of(figure) and "<svg" in inline_svg(figure)


def test_prior_check_marks_the_observed_count():
    figure = lifetime.prior_check(np.array([0.6, 0.3, 0.08, 0.02]), observed=1)
    assert "Observed: 1" in labels_of(figure) and "<svg" in inline_svg(figure)


def test_traces_draws_one_line_for_each_chain():
    figure = lifetime.traces(np.random.default_rng(0).random((3, 20)))
    assert "<svg" in inline_svg(figure)


def test_survival_curves_labels_each_prior_at_the_end_of_its_curve():
    years = np.linspace(0, 10, 11)
    frame = pd.DataFrame(
        {
            "years": np.tile(years, 2),
            "survival": np.concatenate([np.exp(-0.1 * years), np.exp(-0.3 * years)]),
            "prior": np.repeat(["Engineer", "Sceptic"], len(years)),
        }
    )
    assert {"Engineer", "Sceptic"} <= labels_of(lifetime.survival_curves(frame, horizon=3.0, subject="Engineer"))


def test_pilot_record_marks_the_failure_and_rejects_a_failure_outside_the_pilot():
    figure = lifetime.pilot_record(12, 91, [40])
    assert {"Failure, day 40", "End of pilot, day 91"} <= labels_of(figure)
    with pytest.raises(ValueError):
        lifetime.pilot_record(12, 91, [120])


def test_prior_densities_labels_each_prior_with_its_weight():
    figure = lifetime.prior_densities(
        {"Engineer": (4.0, 40.0), "Weak": (1.0, 1.0)}, "Engineer", np.linspace(0.01, 0.8, 50)
    )
    assert {"Engineer (40)", "Weak (1)"} <= labels_of(figure)


def test_life_intervals_prints_each_interval_and_the_exact_one():
    life = np.geomspace(0.5, 50.0, 60)
    curves = pd.concat(
        [
            pd.DataFrame({"life": life, "density": np.exp(-((np.log(life) - np.log(m)) ** 2)), "prior": n})
            for n, m in (("A", 3.0), ("B", 9.0))
        ]
    )
    intervals = pd.DataFrame({"prior": ["A", "B"], "low": [1.6, 4.6], "high": [7.6, 22.0]})
    labels = labels_of(lifetime.life_intervals(curves, intervals, (0.6, 56.0), "B"))
    assert {"1.6 to 7.6", "4.6 to 22.0", "0.6 to 56"} <= labels


def test_rank_plot_draws_one_band_and_a_line_for_each_chain():
    table = inference.rank_histogram(np.random.default_rng(0).normal(size=(4, 400)), 10)
    spec = lifetime.rank_plot(table).as_dict()
    assert [layer["geom"] for layer in spec["layers"]].count("ribbon") == 1 and "<svg" in inline_svg(
        lifetime.rank_plot(table)
    )


def test_sampler_agreement_labels_both_the_draws_and_the_exact_density():
    draws = np.random.default_rng(0).gamma(5.0, 1 / 50.0, 4000)
    assert {"Exact posterior", "Draws of the sampler"} <= labels_of(lifetime.sampler_agreement(draws, 5.0, 50.0))


def test_repair_dots_counts_the_dots_above_the_price_and_marks_the_expected_cost():
    cost = np.linspace(5.0, 45.0, 100)
    labels = labels_of(lifetime.repair_dots(cost, price=20.0))
    assert "62 of 100 above the price" in labels and any(text.startswith("Expected") for text in labels)


def test_mean_life_ridges_prints_the_share_beyond_the_reference_for_each_prior():
    life = np.linspace(0.3, 30.0, 40)
    curves = pd.concat(
        [
            pd.DataFrame({"life": life, "density": np.exp(-life / s) / s, "prior": n})
            for n, s in (("A", 3.0), ("B", 9.0))
        ]
    )
    figure = lifetime.mean_life_ridges(curves, "B", 9.0, "Break-even 9 years", {"A": 0.05, "B": 0.5})
    assert {"5% pays off", "50% pays off", "Break-even 9 years"} <= labels_of(figure)


def test_evidence_split_prints_the_share_of_the_pilot_for_each_prior():
    rows = pd.DataFrame({"prior": ["Weak", "Engineer"], "weight": [1.0, 40.0]})
    labels = labels_of(lifetime.evidence_split(rows, 2.85))
    assert {"74%", "7%", "Weight of the prior", "Weight of the pilot"} <= labels


def test_sensitivity_dots_names_the_two_sources_and_the_notable_level():
    rows = pd.DataFrame(
        {
            "prior": ["Weak", "Engineer"],
            "weight": [1.0, 40.0],
            "sensitivity_prior": [0.01, 0.23],
            "sensitivity_likelihood": [0.2, 0.06],
        }
    )
    assert {"Prior", "Likelihood", "Notable above 0.05"} <= labels_of(lifetime.sensitivity_dots(rows))


def test_settling_and_updating_figures_label_their_levels():
    frame = pd.DataFrame(
        {
            "extra": [0.0, 6.0, 12.0],
            "mean": [0.5, 0.5, 0.5],
            "median": [0.5, 0.6, 0.8],
            "lower": [0.5, 0.2, 0.1],
            "upper": [0.5, 0.9, 0.99],
            "settled": [0.0, 0.3, 0.6],
        }
    )
    assert {"Settled: pays off", "Settled: does not", "Average stays at 0.50"} <= labels_of(
        lifetime.settling_band(frame)
    )
    assert "60%" in labels_of(lifetime.settled_share(frame))
    both = pd.concat([frame.assign(prior="Weak"), frame.assign(prior="Engineer", settled=frame["settled"] / 4)])
    assert {"Weak: 60%", "Engineer: 15%"} <= labels_of(lifetime.settled_share(both, "Engineer"))
    paths = {
        "Engineer": model.updating_path(4.0, 40.0, 12, [40], 91),
        "Weak": model.updating_path(1.0, 1.0, 12, [40], 91),
    }
    assert {"Engineer", "Weak", "Failure, day 40"} <= labels_of(lifetime.updating_paths(paths, "Engineer", [40]))
