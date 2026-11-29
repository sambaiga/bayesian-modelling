import numpy as np
import pandas as pd
import pytest

from bayes.climate import checks


def test_bootstrap_skill_equals_the_plain_skill_and_brackets_it():
    generator = np.random.default_rng(0)
    reference = generator.uniform(0.5, 1.5, 44)
    score = reference * 0.9
    skill, low, high = checks.bootstrap_skill(score, reference, 1, 4000)
    assert skill == pytest.approx(0.1) and low == pytest.approx(0.1, abs=1e-9) and high == pytest.approx(0.1, abs=1e-9)
    noisy = checks.bootstrap_skill(score + generator.normal(0, 0.3, 44), reference, 1, 4000)
    assert noisy[1] < noisy[0] < noisy[2]


def test_bootstrap_skill_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        checks.bootstrap_skill(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        checks.bootstrap_skill(np.array([]), np.array([]))


def test_brier_decomposition_matches_the_score_for_probabilities_that_sit_on_bin_values():
    probability = np.array([0.2] * 10 + [0.8] * 10)
    event = np.array([1] * 2 + [0] * 8 + [1] * 6 + [0] * 4, dtype=float)
    out = checks.brier_decomposition(probability, event, np.array([0.0, 0.5, 1.0001]))
    assert out["brier"] == pytest.approx(out["reliability"] - out["resolution"] + out["uncertainty"])
    assert out["reliability"] == pytest.approx(
        ((0.2 - 0.2) ** 2 + (0.8 - 0.6) ** 2) / 2
    )  # the second bin is over-confident
    assert out["rate"] == pytest.approx(0.4)


def test_a_climatological_forecast_has_no_resolution_and_a_perfect_one_no_reliability_gap():
    event = np.array([1.0, 0.0, 0.0, 1.0])
    flat = checks.brier_decomposition(np.full(4, 0.5), event, np.array([0.0, 1.0001]))
    assert flat["resolution"] == pytest.approx(0.0) and flat["reliability"] == pytest.approx(0.0)
    sharp = checks.brier_decomposition(event, event, np.array([0.0, 0.5, 1.0001]))
    assert sharp["brier"] == 0.0 and sharp["reliability"] == 0.0 and sharp["resolution"] == pytest.approx(0.25)


def test_reliability_points_report_the_mean_probability_and_frequency_of_each_populated_bin():
    out = checks.reliability_points(np.array([0.1, 0.3, 0.9]), np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.5, 1.0001]))
    assert out["forecast"].tolist() == pytest.approx([0.2, 0.9]) and out["observed"].tolist() == [0.5, 1.0]
    assert out["count"].tolist() == [2, 1]


def test_the_pit_histogram_of_uniform_values_is_flat_and_of_a_too_narrow_forecast_is_u_shaped():
    generator = np.random.default_rng(0)
    flat = checks.pit_histogram(generator.uniform(size=20000))
    assert flat["share"].to_numpy() == pytest.approx(0.1, abs=0.01)
    narrow = checks.pit_histogram(
        np.concatenate([generator.uniform(0, 0.1, 500), generator.uniform(0.9, 1, 500), generator.uniform(size=200)])
    )
    assert (
        narrow["share"].iloc[0] > 0.3 and narrow["share"].iloc[5] < 0.05 and narrow["share"].sum() == pytest.approx(1.0)
    )


def test_coverage_counts_the_totals_inside_the_interval():
    frame = pd.DataFrame({"observed": [0.0, 2.0, -3.0], "lower": [-1.0] * 3, "upper": [1.0] * 3})
    assert checks.coverage(frame) == pytest.approx(1 / 3)


def test_strong_dipole_uses_the_threshold_of_the_other_seasons_and_switch_takes_the_model_only_there():
    index = pd.Series([0.1, -0.2, 0.15, 1.2, -0.9], index=[2000, 2001, 2002, 2003, 2004])
    strong = checks.strong_dipole(index)
    assert strong.to_dict() == {2000: False, 2001: False, 2002: False, 2003: True, 2004: True}
    model = pd.Series([1.0] * 5, index=index.index)
    reference = pd.Series([2.0] * 5, index=index.index)
    assert checks.switch(model, reference, strong).tolist() == [2.0, 2.0, 2.0, 1.0, 1.0]


def test_by_season_averages_over_regions_and_keeps_a_column_for_each_method():
    scores = pd.DataFrame(
        {"season": [1, 1, 2, 2] * 2, "method": ["A"] * 4 + ["B"] * 4, "crps": [1.0, 3.0, 2.0, 2.0, 5.0, 5.0, 0.0, 2.0]}
    )
    out = checks.by_season(scores, "crps")
    assert out.loc[1, "A"] == 2.0 and out.loc[2, "B"] == 1.0 and list(out.columns) == ["A", "B"]
