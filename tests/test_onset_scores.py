import numpy as np
import pandas as pd
import pytest

from application.agriculture import onset_scores as scores

DAYS = np.array([10.0, 20.0, 30.0])


def test_probability_by_day_counts_the_draws_at_or_before_each_day():
    draws = np.array([[5.0, 15.0, 25.0, 100.0]])
    assert scores.probability_by_day(draws, DAYS).tolist() == [[0.25, 0.5, 0.75]]


def test_probability_by_day_needs_a_matrix():
    with pytest.raises(ValueError, match="one row"):
        scores.probability_by_day(np.arange(5.0))


def test_the_climatology_counts_a_season_without_an_onset_as_later_than_every_day():
    probability = scores.climatology_probability(np.array([5.0, 15.0, np.inf, np.inf]), DAYS)
    assert probability.tolist() == [0.25, 0.5, 0.5]
    with pytest.raises(ValueError, match="at least one season"):
        scores.climatology_probability(np.array([]))


def test_outcome_by_day_is_zero_for_a_season_without_an_onset():
    outcome = scores.outcome_by_day(np.array([12.0, 92.0]), np.array([True, False]), DAYS)
    assert outcome.tolist() == [[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]


def test_brier_by_day_matches_the_hand_value_for_two_records():
    draws = np.array([[5.0, 15.0, 25.0, 100.0], [np.inf] * 4])
    score = scores.brier_by_day(draws, np.array([12.0, 92.0]), np.array([True, False]), DAYS)
    assert score.tolist() == pytest.approx([0.25**2 / 2, 0.5**2 / 2, 0.25**2 / 2])  # the second record is a plain zero


def test_brier_by_day_is_the_mean_squared_difference_of_the_probability_and_the_outcome():
    generator = np.random.default_rng(3)
    draws = generator.gamma(4.0, 12.0, size=(30, 200))
    time = generator.gamma(4.0, 12.0, size=30)
    event = time < 92.0
    days = np.arange(1.0, 93.0)
    by_the_definition = ((scores.probability_by_day(draws, days) - scores.outcome_by_day(time, event, days)) ** 2).mean(
        axis=0
    )
    assert np.allclose(scores.brier_by_day(draws, time, event, days), by_the_definition, atol=1e-12)


def test_brier_by_day_refuses_draws_that_do_not_match_the_records():
    with pytest.raises(ValueError, match="one row for each record"):
        scores.brier_by_day(np.ones((2, 3)), np.ones(3), np.ones(3, dtype=bool), DAYS)
    with pytest.raises(ValueError, match="one row for each record"):
        scores.brier_by_day(np.ones(3), np.ones(3), np.ones(3, dtype=bool), DAYS)


def test_skill_is_positive_for_a_better_forecast_and_nan_where_the_reference_is_perfect():
    result = scores.skill(np.array([0.1, 0.2, 0.0]), np.array([0.2, 0.2, 0.0]))
    assert result[0] == pytest.approx(0.5) and result[1] == pytest.approx(0.0) and np.isnan(result[2])


def test_a_calibrated_forecast_gives_uniform_randomised_pit_values_including_censored_seasons():
    generator = np.random.default_rng(5)
    rows, count = 4000, 400
    scale, shape = 70.0, 1.5  # 22% of the seasons have no onset in the window
    draws = scale * generator.weibull(shape, size=(rows, count))
    truth = scale * generator.weibull(shape, size=rows)  # the same distribution, so the forecast is calibrated
    event = truth <= 92.0
    time = np.where(event, truth, 92.0)
    pit = scores.randomised_pit(draws, time, event, np.random.default_rng(9))
    assert pit.min() >= 0.0 and pit.max() <= 1.0
    histogram = np.histogram(pit, bins=10, range=(0.0, 1.0))[0] / rows
    assert np.all(np.abs(histogram - 0.1) < 0.03)
    assert (~event).sum() > 500  # the censored seasons are part of the check


def test_an_overconfident_forecast_gives_a_u_shaped_pit():
    generator = np.random.default_rng(6)
    rows = 3000
    truth = 40.0 * generator.weibull(2.0, size=rows)
    draws = np.full((rows, 300), 40.0) + generator.normal(0.0, 2.0, size=(rows, 300))  # far too narrow
    pit = scores.randomised_pit(draws, np.minimum(truth, 92.0), truth <= 92.0, np.random.default_rng(1))
    histogram = np.histogram(pit, bins=10, range=(0.0, 1.0))[0] / rows
    assert histogram[0] + histogram[-1] > 0.5


def test_reliability_bins_forecasts_and_reports_the_observed_frequency():
    probability = np.array([0.05, 0.1, 0.9, 0.95])
    outcome = np.array([0.0, 1.0, 1.0, 1.0])
    table = scores.reliability(probability, outcome, bins=2)
    assert table["count"].tolist() == [2, 2]
    assert table["observed"].tolist() == [0.5, 1.0]
    assert table["forecast"].tolist() == pytest.approx([0.075, 0.925])


def test_interval_coverage_counts_only_seasons_with_an_onset():
    draws = np.tile(np.arange(1.0, 101.0), (3, 1))
    time = np.array([50.0, 1.0, 92.0])
    event = np.array([True, True, False])
    assert scores.interval_coverage(draws, time, event, 0.9) == pytest.approx(0.5)  # 50 inside, 1 outside
    assert np.isnan(scores.interval_coverage(draws, time, np.zeros(3, dtype=bool)))
    with pytest.raises(ValueError, match="level"):
        scores.interval_coverage(draws, time, event, 1.0)


def test_planting_losses_match_a_hand_computed_case():
    days = np.arange(1.0, 11.0)
    draws = np.full((1, 50), 5.0)  # a forecast that is sure the onset comes on day 5
    climatology = [np.array([8.0] * 10)]
    losses = scores.planting_losses(draws, climatology, np.array([6.0]), np.array([True]), 10.0, 1.0, days)
    assert losses.loc[0, "forecast_day"] == 5.0 and losses.loc[0, "climatology_day"] == 8.0
    assert losses.loc[0, "forecast_loss"] == 10.0  # planted on day 5, the onset came on day 6
    assert losses.loc[0, "climatology_loss"] == 2.0  # planted on day 8, two days late
    with pytest.raises(ValueError, match="same records"):
        scores.planting_losses(draws, climatology + climatology, np.array([6.0]), np.array([True]), 10.0)


def test_a_season_without_an_onset_is_a_false_start_for_every_planting_day():
    days = np.arange(1.0, 11.0)
    losses = scores.planting_losses(
        np.full((1, 20), 5.0), [np.array([8.0] * 5)], np.array([92.0]), np.array([False]), 10.0, 1.0, days
    )
    assert losses.loc[0, "forecast_loss"] == 10.0 and losses.loc[0, "climatology_loss"] == 10.0


def test_relative_value_is_one_for_a_perfect_forecast_zero_for_the_baseline_and_resamples_seasons():
    seasons = np.repeat(np.arange(10), 3)
    perfect = pd.DataFrame({"forecast_loss": np.zeros(30), "climatology_loss": np.full(30, 2.0)})
    assert scores.relative_value(perfect, seasons, 200)[0] == pytest.approx(1.0)
    same = pd.DataFrame({"forecast_loss": np.full(30, 2.0), "climatology_loss": np.full(30, 2.0)})
    value, lower, upper = scores.relative_value(same, seasons, 200)
    assert value == pytest.approx(0.0) and lower == pytest.approx(0.0) and upper == pytest.approx(0.0)
    none = pd.DataFrame({"forecast_loss": np.zeros(30), "climatology_loss": np.zeros(30)})
    assert np.isnan(scores.relative_value(none, seasons, 50)[0])
    with pytest.raises(ValueError, match="one entry"):
        scores.relative_value(same, seasons[:5], 10)


def test_the_climatology_of_a_record_leaves_out_its_own_season_and_keeps_its_region():
    table = pd.DataFrame(
        {
            "region": ["A", "A", "A", "B", "B", "B"],
            "season": [2000, 2001, 2002, 2000, 2001, 2002],
            "time": [10.0, 20.0, 92.0, 30.0, 40.0, 50.0],
            "event": [True, True, False, True, True, True],
        }
    )
    frame = table[table["season"] == 2001]
    outcomes = scores.climatology_outcomes(table, frame)
    assert outcomes[0].tolist() == [10.0, np.inf]  # region A without 2001, the censored season as infinity
    assert outcomes[1].tolist() == [30.0, 50.0]


def test_value_by_ratio_returns_one_row_for_each_ratio_with_the_loss_of_each_plan():
    days = np.arange(1.0, 93.0)
    draws = np.full((6, 40), 40.0)  # a forecast that is sure of day 40
    climatology = [np.array([60.0] * 10)] * 6
    time = np.array([40.0, 40.0, 41.0, 39.0, 40.0, 40.0])
    event = np.ones(6, dtype=bool)
    seasons = np.array([1, 1, 2, 2, 3, 3])
    table = scores.value_by_ratio(draws, climatology, time, event, seasons, (10.0, 30.0), 100, 0)
    assert list(table["ratio"]) == [10.0, 30.0]
    assert (table["forecast_loss"] < table["climatology_loss"]).all() and (table["value"] > 0.5).all()
    assert days.size == 92


def test_value_by_group_gives_the_saving_and_its_share_and_refuses_a_wrong_length():
    losses = pd.DataFrame({"forecast_loss": [1.0, 3.0, 0.0], "climatology_loss": [2.0, 3.0, 0.0]})
    table = scores.value_by_group(losses, np.array(["a", "a", "b"]))
    assert table["group"].tolist() == ["a", "b"]
    assert table.loc[0, "saving"] == pytest.approx(0.5) and table.loc[0, "value"] == pytest.approx(0.2)
    assert np.isnan(table.loc[1, "value"])
    with pytest.raises(ValueError, match="one entry"):
        scores.value_by_group(losses, np.array(["a"]))


def test_the_ecdf_difference_is_zero_at_both_ends_and_its_extreme_matches_a_hand_value():
    grid, difference = scores.pit_ecdf_difference(np.array([0.25, 0.5, 0.75]), 5)
    assert grid.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert difference[0] == 0.0 and difference[-1] == pytest.approx(0.0)
    assert difference[1] == pytest.approx(1 / 3 - 0.25)  # one of three values is at or below 0.25
    with pytest.raises(ValueError, match="at least one"):
        scores.pit_ecdf_difference(np.array([]))


def test_the_uniform_band_holds_the_requested_share_of_fresh_uniform_samples_and_pinches_at_the_ends():
    count = 120
    grid, lower, upper = scores.uniform_band(count, 41, 0.95, 3000, seed=1)
    assert lower[0] == pytest.approx(0.0) and upper[0] == pytest.approx(0.0) and upper[-1] == pytest.approx(0.0)
    assert np.all(lower[1:-1] < upper[1:-1])
    generator = np.random.default_rng(99)
    inside = 0
    trials = 600
    for _ in range(trials):
        _, difference = scores.pit_ecdf_difference(generator.uniform(size=count), 41)
        inside += bool(np.all((difference >= lower - 1e-12) & (difference <= upper + 1e-12)))
    assert 0.92 <= inside / trials <= 0.98
    with pytest.raises(ValueError, match="count"):
        scores.uniform_band(0)
    with pytest.raises(ValueError, match="level"):
        scores.uniform_band(10, level=1.0)


def test_a_curve_from_an_overconfident_forecast_leaves_the_band_and_a_calibrated_one_stays_inside():
    generator = np.random.default_rng(4)
    _, lower, upper = scores.uniform_band(264, 101, 0.95, 3000, seed=2)
    _, good = scores.pit_ecdf_difference(generator.uniform(size=264))
    narrow = np.clip(generator.beta(0.4, 0.4, size=264), 0.0, 1.0)  # too many values near 0 and 1
    _, bad = scores.pit_ecdf_difference(narrow)
    assert np.all((good >= lower - 1e-12) & (good <= upper + 1e-12))
    assert np.any((bad < lower) | (bad > upper))


def test_expected_coverage_of_an_exact_forecast_with_mass_beyond_the_window_is_below_the_level():
    draws = np.tile(np.random.default_rng(2).uniform(0.0, 200.0, 20000), (3, 1))  # half of the mass is after day 92
    expected = scores.expected_interval_coverage(draws, np.array([True, True, False]), 0.9)
    # the interval runs from 10 to 190: inside the window it holds 82 of the 92 days of mass
    assert expected == pytest.approx((92.0 - 10.0) / 92.0, abs=0.01)
    assert np.isnan(scores.expected_interval_coverage(draws, np.zeros(3, dtype=bool)))
    with pytest.raises(ValueError, match="level"):
        scores.expected_interval_coverage(draws, np.ones(3, dtype=bool), 0.0)


def test_the_expected_coverage_is_the_level_for_a_forecast_with_no_mass_beyond_the_window():
    draws = np.tile(np.random.default_rng(3).uniform(0.0, 90.0, 20000), (2, 1))
    assert scores.expected_interval_coverage(draws, np.ones(2, dtype=bool), 0.9) == pytest.approx(0.9, abs=0.01)


def test_pit_coverage_counts_the_values_inside_the_central_interval():
    pit = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    assert scores.pit_coverage(pit, 0.9) == pytest.approx(0.6)
    assert scores.pit_coverage(pit, 0.5) == pytest.approx(0.2)  # 0.25 to 0.75 holds only the value 0.5
    uniform = np.random.default_rng(1).uniform(size=20000)
    assert scores.pit_coverage(uniform, 0.9) == pytest.approx(0.9, abs=0.01)
    with pytest.raises(ValueError, match="at least one"):
        scores.pit_coverage(np.array([]))


def test_the_unavoidable_loss_is_the_false_start_times_the_share_without_an_onset():
    assert scores.unavoidable_loss(np.array([True, True, True, False]), 30.0) == pytest.approx(7.5)
    assert scores.unavoidable_loss(np.ones(5, dtype=bool), 30.0) == 0.0
    with pytest.raises(ValueError, match="negative"):
        scores.unavoidable_loss(np.array([True]), -1.0)


def test_the_attainable_value_exceeds_the_value_on_the_loss_when_some_seasons_have_no_onset():
    draws = np.full((6, 40), 40.0)
    climatology = [np.array([60.0] * 9 + [np.inf])] * 6
    time = np.array([40.0, 40.0, 41.0, 39.0, 40.0, 92.0])
    event = np.array([True, True, True, True, True, False])
    table = scores.value_by_ratio(draws, climatology, time, event, np.array([1, 1, 2, 2, 3, 3]), (30.0,), 100, 0)
    assert table.loc[0, "unavoidable"] == pytest.approx(5.0)
    assert table.loc[0, "attainable_value"] > table.loc[0, "value"] > 0.0
