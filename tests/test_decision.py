import numpy as np
import pytest

from application.agriculture import decision


def test_the_loss_of_a_day_is_the_false_start_before_the_onset_and_the_delay_after_it():
    onset = np.array([10.0, 20.0])
    curve = decision.expected_loss(onset, np.array([5.0, 15.0, 25.0]), false_start=30.0, late_cost=1.0)
    # day 5: two false starts; day 15: 5 days late and a false start; day 25: 15 and 5 days late
    assert curve == pytest.approx([30.0, (5.0 + 30.0) / 2, (15.0 + 5.0) / 2])


def test_planting_on_the_day_of_the_onset_costs_nothing():
    assert decision.expected_loss(np.array([12.0]), np.array([12.0]))[0] == 0.0


def test_the_optimum_of_an_exponential_onset_matches_the_closed_form():
    generator = np.random.default_rng(3)
    rate, ratio = 1 / 40, 30.0
    onset = generator.exponential(1 / rate, 400_000)
    days = np.arange(0.0, 200.0, 0.5)
    best = decision.optimal_day(onset, days, false_start=ratio, late_cost=1.0)["day"]
    exact = np.log(1 + rate * ratio) / rate
    assert best == pytest.approx(exact, abs=1.5)


def test_a_dearer_false_start_moves_the_optimum_later_and_a_dearer_delay_earlier():
    generator = np.random.default_rng(1)
    onset = generator.gamma(6.0, 7.0, 20_000)
    days = np.arange(0.0, 120.0)
    cheap = decision.optimal_day(onset, days, false_start=10.0)["day"]
    dear = decision.optimal_day(onset, days, false_start=60.0)["day"]
    delay = decision.optimal_day(onset, days, false_start=30.0, late_cost=3.0)["day"]
    assert cheap < dear and delay < decision.optimal_day(onset, days, false_start=30.0)["day"]


def test_the_optimum_is_not_the_median_and_not_a_quantile_of_the_ratio():
    generator = np.random.default_rng(2)
    onset = generator.gamma(6.0, 7.0, 50_000)
    out = decision.optimal_day(onset, np.arange(0.0, 150.0))
    quantile = float(np.quantile(onset, 30.0 / 31.0))
    assert out["day"] > out["median"] and abs(out["day"] - quantile) > 2.0


def test_the_plateau_contains_the_best_day_and_a_flat_curve_gives_a_wide_plateau():
    out = decision.optimal_day(np.random.default_rng(0).gamma(6.0, 7.0, 5000), np.arange(0.0, 150.0))
    assert out["plateau_from"] <= out["day"] <= out["plateau_to"]
    flat = decision.optimal_day(np.full(10, 40.0), np.arange(0.0, 100.0), false_start=0.0, late_cost=0.0)
    assert flat["plateau_from"] == 0.0 and flat["plateau_to"] == 99.0


def test_draws_after_the_last_day_give_a_flat_curve_whose_plateau_spans_every_candidate():
    onset = np.full(100, 500.0)  # the season never comes within the candidate days
    out = decision.optimal_day(onset, np.arange(0.0, 92.0))
    assert out["loss"] == 30.0 and np.all(out["curve"] == 30.0)
    assert out["plateau_from"] == 0.0 and out["plateau_to"] == 91.0  # the date is uninformative


def test_the_realised_loss_charges_a_season_without_onset_as_a_false_start_for_any_day_in_the_window():
    loss = decision.realised_loss(np.array([40.0, 40.0, 40.0]), np.array([30.0, 50.0, np.inf]))
    assert list(loss) == [10.0, 30.0, 30.0]


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="at least one draw"):
        decision.expected_loss(np.array([]), np.array([1.0]))
    with pytest.raises(ValueError, match="negative"):
        decision.expected_loss(np.array([1.0]), np.array([1.0]), false_start=-1.0)
    with pytest.raises(ValueError, match="increasing"):
        decision.optimal_day(np.array([1.0]), np.array([2.0, 1.0]))
    with pytest.raises(ValueError, match="same shape"):
        decision.realised_loss(np.array([1.0]), np.array([1.0, 2.0]))


def test_by_ratio_returns_the_best_day_of_each_cost_of_a_false_start_and_a_dearer_false_start_plants_later():
    onsets = np.random.default_rng(3).uniform(20, 70, 200)
    results = decision.by_ratio(onsets, np.arange(1, 93, dtype=float), (10.0, 30.0, 60.0))
    assert list(results) == [10.0, 30.0, 60.0]
    assert results[10.0]["day"] <= results[30.0]["day"] <= results[60.0]["day"]
