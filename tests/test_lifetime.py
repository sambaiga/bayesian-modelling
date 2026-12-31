import numpy as np
import pymc as pm
import pytest

from application.battery import lifetime


def test_exposure_counts_a_failed_machine_only_until_its_day_of_failure():
    years = lifetime.exposure_years(machines=12, days=91, failure_days=[40])
    assert years == pytest.approx((11 * 91 + 40) / 365.25)


def test_exposure_without_failures_is_machines_times_days():
    assert lifetime.exposure_years(10, 365, []) == pytest.approx(10 * 365 / 365.25)


def test_exposure_rejects_more_failures_than_machines_and_a_failure_outside_the_pilot():
    with pytest.raises(ValueError, match="more failures"):
        lifetime.exposure_years(1, 10, [1, 2])
    with pytest.raises(ValueError, match="outside"):
        lifetime.exposure_years(3, 10, [11])


def test_gamma_posterior_adds_failures_to_the_shape_and_exposure_to_the_rate():
    assert lifetime.gamma_posterior(4.0, 40.0, 1, 2.85) == (5.0, 42.85)


def test_gamma_posterior_rejects_a_bad_prior_and_negative_data():
    with pytest.raises(ValueError):
        lifetime.gamma_posterior(0.0, 1.0, 0, 1.0)
    with pytest.raises(ValueError):
        lifetime.gamma_posterior(1.0, 1.0, -1, 1.0)


def test_the_sampler_agrees_with_the_conjugate_posterior():
    shape, rate, failures, exposure = 4.0, 40.0, 1, 2.85
    model = lifetime.failure_model(shape, rate, failures, exposure)
    with model:
        idata = pm.sample(2000, tune=500, chains=2, cores=1, random_seed=1, progressbar=False)
    draws = idata.posterior["theta"].to_numpy().ravel()
    post_shape, post_rate = lifetime.gamma_posterior(shape, rate, failures, exposure)
    assert draws.mean() == pytest.approx(post_shape / post_rate, rel=0.03)
    assert draws.std() == pytest.approx(np.sqrt(post_shape) / post_rate, rel=0.06)


def test_failure_probability_matches_its_closed_form_for_a_gamma_rate():
    theta = np.random.default_rng(0).gamma(5.0, 1.0 / 42.85, 400000)
    assert lifetime.failure_probability(theta, 3.0) == pytest.approx(
        lifetime.exact_probability(5.0, 42.85, 3.0), abs=2e-3
    )


def test_survival_starts_at_one_and_falls_with_time():
    theta = np.random.default_rng(1).gamma(5.0, 1.0 / 42.85, 5000)
    curve = lifetime.survival(theta, np.array([0.0, 1.0, 5.0, 10.0]))
    assert curve[0] == 1.0 and np.all(np.diff(curve) < 0)


def test_lifetime_interval_is_ordered_and_matches_a_constant_rate():
    low, mid, high = lifetime.lifetime_interval(np.full(10, 0.1))
    assert low == mid == high == pytest.approx(10.0)
    low, mid, high = lifetime.lifetime_interval(np.random.default_rng(2).gamma(5.0, 1.0 / 42.85, 5000))
    assert low < mid < high


def test_contract_worth_is_the_expected_cost_and_the_share_of_draws_that_exceed_the_price():
    theta = np.array([0.05, 0.10, 0.20, 0.40])
    cost, probability = lifetime.contract_worth(theta, years=3.0, repair=60.0, price=20.0)
    assert cost == pytest.approx(60.0 * 3.0 * theta.mean())
    assert probability == 0.5  # 60 * 3 * theta > 20 only for the rates 0.2 and 0.4, those above 0.111


def test_prior_failures_puts_most_mass_on_few_failures_for_a_small_rate():
    shares = lifetime.prior_failures(4.0, 400.0, 2.85, 5, np.random.default_rng(3))
    assert shares.shape == (6,) and shares.sum() <= 1.0 and shares[0] > 0.9


def test_exact_probability_is_zero_at_time_zero_and_approaches_one():
    assert lifetime.exact_probability(5.0, 42.85, 0.0) == 0.0
    assert lifetime.exact_probability(5.0, 42.85, 1e6) > 0.999


def test_exact_rate_interval_matches_the_known_interval_for_one_event():
    lower, upper = lifetime.exact_rate_interval(1, 1.0, 0.9)
    assert (round(lower, 4), round(upper, 3)) == (0.0513, 4.744)


def test_exact_rate_interval_inverts_the_poisson_tails():
    from scipy import stats

    failures, exposure = 3, 2.5
    lower, upper = lifetime.exact_rate_interval(failures, exposure, 0.9)
    assert stats.poisson.sf(failures - 1, lower * exposure) == pytest.approx(0.05)
    assert stats.poisson.cdf(failures, upper * exposure) == pytest.approx(0.05)


def test_exact_rate_interval_has_no_lower_bound_when_nothing_failed():
    lower, upper = lifetime.exact_rate_interval(0, 2.0, 0.9)
    assert lower == 0.0 and upper == pytest.approx(2.9957 / 2.0, rel=1e-3)


def test_exact_rate_interval_rejects_bad_arguments():
    for bad in ((1, 0.0, 0.9), (-1, 1.0, 0.9), (1, 1.0, 1.0)):
        with pytest.raises(ValueError):
            lifetime.exact_rate_interval(*bad)


def test_repair_quantiles_read_as_the_probability_of_exceeding_a_price():
    theta = np.random.default_rng(0).gamma(4.0, 1 / 40.0, 200000)
    cost = lifetime.repair_quantiles(theta, years=3.0, repair=60.0, count=100)
    assert np.all(np.diff(cost) >= 0)
    assert (cost > 20.0).mean() == pytest.approx(lifetime.contract_worth(theta, 3.0, 60.0, 20.0)[1], abs=0.02)
    with pytest.raises(ValueError):
        lifetime.repair_quantiles(theta, 3.0, 60.0, count=0)


def test_survival_band_brackets_the_average_survival_and_starts_at_one():
    theta = np.random.default_rng(0).gamma(5.0, 1 / 43.0, 5000)
    years = np.linspace(0.0, 10.0, 21)
    band = lifetime.survival_band(theta, years, 0.9)
    average = lifetime.survival(theta, years)
    assert band["low"].iloc[0] == pytest.approx(1.0) and band["high"].iloc[0] == pytest.approx(1.0)
    assert (band["low"] <= average + 1e-12).all() and (average <= band["high"] + 1e-12).all()
    with pytest.raises(ValueError):
        lifetime.survival_band(theta, years, 1.5)


def test_data_weight_is_the_share_of_the_way_from_the_prior_mean_to_the_pilot_estimate():
    shape, rate, failures, exposure = 4.0, 40.0, 1, 2.85
    post_shape, post_rate = lifetime.gamma_posterior(shape, rate, failures, exposure)
    weight = lifetime.data_weight(rate, exposure)
    blend = (1 - weight) * (shape / rate) + weight * (failures / exposure)
    assert post_shape / post_rate == pytest.approx(blend)
    assert lifetime.data_weight(1e-9, exposure) == pytest.approx(1.0) and lifetime.data_weight(1e9, exposure) < 1e-6
    with pytest.raises(ValueError):
        lifetime.data_weight(0.0, exposure)


def test_the_model_shown_in_the_post_is_the_package_model():
    """The code printed in the post must give the same log probability as ``failure_model``."""
    shape, rate, failures, exposure = 4.0, 40.0, 1, 2.85
    with pm.Model() as shown:  # the lines of the post, written out
        theta = pm.Gamma("theta", alpha=shape, beta=rate)
        pm.Poisson("failures", mu=theta * exposure, observed=failures)
    packaged = lifetime.failure_model(shape, rate, failures, exposure)
    for point in ({"theta_log__": -2.0}, {"theta_log__": 0.3}):
        assert shown.compile_logp()(point) == pytest.approx(packaged.compile_logp()(point))


def test_count_shares_counts_each_value_and_drops_the_larger_ones():
    shares = lifetime.count_shares(np.array([0, 0, 1, 2, 7]), upper=2)
    assert shares.tolist() == pytest.approx([0.4, 0.2, 0.2])
    with pytest.raises(ValueError):
        lifetime.count_shares(np.array([]), upper=2)


def test_pilot_to_date_counts_only_the_failures_seen_and_stops_the_failed_machine():
    failures, exposure = lifetime.pilot_to_date(12, 30, [40])
    assert failures == 0 and exposure == pytest.approx(12 * 30 / 365.25)
    failures, exposure = lifetime.pilot_to_date(12, 60, [40])
    assert failures == 1 and exposure == pytest.approx((11 * 60 + 40) / 365.25)
    with pytest.raises(ValueError):
        lifetime.pilot_to_date(12, -1, [40])


def test_settling_starts_at_the_current_probability_and_settles_more_often_with_more_pilot():
    from scipy import stats

    generator = np.random.default_rng(0)
    shape, rate, break_even = 5.0, 42.85, 1 / 9.0
    table = lifetime.settling(shape, rate, np.array([0.0, 3.0, 12.0, 48.0]), break_even, generator, draws=20000)
    now = float(stats.gamma.sf(break_even, shape, scale=1 / rate))
    assert table["median"].iloc[0] == pytest.approx(now) and table["lower"].iloc[0] == pytest.approx(now)
    assert table["settled"].is_monotonic_increasing and table["settled"].iloc[0] == 0.0
    assert (table["lower"] <= table["median"]).all() and (table["median"] <= table["upper"]).all()
    with pytest.raises(ValueError):
        lifetime.settling(shape, rate, np.array([-1.0]), break_even, generator)


def test_updating_one_month_at_a_time_gives_the_same_posterior_as_updating_once():
    shape, rate = 4.0, 40.0
    one = lifetime.gamma_posterior(shape, rate, 1, lifetime.exposure_years(12, 91, [40]))
    f1, t1 = lifetime.pilot_to_date(12, 30, [40])
    f2, t2 = lifetime.pilot_to_date(12, 91, [40])
    first = lifetime.gamma_posterior(shape, rate, f1, t1)
    second = lifetime.gamma_posterior(first[0], first[1], f2 - f1, t2 - t1)
    assert second == pytest.approx(one)


def test_the_average_updated_probability_stays_at_the_current_one_whatever_the_extra_pilot():
    from scipy import stats

    shape, rate, break_even = 5.0, 42.85, 1 / 9.0
    now = float(stats.gamma.sf(break_even, shape, scale=1 / rate))
    table = lifetime.settling(
        shape, rate, np.array([0.0, 6.0, 24.0]), break_even, np.random.default_rng(3), draws=200000
    )
    assert table["mean"].to_numpy() == pytest.approx(now, abs=0.005)  # a posterior probability is a martingale


def test_updating_path_starts_at_the_prior_ends_at_the_posterior_and_narrows():
    path = lifetime.updating_path(1.0, 1.0, 12, [40], 91)
    assert path["mean"].iloc[0] == pytest.approx(1.0) and len(path) == 92
    exact = lifetime.gamma_posterior(1.0, 1.0, 1, lifetime.exposure_years(12, 91, [40]))
    assert path["mean"].iloc[-1] == pytest.approx(exact[0] / exact[1])
    assert (path["upper"] - path["lower"]).iloc[-1] < (path["upper"] - path["lower"]).iloc[0]
    with pytest.raises(ValueError):
        lifetime.updating_path(4.0, 40.0, 12, [40], 91, level=1.0)
