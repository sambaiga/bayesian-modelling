import numpy as np
import pytest
from scipy import stats

from bayes import counts as counting, workflow

SETTINGS = {"draws": 300, "tune": 400, "chains": 2, "target_accept": 0.95}


def test_the_model_refuses_an_unknown_pooling_and_counts_that_are_not_counts():
    with pytest.raises(ValueError):
        counting.pooled_count_model(np.ones((4, 2)), pooling="some")
    with pytest.raises(ValueError):
        counting.pooled_count_model(np.array([[1.5, 2.0]]))
    with pytest.raises(ValueError):
        counting.pooled_count_model(np.array([1, 2, 3]))


def test_the_log_probability_of_the_counts_is_the_negative_binomial_of_scipy():
    counts = np.array([[0, 3], [2, 5], [1, 1]])
    model = counting.pooled_count_model(counts, exposure=2.0)
    point = {"mu": 0.3, "dispersion_log__": np.log(2.5), "tau_log__": np.log(0.7), "offset": np.array([0.4, -0.6])}
    value = float(model.compile_logp(vars=[model["counts"]], sum=True)(point))
    rate = 2.0 * np.exp(0.3 + 0.7 * np.array([0.4, -0.6]))
    alpha = 2.5
    expected = stats.nbinom.logpmf(counts, alpha, alpha / (alpha + rate)).sum()
    assert value == pytest.approx(expected, rel=1e-9)


def test_partial_pooling_draws_the_rates_of_short_series_towards_the_common_rate():
    generator = np.random.default_rng(3)
    data, _ = counting.simulate_counts(12, 5, generator, tau=0.6)  # five periods, so every series is short
    fits = {
        pooling: workflow.fit(counting.pooled_count_model(data, pooling=pooling), seed=1, **SETTINGS)
        for pooling in ("none", "partial")
    }
    centre = float(fits["partial"].posterior["mu"].mean())
    alone = fits["none"].posterior["log_rate"].mean(("chain", "draw")).to_numpy()
    pooled = fits["partial"].posterior["log_rate"].mean(("chain", "draw")).to_numpy()
    assert np.abs(pooled - centre).mean() < np.abs(alone - centre).mean()


def test_the_partial_pooling_recovers_the_rates_of_series_with_many_periods():
    generator = np.random.default_rng(5)
    data, truth = counting.simulate_counts(10, 200, generator)
    idata = workflow.fit(counting.pooled_count_model(data), seed=2, **SETTINGS)
    estimate = idata.posterior["log_rate"].mean(("chain", "draw")).to_numpy()
    assert np.abs(estimate - truth["log_rate"].to_numpy()).max() < 0.2
    assert workflow.convergence(idata)["divergences"] == 0


def test_predictive_draws_have_the_mean_and_the_variance_of_the_negative_binomial():
    generator = np.random.default_rng(7)
    data, _ = counting.simulate_counts(4, 150, generator, mu=1.2, tau=0.3, dispersion=4.0)
    idata = workflow.fit(counting.pooled_count_model(data), seed=3, **SETTINGS)
    draws = counting.predictive_draws(idata, periods=5, generator=generator)
    assert draws.shape == (600, 4, 5)
    assert np.issubdtype(draws.dtype, np.integer)
    observed_mean = data.mean(axis=0)
    assert np.allclose(draws.mean(axis=(0, 2)), observed_mean, rtol=0.2)
    assert (draws.var(axis=(0, 2)) > draws.mean(axis=(0, 2))).all()  # more variance than the Poisson


def test_simulated_counts_have_the_requested_shape_and_a_table_of_the_true_rates():
    data, truth = counting.simulate_counts(6, 9, np.random.default_rng(0))
    assert data.shape == (9, 6) and list(truth.columns) == ["series", "log_rate"] and len(truth) == 6
