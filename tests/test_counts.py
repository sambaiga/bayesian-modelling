import numpy as np
import pytest
from scipy import stats
import xarray as xr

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


def test_the_summed_log_likelihood_equals_the_log_probability_of_the_model():
    data, _ = counting.simulate_counts(3, 6, np.random.default_rng(2))
    model = counting.pooled_count_model(data)
    idata = workflow.fit(model, seed=1, draws=20, tune=100, chains=2)
    per_period = counting.count_log_likelihood(idata.posterior, data)
    assert per_period.dims == ("chain", "draw", "time")
    first = idata.posterior.isel(chain=0, draw=0)
    point = {
        "mu": float(first["mu"]),
        "dispersion_log__": float(np.log(first["dispersion"])),
        "tau_log__": float(np.log(first["tau"])),
        "offset": first["offset"].to_numpy(),
    }
    total = float(model.compile_logp(vars=[model["counts"]], sum=True)(point))
    assert float(per_period.isel(chain=0, draw=0).sum()) == pytest.approx(total, rel=1e-9)


def test_leave_future_out_by_arviz_agrees_with_the_refit_at_every_origin_and_refits_less():
    from arviz_stats import lfo_cv

    data, _ = counting.simulate_counts(3, 36, np.random.default_rng(11), mu=1.0, tau=0.3)
    settings = {"draws": 200, "tune": 300, "chains": 2, "target_accept": 0.95}
    idata = workflow.fit(counting.pooled_count_model(data), seed=4, **settings)
    idata["log_likelihood"] = xr.Dataset({"counts": counting.count_log_likelihood(idata.posterior, data)})
    wrapper = counting.CountRefits(data, seed=4, **settings)
    common = {"wrapper": wrapper, "var_name": "counts", "min_observations": 30, "forecast_horizon": 1}
    approx = lfo_cv(idata, method="approx", **common)
    exact = lfo_cv(idata, method="exact", **common)
    assert abs(float(approx.elpd) - float(exact.elpd)) < 3 * float(exact.se)
    assert approx.n_refits <= exact.n_refits


def test_the_summed_log_likelihood_with_an_exposure_equals_the_log_probability_of_the_model():
    data, _ = counting.simulate_counts(3, 6, np.random.default_rng(2))
    exposure = np.random.default_rng(3).uniform(0.5, 2.0, data.shape)
    model = counting.pooled_count_model(data, exposure)
    idata = workflow.fit(model, seed=1, draws=20, tune=100, chains=2)
    per_period = counting.count_log_likelihood(idata.posterior, data, exposure)
    first = idata.posterior.isel(chain=0, draw=0)
    point = {
        "mu": float(first["mu"]),
        "dispersion_log__": float(np.log(first["dispersion"])),
        "tau_log__": float(np.log(first["tau"])),
        "offset": first["offset"].to_numpy(),
    }
    total = float(model.compile_logp(vars=[model["counts"]], sum=True)(point))
    assert float(per_period.isel(chain=0, draw=0).sum()) == pytest.approx(total, rel=1e-9)
    assert not np.allclose(per_period, counting.count_log_likelihood(idata.posterior, data))


def test_the_refits_split_the_exposure_with_the_counts_and_a_scalar_exposure_is_the_same_as_ones():
    data = np.arange(12).reshape(6, 2)
    exposure = np.linspace(1.0, 2.0, 12).reshape(6, 2)
    (train, train_exposure), (held, held_exposure) = counting.CountRefits(data, exposure).sel_observations([4, 5])
    assert train.shape == train_exposure.shape == (4, 2) and held.shape == held_exposure.shape == (2, 2)
    assert np.array_equal(held_exposure, exposure[4:]) and np.array_equal(held, data[4:])
    (_, ones), _ = counting.CountRefits(data).sel_observations([5])
    assert np.array_equal(ones, np.ones((5, 2)))
