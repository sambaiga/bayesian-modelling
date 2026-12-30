import numpy as np
import pandas as pd
import pymc as pm
import pytest

from bayes import statespace, workflow


def kalman(values: np.ndarray, level_sd: float, noise_sd: float, start: float, variance: float):
    """Scalar Kalman filter of the local level model: log likelihood and the gain at every step."""
    mean, spread, loglik, gains = start, variance, 0.0, []
    for value in values:
        total = spread + noise_sd**2
        error = value - mean
        loglik += -0.5 * (np.log(2 * np.pi * total) + error**2 / total)
        gain = spread / total
        gains.append(gain)
        mean += gain * error
        spread = spread * (1 - gain) + level_sd**2
    return loglik, np.array(gains)


def local_level_series(seed: int, ratio: float = 0.25, count: int = 300) -> pd.Series:
    generator = np.random.default_rng(seed)
    values = np.cumsum(generator.normal(0, np.sqrt(ratio), count)) + generator.normal(0, 1.0, count)
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=count, freq="D"))


def test_the_gain_is_zero_without_level_movement_and_rises_towards_one():
    assert statespace.steady_state_gain(0.0) == 0.0
    gains = np.asarray(statespace.steady_state_gain(np.array([0.01, 0.1, 1.0, 10.0, 1000.0])))
    assert np.all(np.diff(gains) > 0) and gains[-1] > 0.95 and gains[0] < 0.1
    with pytest.raises(ValueError):
        statespace.steady_state_gain(-0.1)


@pytest.mark.parametrize("ratio", [0.05, 0.25, 2.0])
def test_the_closed_form_gain_is_where_the_kalman_recursion_settles(ratio):
    values = np.random.default_rng(0).normal(size=500)
    _, gains = kalman(values, np.sqrt(ratio), 1.0, 0.0, 10.0)
    assert gains[-1] == pytest.approx(statespace.steady_state_gain(ratio), abs=1e-10)


def test_the_library_likelihood_equals_the_kalman_filter_at_fixed_parameters():
    pytest.importorskip("pymc_extras")
    import pytensor.tensor as pt

    ratio, count = 0.25, 300
    series = local_level_series(3, ratio, count)
    model, _ = statespace.local_level_model(series)
    structural = statespace._structural()
    built = (structural.LevelTrend(order=1, innovations_order=1) + structural.MeasurementError()).build(verbose=False)
    with pm.Model(coords=built.coords) as fixed:
        pm.Deterministic(
            "initial_level_trend", pt.as_tensor_variable(np.array([0.0])), dims=built.param_dims["initial_level_trend"]
        )
        pm.Deterministic(
            "sigma_level_trend",
            pt.as_tensor_variable(np.array([np.sqrt(ratio)])),
            dims=built.param_dims["sigma_level_trend"],
        )
        pm.Deterministic("sigma_MeasurementError", pt.as_tensor_variable(np.float64(1.0)))
        pm.Deterministic("P0", pt.eye(1) * 10.0, dims=built.param_dims["P0"])
        built.build_statespace_graph(series.to_frame("y"))
    library = float(fixed.compile_logp()({}))
    expected, _ = kalman(series.to_numpy(), np.sqrt(ratio), 1.0, 0.0, 10.0)
    assert library == pytest.approx(expected, abs=1e-5)
    assert model is not None


def test_the_local_level_fit_recovers_the_noise_and_forecasts_as_one_array():
    pytest.importorskip("pymc_extras")
    series = local_level_series(1)
    model, built = statespace.local_level_model(series)
    idata = workflow.fit(model, 1, draws=300, tune=300, chains=2)
    noise = idata.posterior["sigma_MeasurementError"].mean().item()
    level = idata.posterior["sigma_level_trend"].mean().item()
    assert noise == pytest.approx(1.0, abs=0.2) and level == pytest.approx(0.5, abs=0.25)
    draws = statespace.forecast_draws(built, idata, periods=7, seed=2)
    assert draws.shape == (600, 1, 7)
    assert np.all(draws.std(axis=0) > 0)
    spread = draws[:, 0, :].std(axis=0)
    assert spread[-1] > spread[0]  # the forecast of a random walk widens with the horizon


def test_a_series_that_is_short_or_constant_is_refused():
    pytest.importorskip("pymc_extras")
    index = pd.date_range("2024-01-01", periods=5, freq="D")
    with pytest.raises(ValueError, match="three"):
        statespace.local_level_model(pd.Series([1.0, 2.0], index=index[:2]))
    with pytest.raises(ValueError, match="constant"):
        statespace.local_level_model(pd.Series(np.ones(5), index=index))
    with pytest.raises(ValueError, match="period"):
        statespace.forecast_draws(object(), object(), periods=0)
