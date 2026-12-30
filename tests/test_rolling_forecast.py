import numpy as np
import pandas as pd
import pytest

from bayes import forecast


def test_the_origins_leave_a_full_horizon_after_each_forecast():
    assert forecast.expanding_origins(10, first=4, horizon=3, step=2) == [4, 6]
    assert forecast.expanding_origins(10, first=4, horizon=3) == [4, 5, 6, 7]
    assert forecast.expanding_origins(5, first=4, horizon=3) == []
    for bad in ({"first": 0}, {"horizon": 0}, {"step": 0}):
        with pytest.raises(ValueError):
            forecast.expanding_origins(**{"length": 10, "first": 4, "horizon": 3, **bad})


def test_the_forecaster_sees_only_the_history_before_each_origin():
    series = pd.Series(np.arange(20.0))
    seen = []

    def forecaster(history, horizon, origin):
        seen.append((len(history), history.iloc[-1], origin))
        return np.tile(history.iloc[-1], (50, horizon))

    origins = forecast.expanding_origins(len(series), first=5, horizon=4, step=3)
    draws = forecast.rolling_draws(series, origins, 4, forecaster)
    assert seen == [(origin, origin - 1.0, origin) for origin in origins]
    assert draws.shape == (len(origins), 50, 4)


def test_series_forecasts_stack_on_a_new_first_axis_and_outcomes_line_up():
    series = pd.Series(np.arange(12.0))
    origins = [4, 6]
    draws = forecast.rolling_draws(series, origins, 3, lambda history, horizon, origin: np.zeros((20, 2, horizon)))
    assert draws.shape == (2, 20, 2, 3)
    assert np.array_equal(forecast.outcomes(series, origins, 3), [[4, 5, 6], [6, 7, 8]])


def test_a_forecaster_with_the_wrong_shape_or_a_changing_number_of_draws_is_refused():
    series = pd.Series(np.arange(12.0))
    with pytest.raises(ValueError, match="shape"):
        forecast.rolling_draws(series, [4], 3, lambda history, horizon, origin: np.zeros((10, 2)))
    counts = iter([10, 20])
    with pytest.raises(ValueError, match="number of draws"):
        forecast.rolling_draws(series, [4, 5], 3, lambda history, horizon, origin: np.zeros((next(counts), horizon)))
    with pytest.raises(ValueError, match="no origins"):
        forecast.rolling_draws(series, [], 3, lambda history, horizon, origin: np.zeros((1, horizon)))
    with pytest.raises(ValueError, match="full horizon"):
        forecast.rolling_draws(series, [11], 3, lambda history, horizon, origin: np.zeros((1, horizon)))


def test_the_stored_fit_of_an_origin_has_its_own_file(tmp_path):
    assert forecast.origin_path(tmp_path, 12).name == "origin-12.nc"
    assert forecast.origin_path(tmp_path, 12) != forecast.origin_path(tmp_path, 13)
