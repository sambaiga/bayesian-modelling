"""Local level and local linear trend models of a series, with the closed form that the Kalman filter must reproduce.

The models themselves come from ``pymc-extras``, which provides the structural time series components, the Kalman
filter and the forecast. This module adds three things that the book and the notebooks need and that the library does
not state: priors scaled to the series, the steady-state gain of the local level model in closed form, and forecasts as
one array of draws.

The local level model is ``y_t = mu_t + e_t`` and ``mu_t = mu_{t-1} + h_t``, with ``e_t`` of variance ``s_e^2`` and
``h_t`` of variance ``s_h^2``. With the signal-to-noise ratio ``q = s_h^2 / s_e^2`` the Kalman gain settles at

    alpha = p / (p + 1),    p = (q + sqrt(q^2 + 4 q)) / 2,

so the filtered level is an exponentially weighted average whose weight ``alpha`` rises with ``q``. The tests check
this against the likelihood and the filter of the library, which is the reason to state it.

The ``pymc-extras`` package is an optional extra (``statespace``) and is imported when it is first needed.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm


def steady_state_gain(signal_to_noise: np.ndarray | float) -> np.ndarray | float:
    """Steady-state Kalman gain of the local level model, ``p / (p + 1)`` with ``p = (q + sqrt(q^2 + 4q)) / 2``.

    The gain is the weight that the filtered level puts on the newest observation. It is zero when the level never
    moves and approaches one when the level moves much more than the observation noise.

    Args:
        signal_to_noise: The ratio ``q`` of the variance of the level innovation to the variance of the observation
            noise, which must not be negative.

    Returns:
        The gain, between zero and one, in the shape of the input.

    Raises:
        ValueError: If a ratio is negative.

    Examples:
        >>> round(float(steady_state_gain(0.25)), 4)
        0.3904
    """
    ratio = np.asarray(signal_to_noise, dtype=float)
    if np.any(ratio < 0):
        raise ValueError("the signal-to-noise ratio cannot be negative")
    p = (ratio + np.sqrt(ratio**2 + 4.0 * ratio)) / 2.0
    gain = p / (p + 1.0)
    return float(gain) if gain.ndim == 0 else gain


def _structural() -> Any:
    """Import the structural time series components of ``pymc-extras``, or say how to install them.

    Returns:
        The structural time series components, ``pymc_extras.statespace.structural``.

    Raises:
        ImportError: If ``pymc-extras`` is not installed.
    """
    try:
        return importlib.import_module("pymc_extras.statespace").structural
    except ImportError as error:
        message = "the state space models need pymc-extras; install the extra with `uv sync --extra statespace`"
        raise ImportError(message) from error


def local_level_model(series: pd.Series, trend: bool = False) -> tuple[pm.Model, Any]:
    """PyMC model of a local level, or of a local linear trend, with priors scaled to the series.

    The scale of the series enters the priors through the standard deviation of its first differences ``d``: the
    innovations and the observation noise are half-normal with scale ``d``, the initial level is normal around the first
    value with scale ``2 d``, and the initial slope, with a trend, is normal around zero with scale ``d``. The
    initial state covariance is large, ``(5 d)^2``, so that the first observations set the level.

    Args:
        series: Values with a regular ``DatetimeIndex``.
        trend: Whether the level has a slope that also moves, which makes it a local linear trend.

    Returns:
        The PyMC model with the state space graph built, and the state space object that forecasts with it.

    Raises:
        ValueError: If the series has fewer than three values or is constant.
        ImportError: If ``pymc-extras`` is not installed.
    """
    structural = _structural()
    values = series.to_numpy(dtype=float)
    if len(values) < 3:
        raise ValueError("the series needs at least three values")
    scale = float(np.diff(values).std())
    if scale == 0.0:
        raise ValueError("the series is constant")
    order = 2 if trend else 1
    statespace = (structural.LevelTrend(order=order, innovations_order=order) + structural.MeasurementError()).build(
        verbose=False
    )
    with pm.Model(coords=statespace.coords) as model:
        initial = np.array([values[0], 0.0][:order])
        spread = np.array([2.0 * scale, scale][:order])
        pm.Normal("initial_level_trend", initial, spread, dims=statespace.param_dims["initial_level_trend"])
        pm.HalfNormal("sigma_level_trend", scale, dims=statespace.param_dims["sigma_level_trend"])
        pm.HalfNormal("sigma_MeasurementError", scale)
        pm.Deterministic("P0", pm.math.eye(order) * (5.0 * scale) ** 2, dims=statespace.param_dims["P0"])
        statespace.build_statespace_graph(series.to_frame("y"))
    return model, statespace


def forecast_draws(statespace: Any, idata: Any, periods: int, seed: int | None = None) -> np.ndarray:
    """Forecast of the observed series as one array of draws, series and steps ahead.

    Args:
        statespace: The state space object returned by :func:`local_level_model`.
        idata: Inference data of the fitted model.
        periods: Number of steps ahead, at least one.
        seed: Seed of the forecast draws.

    Returns:
        An array of shape ``(draws, series, periods)``, where ``draws`` is chains times draws per chain.

    Raises:
        ValueError: If ``periods`` is below one.
    """
    if periods < 1:
        raise ValueError("the forecast needs at least one period")
    forecast = statespace.forecast(idata, periods=periods, random_seed=seed, verbose=False)
    observed = forecast["forecast_observed"].transpose("chain", "draw", "observed_state", "time").to_numpy()
    return observed.reshape(-1, observed.shape[2], observed.shape[3])
