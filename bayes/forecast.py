"""Rolling-origin evaluation of a probabilistic forecaster, with the draws kept in one array.

A forecaster is judged on origins it has not seen. At each origin the model is fitted to the series up to that origin
and forecasts the next ``horizon`` steps, and the draws are stored so that any score can be computed afterwards. The
origins are expanding: the training window always starts at the first value, so the forecast at an origin uses every
earlier value and none after it.

The package returns draws and does not score them. A scoring rule such as the continuous ranked probability score is
computed from the array by the forecasting library, and the layout is chosen for that: ``(origins, draws, series,
horizon)``, or ``(origins, draws, horizon)`` for one series.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd


def expanding_origins(length: int, first: int, horizon: int, step: int = 1) -> list[int]:
    """Positions at which to refit, from ``first`` while a full horizon of later values remains.

    An origin ``t`` means the model is fitted to ``series.iloc[:t]`` and forecasts ``series.iloc[t : t + horizon]``.

    Args:
        length: Number of values of the series.
        first: Size of the first training window, at least one.
        horizon: Number of steps ahead of each forecast, at least one.
        step: Distance between consecutive origins, at least one.

    Returns:
        The origins in increasing order, which is empty when the series is too short.

    Raises:
        ValueError: If ``first``, ``horizon`` or ``step`` is below one.

    Examples:
        >>> expanding_origins(10, first=4, horizon=3, step=2)
        [4, 6]
    """
    if first < 1 or horizon < 1 or step < 1:
        raise ValueError("the first window, the horizon and the step must be at least one")
    return list(range(first, length - horizon + 1, step))


def origin_path(folder: Path, origin: int) -> Path:
    """File in which the fit of one origin is stored, so that a repeated run reads it instead of sampling.

    Args:
        folder: Folder of the stored fits.
        origin: The origin, as given by :func:`expanding_origins`.

    Returns:
        The path ``<folder>/origin-<origin>.nc``.
    """
    return folder / f"origin-{origin}.nc"


def rolling_draws(
    series: pd.Series,
    origins: list[int],
    horizon: int,
    forecaster: Callable[[pd.Series, int, int], np.ndarray],
) -> np.ndarray:
    """Forecast draws at every origin from the values before it.

    The forecaster is called as ``forecaster(history, horizon, origin)`` with ``history = series.iloc[:origin]`` and
    nothing after it, so a forecaster cannot read the future by mistake.

    Args:
        series: The series.
        origins: Positions at which to forecast, each leaving a full horizon of later values.
        horizon: Number of steps ahead.
        forecaster: Function returning the draws of one origin, of shape ``(draws, horizon)`` or
            ``(draws, series, horizon)``, with the same number of draws at every origin.

    Returns:
        The draws stacked on a new first axis of origins.

    Raises:
        ValueError: If there are no origins, an origin is outside the series, or the forecaster returns draws of a
            wrong shape or a different shape at different origins.
    """
    if not origins:
        raise ValueError("there are no origins to forecast from")
    if min(origins) < 1 or max(origins) + horizon > len(series):
        raise ValueError("every origin needs a history and a full horizon after it")
    parts = []
    for origin in origins:
        draws = np.asarray(forecaster(series.iloc[:origin], horizon, origin), dtype=float)
        if draws.ndim not in (2, 3) or draws.shape[-1] != horizon:
            raise ValueError(f"the forecaster returned draws of shape {draws.shape}, not (..., {horizon})")
        if parts and draws.shape != parts[0].shape:
            raise ValueError("the forecaster returned a different number of draws at different origins")
        parts.append(draws)
    return np.stack(parts)


def outcomes(series: pd.Series, origins: list[int], horizon: int) -> np.ndarray:
    """Values that the forecasts of each origin are scored against.

    Args:
        series: The series.
        origins: Positions at which the forecasts were made.
        horizon: Number of steps ahead.

    Returns:
        An array of shape ``(origins, horizon)`` with ``series.iloc[origin : origin + horizon]`` in each row.
    """
    values = series.to_numpy(dtype=float)
    return np.stack([values[origin : origin + horizon] for origin in origins])
