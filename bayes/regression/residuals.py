"""Residuals of a fitted curve: their autocorrelation, which shows how far the observations are from independent."""

from __future__ import annotations

import numpy as np
import pandas as pd


def autocorrelation(values: np.ndarray, lags: int) -> np.ndarray:
    """Sample autocorrelation of a series at lags 1 to ``lags``.

    The estimator is the usual one: the covariance at each lag over the variance, with the mean removed and the
    covariance summed over the pairs that exist and divided by the length of the series.

    Args:
        values: A series ordered in time.
        lags: Largest lag to compute.

    Returns:
        The autocorrelations at lags 1 to ``lags``.

    Raises:
        ValueError: If the series is shorter than ``lags + 1``, has no variance, or ``lags`` is not positive.
    """
    series = np.asarray(values, dtype=float)
    if lags < 1 or series.size <= lags:
        raise ValueError("lags must be positive and shorter than the series")
    centred = series - series.mean()
    variance = float(np.sum(centred**2))
    if variance == 0.0:
        raise ValueError("the series has no variance")
    return np.array([np.sum(centred[lag:] * centred[:-lag]) / variance for lag in range(1, lags + 1)])


def by_cell(
    frame: pd.DataFrame, lags: int, cell: str = "cell", order: str = "cycle", value: str = "residual"
) -> pd.DataFrame:
    """Autocorrelation of the residuals of each cell, in the order of its cycles.

    Args:
        frame: Rows with the cell, the order column and the residual.
        lags: Largest lag to compute.
        cell: Name of the cell column.
        order: Column that orders the rows within a cell.
        value: Name of the residual column.

    Returns:
        One row for each cell and lag with ``cell``, ``lag``, ``acf`` and ``n``, the length of the series.
    """
    rows: list[dict[str, float | int | str]] = []
    for name, part in frame.sort_values(order).groupby(cell, sort=True):
        acf = autocorrelation(part[value].to_numpy(), lags)
        rows.extend(
            {"cell": name, "lag": lag, "acf": float(value_), "n": len(part)}
            for lag, value_ in enumerate(acf, 1)  # ty: ignore[invalid-argument-type]
        )
    return pd.DataFrame(rows)
