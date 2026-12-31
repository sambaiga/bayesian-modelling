"""References that a model of the end of life has to beat: the proven life and a straight line through the recent loss.

A cell that is still running at the stop is known to last longer than the stop. A rating at the stop therefore never
exceeds the real life and needs no model, and any rating below it throws away cycles that the test has already proved.
The loss of a cell near its end of life is also close to linear in the cycle, so a straight line through the last
``window`` cycles before the stop, extended to the end-of-life loss, is the simplest forecast that uses a measurement.
Its interval comes from the uncertainty of the fitted line, widened for the correlation of successive residuals: with a
lag-one correlation ``r`` the ``n`` residuals carry the information of ``n * (1 - r) / (1 + r)`` independent ones
(the usual effective sample size of an autocorrelated series).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def proven_life(table: pd.DataFrame, stop: float) -> pd.DataFrame:
    """The proven life of each running cell, which is the stop itself, as a single draw per cell.

    Args:
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.

    Returns:
        A frame with one column for each running cell and one row holding ``stop``; empty of columns when no cell runs.
    """
    running = table.loc[table["eol"] > stop, "cell"].tolist()
    return pd.DataFrame({cell: [float(stop)] for cell in running})


def effective_size(residual: np.ndarray) -> tuple[float, float]:
    """Number of independent observations that autocorrelated residuals are worth, and their lag-one correlation.

    Args:
        residual: Residuals of a fit, in order.

    Returns:
        ``n * (1 - r) / (1 + r)`` bounded to the interval from 2 to ``n``, and ``r`` bounded to [0, 0.99], since a
        negative correlation does not shrink the interval.
    """
    residual = np.asarray(residual, float)
    n = residual.size
    centred = residual - residual.mean()
    denominator = float((centred**2).sum())
    r = 0.0 if denominator == 0.0 else float((centred[1:] * centred[:-1]).sum() / denominator)
    r = min(max(r, 0.0), 0.99)
    return float(min(max(n * (1.0 - r) / (1.0 + r), 2.0), n)), r


def line_draws(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    stop: float,
    window: int = 100,
    draws: int = 4000,
    seed: int = 0,
    loss: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draws of the end of life of each running cell from a straight line through its last ``window`` cycles.

    The loss is regressed on the cycle, centred at the stop so that the intercept is the fitted loss at the stop. The
    line and its covariance, scaled by ``n / n_eff`` for autocorrelated residuals, give normal draws of the intercept
    and the slope, and each draw crosses ``loss`` at ``stop + (loss - intercept) / slope``. A draw with a slope that is
    not positive never crosses, and a draw that crosses at or before the stop contradicts the cell being in service, so
    both are dropped and their share is reported.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` in percent for every cell, at every cycle.
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.
        window: Number of cycles before the stop that the line uses.
        draws: Number of draws for each cell.
        seed: Seed of the generator.
        loss: The loss in points of state of health that defines the end of life.

    Returns:
        The draws, one column for each running cell and padded with ``NaN``, and a frame with ``cell`` and ``dropped``.

    Raises:
        ValueError: If ``window`` is smaller than 5.
    """
    if window < 5:
        raise ValueError("the window needs at least five cycles")
    generator = np.random.default_rng(seed)
    columns, dropped = {}, []
    for cell in table.loc[table["eol"] > stop, "cell"]:
        rows = frame[(frame["cell"] == cell) & (frame["cycle"] <= stop) & (frame["cycle"] > stop - window)]
        x = rows["cycle"].to_numpy(float) - stop
        y = 100.0 - rows["soh"].to_numpy(float)
        design = np.column_stack([np.ones_like(x), x])
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        residual = y - design @ coefficients
        n_eff, _ = effective_size(residual)
        variance = float(residual @ residual) / max(x.size - 2, 1)
        covariance = variance * np.linalg.inv(design.T @ design) * (x.size / n_eff)
        sample = generator.multivariate_normal(coefficients, covariance, size=draws)
        intercept, slope = sample[:, 0], sample[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = np.where(slope > 0, stop + (loss - intercept) / slope, np.nan)
        kept = crossing[np.isfinite(crossing) & (crossing > stop)]
        dropped.append({"cell": cell, "dropped": 1.0 - kept.size / draws})
        columns[cell] = kept
    longest = max((len(values) for values in columns.values()), default=0)
    padded = {cell: np.pad(v, (0, longest - len(v)), constant_values=np.nan) for cell, v in columns.items()}
    return pd.DataFrame(padded), pd.DataFrame(dropped).reindex(columns=["cell", "dropped"])


def slope_ratio(frame: pd.DataFrame, table: pd.DataFrame, stop: float, window: int = 100) -> pd.DataFrame:
    """Slope of the loss in the last ``window`` cycles before the end of life divided by the slope before the stop.

    A ratio above one means that the cell declined faster near its end of life than when the test stopped, which is the
    knee that a path fitted to the early life cannot see.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` for every cell, at every cycle.
        table: The output of :func:`application.battery.survival.end_of_life`.
        stop: The cycle at which the test stops.
        window: Number of cycles of each slope.

    Returns:
        One row for each running cell with ``cell``, ``early`` and ``late`` slopes in points per cycle, and ``ratio``.
    """
    rows = []
    for cell, eol in table.loc[table["eol"] > stop, ["cell", "eol"]].itertuples(index=False):
        g = frame[frame["cell"] == cell]
        slopes = []
        for end in (stop, eol):
            part = g[(g["cycle"] <= end) & (g["cycle"] > end - window)]
            slopes.append(float(np.polyfit(part["cycle"], 100.0 - part["soh"], 1)[0]))
        rows.append({"cell": cell, "early": slopes[0], "late": slopes[1], "ratio": slopes[1] / slopes[0]})
    return pd.DataFrame(rows, columns=["cell", "early", "late", "ratio"])  # ty: ignore[invalid-argument-type]


def fitted_lines(
    frame: pd.DataFrame, cell: str, stops: tuple[float, ...], window: int = 100, loss: float = 20.0
) -> pd.DataFrame:
    """The straight line of one cell at each stop: the loss it has reached, its slope and the cycle at which it crosses.

    Args:
        frame: Rows with ``cell``, ``cycle`` and ``soh`` in percent for every cell, at every cycle.
        cell: The cell.
        stops: The cycles at which the line is fitted to the last ``window`` cycles.
        window: Number of cycles before a stop that the line uses.
        loss: The loss in points of state of health that defines the end of life.

    Returns:
        One row for each stop with ``stop``, ``loss0`` (the fitted loss at the stop), ``slope`` (points per cycle) and
        ``crossing`` (``inf`` when the slope is not positive).
    """
    rows = []
    for stop in stops:
        part = frame[(frame["cell"] == cell) & (frame["cycle"] <= stop) & (frame["cycle"] > stop - window)]
        slope, intercept = np.polyfit(part["cycle"].to_numpy(float) - stop, 100.0 - part["soh"].to_numpy(float), 1)
        crossing = stop + (loss - intercept) / slope if slope > 0 else np.inf
        rows.append(
            {"stop": float(stop), "loss0": float(intercept), "slope": float(slope), "crossing": float(crossing)}
        )
    return pd.DataFrame(rows)
