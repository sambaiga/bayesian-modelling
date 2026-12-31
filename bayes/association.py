"""Association of the onset day with a predictor, by measures that rest on different assumptions.

The Pearson correlation sees linear association and is sensitive to the skew of the onset days. The Spearman and
Kendall rank correlations depend only on the order of the values, and they can use a censored season, whose onset is
known to lie beyond the window, by ranking it above every observed onset. The distance correlation detects any form of
dependence, so its excess over the absolute Pearson correlation shows how much a linear summary misses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CENSORED_ABOVE = 1.0  # a censored onset is placed this many days beyond the largest possible observed onset


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """The distance correlation of two samples, from the double-centred distance matrices (the V-statistic).

    It is zero for independent variables in the limit and one for a linear relation. For a finite sample it is biased
    upwards, by about ``1 / sqrt(n)`` for independent samples, so the value is read next to the Pearson correlation of
    the same sample and not against zero.

    Args:
        x: First sample.
        y: Second sample, of the same length.

    Returns:
        The distance correlation, between 0 and 1.

    Raises:
        ValueError: If the samples differ in length or have fewer than three points.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be one-dimensional and of the same length")
    if x.size < 3:
        raise ValueError("at least three points are needed")

    def centred(values: np.ndarray) -> np.ndarray:
        distance = np.abs(values[:, None] - values[None, :])
        return distance - distance.mean(axis=0) - distance.mean(axis=1)[:, None] + distance.mean()

    centred_x, centred_y = centred(x), centred(y)
    covariance = (centred_x * centred_y).mean()
    scale = np.sqrt((centred_x * centred_x).mean() * (centred_y * centred_y).mean())
    return float(np.sqrt(covariance / scale)) if scale > 0 and covariance > 0 else 0.0


def association(table: pd.DataFrame, predictor: str = "dmi", window: int = 92) -> pd.DataFrame:
    """Four measures of association between the onset day and a predictor, for each region.

    Each region is measured twice: on the seasons with a confirmed onset, and on all its seasons with a censored season
    placed above every observed onset, which is the only information that its censoring gives about its order.

    Args:
        table: Rows with ``region``, ``time``, ``event`` and the predictor column, one for each region and season.
        predictor: Name of the predictor column.
        window: Length of the search window in days.

    Returns:
        One row for each region and sample with ``region``, ``sample`` (``confirmed`` or ``all``), ``n``, ``pearson``,
        ``spearman``, ``kendall``, ``distance`` and ``gap``, the distance correlation less the absolute Pearson
        correlation.
    """
    rows = []
    for region, group in table.groupby("region"):
        samples = {
            "confirmed": (group[group["event"]][predictor], group[group["event"]]["time"]),
            "all": (group[predictor], group["time"].where(group["event"], window + CENSORED_ABOVE)),
        }
        for name, (x, y) in samples.items():
            x, y = x.to_numpy(float), y.to_numpy(float)
            pearson = float(stats.pearsonr(x, y)[0])
            distance = distance_correlation(x, y)
            rows.append(
                {
                    "region": region,
                    "sample": name,
                    "n": int(x.size),
                    "pearson": pearson,
                    "spearman": float(stats.spearmanr(x, y)[0]),
                    "kendall": float(stats.kendalltau(x, y)[0]),
                    "distance": distance,
                    "gap": distance - abs(pearson),
                }
            )
    return pd.DataFrame(rows)
