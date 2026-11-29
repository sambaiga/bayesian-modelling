"""Checks of a probabilistic forecast, after the calibration chapter of Book 2: reliability, coverage and skill.

The unit of every comparison is the season, because the six regions of a season share one ocean and are not
independent trials. Each function takes the scores of the leave-one-season-out run and uses nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def by_season(scores: pd.DataFrame, column: str) -> pd.DataFrame:
    """Average a score over the regions of each season, one column for each method.

    Args:
        scores: The output of ``leave_one_season_out`` with a ``method`` and a ``season`` column.
        column: The score to average.

    Returns:
        A frame indexed by season with one column for each method.
    """
    return scores.groupby(["season", "method"])[column].mean().unstack("method")


def bootstrap_skill(
    score: np.ndarray, reference: np.ndarray, seed: int = 0, draws: int = 10000, level: float = 0.9
) -> tuple[float, float, float]:
    """Skill ``1 - mean(score) / mean(reference)`` with a bootstrap interval over seasons.

    Args:
        score: The score of the forecast in each season.
        reference: The score of the reference in the same seasons.
        seed: Seed of the resampling.
        draws: Number of bootstrap samples.
        level: Coverage of the interval.

    Returns:
        The skill, and the lower and upper end of the interval.

    Raises:
        ValueError: If the arrays differ in length or are empty.
    """
    score, reference = np.asarray(score, dtype=float), np.asarray(reference, dtype=float)
    if score.shape != reference.shape or score.size == 0:
        raise ValueError("the scores must be non-empty and of the same length")
    picks = np.random.default_rng(seed).integers(0, score.size, size=(draws, score.size))
    boot = 1.0 - score[picks].mean(axis=1) / reference[picks].mean(axis=1)
    margin = (1.0 - level) / 2.0
    return 1.0 - score.mean() / reference.mean(), float(np.quantile(boot, margin)), float(np.quantile(boot, 1 - margin))


def brier_decomposition(probability: np.ndarray, event: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    """Reliability, resolution and uncertainty of the Brier score for forecasts grouped in bins of the probability.

    The score equals ``reliability - resolution + uncertainty`` up to the spread of the probabilities inside a bin
    (Murphy, 1973).

    Args:
        probability: Forecast probabilities.
        event: Outcomes, 0 or 1.
        edges: Increasing edges of the bins, the last one above every probability.

    Returns:
        ``brier`` (exact), ``reliability``, ``resolution``, ``uncertainty`` and ``rate`` of the event.
    """
    probability, event = np.asarray(probability, dtype=float), np.asarray(event, dtype=float)
    rate = float(event.mean())
    which = np.digitize(probability, edges) - 1
    reliability = resolution = 0.0
    for index in range(len(edges) - 1):
        members = which == index
        if members.any():
            reliability += members.sum() * (probability[members].mean() - event[members].mean()) ** 2
            resolution += members.sum() * (event[members].mean() - rate) ** 2
    return {
        "brier": float(np.mean((probability - event) ** 2)),
        "reliability": reliability / probability.size,
        "resolution": resolution / probability.size,
        "uncertainty": rate * (1.0 - rate),
        "rate": rate,
    }


def reliability_points(probability: np.ndarray, event: np.ndarray, edges: np.ndarray) -> pd.DataFrame:
    """Mean forecast probability and observed frequency in each bin, for a reliability diagram.

    Args:
        probability: Forecast probabilities.
        event: Outcomes, 0 or 1.
        edges: Increasing edges of the bins.

    Returns:
        Rows with ``forecast``, ``observed`` and ``count`` for the bins that hold forecasts.
    """
    probability, event = np.asarray(probability, dtype=float), np.asarray(event, dtype=float)
    which = np.digitize(probability, edges) - 1
    rows = [
        {
            "forecast": probability[which == group].mean(),
            "observed": event[which == group].mean(),
            "count": int((which == group).sum()),
        }
        for group in range(len(edges) - 1)
        if (which == group).any()
    ]
    return pd.DataFrame(rows).reindex(columns=["forecast", "observed", "count"])


def pit_histogram(pit: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Share of the probability integral transform in each of ``bins`` equal intervals; 1 / bins is calibrated.

    Args:
        pit: Values of the transform between 0 and 1.
        bins: Number of intervals.

    Returns:
        Rows with the ``centre`` of each interval and its ``share``.
    """
    counts, edges = np.histogram(np.clip(np.asarray(pit, dtype=float), 0.0, 1.0), bins=bins, range=(0.0, 1.0))
    return pd.DataFrame({"centre": (edges[:-1] + edges[1:]) / 2.0, "share": counts / counts.sum()})


def coverage(scores: pd.DataFrame, level: float = 0.9) -> float:
    """Share of the observed totals that fall inside the central interval of their forecast.

    Args:
        scores: Rows with ``observed``, ``lower`` and ``upper``.
        level: The nominal coverage, used only to name the check in the caller.

    Returns:
        The observed coverage between 0 and 1.
    """
    del level
    return float(((scores["observed"] >= scores["lower"]) & (scores["observed"] <= scores["upper"])).mean())


def strong_dipole(index: pd.Series, quantile: float = 2 / 3) -> pd.Series:
    """Whether each season has a strong dipole, judged by the training seasons of its own fold.

    A season is strong when the absolute index is at or above the ``quantile`` of the absolute index of all the other
    seasons, so that the held-out season does not set its own threshold.

    Args:
        index: The pre-season dipole index, indexed by season.
        quantile: The quantile of the absolute index that separates a strong dipole.

    Returns:
        A boolean for each season.
    """
    magnitude = index.abs()
    return pd.Series(
        [bool(magnitude[season] >= magnitude.drop(season).quantile(quantile)) for season in index.index],
        index=index.index,
    )


def switch(model: pd.Series, reference: pd.Series, strong: pd.Series) -> pd.Series:
    """The score of a forecaster that uses the model in strong seasons and the reference otherwise.

    Args:
        model: Score of the model in each season.
        reference: Score of the reference in each season.
        strong: Whether each season has a strong dipole.

    Returns:
        The score of the switching forecaster in each season.
    """
    return model.where(strong.reindex(model.index), reference)
