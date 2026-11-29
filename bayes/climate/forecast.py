"""Leave-one-season-out evaluation of the seasonal rainfall forecasts, and the climatology that they must beat.

A whole season is held out at once, for every region, because the regions of one season share the same ocean and are
not independent. Every transformation is fitted on the training seasons of the fold. The forecasts are scored with the
continuous ranked probability score of the full predictive distribution and with the Brier score of the probability of
a season in the lower tercile (Gneiting and Raftery, 2007), both as means over the held-out forecasts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bayes.climate import model as climate_model


def crps(draws: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score of predictive draws, ``E|X - y| - E|X - X'| / 2``, one value per column.

    Args:
        draws: Array of shape ``(draws, forecasts)``.
        observed: The outcome of each forecast.

    Returns:
        The score of each forecast; it is zero for a forecast that puts all its mass on the outcome.
    """
    draws = np.sort(np.asarray(draws, dtype=float), axis=0)
    count = draws.shape[0]
    first = np.abs(draws - np.asarray(observed, dtype=float)[None, :]).mean(axis=0)
    weights = 2.0 * np.arange(1, count + 1) - count - 1.0  # the mean absolute difference from the sorted draws
    second = (weights[:, None] * draws).sum(axis=0) / count**2
    return first - second


def climatology(count: int, size: int, generator: np.random.Generator, draws: int = 1000) -> np.ndarray:
    """Predictive draws of a forecast that knows only the training totals of the region, in standardised units.

    The predictive distribution of a normal sample with unknown mean and variance is a Student distribution with
    ``count - 1`` degrees of freedom and scale ``sqrt(1 + 1 / count)``, which is what a forecaster with no index offers.

    Args:
        count: Number of training seasons of the region.
        size: Number of forecasts.
        generator: Source of the random draws.
        draws: Number of draws.

    Returns:
        An array of shape ``(draws, size)``.
    """
    return generator.standard_t(count - 1, size=(draws, size)) * np.sqrt(1.0 + 1.0 / count)


def brier(probability: np.ndarray, event: np.ndarray) -> float:
    """Mean squared difference between a probability and the 0 or 1 outcome.

    Args:
        probability: Forecast probability of the event.
        event: Whether the event occurred.

    Returns:
        The Brier score, 0 for a perfect forecast and 1 for a confident wrong one.
    """
    return float(np.mean((np.asarray(probability, dtype=float) - np.asarray(event, dtype=float)) ** 2))


def skill(score: float, reference: float) -> float:
    """Skill of a score against a reference score, ``1 - score / reference``; positive is better than the reference.

    Args:
        score: The score of the forecast.
        reference: The score of the reference forecast, which must be positive.

    Returns:
        The skill score.

    Raises:
        ValueError: If the reference is not positive.
    """
    if reference <= 0:
        raise ValueError("the reference score must be positive")
    return 1.0 - score / reference


def leave_one_season_out(
    frame: pd.DataFrame,
    methods: dict[str, tuple[str, tuple[float, float]] | None],
    seed: int = 0,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every season from the others with each method and score the forecasts.

    Args:
        frame: Rows with ``region``, ``season``, ``total`` and ``dmi``, for the complete seasons.
        methods: Name of each method mapped to ``(pooling, prior)``, or to ``None`` for climatology.
        seed: Seed of the samplers and of the predictive draws.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.

    Returns:
        One row for each season, region and method with ``crps``, ``probability`` (of the lower tercile), ``event``,
        ``median``, the central 90% interval (``lower`` and ``upper``), the probability integral transform ``pit`` and
        the standardised ``observed`` total, and one row for each fit with its ``divergences``. The stream of random
        draws of a fold depends only on the seed, the season and the position of the method, so a method gives the same
        forecasts whichever other methods are run with it.
    """
    config = config or {"draws": 500, "tune": 500, "chains": 4}
    rows, fits = [], []
    for season in sorted(frame["season"].unique()):
        train, test = frame[frame["season"] != season], frame[frame["season"] == season]
        data = climate_model.prepare(train, test)
        region, truth, cutoff = data["test_region"], data["test_y"], data["cutoff"]
        counts = train.groupby("region").size().reindex(data["regions"]).to_numpy()
        for position, (name, setting) in enumerate(methods.items()):
            generator = np.random.default_rng([seed, int(season), position])  # one stream for each fold and method
            if setting is None:
                draws = np.column_stack([climatology(int(counts[r]), 1, generator)[:, 0] for r in region])
            else:
                idata, divergences = climate_model.sample(
                    climate_model.slope_model(data, *setting), seed + int(season), **config
                )
                fits.append({"season": season, "method": name, "divergences": divergences})
                draws = climate_model.predictive(idata, region, data["test_x"], generator)
            rows.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "region": test["region"].to_numpy(),
                        "method": name,
                        "crps": crps(draws, truth),
                        "probability": (draws < cutoff[region][None, :]).mean(axis=0),
                        "event": (truth < cutoff[region]).astype(float),
                        "median": np.median(draws, axis=0),
                        "lower": np.quantile(draws, 0.05, axis=0),
                        "upper": np.quantile(draws, 0.95, axis=0),
                        "pit": (draws <= truth[None, :]).mean(axis=0),
                        "observed": truth,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fits).reindex(columns=["season", "method", "divergences"])


def cached_run(
    folder: Path,
    frame: pd.DataFrame,
    methods: dict[str, tuple[str, tuple[float, float]] | None],
    seed: int = 0,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The output of :func:`leave_one_season_out`, read from a folder when it was run before and stored when not.

    Args:
        folder: Folder that holds ``scores.csv`` and ``fits.csv``.
        frame: Rows with ``region``, ``season``, ``total`` and ``dmi``.
        methods: Name of each method mapped to ``(pooling, prior)``, or to ``None`` for climatology.
        seed: Seed of the samplers and of the predictive draws.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.

    Returns:
        The scores and the fits, as in :func:`leave_one_season_out`.
    """
    scores_path, fits_path = folder / "scores.csv", folder / "fits.csv"
    if scores_path.exists() and fits_path.exists():
        return pd.read_csv(scores_path), pd.read_csv(fits_path)
    scores, fits = leave_one_season_out(frame, methods, seed, config)
    folder.mkdir(parents=True, exist_ok=True)
    scores.to_csv(scores_path, index=False)
    fits.to_csv(fits_path, index=False)
    return scores, fits
