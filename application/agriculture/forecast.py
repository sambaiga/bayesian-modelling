"""Leave-one-season-out evaluation of the seasonal rainfall forecasts, and the climatology that they must beat.

A whole season is held out at once, for every region, because the regions of one season share the same ocean and are
not independent. Every transformation is fitted on the training seasons of the fold. The forecasts are returned as draws
of the full predictive distribution, with the probability of a season in the lower tercile, so that the caller scores
them with the continuous ranked probability score and the Brier score (Gneiting and Raftery, 2007); the library holds no
scoring rule, because the forecasting library provides them. The recipe for the score of each forecast is in
:func:`leave_one_season_out`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from application.agriculture import model as climate_model


def climatology(counts: np.ndarray, generator: np.random.Generator, draws: int = 1000) -> np.ndarray:
    """Predictive draws of a forecast that knows only the training totals of the region, in standardised units.

    The predictive distribution of a normal sample with unknown mean and variance is a Student distribution with
    ``count - 1`` degrees of freedom and scale ``sqrt(1 + 1 / count)``, which is what a forecaster with no index offers.

    Args:
        counts: Number of training seasons of the region of each forecast, at least two.
        generator: Source of the random draws.
        draws: Number of draws.

    Returns:
        An array of shape ``(draws, len(counts))``.

    Raises:
        ValueError: If a count is below two, so that the distribution has no degrees of freedom.
    """
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 2):
        raise ValueError("a climatology needs at least two training seasons")
    return generator.standard_t(counts - 1.0, size=(draws, counts.size)) * np.sqrt(1.0 + 1.0 / counts)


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
    methods: dict[str, tuple | None],
    seed: int = 0,
    config: dict | None = None,
    only: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[int, str], np.ndarray]]:
    """Forecast every season from the others with each method, keeping the draws.

    Args:
        frame: Rows with ``region``, ``season``, ``total`` and ``dmi``, for the complete seasons.
        methods: Name of each method mapped to ``(pooling, prior)`` or ``(pooling, prior, shared_season)``, or to
            ``None`` for climatology.
        seed: Seed of the samplers and of the predictive draws.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.
        only: Names of the methods to run; the others are skipped but keep their place in the order, so that a method
            gives the same forecasts whether it is run alone or with the rest.

    Returns:
        Three values. First, one row for each season, region and method with ``probability`` (of the lower tercile),
        ``event``, ``median``, the central 90% interval (``lower`` and ``upper``), the probability integral transform
        ``pit`` and the standardised ``observed`` total. Second, one row for each fit with its ``divergences``. Third,
        the predictive draws of each season and method, keyed by ``(season, method)``, as an array of shape
        ``(draws, regions)`` in the row order of the first value. The stream of random draws of a fold depends only on
        the seed, the season and the position of the method, so a method gives the same forecasts whichever other
        methods are run with it. A score such as the continuous ranked probability score is computed from the draws by
        the caller, and the column ``crps`` that :func:`application.agriculture.checks.skill_table` reads is added to
        the first value in that way.
    """
    config = config or {"draws": 500, "tune": 500, "chains": 4}
    rows, fits, kept = [], [], {}
    for season in sorted(frame["season"].unique()):
        train, test = frame[frame["season"] != season], frame[frame["season"] == season]
        data = climate_model.prepare(train, test)
        region, truth, cutoff = data["test_region"], data["test_y"], data["cutoff"]
        counts = train.groupby("region").size().reindex(data["regions"]).to_numpy()
        for position, (name, setting) in enumerate(methods.items()):
            if only is not None and name not in only:
                continue
            generator = np.random.default_rng([seed, int(season), position])  # one stream for each fold and method
            if setting is None:
                draws = climatology(counts[region], generator)
            else:
                idata, divergences = climate_model.sample(
                    climate_model.slope_model(data, *setting), seed + int(season), **config
                )
                fits.append({"season": season, "method": name, "divergences": divergences})
                draws = climate_model.predictive(idata, region, data["test_x"], generator)
            kept[(int(season), name)] = draws
            rows.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "region": test["region"].to_numpy(),
                        "method": name,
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
    fitted = pd.DataFrame(fits).reindex(columns=["season", "method", "divergences"])
    return pd.concat(rows, ignore_index=True), fitted, kept
