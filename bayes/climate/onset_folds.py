"""Leave-one-season-out forecasts of the onset: fit without a season, forecast its six regions together.

A forecast is tested on a season that the model has not seen. For each season the censored Weibull regression with a
shared season effect is fitted to the other seasons, the index is standardised with the training seasons only, and the
regions of the held-out season are forecast together, so that they share one season effect as they do in the record.
Only the forecast draws and the diagnostics of a fold are kept, in a small file, so that a repeat run reads them and
the 44 fits do not fill the disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pymc as pm

from bayes.climate import onset_model as om
from bayes.regression import hierarchical as hier

FIT = {"draws": 1000, "tune": 1000, "chains": 4, "target_accept": 0.95}


class Forecasts(NamedTuple):
    """Forecasts of every held-out region-season.

    Attributes:
        frame: One row for each region-season with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        draws: Draws of the onset in days elapsed, shape ``(rows, draws)``, in the order of ``frame``.
        diagnostics: One row for each fold with ``season``, ``divergences``, ``r_hat`` and ``ess_bulk``.
    """

    frame: pd.DataFrame
    draws: np.ndarray
    diagnostics: pd.DataFrame


def split(table: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training rows and the held-out rows of one season, the held-out rows ordered by region.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        season: The season to hold out.

    Returns:
        The rows of every other season and the rows of the held-out season.

    Raises:
        ValueError: If the season is not in the table.
    """
    held_out = table[table["season"] == season].sort_values("region").reset_index(drop=True)
    if held_out.empty:
        raise ValueError(f"season {season} is not in the table")
    return table[table["season"] != season], held_out


def fit_fold(
    table: pd.DataFrame, season: int, settings: dict[str, Any], seed: int, forecast_draws: int = 1000
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit the model without one season and forecast the season.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        season: The season to hold out.
        settings: ``draws``, ``tune``, ``chains`` and ``target_accept`` of the sampler.
        seed: Seed of the sampler and of the forecast.
        forecast_draws: Number of forecast draws for each region.

    Returns:
        The forecast draws of the held-out regions, shape ``(forecast_draws, regions)`` in days elapsed and in the
        order of the held-out rows by region, and the diagnostics ``divergences``, ``r_hat`` and ``ess_bulk``.
    """
    train, held_out = split(table, season)
    data = om.prepare(train, held_out)
    model = om.onset_model(data, "partial", om.PRIORS["Physical"], shared_season=True)
    with model:
        idata = pm.sample(
            draws=settings["draws"],
            tune=settings["tune"],
            chains=settings["chains"],
            cores=min(settings["chains"], 2),
            target_accept=settings["target_accept"],
            random_seed=seed,
            progressbar=False,
        )
    report = hier.convergence(idata)
    forecast = om.predictive(idata, data["test_region"], data["test_x"], np.random.default_rng(seed), forecast_draws)
    return forecast, {key: float(report[key]) for key in ("divergences", "r_hat", "ess_bulk")}


def leave_one_season_out(
    table: pd.DataFrame,
    folder: Path,
    settings: dict[str, Any] | None = None,
    seed: int = 2026,
    forecast_draws: int = 1000,
    seasons: list[int] | None = None,
) -> Forecasts:
    """Forecast every season from a model fitted to the others, reading the folds that were run before.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        folder: Where the forecast of each fold is stored, one small file for each season.
        settings: Sampler settings, ``FIT`` by default.
        seed: Base seed; the fold of a season uses the seed plus the season.
        forecast_draws: Number of forecast draws for each region.
        seasons: Seasons to hold out in turn, every season of the table by default.

    Returns:
        The forecasts of all held-out region-seasons and the diagnostics of the folds.

    Raises:
        ValueError: If a stored fold does not match the number of draws asked for.
    """
    settings = FIT if settings is None else settings
    folder.mkdir(parents=True, exist_ok=True)
    held = sorted(table["season"].unique()) if seasons is None else sorted(seasons)
    frames, blocks, diagnostics = [], [], []
    for season in held:
        path = folder / f"forecast-{season}.npz"
        _, rows = split(table, season)
        if path.exists():
            stored = np.load(path)
            forecast, report = (
                stored["forecast"],
                dict(zip(("divergences", "r_hat", "ess_bulk"), stored["report"], strict=True)),
            )
            if forecast.shape != (forecast_draws, len(rows)):
                raise ValueError(
                    f"the stored fold of {season} has shape {forecast.shape}, not {(forecast_draws, len(rows))}"
                )
        else:
            forecast, report = fit_fold(table, season, settings, seed + int(season), forecast_draws)
            np.savez(path, forecast=forecast.astype(np.float32), report=np.array(list(report.values())))
        frames.append(rows)
        blocks.append(forecast.T.astype(float))
        diagnostics.append({"season": season, **report})
    return Forecasts(pd.concat(frames, ignore_index=True), np.vstack(blocks), pd.DataFrame(diagnostics))
