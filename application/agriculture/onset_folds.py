"""Leave-one-season-out forecasts of the onset: fit without a season, forecast its six regions together.

A forecast is tested on a season that the model has not seen. For each season the censored Weibull regression with a
shared season effect is fitted to the other seasons, the index is standardised with the training seasons only, and the
regions of the held-out season are forecast together, so that they share one season effect as they do in the record.
Only the forecast draws and the diagnostics of a fold are kept, in a small file, so that a repeat run reads them and
the 44 fits do not fill the disk.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from application.agriculture import onset_model as om
from bayes import workflow

FIT = {"draws": 1000, "tune": 1000, "chains": 4, "target_accept": 0.95}
REFIT_TARGET_ACCEPT = 0.99  # a fold that fails is refitted with smaller steps
REPORT_KEYS = ("divergences", "r_hat", "ess_bulk", "bfmi_min")
LIMITS = {
    "r_hat": 1.01,
    "ess_bulk": 400.0,
    "bfmi_min": 0.3,
}  # a fold passes when it stays inside these and has no divergence


class Forecasts(NamedTuple):
    """Forecasts of every held-out region-season.

    Attributes:
        frame: One row for each region-season with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        draws: Draws of the onset in days elapsed, shape ``(rows, draws)``, in the order of ``frame``.
        diagnostics: One row for each fold with ``season``, ``divergences``, ``r_hat``, ``ess_bulk`` and ``bfmi_min``
            (``NaN`` for a fold that was stored before the energy check was kept).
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
        order of the held-out rows by region, and the diagnostics ``divergences``, ``r_hat``, ``ess_bulk`` and
        ``bfmi_min``.
    """
    train, held_out = split(table, season)
    data = om.prepare(train, held_out)
    model = om.onset_model(data, "partial", om.PRIORS["Physical"], shared_season=True)
    idata = workflow.fit(
        model,
        seed,
        settings["draws"],
        settings["tune"],
        settings["chains"],
        target_accept=settings["target_accept"],
    )
    report = workflow.convergence(idata)
    forecast = om.predictive(idata, data["test_region"], data["test_x"], np.random.default_rng(seed), forecast_draws)
    return forecast, {key: float(report[key]) for key in REPORT_KEYS}


def failed(report: dict[str, float]) -> bool:
    """Whether a fold fails the diagnostics and so must not be scored.

    Args:
        report: The ``divergences``, ``r_hat``, ``ess_bulk`` and ``bfmi_min`` of a fold; a missing or ``NaN`` value
            is not held against the fold.

    Returns:
        ``True`` if there is a divergent transition, or R-hat is above ``1.01``, the bulk effective sample size is below
        400, or the E-BFMI is below 0.3.
    """
    value = {key: report.get(key, math.nan) for key in REPORT_KEYS}
    return bool(
        value["divergences"] > 0
        or value["r_hat"] > LIMITS["r_hat"]
        or value["ess_bulk"] < LIMITS["ess_bulk"]
        or value["bfmi_min"] < LIMITS["bfmi_min"]
    )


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
            values = [*stored["report"].tolist(), *[math.nan] * (len(REPORT_KEYS) - len(stored["report"]))]
            forecast, report = stored["forecast"], dict(zip(REPORT_KEYS, values, strict=True))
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


def refit_failed(
    table: pd.DataFrame,
    folder: Path,
    settings: dict[str, Any] | None = None,
    seed: int = 2026,
    forecast_draws: int = 1000,
) -> pd.DataFrame:
    """Refit the stored folds that fail the diagnostics, with a higher target acceptance rate and a new seed.

    The rule is fixed before any score is computed: a fold is refitted at a target acceptance rate of
    :data:`REFIT_TARGET_ACCEPT`, with twice the tuning and draws if that still fails, and the refitted fold
    replaces the first in its file. The diagnostics of both passes are written to ``refits.csv`` in the folder,
    and a season that is already in that file is not refitted again.

    Args:
        table: Rows with ``region``, ``season``, ``time``, ``event`` and ``dmi``.
        folder: The folder of the folds, as given to :func:`leave_one_season_out`.
        settings: Sampler settings of the first pass, ``FIT`` by default; the target acceptance rate is raised here.
        seed: Base seed; a refit uses the seed plus the season plus 1000.
        forecast_draws: Number of forecast draws for each region.

    Returns:
        One row for each refitted season with the diagnostics before and after.

    Raises:
        ValueError: If a fold still fails after its refit; the folds that passed are saved first.
    """
    settings = FIT if settings is None else settings
    path = folder / "refits.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    seen = set(done["season"]) if len(done) else set()
    rows = done.to_dict("records")
    unresolved: list[tuple[int, dict[str, float]]] = []
    for file in sorted(folder.glob("forecast-*.npz")):
        season = int(file.stem.split("-")[1])
        stored = np.load(file)
        values = [*stored["report"].tolist(), *[math.nan] * (len(REPORT_KEYS) - len(stored["report"]))]
        first = dict(zip(REPORT_KEYS, values, strict=True))
        if season in seen or not failed(first):
            continue
        refit = {**settings, "target_accept": REFIT_TARGET_ACCEPT}
        forecast, after = fit_fold(table, season, refit, seed + int(season) + 1000, forecast_draws)
        if failed(after):  # one longer run with the same step rule before the fold is given up
            longer = {**refit, "tune": 2 * refit["tune"], "draws": 2 * refit["draws"]}
            forecast, after = fit_fold(table, season, longer, seed + int(season) + 2000, forecast_draws)
        if failed(after):
            unresolved.append((season, after))
            continue
        np.savez(file, forecast=forecast.astype(np.float32), report=np.array(list(after.values())))
        rows.append(
            {
                "season": season,
                "divergences_first": first["divergences"],
                "r_hat_first": first["r_hat"],
                "ess_first": first["ess_bulk"],
                "bfmi_first": first["bfmi_min"],
                "divergences_refit": after["divergences"],
                "r_hat_refit": after["r_hat"],
                "ess_refit": after["ess_bulk"],
                "bfmi_refit": after["bfmi_min"],
                "target_accept_refit": REFIT_TARGET_ACCEPT,
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(path, index=False)
    if unresolved:
        raise ValueError(f"these folds still fail the diagnostics after their refit: {unresolved}")
    return frame
