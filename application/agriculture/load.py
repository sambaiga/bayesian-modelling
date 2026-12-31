"""Loading of the data of the agriculture series: the regional rainfall that ships with the package and the indices.

The rainfall file holds the daily CHIRPS estimate averaged over each of six regions of Tanzania, rounded to 0.01 mm,
from 1981 to June 2026 (Funk et al., 2015). Averaging over a region is the choice of Part 5; Part 6 uses the pixel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from application.agriculture import forecast, gauges, indices

RAINFALL = Path(__file__).resolve().parent / "chirps_regions.csv.gz"


def regional_rainfall(path: Path = RAINFALL) -> pd.DataFrame:
    """Daily rainfall of each region.

    Args:
        path: The file; the one shipped with the package by default.

    Returns:
        Rows with ``region``, ``date`` and ``rainfall_mm``.
    """
    return pd.read_csv(path, parse_dates=["date"])


def fetch_index(url: str, timeout: int = 60) -> pd.DataFrame:
    """Download and parse one monthly index.

    Args:
        url: Address of the file.
        timeout: Seconds to wait.

    Returns:
        The output of :func:`application.agriculture.indices.parse_monthly`.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return indices.parse_monthly(response.text)


def gauge(station: str, timeout: int = 60) -> pd.Series:
    """Download one station and parse its daily rainfall.

    Args:
        station: The station identifier.
        timeout: Seconds to wait.

    Returns:
        The output of :func:`application.agriculture.gauges.parse_daily`.
    """
    response = requests.get(gauges.GHCN_URL.format(station=station), timeout=timeout)
    response.raise_for_status()
    return gauges.parse_daily(response.text)


def cached_gauge(station: str, folder: Path, timeout: int = 60) -> pd.Series:
    """The daily rainfall of a station, read from a file in the folder when it was downloaded before.

    Args:
        station: The station identifier.
        folder: Folder that holds one CSV file for each station.
        timeout: Seconds to wait for a download.

    Returns:
        Rainfall in millimetres indexed by date.
    """
    path = folder / f"{station}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)["gauge"]
    rain = gauge(station, timeout)
    folder.mkdir(parents=True, exist_ok=True)
    rain.to_frame("gauge").to_csv(path)
    return rain


def dipole(cache: Path | None = None) -> pd.DataFrame:
    """The pre-season dipole and ENSO indices of each season start year, downloaded or read from a cache.

    Args:
        cache: A CSV file to read when it exists and to write after a download; no cache when ``None``.

    Returns:
        A frame indexed by year with the columns ``dmi`` and ``oni``.
    """
    if cache is not None and cache.exists():
        return pd.read_csv(cache, index_col=0)
    table = pd.concat(
        [
            indices.preseason_mean(fetch_index(indices.DMI_URL)).rename("dmi"),
            indices.preseason_mean(fetch_index(indices.ONI_URL)).rename("oni"),
        ],
        axis=1,
    ).dropna()
    if cache is not None:
        table.to_csv(cache)
    return table


def cached_run(
    folder: Path,
    frame: pd.DataFrame,
    methods: dict[str, tuple | None],
    seed: int = 0,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[int, str], np.ndarray]]:
    """The output of :func:`leave_one_season_out`, with every method read from a folder when it was run before.

    A method that is in ``methods`` and not yet in the stored scores is run and added, keeping its place in the order,
    so that a new method does not change the forecasts of the others.

    Args:
        folder: Folder that holds ``scores.csv``, ``fits.csv`` and ``draws.npz``.
        frame: Rows with ``region``, ``season``, ``total`` and ``dmi``.
        methods: Name of each method mapped to ``(pooling, prior)`` or ``(pooling, prior, shared_season)``, or to
            ``None`` for climatology.
        seed: Seed of the samplers and of the predictive draws.
        config: ``draws``, ``tune`` and ``chains`` of the sampler.

    Returns:
        The scores, the fits and the predictive draws, as in :func:`leave_one_season_out`, for the methods requested.

    Raises:
        ValueError: If there are no methods and nothing is stored.
    """
    scores_path, fits_path, draws_path = folder / "scores.csv", folder / "fits.csv", folder / "draws.npz"
    stored = (
        (pd.read_csv(scores_path), pd.read_csv(fits_path), _read_draws(draws_path))
        if scores_path.exists() and fits_path.exists() and draws_path.exists()
        else None
    )
    done = set(stored[0]["method"]) if stored else set()
    missing = tuple(name for name in methods if name not in done)
    if missing:
        new_scores, new_fits, new_draws = forecast.leave_one_season_out(frame, methods, seed, config, only=missing)
        folder.mkdir(parents=True, exist_ok=True)
        scores = pd.concat([stored[0], new_scores], ignore_index=True) if stored else new_scores
        fits = pd.concat([stored[1], new_fits], ignore_index=True) if stored else new_fits
        draws = {**stored[2], **new_draws} if stored else new_draws
        scores.to_csv(scores_path, index=False)
        fits.to_csv(fits_path, index=False)
        arrays = {f"{season}|{name}": values for (season, name), values in draws.items()}
        np.savez_compressed(draws_path, **arrays)  # ty: ignore[invalid-argument-type]
    elif stored is not None:
        scores, fits, draws = stored
    else:
        raise ValueError("no methods were given and nothing is stored")
    kept = {key: values for key, values in draws.items() if key[1] in methods}
    return (
        scores[scores["method"].isin(methods)].reset_index(drop=True),
        fits[fits["method"].isin(methods)].reset_index(drop=True),
        kept,
    )


def _read_draws(path: Path) -> dict[tuple[int, str], np.ndarray]:
    """Read the predictive draws stored by :func:`cached_run`.

    Args:
        path: The ``draws.npz`` file, with one array for each ``"season|method"`` key.

    Returns:
        The arrays keyed by ``(season, method)``.
    """
    with np.load(path) as stored:
        return {(int(key.split("|", 1)[0]), key.split("|", 1)[1]): stored[key] for key in stored.files}
