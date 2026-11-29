"""Loading of the data of the agriculture series: the regional rainfall that ships with the package and the indices.

The rainfall file holds the daily CHIRPS estimate averaged over each of six regions of Tanzania, rounded to 0.01 mm,
from 1981 to June 2026 (Funk et al., 2015). Averaging over a region is the choice of Part 5; Part 6 uses the pixel.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from bayes.climate import forecast, gauges, indices

RAINFALL = Path(__file__).resolve().parent.parent / "data" / "chirps_regions.csv.gz"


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
        The output of :func:`bayes.climate.indices.parse_monthly`.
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
        The output of :func:`bayes.climate.gauges.parse_daily`.
    """
    response = requests.get(gauges.GHCN_URL.format(station=station), timeout=timeout)
    response.raise_for_status()
    return gauges.parse_daily(response.text)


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
    scores, fits = forecast.leave_one_season_out(frame, methods, seed, config)
    folder.mkdir(parents=True, exist_ok=True)
    scores.to_csv(scores_path, index=False)
    fits.to_csv(fits_path, index=False)
    return scores, fits
