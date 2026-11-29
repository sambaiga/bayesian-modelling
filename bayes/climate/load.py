"""Loading of the data of the agriculture series: the regional rainfall that ships with the package and the indices.

The rainfall file holds the daily CHIRPS estimate averaged over each of six regions of Tanzania, rounded to 0.01 mm,
from 1981 to June 2026 (Funk et al., 2015). Averaging over a region is the choice of Part 5; Part 6 uses the pixel.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bayes.climate import indices

RAINFALL = Path(__file__).resolve().parent.parent / "data" / "chirps_regions.csv.gz"


def regional_rainfall(path: Path = RAINFALL) -> pd.DataFrame:
    """Daily rainfall of each region.

    Args:
        path: The file; the one shipped with the package by default.

    Returns:
        Rows with ``region``, ``date`` and ``rainfall_mm``.
    """
    return pd.read_csv(path, parse_dates=["date"])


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
            indices.preseason_mean(indices.fetch(indices.DMI_URL)).rename("dmi"),
            indices.preseason_mean(indices.fetch(indices.ONI_URL)).rename("oni"),
        ],
        axis=1,
    ).dropna()
    if cache is not None:
        table.to_csv(cache)
    return table
