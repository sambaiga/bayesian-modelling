"""The Indian Ocean dipole and ENSO indices: parsing NOAA's monthly files and averaging them before the season.

The Dipole Mode Index is the difference between the sea surface temperature anomaly of the western and of the eastern
Indian Ocean (Saji et al., 1999). Both indices are averaged over August to October, the latest window that is complete
before the rains begin on 1 November, so that the predictor is known when the forecast is made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

ONI_URL = "https://psl.noaa.gov/data/correlation/oni.data"
DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"
PRESEASON_MONTHS = (8, 9, 10)
MISSING = (-99.99, -9999.0, -999.0, -99.0)  # the sentinels that the files use for a missing month


def parse_monthly(text: str) -> pd.DataFrame:
    """Parse NOAA's text format of a year followed by twelve monthly values.

    A line is a data row only when it holds exactly thirteen numbers, which skips the header and the footnotes
    without depending on how many of them there are.

    Args:
        text: The content of the file.

    Returns:
        Rows with ``year``, ``month`` and ``value``, without the missing months.
    """
    rows: list[tuple[int, int, float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 13:
            continue
        try:
            year, values = int(parts[0]), [float(part) for part in parts[1:]]
        except ValueError:
            continue
        rows.extend(
            (year, month, value)
            for month, value in enumerate(values, start=1)
            if not any(abs(value - sentinel) < 1e-6 for sentinel in MISSING)
        )
    return (
        pd.DataFrame(rows)
        .rename(columns={0: "year", 1: "month", 2: "value"})
        .reindex(columns=["year", "month", "value"])
    )


def preseason_mean(monthly: pd.DataFrame, months: tuple[int, ...] = PRESEASON_MONTHS) -> pd.Series:
    """Average an index over some months of each year, keeping only the years in which every month is present.

    Args:
        monthly: Rows with ``year``, ``month`` and ``value``.
        months: The months to average.

    Returns:
        One value for each complete year, indexed by year.
    """
    subset = monthly[monthly["month"].isin(months)]
    counts = subset.groupby("year")["value"].count()
    complete = counts.index[counts == len(months)]
    return subset[subset["year"].isin(complete)].groupby("year")["value"].mean()


def fetch(url: str, timeout: int = 60) -> pd.DataFrame:
    """Download and parse one monthly index.

    Args:
        url: Address of the file.
        timeout: Seconds to wait.

    Returns:
        The output of :func:`parse_monthly`.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return parse_monthly(response.text)


def standardise(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Centre and scale values by the mean and standard deviation of a reference sample.

    Used inside each fold of a leave-one-season-out test, with the training seasons as the reference, so that the
    held-out season never enters its own scaling.

    Args:
        values: The values to transform.
        reference: The sample that defines the mean and the scale.

    Returns:
        The standardised values.

    Raises:
        ValueError: If the reference has fewer than two values or no spread.
    """
    reference = np.asarray(reference, dtype=float)
    if reference.size < 2 or float(np.std(reference, ddof=1)) == 0.0:
        raise ValueError("the reference needs at least two different values")
    return (np.asarray(values, dtype=float) - reference.mean()) / float(np.std(reference, ddof=1))
