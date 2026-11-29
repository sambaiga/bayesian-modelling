"""Rain gauges of the Global Historical Climatology Network and their agreement with the satellite estimate.

The network publishes one fixed-width file for each station. A value that carries a quality flag is dropped, and a
month enters a comparison only when nearly all of its days are observed, since a total over a few days of a month
would look dry.
"""

from __future__ import annotations

import pandas as pd
import requests

GHCN_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{station}.dly"
STATIONS = {"Dodoma": "TZ000063862", "Iringa": "TZ000063887", "Ruvuma": "TZ000063962"}  # Ruvuma: the Songea gauge
MISSING = -9999


def parse_daily(text: str, element: str = "PRCP") -> pd.Series:
    """Daily values of one element from the text of a station file, in tenths of the unit converted to millimetres.

    Args:
        text: The content of a ``.dly`` file.
        element: The element code, ``"PRCP"`` for precipitation.

    Returns:
        Rainfall in millimetres indexed by date, without missing days and without days that carry a quality flag.
    """
    dates, values = [], []
    for line in text.splitlines():
        if line[17:21] != element:
            continue
        year, month = int(line[11:15]), int(line[15:17])
        for day in range(31):
            start = 21 + day * 8
            value, flag = int(line[start : start + 5]), line[start + 6 : start + 7]
            if value == MISSING or flag.strip():
                continue
            try:
                dates.append(pd.Timestamp(year=year, month=month, day=day + 1))
            except ValueError:  # a day that the month does not have
                continue
            values.append(value / 10.0)
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="gauge", dtype=float).sort_index()


def fetch(station: str, timeout: int = 60) -> pd.Series:
    """Download one station and parse its daily rainfall.

    Args:
        station: The station identifier.
        timeout: Seconds to wait.

    Returns:
        The output of :func:`parse_daily`.
    """
    response = requests.get(GHCN_URL.format(station=station), timeout=timeout)
    response.raise_for_status()
    return parse_daily(response.text)


def coverage(rain: pd.Series, first: int, last: int) -> pd.Series:
    """Share of the days of each year that a station observed.

    Args:
        rain: Daily rainfall indexed by date.
        first: First year.
        last: Last year.

    Returns:
        A value between 0 and 1 for each year from ``first`` to ``last``.
    """
    observed = rain.groupby(rain.index.to_series().dt.year).size()
    days = pd.Series(
        {year: 366 if pd.Timestamp(year, 12, 31).dayofyear == 366 else 365 for year in range(first, last + 1)}
    )
    return (observed.reindex(days.index).fillna(0) / days).clip(upper=1.0)


def monthly_totals(rain: pd.Series, minimum: int = 27) -> pd.Series:
    """Monthly rainfall totals for the months in which at least ``minimum`` days are observed.

    Args:
        rain: Daily rainfall indexed by date.
        minimum: Smallest number of observed days of a month.

    Returns:
        Totals in millimetres indexed by the first day of the month.
    """
    grouped = rain.resample("MS")
    return grouped.sum()[grouped.count() >= minimum]
