"""Seasonal rainfall totals of the unimodal season of southern Tanzania, from daily rain.

The season starts on 1 November and ends on 30 April, and carries the year in which it starts. A season is kept for a
region only when every one of its days is observed: a missing month would make a total look like a dry season.
"""

from __future__ import annotations

import pandas as pd

SEASON_MONTHS = (11, 12, 1, 2, 3, 4)


def season_of(dates: pd.Series) -> pd.Series:
    """The starting year of the season that each date falls in, for the dates of the wet months.

    Args:
        dates: Dates.

    Returns:
        The year of the preceding 1 November: the year itself from November, the year before from January to April.
    """
    stamps = pd.to_datetime(dates)
    return stamps.dt.year.where(stamps.dt.month >= 11, stamps.dt.year - 1)


def seasonal_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """Rainfall total of each complete season for each region.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.

    Returns:
        Rows with ``region``, ``season`` and ``total`` in millimetres, sorted by region and season, for the seasons
        whose days are all observed.
    """
    wet = daily[pd.to_datetime(daily["date"]).dt.month.isin(SEASON_MONTHS)].copy()
    wet["season"] = season_of(wet["date"])
    table = wet.groupby(["region", "season"], as_index=False).agg(
        total=("rainfall_mm", "sum"), days=("rainfall_mm", "size")
    )
    start, end = (
        pd.to_datetime(table["season"].astype(str) + "-11-01"),
        pd.to_datetime((table["season"] + 1).astype(str) + "-04-30"),
    )
    table["expected"] = (end - start).dt.days + 1
    return table[table["days"] == table["expected"]][["region", "season", "total"]].reset_index(drop=True)


def join_indices(totals: pd.DataFrame, indices: pd.DataFrame) -> pd.DataFrame:
    """Attach the pre-season indices of each season to the seasonal totals.

    Args:
        totals: The output of :func:`seasonal_totals`.
        indices: Indices with one row per season start year, such as ``dmi`` and ``oni`` columns.

    Returns:
        The totals with the index columns, for the seasons that have both.
    """
    return totals.join(indices, on="season", how="inner").reset_index(drop=True)
