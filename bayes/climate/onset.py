"""Onset of the rains from daily rainfall: the rule, its censoring and the table that a survival model reads.

The onset of a season is the first day, from 1 November, on which the rain of the last three days reaches 20 mm and
no run of seven days with less than 5 mm follows within the next 21 days. A trigger that is followed by such a dry run
is a false start, and the search continues. The constants are the general defaults of the onset literature and are not
validated for Tanzania, so every one of them is an argument. A season whose search window, 1 November to 31 January,
closes without an onset is right-censored: the onset is known to lie after the window, not when.

Days are counted from 1 November, so the first day of the window is day 0. A survival model needs a positive time, and
:func:`onset_table` therefore also gives ``time``, the day plus one, which is the number of days elapsed.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

WINDOW_DAYS = 92  # 1 November to 31 January of the next year
LOOKBACK_DAYS = 2  # the trigger sums the day and the two before it
TRIGGER_MM = 20.0
DRY_MM = 5.0
DRY_RUN_DAYS = 7
LOOKAHEAD_DAYS = 21
WET_MM = 1.0
MIN_COVERAGE = 0.9
STATUSES = ("confirmed", "no_onset", "pending")
VARIANTS: dict[str, dict[str, Any]] = {
    "Rule as defined": {},
    "Trigger of 15 mm": {"trigger_mm": 15.0},
    "Trigger of 25 mm": {"trigger_mm": 25.0},
    "Dry run of 5 days": {"dry_run_days": 5},
    "Dry run of 10 days": {"dry_run_days": 10},
    "Look-ahead of 14 days": {"lookahead_days": 14},
    "Look-ahead of 30 days": {"lookahead_days": 30},
    "Dry day below 3 mm": {"dry_mm": 3.0},
    "Dry day below 7 mm": {"dry_mm": 7.0},
}
# The standard technique of the Tanzania Meteorological Authority, as Roy and Troccoli state it for the seasons of
# March to May and October to December: more than 20 mm in four days with at least two wet days of 1 mm or more, and no
# dry spell of 10 days or more within the following 30 days. A dry day is one that is not wet. The trigger here counts
# 20 mm itself, which a regional mean of daily rainfall reaches exactly with probability zero.
TMA_RULE: dict[str, Any] = {
    "trigger_mm": 20.0,
    "trigger_days": 4,
    "wet_days": 2,
    "wet_mm": WET_MM,
    "dry_mm": WET_MM,
    "dry_run_days": 10,
    "lookahead_days": 30,
}


def first_onset(
    rain: np.ndarray,
    trigger_mm: float = TRIGGER_MM,
    dry_mm: float = DRY_MM,
    dry_run_days: int = DRY_RUN_DAYS,
    lookahead_days: int = LOOKAHEAD_DAYS,
    trigger_days: int = LOOKBACK_DAYS + 1,
    wet_days: int = 0,
    wet_mm: float = WET_MM,
) -> tuple[int | None, str]:
    """The first confirmed onset in the window of one season.

    The array starts ``trigger_days - 1`` days before the first day of the window (``LOOKBACK_DAYS`` for the rule as
    defined), so that a trigger on day 0 can use the days before it, and ends ``lookahead_days`` after the last day of
    the window, so that the last trigger can be confirmed. A day that is not observed is ``NaN``: it cannot complete a
    trigger and does not count as dry.

    Args:
        rain: Daily rainfall in millimetres, with ``NaN`` for a day that is not observed.
        trigger_mm: Rain of three days that triggers the search for a confirmation.
        dry_mm: A day with less rain than this is dry.
        dry_run_days: Length of a run of dry days that makes a trigger a false start.
        lookahead_days: Days after the trigger in which a dry run is a false start.
        trigger_days: Days whose rain is summed for the trigger, ending on the day itself.
        wet_days: Least number of wet days among the days of the trigger.
        wet_mm: A day with at least this much rain is wet.

    Returns:
        The day of the onset, counted from the first day of the window, or ``None``, and the status: ``"confirmed"``,
        ``"no_onset"`` when every trigger of the window was a false start or none occurred, and ``"pending"`` when a
        trigger could not be confirmed because the record ends within its look-ahead.

    Raises:
        ValueError: If the array is shorter than the window with its look-back and look-ahead, or the trigger has fewer
            days than it needs wet days.
    """
    if trigger_days < 1 or wet_days > trigger_days:
        raise ValueError(f"a trigger of {trigger_days} days cannot hold {wet_days} wet days")
    lookback = trigger_days - 1
    rain = np.asarray(rain, dtype=float)
    needed = lookback + WINDOW_DAYS + lookahead_days
    if rain.size < needed:
        raise ValueError(f"the array needs at least {needed} days, got {rain.size}")
    triggered = _triggered(rain, trigger_mm, trigger_days, wet_days, wet_mm)
    dry = (rain < dry_mm).astype(int)  # NaN < 5 is False, so an unobserved day is not dry
    dry_runs = np.asarray(np.lib.stride_tricks.sliding_window_view(dry, dry_run_days).all(axis=1)).astype(int)
    starts = np.concatenate([[0], np.cumsum(dry_runs)])  # starts[k] counts the dry runs that begin before day k
    observed = np.flatnonzero(~np.isnan(rain))
    last_seen = int(observed[-1]) if observed.size else -1
    for day in range(WINDOW_DAYS):
        position = day + lookback  # index of the day in the array
        if not triggered[day]:
            continue
        first, last = position + 1, position + lookahead_days - dry_run_days + 1  # runs inside the look-ahead
        if position + lookahead_days > last_seen:  # the record ends before the look-ahead does
            return None, "pending"
        if starts[last + 1] - starts[first] == 0:
            return day, "confirmed"
    return None, "no_onset"


def _triggered(rain: np.ndarray, trigger_mm: float, trigger_days: int, wet_days: int, wet_mm: float) -> np.ndarray:
    """Whether each day of the array, from the end of the first full trigger, ends a trigger.

    Args:
        rain: Daily rainfall, with ``NaN`` for a day that is not observed.
        trigger_mm: Rain of the trigger.
        trigger_days: Days whose rain is summed, ending on the day itself.
        wet_days: Least number of wet days among them.
        wet_mm: A day with at least this much rain is wet.

    Returns:
        One flag for each window of ``trigger_days`` days, so that flag ``k`` belongs to day ``k + trigger_days - 1``.
    """
    windows = np.lib.stride_tricks.sliding_window_view(rain, trigger_days)
    seen = ~np.isnan(windows).any(axis=1)
    enough = np.nansum(windows, axis=1) >= trigger_mm
    wet = (windows >= wet_mm).sum(axis=1) >= wet_days  # NaN >= 1 is False
    return seen & enough & wet


def _season_rain(series: pd.Series, season: int, lookahead_days: int, lookback_days: int = LOOKBACK_DAYS) -> np.ndarray:
    """Daily rain of one season, from the look-back before 1 November to the end of the look-ahead, ``NaN`` if unseen.

    Args:
        series: Daily rainfall of one region indexed by date.
        season: Year of the 1 November that starts the season.
        lookahead_days: Days after the window that a trigger of its last day can be confirmed with.
        lookback_days: Days before 1 November that a trigger on the first day reads.

    Returns:
        The array that :func:`first_onset` reads.
    """
    begin = pd.Timestamp(season, 11, 1)
    days = pd.date_range(
        begin - pd.Timedelta(days=lookback_days), begin + pd.Timedelta(days=WINDOW_DAYS + lookahead_days - 1)
    )
    return series.reindex(days).to_numpy()


def first_trigger(
    rain: np.ndarray,
    trigger_mm: float = TRIGGER_MM,
    trigger_days: int = LOOKBACK_DAYS + 1,
    wet_days: int = 0,
    wet_mm: float = WET_MM,
) -> int | None:
    """The first day of the window on which the rain of the trigger days reaches the trigger, confirmed or not.

    Args:
        rain: Daily rainfall as read by :func:`first_onset`, with ``NaN`` for a day that is not observed.
        trigger_mm: Rain of the trigger days that triggers the search for a confirmation.
        trigger_days: Days whose rain is summed, ending on the day itself.
        wet_days: Least number of wet days among them.
        wet_mm: A day with at least this much rain is wet.

    Returns:
        The day counted from the first day of the window, as in :func:`first_onset`, or ``None`` when no day of the
        window triggers.
    """
    rain = np.asarray(rain, dtype=float)
    triggered = _triggered(rain, trigger_mm, trigger_days, wet_days, wet_mm)
    days = np.flatnonzero(triggered[:WINDOW_DAYS])
    return int(days[0]) if days.size else None


def onset_table(
    daily: pd.DataFrame,
    first: int = 1981,
    last: int = 2025,
    trigger_mm: float = TRIGGER_MM,
    dry_mm: float = DRY_MM,
    dry_run_days: int = DRY_RUN_DAYS,
    lookahead_days: int = LOOKAHEAD_DAYS,
    trigger_days: int = LOOKBACK_DAYS + 1,
    wet_days: int = 0,
    wet_mm: float = WET_MM,
) -> pd.DataFrame:
    """The onset of every season of every region, with its censoring.

    A season is kept only when at least ``MIN_COVERAGE`` of the days of its search window are observed. Without that
    rule a window that the record does not cover would return a confident ``no_onset``, which cannot be told from a
    season that never started.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.
        first: First season, as the year of its 1 November.
        last: Last season.
        trigger_mm: Rain of three days that triggers the search for a confirmation.
        dry_mm: A day with less rain than this is dry.
        dry_run_days: Length of a run of dry days that makes a trigger a false start.
        lookahead_days: Days after the trigger in which a dry run is a false start.
        trigger_days: Days whose rain is summed for the trigger.
        wet_days: Least number of wet days among the days of the trigger.
        wet_mm: A day with at least this much rain is wet.

    Returns:
        Rows with ``region``, ``season``, ``onset`` (day from 1 November, ``NaN`` without one), ``event`` (true when an
        onset was confirmed), ``time`` (days elapsed: the onset plus one, or ``WINDOW_DAYS`` when censored) and
        ``status``, for the seasons with enough coverage whose onset is not pending.
    """
    rows = []
    for region, group in daily.groupby("region"):
        series = group.drop_duplicates("date").set_index(pd.to_datetime(group.drop_duplicates("date")["date"]))[
            "rainfall_mm"
        ]
        for season in range(first, last + 1):
            lookback = trigger_days - 1
            rain = _season_rain(series, season, lookahead_days, lookback)
            window = rain[lookback : lookback + WINDOW_DAYS]
            if np.isnan(window).mean() > 1 - MIN_COVERAGE:
                continue
            onset, status = first_onset(
                rain, trigger_mm, dry_mm, dry_run_days, lookahead_days, trigger_days, wet_days, wet_mm
            )
            if status == "pending":
                continue
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "onset": np.nan if onset is None else float(onset),
                    "event": onset is not None,
                    "time": float(WINDOW_DAYS if onset is None else onset + 1),
                    "status": status,
                }
            )
    columns = ["region", "season", "onset", "event", "time", "status"]
    return pd.DataFrame(rows).reindex(columns=columns).sort_values(["region", "season"]).reset_index(drop=True)


def sensitivity(
    daily: pd.DataFrame,
    index: pd.Series,
    variants: dict[str, dict[str, Any]] = VARIANTS,
    first: int = 1981,
    last: int = 2025,
) -> pd.DataFrame:
    """How far the censoring and the link to an index depend on the constants of the rule.

    Each variant changes some of the constants of the rule and rebuilds the onset table. The link to the index is the
    correlation, over the seasons, of the mean onset day of the regions with the index, and over the seasons of each
    region, of its onset day with the index. Only seasons with an onset enter the correlations, as in the text.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.
        index: Value of the index for each season, indexed by the season.
        variants: Name of each variant and the arguments of :func:`onset_table` that it changes.
        first: First season, as the year of its 1 November.
        last: Last season.

    Returns:
        One row for each variant with ``variant``, ``censored`` (region-seasons without an onset),
        ``season_correlation`` and the strongest and the weakest ``region_correlation`` (most and least negative).
    """
    rows = []
    for name, constants in variants.items():
        table = onset_table(daily, first, last, **constants)
        seen = table[table["event"]].assign(index=lambda frame: frame["season"].map(index))
        by_season = seen.groupby("season").agg(day=("time", "mean"), index=("index", "first"))
        by_region = [group["time"].corr(group["index"]) for _, group in seen.groupby("region")]
        rows.append(
            {
                "variant": name,
                "censored": int((~table["event"]).sum()),
                "season_correlation": by_season["day"].corr(by_season["index"]),
                "region_correlation_strongest": min(by_region, default=np.nan),
                "region_correlation_weakest": max(by_region, default=np.nan),
            }
        )
    return pd.DataFrame(rows)


def seasonal_independence(table: pd.DataFrame) -> dict[str, float]:
    """Trend and persistence of the mean onset of the seasons, as a check of exchangeability.

    A regression on the index treats the seasons as exchangeable once the index is given, so the order of the seasons
    must carry no information. The check uses the mean onset day of the regions in each season that has an onset: its
    least squares trend in days a year, and its correlation between consecutive years. A gap in the record leaves out
    the pair that it separates. With few seasons only a strong trend or persistence can be detected.

    Args:
        table: Output of :func:`onset_table`.

    Returns:
        ``trend_per_year`` (days a year), ``trend_p`` (two-sided p-value of the trend), ``lag_one_correlation`` (``NaN``
        with fewer than three pairs) and ``pairs`` (number of pairs of consecutive years).

    Raises:
        ValueError: If fewer than three seasons have an onset.
    """
    means = table[table["event"]].groupby("season")["time"].mean()
    if len(means) < 3:
        raise ValueError("at least three seasons with an onset are needed")
    trend = stats.linregress(means.index.to_numpy(float), means.to_numpy())
    values = means.to_numpy()
    adjacent = np.flatnonzero(np.diff(means.index.to_numpy()) == 1)
    correlation = float(np.corrcoef(values[adjacent], values[adjacent + 1])[0, 1]) if adjacent.size >= 3 else np.nan
    return {
        "trend_per_year": float(trend.slope),
        "trend_p": float(trend.pvalue),
        "lag_one_correlation": correlation,
        "pairs": int(adjacent.size),
    }


def first_triggers(
    daily: pd.DataFrame,
    table: pd.DataFrame,
    lookahead_days: int = LOOKAHEAD_DAYS,
    trigger_mm: float = TRIGGER_MM,
    trigger_days: int = LOOKBACK_DAYS + 1,
    wet_days: int = 0,
    wet_mm: float = WET_MM,
) -> pd.DataFrame:
    """For each season of the table, the day of its first trigger and whether that trigger was a false start.

    A trigger is a false start when it is not the onset: the rain stopped, with a run of dry days, within the
    look-ahead. A season without an onset has only false starts.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``, as given to :func:`onset_table`.
        table: The result of :func:`onset_table` for the same rainfall.
        lookahead_days: The look-ahead that built the table.
        trigger_mm: The trigger that built the table.
        trigger_days: The days of the trigger that built the table.
        wet_days: The wet days of the trigger that built the table.
        wet_mm: The rain of a wet day that built the table.

    Returns:
        One row for each row of the table with ``region``, ``season``, ``trigger`` (days elapsed at the first
        trigger, so that 1 is 1 November, ``NaN`` when none), ``time`` (days elapsed at the onset, as in the table),
        ``event`` and ``false_start``.
    """
    rows = []
    for region, group in daily.groupby("region"):
        unique = group.drop_duplicates("date")
        series = unique.set_index(pd.to_datetime(unique["date"]))["rainfall_mm"]
        for record in table[table["region"] == region].itertuples():
            rain = _season_rain(series, int(record.season), lookahead_days, trigger_days - 1)
            day = first_trigger(rain, trigger_mm, trigger_days, wet_days, wet_mm)
            elapsed = np.nan if day is None else day + 1.0
            rows.append(
                {
                    "region": region,
                    "season": record.season,
                    "trigger": elapsed,
                    "time": record.time,
                    "event": bool(record.event),
                    "false_start": (not np.isnan(elapsed)) and not (bool(record.event) and elapsed == record.time),
                }
            )
    return pd.DataFrame(rows)


def compare_rules(
    daily: pd.DataFrame, rules: dict[str, dict[str, Any]], first: int = 1981, last: int = 2025
) -> pd.DataFrame:
    """The onset, the censoring and the false starts of each region under several rules of the onset.

    A rule is a set of arguments of :func:`onset_table`. Comparing two rules shows which results belong to the rainfall
    and which to the definition: the day of the onset, the share of seasons without one and the share of first falls
    that were false starts all depend on what counts as a dry day.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.
        rules: Name of each rule and the arguments of :func:`onset_table` that define it.
        first: First season, as the year of its 1 November.
        last: Last season.

    Returns:
        One row for each rule and region with ``rule``, ``region``, ``seasons``, ``censored`` (seasons without an
        onset), ``false_starts`` (seasons whose first trigger was not the onset) and ``median`` (median day elapsed at
        the onset of the seasons that have one, so that 1 is 1 November).
    """
    frames = []
    for name, constants in rules.items():
        table = onset_table(daily, first, last, **constants)
        trigger = {
            key: constants[key]
            for key in ("lookahead_days", "trigger_mm", "trigger_days", "wet_days", "wet_mm")
            if key in constants
        }
        starts = first_triggers(daily, table, **trigger)
        summary = table.groupby("region").agg(
            seasons=("event", "size"),
            censored=("event", lambda event: int((~event).sum())),
            median=("onset", "median"),
        )
        summary["median"] = summary["median"] + 1.0  # the onset counts day 0, the elapsed day counts 1 November as 1
        summary["false_starts"] = starts.groupby("region")["false_start"].sum().astype(int)
        frames.append(summary.reset_index().assign(rule=name))
    columns = ["rule", "region", "seasons", "censored", "false_starts", "median"]
    return pd.concat(frames, ignore_index=True)[columns]


class SeasonStory(NamedTuple):
    """The days of one season that the search for the onset reads, with the events that decide it.

    Days are counted as elapsed, so that 1 is the first day of the window.
    """

    dates: pd.DatetimeIndex
    rain: np.ndarray
    trigger: int | None
    trigger_days: tuple[int, int, int] | None
    dry_start: int | None
    dry_end: int | None
    onset: int | None


def season_story(
    daily: pd.DataFrame,
    region: str,
    season: int,
    trigger_mm: float = TRIGGER_MM,
    dry_mm: float = DRY_MM,
    dry_run_days: int = DRY_RUN_DAYS,
    lookahead_days: int = LOOKAHEAD_DAYS,
) -> SeasonStory:
    """The rain of one season, its first trigger, the dry run that made it a false start, and the onset.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.
        region: The region.
        season: Year of the 1 November that starts the season.
        trigger_mm: Rain of three days that triggers the search.
        dry_mm: A day with less rain than this is dry.
        dry_run_days: Length of a run of dry days that makes a trigger a false start.
        lookahead_days: Days after the trigger in which a dry run is a false start.

    Returns:
        The dates and rain of the window, the day of the first trigger with its three days, the first dry run that
        follows it and the day of the onset; a field is ``None`` when the season has no such event.

    Raises:
        ValueError: If the region has no rain record.
    """
    group = daily[daily["region"] == region].drop_duplicates("date")
    if group.empty:
        raise ValueError(f"no rainfall for the region {region!r}")
    series = group.set_index(pd.to_datetime(group["date"]))["rainfall_mm"]
    rain = _season_rain(series, season, lookahead_days)
    window = rain[LOOKBACK_DAYS : LOOKBACK_DAYS + WINDOW_DAYS]
    first = first_trigger(rain, trigger_mm)
    onset, _ = first_onset(rain, trigger_mm, dry_mm, dry_run_days, lookahead_days)
    dry_start = dry_end = None
    trigger_days = None
    if first is not None:
        trigger_days = (first - 1, first, first + 1)  # elapsed days of the trigger: the day and the two before it
        position = first + LOOKBACK_DAYS
        dry = (rain < dry_mm).astype(int)
        runs = np.asarray(np.lib.stride_tricks.sliding_window_view(dry, dry_run_days).all(axis=1))
        reach = position + lookahead_days - dry_run_days + 1
        starts = np.flatnonzero(runs[position + 1 : reach + 1]) + position + 1
        if starts.size:
            dry_start = int(starts[0]) - LOOKBACK_DAYS + 1
            dry_end = dry_start + dry_run_days - 1
    days = pd.date_range(pd.Timestamp(season, 11, 1), periods=WINDOW_DAYS)
    return SeasonStory(
        dates=days,
        rain=window,
        trigger=None if first is None else first + 1,
        trigger_days=trigger_days,
        dry_start=dry_start,
        dry_end=dry_end,
        onset=None if onset is None else onset + 1,
    )


def false_start_counts(starts: pd.DataFrame) -> pd.DataFrame:
    """The seasons whose first trigger was a false start, for each region.

    Args:
        starts: The result of :func:`first_triggers`.

    Returns:
        One row for each region with ``region``, ``false_starts``, ``seasons`` and ``share``, the share of seasons,
        the largest share first.
    """
    counts = starts.groupby("region")["false_start"].agg(false_starts="sum", seasons="size").reset_index()
    counts["share"] = counts["false_starts"] / counts["seasons"]
    return counts.sort_values("share", ascending=False).reset_index(drop=True)


def season_point(table: pd.DataFrame, region: str, season: int, label: str | None = None) -> pd.DataFrame:
    """One season of one region as a row to mark on a plot of the onset against the dipole.

    Args:
        table: Rows with ``region``, ``season``, ``time`` and ``dmi``, as built for the figures of the series.
        region: The region.
        season: The season, as the year of its 1 November.
        label: Text to write beside the mark; the season by default.

    Returns:
        A one-row frame with ``region``, ``dmi``, ``onset`` (the day elapsed, the end of the window for a censored
        season) and ``label``.

    Raises:
        ValueError: If the region and season are not exactly one row of the table.
    """
    rows = table[(table["region"] == region) & (table["season"] == season)]
    if len(rows) != 1:
        raise ValueError(f"expected one row for {region!r} in {season}, found {len(rows)}")
    row = rows.iloc[0]
    return pd.DataFrame(
        {"region": [region], "dmi": [float(row["dmi"])], "onset": [float(row["time"])], "label": [label or str(season)]}
    )
