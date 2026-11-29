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

import numpy as np
import pandas as pd

WINDOW_DAYS = 92  # 1 November to 31 January of the next year
LOOKBACK_DAYS = 2  # the trigger sums the day and the two before it
TRIGGER_MM = 20.0
DRY_MM = 5.0
DRY_RUN_DAYS = 7
LOOKAHEAD_DAYS = 21
MIN_COVERAGE = 0.9
STATUSES = ("confirmed", "no_onset", "pending")


def first_onset(
    rain: np.ndarray,
    trigger_mm: float = TRIGGER_MM,
    dry_mm: float = DRY_MM,
    dry_run_days: int = DRY_RUN_DAYS,
    lookahead_days: int = LOOKAHEAD_DAYS,
) -> tuple[int | None, str]:
    """The first confirmed onset in the window of one season.

    The array starts ``LOOKBACK_DAYS`` before the first day of the window, so that a trigger on day 0 can use the two
    days before it, and ends ``lookahead_days`` after the last day of the window, so that the last trigger can be
    confirmed. A day that is not observed is ``NaN``: it cannot complete a trigger and does not count as dry.

    Args:
        rain: Daily rainfall in millimetres, with ``NaN`` for a day that is not observed.
        trigger_mm: Rain of three days that triggers the search for a confirmation.
        dry_mm: A day with less rain than this is dry.
        dry_run_days: Length of a run of dry days that makes a trigger a false start.
        lookahead_days: Days after the trigger in which a dry run is a false start.

    Returns:
        The day of the onset, counted from the first day of the window, or ``None``, and the status: ``"confirmed"``,
        ``"no_onset"`` when every trigger of the window was a false start or none occurred, and ``"pending"`` when a
        trigger could not be confirmed because the record ends within its look-ahead.

    Raises:
        ValueError: If the array is shorter than the window with its look-back and look-ahead.
    """
    rain = np.asarray(rain, dtype=float)
    needed = LOOKBACK_DAYS + WINDOW_DAYS + lookahead_days
    if rain.size < needed:
        raise ValueError(f"the array needs at least {needed} days, got {rain.size}")
    wet_window = np.lib.stride_tricks.sliding_window_view(rain, LOOKBACK_DAYS + 1)
    triggered = ~np.isnan(wet_window).any(axis=1) & (np.nansum(wet_window, axis=1) >= trigger_mm)
    dry = (rain < dry_mm).astype(int)  # NaN < 5 is False, so an unobserved day is not dry
    dry_runs = np.lib.stride_tricks.sliding_window_view(dry, dry_run_days).all(axis=1).astype(int)
    starts = np.concatenate([[0], np.cumsum(dry_runs)])  # starts[k] counts the dry runs that begin before day k
    observed = np.flatnonzero(~np.isnan(rain))
    last_seen = int(observed[-1]) if observed.size else -1
    for day in range(WINDOW_DAYS):
        position = day + LOOKBACK_DAYS  # index of the day in the array
        if not triggered[day]:
            continue
        first, last = position + 1, position + lookahead_days - dry_run_days + 1  # runs inside the look-ahead
        if position + lookahead_days > last_seen:  # the record ends before the look-ahead does
            return None, "pending"
        if starts[last + 1] - starts[first] == 0:
            return day, "confirmed"
    return None, "no_onset"


def onset_table(daily: pd.DataFrame, first: int = 1981, last: int = 2025) -> pd.DataFrame:
    """The onset of every season of every region, with its censoring.

    A season is kept only when at least ``MIN_COVERAGE`` of the days of its search window are observed. Without that
    rule a window that the record does not cover would return a confident ``no_onset``, which cannot be told from a
    season that never started.

    Args:
        daily: Rows with ``region``, ``date`` and ``rainfall_mm``.
        first: First season, as the year of its 1 November.
        last: Last season.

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
            begin = pd.Timestamp(season, 11, 1)
            days = pd.date_range(
                begin - pd.Timedelta(days=LOOKBACK_DAYS), begin + pd.Timedelta(days=WINDOW_DAYS + LOOKAHEAD_DAYS - 1)
            )
            rain = series.reindex(days).to_numpy()
            window = rain[LOOKBACK_DAYS : LOOKBACK_DAYS + WINDOW_DAYS]
            if np.isnan(window).mean() > 1 - MIN_COVERAGE:
                continue
            onset, status = first_onset(rain)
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
