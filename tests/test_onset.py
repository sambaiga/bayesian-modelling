import numpy as np
import pandas as pd
import pytest

from bayes.climate import load, onset

LENGTH = onset.LOOKBACK_DAYS + onset.WINDOW_DAYS + onset.LOOKAHEAD_DAYS


def season(wet_from: int | None, rate: float = 10.0, dry_rate: float = 0.0) -> np.ndarray:
    """A season with ``dry_rate`` mm a day, and ``rate`` mm a day from the day ``wet_from`` of the window on."""
    rain = np.full(LENGTH, dry_rate)
    if wet_from is not None:
        rain[wet_from + onset.LOOKBACK_DAYS :] = rate
    return rain


def test_a_planted_onset_is_found_on_the_day_that_completes_the_trigger():
    # 10 mm a day from day 38: the three days 37, 38 and 39 sum to 20 mm on day 39
    assert onset.first_onset(season(38)) == (39, "confirmed")


def test_a_season_that_never_rains_is_censored_not_late():
    assert onset.first_onset(season(None)) == (None, "no_onset")


def test_a_burst_followed_by_a_dry_run_is_a_false_start_and_the_search_goes_on():
    rain = season(60)
    rain[20 + onset.LOOKBACK_DAYS : 23 + onset.LOOKBACK_DAYS] = 12.0  # 36 mm on days 20 to 22, then eight dry days
    assert onset.first_onset(rain) == (61, "confirmed")


def test_a_dry_spell_shorter_than_the_run_does_not_make_a_false_start():
    rain = season(None)
    rain[10 + onset.LOOKBACK_DAYS : 13 + onset.LOOKBACK_DAYS] = 12.0  # 36 mm on days 10 to 12
    rain[19 + onset.LOOKBACK_DAYS :] = 8.0  # six dry days (13 to 18), then rain again
    assert onset.first_onset(rain) == (11, "confirmed")  # days 9, 10 and 11 give 24 mm


def test_a_trigger_whose_look_ahead_runs_past_the_record_is_pending():
    rain = season(None)
    rain[88 + onset.LOOKBACK_DAYS : 91 + onset.LOOKBACK_DAYS] = 12.0
    rain[onset.LOOKBACK_DAYS + 91 + 5 :] = np.nan  # the record ends five days after the trigger
    assert onset.first_onset(rain)[1] == "pending"


def test_an_unobserved_day_cannot_complete_a_trigger_and_is_not_dry():
    rain = season(38)
    rain[38 + onset.LOOKBACK_DAYS] = np.nan
    # the three-day sums through the gap are not available, so the first trigger is two days later
    assert onset.first_onset(rain) == (41, "confirmed")


def test_a_short_array_is_refused():
    with pytest.raises(ValueError, match="needs at least"):
        onset.first_onset(np.zeros(10))


def test_the_trigger_can_use_the_two_days_before_the_window():
    rain = np.zeros(LENGTH)
    rain[:3] = 8.0  # 24 mm on the two days before the window and on day 0
    rain[3:] = 8.0
    assert onset.first_onset(rain)[0] == 0


def frame(region: str, years: range, builder) -> pd.DataFrame:
    parts = []
    for year in years:
        days = pd.date_range(pd.Timestamp(year, 11, 1) - pd.Timedelta(days=2), periods=LENGTH)
        parts.append(pd.DataFrame({"region": region, "date": days, "rainfall_mm": builder(year)}))
    return pd.concat(parts).drop_duplicates(["region", "date"])


def test_onset_table_gives_event_time_and_status_and_drops_a_season_without_coverage():
    daily = frame("A", range(2000, 2003), lambda year: season(38 if year != 2001 else None))
    daily = daily[~((daily["date"] >= "2002-11-10") & (daily["date"] <= "2003-01-31"))]  # most of 2002 is missing
    table = onset.onset_table(daily, 2000, 2002)
    assert list(table["season"]) == [2000, 2001]
    assert list(table["event"]) == [True, False]
    assert list(table["time"]) == [40.0, float(onset.WINDOW_DAYS)]
    assert list(table["status"]) == ["confirmed", "no_onset"]
    assert np.isnan(table.loc[1, "onset"])


def test_the_table_of_the_shipped_rainfall_matches_the_counts_of_the_nafaka_study():
    table = onset.onset_table(load.regional_rainfall())
    assert len(table) == 264 and int(table["event"].sum()) == 241
    without = table[~table["event"]].groupby("region").size().to_dict()
    assert without == {"Dodoma": 15, "Iringa": 6, "Mbeya": 1, "Ruvuma": 1}
    assert table["season"].min() == 1981 and 2021 not in set(table["season"])


def test_a_record_with_no_usable_season_gives_an_empty_table_with_the_columns():
    daily = pd.DataFrame({"region": ["A"], "date": [pd.Timestamp("2000-01-01")], "rainfall_mm": [1.0]})
    table = onset.onset_table(daily, 2000, 2001)
    assert table.empty and list(table.columns) == ["region", "season", "onset", "event", "time", "status"]
