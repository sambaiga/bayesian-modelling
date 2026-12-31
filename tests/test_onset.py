import numpy as np
import pandas as pd
import pytest

from application.agriculture import load, onset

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


def test_the_constants_of_the_table_are_arguments():
    daily = frame("A", range(2000, 2002), lambda year: season(38))
    assert list(onset.onset_table(daily, 2000, 2001)["event"]) == [True, True]
    stricter = onset.onset_table(daily, 2000, 2001, trigger_mm=31.0)  # three days of 10 mm give 30 mm
    assert list(stricter["event"]) == [False, False] and list(stricter["status"]) == ["no_onset", "no_onset"]


def test_a_longer_look_ahead_needs_a_longer_record_and_confirms_the_same_onset():
    days = LENGTH + 9
    parts = []
    for year in range(2000, 2002):
        dates = pd.date_range(pd.Timestamp(year, 11, 1) - pd.Timedelta(days=2), periods=days)
        rain = np.zeros(days)
        rain[38 + onset.LOOKBACK_DAYS :] = 10.0
        parts.append(pd.DataFrame({"region": "A", "date": dates, "rainfall_mm": rain}))
    daily = pd.concat(parts).drop_duplicates(["region", "date"])
    table = onset.onset_table(daily, 2000, 2001, lookahead_days=30)
    assert list(table["time"]) == [40.0, 40.0]


def test_sensitivity_counts_the_censored_seasons_of_each_variant_and_correlates_with_the_index():
    daily = frame("A", range(2000, 2006), lambda year: season(20 + 10 * (year - 2000)))
    index = pd.Series({year: -(year - 2000.0) for year in range(2000, 2006)})
    variants = {"Rule as defined": {}, "Impossible trigger": {"trigger_mm": 31.0}}
    result = onset.sensitivity(daily, index, variants, 2000, 2005)
    assert list(result["variant"]) == list(variants)
    assert list(result["censored"]) == [0, 6]
    assert result.loc[0, "season_correlation"] == pytest.approx(-1.0)  # the onset moves 10 days for each unit of index
    assert np.isnan(result.loc[1, "season_correlation"])


def test_the_first_variant_of_the_shipped_rainfall_is_the_rule_with_its_23_censored_seasons():
    daily = load.regional_rainfall()
    seasons = pd.Series(np.linspace(-1.0, 1.0, 45), index=range(1981, 2026))
    result = onset.sensitivity(daily, seasons, {"Rule as defined": {}})
    assert int(result.loc[0, "censored"]) == 23


def seasons_table(values: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame([{"region": "A", "season": year, "time": time, "event": True} for year, time in values.items()])


def test_a_planted_trend_is_recovered_and_independent_seasons_show_none():
    trend = onset.seasonal_independence(seasons_table({2000 + k: 30.0 + 2.0 * k for k in range(20)}))
    assert trend["trend_per_year"] == pytest.approx(2.0) and trend["trend_p"] < 1e-10
    noise = np.random.default_rng(7).normal(40.0, 10.0, 60)
    flat = onset.seasonal_independence(seasons_table({2000 + k: float(noise[k]) for k in range(60)}))
    assert abs(flat["trend_per_year"]) < 0.5 and flat["trend_p"] > 0.05 and abs(flat["lag_one_correlation"]) < 0.4


def test_persistence_is_the_correlation_of_consecutive_years_and_a_gap_removes_its_pair():
    zigzag = seasons_table({2000 + k: 40.0 + (10.0 if k % 2 else -10.0) for k in range(10)})
    assert onset.seasonal_independence(zigzag)["lag_one_correlation"] == pytest.approx(-1.0)
    gap = onset.seasonal_independence(seasons_table({2000: 1.0, 2001: 2.0, 2002: 4.0, 2003: 3.0, 2005: 9.0, 2006: 8.0}))
    assert gap["pairs"] == 4  # the pair 2003 to 2005 is not adjacent


def test_the_independence_check_needs_three_seasons_with_an_onset():
    table = seasons_table({2000: 30.0, 2001: 31.0}).assign(event=[True, False])
    with pytest.raises(ValueError, match="at least three"):
        onset.seasonal_independence(table)


def test_the_first_trigger_is_the_day_that_completes_twenty_millimetres_in_three_days():
    assert onset.first_trigger(season(38)) == 39
    assert onset.first_trigger(season(None)) is None


def test_a_trigger_that_is_followed_by_a_dry_run_is_a_false_start_and_the_onset_comes_later():
    rain = np.zeros(LENGTH)
    rain[onset.LOOKBACK_DAYS + 5] = 25.0  # one fall on day 5, then no rain: a false start
    rain[onset.LOOKBACK_DAYS + 40 :] = 10.0  # the rains begin and last
    assert onset.first_trigger(rain) == 5
    assert onset.first_onset(rain) == (41, "confirmed")


def test_the_trigger_table_counts_a_false_start_and_a_censored_season_and_leaves_a_clean_onset_alone():
    def frame(rain: np.ndarray) -> pd.DataFrame:
        begin = pd.Timestamp(2000, 11, 1) - pd.Timedelta(days=onset.LOOKBACK_DAYS)
        return pd.DataFrame({"region": "A", "date": pd.date_range(begin, periods=rain.size), "rainfall_mm": rain})

    clean = frame(season(38))
    false = np.zeros(LENGTH)
    false[onset.LOOKBACK_DAYS + 5] = 25.0
    false[onset.LOOKBACK_DAYS + 40 :] = 10.0
    never = np.zeros(LENGTH)
    never[onset.LOOKBACK_DAYS + 5] = 25.0
    for rain, event, time, expected in (
        (season(38), True, 40.0, False),
        (false, True, 42.0, True),
        (never, False, 92.0, True),
    ):
        daily = frame(rain)
        table = pd.DataFrame({"region": ["A"], "season": [2000], "time": [time], "event": [event]})
        result = onset.first_triggers(daily, table)
        assert bool(result["false_start"].iloc[0]) is expected
    assert (
        onset.first_triggers(clean, pd.DataFrame({"region": ["A"], "season": [2000], "time": [40.0], "event": [True]}))[
            "trigger"
        ].iloc[0]
        == 40.0
    )


def daily_frame(rain: np.ndarray, region: str = "A", year: int = 2000) -> pd.DataFrame:
    begin = pd.Timestamp(year, 11, 1) - pd.Timedelta(days=onset.LOOKBACK_DAYS)
    return pd.DataFrame({"region": region, "date": pd.date_range(begin, periods=rain.size), "rainfall_mm": rain})


def test_the_season_story_finds_the_false_start_its_dry_run_and_the_later_onset():
    rain = np.zeros(LENGTH)
    rain[onset.LOOKBACK_DAYS + 5] = 25.0  # elapsed day 6: a fall that completes the trigger, then nothing
    rain[onset.LOOKBACK_DAYS + 40 :] = 10.0  # the rains begin and last; the trigger completes on elapsed day 42
    story = onset.season_story(daily_frame(rain), "A", 2000)
    assert story.trigger == 6 and story.trigger_days == (4, 5, 6)
    assert story.dry_start == 7 and story.dry_end == 13  # seven dry days begin the day after the fall
    assert story.onset == 42 and story.rain.size == onset.WINDOW_DAYS and story.dates[0] == pd.Timestamp(2000, 11, 1)


def test_a_season_that_never_triggers_has_no_trigger_dry_run_or_onset():
    story = onset.season_story(daily_frame(np.zeros(LENGTH)), "A", 2000)
    assert story.trigger is None and story.dry_start is None and story.onset is None


def test_the_season_story_refuses_a_region_without_rain():
    with pytest.raises(ValueError, match="no rainfall"):
        onset.season_story(daily_frame(np.zeros(LENGTH)), "B", 2000)


def test_false_start_counts_give_the_share_of_seasons_and_order_the_regions_by_it():
    starts = pd.DataFrame({"region": ["A", "A", "A", "B", "B"], "false_start": [True, True, False, True, False]})
    counts = onset.false_start_counts(starts)
    assert counts["region"].tolist() == ["A", "B"]
    assert counts["false_starts"].tolist() == [2, 1] and counts["seasons"].tolist() == [3, 2]
    assert counts["share"].tolist() == pytest.approx([2 / 3, 0.5])


def test_a_season_point_gives_the_dipole_the_onset_day_and_a_label_for_one_season():
    table = pd.DataFrame(
        {"region": ["A", "A", "B"], "season": [2024, 2025, 2025], "time": [40.0, 89.0, 50.0], "dmi": [0.2, -0.45, 0.1]}
    )
    point = onset.season_point(table, "A", 2025)
    assert point.iloc[0].to_dict() == {"region": "A", "dmi": -0.45, "onset": 89.0, "label": "2025"}
    with pytest.raises(ValueError, match="expected one row"):
        onset.season_point(table, "C", 2025)


TMA = onset.TMA_RULE
TMA_BACK = TMA["trigger_days"] - 1
TMA_LENGTH = TMA_BACK + onset.WINDOW_DAYS + TMA["lookahead_days"]


def tma_season(steady_from: int, steady: float = 2.0) -> np.ndarray:
    """A season of 2 mm a day from ``steady_from`` on, wet but too light to trigger alone, laid out for the TMA rule."""
    rain = np.zeros(TMA_LENGTH)
    rain[steady_from + TMA_BACK :] = steady
    return rain


def tma_onset(rain: np.ndarray) -> tuple[int | None, str]:
    return onset.first_onset(rain, **TMA)


def test_the_tma_rule_needs_two_wet_days_so_a_single_heavy_day_does_not_trigger():
    rain = tma_season(70)
    rain[20 + TMA_BACK] = 30.0  # 30 mm on one day of a dry spell: enough rain but one wet day
    rain[50 + TMA_BACK : 52 + TMA_BACK] = 10.0  # two wet days of 10 mm, then steady rain
    rain[52 + TMA_BACK : 70 + TMA_BACK] = 2.0
    assert tma_onset(rain) == (51, "confirmed")
    # the rule as defined takes the single heavy day as a trigger when no dry run follows
    single = np.zeros(LENGTH)
    single[20 + onset.LOOKBACK_DAYS] = 30.0
    single[21 + onset.LOOKBACK_DAYS :] = 6.0
    assert onset.first_onset(single) == (20, "confirmed")


def test_the_tma_rule_sums_four_days_and_reads_three_days_before_the_window():
    rain = tma_season(0)
    rain[:TMA_BACK] = 6.0  # 18 mm in the three days before 1 November, then 2 mm on day 0
    assert tma_onset(rain) == (0, "confirmed")


def test_a_ten_day_dry_spell_within_thirty_days_is_a_tma_false_start_and_a_nine_day_one_is_not():
    rain = tma_season(40)
    rain[10 + TMA_BACK : 12 + TMA_BACK] = 10.0  # trigger on day 11
    rain[12 + TMA_BACK : 40 + TMA_BACK] = 2.0
    rain[20 + TMA_BACK : 30 + TMA_BACK] = 0.5  # ten days below 1 mm, inside the 30 days after day 11
    assert tma_onset(rain)[0] != 11
    rain[29 + TMA_BACK] = 2.0  # the dry spell is now nine days
    assert tma_onset(rain) == (11, "confirmed")


def test_a_trigger_cannot_ask_for_more_wet_days_than_it_has_days():
    with pytest.raises(ValueError, match="cannot hold"):
        onset.first_onset(np.zeros(TMA_LENGTH), trigger_days=2, wet_days=3)


def test_the_rule_as_defined_is_unchanged_by_the_new_arguments_at_their_defaults():
    rain = season(60)
    rain[20 + onset.LOOKBACK_DAYS : 23 + onset.LOOKBACK_DAYS] = 12.0
    assert onset.first_onset(rain, trigger_days=3, wet_days=0) == onset.first_onset(rain) == (61, "confirmed")


def test_the_tma_table_of_the_shipped_rainfall_keeps_every_season_and_is_built_with_four_day_triggers():
    rainfall = load.regional_rainfall()
    table = onset.onset_table(rainfall, **TMA)
    defined = onset.onset_table(rainfall)
    assert len(table) == len(defined) == 264
    assert set(table["status"]) <= {"confirmed", "no_onset"}


def test_a_tma_trigger_needs_two_wet_days_and_reads_four_days():
    rain = np.zeros(TMA_LENGTH)
    rain[20 + TMA_BACK] = 30.0  # one wet day
    assert onset.first_trigger(rain, 20.0, 4, 2, 1.0) is None
    rain[21 + TMA_BACK] = 1.0  # a second wet day within four days
    assert onset.first_trigger(rain, 20.0, 4, 2, 1.0) == 21
    assert onset.first_trigger(rain, 20.0, 4, 0, 1.0) == 20


def test_compare_rules_gives_the_counts_of_each_rule_and_the_median_as_an_elapsed_day():
    rainfall = load.regional_rainfall()
    frame = onset.compare_rules(rainfall, {"Series": {}, "TMA": onset.TMA_RULE})
    series = frame[frame["rule"] == "Series"].set_index("region")
    tma = frame[frame["rule"] == "TMA"].set_index("region")
    assert int(series["censored"].sum()) == 23
    assert int(series["false_starts"].sum()) == int(
        onset.first_triggers(rainfall, onset.onset_table(rainfall))["false_start"].sum()
    )
    table = onset.onset_table(rainfall)
    assert series.loc["Dodoma", "median"] == pytest.approx(
        table[(table["region"] == "Dodoma") & table["event"]]["time"].median()
    )
    assert (tma["censored"] <= series["censored"]).all()
    assert (tma["seasons"] == 44).all()
