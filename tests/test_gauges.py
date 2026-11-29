import numpy as np
import pandas as pd
import pytest

from bayes.climate import gauges


def record(year: int, month: int, values: dict[int, tuple[int, str]]) -> str:
    """One line of a station file: 8 characters a day, the value then a measurement, a quality and a source flag."""
    cells = ""
    for day in range(1, 32):
        value, flag = values.get(day, (-9999, " "))
        cells += f"{value:5d} {flag} "
    return f"TZ000063862{year:4d}{month:02d}PRCP{cells}"


def test_parse_daily_converts_tenths_to_millimetres_and_drops_missing_and_flagged_days():
    text = record(2001, 2, {1: (125, " "), 2: (40, "G"), 3: (0, " ")})
    rain = gauges.parse_daily(text)
    assert list(rain.index) == [pd.Timestamp("2001-02-01"), pd.Timestamp("2001-02-03")]
    assert rain.tolist() == [12.5, 0.0]  # day 2 carries a quality flag, the other days are missing


def test_parse_daily_skips_days_that_the_month_does_not_have_and_other_elements():
    text = (
        record(2001, 2, {30: (50, " "), 28: (10, " ")}) + "\n" + record(2001, 3, {1: (10, " ")}).replace("PRCP", "TMAX")
    )
    rain = gauges.parse_daily(text)
    assert rain.index.tolist() == [pd.Timestamp("2001-02-28")]


def test_coverage_is_the_observed_share_of_the_days_of_each_year():
    index = pd.date_range("2001-01-01", periods=73)  # one fifth of 365 days
    out = gauges.coverage(pd.Series(1.0, index=index), 2001, 2002)
    assert out[2001] == pytest.approx(73 / 365) and out[2002] == 0.0


def test_monthly_totals_keep_only_months_with_nearly_every_day():
    full = pd.Series(1.0, index=pd.date_range("2001-01-01", "2001-01-31"))
    short = pd.Series(1.0, index=pd.date_range("2001-02-01", periods=10))
    out = gauges.monthly_totals(pd.concat([full, short]))
    assert out.index.tolist() == [pd.Timestamp("2001-01-01")] and out.iloc[0] == 31.0
    assert np.isfinite(out).all()
