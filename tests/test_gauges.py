import numpy as np
import pandas as pd
import pytest

from application.agriculture import gauges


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


class Reply:
    """A stand-in for an HTTP response."""

    def __init__(self, text: str, ok: bool = True) -> None:
        self.text, self.ok = text, ok

    def raise_for_status(self) -> None:
        if not self.ok:
            raise RuntimeError("HTTP error")


def test_the_loaders_parse_what_the_server_returns_and_stop_on_an_error(monkeypatch):
    from application.agriculture import load

    seen = []
    monkeypatch.setattr(
        load.requests,
        "get",
        lambda url, timeout: seen.append((url, timeout)) or Reply(record(2001, 2, {1: (125, " ")})),
    )
    rain = load.gauge("TZ000063862", timeout=7)
    assert rain.tolist() == [12.5] and seen == [
        ("https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/TZ000063862.dly", 7)
    ]
    monkeypatch.setattr(load.requests, "get", lambda url, timeout: Reply("", ok=False))
    with pytest.raises(RuntimeError):
        load.gauge("TZ000063862")
    with pytest.raises(RuntimeError):
        load.fetch_index("https://example.org/index")


def test_a_cached_gauge_is_downloaded_once_and_read_back(tmp_path, monkeypatch):
    from application.agriculture import load

    calls = []
    monkeypatch.setattr(
        load,
        "gauge",
        lambda station, timeout=60: (
            calls.append(station)
            or pd.Series([1.5, 0.0], index=pd.to_datetime(["2001-02-01", "2001-02-02"]), name="gauge")
        ),
    )
    first = load.cached_gauge("TZ1", tmp_path)
    again = load.cached_gauge("TZ1", tmp_path)
    assert (
        calls == ["TZ1"]
        and again.tolist() == first.tolist() == [1.5, 0.0]
        and isinstance(again.index, pd.DatetimeIndex)
    )
