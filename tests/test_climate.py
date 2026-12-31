import numpy as np
import pandas as pd
import pytest

from application.agriculture import indices, seasons

TEXT = """ 1950 2023
 2008   0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8   0.9   1.0   1.1   1.2
 2009   0.1   0.2   0.3   0.4   0.5   0.6   0.7   -99.99   0.9   1.0   1.1   1.2
 2010 not a data row
 source notes at the foot
"""


def test_parse_monthly_keeps_only_rows_of_thirteen_numbers_and_drops_missing_months():
    table = indices.parse_monthly(TEXT)
    assert set(table["year"]) == {2008, 2009} and len(table) == 12 + 11
    assert not ((table["year"] == 2009) & (table["month"] == 8)).any()


def test_preseason_mean_needs_every_month_of_the_window():
    means = indices.preseason_mean(indices.parse_monthly(TEXT))
    assert list(means.index) == [2008] and means[2008] == pytest.approx((0.8 + 0.9 + 1.0) / 3)  # 2009 lacks August


def test_standardise_uses_the_reference_and_refuses_a_constant_reference():
    reference = np.array([1.0, 2.0, 3.0])
    assert indices.standardise(np.array([2.0, 5.0]), reference) == pytest.approx([0.0, 3.0])
    with pytest.raises(ValueError):
        indices.standardise(np.array([1.0]), np.array([4.0, 4.0]))


def test_season_of_assigns_the_year_of_the_preceding_first_of_november():
    out = seasons.season_of(pd.Series(pd.to_datetime(["2020-11-01", "2020-12-31", "2021-01-01", "2021-04-30"])))
    assert out.tolist() == [2020, 2020, 2020, 2020]


def daily(years: int, skip: str | None = None) -> pd.DataFrame:
    dates = pd.date_range("2020-11-01", periods=181 + 365 * (years - 1))
    frame = pd.DataFrame({"region": "A", "date": dates, "rainfall_mm": 1.0})
    return frame[frame["date"].dt.strftime("%Y-%m-%d") != skip] if skip else frame


def test_seasonal_totals_sum_the_days_of_a_complete_season_only():
    out = seasons.seasonal_totals(daily(1))
    assert out.shape == (1, 3) and out.loc[0, "season"] == 2020 and out.loc[0, "total"] == 181.0  # 30+31+31+28+31+30


def test_a_season_with_a_missing_day_is_dropped_and_not_reported_as_dry():
    assert seasons.seasonal_totals(daily(1, skip="2021-02-10")).empty


def test_a_leap_year_season_has_one_more_day():
    dates = pd.date_range("2023-11-01", "2024-04-30")
    out = seasons.seasonal_totals(pd.DataFrame({"region": "A", "date": dates, "rainfall_mm": 1.0}))
    assert out.loc[0, "total"] == 182.0


def test_join_indices_keeps_the_seasons_that_have_an_index():
    totals = pd.DataFrame({"region": ["A", "A"], "season": [2020, 2021], "total": [500.0, 600.0]})
    out = seasons.join_indices(totals, pd.DataFrame({"dmi": [0.3]}, index=[2021]))
    assert out["season"].tolist() == [2021] and out["dmi"].tolist() == [0.3]


def test_the_shipped_rainfall_gives_forty_four_complete_seasons_for_each_of_six_regions():
    from application.agriculture import load

    totals = seasons.seasonal_totals(load.regional_rainfall())
    counts = totals.groupby("region").size()
    assert len(counts) == 6 and (counts == 44).all()
    means = totals.groupby("region")["total"].mean()
    assert means["Dodoma"] == pytest.approx(646, abs=1) and means["Njombe"] == pytest.approx(1154, abs=1)
    assert totals["season"].min() == 1981 and totals["season"].max() == 2025


def test_the_index_cache_is_written_once_and_read_back(tmp_path, monkeypatch):
    from application.agriculture import load

    calls = []
    monkeypatch.setattr(load, "fetch_index", lambda url, timeout=60: calls.append(url) or indices.parse_monthly(TEXT))
    first = load.dipole(tmp_path / "indices.csv")
    again = load.dipole(tmp_path / "indices.csv")
    assert len(calls) == 2 and first.loc[2008, "dmi"] == pytest.approx(
        again.loc[2008, "dmi"]
    )  # two files, one download
