import numpy as np
import pandas as pd
import pytest

from application.agriculture import onset_model as om, onset_tables as tables


def season_table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for region in ("A", "B"):
        for season in range(2000, 2030):
            index = rng.normal()
            time = float(np.clip(np.exp(3.6 - 0.2 * index + rng.normal(0, 0.3)), 1, 92))
            rows.append({"region": region, "season": season, "time": time, "event": season % 10 != 0, "dmi": index})
    return pd.DataFrame(rows)


def test_the_regional_climatology_has_one_row_for_each_region_and_prints_the_share_without_an_onset():
    table = season_table()
    html = tables.regional_climatology(table, np.arange(1, 93, dtype=float)).as_raw_html()
    assert "10.0%" in html  # three of thirty seasons of each region have no onset
    assert html.count("<td") == 2 * 5 and "#0369A1" in html


def test_the_slope_updates_print_the_least_squares_slope_of_the_data_with_a_true_minus_sign():
    table = season_table()
    html = tables.slope_updates(table, {"Physical": (-0.15, 0.15)}, {"Both": None}).as_raw_html()
    assert "−" in html and "Physical" in html and "Both, 54 onsets" in html


def test_the_prior_table_states_the_slope_prior_that_the_model_uses():
    centre, spread = om.PRIORS["Physical"]
    html = tables.survival_priors().as_raw_html()
    assert f"Normal(−{abs(centre)}, {spread}²)" in html


def test_the_refit_table_groups_the_passes_and_formats_counts_with_a_thousands_separator():
    report = pd.DataFrame(
        {
            "season": [2010],
            "divergences_first": [1000],
            "r_hat_first": [1.536],
            "ess_first": [7.0],
            "divergences_refit": [0],
            "r_hat_refit": [1.007],
            "ess_refit": [691.0],
        }
    )
    html = tables.refits(report).as_raw_html()
    assert "1,000" in html and "1.536" in html and "First pass" in html and "After the refit" in html


def test_the_value_summary_reads_each_ratio_and_refuses_one_that_is_missing():
    grid = pd.DataFrame(
        {
            "ratio": [10.0, 30.0],
            "climatology_loss": [9.28, 23.41],
            "forecast_loss": [9.37, 20.8],
            "value": [-0.01, 0.111],
            "lower": [-0.042, 0.063],
            "upper": [0.022, 0.16],
        }
    )
    html = tables.value_summary(grid, (10.0, 30.0)).as_raw_html()
    assert "30 to 1" in html and "0.111" in html and "−0.042 to 0.022" in html
    with pytest.raises(ValueError, match="not in the grid"):
        tables.value_summary(grid, (60.0,))


def test_the_advice_table_has_a_row_for_each_region_with_both_states_side_by_side():
    guide = pd.DataFrame(
        {
            "region": ["A", "A"],
            "state": ["Positive dipole", "Negative dipole"],
            "best_day": [57.0, 71.0],
            "plateau_from": [46.0, 54.0],
            "plateau_to": [68.0, 85.0],
            "after_window": [0.136, 0.432],
        }
    )
    html = tables.advice(guide).as_raw_html()
    assert "46 to 68" in html and "54 to 85" in html and "13.6%" in html and "43.2%" in html


def test_the_regional_summary_gives_numbers_that_the_table_prints():
    table = season_table()
    days = np.arange(1, 93, dtype=float)
    summary = tables.regional_summary(table, days)
    assert summary["region"].tolist() == ["A", "B"] and summary["after_window"].tolist() == pytest.approx([0.1, 0.1])
    assert (summary["plateau_from"] <= summary["best_day"]).all() and (
        summary["best_day"] <= summary["plateau_to"]
    ).all()
    assert f"{summary['best_day'][0]:.0f}" in tables.regional_climatology(table, days).as_raw_html()


def test_the_slope_update_frame_holds_one_row_for_each_set_of_regions_and_prior_with_the_prior_share():
    frame = tables.slope_update_frame(
        season_table(), {"Physical": (-0.15, 0.15), "Weak": (0.0, 0.5)}, {"Both": None, "A": "A"}
    )
    assert frame[["data", "prior"]].to_numpy().tolist() == [
        ["Both", "Physical"],
        ["Both", "Weak"],
        ["A", "Physical"],
        ["A", "Weak"],
    ]
    assert (frame["prior_share"].between(0, 1)).all() and frame.loc[0, "spread"] == 0.15
    assert frame.loc[frame["data"] == "A", "points"].tolist() == [27, 27]
