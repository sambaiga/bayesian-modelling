import numpy as np
import pandas as pd
import pytest

from application.battery import baseline, survival


def make(slopes: dict[str, float], knee: dict[str, float] | None = None, noise: float = 0.0, seed: int = 0):
    """Cells whose loss rises linearly (and faster after a knee), recorded every cycle to 1,400."""
    rng = np.random.default_rng(seed)
    rows = []
    for cell, slope in slopes.items():
        cycles = np.arange(1, 1401)
        loss = slope * cycles
        if knee and cell in knee:
            loss = loss + slope * 2 * np.clip(cycles - knee[cell], 0, None)
        loss = loss + rng.normal(0, noise, cycles.size)
        rows.append(pd.DataFrame({"cell": cell, "CellType": cell[0], "cycle": cycles, "soh": 100.0 - loss}))
    return pd.concat(rows, ignore_index=True)


def test_proven_life_is_the_stop_for_each_running_cell_only():
    frame = make({"A_1": 0.04, "A_2": 0.02})  # crossing 20 / slope: 500 and 1,000
    table = survival.end_of_life(frame)
    out = baseline.proven_life(table, 700)
    assert list(out.columns) == ["A_2"] and out["A_2"].tolist() == [700.0]
    assert baseline.proven_life(table, 1200).empty


def test_effective_size_is_n_for_white_noise_and_small_for_a_random_walk():
    rng = np.random.default_rng(0)
    n_white, r_white = baseline.effective_size(rng.normal(size=5000))
    n_walk, r_walk = baseline.effective_size(np.cumsum(rng.normal(size=5000)))
    assert n_white > 4000 and r_white < 0.05
    assert n_walk < 200 and r_walk > 0.95
    assert baseline.effective_size(np.zeros(10)) == (10.0, 0.0)


def test_effective_size_does_not_grow_for_negatively_correlated_residuals():
    alternating = np.tile([1.0, -1.0], 50)
    n_eff, r = baseline.effective_size(alternating)
    assert r == 0.0 and n_eff == 100.0


def test_line_draws_recover_the_crossing_of_a_noiseless_straight_line():
    frame = make({"A_1": 0.04, "A_2": 0.02, "B_1": 0.0145})  # crossings 500, 1,000 and 1,379, all inside the record
    table = survival.end_of_life(frame)
    draws, dropped = baseline.line_draws(frame, table, 400, window=100, draws=500, seed=1)
    assert set(draws.columns) == {"A_1", "A_2", "B_1"}  # all three are running at 400
    assert draws["A_1"].median() == pytest.approx(500.0, abs=1.0)
    assert draws["A_2"].median() == pytest.approx(1000.0, abs=1.0)
    assert draws["B_1"].median() == pytest.approx(1379.0, abs=2.0)
    assert (draws.dropna() > 400).all().all() and (dropped["dropped"] == 0).all()


def test_line_draws_widen_with_noise_and_with_autocorrelation():
    frame = make({"A_1": 0.02}, noise=0.3, seed=2)
    table = pd.DataFrame({"cell": ["A_1"], "CellType": ["A"], "eol": [1000.0]})
    draws, _ = baseline.line_draws(frame, table, 600, draws=4000, seed=3)
    width = np.diff(np.quantile(draws["A_1"].dropna(), [0.05, 0.95]))[0]
    assert 10 < width < 800
    smooth = frame.copy()
    smooth["soh"] = smooth["soh"] + np.sin(smooth["cycle"] / 15.0)  # slowly varying residual
    wide, _ = baseline.line_draws(smooth, table, 600, draws=4000, seed=3)
    assert np.diff(np.quantile(wide["A_1"].dropna(), [0.05, 0.95]))[0] > 2 * width


def test_line_draws_drop_cells_whose_loss_is_flat_and_report_the_share():
    frame = make({"A_1": 0.0}, noise=0.2, seed=4)
    table = pd.DataFrame({"cell": ["A_1"], "CellType": ["A"], "eol": [5000.0]})
    draws, dropped = baseline.line_draws(frame, table, 600, draws=1000, seed=5)
    assert 0.3 < dropped["dropped"].iloc[0] <= 1.0  # half the draws have a slope that is not positive
    assert draws["A_1"].dropna().size == round(1000 * (1 - dropped["dropped"].iloc[0]))


def test_line_draws_need_a_window_of_at_least_five_cycles():
    with pytest.raises(ValueError, match="five cycles"):
        baseline.line_draws(make({"A_1": 0.02}), pd.DataFrame({"cell": ["A_1"], "eol": [900.0]}), 500, window=3)


def test_the_slope_ratio_is_two_after_a_knee_that_doubles_the_slope_and_one_without():
    slopes = {"A_1": 0.02, "B_1": 0.02}
    frame = make(slopes, knee={"A_1": 300})  # slope 0.06 after cycle 300
    table = survival.end_of_life(frame)
    out = baseline.slope_ratio(frame, table, 250).set_index("cell")
    assert out.loc["B_1", "ratio"] == pytest.approx(1.0, abs=1e-6)
    assert out.loc["A_1", "ratio"] == pytest.approx(3.0, abs=1e-6)  # 0.02 + 2 * 0.02 = 0.06 against 0.02


def test_fitted_lines_give_the_loss_slope_and_crossing_of_a_noiseless_line_at_each_stop():
    frame = make({"A_1": 0.04, "B_1": 0.0})
    out = baseline.fitted_lines(frame, "A_1", (300, 400), window=50)
    assert out["loss0"].tolist() == pytest.approx([12.0, 16.0]) and out["slope"].tolist() == pytest.approx([0.04, 0.04])
    assert out["crossing"].tolist() == pytest.approx([500.0, 500.0])
    flat = baseline.fitted_lines(frame, "B_1", (300,), window=50)
    assert flat["crossing"].iloc[0] > 1e9  # a loss that does not grow never crosses (inf for a slope at or below zero)
