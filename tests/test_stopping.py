import numpy as np
import pandas as pd
import pytest

from bayes import stopping


def cells(slopes: dict[str, float], noise: float = 0.0, seed: int = 0, length: int = 1500):
    rng = np.random.default_rng(seed)
    rows, lives = [], []
    for cell, slope in slopes.items():
        cycle = np.arange(1, length + 1)
        loss = slope * cycle + rng.normal(0, noise, cycle.size)
        rows.append(pd.DataFrame({"cell": cell, "cycle": cycle, "soh": 100.0 - loss}))
        lives.append({"cell": cell, "CellType": cell[0], "eol": 20.0 / slope})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(lives)


def test_stops_by_failures_are_the_cycle_of_the_kth_failure_and_just_before_the_first():
    lives = np.array([500.0, 900.0, 700.0, 600.0])
    stops = stopping.stops_by_failures(lives, (0.0, 0.25, 0.5, 0.6, 1.0))
    assert stops[0.0] == 499.0 and stops[0.25] == 500.0 and stops[0.5] == 600.0
    assert stops[0.6] == 700.0  # ceil(0.6 * 4) = 3 failures
    assert stops[1.0] == 900.0


def test_stops_by_failures_reject_an_empty_batch_and_a_share_outside_the_unit_interval():
    with pytest.raises(ValueError, match="at least one"):
        stopping.stops_by_failures(np.array([]), (0.5,))
    with pytest.raises(ValueError, match="shares"):
        stopping.stops_by_failures(np.array([1.0]), (1.5,))


def test_references_score_both_methods_on_the_running_cells_with_the_failed_count():
    frame, table = cells({"A1": 0.04, "A2": 0.03, "A3": 0.02, "A4": 0.0125})  # lives 500, 667, 1000, 1600
    stops = stopping.stops_by_failures(table["eol"].to_numpy(), (0.0, 0.5))
    scores = stopping.references(frame, table, stops, draws=300)
    at = scores[scores["share"] == 0.5]
    assert set(at["method"]) == {"Line", "Proven"} and (at["failed"] == 2).all()
    assert set(at["cell"]) == {"A3", "A4"}  # the cells still running when two have failed
    proven = at[at["method"] == "Proven"].set_index("cell")
    assert proven.loc["A3", "pinball"] == pytest.approx(0.1 * (1000.0 - stops[0.5]))
    line = at[at["method"] == "Line"].set_index("cell")
    assert line.loc["A3", "median"] == pytest.approx(1000.0, abs=1.0)  # a noiseless line finds the crossing
    assert line.loc["A3", "pinball"] < proven.loc["A3", "pinball"]


def test_references_return_nothing_when_every_cell_has_failed():
    frame, table = cells({"A1": 0.04, "A2": 0.03})
    scores = stopping.references(frame, table, {1.0: float(table["eol"].max())}, draws=100)
    assert scores.empty


def test_random_batches_draw_the_stated_number_of_cells_from_each_group():
    slopes = {f"A{i}": 0.02 + 0.002 * i for i in range(6)} | {f"B{i}": 0.015 + 0.003 * i for i in range(6)}
    frame, table = cells(slopes, noise=0.1, seed=1)
    out = stopping.random_batches(frame, table, size=4, repeats=5, shares=(0.0, 0.5), seed=2, draws=200)
    assert set(out["group"]) == {"A", "B"} and out["batch"].nunique() == 10
    assert out.groupby("batch")["cell"].apply(lambda s: s.str[0].nunique()).max() == 1  # a batch stays in its group
    with pytest.raises(ValueError, match="at least"):
        stopping.random_batches(frame, table, size=9, repeats=1, shares=(0.5,))


def test_skill_by_share_sums_the_losses_before_taking_the_ratio():
    scores = pd.DataFrame(
        {
            "share": [0.5] * 4,
            "method": ["Proven", "Proven", "Line", "Line"],
            "pinball": [10.0, 30.0, 5.0, 5.0],
        }
    )
    out = stopping.skill_by_share(scores)
    assert out.loc[0, "skill"] == pytest.approx(1 - 10.0 / 40.0)  # not the mean of 0.5 and 0.83
    assert out.loc[0, "cells"] == 2 and out.loc[0, "reference"] == 20.0 and out.loc[0, "method"] == 5.0
