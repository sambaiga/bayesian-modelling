"""Tests of the stops set by the share of failures, the scoring of the references and the random batches."""

import numpy as np
import pandas as pd
import pytest

from application.battery import stopping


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
    """Stops by failures are the cycle of the kth failure and just before the first."""
    lives = np.array([500.0, 900.0, 700.0, 600.0])
    stops = stopping.stops_by_failures(lives, (0.0, 0.25, 0.5, 0.6, 1.0))
    assert stops[0.0] == 499.0 and stops[0.25] == 500.0 and stops[0.5] == 600.0
    assert stops[0.6] == 700.0  # ceil(0.6 * 4) = 3 failures
    assert stops[1.0] == 900.0


def test_stops_by_failures_reject_an_empty_batch_and_a_share_outside_the_unit_interval():
    """Stops by failures reject an empty batch and a share outside the unit interval."""
    with pytest.raises(ValueError, match="at least one"):
        stopping.stops_by_failures(np.array([]), (0.5,))
    with pytest.raises(ValueError, match="shares"):
        stopping.stops_by_failures(np.array([1.0]), (1.5,))


def test_references_score_both_methods_on_the_running_cells_with_the_failed_count():
    """References score both methods on the running cells with the failed count."""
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
    """References return nothing when every cell has failed."""
    frame, table = cells({"A1": 0.04, "A2": 0.03})
    scores = stopping.references(frame, table, {1.0: float(table["eol"].max())}, draws=100)
    assert scores.empty


def test_random_batches_draw_the_stated_number_of_cells_from_each_group():
    """Random batches draw the stated number of cells from each group."""
    slopes = {f"A{i}": 0.02 + 0.002 * i for i in range(6)} | {f"B{i}": 0.015 + 0.003 * i for i in range(6)}
    frame, table = cells(slopes, noise=0.1, seed=1)
    out = stopping.random_batches(frame, table, size=4, repeats=5, shares=(0.0, 0.5), seed=2, draws=200)
    assert set(out["group"]) == {"A", "B"} and out["batch"].nunique() == 10
    assert out.groupby("batch")["cell"].apply(lambda s: s.str[0].nunique()).max() == 1  # a batch stays in its group
    with pytest.raises(ValueError, match="at least"):
        stopping.random_batches(frame, table, size=9, repeats=1, shares=(0.5,))


def test_skill_by_share_sums_the_losses_before_taking_the_ratio():
    """Skill by share sums the losses before taking the ratio."""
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


def test_batch_skills_give_the_spread_of_the_skill_over_batches():
    """Batch skills give the spread of the skill over batches."""
    rows = []
    for batch, (proven, line) in enumerate(((10.0, 5.0), (10.0, 20.0), (10.0, 30.0), (10.0, 40.0))):
        rows += [
            {"batch": batch, "share": 0.5, "method": "Proven", "pinball": proven},
            {"batch": batch, "share": 0.5, "method": "Line", "pinball": line},
        ]
    out = stopping.batch_skills(pd.DataFrame(rows))
    assert out.loc[0, "batches"] == 4 and out.loc[0, "better"] == 0.25  # only the first batch has a positive skill
    assert out.loc[0, "median"] == pytest.approx(np.median([0.5, -1.0, -2.0, -3.0]))
    assert out.loc[0, "lower"] <= out.loc[0, "median"] <= out.loc[0, "upper"]


def test_case_summary_counts_the_cells_where_the_method_wins_and_where_its_median_is_too_long():
    """Case summary counts the cells where the method wins and where its median is too long."""
    rows = []
    for cell, (proven, line, error) in {"a": (10.0, 5.0, -3.0), "b": (10.0, 50.0, 80.0), "c": (4.0, 9.0, 20.0)}.items():
        rows += [
            {"cell": cell, "share": 0.5, "method": "Proven", "pinball": proven, "error": -50.0},
            {"cell": cell, "share": 0.5, "method": "Line", "pinball": line, "error": error},
        ]
    out = stopping.case_summary(pd.DataFrame(rows))
    assert out.loc[0, "cases"] == 3 and out.loc[0, "better"] == pytest.approx(1 / 3)
    assert out.loc[0, "too_long"] == pytest.approx(2 / 3)


def test_by_group_stops_each_group_at_its_own_share_of_failures():
    """By group stops each group at its own share of failures."""
    slopes = {"A1": 0.04, "A2": 0.03, "A3": 0.02, "B1": 0.01, "B2": 0.008, "B3": 0.006}
    frame, table = cells(slopes, length=3500)
    out = stopping.by_group(frame, table, (0.0, 0.34), draws=200)
    assert set(out["group"]) == {"A", "B"}
    a = out[(out["group"] == "A") & (out["share"] == 0.34)]
    b = out[(out["group"] == "B") & (out["share"] == 0.34)]
    assert a["stop"].to_numpy() == pytest.approx(
        20.0 / 0.03
    )  # a share of 0.34 of 3 cells is 2 failures: the second life
    assert b["stop"].to_numpy() == pytest.approx(20.0 / 0.008)
    assert (a["failed"] == 2).all() and (b["failed"] == 2).all()
