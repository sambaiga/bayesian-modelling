"""The expense and value of end-of-life probabilities grouped by strategy and number of cycles seen."""

import numpy as np
import pandas as pd
import pytest

from application.battery import decision


def _plain_loop(probability, event, ratio):
    """Mean expense and relative economic value of a retire-above-ratio rule, by the textbook definition."""
    expense = np.mean([ratio if p > ratio else float(e) for p, e in zip(probability, event, strict=True)])
    base = float(np.mean(event))
    climate = min(ratio, base)
    perfect = base * ratio
    return expense, (climate - expense) / (climate - perfect)


def test_value_frame_agrees_with_a_plain_loop_for_every_strategy_and_window():
    generator = np.random.default_rng(4)
    count = 200
    windows = pd.DataFrame(
        {
            "strategy": np.repeat(["pooled", "partial"], count // 2),
            "cycles_seen": np.tile([50, 100], count // 2),
            "soh": generator.uniform(70.0, 100.0, count),
            "p_below": generator.uniform(0.0, 1.0, count),
        }
    )
    ratios = np.array([0.2, 0.5, 0.8])
    out = decision.value_frame(windows, ratios, threshold=85.0)
    assert len(out) == 2 * 2 * len(ratios)
    for row in out.itertuples():
        rows = windows[(windows["strategy"] == row.strategy) & (windows["cycles_seen"] == row.cycles_seen)]
        expense, value = _plain_loop(rows["p_below"], rows["soh"] < 85.0, row.ratio)
        assert row.expense == pytest.approx(expense)
        assert row.value == pytest.approx(value)


def test_climatology_acts_on_the_training_rate_and_not_on_the_rate_of_the_scored_cycles():
    generator = np.random.default_rng(6)
    count = 400
    windows = pd.DataFrame(
        {
            "strategy": "pooled",
            "cycles_seen": 50,
            "soh": generator.uniform(70.0, 100.0, count),
            "p_below": generator.uniform(0.0, 1.0, count),
        }
    )
    events = (windows["soh"] < 85.0).to_numpy()
    ratio, training_rate = 0.4, 0.7  # the scored rate is about 0.5: above the ratio too, so use a rate below it
    low_rate = 0.1
    out = decision.value_frame(windows, np.array([ratio]), threshold=85.0, reference_rate=low_rate)
    expense = np.mean([ratio if p > ratio else float(e) for p, e in zip(windows["p_below"], events, strict=True)])
    base = events.mean()
    climate = ratio if low_rate > ratio else base  # climatology never acts, so it pays the events that occur
    assert out["value"].iloc[0] == pytest.approx((climate - expense) / (climate - base * ratio))
    default = decision.value_frame(windows, np.array([ratio]), threshold=85.0)
    assert training_rate > ratio > low_rate and out["value"].iloc[0] != pytest.approx(default["value"].iloc[0])
