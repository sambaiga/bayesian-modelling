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
