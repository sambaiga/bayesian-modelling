import numpy as np
import pandas as pd
import pytest

from application.battery import residuals


def plain_autocorrelation(values: np.ndarray, lag: int) -> float:
    """Autocorrelation at one lag by a plain loop, as an oracle."""
    mean = sum(values) / len(values)
    top = sum((values[i] - mean) * (values[i - lag] - mean) for i in range(lag, len(values)))
    return top / sum((v - mean) ** 2 for v in values)


def test_autocorrelation_matches_a_plain_loop():
    values = np.random.default_rng(0).normal(size=40).cumsum()
    result = residuals.autocorrelation(values, 5)
    assert result == pytest.approx([plain_autocorrelation(list(values), lag) for lag in range(1, 6)])


def test_white_noise_has_small_autocorrelation_and_a_random_walk_has_large():
    generator = np.random.default_rng(1)
    noise = residuals.autocorrelation(generator.normal(size=2000), 3)
    walk = residuals.autocorrelation(generator.normal(size=2000).cumsum(), 3)
    assert np.abs(noise).max() < 0.1 and walk[0] > 0.9


def test_autocorrelation_rejects_a_short_or_constant_series():
    with pytest.raises(ValueError):
        residuals.autocorrelation(np.arange(3.0), 3)
    with pytest.raises(ValueError):
        residuals.autocorrelation(np.ones(10), 2)


def test_by_cell_orders_by_cycle_and_reports_the_length_of_each_series():
    frame = pd.DataFrame(
        {
            "cell": ["a"] * 6 + ["b"] * 6,
            "cycle": list(range(6, 0, -1)) * 2,
            "residual": list(range(6, 0, -1)) + [1, -1] * 3,
        }
    )
    table = residuals.by_cell(frame, 2)
    assert set(table["cell"]) == {"a", "b"} and (table["n"] == 6).all() and len(table) == 4
    assert table[(table["cell"] == "b") & (table["lag"] == 1)]["acf"].iloc[0] < 0  # an alternating series
