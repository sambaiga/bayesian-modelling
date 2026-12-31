import numpy as np
import pandas as pd

from application.battery import calce


def test_rank_candidates_puts_a_trend_first_and_drops_constant_and_capacity_columns(tmp_path):
    generator = np.random.default_rng(0)
    frames = []
    for cell in ("c1", "c2"):
        cycle = np.arange(40)
        soh = 100 - 0.5 * cycle
        frames.append(
            pd.DataFrame(
                {
                    "BatteryID": cell,
                    "CellType": "CS2",
                    "cycle": cycle,
                    "soh": soh,
                    "capacity": soh / 100,
                    "trend": -soh + generator.normal(scale=2, size=40),
                    "noise": generator.normal(size=40),
                    "constant": 1.0,
                }
            )
        )
    path = tmp_path / "features.parquet"
    pd.concat(frames).to_parquet(path)
    table = calce.rank_candidates(path)
    assert list(table["feature"])[0] == "trend" and "capacity" not in set(table["feature"])
    assert "constant" not in set(table["feature"]) and table["rho"].is_monotonic_decreasing
    assert list(table["rank"]) == list(range(1, len(table) + 1))
