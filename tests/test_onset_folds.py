import numpy as np
import pandas as pd
import pytest

from application.agriculture import onset_folds as folds

FAST = {"draws": 30, "tune": 30, "chains": 2, "target_accept": 0.9}


def record(seasons: int = 8) -> pd.DataFrame:
    """Two regions, a planted negative slope on the index, one censored season."""
    generator = np.random.default_rng(4)
    rows = []
    for season in range(2000, 2000 + seasons):
        dmi = float(generator.normal())
        for region, level in (("A", 40.0), ("B", 55.0)):
            time = float(level * np.exp(-0.2 * dmi) * generator.weibull(3.0))
            event = time < 92.0
            rows.append(
                {"region": region, "season": season, "time": time if event else 92.0, "event": event, "dmi": dmi}
            )
    return pd.DataFrame(rows)


def test_split_holds_out_one_season_and_orders_its_regions():
    train, held_out = folds.split(record().iloc[::-1], 2003)
    assert 2003 not in set(train["season"]) and len(train) == 14
    assert list(held_out["region"]) == ["A", "B"] and set(held_out["season"]) == {2003}
    with pytest.raises(ValueError, match="not in the table"):
        folds.split(record(), 1990)


def test_leave_one_season_out_returns_one_forecast_row_for_each_held_out_region_season_and_reads_stored_folds(tmp_path):
    table = record()
    result = folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001, 2005])
    assert list(result.frame["season"]) == [2001, 2001, 2005, 2005]
    assert list(result.frame["region"]) == ["A", "B", "A", "B"]
    assert result.draws.shape == (4, 20) and np.all(result.draws > 0)
    assert list(result.diagnostics["season"]) == [2001, 2005]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["forecast-2001.npz", "forecast-2005.npz"]
    again = folds.leave_one_season_out(table, tmp_path, FAST, seed=99, forecast_draws=20, seasons=[2001, 2005])
    assert np.allclose(again.draws, result.draws, rtol=1e-5)  # read from the files: another seed changes nothing


def test_a_stored_fold_with_another_number_of_draws_is_refused(tmp_path):
    table = record()
    folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001])
    with pytest.raises(ValueError, match="stored fold"):
        folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=30, seasons=[2001])


def test_the_index_of_the_held_out_season_is_standardised_with_the_training_seasons():
    table = record()
    train, held_out = folds.split(table, 2002)
    from application.agriculture import onset_model as om

    data = om.prepare(train, held_out)
    per_season = train.drop_duplicates("season")["dmi"].to_numpy()
    expected = (held_out["dmi"].to_numpy() - per_season.mean()) / per_season.std(ddof=1)
    assert np.allclose(data["test_x"], expected)
