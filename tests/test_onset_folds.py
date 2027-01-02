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
    assert list(result.diagnostics.columns) == ["season", *folds.REPORT_KEYS]
    assert result.diagnostics["bfmi_min"].between(0.0, 5.0).all()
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


def test_a_fold_stored_before_the_energy_check_was_kept_reads_with_a_missing_bfmi(tmp_path):
    table = record()
    folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001])
    stored = np.load(tmp_path / "forecast-2001.npz")
    np.savez(tmp_path / "forecast-2001.npz", forecast=stored["forecast"], report=stored["report"][:3])
    again = folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001])
    assert np.isnan(again.diagnostics["bfmi_min"]).all() and again.diagnostics["divergences"].notna().all()


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ({"divergences": 0, "r_hat": 1.005, "ess_bulk": 900.0, "bfmi_min": 0.9}, False),
        ({"divergences": 1, "r_hat": 1.005, "ess_bulk": 900.0, "bfmi_min": 0.9}, True),
        ({"divergences": 0, "r_hat": 1.011, "ess_bulk": 900.0, "bfmi_min": 0.9}, True),
        ({"divergences": 0, "r_hat": 1.005, "ess_bulk": 399.0, "bfmi_min": 0.9}, True),
        ({"divergences": 0, "r_hat": 1.005, "ess_bulk": 900.0, "bfmi_min": 0.2}, True),
        ({"divergences": 0, "r_hat": 1.005, "ess_bulk": 900.0, "bfmi_min": float("nan")}, False),
    ],
)
def test_a_fold_fails_on_a_divergence_a_high_rhat_a_low_ess_or_a_low_bfmi_and_not_on_a_missing_bfmi(report, expected):
    assert folds.failed(report) is expected


def test_refit_failed_replaces_a_failing_fold_once_and_keeps_both_reports(tmp_path, monkeypatch):
    table = record()
    folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001, 2005])
    stored = np.load(tmp_path / "forecast-2005.npz")
    np.savez(tmp_path / "forecast-2005.npz", forecast=stored["forecast"], report=np.array([1000.0, 1.5, 7.0, 0.1]))
    monkeypatch.setattr(folds, "failed", lambda report: report["divergences"] > 100)
    frame = folds.refit_failed(table, tmp_path, FAST, seed=1, forecast_draws=20)
    assert list(frame["season"]) == [2005]
    assert frame["divergences_first"].iloc[0] == 1000 and frame["r_hat_first"].iloc[0] == 1.5
    assert frame["target_accept_refit"].iloc[0] == folds.REFIT_TARGET_ACCEPT
    assert np.load(tmp_path / "forecast-2005.npz")["report"][0] < 100  # the refitted fold is in the file
    again = folds.refit_failed(table, tmp_path, FAST, seed=1, forecast_draws=20)
    assert list(again["season"]) == [2005]  # a season in refits.csv is not refitted again


def test_refit_failed_refuses_a_fold_that_still_fails(tmp_path, monkeypatch):
    table = record()
    folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001])
    monkeypatch.setattr(folds, "failed", lambda report: True)
    with pytest.raises(ValueError, match="still fail"):
        folds.refit_failed(table, tmp_path, FAST, seed=1, forecast_draws=20)


def test_refit_failed_runs_a_longer_chain_when_the_first_refit_still_fails_and_saves_the_passing_folds(
    tmp_path, monkeypatch
):
    table = record()
    folds.leave_one_season_out(table, tmp_path, FAST, seed=1, forecast_draws=20, seasons=[2001, 2005])
    for season in (2001, 2005):
        stored = np.load(tmp_path / f"forecast-{season}.npz")
        np.savez(
            tmp_path / f"forecast-{season}.npz", forecast=stored["forecast"], report=np.array([9.0, 1.5, 7.0, 0.1])
        )
    tunes = []
    real = folds.fit_fold

    def spy(table, season, settings, seed, forecast_draws):
        tunes.append((season, settings["tune"]))
        forecast, report = real(table, season, settings, seed, forecast_draws)
        return forecast, {**report, "divergences": 0.0 if season == 2001 or settings["tune"] > FAST["tune"] else 9.0}

    monkeypatch.setattr(folds, "fit_fold", spy)
    monkeypatch.setattr(folds, "failed", lambda report: report["divergences"] > 0)
    folds.refit_failed(table, tmp_path, FAST, seed=1, forecast_draws=20)
    assert (2005, 2 * FAST["tune"]) in tunes and (2001, 2 * FAST["tune"]) not in tunes
    assert list(pd.read_csv(tmp_path / "refits.csv")["season"]) == [2001, 2005]
