import numpy as np
import pandas as pd
import pytest

from application.battery import eol_study, survival

TINY = {"draws": 60, "tune": 80, "chains": 2}


def cells() -> pd.DataFrame:
    rows = []
    for cell, chemistry, a, b in (
        ("A_1", "A", 3.9, 2.4),
        ("A_2", "A", 3.8, 2.2),
        ("A_3", "A", 3.85, 2.3),
        ("B_1", "B", 3.2, 1.1),
        ("B_2", "B", 3.1, 1.0),
        ("B_3", "B", 3.15, 1.05),
    ):
        cycles = np.arange(8, 1600, 8, dtype=float)
        loss = np.exp(a) * (cycles / 1000.0) ** b + np.random.default_rng(len(cell) + int(a * 10)).normal(
            0, 0.3, len(cycles)
        )
        rows.append(pd.DataFrame({"cell": cell, "CellType": chemistry, "cycle": cycles, "soh": 100.0 - loss}))
    return pd.concat(rows, ignore_index=True)


def test_weibull_predictions_cover_the_running_cells_only_and_stay_above_the_stop(tmp_path):
    table = survival.end_of_life(cells())
    stop = float(table["eol"].median())
    draws = eol_study.weibull_predictions(table, stop, tmp_path, TINY, draws=500)
    running = set(table.loc[table["eol"] > stop, "cell"])
    assert set(draws.columns) == running and 0 < len(running) < len(table)
    assert draws.to_numpy().min() > stop and draws.shape[0] == 500


def test_weibull_predictions_are_empty_when_no_cell_is_running(tmp_path):
    table = survival.end_of_life(cells())
    assert eol_study.weibull_predictions(table, float(table["eol"].max()) + 1, tmp_path, TINY, draws=50).shape[1] == 0


def test_path_predictions_follow_the_cells_that_run_on_and_report_what_was_dropped(tmp_path):
    frame = cells()
    table = survival.end_of_life(frame)
    stop = float(table["eol"].median())
    draws, dropped = eol_study.path_predictions(frame, table, stop, tmp_path, TINY)
    running = set(table.loc[table["eol"] > stop, "cell"])
    assert set(draws.columns) == running and set(dropped["cell"]) == running
    assert dropped["dropped"].between(0.0, 1.0).all()
    assert np.nanmin(draws.to_numpy()) > stop


def test_score_predictions_gives_one_row_for_each_cell_with_the_observed_end_of_life():
    table = survival.end_of_life(cells())
    cell = table["cell"].iloc[0]
    truth = float(table.set_index("cell").loc[cell, "eol"])
    draws = pd.DataFrame({cell: np.linspace(truth - 50, truth + 80, 201), "pad": np.nan})
    scored = eol_study.score_predictions(draws[[cell]], table)
    assert list(scored["cell"]) == [cell] and scored["eol"].iloc[0] == truth
    assert scored["covered"].iloc[0] == 1.0 and scored["error"].iloc[0] == pytest.approx(15.0, abs=1.0)
    padded = pd.DataFrame({cell: np.concatenate([np.linspace(truth - 50, truth + 80, 201), [np.nan] * 20])})
    assert eol_study.score_predictions(padded, table)["median"].iloc[0] == pytest.approx(scored["median"].iloc[0])


def test_summarise_averages_each_method_at_each_stop():
    rows = pd.DataFrame(
        {
            "cell": ["a", "b", "a", "b"],
            "stop": [500, 500, 500, 500],
            "method": ["Path", "Path", "Weibull", "Weibull"],
            "error": [-10.0, 30.0, 100.0, -300.0],
            "covered": [1.0, 0.0, 1.0, 1.0],
            "interval": [20.0, 60.0, 90.0, 110.0],
            "pinball": [5.0, 7.0, 10.0, 30.0],
        }
    )
    out = eol_study.summarise(rows).set_index("method")
    assert out.loc["Path", "median_error"] == pytest.approx(20.0) and out.loc["Path", "bias"] == pytest.approx(10.0)
    assert out.loc["Weibull", "median_error"] == pytest.approx(200.0) and out.loc["Weibull", "bias"] == pytest.approx(
        -100.0
    )
    assert (
        out.loc["Path", "coverage"] == 0.5 and out.loc["Weibull", "pinball"] == 20.0 and out.loc["Path", "cells"] == 2
    )


def test_fits_are_read_from_the_cache_on_a_repeat(tmp_path):
    table = survival.end_of_life(cells())
    stop = float(table["eol"].median())
    first = eol_study.weibull_fit(table, stop, tmp_path, TINY)
    again = eol_study.weibull_fit(table, stop, tmp_path, TINY)
    assert float(first.posterior["alpha"].mean()) == float(again.posterior["alpha"].mean())
    assert (tmp_path / f"weibull-{int(stop)}.nc").exists()


def test_run_scores_both_methods_at_every_stop_and_reports_what_the_path_dropped(tmp_path):
    frame = cells()
    table = survival.end_of_life(frame)
    low, high = float(table["eol"].min()) + 1.0, float(table["eol"].median())
    scores, dropped = eol_study.run(frame, table, (low, high), tmp_path, TINY)
    assert set(scores["method"]) == {"Weibull", "Path"} and set(scores["stop"]) == {low, high}
    for stop in (low, high):
        running = set(table.loc[table["eol"] > stop, "cell"])
        for method in ("Weibull", "Path"):
            assert set(scores[(scores["stop"] == stop) & (scores["method"] == method)]["cell"]) == running
        assert set(dropped[dropped["stop"] == stop]["cell"]) == running
    assert scores["covered"].isin([0.0, 1.0]).all()


def test_run_scores_the_proven_life_and_the_line_when_the_full_record_is_given(tmp_path):
    frame = cells()
    table = survival.end_of_life(frame)
    stop = float(table["eol"].median())
    scores, dropped = eol_study.run(frame, table, (stop,), tmp_path, TINY, full=frame)
    assert set(scores["method"]) == {"Weibull", "Path", "Line", "Proven"}
    proven = scores[scores["method"] == "Proven"]
    assert (proven["median"] == stop).all() and (proven["error"] < 0).all()  # the stop lies below every running life
    expected = 0.1 * (proven["eol"] - stop)  # a rating below the life costs tau for each cycle held back
    assert proven["pinball"].to_numpy() == pytest.approx(expected.to_numpy())
    assert set(dropped["method"]) == {"Path", "Line"}


def test_weibull_b10_matches_the_closed_form_of_each_posterior_draw(tmp_path):
    table = survival.end_of_life(cells())
    stop = float(table["eol"].median())
    idata = eol_study.weibull_fit(table, stop, tmp_path, TINY)
    b10 = eol_study.weibull_b10(idata)
    alpha = idata.posterior["alpha"].stack(s=("chain", "draw")).to_numpy()
    beta = idata.posterior["beta_chem"].stack(s=("chain", "draw")).sel(chemistry="A").to_numpy() * 1000.0
    assert set(b10.columns) == {"A", "B"} and len(b10) == alpha.size
    assert b10["A"].to_numpy() == pytest.approx(beta * (-np.log(0.9)) ** (1 / alpha))


def test_a_tight_shape_prior_is_stored_under_its_own_name_and_narrows_the_prior_lifetimes(tmp_path):
    table = survival.end_of_life(cells())
    stop = float(table["eol"].min()) - 1.0  # no failure seen: the prior decides the shape
    eol_study.weibull_fit(table, stop, tmp_path, TINY, shape_prior=(4.0, 0.1))
    assert (tmp_path / f"weibull-{int(stop)}-shape4-0.1.nc").exists()
    wide = survival.weibull_prior_lifetimes(20000, np.random.default_rng(0), (2.0, 0.5))
    tight = survival.weibull_prior_lifetimes(20000, np.random.default_rng(0), (4.0, 0.1))
    assert np.subtract(*np.quantile(tight, [0.95, 0.05])) < np.subtract(*np.quantile(wide, [0.95, 0.05]))
    with pytest.raises(ValueError, match="shape prior"):
        survival.weibull_model(survival.truncate(table, stop), shape_prior=(0.0, 0.5))


def scores_of(values: dict[tuple[float, str], list[float]]) -> pd.DataFrame:
    rows = [
        {"cell": f"c{i}", "stop": stop, "method": method, "error": 1.0, "covered": 1.0, "interval": 1.0, "pinball": v}
        for (stop, method), vs in values.items()
        for i, v in enumerate(vs)
    ]
    return pd.DataFrame(rows)


def test_summarise_adds_the_total_loss_over_the_running_cells_so_that_stops_can_be_compared():
    summary = eol_study.summarise(scores_of({(500.0, "A"): [10.0, 30.0], (600.0, "A"): [20.0]}))
    at = summary.set_index("stop")
    assert at.loc[500.0, "pinball"] == 20.0 and at.loc[500.0, "total"] == 40.0 and at.loc[600.0, "total"] == 20.0


def test_skill_is_the_share_of_the_reference_loss_that_a_method_removes():
    summary = eol_study.summarise(
        scores_of(
            {
                (500.0, "Proven"): [20.0],
                (500.0, "Line"): [10.0],
                (500.0, "Path"): [40.0],
                (600.0, "Proven"): [8.0],
                (600.0, "Line"): [8.0],
            }
        )
    )
    out = eol_study.skill(summary).set_index(["stop", "method"])["skill"]
    assert out[(500.0, "Line")] == pytest.approx(0.5) and out[(500.0, "Path")] == pytest.approx(-1.0)
    assert out[(600.0, "Line")] == 0.0 and ("Proven" not in out.index.get_level_values("method"))


def test_skill_needs_the_reference_at_every_stop_with_a_loss_above_zero():
    summary = eol_study.summarise(scores_of({(500.0, "Line"): [10.0]}))
    with pytest.raises(ValueError, match="reference"):
        eol_study.skill(summary)
    zero = eol_study.summarise(scores_of({(500.0, "Proven"): [0.0], (500.0, "Line"): [1.0]}))
    with pytest.raises(ValueError, match="reference"):
        eol_study.skill(zero)


def test_observed_quantile_is_the_linear_quantile_of_each_chemistry():
    table = pd.DataFrame({"CellType": ["A"] * 3 + ["B"] * 2, "eol": [500.0, 600.0, 700.0, 900.0, 1000.0]})
    assert eol_study.observed_quantile(table, 0.5) == {"A": 600.0, "B": 950.0}
    assert eol_study.observed_quantile(table, 0.1)["A"] == pytest.approx(520.0)


def test_quote_under_priors_has_a_row_for_each_stop_prior_and_chemistry_and_ordered_intervals(tmp_path):
    table = survival.end_of_life(cells())
    stop = float(table["eol"].median())
    out = eol_study.quote_under_priors(table, (stop,), {"Wide": (1.5, 1.0), "Tight": (4.0, 0.1)}, tmp_path, TINY)
    assert len(out) == 4 and set(out["prior"]) == {"Wide", "Tight"} and set(out["chemistry"]) == {"A", "B"}
    assert ((out["lower"] <= out["median"]) & (out["median"] <= out["upper"])).all() and (out["lower"] > 0).all()


def test_testing_gain_is_the_fall_in_the_total_loss_per_cell_cycle_of_the_step():
    rows = []
    for stop, cells, proven, line in ((500.0, 10, 100.0, 400.0), (600.0, 6, 60.0, 50.0), (700.0, 2, 30.0, 10.0)):
        rows += [
            {"stop": stop, "method": "Proven", "cells": cells, "total": proven},
            {"stop": stop, "method": "Line", "cells": cells, "total": line},
        ]
    out = eol_study.testing_gain(pd.DataFrame(rows), from_stop=600.0)
    assert out["stop"].tolist() == [600.0, 700.0] and out["total"].tolist() == [50.0, 10.0]  # the line from 600
    assert out["gain"].tolist() == pytest.approx([(100.0 - 50.0) / (10 * 100.0), (50.0 - 10.0) / (6 * 100.0)])


def test_testing_gain_needs_both_methods_at_two_stops():
    rows = [
        {"stop": 500.0, "method": "Proven", "cells": 4, "total": 10.0},
        {"stop": 500.0, "method": "Line", "cells": 4, "total": 9.0},
    ]
    with pytest.raises(ValueError, match="at least two"):
        eol_study.testing_gain(pd.DataFrame(rows))
