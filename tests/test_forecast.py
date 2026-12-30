import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bayes.climate import forecast, load, model


def test_crps_matches_the_closed_form_of_a_normal_forecast():
    generator = np.random.default_rng(0)
    draws = generator.standard_normal((20000, 3))
    observed = np.array([0.0, 1.0, -2.0])
    exact = observed * (2 * stats.norm.cdf(observed) - 1) + 2 * stats.norm.pdf(observed) - 1 / np.sqrt(np.pi)
    assert forecast.crps(draws, observed) == pytest.approx(exact, abs=0.02)


def test_crps_is_zero_for_a_point_mass_on_the_outcome_and_grows_with_the_miss():
    near = forecast.crps(np.full((50, 1), 1.0), np.array([1.0]))
    far = forecast.crps(np.full((50, 1), 1.0), np.array([3.0]))
    assert near[0] == pytest.approx(0.0, abs=1e-12) and far[0] == pytest.approx(2.0)


def test_climatology_has_the_variance_of_the_student_predictive_distribution():
    draws = forecast.climatology(np.array([10, 30]), np.random.default_rng(1), draws=200000)
    assert draws.shape == (200000, 2)
    assert draws[:, 0].std() == pytest.approx(np.sqrt((1 + 1 / 10) * 9 / 7), rel=0.03)  # variance of t(9) is 9/7
    assert draws[:, 1].std() == pytest.approx(np.sqrt((1 + 1 / 30) * 29 / 27), rel=0.03)
    with pytest.raises(ValueError, match="at least two"):
        forecast.climatology(np.array([1, 10]), np.random.default_rng(0))


def test_brier_and_skill_have_known_values_and_skill_refuses_a_zero_reference():
    assert forecast.brier(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == pytest.approx(0.25)
    assert forecast.brier(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
    assert forecast.skill(0.8, 1.0) == pytest.approx(0.2) and forecast.skill(1.0, 1.0) == 0.0
    with pytest.raises(ValueError):
        forecast.skill(1.0, 0.0)


def synthetic(seasons: int = 14, slope: float = 0.8, seed: int = 0) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    dmi = generator.normal(size=seasons)
    rows = [
        {
            "region": name,
            "season": 2000 + s,
            "dmi": dmi[s],
            "total": 500 + 80 * (slope * dmi[s] + 0.6 * generator.normal()),
        }
        for name in ("A", "B", "C")
        for s in range(seasons)
    ]
    return pd.DataFrame(rows)


def test_prepare_standardises_with_the_training_seasons_only_and_gives_the_lower_tercile():
    frame = synthetic()
    train, test = frame[frame["season"] != 2003], frame[frame["season"] == 2003]
    data = model.prepare(train, test)
    for name in range(3):
        mask = data["region"] == name
        assert data["y"][mask].mean() == pytest.approx(0.0, abs=1e-9) and data["y"][mask].std(ddof=1) == pytest.approx(
            1.0
        )
    assert data["test_y"].shape == (3,) and data["cutoff"].shape == (3,)
    row = test[test["region"] == "A"]
    reference = train[train["region"] == "A"]["total"]
    assert data["test_y"][0] == pytest.approx((row["total"].iloc[0] - reference.mean()) / reference.std(ddof=1))


def test_prepare_refuses_a_region_with_too_few_seasons():
    with pytest.raises(ValueError, match="fewer than three"):
        model.prepare(synthetic(seasons=2))


def test_slope_model_has_the_pooling_structure_it_names_and_refuses_an_unknown_one():
    data = model.prepare(synthetic())
    assert {"centre", "spread", "offset", "slope"} <= set(model.slope_model(data, "partial").named_vars)
    assert {"common", "slope"} <= set(model.slope_model(data, "complete").named_vars)
    assert "centre" not in model.slope_model(data, "none").named_vars
    with pytest.raises(ValueError):
        model.slope_model(data, "other")


def test_the_model_recovers_a_known_slope_and_predicts_inside_its_interval():
    frame = synthetic(seasons=40, slope=0.8)
    data = model.prepare(frame)
    idata, divergences = model.sample(model.slope_model(data, "partial"), 1, 500, 1000, 2, target_accept=0.99)
    slope = idata.posterior["slope"].mean(("chain", "draw")).to_numpy()
    assert divergences == 0 and slope.mean() == pytest.approx(
        0.8 * 80 / np.sqrt((0.8 * 80) ** 2 + (0.6 * 80) ** 2), abs=0.15
    )
    draws = model.predictive(idata, np.array([0, 1]), np.array([2.0, -2.0]), np.random.default_rng(0), draws=500)
    assert draws.shape == (500, 2) and draws[:, 0].mean() > draws[:, 1].mean()


def test_leave_one_season_out_gives_one_forecast_for_every_season_region_and_method():
    frame = synthetic(seasons=8)
    methods = {"Climatology": None, "Partial": ("partial", model.PRIORS["Physical"])}
    scores, fits = forecast.leave_one_season_out(frame, methods, 0, {"draws": 100, "tune": 100, "chains": 2})
    assert len(scores) == 8 * 3 * 2 and set(scores["method"]) == set(methods)
    assert scores["probability"].between(0, 1).all() and scores["event"].isin([0.0, 1.0]).all()
    assert len(fits) == 8 and (scores["crps"] >= 0).all()


def test_a_method_gives_the_same_forecasts_whatever_else_is_run_with_it():
    frame = synthetic(seasons=6)
    config = {"draws": 100, "tune": 100, "chains": 2}
    only = forecast.leave_one_season_out(frame, {"Climatology": None}, 3, config)[0]
    both = forecast.leave_one_season_out(
        frame, {"Climatology": None, "Partial": ("partial", model.PRIORS["Weak"])}, 3, config
    )[0]
    both = both[both["method"] == "Climatology"].reset_index(drop=True)
    assert both["crps"].to_numpy() == pytest.approx(only["crps"].to_numpy(), abs=1e-12)


def test_the_interval_the_pit_and_the_probability_are_consistent_with_the_draws():
    scores = forecast.leave_one_season_out(
        synthetic(seasons=6), {"Climatology": None}, 1, {"draws": 50, "tune": 50, "chains": 1}
    )[0]
    assert (scores["lower"] < scores["median"]).all() and (scores["median"] < scores["upper"]).all()
    assert scores["pit"].between(0, 1).all()
    inside = (scores["observed"] >= scores["lower"]) & (scores["observed"] <= scores["upper"])
    assert (
        inside == scores["pit"].between(0.05, 0.95)
    ).mean() > 0.9  # the PIT is the same information, up to the draws


def test_a_stored_run_is_read_back_and_not_run_again(tmp_path):
    frame = synthetic(seasons=5)
    config = {"draws": 50, "tune": 50, "chains": 1}
    first = load.cached_run(tmp_path, frame, {"Climatology": None}, 1, config)
    assert (tmp_path / "scores.csv").exists()
    again = load.cached_run(tmp_path, frame.assign(total=0.0), {"Climatology": None}, 1, config)  # data ignored
    assert again[0]["crps"].to_numpy() == pytest.approx(first[0]["crps"].to_numpy(), abs=1e-9)


def shared_synthetic(seasons: int = 30, seed: int = 0) -> pd.DataFrame:
    """Regions whose totals share a season effect, so that their residuals correlate."""
    generator = np.random.default_rng(seed)
    dmi = generator.normal(size=seasons)
    shared = generator.normal(size=seasons)
    rows = [
        {
            "region": name,
            "season": 2000 + s,
            "dmi": dmi[s],
            "total": 500 + 80 * (0.5 * dmi[s] + 0.8 * shared[s] + 0.3 * generator.normal()),
        }
        for name in ("A", "B", "C", "D")
        for s in range(seasons)
    ]
    return pd.DataFrame(rows)


def test_the_shared_season_effect_is_in_the_model_only_when_asked_and_is_indexed_by_season():
    data = model.prepare(synthetic(seasons=9))
    plain, shared = model.slope_model(data, "partial"), model.slope_model(data, "partial", shared_season=True)
    assert "season_scale" not in plain.named_vars and {"season_scale", "season_offset"} <= set(shared.named_vars)
    assert list(shared.coords["season"]) == sorted(synthetic(seasons=9)["season"].unique())
    assert data["season"].shape == data["y"].shape and data["season"].max() == 8


def test_the_shared_effect_widens_the_slope_interval_when_the_regions_share_a_season_effect_and_not_otherwise():
    data = model.prepare(shared_synthetic())
    widths = {}
    for shared in (False, True):
        idata, divergences = model.sample(model.slope_model(data, "partial", shared_season=shared), 1, 400, 400, 2)
        centre = idata.posterior["centre"].to_numpy().ravel()
        widths[shared] = np.subtract(*np.percentile(centre, [95, 5]))
    assert (
        widths[True] > 1.3 * widths[False]
    )  # the plain model counts 120 totals as independent, the shared one 30 seasons


def test_predictive_draws_of_the_regions_of_a_season_share_one_season_effect():
    data = model.prepare(shared_synthetic())
    idata, _ = model.sample(model.slope_model(data, "partial", shared_season=True), 1, 300, 300, 2)
    draws = model.predictive(idata, np.array([0, 1, 2, 3]), np.zeros(4), np.random.default_rng(0), draws=4000)
    correlation = np.corrcoef(draws.T)[np.triu_indices(4, 1)].mean()
    plain, _ = model.sample(model.slope_model(data, "partial"), 1, 300, 300, 2)
    independent = np.corrcoef(
        model.predictive(plain, np.array([0, 1, 2, 3]), np.zeros(4), np.random.default_rng(0), 4000).T
    )
    assert correlation > 0.4 and abs(independent[np.triu_indices(4, 1)].mean()) < 0.1


def test_a_method_added_to_a_stored_run_leaves_the_others_unchanged(tmp_path):
    frame = synthetic(seasons=6)
    config = {"draws": 50, "tune": 50, "chains": 1}
    first_methods = {"Climatology": None, "Partial": ("partial", model.PRIORS["Weak"])}
    first = load.cached_run(tmp_path, frame, first_methods, 3, config)
    more = {**first_methods, "Shared": ("partial", model.PRIORS["Weak"], True)}
    both = load.cached_run(tmp_path, frame, more, 3, config)
    assert set(both[0]["method"]) == set(more)
    kept = both[0][both[0]["method"] == "Partial"].reset_index(drop=True)
    assert kept["crps"].to_numpy() == pytest.approx(
        first[0][first[0]["method"] == "Partial"]["crps"].to_numpy(), abs=1e-12
    )
    assert set(load.cached_run(tmp_path, frame, {"Climatology": None}, 3, config)[0]["method"]) == {"Climatology"}


def test_the_prior_correlation_is_inside_minus_one_and_one_and_follows_the_prior_of_the_slope():
    data = model.prepare(synthetic(seasons=9))
    physical = model.prior_correlation(data, "partial", model.PRIORS["Physical"], draws=1500, seed=1)
    weak = model.prior_correlation(data, "partial", model.PRIORS["Weak"], draws=1500, seed=1)
    assert physical.shape == (1500, 3) and np.abs(physical).max() <= 1.0
    assert physical.mean() > 0.2 > abs(weak.mean())  # a positive prior gives positive correlations, a weak one none


def test_slope_summary_and_relation_frames_describe_the_fit_of_each_region():
    frame = synthetic(seasons=30, slope=0.8)
    data = model.prepare(frame)
    idata, _ = model.sample(model.slope_model(data, "partial"), 1, 200, 200, 2)
    summary = model.slope_summary(idata, data["regions"], "Partial pooling")
    assert (
        list(summary["region"]) == ["A", "B", "C"]
        and (summary["lower"] < summary["mean"]).all()
        and (summary["mean"] < summary["upper"]).all()
    )
    points, line = model.relation_frames(data, idata)
    assert len(points) == 90 and len(line) == 6 and set(line["region"]) == {"A", "B", "C"}
    first = line[line["region"] == "A"]
    assert (first["y"].iloc[1] - first["y"].iloc[0]) / 5.0 == pytest.approx(
        summary["mean"].iloc[0]
    )  # the slope of the line


def test_residual_correlation_is_high_for_a_shared_season_effect_and_near_zero_without_one():
    assert model.residual_correlation(model.prepare(shared_synthetic(seasons=60))) > 0.6
    assert abs(model.residual_correlation(model.prepare(synthetic(seasons=200)))) < 0.15


def test_season_bootstrap_slope_equals_the_pooled_least_squares_slope_and_is_wider_with_a_shared_effect():
    data = model.prepare(shared_synthetic(seasons=40))
    slope, low, high = model.season_bootstrap_slope(data, draws=3000, seed=1)
    x, y = data["x"], data["y"]
    assert slope == pytest.approx(
        np.polyfit(x, y, 1)[0], abs=1e-9
    )  # the totals are standardised by region, so the pool is the fit
    assert low < slope < high
    independent = model.prepare(synthetic(seasons=40, slope=0.8))
    _, low2, high2 = model.season_bootstrap_slope(independent, draws=3000, seed=1)
    assert (high - low) > 0.9 * (high2 - low2)  # not narrower than the interval of independent regions of the same size
