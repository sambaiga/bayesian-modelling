import numpy as np
import pandas as pd
import pytest
from scipy.stats import weibull_min
import xarray as xr

from application.agriculture import model as totals, onset_model as om
from bayes import inference


def records(regions: int = 2, seasons: int = 12, seed: int = 0, censored: float = 0.25) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    rows = []
    for region in "ABCDEF"[:regions]:
        for season in range(2000, 2000 + seasons):
            event = bool(generator.random() > censored)
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "time": float(generator.integers(5, 92)) if event else 92.0,
                    "event": event,
                    "dmi": float(np.sin(season)),
                }
            )
    return pd.DataFrame(rows)


def test_prepare_orders_by_region_and_season_and_standardises_the_index_with_the_training_seasons():
    frame = records().sample(frac=1.0, random_state=1)  # shuffled input
    data = om.prepare(frame)
    assert data["regions"] == ["A", "B"] and data["seasons"] == list(range(2000, 2012))
    assert list(data["region"]) == [0] * 12 + [1] * 12 and list(data["season"]) == list(range(12)) * 2
    per_season = frame.drop_duplicates("season").sort_values("season")["dmi"].to_numpy()
    assert data["x"][:12] == pytest.approx((per_season - per_season.mean()) / per_season.std(ddof=1))
    assert data["x"][:12] == pytest.approx(data["x"][12:])  # the same index in every region


def test_prepare_standardises_the_test_rows_with_the_training_statistics_only():
    train, test = records(seasons=12), records(seasons=1, seed=5).assign(season=2050, dmi=3.0)
    data = om.prepare(train, test)
    reference = train.drop_duplicates("season")["dmi"].to_numpy()
    assert data["test_x"] == pytest.approx([(3.0 - reference.mean()) / reference.std(ddof=1)] * 2)
    assert list(data["test_region"]) == [0, 1]


def test_prepare_refuses_a_short_region_a_season_with_two_indices_and_an_unknown_test_region():
    with pytest.raises(ValueError, match="fewer than three"):
        om.prepare(records(seasons=2))
    clash = records()
    clash.loc[0, "dmi"] = 99.0
    with pytest.raises(ValueError, match="one value of the index"):
        om.prepare(clash)
    with pytest.raises(ValueError, match="not in the training data"):
        om.prepare(records(), records(seasons=1).assign(region="Z"))


def test_the_likelihood_is_the_density_for_an_onset_and_the_survival_function_for_a_censored_season():
    data = om.prepare(records())
    model = om.onset_model(data, "complete")
    point = model.initial_point()
    point.update(
        {
            "shape_log__": np.log(2.2),
            "level": -0.1,
            "level_spread_log__": np.log(0.2),
            "level_offset": np.array([0.5, -0.7]),
            "common": -0.3,
        }
    )
    logp = float(model.compile_logp(vars=[model["time"]], sum=True)(point))
    scale = np.exp((-0.1 + 0.2 * np.array([0.5, -0.7]))[data["region"]] - 0.3 * data["x"])
    time = data["time"] / om.SCALE
    by_hand = np.where(
        data["event"], weibull_min.logpdf(time, 2.2, scale=scale), weibull_min.logsf(time, 2.2, scale=scale)
    ).sum()
    assert logp == pytest.approx(by_hand, abs=1e-9)
    # a model that treated the censored times as onsets would give a different value
    wrong = np.where(True, weibull_min.logpdf(time, 2.2, scale=scale), 0.0).sum()
    assert abs(logp - wrong) > 1.0


def test_the_pooling_levels_differ_in_what_they_sample_and_an_unknown_level_is_refused():
    data = om.prepare(records())
    assert {"centre", "spread", "offset"} <= set(om.onset_model(data, "partial").named_vars)
    assert "common" in om.onset_model(data, "complete").named_vars
    assert "centre" not in om.onset_model(data, "none").named_vars
    assert "season_scale" in om.onset_model(data, "partial", shared_season=True).named_vars
    with pytest.raises(ValueError, match="pooling must be"):
        om.onset_model(data, "some")


def fit_like(slope: float, shape: float = 2.5, season_scale: float | None = None, level: float = np.log(0.8)) -> object:
    draws, regions = 400, ["A", "B"]
    base = {
        "intercept": (("chain", "draw", "region"), np.full((1, draws, 2), level)),
        "slope": (("chain", "draw", "region"), np.full((1, draws, 2), slope)),
        "shape": (("chain", "draw"), np.full((1, draws), shape)),
    }
    if season_scale is not None:
        base["season_scale"] = (("chain", "draw"), np.full((1, draws), season_scale))
    posterior = xr.Dataset(base, coords={"chain": [0], "draw": np.arange(draws), "region": regions})
    return inference.make(posterior=posterior)


def test_the_predictive_median_follows_the_weibull_median_and_moves_with_the_index():
    generator = np.random.default_rng(0)
    idata = fit_like(slope=-0.3)
    draws = om.predictive(idata, np.array([0, 0]), np.array([0.0, 1.0]), generator, draws=200_000)
    median0 = om.SCALE * 0.8 * np.log(2.0) ** (1 / 2.5)
    assert np.median(draws[:, 0]) == pytest.approx(median0, rel=0.02)
    assert np.median(draws[:, 1]) == pytest.approx(median0 * np.exp(-0.3), rel=0.02)
    assert draws.shape == (200_000, 2) and (draws > 0).all()


def test_a_shared_season_effect_is_one_draw_for_all_regions_of_a_season():
    generator = np.random.default_rng(0)
    idata = fit_like(slope=0.0, season_scale=0.5)
    draws = np.log(om.predictive(idata, np.array([0, 1]), np.array([0.0, 0.0]), generator, draws=20_000))
    assert np.corrcoef(draws[:, 0], draws[:, 1])[0, 1] > 0.3  # the regions of a season move together
    none = np.log(om.predictive(fit_like(slope=0.0), np.array([0, 1]), np.array([0.0, 0.0]), generator, draws=20_000))
    assert abs(np.corrcoef(none[:, 0], none[:, 1])[0, 1]) < 0.05


def test_days_per_deviation_is_the_change_of_the_median_for_one_standard_deviation():
    change = om.days_per_deviation(fit_like(slope=-0.3))
    median0 = om.SCALE * 0.8 * np.log(2.0) ** (1 / 2.5)
    assert change.shape == (400, 2) and change[0, 0] == pytest.approx(median0 * (np.exp(-0.3) - 1.0))
    assert (change < 0).all()


def test_prior_times_are_positive_days_of_the_right_magnitude_for_a_season_of_average_index():
    times = om.prior_times(om.prepare(records()), "partial", om.PRIORS["Physical"], draws=500, seed=1)
    assert times.shape == (500, 2) and (times > 0).all()
    assert 10 < np.median(times) < 150


def test_a_censored_fit_recovers_the_slope_that_generated_the_data_and_keeps_the_late_seasons():
    generator = np.random.default_rng(4)
    regions, seasons, truth = 3, 40, -0.4
    rows = []
    for region in "ABC"[:regions]:
        for season in range(seasons):
            x = float(np.sin(season * 1.3))
            scale = 0.9 * np.exp(truth * x)
            time = om.SCALE * scale * generator.weibull(2.5)
            rows.append(
                {"region": region, "season": season, "dmi": x, "time": min(time, 92.0), "event": bool(time < 92.0)}
            )
    frame = pd.DataFrame(rows)
    data = om.prepare(frame)
    idata, divergences = totals.sample(om.onset_model(data, "partial"), seed=1, draws=300, tune=300, chains=2)
    slope = inference.dataset(idata)["centre"].to_numpy().ravel()
    assert divergences <= 5
    # the slope is on the standardised index, so its truth is truth * the standard deviation of x
    scale_back = float(np.std(frame.drop_duplicates("season")["dmi"], ddof=1))
    low, high = np.percentile(slope, [2.5, 97.5])
    assert low < truth * scale_back < high
    assert frame["event"].mean() < 1.0  # some seasons were censored


def simulated(truth: float, seasons: int = 60, seed: int = 4) -> dict:
    generator = np.random.default_rng(seed)
    rows = []
    for region in "ABC":
        for season in range(seasons):
            x = float(np.sin(season * 1.3))
            time = om.SCALE * 0.9 * np.exp(truth * x) * generator.weibull(2.5)
            rows.append(
                {"region": region, "season": season, "dmi": x, "time": min(time, 92.0), "event": bool(time < 92.0)}
            )
    return om.prepare(pd.DataFrame(rows))


def test_the_season_bootstrap_recovers_the_planted_slope_and_is_reproducible():
    data = simulated(-0.4)
    spread = float(np.std(np.sin(np.arange(60) * 1.3), ddof=1))
    estimate, low, high = om.season_bootstrap_slope(data, draws=200, seed=1)
    assert estimate == pytest.approx(-0.4 * spread, abs=0.06) and low < estimate < high
    assert low < -0.4 * spread < high
    assert om.season_bootstrap_slope(data, draws=20, seed=3) == om.season_bootstrap_slope(data, draws=20, seed=3)


def test_the_season_bootstrap_interval_is_wider_when_seasons_share_an_effect_than_when_regions_are_independent():
    generator = np.random.default_rng(8)

    def data_with(shared: float) -> dict:
        rows = []
        effect = generator.normal(0.0, shared, 40)
        for region in "ABCD":
            for season in range(40):
                x = float(generator.normal())
                scale = 0.9 * np.exp(-0.2 * x + effect[season])
                time = om.SCALE * scale * generator.weibull(3.0)
                rows.append(
                    {"region": region, "season": season, "dmi": x, "time": min(time, 92.0), "event": time < 92.0}
                )
        frame = pd.DataFrame(rows)
        frame["dmi"] = frame["season"].map(frame.groupby("season")["dmi"].first())  # one index for each season
        return om.prepare(frame)

    _, low0, high0 = om.season_bootstrap_slope(data_with(0.0), draws=150, seed=1)
    _, low1, high1 = om.season_bootstrap_slope(data_with(0.5), draws=150, seed=1)
    assert (high1 - low1) > 1.3 * (high0 - low0)  # a season effect that the regions share widens the interval


def test_dropping_censored_records_keeps_only_the_onsets_and_reading_them_as_onsets_keeps_every_record():
    data = om.prepare(records())
    kept = om.drop_censored(data)
    assert len(kept["x"]) == int(data["event"].sum()) and kept["event"].all()
    assert len(kept["region"]) == len(kept["time"]) == len(kept["season"]) == len(kept["x"])
    assert kept["regions"] == data["regions"] and kept["seasons"] == data["seasons"]
    both = om.treat_as_onsets(data)
    assert len(both["x"]) == len(data["x"]) and both["event"].all() and not data["event"].all()
    assert list(both["time"]) == list(data["time"])  # the times are unchanged, only the flag is


def test_the_median_curve_matches_the_weibull_median_of_each_region_at_each_index():
    curve = om.median_curve(fit_like(slope=-0.3), ["A", "B"], np.array([-1.0, 0.0, 1.0]))
    expected = om.SCALE * 0.8 * np.log(2.0) ** (1 / 2.5) * np.exp(-0.3 * np.array([-1.0, 0.0, 1.0]))
    assert list(curve["region"]) == ["A"] * 3 + ["B"] * 3
    assert curve["median"].to_numpy()[:3] == pytest.approx(expected)


def correlated_data(shared: float, seed: int = 5) -> dict:
    generator = np.random.default_rng(seed)
    effect = generator.normal(0.0, shared, 60)
    rows = []
    for region in "ABCD":
        for season in range(60):
            time = om.SCALE * 0.7 * np.exp(effect[season]) * generator.weibull(4.0)
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "dmi": float(season % 7),
                    "time": min(time, 92.0),
                    "event": time < 92.0,
                }
            )
    return om.prepare(pd.DataFrame(rows))


def test_the_residual_correlation_is_near_zero_without_a_season_effect_and_large_with_one():
    independent = np.mean([om.residual_correlation(correlated_data(0.0, seed)) for seed in range(10)])
    shared = np.mean([om.residual_correlation(correlated_data(0.6, seed)) for seed in range(10)])
    assert abs(independent) < 0.05 and shared > 0.6  # a single seed can stray by 0.15, the mean over ten does not


def test_the_implied_correlation_follows_the_closed_form_and_needs_a_shared_effect():
    idata = fit_like(slope=0.0, shape=2.0, season_scale=0.5)
    implied = om.implied_correlation(idata)
    assert implied[0] == pytest.approx(0.25 / (0.25 + np.pi**2 / 24.0))
    with pytest.raises(ValueError, match="no shared season effect"):
        om.implied_correlation(fit_like(slope=0.0))


def test_a_shape_for_each_region_has_its_own_likelihood_and_the_functions_for_one_shape_refuse_such_a_fit():
    data = om.prepare(records())
    model = om.onset_model(data, "complete", region_shape=True)
    point = model.initial_point()
    point.update(
        {
            "shape_level": np.log(2.0),
            "shape_spread_log__": np.log(0.2),
            "shape_offset": np.array([1.0, -1.0]),
            "level": -0.1,
            "level_spread_log__": np.log(0.2),
            "level_offset": np.array([0.5, -0.7]),
            "common": -0.3,
        }
    )
    logp = float(model.compile_logp(vars=[model["time"]], sum=True)(point))
    shape = np.exp(np.log(2.0) + 0.2 * np.array([1.0, -1.0]))[data["region"]]
    scale = np.exp((-0.1 + 0.2 * np.array([0.5, -0.7]))[data["region"]] - 0.3 * data["x"])
    time = data["time"] / om.SCALE
    by_hand = np.where(
        data["event"], weibull_min.logpdf(time, shape, scale=scale), weibull_min.logsf(time, shape, scale=scale)
    )
    assert logp == pytest.approx(float(by_hand.sum()), abs=1e-9)
    posterior = xr.Dataset(
        {
            "intercept": (("chain", "draw", "region"), np.zeros((1, 5, 2))),
            "slope": (("chain", "draw", "region"), np.zeros((1, 5, 2))),
            "shape": (("chain", "draw", "region"), np.full((1, 5, 2), 2.0)),
        },
        coords={"chain": [0], "draw": range(5), "region": ["A", "B"]},
    )
    fit = inference.make(posterior=posterior)
    with pytest.raises(ValueError, match="shape for each region"):
        om.days_per_deviation(fit)
    with pytest.raises(ValueError, match="shape for each region"):
        om.predictive(fit, np.array([0]), np.array([0.0]), np.random.default_rng(0), draws=5)


def test_the_censored_counts_follow_the_probability_of_a_time_beyond_the_window():
    level, shape = np.log(1.8), 2.5
    data = om.prepare(records(seasons=100, censored=0.2))
    counts = om.censored_counts(
        fit_like(slope=0.0, shape=shape, level=level), data, np.random.default_rng(0), draws=2000
    )
    beyond = float(np.exp(-((onset_days() / (om.SCALE * 1.8)) ** shape)))  # the survival function at the window end
    assert list(counts["region"]) == ["A", "B"]
    assert counts["median"].to_numpy() == pytest.approx([100 * beyond] * 2, rel=0.08)
    assert (counts["lower"] <= counts["median"]).all() and (counts["median"] <= counts["upper"]).all()
    assert counts["observed"].tolist() == [int((~data["event"][data["region"] == code]).sum()) for code in (0, 1)]


def onset_days() -> float:
    from application.agriculture import onset

    return float(onset.WINDOW_DAYS)


def test_columns_of_different_seasons_do_not_share_the_season_effect_and_those_of_one_season_do():
    idata = fit_like(slope=0.0, season_scale=0.8)
    generator = np.random.default_rng(0)
    regions, x = np.array([0, 1, 0, 1]), np.zeros(4)
    draws = np.log(om.predictive(idata, regions, x, generator, draws=40_000, season=np.array([5, 5, 9, 9])))
    correlation = np.corrcoef(draws.T)
    assert correlation[0, 1] > 0.3 and correlation[2, 3] > 0.3  # the two regions of one season
    assert abs(correlation[0, 2]) < 0.05 and abs(correlation[1, 3]) < 0.05  # different seasons


def test_the_censored_counts_of_many_seasons_vary_as_much_as_independent_seasons_do():
    idata = fit_like(slope=0.0, season_scale=0.4, level=np.log(1.8))
    data = om.prepare(records(seasons=44))
    counts = om.censored_counts(idata, data, np.random.default_rng(1), draws=3000)
    shared_one = np.sum(om.predictive(idata, data["region"], data["x"], np.random.default_rng(1), 3000) > 92, axis=1)
    spread_many = float(counts.loc[0, "upper"] - counts.loc[0, "lower"])
    assert spread_many < 0.8 * float(np.percentile(shared_one, 95) - np.percentile(shared_one, 5))


def test_the_censored_distribution_sums_to_one_for_each_region_and_has_the_mean_of_the_closed_form():
    level, shape = np.log(1.8), 2.5
    data = om.prepare(records(seasons=100, censored=0.2))
    frame = om.censored_distribution(
        fit_like(slope=0.0, shape=shape, level=level), data, np.random.default_rng(0), 4000
    )
    beyond = float(np.exp(-((onset_days() / (om.SCALE * 1.8)) ** shape)))
    for _, rows in frame.groupby("region"):
        assert rows["probability"].sum() == pytest.approx(1.0)
        assert (rows["count"] == np.arange(len(rows))).all()  # every count from zero, none skipped
        assert float((rows["count"] * rows["probability"]).sum()) == pytest.approx(100 * beyond, rel=0.05)
    assert frame.groupby("region")["observed"].first().tolist() == om._observed_counts(data).tolist()


def test_the_distribution_reaches_an_observed_count_that_the_simulation_never_produced():
    data = om.prepare(records(seasons=50, censored=0.9))  # about 45 seasons without an onset in each region
    frame = om.censored_distribution(fit_like(slope=0.0, level=np.log(0.8)), data, np.random.default_rng(0), 500)
    rows = frame[frame["region"] == "A"]
    assert int(rows["count"].max()) >= int(rows["observed"].iloc[0])
    assert rows["probability"].sum() == pytest.approx(1.0)
