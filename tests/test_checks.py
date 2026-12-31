import numpy as np
import pandas as pd
import pytest

from application.agriculture import checks


def test_bootstrap_skill_equals_the_plain_skill_and_brackets_it():
    generator = np.random.default_rng(0)
    reference = generator.uniform(0.5, 1.5, 44)
    score = reference * 0.9
    skill, low, high = checks.bootstrap_skill(score, reference, 1, 4000)
    assert skill == pytest.approx(0.1) and low == pytest.approx(0.1, abs=1e-9) and high == pytest.approx(0.1, abs=1e-9)
    noisy = checks.bootstrap_skill(score + generator.normal(0, 0.3, 44), reference, 1, 4000)
    assert noisy[1] < noisy[0] < noisy[2]


def test_bootstrap_skill_rejects_mismatched_or_empty_input():
    with pytest.raises(ValueError):
        checks.bootstrap_skill(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        checks.bootstrap_skill(np.array([]), np.array([]))


def test_brier_decomposition_matches_the_score_for_probabilities_that_sit_on_bin_values():
    probability = np.array([0.2] * 10 + [0.8] * 10)
    event = np.array([1] * 2 + [0] * 8 + [1] * 6 + [0] * 4, dtype=float)
    out = checks.brier_decomposition(probability, event, np.array([0.0, 0.5, 1.0001]))
    assert out["brier"] == pytest.approx(out["reliability"] - out["resolution"] + out["uncertainty"])
    assert out["reliability"] == pytest.approx(
        ((0.2 - 0.2) ** 2 + (0.8 - 0.6) ** 2) / 2
    )  # the second bin is over-confident
    assert out["rate"] == pytest.approx(0.4)


def test_a_climatological_forecast_has_no_resolution_and_a_perfect_one_no_reliability_gap():
    event = np.array([1.0, 0.0, 0.0, 1.0])
    flat = checks.brier_decomposition(np.full(4, 0.5), event, np.array([0.0, 1.0001]))
    assert flat["resolution"] == pytest.approx(0.0) and flat["reliability"] == pytest.approx(0.0)
    sharp = checks.brier_decomposition(event, event, np.array([0.0, 0.5, 1.0001]))
    assert sharp["brier"] == 0.0 and sharp["reliability"] == 0.0 and sharp["resolution"] == pytest.approx(0.25)


def test_reliability_points_report_the_mean_probability_and_frequency_of_each_populated_bin():
    out = checks.reliability_points(np.array([0.1, 0.3, 0.9]), np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.5, 1.0001]))
    assert out["forecast"].tolist() == pytest.approx([0.2, 0.9]) and out["observed"].tolist() == [0.5, 1.0]
    assert out["count"].tolist() == [2, 1]


def test_the_pit_histogram_of_uniform_values_is_flat_and_of_a_too_narrow_forecast_is_u_shaped():
    generator = np.random.default_rng(0)
    flat = checks.pit_histogram(generator.uniform(size=20000))
    assert flat["share"].to_numpy() == pytest.approx(0.1, abs=0.01)
    narrow = checks.pit_histogram(
        np.concatenate([generator.uniform(0, 0.1, 500), generator.uniform(0.9, 1, 500), generator.uniform(size=200)])
    )
    assert (
        narrow["share"].iloc[0] > 0.3 and narrow["share"].iloc[5] < 0.05 and narrow["share"].sum() == pytest.approx(1.0)
    )


def test_coverage_counts_the_totals_inside_the_interval():
    frame = pd.DataFrame({"observed": [0.0, 2.0, -3.0], "lower": [-1.0] * 3, "upper": [1.0] * 3})
    assert checks.coverage(frame) == pytest.approx(1 / 3)


def test_strong_dipole_uses_the_threshold_of_the_other_seasons_and_switch_takes_the_model_only_there():
    index = pd.Series([0.1, -0.2, 0.15, 1.2, -0.9], index=[2000, 2001, 2002, 2003, 2004])
    strong = checks.strong_dipole(index)
    assert strong.to_dict() == {2000: False, 2001: False, 2002: False, 2003: True, 2004: True}
    model = pd.Series([1.0] * 5, index=index.index)
    reference = pd.Series([2.0] * 5, index=index.index)
    assert checks.switch(model, reference, strong).tolist() == [2.0, 2.0, 2.0, 1.0, 1.0]


def test_by_season_averages_over_regions_and_keeps_a_column_for_each_method():
    scores = pd.DataFrame(
        {"season": [1, 1, 2, 2] * 2, "method": ["A"] * 4 + ["B"] * 4, "crps": [1.0, 3.0, 2.0, 2.0, 5.0, 5.0, 0.0, 2.0]}
    )
    out = checks.by_season(scores, "crps")
    assert out.loc[1, "A"] == 2.0 and out.loc[2, "B"] == 1.0 and list(out.columns) == ["A", "B"]


def two_methods() -> pd.DataFrame:
    rows = []
    for season in range(1, 7):
        for region in ("A", "B"):
            for method, crps, probability in (
                ("Ref", 1.0, 1 / 3),
                ("Model", 1.0 - 0.1 * (season > 3), 0.2 if season > 3 else 1 / 3),
            ):
                rows.append(
                    {
                        "season": season,
                        "region": region,
                        "method": method,
                        "crps": crps,
                        "probability": probability,
                        "event": float(season % 3 == 0),
                    }
                )
    return pd.DataFrame(rows)


def test_skill_table_orders_the_methods_by_skill_and_refuses_an_unknown_metric():
    table = checks.skill_table(two_methods(), "crps", "Ref")
    assert table["method"].tolist() == ["Model"] and table.loc[0, "skill"] == pytest.approx(1 - 0.95)
    assert table.loc[0, "lower"] <= table.loc[0, "skill"] <= table.loc[0, "upper"]
    assert checks.skill_table(two_methods(), "brier", "Ref").shape == (1, 5)
    with pytest.raises(ValueError):
        checks.skill_table(two_methods(), "other", "Ref")


def test_gain_by_season_is_reference_minus_method_and_carries_the_index_and_the_strong_flag():
    index = pd.Series([0.1, 0.2, 0.1, 1.0, -1.1, 0.0], index=range(1, 7))
    table = checks.gain_by_season(two_methods(), "Model", "Ref", index)
    assert table["gain"].tolist() == pytest.approx([0, 0, 0, 0.1, 0.1, 0.1]) and table["dmi"].tolist() == index.tolist()
    assert table.set_index("season")["strong"].to_dict() == {1: False, 2: False, 3: False, 4: True, 5: True, 6: False}


def test_switched_forecasts_take_the_model_only_in_strong_seasons():
    strong = pd.Series([False, False, False, True, True, False], index=range(1, 7))
    switched = checks.switched_forecasts(two_methods(), "Model", "Ref", strong)
    assert set(switched["method"]) == {"Switched"} and len(switched) == 12
    assert switched[switched["season"].isin([4, 5])]["probability"].eq(0.2).all()
    assert switched[~switched["season"].isin([4, 5])]["probability"].eq(1 / 3).all()


def test_value_frame_has_a_curve_for_each_method_and_a_climatological_forecast_has_no_value_above_the_rate():
    out = checks.value_frame(two_methods(), np.array([0.2, 0.5, 0.8]))
    assert set(out["method"]) == {"Ref", "Model"} and list(out.columns) == ["method", "ratio", "value"]
    reference = out[out["method"] == "Ref"].set_index("ratio")["value"]
    assert reference[0.5] <= 1e-9 and reference[0.8] <= 1e-9  # constant probabilities cannot beat acting on the rate


def test_bootstrap_value_brackets_the_value_of_the_whole_sample_and_is_wider_with_fewer_seasons():
    from twiga.core.metrics.decision import relative_economic_value_curve

    generator = np.random.default_rng(0)
    rows = pd.DataFrame({"season": np.repeat(np.arange(30), 3), "probability": generator.uniform(0.05, 0.95, 90)})
    rows["event"] = (generator.uniform(size=90) < rows["probability"]).astype(float)
    ratios = np.array([0.3, 0.5])
    out = checks.bootstrap_value(rows, ratios, seed=1, draws=300)
    whole = relative_economic_value_curve(
        rows["probability"].to_numpy(), rows["event"].to_numpy().astype(bool), ratios
    )[1]
    assert (out["lower"] <= out["median"]).all() and (out["median"] <= out["upper"]).all()
    assert (out["lower"].to_numpy() < whole + 0.05).all() and (out["upper"].to_numpy() > whole - 0.05).all()
    few = checks.bootstrap_value(rows[rows["season"] < 8], ratios, seed=1, draws=300)
    assert ((few["upper"] - few["lower"]).to_numpy() > (out["upper"] - out["lower"]).to_numpy()).all()


def test_a_training_rate_below_the_ratio_makes_climatology_pay_the_events_and_changes_the_value():
    generator = np.random.default_rng(1)
    rows = pd.DataFrame({"season": np.repeat(np.arange(30), 3), "probability": generator.uniform(0.05, 0.95, 90)})
    rows["event"] = (generator.uniform(size=90) < rows["probability"]).astype(float)
    ratios = np.array([0.3])
    own = checks.bootstrap_value(rows, ratios, seed=1, draws=50)
    fixed = checks.bootstrap_value(rows, ratios, seed=1, draws=50, reference_rate=0.05)
    assert fixed["median"].iloc[0] != pytest.approx(own["median"].iloc[0])
    frame = checks.value_frame(rows.assign(method="Model"), ratios, reference_rate=0.05)
    base = rows["event"].mean()
    expense = np.mean(np.where(rows["probability"] > 0.3, 0.3, rows["event"]))
    assert frame["value"].iloc[0] == pytest.approx((base - expense) / (base - base * 0.3))
