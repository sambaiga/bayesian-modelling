import numpy as np
import pandas as pd

from application.agriculture.plot import onset_test as figures
from bayes.plot.inline import inline_svg


def labels_of(spec: dict) -> set[str]:
    return {text for layer in spec["layers"] for text in layer.get("data", {}).get("label", [])}


def colours(spec: dict, geom: str) -> set[str]:
    return {layer.get("color", "").lower() for layer in spec["layers"] if layer["geom"] == geom}


def test_skill_by_day_marks_the_best_day_and_the_zero_line():
    days = np.arange(1.0, 93.0)
    skill = 0.15 * np.exp(-(((days - 45.0) / 20.0) ** 2)) - 0.01
    spec = figures.skill_by_day(days, skill).as_dict()
    assert any(text.startswith("Day 45") for text in labels_of(spec))
    assert any(layer["geom"] == "hline" and layer.get("yintercept") == 0.0 for layer in spec["layers"])
    assert "<svg" in inline_svg(figures.skill_by_day(days, skill))


def test_pit_ecdf_draws_the_band_the_curve_and_the_zero_line():
    from application.agriculture import onset_scores

    pit = np.random.default_rng(1).uniform(size=300)
    grid, difference = onset_scores.pit_ecdf_difference(pit, 51)
    _, lower, upper = onset_scores.uniform_band(300, 51, 0.95, 500, seed=0)
    spec = figures.pit_ecdf(grid, difference, lower, upper).as_dict()
    geoms = [layer["geom"] for layer in spec["layers"]]
    assert "ribbon" in geoms and "line" in geoms
    assert any(layer["geom"] == "hline" and layer.get("yintercept") == 0.0 for layer in spec["layers"])
    assert "Band for a calibrated forecast" in labels_of(spec)
    assert "<svg" in inline_svg(figures.pit_ecdf(grid, difference, lower, upper))


def test_reliability_draws_the_diagonal_and_one_point_for_each_bin():
    table = pd.DataFrame({"forecast": [0.1, 0.5, 0.9], "observed": [0.2, 0.5, 0.8], "count": [30, 40, 20]})
    spec = figures.reliability(table).as_dict()
    points = next(layer for layer in spec["layers"] if layer["geom"] == "point")
    assert len(points["data"]["forecast"]) == 3
    assert "<svg" in inline_svg(figures.reliability(table))


def region_frame(censored: bool) -> pd.DataFrame:
    generator = np.random.default_rng(3)
    dmi = np.linspace(-1.0, 1.0, 12)
    median = 45.0 - 10.0 * dmi
    time = median + generator.normal(0.0, 8.0, 12)
    event = np.ones(12, dtype=bool)
    if censored:
        event[:2] = False
    return pd.DataFrame(
        {
            "dmi": dmi,
            "lower": median - 25.0,
            "median": median,
            "upper": median + 30.0,
            "time": np.where(event, time, 92.0),
            "event": event,
        }
    )


def test_forecast_outcome_draws_one_interval_for_each_season_and_the_censored_ones_in_orange():
    spec = figures.forecast_outcome(region_frame(True)).as_dict()
    segments = next(layer for layer in spec["layers"] if layer["geom"] == "segment")
    assert len(segments["data"]["dmi"]) == 12
    orange = [
        layer for layer in spec["layers"] if layer["geom"] == "point" and layer.get("color", "").lower() == "#e26029"
    ]
    assert len(orange) == 1 and set(orange[0]["data"]["time"]) == {92.0}


def test_forecast_outcome_has_no_orange_layer_without_a_censored_season():
    spec = figures.forecast_outcome(region_frame(False)).as_dict()
    assert "#e26029" not in colours(spec, "point")


def ratio_table() -> pd.DataFrame:
    ratio = np.array([5.0, 10.0, 20.0, 30.0, 60.0, 100.0])
    value = np.array([-0.03, -0.01, 0.07, 0.11, 0.04, 0.02])
    return pd.DataFrame({"ratio": ratio, "value": value, "lower": value - 0.05, "upper": value + 0.05})


def test_value_curve_draws_a_ribbon_a_curve_the_marked_ratios_and_the_span_above_zero():
    spec = figures.value_curve(ratio_table()).as_dict()
    geoms = [layer["geom"] for layer in spec["layers"]]
    assert "ribbon" in geoms and "line" in geoms
    assert labels_of(spec) >= {"10 to 1", "30 to 1", "60 to 1", "Interval above zero"}
    bar = next(layer for layer in spec["layers"] if layer["geom"] == "segment")
    assert list(bar["data"]["x"]) == [20.0] and list(bar["data"]["xend"]) == [
        30.0
    ]  # only 20 and 30 have a lower end above zero
    assert "<svg" in inline_svg(figures.value_curve(ratio_table()))


def test_value_curve_has_no_bar_when_the_interval_never_clears_zero():
    table = ratio_table().assign(lower=lambda rows: rows["value"] - 0.5, upper=lambda rows: rows["value"] + 0.5)
    spec = figures.value_curve(table).as_dict()
    assert "segment" not in [layer["geom"] for layer in spec["layers"]]
    assert "Interval above zero" not in labels_of(spec)


def test_value_by_region_orders_the_regions_and_draws_a_loss_in_orange_with_a_signed_label():
    table = pd.DataFrame({"region": ["A", "B", "C"], "value": [0.25, -0.02, 0.1]})
    spec = figures.value_by_region(table).as_dict()
    assert labels_of(spec) == {"+0.25", "-0.02", "+0.10"}
    bars = next(layer for layer in spec["layers"] if layer["geom"] == "bar")
    assert list(bars["data"]["region"]) == ["A", "C", "B"] and list(bars["data"]["worse"]) == [False, False, True]
    assert "<svg" in inline_svg(figures.value_by_region(table))


def test_clear_runs_splits_at_a_ratio_where_the_condition_fails():
    ratio = np.array([5.0, 10.0, 20.0, 30.0, 60.0, 80.0, 100.0])
    flags = np.array([False, False, True, True, False, True, True])
    assert figures.clear_runs(ratio, flags) == [(20.0, 30.0), (80.0, 100.0)]
    assert figures.clear_runs(ratio, np.zeros(7, dtype=bool)) == []
    assert figures.clear_runs(ratio, np.ones(7, dtype=bool)) == [(5.0, 100.0)]


def test_value_curve_draws_one_bar_for_each_run_of_clear_ratios():
    table = ratio_table().assign(
        lower=[-0.05, -0.06, 0.02, 0.06, -0.01, 0.01], upper=[0.0, 0.05, 0.1, 0.14, 0.09, 0.03]
    )
    spec = figures.value_curve(table).as_dict()
    bars = next(layer for layer in spec["layers"] if layer["geom"] == "segment")
    assert list(bars["data"]["x"]) == [20.0, 100.0] and list(bars["data"]["xend"]) == [30.0, 100.0]
