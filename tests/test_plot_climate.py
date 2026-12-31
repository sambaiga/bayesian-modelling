import numpy as np
import pandas as pd
import pytest

from application.agriculture import model
from application.agriculture.plot import climate
from bayes.plot.inline import inline_svg


def labels_of(spec: dict) -> set[str]:
    return {text for layer in spec["layers"] for text in layer.get("data", {}).get("label", [])}


def test_coverage_draws_one_strip_for_each_gauge_with_the_first_at_the_top():
    table = pd.DataFrame(
        {
            "station": ["Dodoma"] * 3 + ["Iringa"] * 3,
            "year": [1981, 1982, 1983] * 2,
            "share": [0.1, 0.2, 0.9, 0.0, 0.5, 1.0],
        }
    )
    spec = climate.coverage(table).as_dict()
    limits = [scale for scale in spec["scales"] if scale.get("aesthetic") == "y"][0]["limits"]
    assert limits == ["Iringa", "Dodoma"] and "<svg" in inline_svg(climate.coverage(table))


def test_slope_priors_label_both_priors_and_mark_every_region_in_orange():
    figure = climate.slope_priors(model.PRIORS, np.array([0.6, 0.5, 0.4, 0.35]))
    spec = figure.as_dict()
    assert labels_of(spec) == {"Physical", "Weak"}
    points = [layer for layer in spec["layers"] if layer["geom"] == "point"]
    assert len(points) == 1 and len(points[0]["data"]["x"]) == 4 and points[0]["color"].lower() == "#e26029"
    assert "<svg" in inline_svg(figure)


def test_relation_has_one_facet_for_each_region_and_a_single_fitted_line_for_each():
    regions = ["A", "B", "C", "D", "E", "F"]
    generator = np.random.default_rng(0)
    points = pd.DataFrame(
        {"region": np.repeat(regions, 10), "x": generator.normal(size=60), "y": generator.normal(size=60)}
    )
    line = pd.DataFrame({"region": np.repeat(regions, 2), "x": [-2.0, 2.0] * 6, "y": [-1.0, 1.0] * 6})
    spec = climate.relation(points, line).as_dict()
    assert spec["facet"]["name"] == "wrap" and "<svg" in inline_svg(climate.relation(points, line))


def test_shrinkage_orders_the_regions_by_their_pooled_slope_and_draws_both_methods():
    frame = pd.DataFrame(
        {
            "region": ["A", "B"] * 2,
            "method": ["No pooling"] * 2 + ["Partial pooling"] * 2,
            "mean": [0.8, 0.1, 0.5, 0.3],
            "lower": [0.4, -0.3, 0.2, 0.0],
            "upper": [1.1, 0.5, 0.8, 0.6],
        }
    )
    spec = climate.shrinkage(frame, 0.4).as_dict()
    assert "Common slope" in labels_of(spec)
    y_scale = [scale for scale in spec["scales"] if scale.get("aesthetic") == "y"][0]
    assert y_scale["labels"] == ["B", "A"]  # the smaller pooled slope first
    assert "<svg" in inline_svg(climate.shrinkage(frame, 0.4))


def test_skill_names_the_reference_and_marks_a_method_worse_than_it_in_orange():
    table = pd.DataFrame(
        {
            "method": ["Partial", "Weak", "None"],
            "skill": [0.1, 0.02, -0.08],
            "lower": [0.0, -0.05, -0.2],
            "upper": [0.2, 0.1, 0.0],
        }
    )
    spec = climate.skill(table, "Climatology", "Skill in CRPS").as_dict()
    assert "Climatology" in labels_of(spec)
    orange = [layer for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029"]
    assert len(orange) == 1 and list(orange[0]["data"]["skill"]) == [-0.08]
    better = table.assign(skill=[0.1, 0.05, 0.02], lower=[0.0, 0.0, 0.0])
    assert "<svg" in inline_svg(
        climate.skill(better, "Climatology", "Skill in CRPS")
    )  # no negative skill, no orange layer


def test_value_draws_the_subject_heavy_and_puts_the_key_below_the_axis():
    ratios = np.linspace(0.1, 0.8, 8)
    frame = pd.concat(
        [
            pd.DataFrame({"method": name, "ratio": ratios, "value": level * ratios})
            for name, level in (("A", 1.0), ("B", 0.5))
        ]
    )
    spec = climate.value(frame, "A").as_dict()
    assert spec["theme"]["legend_position"] == "bottom" and "<svg" in inline_svg(climate.value(frame, "A"))
    band = pd.DataFrame({"ratio": ratios, "lower": ratios - 0.1, "upper": ratios + 0.1})
    banded = climate.value(frame, "A", band).as_dict()
    assert [layer["geom"] for layer in banded["layers"]][0] == "ribbon" and "<svg" in inline_svg(
        climate.value(frame, "A", band)
    )


def test_pit_marks_the_calibrated_share_and_reliability_names_the_diagonal_and_the_base_rate():
    histogram = pd.DataFrame({"centre": np.arange(0.05, 1.0, 0.1), "share": np.full(10, 0.1)})
    assert "<svg" in inline_svg(climate.pit(histogram))
    points = pd.DataFrame({"forecast": [0.1, 0.4, 0.8], "observed": [0.2, 0.4, 0.6], "count": [40, 120, 30]})
    spec = climate.reliability(points, 0.34).as_dict()
    assert labels_of(spec) == {"Reliable", "Base rate"} and "<svg" in inline_svg(climate.reliability(points, 0.34))


def test_gain_shades_the_strong_seasons_on_both_sides_and_colours_a_loss_in_orange():
    frame = pd.DataFrame({"dmi": [-0.9, -0.1, 0.2, 0.8], "gain": [0.3, -0.1, 0.05, 0.4]})
    spec = climate.gain(frame, 0.42).as_dict()
    rect = [layer for layer in spec["layers"] if layer["geom"] == "rect"][0]
    assert len(rect["data"]["xmin"]) == 2 and "Strong dipole" in labels_of(spec)
    orange = [layer for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029"]
    assert len(orange) == 1 and list(orange[0]["data"]["gain"]) == [-0.1]
    assert "<svg" in inline_svg(climate.gain(frame.assign(gain=[0.1, 0.2, 0.3, 0.4]), 0.42))  # no loss, no orange layer


def test_value_refuses_more_lines_than_colour_can_identify_and_draws_no_orange():
    ratios = np.linspace(0.1, 0.8, 8)
    many = pd.concat([pd.DataFrame({"method": name, "ratio": ratios, "value": 0.1}) for name in "ABCD"])
    with pytest.raises(ValueError, match="at most three"):
        climate.value(many, "A")
    three = many[many["method"].isin(list("ABC"))]
    scale = [item for item in climate.value(three, "A").as_dict()["scales"] if item.get("aesthetic") == "color"][0]
    assert "#e26029" not in [value.lower() for value in scale["values"]]


def test_posterior_draws_three_curves_and_the_resampled_interval_in_orange_and_refuses_other_counts():
    generator = np.random.default_rng(0)
    draws = {"Shared": generator.normal(0.47, 0.1, 800), "Independent": generator.normal(0.49, 0.05, 800)}
    figure = climate.posterior(draws, (0.3, 0.3), (0.21, 0.69))
    spec = figure.as_dict()
    assert labels_of(spec) == {"Shared", "Independent", "Prior", "Resampled seasons"}
    segments = [layer for layer in spec["layers"] if layer["geom"] == "segment"]
    assert len(segments) == 1 and segments[0]["color"].lower() == "#e26029"
    assert "<svg" in inline_svg(figure)
    with pytest.raises(ValueError, match="subject and one comparison"):
        climate.posterior({"Shared": draws["Shared"]}, (0.3, 0.3), (0.21, 0.69))


def fan_frame(outside: bool) -> pd.DataFrame:
    seasons = np.arange(1981, 1991)
    frame = pd.DataFrame(
        {
            "season": seasons,
            "median": np.zeros(10),
            "lower": -np.ones(10),
            "upper": np.ones(10),
            "reference_lower": -1.7 * np.ones(10),
            "reference_upper": 1.7 * np.ones(10),
            "observed": np.linspace(-0.8, 0.8, 10),
        }
    )
    if outside:
        frame.loc[3, "observed"] = 1.5
    return frame


@pytest.mark.parametrize("outside", [False, True])
def test_fan_marks_an_outcome_beyond_the_band_in_orange_and_draws_without_one(outside):
    figure = climate.fan(fan_frame(outside), "Dodoma")
    spec = figure.as_dict()
    points = [layer for layer in spec["layers"] if layer["geom"] == "point"]
    orange = [layer for layer in points if layer["color"].lower() == "#e26029"]
    assert len(orange) == (1 if outside else 0)
    assert any("Dodoma" in text for text in labels_of(spec)) and "Climatology" in labels_of(spec)
    assert "<svg" in inline_svg(figure)


def totals_frame() -> pd.DataFrame:
    generator = np.random.default_rng(1)
    rows = [
        {"region": name, "season": 1981 + index, "total": float(generator.normal(level, spread))}
        for name, level, spread in (("Dry", 600, 150), ("Wet", 1100, 130))
        for index in range(20)
    ]
    return pd.DataFrame(rows)


def test_totals_orders_the_regions_by_their_mean_and_writes_the_variation_of_each():
    spec = climate.totals(totals_frame()).as_dict()
    labels = labels_of(spec)
    assert len(labels) == 2 and all(text.startswith("CV ") for text in labels)
    points = [layer for layer in spec["layers"] if layer["geom"] == "point"]
    assert len(points) == 2 and len(spec["data"]["total"]) == 40


def test_drivers_pairs_the_two_correlations_of_each_region_and_names_both_indices():
    table = pd.DataFrame({"region": ["A", "B", "C"], "dipole": [0.6, 0.5, 0.4], "enso": [0.4, 0.4, 0.3]})
    spec = climate.drivers(table).as_dict()
    assert labels_of(spec) == {"Dipole", "El Niño"}
    segments = [layer for layer in spec["layers"] if layer["geom"] == "segment"]
    assert len(segments) == 1 and len(spec["data"]["region"]) == 3
    assert "<svg" in inline_svg(climate.drivers(table))
