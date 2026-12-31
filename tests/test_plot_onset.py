import numpy as np
import pandas as pd

from application.agriculture.plot import onset
from bayes.plot.inline import inline_svg


def labels_of(spec: dict) -> set[str]:
    return {text for layer in spec["layers"] for text in layer.get("data", {}).get("label", [])}


def table(censored: bool = True) -> pd.DataFrame:
    generator = np.random.default_rng(0)
    rows = []
    for region, level in (("Early", 30.0), ("Late", 55.0)):
        for season in range(20):
            seen = not (censored and region == "Late" and season < 3)
            rows.append(
                {
                    "region": region,
                    "season": season,
                    "onset": float(generator.normal(level, 10)) if seen else np.nan,
                    "event": seen,
                }
            )
    return pd.DataFrame(rows)


def test_onsets_counts_the_censored_seasons_of_each_region_and_draws_them_in_orange_at_the_window_end():
    spec = onset.onsets(table()).as_dict()
    assert labels_of(spec) == {"3 of 20"}  # no label for a region without a censored season
    orange = [
        layer for layer in spec["layers"] if layer["geom"] == "point" and layer.get("color", "").lower() == "#e26029"
    ]
    assert len(orange) == 1 and set(orange[0]["data"]["onset"]) == {float(onset.WINDOW)}
    assert len(orange[0]["data"]["onset"]) == 3
    assert "<svg" in inline_svg(onset.onsets(table()))


def test_onsets_draws_no_orange_layer_when_every_season_has_an_onset():
    spec = onset.onsets(table(censored=False)).as_dict()
    assert not [layer for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029"]


def test_onsets_orders_the_regions_by_the_mean_of_their_confirmed_onsets_with_the_earliest_at_the_bottom():
    spec = onset.onsets(table()).as_dict()
    limits = next(scale["limits"] for scale in spec["scales"] if scale.get("aesthetic") == "y")
    assert limits == ["Late", "Early"]


def test_relation_has_a_panel_for_each_region_a_fitted_line_and_orange_for_a_censored_season():
    points = table().assign(dmi=lambda frame: frame["season"] / 10 - 1.0)
    points["onset"] = points["onset"].fillna(float(onset.WINDOW))
    line = pd.DataFrame(
        {"region": np.repeat(["Early", "Late"], 5), "dmi": np.tile(np.linspace(-1, 1, 5), 2), "median": 40.0}
    )
    figure = onset.relation(points, line)
    spec = figure.as_dict()
    assert spec["facet"]["facets"] == "region" and "<svg" in inline_svg(figure)
    assert sum(1 for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029") == 1


def test_relation_rings_and_names_the_marked_season_in_its_own_panel_and_draws_nothing_without_a_mark():
    points = table().assign(dmi=lambda frame: frame["season"] / 10 - 1.0)
    points["onset"] = points["onset"].fillna(float(onset.WINDOW))
    mark = pd.DataFrame({"region": ["Late"], "dmi": [-0.45], "onset": [89.0], "label": ["2025"]})
    marked = onset.relation(points, None, mark).as_dict()
    assert "2025" in labels_of(marked) and "<svg" in inline_svg(onset.relation(points, None, mark))
    assert "2025" not in labels_of(onset.relation(points).as_dict())


def test_loss_curve_marks_the_best_day_the_plateau_and_the_median_and_draws_no_orange():
    from application.agriculture import decision

    draws = np.random.default_rng(0).gamma(6.0, 7.0, 4000)
    days = np.arange(0.0, 93.0)
    best = decision.optimal_day(draws, days)
    figure = onset.loss_curve(days, best.pop("curve"), best)
    spec = figure.as_dict()
    assert labels_of(spec) == {"Median onset", "Least loss"}
    assert not [layer for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029"]
    assert "<svg" in inline_svg(figure)


def test_densities_write_the_share_of_each_case_after_the_window_and_refuse_other_counts():
    import pytest

    generator = np.random.default_rng(0)
    early, late = generator.gamma(6.0, 5.0, 3000), generator.gamma(6.0, 9.0, 3000)
    figure = onset.densities({"Positive dipole": early, "Negative dipole": late})
    spec = figure.as_dict()
    shares = labels_of(spec)
    assert len(shares) == 2 and all(text.endswith("after the window") for text in shares)
    assert f"{float((late > onset.WINDOW).mean()):.0%} after the window" in shares
    assert "<svg" in inline_svg(figure)
    with pytest.raises(ValueError, match="subject and one comparison"):
        onset.densities({"Only": early})


def test_censoring_check_has_a_panel_for_each_region_with_bars_and_an_orange_marker_at_the_observed_count():
    frame = pd.DataFrame(
        {
            "region": ["A"] * 4 + ["B"] * 3,
            "count": [0, 1, 2, 3, 0, 1, 2],
            "probability": [0.1, 0.4, 0.4, 0.1, 0.7, 0.2, 0.1],
            "observed": [2] * 4 + [0] * 3,
        }
    )
    figure = onset.censoring_check(frame)
    spec = figure.as_dict()
    assert spec["facet"]["facets"] == "region" and spec["facet"]["scales"] == "free"
    bars = [layer for layer in spec["layers"] if layer["geom"] == "bar"]
    orange = [layer for layer in spec["layers"] if layer.get("color", "").lower() == "#e26029"]
    assert len(bars) == 1 and len(orange) == 1
    assert list(orange[0]["data"]["count"]) == [2, 0]
    assert all(value < 0 for value in orange[0]["data"]["probability"])  # just below the axis, inside the panel
    assert "<svg" in inline_svg(figure)


def test_relation_draws_the_points_alone_before_a_model_is_fitted_and_adds_the_line_when_it_is_given():
    points = table().assign(dmi=lambda frame: frame["season"] / 10 - 1.0)
    points["onset"] = points["onset"].fillna(float(onset.WINDOW))
    alone = onset.relation(points).as_dict()
    line = pd.DataFrame({"region": ["Early", "Late"] * 2, "dmi": [-1.0, -1.0, 1.0, 1.0], "median": 40.0})
    fitted = onset.relation(points, line).as_dict()
    assert not [layer for layer in alone["layers"] if layer["geom"] == "line"]
    assert len([layer for layer in fitted["layers"] if layer["geom"] == "line"]) == 1
    assert "<svg" in inline_svg(onset.relation(points))
