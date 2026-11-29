import numpy as np
import pandas as pd

from bayes.plot import onset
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
