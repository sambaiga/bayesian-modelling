import numpy as np
import pandas as pd
import pytest

from application.battery import survival
from application.battery.plot import eol, hierarchy
from bayes.plot.inline import inline_svg

COLOURS = hierarchy.palette(["A", "B"])


def table() -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "cell": ["A_1", "A_2", "B_1", "B_2"],
            "CellType": ["A", "A", "B", "B"],
            "first": 5,
            "last": [900, 950, 1900, 1800],
            "eol": [530.0, 600.0, 700.0, 1400.0],
        }
    )
    return survival.truncate(base, 650)


def labels_of(spec: dict) -> set[str]:
    return {text for layer in spec["layers"] for text in layer.get("data", {}).get("label", [])} | set(
        spec.get("data", {}).get("label", [])
    )


def test_stops_draw_every_cell_with_a_hollow_point_for_each_cell_still_running():
    spec = eol.stops(table(), 650, COLOURS).as_dict()
    assert "Test stops" in labels_of(spec)
    shapes = [layer for layer in spec["layers"] if layer["geom"] == "point"]
    assert len(shapes) == 3  # the hidden end of life, the crossings seen, the cells running
    assert "<svg" in inline_svg(eol.stops(table(), 650, COLOURS))
    limits = [scale for scale in spec["scales"] if scale.get("aesthetic") == "y"][0]["limits"]
    assert limits == ["B_2", "B_1", "A_2", "A_1"]  # chemistry by chemistry, the earliest end of life at the top


def test_prior_lifetimes_label_the_prior_and_the_observations():
    prior = survival.weibull_prior_lifetimes(4000, np.random.default_rng(0))
    spec = eol.prior_lifetimes(prior, np.array([529.0, 600.0, 700.0]), COLOURS["A"]).as_dict()
    assert labels_of(spec) == {"Prior", "Observed"}
    assert "<svg" in inline_svg(eol.prior_lifetimes(prior, np.array([529.0, 600.0]), COLOURS["A"]))


def test_survival_bands_name_each_chemistry_and_mark_the_crossings_seen():
    cycles = np.linspace(0, 2000, 41)
    rows = []
    for name, scale in (("A", 600.0), ("B", 1100.0)):
        median = np.exp(-((cycles / scale) ** 3))
        rows.append(
            pd.DataFrame(
                {
                    "chemistry": name,
                    "cycle": cycles,
                    "median": median,
                    "lower": median * 0.8,
                    "upper": np.minimum(median * 1.2, 1),
                }
            )
        )
    spec = eol.survival_bands(pd.concat(rows, ignore_index=True), table(), 650, COLOURS).as_dict()
    assert labels_of(spec) == {"A", "B"}
    assert "<svg" in inline_svg(eol.survival_bands(pd.concat(rows, ignore_index=True), table(), 650, COLOURS))


def test_paths_draw_one_chemistry_and_separate_what_was_seen_from_what_was_not():
    cycles = np.arange(8, 1500, 8, dtype=float)
    cells = ["A_1", "B_1"]
    observed = pd.concat([pd.DataFrame({"cell": cell, "cycle": cycles, "loss": cycles / 50.0}) for cell in cells])
    curves = pd.concat([pd.DataFrame({"cell": cell, "cycle": cycles, "median": cycles / 55.0}) for cell in cells])
    spec = eol.paths(curves, observed, table(), 650, "A", COLOURS).as_dict()
    counts = sorted(
        len(layer["data"]["loss"]) for layer in spec["layers"] if "data" in layer and "loss" in layer["data"]
    )
    assert counts == sorted([int((cycles <= 650).sum()), int((cycles > 650).sum())])  # only cell A_1, split at the stop
    assert sorted(spec["layers"][-1]["data"]["cell"]) == ["A_1", "A_2"]  # the observed end of life of both A cells
    assert "<svg" in inline_svg(eol.paths(curves, observed, table(), 650, "B", COLOURS))


def test_intervals_cut_a_long_interval_at_the_edge_and_keep_the_observed_end_of_life():
    scores = pd.DataFrame(
        {
            "cell": ["A_1", "B_2"],
            "CellType": ["A", "B"],
            "eol": [700.0, 1466.0],
            "median": [800.0, 2500.0],
            "lower": [750.0, 1200.0],
            "upper": [900.0, 5000.0],
        }
    )
    spec = eol.intervals(scores, 650, COLOURS, upto=2000.0).as_dict()
    assert max(spec["data"]["upper"]) == 2000.0 and max(spec["data"]["median"]) == 2000.0
    assert list(spec["data"]["eol"]) == [700.0, 1466.0]


def test_accuracy_draws_one_line_for_each_method_with_a_key_below_the_axis():
    summary = pd.DataFrame(
        {
            "stop": [500, 600, 500, 600],
            "method": ["Path", "Path", "Weibull", "Weibull"],
            "median_error": [170.0, 175.0, 940.0, 370.0],
        }
    )
    spec = eol.accuracy(
        summary, "median_error", "Median absolute error (cycles)", {"Path": COLOURS["A"], "Weibull": "#64748B"}
    ).as_dict()
    assert spec["theme"]["legend_position"] == "bottom"
    line = [layer for layer in spec["layers"] if layer["geom"] == "line"][0]
    assert set(line["data"]["method"]) == {"Path", "Weibull"}
    weights = [s for s in spec["scales"] if s.get("aesthetic") == "size"][0]["values"]
    assert weights == [1.6, 1.0]  # the first method is the subject: heavy; the others are thin
    assert all(
        spec["guides"][name] == {"name": "legend", "nrow": 1} for name in ("color", "linetype", "size")
    )  # one key row
    with_reference = eol.accuracy(
        summary, "median_error", "Error", {"Path": COLOURS["A"], "Weibull": "#64748B"}, reference=0.9
    ).as_dict()
    assert any(layer["geom"] == "hline" for layer in with_reference["layers"])


def test_prior_lifetimes_of_the_weibull_model_cover_the_range_of_a_battery_life():
    draws = survival.weibull_prior_lifetimes(20000, np.random.default_rng(1))
    low, median, high = np.percentile(draws, [5, 50, 95])
    assert 50 < low < 200 and 400 < median < 900 and 2000 < high < 4000  # plausible, and wide enough to learn from
    assert draws.min() > 0


def test_survival_bands_of_a_fitted_model_fall_with_the_cycle(tmp_path):
    from application.battery import hierarchical as hier

    records = table().assign(time=lambda t: t["time"], event=lambda t: t["event"])
    idata = hier.sample(survival.weibull_model(records), tmp_path / "w.nc", seed=1, draws=100, tune=100, chains=2)
    bands = survival.weibull_survival_bands(idata, np.array([0.0, 500.0, 1000.0, 3000.0]), draws=50)
    assert set(bands["chemistry"]) == {"A", "B"} and len(bands) == 8
    for _, group in bands.groupby("chemistry"):
        assert group["median"].iloc[0] == pytest.approx(1.0) and np.all(np.diff(group["median"]) <= 0)
        assert (group["lower"] <= group["median"]).all() and (group["median"] <= group["upper"]).all()


def test_survival_bands_draw_when_the_test_has_seen_no_crossing():
    cycles = np.linspace(0, 2000, 41)
    bands = pd.concat(
        [
            pd.DataFrame(
                {
                    "chemistry": name,
                    "cycle": cycles,
                    "median": np.exp(-((cycles / 1800.0) ** 3)),
                    "lower": 0.2,
                    "upper": 1.0,
                }
            )
            for name in ("A", "B")
        ],
        ignore_index=True,
    )
    none_seen = survival.truncate(table().assign(eol=[530.0, 600.0, 700.0, 1400.0]), 100)
    assert not none_seen["event"].any()
    assert "<svg" in inline_svg(eol.survival_bands(bands, none_seen, 100, COLOURS))


def test_paths_draw_a_dashed_future_only_for_cells_that_are_still_running():
    cycles = np.arange(8, 1500, 8, dtype=float)
    cells = ("B_1", "B_2", "A_1")
    observed = pd.concat([pd.DataFrame({"cell": c, "cycle": cycles, "loss": cycles / 50.0}) for c in cells])
    curves = pd.concat([pd.DataFrame({"cell": c, "cycle": cycles, "median": cycles / 55.0}) for c in cells])
    spec = eol.paths(curves, observed, table(), 650, "B", COLOURS).as_dict()
    dashed = [layer for layer in spec["layers"] if layer["geom"] == "line" and layer.get("linetype") == "dashed"]
    assert len(dashed) == 1 and set(dashed[0]["data"]["cell"]) == {"B_1", "B_2"}  # both B cells run on at 650
    assert min(dashed[0]["data"]["cycle"]) >= 650
    none_running = eol.paths(curves, observed, table(), 650, "A", COLOURS)  # both A cells have crossed
    assert "<svg" in inline_svg(none_running)
    layers = none_running.as_dict()["layers"]
    assert not [layer for layer in layers if layer["geom"] == "line" and layer.get("linetype") == "dashed"]


def test_censoring_bias_draws_one_line_for_each_method_with_the_truth_marked():
    study = pd.DataFrame(
        {
            "stop": [500.0, 600.0] * 3,
            "method": ["drop"] * 2 + ["stop_as_failure"] * 2 + ["censored"] * 2,
            "median": [330.0, 380.0, 430.0, 500.0, 400.0, 450.0],
            "truth": 456.0,
        }
    )
    methods = {"censored": "#0369A1", "drop": "#64748B", "stop_as_failure": "#E26029"}
    names = {"censored": "Censored fit", "drop": "Running cells dropped", "stop_as_failure": "Stop as failure"}
    figure = eol.censoring_bias(study, methods, names)
    spec = figure.as_dict()
    hline = [layer for layer in spec["layers"] if layer["geom"] == "hline"][0]
    assert hline["yintercept"] == 456.0
    line = [layer for layer in spec["layers"] if layer["geom"] == "line"][0]
    assert {"Censored fit", "Stop as failure"} <= set(line["data"]["label"])
    assert "<svg" in inline_svg(figure)


def test_knee_draws_the_diagonal_and_the_slopes_in_points_per_100_cycles():
    slopes = pd.DataFrame({"cell": ["A_1", "B_1"], "early": [0.02, 0.05], "late": [0.05, 0.01], "ratio": [2.5, 0.2]})
    tab = pd.DataFrame({"cell": ["A_1", "B_1"], "CellType": ["A", "B"], "eol": [600.0, 900.0]})
    figure = eol.knee(slopes, tab, COLOURS)
    spec = figure.as_dict()
    assert [layer for layer in spec["layers"] if layer["geom"] == "abline"][0]["slope"] == 1.0
    assert sorted(spec["data"]["early"]) == [2.0, 5.0] and sorted(spec["data"]["late"]) == [1.0, 5.0]
    assert "<svg" in inline_svg(figure)


def test_quote_by_stop_draws_one_interval_per_prior_and_stop_with_the_observed_line():
    rows = pd.DataFrame(
        {
            "stop": [500.0] * 4 + [600.0] * 4,
            "prior": ["Wide", "Wide", "Tight", "Tight"] * 2,
            "chemistry": ["A", "B"] * 4,
            "lower": [400.0, 500.0, 450.0, 520.0, 330.0, 520.0, 340.0, 530.0],
            "median": [900.0, 950.0, 800.0, 850.0, 470.0, 780.0, 480.0, 790.0],
            "upper": [9000.0, 9500.0, 2000.0, 2100.0, 540.0, 1400.0, 520.0, 1300.0],
        }
    )
    figure = eol.quote_by_stop(rows, "A", 533.0, {"Wide": "#64748B", "Tight": "#0369A1"}, upto=2500.0, spread=10.0)
    spec = figure.as_dict()
    data = spec["data"]
    assert [layer for layer in spec["layers"] if layer["geom"] == "hline"][0]["yintercept"] == 533.0
    assert len(data["x"]) == 4 and max(data["upper"]) == 2500.0  # chemistry A only; the long interval is cut
    assert sorted(set(data["x"])) == [495.0, 505.0, 595.0, 605.0]  # two priors side by side at each stop
    assert "<svg" in inline_svg(figure)


def test_accuracy_takes_the_line_type_of_each_method_when_given():
    summary = pd.DataFrame({"stop": [500.0, 600.0] * 2, "method": ["A"] * 2 + ["B"] * 2, "value": [1.0, 2.0, 2.0, 3.0]})
    figure = eol.accuracy(
        summary, "value", "Value", {"A": "#0369A1", "B": "#64748B"}, linetypes={"A": "solid", "B": "dotted"}
    )
    scale = [s for s in figure.as_dict()["scales"] if s.get("aesthetic") == "linetype"][0]
    assert scale["values"] == ["solid", "dotted"]


def test_censoring_bias_can_draw_the_share_above_the_truth_with_a_line_at_one_half():
    study = pd.DataFrame(
        {
            "stop": [500.0, 600.0],
            "method": ["drop", "drop"],
            "median": [300.0, 350.0],
            "above": [0.1, 0.3],
            "truth": 368.0,
        }
    )
    figure = eol.censoring_bias(study, {"drop": "#64748B"}, {"drop": "Dropped"}, value="above")
    spec = figure.as_dict()
    assert [layer for layer in spec["layers"] if layer["geom"] == "hline"][0]["yintercept"] == 0.5
    assert [layer for layer in spec["layers"] if layer["geom"] == "line"][0]["mapping"]["y"] == "above"


def test_accuracy_limits_the_vertical_axis_and_relabels_the_horizontal_one():
    summary = pd.DataFrame({"stop": [600.0, 700.0], "method": ["A", "A"], "value": [1.0, 2.0]})
    figure = eol.accuracy(summary, "value", "Value", {"A": "#0369A1"}, ylim=(0.0, 5.0), xlabel="End of the step")
    spec = figure.as_dict()
    assert [s for s in spec["scales"] if s.get("aesthetic") == "y"][0]["limits"] == [0.0, 5.0]
    assert spec["layers"] and "End of the step" in str(spec)


def test_skill_by_share_draws_the_band_the_two_lines_and_the_zero_of_the_proven_life():
    pooled = pd.DataFrame({"share": [0.0, 0.5], "skill": [-20.0, -10.0]})
    bands = pd.DataFrame(
        {"share": [0.0, 0.5], "median": [-15.0, -8.0], "lower": [-20.0, -12.0], "upper": [-10.0, -4.0]}
    )
    figure = eol.skill_by_share(pooled, bands, ("Cells", "Batches"), ("#0369A1", "#64748B"))
    spec = figure.as_dict()
    geoms = [layer["geom"] for layer in spec["layers"]]
    assert geoms.count("hline") == 1 and "ribbon" in geoms and geoms.count("line") == 1
    assert [layer for layer in spec["layers"] if layer["geom"] == "hline"][0]["yintercept"] == 0.0
    assert "<svg" in inline_svg(figure)


def test_extrapolation_cuts_a_line_that_runs_off_the_axis_and_marks_the_observed_life():
    curve = pd.DataFrame({"cycle": [0.0, 500.0, 1000.0], "loss": [0.0, 5.0, 12.0]})
    lines = pd.DataFrame(
        {"stop": [500.0, 1000.0], "loss0": [5.0, 12.0], "slope": [0.001, 0.01], "crossing": [20000.0, 1800.0]}
    )
    figure = eol.extrapolation(curve, lines, life=1900.0, colour="#0369A1", upto=2500.0)
    spec = figure.as_dict()
    segment = [layer for layer in spec["layers"] if layer["geom"] == "segment"][0]["data"]
    assert list(segment["end"]) == [2500.0, 1800.0]  # the slow line is cut at the edge, the other ends at the crossing
    assert list(segment["end_loss"]) == pytest.approx([7.0, 20.0])  # where each line is when it ends
    assert list([layer for layer in spec["layers"] if layer["geom"] == "point"][-1]["data"]["x"]) == [1900.0]
    assert "<svg" in inline_svg(figure)


def test_skill_by_share_adds_a_third_line_when_another_data_set_is_given():
    pooled = pd.DataFrame({"share": [0.0, 0.5], "skill": [-20.0, -10.0]})
    bands = pd.DataFrame(
        {"share": [0.0, 0.5], "median": [-15.0, -8.0], "lower": [-20.0, -12.0], "upper": [-10.0, -4.0]}
    )
    other = pd.DataFrame({"share": [0.0, 0.5], "skill": [-4.0, 0.4]})
    figure = eol.skill_by_share(
        pooled, bands, ("Cells", "Batches"), ("#0369A1", "#64748B"), other, "Laboratory", "#1E293B"
    )
    spec = figure.as_dict()
    line = [layer for layer in spec["layers"] if layer["geom"] == "line"][0]
    assert set(line["data"]["label"]) == {"Cells", "Batches", "Laboratory"}
    assert [s for s in spec["scales"] if s.get("aesthetic") == "linetype"][0]["values"] == [
        "solid",
        "dashed",
        "solid",
    ]  # the other data set is a thin dark solid line, told apart by colour and weight
    assert [s for s in spec["scales"] if s.get("aesthetic") == "size"][0]["values"] == [1.6, 1.0, 1.0]
    labels = [layer for layer in spec["layers"] if layer["geom"] == "text"][0]["data"]["label"]
    assert list(labels) == ["Rating at the stop"]  # the dotted zero line is named on the figure


def test_accuracy_names_the_dotted_reference_line_under_it_at_the_right_end():
    summary = pd.DataFrame({"stop": [500.0, 600.0], "method": ["A", "A"], "value": [0.4, 0.8]})
    figure = eol.accuracy(summary, "value", "Value", {"A": "#0369A1"}, reference=0.9, reference_label="Intended 90%")
    text = [layer for layer in figure.as_dict()["layers"] if layer["geom"] == "text"][0]["data"]
    assert list(text["label"]) == ["Intended 90%"] and list(text["x"]) == [600.0] and list(text["y"])[0] < 0.9
    unnamed = eol.accuracy(summary, "value", "Value", {"A": "#0369A1"}, reference=0.9)
    assert not any(layer["geom"] == "text" for layer in unnamed.as_dict()["layers"])
