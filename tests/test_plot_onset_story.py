import numpy as np
import pandas as pd
import pytest

from application.agriculture import decision
from application.agriculture.onset import SeasonStory
from application.agriculture.plot import onset_story as story_plots


def spec(figure) -> str:
    """Every string in the data of the plot and of its layers, joined, so that a label can be searched for."""
    plot = figure.as_dict()
    frames = [plot.get("data")] + [layer.get("data") for layer in plot["layers"]]
    strings: list[str] = []
    for frame in frames:
        if frame is None:
            continue
        columns = frame.to_dict("list") if hasattr(frame, "to_dict") else frame
        strings += [str(value) for values in columns.values() for value in values if isinstance(value, str)]
    return "\n".join(strings)


def season() -> SeasonStory:
    rain = np.zeros(92)
    rain[53:56] = [3.0, 13.0, 7.0]  # a trigger on elapsed day 56
    return SeasonStory(
        dates=pd.date_range("2025-11-01", periods=92),
        rain=rain,
        trigger=56,
        trigger_days=(54, 55, 56),
        dry_start=69,
        dry_end=75,
        onset=89,
    )


def test_the_season_figure_names_the_trigger_the_record_day_and_the_onset_by_their_dates():
    text = spec(story_plots.season_rain(season(), 60.0))
    assert "First 20 mm in three days, 26 Dec" in text and "Record's best day, 30 Dec" in text
    assert "Onset, 28 Jan" in text and "Seven dry days" in text


def test_the_season_figure_refuses_a_season_without_a_trigger_or_an_onset():
    empty = season()._replace(trigger=None, trigger_days=None)
    with pytest.raises(ValueError, match="trigger and an onset"):
        story_plots.season_rain(empty, 60.0)


def test_the_false_start_figure_prints_the_count_of_each_region():
    counts = pd.DataFrame(
        {"region": ["A", "B"], "false_starts": [31, 23], "seasons": [44, 44], "share": [31 / 44, 23 / 44]}
    )
    text = spec(story_plots.false_start_share(counts, highlight="A"))
    assert "31 of 44" in text and "23 of 44" in text


def test_the_loss_figure_draws_every_ratio_and_needs_its_example_among_them():
    days = np.arange(1, 93, dtype=float)
    onsets = np.random.default_rng(0).uniform(20, 70, 80)
    results = decision.by_ratio(onsets, days, (10.0, 30.0, 60.0))
    text = spec(story_plots.loss_by_ratio(days, results))
    assert all(name in text for name in ("10 to 1", "30 to 1", "60 to 1"))
    with pytest.raises(ValueError, match="example ratio"):
        story_plots.loss_by_ratio(days, results, example=45.0)


def test_the_region_figure_writes_the_share_without_an_onset_only_where_there_is_one():
    summary = pd.DataFrame(
        {
            "region": ["A", "B"],
            "median": [66.5, 31.0],
            "best_day": [60.0, 44.0],
            "plateau_from": [40.0, 34.0],
            "plateau_to": [63.0, 45.0],
            "after_window": [0.34, 0.0],
        }
    )
    text = spec(story_plots.region_ranges(summary))
    assert "34% no onset" in text and "0% no onset" not in text


def test_the_update_figure_writes_the_prior_share_and_needs_both_priors():
    updates = pd.DataFrame(
        {
            "data": ["D", "D"],
            "prior": ["Physical", "Weak"],
            "centre": [-0.15, 0.0],
            "spread": [0.15, 0.5],
            "least_squares": [-0.197, -0.197],
            "mean": [-0.187, -0.193],
            "sd": [0.068, 0.076],
            "prior_share": [0.206, 0.023],
        }
    )
    assert "Prior share 20.6%" in spec(story_plots.slope_update(updates, "D"))
    with pytest.raises(ValueError, match="physical and a weak"):
        story_plots.slope_update(updates[updates["prior"] == "Weak"], "D")


def leader_end(figure) -> float:
    """The height at which the leader line of the trigger label ends."""
    layer = next(layer for layer in figure.as_dict()["layers"] if layer["geom"] == "segment")
    frame = layer["data"]
    return float(frame["yend"].iloc[0] if hasattr(frame, "iloc") else frame["yend"][0])


def test_a_trigger_that_starts_before_the_window_reads_only_the_days_inside_it():
    rain = np.zeros(92)
    rain[0] = 25.0  # the trigger completes on the first day, and its first two days lie before the window
    rain[91] = 50.0  # the last day, which a negative index would wrongly read
    story = season()._replace(rain=rain, trigger=1, trigger_days=(-1, 0, 1))
    figure = story_plots.season_rain(story, 60.0)
    assert "First 20 mm in three days, 1 Nov" in spec(figure)
    # an early trigger is labelled above its bars without a leader
    assert all(layer["geom"] != "segment" for layer in figure.as_dict()["layers"])


def test_a_late_trigger_has_a_leader_that_ends_just_above_its_tallest_bar():
    assert leader_end(story_plots.season_rain(season(), 60.0)) == pytest.approx(14.0)


def test_the_region_figure_draws_without_a_label_when_no_region_has_a_season_without_an_onset():
    summary = pd.DataFrame(
        {
            "region": ["A", "B"],
            "median": [40.0, 30.0],
            "best_day": [45.0, 44.0],
            "plateau_from": [40.0, 34.0],
            "plateau_to": [48.0, 46.0],
            "after_window": [0.0, 0.0],
        }
    )
    assert "<svg" in story_plots.region_ranges(summary).to_svg()


def test_a_season_with_unobserved_days_draws_them_as_no_rain():
    story = season()
    rain = story.rain.copy()
    rain[10:20] = np.nan
    assert "<svg" in story_plots.season_rain(story._replace(rain=rain), 60.0).to_svg()


def comparison() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rule": ["Series", "Series", "TMA", "TMA"],
            "region": ["A", "B", "A", "B"],
            "seasons": [44, 44, 44, 44],
            "censored": [15, 0, 4, 0],
            "false_starts": [31, 23, 12, 1],
            "median": [52.0, 31.0, 40.0, 14.5],
        }
    )


def test_the_rule_figure_writes_the_change_of_censoring_only_for_a_region_that_has_any():
    figure = story_plots.rule_shift(comparison(), "Series", "TMA")
    text = spec(figure)
    assert "15 to 4 no onset" in text and "0 to 0 no onset" not in text
    segment = next(layer for layer in figure.as_dict()["layers"] if layer["geom"] == "segment")
    assert list(segment["data"]["start"]) == [52.0, 31.0] and list(segment["data"]["end"]) == [40.0, 14.5]


def test_the_rule_figure_refuses_a_rule_that_the_comparison_lacks():
    with pytest.raises(ValueError, match="no rule"):
        story_plots.rule_shift(comparison(), "Series", "Other")
