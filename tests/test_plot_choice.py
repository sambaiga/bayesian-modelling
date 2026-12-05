import numpy as np
import pandas as pd
import pytest

from bayes.plot import choice as figures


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


def population() -> tuple[np.ndarray, np.ndarray]:
    hours = np.arange(48) / 2
    evening = np.exp(-((hours - 19) ** 2) / 4)
    morning = np.exp(-((hours - 7) ** 2) / 4)
    shapes = np.vstack([evening, evening, morning, morning, np.full(48, 0.5)])
    return shapes, np.array([0, 0, 1, 1, -1])


def test_the_day_shapes_name_each_pattern_and_the_meters_without_a_routine():
    shapes, truth = population()
    text = spec(figures.day_shapes(shapes, truth, ("evening", "morning")))
    assert "Evening" in text and "Morning" in text
    assert "One meter without a routine (orange)" in text


def test_the_day_shapes_count_several_irregular_meters_in_the_plural():
    shapes, truth = population()
    text = spec(figures.day_shapes(np.vstack([shapes, shapes[-1:]]), np.append(truth, -1), ("evening", "morning")))
    assert "Two meters without a routine (orange)" in text


def test_the_day_shapes_refuse_a_population_without_irregular_meters():
    shapes, truth = population()
    with pytest.raises(ValueError, match="without a routine"):
        figures.day_shapes(shapes[:4], truth[:4], ("evening", "morning"))


def test_rule_choices_colour_the_planted_number_apart_from_the_others():
    figure = figures.rule_choices({"Silhouette": 5, "Davies-Bouldin": 4}, planted=4)
    text = spec(figure)
    assert "Planted, 4" in text and "Planted number" in text and "Another number" in text


def test_borda_scores_label_the_smallest_group_and_name_the_removed_choice():
    frame = pd.DataFrame(
        {
            "k": [3, 4, 5],
            "score": [4.0, 5.0, 6.0],
            "smallest": [30, 30, 4],
            "admissible": [True, True, False],
            "top": [False, False, True],
            "chosen": [False, True, False],
        }
    )
    text = spec(figures.borda_scores(frame, minimum=9))
    assert "First without the minimum" in text and "Chosen with the minimum" in text and "4" in text


def test_excess_checks_name_the_three_checks_and_chance():
    calibrated = pd.DataFrame(
        {
            "k": [3, 4],
            "strengthexcess": [0.6, 0.5],
            "stabilityexcess": [0.7, 0.6],
            "subsampleexcess": [0.9, 0.8],
            "excess": [0.7, 0.6],
        }
    )
    text = spec(figures.excess_checks(calibrated))
    assert "Chance" in text and "Prediction strength" in text and "Agreement across subsamples" in text


def test_recovery_change_labels_the_counts_before_and_after_the_minimum():
    table = pd.DataFrame(
        {
            "rule": ["Weighted Borda", "Inertia elbow"],
            "noise": [0.3, 0.3],
            "none": [11.0, 0.0],
            "minimum": [30.0, np.nan],
            "populations": [30, 30],
        }
    )
    text = spec(figures.recovery_change(table, noise=0.3, minimum=9))
    assert "11 to 30" in text and "Minimum of 9" in text
    with pytest.raises(ValueError, match="no row"):
        figures.recovery_change(table, noise=1.0, minimum=9)


def test_rank_against_chance_names_both_choices():
    frame = pd.DataFrame(
        {"k": [2, 3, 4], "excess": [0.5, 0.7, 0.6], "rank": [True, False, False], "largest": [False, True, False]}
    )
    text = spec(figures.rank_against_chance(frame))
    assert "Rank's choice, K = 2" in text and "Largest excess, K = 3" in text


def test_rank_against_chance_keeps_a_negative_excess_on_the_axis():
    frame = pd.DataFrame(
        {
            "k": [2, 3, 4],
            "excess": [-0.2, -0.1, -0.3],
            "score": [3.0, 2.0, 1.0],
            "rank": [True, False, False],
            "largest": [False, True, False],
        }
    )
    plot = figures.rank_against_chance(frame).as_dict()
    limits = next(s["limits"] for s in plot["scales"] if s["aesthetic"] == "y" and "limits" in s)
    assert limits[0] <= -0.3 < 0.0 < limits[1]
