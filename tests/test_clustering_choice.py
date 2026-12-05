from milia.cluster import validation
import numpy as np
import pandas as pd
import pytest

from bayes.clustering import choice


def blobs() -> np.ndarray:
    """Three tight, well-separated groups of 20 points, so every sound rule chooses three."""
    generator = np.random.default_rng(0)
    centres = np.repeat(np.array([[0.0, 0.0], [8.0, 8.0], [0.0, 8.0]]), 20, axis=0)
    return centres + generator.normal(scale=0.4, size=centres.shape)


@pytest.fixture(scope="module")
def sweep() -> pd.DataFrame:
    return validation.sweep(blobs(), range(2, 6), resampling=True, bootstrap=5, splits=3, jobs=1)


def test_the_population_keeps_four_patterns_of_thirty_and_the_irregular_meters_and_drops_the_vacant_one():
    drawn = choice.population(seed=3)
    assert drawn.shapes.shape == (124, 48)
    assert np.bincount(drawn.truth[drawn.truth >= 0]).tolist() == [30, 30, 30, 30]
    assert int((drawn.truth < 0).sum()) == 4
    assert np.allclose(drawn.shapes.max(axis=1), 1.0)


def test_the_rules_find_three_well_separated_groups(sweep):
    chosen = choice.choices(sweep)
    assert chosen["Weighted Borda"] == 3 and chosen["Silhouette"] == 3 and chosen["Equal-weight Borda"] == 3
    assert "Inertia elbow" in chosen


def test_a_minimum_size_leaves_out_the_elbow_and_removes_candidates_with_a_small_group(sweep):
    chosen = choice.choices(sweep, minimum=15)
    assert "Inertia elbow" not in chosen
    small = set(sweep.loc[sweep["smallest"] < 15, "k"])
    assert not small & set(chosen.values())


def test_recovery_counts_the_populations_that_return_the_planted_number():
    results = pd.DataFrame(
        {
            "noise": [0.3] * 6,
            "seed": [1, 2, 3, 1, 2, 3],
            "minimum": [0, 0, 0, 9, 9, 9],
            "rule": ["Weighted Borda"] * 6,
            "k": [4, 5, 4, 4, 4, 4],
        }
    )
    row = choice.recovery(results).iloc[0]
    assert (row["none"], row["minimum"], row["populations"]) == (2, 3, 3)


def test_recovery_leaves_the_minimum_missing_for_a_rule_without_one():
    results = pd.DataFrame(
        {
            "noise": [1.0, 1.0, 1.0],
            "seed": [1, 2, 1],
            "minimum": [0, 0, 9],
            "rule": ["Inertia elbow", "Inertia elbow", "Silhouette"],
            "k": [4, 6, 4],
        }
    )
    table = choice.recovery(results).set_index("rule")
    assert table.loc["Inertia elbow", "none"] == 1 and np.isnan(table.loc["Inertia elbow", "minimum"])


def test_against_chance_marks_the_rank_choice_and_the_largest_excess(sweep):
    calibrated = pd.DataFrame({"k": [2, 3, 4], "excess": [0.2, 0.1, 0.5]})
    frame = choice.against_chance(sweep, calibrated).set_index("k")
    assert frame["rank"].tolist() == [False, True, False]
    assert frame["largest"].tolist() == [False, False, True]


def test_against_chance_refuses_a_rank_choice_that_was_not_checked(sweep):
    with pytest.raises(ValueError, match="does not hold"):
        choice.against_chance(sweep, pd.DataFrame({"k": [4, 5], "excess": [0.1, 0.2]}))


def test_the_study_records_every_rule_for_every_population_and_minimum():
    results = choice.study(seeds=[10, 11], noises=(0.3,), bootstrap=5)
    assert len(results) == 2 * (7 + 6)  # seven rules without a minimum, six with one (no elbow)
    assert set(results["minimum"]) == {0, 9} and results["k"].between(2, 8).all()


def test_scores_keep_every_candidate_and_mark_the_choice_with_and_without_a_minimum():
    sweep = pd.DataFrame(
        {
            "k": [2, 3, 4],
            "silhouette": [0.3, 0.5, 0.7],
            "davies": [0.9, 0.6, 0.4],
            "smallest": [40, 20, 3],
        }
    )
    frame = choice.scores(sweep, minimum=9)
    assert frame["k"].tolist() == [2, 3, 4]
    assert frame["admissible"].tolist() == [True, True, False]
    assert frame.loc[frame["top"], "k"].tolist() == [4] and frame.loc[frame["chosen"], "k"].tolist() == [3]


def test_stored_computes_once_and_then_reads_the_file(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return pd.DataFrame({"k": [2, 3], "score": [0.5, 0.25]})

    path = tmp_path / "cache" / "table.csv"
    first = choice.stored(path, compute)
    second = choice.stored(path, compute)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)
    assert first["score"].tolist() == [0.5, 0.25]


def test_composition_counts_every_meter_once_and_isolates_the_irregular_meters_at_five():
    people = choice.population(3)
    table = choice.composition(people, 5)
    assert table.to_numpy().sum() == len(people.shapes)
    assert table.iloc[-1].to_dict() == {"evening": 0, "morning": 0, "daytime": 0, "night": 0, "none": 4}


def test_recovery_leaves_the_count_without_a_minimum_missing_when_none_was_studied():
    results = pd.DataFrame(
        {"noise": [1.0, 1.0], "seed": [1, 2], "minimum": [9, 9], "rule": ["Silhouette"] * 2, "k": [4, 5]}
    )
    table = choice.recovery(results).set_index("rule")
    assert np.isnan(table.loc["Silhouette", "none"]) and table.loc["Silhouette", "minimum"] == 1
