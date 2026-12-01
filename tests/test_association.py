import numpy as np
import pandas as pd
import pytest

from bayes.climate import association


def test_a_linear_relation_has_distance_correlation_one_and_no_gap_to_pearson():
    x = np.linspace(-2, 2, 40)
    assert association.distance_correlation(x, 3 * x + 1) == pytest.approx(1.0)


def test_a_v_shaped_relation_is_seen_by_distance_correlation_and_missed_by_pearson():
    x = np.linspace(-2, 2, 81)
    y = np.abs(x)
    assert abs(np.corrcoef(x, y)[0, 1]) < 1e-9
    assert association.distance_correlation(x, y) > 0.4


def test_independent_samples_have_a_small_distance_correlation_of_about_one_over_root_n():
    rng = np.random.default_rng(1)
    value = association.distance_correlation(rng.normal(size=400), rng.normal(size=400))
    assert value < 0.15


def test_distance_correlation_refuses_mismatched_or_tiny_samples():
    with pytest.raises(ValueError, match="same length"):
        association.distance_correlation(np.zeros(5), np.zeros(4))
    with pytest.raises(ValueError, match="three points"):
        association.distance_correlation(np.zeros(2), np.zeros(2))


def test_the_association_uses_censored_seasons_by_ranking_them_above_every_onset():
    index = np.arange(10, dtype=float)
    time = 90.0 - 5.0 * index  # the onset falls as the index rises
    event = np.ones(10, dtype=bool)
    time[0], event[0] = 92.0, False  # the lowest index has no onset: the latest season
    table = pd.DataFrame({"region": "A", "time": time, "event": event, "dmi": index})
    result = association.association(table).set_index("sample")
    assert result.loc["confirmed", "n"] == 9 and result.loc["all", "n"] == 10
    assert result.loc["all", "spearman"] == pytest.approx(-1.0)  # a perfect monotone relation once the order is used
    assert result.loc["confirmed", "spearman"] == pytest.approx(-1.0)
    assert result.loc["all", "gap"] == pytest.approx(result.loc["all", "distance"] - abs(result.loc["all", "pearson"]))
