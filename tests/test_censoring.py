import numpy as np
import pytest

from application.battery import censoring


def test_weibull_quantile_matches_the_closed_form_and_inverts_the_survival_function():
    shape, scale = 3.0, 800.0
    q = censoring.weibull_quantile(shape, scale, 0.1)
    assert q == pytest.approx(scale * (-np.log(0.9)) ** (1 / shape))
    assert np.exp(-((q / scale) ** shape)) == pytest.approx(0.9)  # 10% have failed by q


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1])
def test_weibull_quantile_rejects_p_outside_the_open_interval(p):
    with pytest.raises(ValueError, match="p must lie"):
        censoring.weibull_quantile(2.0, 1.0, p)


def test_fit_weibull_recovers_the_parameters_from_complete_and_from_censored_records():
    rng = np.random.default_rng(1)
    lives = 800.0 * rng.weibull(4.0, 20000)
    shape, scale = censoring.fit_weibull(lives, np.ones(lives.size))
    assert shape == pytest.approx(4.0, rel=0.03) and scale == pytest.approx(800.0, rel=0.01)
    stop = np.quantile(lives, 0.6)  # 40% of the records are censored
    seen = np.minimum(lives, stop)
    shape, scale = censoring.fit_weibull(seen, (lives <= stop).astype(float))
    assert shape == pytest.approx(4.0, rel=0.04) and scale == pytest.approx(800.0, rel=0.02)


def test_fit_weibull_needs_a_failure_and_positive_times():
    with pytest.raises(ValueError, match="at least one failure"):
        censoring.fit_weibull(np.array([1.0, 2.0]), np.zeros(2))
    with pytest.raises(ValueError, match="positive"):
        censoring.fit_weibull(np.array([0.0, 2.0]), np.ones(2))


def test_the_bias_study_shows_each_method_against_the_known_truth():
    table = censoring.bias_study(13, 4.0, 800.0, (600.0, 800.0), repeats=300, seed=2)
    at = table[table["stop"] == 600.0].set_index("method")
    assert at.loc["censored", "bias"] == pytest.approx(0.0, abs=40.0)  # close to the truth
    assert at.loc["drop", "bias"] < -40.0  # keeps only the fast cells
    assert at.loc["stop_as_failure", "bias"] > at.loc["censored", "bias"] + 20.0  # moves the life towards the stop
    assert (table["truth"] == censoring.weibull_quantile(4.0, 800.0)).all()
    assert table["usable"].between(0, 1).all()


def test_the_bias_study_uses_fewer_batches_when_the_stop_is_early():
    table = censoring.bias_study(13, 4.0, 800.0, (400.0, 1000.0), repeats=200, seed=3)
    usable = table.groupby("stop")["usable"].first()
    assert usable[400.0] < usable[1000.0] and usable[1000.0] > 0.9


def test_the_bias_study_rejects_a_batch_smaller_than_the_failures_it_needs():
    with pytest.raises(ValueError, match="at least min_failures"):
        censoring.bias_study(2, 4.0, 800.0, (500.0,), repeats=1)
