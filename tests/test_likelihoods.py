import numpy as np
import pymc as pm
import pytest
from scipy import stats

from bayes import likelihoods, workflow


def logp_of(model: pm.Model) -> np.ndarray:
    return np.asarray(model.logp(sum=False)[0].eval())  # ty: ignore[not-subscriptable]


def test_the_censor_bounds_are_infinite_for_events_and_the_time_for_the_rest():
    bounds = likelihoods.censor_bounds(np.array([2.0, 3.0, 4.0]), np.array([True, False, True]))
    assert np.isinf(bounds[0]) and bounds[1] == 3.0 and np.isinf(bounds[2])
    with pytest.raises(ValueError):
        likelihoods.censor_bounds(np.array([0.0]), np.array([True]))
    with pytest.raises(ValueError):
        likelihoods.censor_bounds(np.array([1.0, 2.0]), np.array([True]))


def test_a_censored_weibull_record_contributes_its_survival_and_an_observed_one_its_density():
    time, event = np.array([1.5, 2.0, 0.7]), np.array([True, False, False])
    with pm.Model() as model:
        likelihoods.right_censored("life", pm.Weibull.dist(alpha=2.0, beta=1.3), time, event)
    expected = np.where(
        event, stats.weibull_min.logpdf(time, 2.0, scale=1.3), stats.weibull_min.logsf(time, 2.0, scale=1.3)
    )
    assert logp_of(model) == pytest.approx(expected, abs=1e-9)


def test_the_negative_binomial_has_the_mean_of_rate_times_exposure_and_the_density_of_scipy():
    counts, exposure = np.array([0, 3, 9]), np.array([1.0, 2.0, 4.0])
    rate, dispersion = 1.5, 3.0
    with pm.Model() as model:
        likelihoods.negative_binomial("n", rate, dispersion, exposure, observed=counts)
    mean = rate * exposure
    expected = stats.nbinom.logpmf(counts, dispersion, dispersion / (dispersion + mean))
    assert logp_of(model) == pytest.approx(expected, abs=1e-9)


def test_the_zero_inflated_density_has_a_structural_zero_and_the_negative_binomial_elsewhere():
    counts, exposure = np.array([0, 0, 4]), np.array([1.0, 3.0, 2.0])
    zero, rate, dispersion = 0.3, 2.0, 2.5
    with pm.Model() as model:
        likelihoods.zero_inflated_negative_binomial("n", zero, rate, dispersion, exposure, observed=counts)
    mean = rate * exposure
    base = stats.nbinom.pmf(counts, dispersion, dispersion / (dispersion + mean))
    expected = np.log(np.where(counts == 0, zero + (1 - zero) * base, (1 - zero) * base))
    assert logp_of(model) == pytest.approx(expected, abs=1e-9)


def test_an_exposure_that_is_not_positive_is_refused():
    with pm.Model(), pytest.raises(ValueError):
        likelihoods.negative_binomial("n", 1.0, 1.0, exposure=np.array([1.0, 0.0]), observed=np.array([1, 2]))


def test_the_censored_fit_recovers_the_mean_that_ignoring_the_censoring_underestimates():
    generator = np.random.default_rng(5)
    life = generator.exponential(10.0, size=300)
    horizon = 12.0
    time, event = np.minimum(life, horizon), life <= horizon
    with pm.Model() as censored:
        mean = pm.LogNormal("mean", np.log(8.0), 1.0)
        likelihoods.right_censored("life", pm.Exponential.dist(lam=1.0 / mean), time, event)
    with pm.Model() as naive:
        mean = pm.LogNormal("mean", np.log(8.0), 1.0)
        pm.Exponential("life", lam=1.0 / mean, observed=time)
    right = workflow.fit(censored, 1, draws=500, tune=500, chains=2).posterior["mean"].mean().item()
    wrong = workflow.fit(naive, 1, draws=500, tune=500, chains=2).posterior["mean"].mean().item()
    assert right == pytest.approx(10.0, rel=0.15)
    assert wrong < 0.8 * right
