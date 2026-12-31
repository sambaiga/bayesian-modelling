"""The hand-written predictive of the onset model against the posterior predictive of PyMC, and the sampler checks."""

import numpy as np
import pymc as pm
import pytest

from application.agriculture import onset_model as om
from application.battery import hierarchical as hier
from bayes.inference import dataset
from tests.test_advice import record


@pytest.fixture(scope="module")
def fitted():
    data = om.prepare(record())
    with om.onset_model(data, "partial", om.PRIORS["Physical"], shared_season=False):
        idata = pm.sample(draws=300, tune=1000, chains=2, cores=1, random_seed=1, target_accept=0.99, progressbar=False)
        predictive = pm.sample_posterior_predictive(idata, var_names=["time"], random_seed=2, progressbar=False)
    return data, idata, predictive


def test_the_hand_written_predictive_agrees_with_the_posterior_predictive_of_pymc(fitted):
    data, idata, predictive = fitted
    drawn = dataset(predictive, "posterior_predictive")["time"]
    for number in np.flatnonzero(data["event"])[:3]:  # a record with an onset is not censored, so PyMC does not clip it
        pymc_draws = om.SCALE * drawn.isel(obs=int(number)).to_numpy().ravel()
        mine = om.predictive(
            idata, np.array([data["region"][number]]), np.array([data["x"][number]]), np.random.default_rng(0), 100_000
        )[:, 0]
        assert np.quantile(mine, [0.1, 0.5, 0.9]) == pytest.approx(np.quantile(pymc_draws, [0.1, 0.5, 0.9]), rel=0.12)


def test_the_convergence_report_includes_the_energy_diagnostic_and_a_healthy_fit_passes_it(fitted):
    _, idata, _ = fitted
    report = hier.convergence(idata)
    assert set(report) == {"divergences", "r_hat", "ess_bulk", "ess_tail", "bfmi_min"}
    assert report["bfmi_min"] > 0.3 and report["divergences"] == 0
