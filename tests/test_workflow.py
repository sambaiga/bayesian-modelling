import importlib.util

import numpy as np
import pymc as pm
import pytest

from application.agriculture import model as climate_model
from application.battery import hierarchical
from bayes import workflow

SETTINGS = {"draws": 100, "tune": 100, "chains": 2}


def normal_model(seed: int = 0) -> pm.Model:
    observed = np.random.default_rng(seed).normal(1.0, 2.0, size=40)
    with pm.Model() as model:
        mean = pm.Normal("mean", 0.0, 5.0)
        spread = pm.HalfNormal("spread", 5.0)
        pm.Normal("y", mean, spread, observed=observed)
    return model


def test_fit_reproduces_the_direct_call_of_the_sampler_with_the_same_seed():
    model = normal_model()
    mine = workflow.fit(model, 3, target_accept=0.9, **SETTINGS)
    with model:
        direct = pm.sample(
            **SETTINGS, cores=2, target_accept=0.9, nuts_sampler="pymc", random_seed=3, progressbar=False
        )
    assert np.array_equal(mine.posterior["mean"].to_numpy(), direct.posterior["mean"].to_numpy())


def test_fit_reads_a_stored_fit_and_does_not_sample_again(tmp_path, monkeypatch):
    model = normal_model()
    path = tmp_path / "fit.nc"
    first = workflow.fit(model, 1, path=path, **SETTINGS)
    assert path.exists()
    monkeypatch.setattr(pm, "sample", lambda *args, **kwargs: pytest.fail("sampled again"))
    again = workflow.fit(model, 99, path=path, **SETTINGS)
    assert np.allclose(again.posterior["mean"].to_numpy(), first.posterior["mean"].to_numpy())


def test_the_log_likelihood_is_stored_only_when_it_is_asked_for():
    model = normal_model()
    plain = workflow.fit(model, 1, **SETTINGS)
    with_ll = workflow.fit(model, 1, log_likelihood=True, **SETTINGS)
    assert "log_likelihood" not in plain.children
    assert with_ll.log_likelihood["y"].shape[-1] == 40


def test_an_unknown_sampler_is_refused_before_anything_is_sampled():
    with pytest.raises(ValueError, match="sampler"):
        workflow.fit(normal_model(), 1, sampler="stan", **SETTINGS)


def test_a_sampler_whose_package_is_missing_says_so(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="nutpie"):
        workflow.fit(normal_model(), 1, sampler="nutpie", **SETTINGS)


def test_the_convergence_report_of_a_simple_model_is_healthy():
    report = workflow.convergence(workflow.fit(normal_model(), 2, draws=300, tune=300, chains=2))
    assert set(report) == {"divergences", "r_hat", "ess_bulk", "ess_tail", "bfmi_min"}
    assert report["divergences"] == 0 and report["r_hat"] < 1.05 and report["bfmi_min"] > 0.3


def test_the_older_entry_points_use_the_same_code_and_name():
    assert hierarchical.convergence is workflow.convergence
    model = normal_model()
    idata, divergences = climate_model.sample(model, 4, 100, 100, 2, target_accept=0.9)
    direct = workflow.fit(model, 4, target_accept=0.9, **SETTINGS)
    assert divergences == 0
    assert np.array_equal(idata.posterior["mean"].to_numpy(), direct.posterior["mean"].to_numpy())


@pytest.mark.parametrize("sampler", ["nutpie", "numpyro"])
def test_an_installed_alternative_sampler_gives_the_posterior_of_the_default_sampler(sampler):
    if importlib.util.find_spec(sampler) is None:
        pytest.skip(f"{sampler} is not installed")
    model = normal_model()
    default = workflow.fit(model, 1, draws=500, tune=500, chains=2)
    other = workflow.fit(model, 1, draws=500, tune=500, chains=2, sampler=sampler)
    assert other.posterior["mean"].mean().item() == pytest.approx(default.posterior["mean"].mean().item(), abs=0.2)
    assert workflow.convergence(other)["divergences"] == 0


def test_variational_fit_recovers_the_conjugate_posterior_of_a_normal_mean():
    values = np.random.default_rng(2).normal(1.0, 2.0, 50)
    with pm.Model() as model:
        mu = pm.Normal("mu", 0.0, 10.0)
        pm.Normal("y", mu, 2.0, observed=values)
    idata = workflow.fit_variational(model, seed=1, draws=2000, iterations=15000)
    exact_precision = 1 / 10.0**2 + len(values) / 2.0**2
    exact_mean = values.sum() / 2.0**2 / exact_precision
    posterior = idata.posterior["mu"]
    assert posterior.sizes["chain"] == 1 and posterior.sizes["draw"] == 2000
    assert float(posterior.mean()) == pytest.approx(exact_mean, abs=0.05)
    assert float(posterior.std()) == pytest.approx(exact_precision**-0.5, rel=0.15)


def test_variational_fit_refuses_an_unknown_method():
    with pm.Model() as model:
        pm.Normal("x", 0.0, 1.0)
    with pytest.raises(ValueError):
        workflow.fit_variational(model, seed=1, method="laplace")
