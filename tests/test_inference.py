import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bayes import inference


def fit(log_likelihood: np.ndarray):  # noqa: ANN201
    """A fit with a stored log likelihood, for the comparison tests."""
    generator = np.random.default_rng(0)
    return inference.make(
        posterior=xr.Dataset({"mu": (("chain", "draw"), generator.normal(size=log_likelihood.shape[:2]))}),
        log_likelihood=xr.Dataset({"y": (("chain", "draw", "obs"), log_likelihood)}),
    )


def test_dataset_returns_a_dataset_on_which_stack_works():
    posterior = xr.Dataset({"mu": (("chain", "draw"), np.arange(6.0).reshape(2, 3))})
    stacked = inference.dataset(inference.make(posterior=posterior)).stack(sample=("chain", "draw"))
    assert stacked.sizes["sample"] == 6 and sorted(stacked["mu"].to_numpy()) == list(range(6))


def test_pointwise_elpd_sums_to_the_total_score_of_the_fit():
    generator = np.random.default_rng(1)
    idata = fit(generator.normal(-1.0, 0.3, size=(2, 200, 5)))
    result = az.loo(idata, pointwise=True)
    total = result.elpd_loo if hasattr(result, "elpd_loo") else result.elpd
    scores = inference.pointwise_elpd(result)
    assert scores.shape == (5,) and scores.sum() == pytest.approx(float(total))


def test_compare_loo_orders_the_models_best_first_and_never_reports_a_negative_gap():
    generator = np.random.default_rng(2)
    good = fit(generator.normal(-0.5, 0.2, size=(2, 200, 8)))
    poor = fit(generator.normal(-2.0, 0.2, size=(2, 200, 8)))
    table = inference.compare_loo({"poor": poor, "good": good})
    assert list(table.columns) == ["elpd_loo", "p_loo", "elpd_diff", "dse"]
    assert list(table.index) == ["good", "poor"] and table.loc["good", "elpd_diff"] == 0.0
    assert (table["elpd_diff"] >= 0).all() and table.loc["poor", "elpd_diff"] > 5.0  # about 8 observations by 1.5 each


def test_compare_loo_is_not_rounded():
    generator = np.random.default_rng(3)
    fits = {
        "first": fit(generator.normal(-1.0, 0.3, size=(2, 200, 6))),
        "second": fit(generator.normal(-1.1, 0.3, size=(2, 200, 6))),
    }
    table = inference.compare_loo(fits)
    totals = {name: inference.pointwise_elpd(az.loo(idata, pointwise=True)).sum() for name, idata in fits.items()}
    best = max(totals, key=totals.get)
    assert table.index[0] == best
    assert table.loc[best, "elpd_loo"] == pytest.approx(totals[best], abs=1e-5)  # six decimals, not rounded
    other = min(totals, key=totals.get)
    assert table.loc[other, "elpd_diff"] == pytest.approx(totals[best] - totals[other], abs=1e-5)


def test_rank_histogram_is_flat_for_chains_from_one_distribution():
    draws = np.random.default_rng(1).normal(size=(4, 2000))
    table = inference.rank_histogram(draws, bins=10)
    assert len(table) == 40 and table["count"].sum() == 8000
    assert (table["count"] - table["expected"]).abs().max() < 0.2 * table["expected"].iloc[0]


def test_rank_histogram_piles_a_shifted_chain_into_one_end():
    draws = np.random.default_rng(2).normal(size=(4, 1000))
    draws[0] += 5.0
    table = inference.rank_histogram(draws, bins=10)
    first = table[table["chain"] == 1].set_index("bin")["count"]
    assert first.iloc[-1] > 3 * first.iloc[0]


def test_rank_histogram_rejects_a_flat_array():
    with pytest.raises(ValueError):
        inference.rank_histogram(np.arange(5.0))


def test_power_scaling_flags_a_prior_and_a_likelihood_that_both_move_the_posterior():
    import pymc as pm

    from bayes import lifetime

    with lifetime.failure_model(4.0, 40.0, 1, 2.85):
        idata = pm.sample(500, tune=500, chains=4, cores=1, random_seed=1, progressbar=False)
        pm.compute_log_likelihood(idata, progressbar=False)
        pm.stats.compute_log_prior(idata, progressbar=False)
    result = inference.power_scaling(idata)
    assert result["prior"] > 0.05 and result["likelihood"] > 0.05
    assert "prior-data conflict" in str(result["diagnosis"])
