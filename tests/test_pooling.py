import numpy as np
import pymc as pm
import pytest

from bayes import pooling, workflow


def two_groups(seed: int = 0):
    generator = np.random.default_rng(seed)
    groups = np.array(["few"] * 3 + ["many"] * 60)
    values = np.concatenate([generator.normal(3.0, 2.0, 3), generator.normal(-1.0, 2.0, 60)])
    return values, groups


def test_the_weight_is_one_without_data_and_falls_as_the_group_grows():
    assert pooling.shrinkage_weight(0, sigma=2.0, tau=1.0) == 1.0
    assert pooling.shrinkage_weight(4, sigma=2.0, tau=1.0) == pytest.approx(0.5)
    weights = np.asarray(pooling.shrinkage_weight(np.array([1, 10, 100, 1000]), sigma=2.0, tau=1.0))
    assert np.all(np.diff(weights) < 0) and weights[-1] < 0.01


def test_the_weight_refuses_a_non_positive_scale_or_a_negative_count():
    with pytest.raises(ValueError):
        pooling.shrinkage_weight(3, sigma=0.0, tau=1.0)
    with pytest.raises(ValueError):
        pooling.shrinkage_weight(-1, sigma=1.0, tau=1.0)


def test_the_posterior_of_partial_pooling_equals_the_closed_form_for_known_variances():
    values, groups = two_groups()
    sigma, tau, centre = 2.0, 1.5, 0.5
    model = pooling.group_means_model(values, groups, "partial", centre=centre, spread=tau, noise=sigma)
    idata = workflow.fit(model, 1, draws=2000, tune=500, chains=2)
    posterior = idata.posterior["theta"].mean(("chain", "draw"))
    spread = idata.posterior["theta"].std(("chain", "draw"))
    for name in ("few", "many"):
        observed = values[groups == name]
        weight = pooling.shrinkage_weight(len(observed), sigma, tau)
        mean = (1 - weight) * observed.mean() + weight * centre
        sd = np.sqrt(sigma**2 * tau**2 / (sigma**2 + len(observed) * tau**2))
        assert float(posterior.sel(group=name)) == pytest.approx(mean, abs=4 * sd / np.sqrt(2000))
        assert float(spread.sel(group=name)) == pytest.approx(sd, rel=0.1)


def test_the_small_group_is_pulled_further_than_the_large_group_and_complete_pooling_has_one_mean():
    values, groups = two_groups()
    fits = {
        kind: workflow.fit(pooling.group_means_model(values, groups, kind), 1, draws=400, tune=400, chains=2)
        for kind in pooling.POOLING
    }
    mean = {kind: fit.posterior["theta"].mean(("chain", "draw")) for kind, fit in fits.items()}
    pull = {
        name: abs(float(mean["partial"].sel(group=name) - mean["none"].sel(group=name))) for name in ("few", "many")
    }
    assert pull["few"] > pull["many"]
    assert float(mean["complete"].std()) == pytest.approx(0.0, abs=1e-9)


def test_a_new_group_has_the_spread_of_the_groups_and_not_that_of_a_group_mean():
    generator = np.random.default_rng(3)
    groups = np.repeat(np.arange(30), 5)
    values = generator.normal(generator.normal(0.0, 2.0, 30)[groups], 1.0)
    model = pooling.group_means_model(values, groups, "partial")
    idata = workflow.fit(model, 2, draws=500, tune=500, chains=2)
    draws = pooling.new_group_draws(idata, np.random.default_rng(0))
    assert draws.std() == pytest.approx(2.0, rel=0.3)


def test_the_model_refuses_an_unknown_pooling_and_mismatched_arrays():
    with pytest.raises(ValueError, match="pooling"):
        pooling.group_means_model(np.ones(3), np.arange(3), "other")
    with pytest.raises(ValueError, match="length"):
        pooling.group_means_model(np.ones(3), np.arange(4))
    with pytest.raises(ValueError, match="positive"):
        pooling.group_means_model(np.ones(3), np.arange(3), spread=0.0)


def effect_model(pooling_name: str, size: int = 4):
    with pm.Model(coords={"region": list("abcd")[:size]}) as model:
        effect = pooling.pooled_effect("slope", "region", size, pooling_name, (0.0, 1.0), 0.3)
        pm.Normal("y", effect, 1.0, observed=np.zeros(size))
    return model


def test_the_effect_has_the_names_of_each_level_of_pooling():
    names = {mode: {v.name for v in effect_model(mode).unobserved_RVs} for mode in pooling.POOLING}
    assert names["partial"] == {"centre", "spread", "offset", "slope"}
    assert names["complete"] == {"common", "slope"}
    assert names["none"] == {"slope"}


def test_complete_pooling_gives_every_group_the_value_of_the_common_effect():
    model = effect_model("complete")
    values = pm.draw(pm.do(model, {"common": 0.7})["slope"])
    assert values.shape == (4,) and np.allclose(values, 0.7)


def test_partial_pooling_is_the_centre_plus_the_spread_times_the_offsets():
    model = effect_model("partial")
    offsets = np.array([1.0, -1.0, 0.5, 0.0])
    values = pm.draw(pm.do(model, {"centre": 0.2, "spread": 0.5, "offset": offsets})["slope"])
    assert np.allclose(values, 0.2 + 0.5 * offsets)


def test_the_effect_refuses_an_unknown_pooling():
    with pytest.raises(ValueError):
        effect_model("hierarchical")
