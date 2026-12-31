import numpy as np
import pandas as pd
import pymc as pm
import pytest

from application.battery import beta_degradation

FEATURES = ["f1", "f2"]


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    generator = np.random.default_rng(3)
    cycle = np.tile(np.arange(20) * 40.0, 2)
    f1 = generator.normal(size=cycle.size)
    f2 = generator.normal(size=cycle.size)
    capacity = 1.05 - 0.0002 * cycle + 0.01 * f1 + generator.normal(0.0, 0.01, cycle.size)
    return pd.DataFrame({"cycle": cycle, "f1": f1, "f2": f2, "capacity": capacity})


@pytest.fixture(scope="module")
def fitted(frame):
    model, scaler = beta_degradation.beta_regression_model(frame, FEATURES)
    with model:
        idata = pm.sample(draws=80, tune=80, chains=2, cores=1, random_seed=1, progressbar=False, target_accept=0.9)
    return idata, model, scaler


def test_the_model_scales_the_target_to_the_open_unit_interval(frame):
    model, scaler = beta_degradation.beta_regression_model(frame, FEATURES)
    observed = model["y_data"].get_value()
    assert ((observed > 0) & (observed < 1)).all()
    assert scaler.n_features_in_ == len(FEATURES)


def test_predictions_have_one_ordered_interval_for_each_row(fitted, frame):
    idata, model, scaler = fitted
    predictions = beta_degradation.get_posterior_predictions(idata, model, scaler, frame, FEATURES, alpha=0.1)
    assert len(predictions) == len(frame)
    assert (predictions["hdi_low"] <= predictions["hdi_high"]).all()
    assert predictions["pred_mean"].between(0.2, 1.3).all()


def test_the_interval_follows_the_level_that_was_asked_for(fitted, frame):
    idata, model, scaler = fitted
    wide = beta_degradation.get_posterior_predictions(idata, model, scaler, frame, FEATURES, alpha=0.05)
    narrow = beta_degradation.get_posterior_predictions(idata, model, scaler, frame, FEATURES, alpha=0.5)
    assert ((wide["hdi_high"] - wide["hdi_low"]) > (narrow["hdi_high"] - narrow["hdi_low"])).all()


def test_an_alpha_outside_the_open_unit_interval_is_rejected(fitted, frame):
    idata, model, scaler = fitted
    with pytest.raises(ValueError, match="alpha"):
        beta_degradation.get_posterior_predictions(idata, model, scaler, frame, FEATURES, alpha=1.0)
