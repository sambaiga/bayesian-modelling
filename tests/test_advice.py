import numpy as np
import pandas as pd
import pymc as pm
import pytest

from application.agriculture import advice, onset_model as om


def record() -> pd.DataFrame:
    generator = np.random.default_rng(8)
    rows = []
    for season in range(2000, 2014):
        dmi = float(generator.normal())
        for region, level in (("A", 40.0), ("B", 55.0)):
            time = float(level * np.exp(-0.5 * dmi) * generator.weibull(4.0))
            event = time < 92.0
            rows.append(
                {"region": region, "season": season, "time": time if event else 92.0, "event": event, "dmi": dmi}
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fit():
    data = om.prepare(record())
    with om.onset_model(data, "partial", om.PRIORS["Physical"], shared_season=True):
        idata = pm.sample(draws=60, tune=60, chains=2, cores=1, random_seed=1, progressbar=False)
    return idata, data["regions"]


def test_the_advice_has_a_row_for_each_region_and_state_and_a_later_day_after_a_negative_dipole(fit):
    idata, regions = fit
    table = advice.planting_advice(idata, regions, {"Positive": 1.0, "Negative": -1.0}, 30.0, draws=600, seed=2)
    assert list(table["region"]) == ["A", "A", "B", "B"] and list(table["state"]) == ["Positive", "Negative"] * 2
    for region in regions:
        rows = table[table["region"] == region].set_index("state")
        assert rows.loc["Negative", "median"] > rows.loc["Positive", "median"]  # a negative slope on the index
        assert rows.loc["Negative", "best_day"] >= rows.loc["Positive", "best_day"]
        assert rows.loc["Negative", "after_window"] >= rows.loc["Positive", "after_window"]
    assert ((table["plateau_from"] <= table["best_day"]) & (table["best_day"] <= table["plateau_to"])).all()


def test_the_advice_needs_a_region_and_a_state(fit):
    idata, regions = fit
    with pytest.raises(ValueError, match="at least one"):
        advice.planting_advice(idata, [], {"Positive": 1.0})
    with pytest.raises(ValueError, match="at least one"):
        advice.planting_advice(idata, regions, {})
