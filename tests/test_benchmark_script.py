import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "benchmark_backends", Path(__file__).resolve().parent.parent / "scripts" / "benchmark_backends.py"
)
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def test_the_table_is_split_into_training_and_holdout_and_keeps_the_busiest_series(tmp_path):
    rows = [
        (name, period, count)
        for name, level in (("a", 1), ("b", 5), ("c", 3))
        for period, count in enumerate([level] * 10)
    ]
    path = tmp_path / "sales.csv"
    pd.DataFrame(rows, columns=["series", "period", "count"]).to_csv(path, index=False)
    training, holdout = script.load_counts(path, series=2, holdout=3)
    assert training.shape == (7, 2) and holdout.shape == (3, 2)
    assert sorted(training[0].tolist()) == [3, 5]  # series b and c, not a


def test_predictive_draws_of_plain_numpyro_samples_have_the_mean_of_the_model():
    generator = np.random.default_rng(0)
    samples = {
        "mu": np.full((2, 500), 1.0),
        "tau": np.full((2, 500), 0.2),
        "offset": np.zeros((2, 500, 3)),
        "dispersion": np.full((2, 500), 5.0),
    }
    draws = script.predictive_from_arrays(samples, periods=4, generator=generator)
    assert draws.shape == (1000, 3, 4)
    assert abs(draws.mean() - np.exp(1.0)) < 0.15


def test_the_variational_backend_reports_a_score_and_an_interval_but_no_sampler_diagnostics():
    generator = np.random.default_rng(4)
    data, _ = script.counting.simulate_counts(5, 40, generator)
    settings = {"seed": 1, "draws": 100, "tune": 100, "chains": 2, "target_accept": 0.9}
    row = script.run_backend("advi", data[:-4], data[-4:], settings)
    assert np.isnan(row["ess_per_second"]) and np.isnan(row["r_hat_max"])
    assert row["crps"] > 0 and row["interval_width"] > 0 and 0.0 <= row["coverage_90"] <= 1.0
